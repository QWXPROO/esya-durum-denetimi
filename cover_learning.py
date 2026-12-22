"""Learned, conservative classification of aligned surface-change proposals."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "cover-model.npz"
FEATURE_COUNT = 16
MIN_COVER_SCORE = 0.86


def change_proposals(before, after, common):
    """Return a list of (contour, 16 numerical features) for visible changes."""
    valid = common > 0
    area = cv.countNonZero(common)
    if area < 1600:
        return []
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32) for image in (before, after)]
    delta = new - old
    delta -= np.median(delta[valid], axis=0)
    residual = np.linalg.norm(delta, axis=2)
    seeds = np.uint8(valid & (residual >= 22)) * 255
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    cleaned = cv.morphologyEx(seeds, cv.MORPH_OPEN, kernel)
    joined = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    previous_edges, present_edges = [cv.Canny(cv.cvtColor(image, cv.COLOR_BGR2GRAY), 25, 65) for image in (before, after)]
    old_distance = cv.distanceTransform(cv.bitwise_not(previous_edges), cv.DIST_L2, 5)
    new_distance = cv.distanceTransform(cv.bitwise_not(present_edges), cv.DIST_L2, 5)
    proposals = []
    for contour in contours:
        contour_area = cv.contourArea(contour)
        if not max(100, .004 * area) <= contour_area <= .65 * area:
            continue
        _, _, width, height = cv.boundingRect(contour)
        if min(width, height) < 8:
            continue
        shape = np.zeros_like(common)
        cv.drawContours(shape, [contour], -1, 255, cv.FILLED)
        pixels = (shape > 0) & valid
        if np.count_nonzero(pixels) < .85 * cv.countNonZero(shape):
            continue
        perimeter = cv.arcLength(contour, True)
        hull_area = cv.contourArea(cv.convexHull(contour))
        rim = np.zeros_like(common)
        cv.drawContours(rim, [contour], -1, 255, 2)
        boundary = (rim > 0) & valid
        if not np.any(boundary):
            continue
        inside = delta[pixels]
        distance = residual[pixels]
        _, (short, long), _ = cv.minAreaRect(contour)
        short, long = sorted((short, long))
        values = (
            contour_area / area,
            short / max(long, 1),
            contour_area / max(hull_area, 1),
            4 * np.pi * contour_area / max(perimeter ** 2, 1),
            contour_area / max(short * long, 1),
            np.mean(seeds[pixels] > 0),
            np.median(distance) / 255,
            np.std(distance) / 255,
            np.median(inside[:, 0]) / 255,
            np.median(np.linalg.norm(inside[:, 1:], axis=1)) / 255,
            np.std(new[pixels, 0]) / 255,
            np.mean(new_distance[boundary] <= 3),
            np.mean((new_distance[boundary] <= 3) & (old_distance[boundary] > 3)),
            np.mean(old_distance[boundary] <= 3),
            np.mean(present_edges[pixels] > 0),
            np.mean(previous_edges[pixels] > 0),
        )
        proposals.append((contour, np.asarray(values, dtype=np.float32)))
    return proposals


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def predict_probability(model, features):
    scaled = (features - model["mean"]) / model["scale"]
    hidden = np.tanh(scaled @ model["hidden_weights"] + model["hidden_bias"])
    return sigmoid(hidden @ model["output_weights"] + model["output_bias"])


@lru_cache(maxsize=1)
def load_cover_model():
    if not MODEL_PATH.is_file():
        return None
    try:
        with np.load(MODEL_PATH, allow_pickle=False) as data:
            model = {key: data[key] for key in ("mean", "scale", "hidden_weights",
                                                "hidden_bias", "output_weights", "output_bias")}
        hidden = model["hidden_bias"].size
        shapes = ((FEATURE_COUNT,), (FEATURE_COUNT,), (FEATURE_COUNT, hidden), (hidden,), (hidden,), ())
        if any(value.shape != shape or not np.isfinite(value).all()
               for value, shape in zip(model.values(), shapes)) or np.any(model["scale"] <= 0):
            return None
        return model
    except (OSError, ValueError, KeyError):
        return None


def cover_probability(model, features):
    """Neural network output for the cover class (not calibrated)."""
    return float(predict_probability(model, features))


def learned_cover_candidate(before, after, common):
    """Require a high model score and independent visual boundary evidence."""
    model = load_cover_model()
    if model is None:
        return None
    candidates = []
    for contour, features in change_proposals(before, after, common):
        # On textured surfaces, a cover can erase the old texture even when
        # a new boundary lies close to existing edges.
        new_boundary = features[12] >= .16
        hidden_texture = features[11] >= .8 and features[15] - features[14] >= .12 and features[6] >= .12
        if features[1] < .25 or features[2] < .82 or features[5] < .55 or not (new_boundary or hidden_texture):
            continue
        probability = cover_probability(model, features)
        if probability >= MIN_COVER_SCORE:
            candidates.append((contour, probability))
    if not candidates:
        return None
    return max(candidates, key=lambda item: cv.contourArea(item[0]))
