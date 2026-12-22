"""Classify visible structural change candidates using a trained NumPy network."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "damage-model.npz"
DAMAGE_LABELS = ("Görünüm farkı", "Çizik veya çatlak", "Ezilme", "Yırtılma")
MIN_DAMAGE_SCORE = .78
MIN_NEW_DENT_SCORE = .90
FEATURE_COUNT = 22


def damage_features(before, after, region, reference_mask, aligned_mask):
    """Measure shape, material loss, signed intensity change and local edges."""
    pixels = region > 0
    if np.count_nonzero(pixels) < 12:
        return None
    common = (reference_mask > 0) & (aligned_mask > 0)
    if not np.any(common):
        return None
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32) for image in (before, after)]
    delta = new[:, :, 0] - old[:, :, 0]
    delta -= np.median(delta[common])
    residual = delta[pixels]
    chroma = (new[:, :, 1:] - old[:, :, 1:])
    chroma -= np.median(chroma[common], axis=0)
    color = np.linalg.norm(chroma[pixels], axis=1)
    contours, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv.contourArea)
    area = float(np.count_nonzero(pixels))
    perimeter = cv.arcLength(contour, True)
    _, (short, long), _ = cv.minAreaRect(contour)
    short, long = sorted((short, long))
    solidity = cv.contourArea(contour) / max(1, cv.contourArea(cv.convexHull(contour)))
    missing = (reference_mask > 0) & (aligned_mask == 0)
    boundary_distance = cv.distanceTransform(reference_mask, cv.DIST_L2, 5)
    edge_distance = boundary_distance[pixels]
    gray_before, gray_after = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in (before, after)]
    old_edges, new_edges = [cv.Canny(image, 25, 65) for image in (gray_before, gray_after)]
    old_distance = cv.distanceTransform(cv.bitwise_not(old_edges), cv.DIST_L2, 5)
    new_edges_here = (new_edges > 0) & pixels
    narrow = cv.morphologyEx(gray_after, cv.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    old_narrow = cv.morphologyEx(gray_before, cv.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    p10, p90 = np.percentile(residual, (10, 90))
    return np.asarray([
        area / max(1, cv.countNonZero(reference_mask)),
        short / max(long, 1),
        solidity,
        4 * np.pi * cv.contourArea(contour) / max(1, perimeter ** 2),
        cv.contourArea(contour) / max(1, short*long),
        np.mean(missing[pixels]),
        np.mean(edge_distance <= 8),
        np.percentile(edge_distance, 25) / max(1, min(reference_mask.shape)),
        np.median(residual) / 255,
        np.std(residual) / 255,
        p10 / 255,
        p90 / 255,
        np.mean(residual < -14),
        np.mean(residual > 14),
        np.median(color) / 255,
        np.std(color) / 255,
        np.mean(old_edges[pixels] > 0),
        np.mean(new_edges[pixels] > 0),
        np.count_nonzero(new_edges_here & (old_distance > 3)) / max(1, np.count_nonzero(new_edges_here)),
        np.mean(cv.subtract(narrow, old_narrow)[pixels] > 10),
        np.mean(np.abs(residual) >= 18),
        np.mean(region[(reference_mask == 0)] > 0) if np.any(reference_mask == 0) else 0,
    ], dtype=np.float32)


def softmax(scores):
    exponents = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return exponents / np.sum(exponents, axis=-1, keepdims=True)


def damage_probabilities(model, features):
    values = (features - model["mean"]) / model["scale"]
    hidden = np.tanh(values @ model["hidden_weights"] + model["hidden_bias"])
    return softmax(hidden @ model["output_weights"] + model["output_bias"])


@lru_cache(maxsize=1)
def load_damage_model():
    try:
        with np.load(MODEL_PATH, allow_pickle=False) as data:
            model = {key: data[key] for key in ("mean", "scale", "hidden_weights",
                                                "hidden_bias", "output_weights", "output_bias")}
        hidden = model["hidden_bias"].size
        classes = len(DAMAGE_LABELS)
        shapes = ((FEATURE_COUNT,), (FEATURE_COUNT,), (FEATURE_COUNT, hidden),
                  (hidden,), (hidden, classes), (classes,))
        if any(value.shape != shape or not np.isfinite(value).all()
               for value, shape in zip(model.values(), shapes)) or np.any(model["scale"] <= 0):
            return None
        return model
    except (OSError, ValueError, KeyError):
        return None


def classify_damage(before, after, region, reference_mask, aligned_mask):
    model = load_damage_model()
    if model is None:
        return None
    features = damage_features(before, after, region, reference_mask, aligned_mask)
    if features is None:
        return None
    scores = damage_probabilities(model, features)
    index = int(np.argmax(scores))
    return DAMAGE_LABELS[index], float(scores[index])


def dent_regions(before, after, common, safe):
    """Propose localized two-sided surface shading changes, excluding the rim."""
    valid = safe > 0
    if np.count_nonzero(valid) < 1600:
        return []
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32) for image in (before, after)]
    delta = new - old
    delta -= np.median(delta[valid])
    smooth = cv.GaussianBlur(delta, (7, 7), 0)
    bright = np.uint8(valid & (smooth >= 13)) * 255
    dark = np.uint8(valid & (smooth <= -13)) * 255
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    paired = (cv.dilate(bright, kernel) > 0) & (cv.dilate(dark, kernel) > 0)
    changed = (cv.dilate(np.uint8(paired)*255, kernel) > 0) & valid & (np.abs(smooth) >= 9)
    joined = cv.morphologyEx(np.uint8(changed)*255, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        area = cv.contourArea(contour)
        if not max(90, .001 * cv.countNonZero(common)) <= area <= .08 * cv.countNonZero(common):
            continue
        region = np.zeros_like(common)
        cv.drawContours(region, [contour], -1, 255, cv.FILLED)
        region &= safe
        pixels = region > 0
        if not np.any(pixels) or min(np.mean(bright[pixels] > 0), np.mean(dark[pixels] > 0)) < .10:
            continue
        regions.append(region)
    return regions
