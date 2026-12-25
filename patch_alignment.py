"""Align two photos by their surface patches when ordinary feature points are too few.

Smooth, shiny or one-coloured products give SIFT almost nothing to hold on to. Here every patch
of the product looks for its twin in the other photo and RANSAC keeps the pairs that agree on
one movement.
"""

import cv2 as cv
import numpy as np

import surface_model
from change_map import SIZE, _object_crop

GRID = SIZE // surface_model.PATCH
MIN_PAIRS = 20          # Patch pairs that must agree on one movement.
MIN_SHARE = .06         # ... and their share of the product surface.
MIN_LIKENESS = .87      # Different products stay below this similarity.


def describe(image, mask):
    """Patch descriptors of the object crop, which patches lie on the object, and the crop box."""
    x, y, width, height = cv.boundingRect(mask)
    side = int(max(width, height) * 1.14)
    box = x + width // 2 - side // 2, y + height // 2 - side // 2, side
    outside = image[mask == 0]
    fill = tuple(map(float, np.median(outside, axis=0))) if len(outside) else (128.0,) * 3
    vectors = surface_model.patch_vectors(_object_crop(image, box, fill))
    share = cv.resize(_object_crop(mask, box, 0), (GRID, GRID), interpolation=cv.INTER_AREA)
    return vectors, share.ravel() >= 128, box


def twin_patches(first, second):
    """Mutual best matches as image points (before, after) with their similarity."""
    (old, old_inside, old_box), (new, new_inside, new_box) = first, second
    similarity = old @ new.T
    similarity[~old_inside] = -1
    similarity[:, ~new_inside] = -1
    best, back = similarity.argmax(axis=1), similarity.argmax(axis=0)
    rows = np.flatnonzero(old_inside & (back[best] == np.arange(len(best))))

    def refined(surface, index):
        # Fit a parabola through the neighbours: finer than one patch.
        row, column = divmod(int(index), GRID)
        moved = []
        for value, line in ((row, surface[:, column]), (column, surface[row])):
            shift = 0.0
            if 0 < value < GRID - 1 and min(line[value - 1], line[value + 1]) > -1:
                left, middle, right = line[value - 1:value + 2]
                curve = left - 2 * middle + right
                if curve < -1e-6:
                    shift = float(np.clip(.5 * (left - right) / curve, -.5, .5))
            moved.append(value + shift)
        return moved

    def to_image(patches, box):
        step = box[2] / GRID
        return np.float32([[box[0] + (column + .5) * step - .5, box[1] + (row + .5) * step - .5] for row, column in patches])

    columns = best[rows]
    source = to_image([refined(similarity[r].reshape(GRID, GRID), c) for r, c in zip(rows, columns)], new_box)
    target = to_image([refined(similarity[:, c].reshape(GRID, GRID), r) for r, c in zip(rows, columns)], old_box)
    return target.reshape(-1, 2), source.reshape(-1, 2), similarity[rows, columns]


def register_patches(reference, current, reference_mask, current_mask):
    """Transform from the later photo to the earlier one, or None when the surfaces do not match.

    Returns the 3 x 3 transform and the number of patch pairs that agree with it.
    """
    if not surface_model.available():
        return None
    first = describe(reference, reference_mask)
    target, source, similarity = twin_patches(first, describe(current, current_mask))
    if len(target) < MIN_PAIRS:
        return None
    step = first[2][2] / GRID
    affine, agreeing = cv.estimateAffine2D(source, target, method=cv.RANSAC, ransacReprojThreshold=.7 * step,
                                           maxIters=5000, confidence=.999, refineIters=20)
    if affine is None or not np.isfinite(affine).all():
        return None
    agreeing = agreeing.ravel() > 0
    stretch = np.linalg.svd(affine[:, :2], compute_uv=False)
    spread = cv.contourArea(cv.convexHull(target[agreeing])) if agreeing.sum() >= 3 else 0
    if (agreeing.sum() < MIN_PAIRS or agreeing.sum() < MIN_SHARE * first[1].sum()
            or np.median(similarity[agreeing]) < MIN_LIKENESS
            or spread < .3 * cv.countNonZero(reference_mask)
            or cv.determinant(affine[:, :2]) <= 0 or stretch[1] < .45 or stretch[0] > 2.2
            or stretch[0] > 1.6 * stretch[1]):
        return None
    return np.vstack((affine, [0, 0, 1])), int(agreeing.sum())
