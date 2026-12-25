"""Separate new damage from parts that only moved because the camera moved.

Every surface patch of the later photo asks one question: is there a look-alike nearby in
the earlier photo? Rims, holes and seams that shifted with the viewing angle are found a few
centimetres away. A new scratch, stain or hole has no look-alike.
"""

import cv2 as cv
import numpy as np

import surface_model

SIZE = 518                # Object crop, 37 x 37 patches.
SEARCH_RADIUS = 6.5       # Patches; about a fifth of the object.
VIEW_CHANGE = 1.0         # Leftover edge movement, in thousandths of the object size.
STILL_SCORE = 13.0        # Novelty an edge candidate needs when the view stayed the same,
KEEP_SCORE = 18.0         # ... and when the camera moved around the product.
NEW_SCORE = 26.0          # Novelty a region needs to be reported on its own.
CHECK_SCORE = 20.0        # Weaker than a finding, but worth a second look by the user.
FINE_CHANGE = 6.0         # Without a view change, smooth shading alone is not reported here.


def _ellipse(size: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def viewpoint_shift(before, after, before_mask, after_mask) -> float:
    """Median leftover movement of strong edges after alignment, in thousandths of the object size.

    Tiles vote separately, so one damaged spot cannot look like a camera movement.
    """
    common = before_mask & after_mask
    valid = common > 0
    size = np.sqrt(np.count_nonzero(valid))
    first, second = [cv.GaussianBlur(image, (0, 0), 1.2).astype(np.float32) for image in (before, after)]
    spread = [np.subtract(*np.percentile(image[valid], (90, 10))) for image in (first, second)]
    gain = np.clip(spread[0] / max(spread[1], 1), .75, 1.33)
    second = (second - np.median(second[valid])) * gain + np.median(first[valid])
    first, second = [np.where(mask > 0, np.clip(image, 0, 255), 128) for image, mask in
                     ((first, before_mask), (second, after_mask))]
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = flow.calc(first.astype(np.uint8), second.astype(np.uint8), None)
    backward = flow.calc(second.astype(np.uint8), first.astype(np.uint8), None)
    rows, columns = np.indices(common.shape, np.float32)
    returned = cv.remap(backward, columns + forward[..., 0], rows + forward[..., 1], cv.INTER_LINEAR)
    reliable = np.linalg.norm(forward + returned, axis=2) < 1.5
    first = first.astype(np.float32)
    across, down = cv.Sobel(first, cv.CV_32F, 1, 0, scale=.125), cv.Sobel(first, cv.CV_32F, 0, 1, scale=.125)
    strength = cv.magnitude(across, down)
    interior = cv.erode(common, _ellipse(7)) > 0
    if not interior.any():
        return 0.0
    edges = interior & reliable & (strength > max(4, np.percentile(strength[interior], 85)))
    movement = np.abs(forward[..., 0] * across + forward[..., 1] * down) / np.maximum(strength, 1e-3)
    x, y, width, height = cv.boundingRect(common)
    votes = []
    for row in range(5):
        for column in range(5):
            tile = np.s_[y + row * height // 5:y + (row + 1) * height // 5,
                         x + column * width // 5:x + (column + 1) * width // 5]
            if np.count_nonzero(edges[tile]) >= 25:
                votes.append(np.median(movement[tile][edges[tile]]))
    return float(1000 * np.median(votes) / size) if len(votes) >= 3 else 0.0


def _object_crop(image, box, fill, interpolation=cv.INTER_AREA):
    left, top, side = box
    height, width = image.shape[:2]
    margins = max(0, -top), max(0, top + side - height), max(0, -left), max(0, left + side - width)
    padded = cv.copyMakeBorder(image, *margins, cv.BORDER_CONSTANT, value=fill)
    crop = padded[top + margins[0]:top + margins[0] + side, left + margins[2]:left + margins[2] + side]
    if side < SIZE and interpolation == cv.INTER_AREA:
        interpolation = cv.INTER_LINEAR
    return cv.resize(crop, (SIZE, SIZE), interpolation=interpolation)


def novelty_map(before, after, before_mask, after_mask, frame) -> np.ndarray | None:
    """Score 0-100: how unlike everything nearby in the earlier photo is each point?"""
    if not surface_model.available():
        return None
    common = (before_mask > 0) & (after_mask > 0)
    x, y, width, height = cv.boundingRect(before_mask | after_mask)
    side = int(max(width, height) * 1.14)
    box = x + width // 2 - side // 2, y + height // 2 - side // 2, side
    # Match the overall colour of the two exposures; local changes stay.
    offset = np.median(before[common], axis=0) - np.median(after[common], axis=0)
    after = np.clip(after.astype(np.float32) + offset, 0, 255).astype(np.uint8)
    outside = before[before_mask == 0]
    fill = tuple(map(float, np.median(outside, axis=0))) if len(outside) else (128.0,) * 3
    after[frame == 0] = fill
    old, new = [surface_model.patch_vectors(_object_crop(image, box, fill)) for image in (before, after)]
    grid = SIZE // surface_model.PATCH
    distance = 1 - new @ old.T
    rows, columns = np.divmod(np.arange(grid * grid), grid)
    far = (rows[:, None] - rows) ** 2 + (columns[:, None] - columns) ** 2 > SEARCH_RADIUS ** 2
    distance[far] = 9
    scores = 100 * distance.min(axis=1).reshape(grid, grid).astype(np.float32)
    # Return to image coordinates; a patch value belongs to the patch centre.
    step = side / grid
    placement = np.float32([[step, 0, box[0] + step / 2 - .5], [0, step, box[1] + step / 2 - .5]])
    size = before.shape[1], before.shape[0]
    full = cv.warpAffine(scores, placement, size, flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return cv.GaussianBlur(full, (0, 0), max(1.0, side * .017))


def novel_regions(novelty, inspected, side, limit=NEW_SCORE) -> list[np.ndarray]:
    """Contours around peaks that no nearby part of the earlier photo explains."""
    scores = np.where(inspected > 0, novelty, 0)
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(scores >= .7 * limit))
    contours = []
    for index in range(1, count):
        region = labels == index
        if stats[index, cv.CC_STAT_AREA] >= (.02 * side) ** 2 and scores[region].max() >= limit:
            outline, _ = cv.findContours(np.uint8(region), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            contours.append(max(outline, key=cv.contourArea))
    return contours


def novelty_picture(novelty, view) -> np.ndarray:
    """Paint the map over the product: blue has a look-alike, red has none."""
    strength = np.clip(novelty / (1.25 * NEW_SCORE), 0, 1)
    colours = cv.applyColorMap(np.uint8(strength * 255), cv.COLORMAP_JET)
    return np.where(np.any(view > 0, axis=2)[..., None], cv.addWeighted(view, .5, colours, .5, 0), view)


def fine_change(before, after, common) -> np.ndarray:
    """Small-scale colour difference that remains after removing exposure and soft shading."""
    inside = common > 0
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32) for image in (before, after)]
    spread = [np.subtract(*np.percentile(image[..., 0][inside], (90, 10))) for image in (old, new)]
    new[..., 0] = (new[..., 0] - np.median(new[..., 0][inside])) * np.clip(spread[0] / max(spread[1], 1), .8, 1.25)
    difference = new - old
    difference -= np.median(difference[inside], axis=0)
    weight = np.float32(inside)
    difference *= weight[..., None]
    width = max(3.0, max(cv.boundingRect(common)[2:]) * .014)

    def smooth(sigma):
        return cv.GaussianBlur(difference, (0, 0), sigma) / (cv.GaussianBlur(weight, (0, 0), sigma) + 1e-3)[..., None]

    return np.abs(smooth(1.0) - smooth(width)).max(axis=2)
