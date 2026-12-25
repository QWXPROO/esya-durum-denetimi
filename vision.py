"""Foreground masking, geometric registration, and structural change proposals."""

from dataclasses import dataclass, replace
from io import BytesIO

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from patch_alignment import register_patches
from product_outline import correct_outline, is_table_shadow, lies_on_table, outline_from_patches
from change_map import (CHECK_SCORE, FINE_CHANGE, KEEP_SCORE, STILL_SCORE, VIEW_CHANGE, fine_change, novel_regions, novelty_map,
                        viewpoint_shift)
from cover_learning import learned_cover_candidate
from damage_learning import MIN_DAMAGE_SCORE, MIN_NEW_DENT_SCORE, classify_damage, dent_regions


MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
PHOTO_SIDE = 3000  # Longest side of a photo that had to be made smaller.


class RetakeRequired(ValueError):
    """The images cannot support a reliable comparison."""

    def __init__(self, message: str, side: str = "after", code: str = "alignment", diagnostics=None):
        super().__init__(message)
        self.side = side
        self.code = code
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class Finding:
    kind: str
    box: tuple[int, int, int, int]
    extent_px: int
    evidence_pixels: int
    chroma_signature: tuple[float, float] | None = None
    learned_kind: str | None = None
    learned_score: float | None = None
    novelty: float | None = None  # Highest look-alike score inside the marked region.


@dataclass
class Comparison:
    common_view: np.ndarray
    marked_view: np.ndarray
    coverage: float
    region_count: int
    area_percent: float
    inliers: int
    alignment: str
    diagnostics: dict
    limited: bool
    findings: tuple[Finding, ...]
    before_view: np.ndarray
    unmarked_view: np.ndarray | None = None
    novelty: np.ndarray | None = None
    outlines: tuple | None = None  # (image, first mask) of both photos, reused to name the product.


def shrink_photo(raw: bytes) -> bytes:
    """Bring a full-size phone photo within the size this program stores and compares."""
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as photo:
            width, height = photo.size
            if len(raw) <= MAX_PHOTO_BYTES and width * height <= MAX_PIXELS:
                return raw
            if len(raw) > MAX_UPLOAD_BYTES or width * height > 175_000_000:
                raise ValueError(f"En fazla {MAX_UPLOAD_BYTES // 2 ** 20} MB boyutunda bir fotoğraf yükle.")
            photo.draft("RGB", (PHOTO_SIDE, PHOTO_SIDE))
            small = ImageOps.exif_transpose(photo).convert("RGB")
            small.thumbnail((PHOTO_SIDE, PHOTO_SIDE), Image.Resampling.LANCZOS)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Fotoğraf okunamadı. Farklı bir fotoğraf yükle.") from error
    with BytesIO() as output:
        small.save(output, "JPEG", quality=93)
        return output.getvalue()


def decode_photo(raw: bytes) -> np.ndarray:
    if not raw.startswith(b"\xff\xd8") or len(raw) > 8 * 1024 * 1024:
        raise ValueError("En fazla 8 MB boyutunda bir kamera JPEG'i kullan.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG"]) as header:
            width, height = header.size
            if width * height > 20_000_000 or min(width, height) < 100:
                raise ValueError("Kamera fotoğrafı 100 pikselden küçük veya 20 megapikselden büyük.")
        image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    except (cv.error, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Fotoğraf okunamadı. Yeniden çek.") from error
    if image is None or min(image.shape[:2]) < 100:
        raise ValueError("Fotoğraf okunamadı veya çok küçük. Yeniden çek.")
    return image


def trim_black_bars(image: np.ndarray) -> np.ndarray:
    """Remove only paired, flat black bars with a clear content transition."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for axis in (1, 0):
        oriented = gray if axis == 1 else gray.T
        width = oriented.shape[1]
        if width < 100:
            continue
        black = (np.percentile(oriented, 98, axis=0) <= 12) & (oriented.std(axis=0) <= 5)
        nonblack = np.flatnonzero(~black)
        if nonblack.size < 100:
            continue
        start, stop = int(nonblack[0]), int(nonblack[-1]) + 1
        extent = width - stop
        if min(start, extent) < .045 * width or abs(start - extent) > .18 * max(start, extent):
            continue
        if stop - start < .28 * width:
            continue
        gap = max(4, round(width * .016))
        start_check = np.median(oriented[:, start+gap:start+2*gap], axis=1)
        end_check = np.median(oriented[:, stop-2*gap:stop-gap], axis=1)
        if min(np.mean(start_check >= 26), np.mean(end_check >= 26)) < .62:
            continue
        return image[:, start:stop].copy() if axis == 1 else image[start:stop].copy()
    return image


def resize_for_analysis(image: np.ndarray, limit: int = 850) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, limit / max(height, width))
    return cv.resize(image, (round(width * scale), round(height * scale)), interpolation=cv.INTER_AREA)


def remove_background_spill(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    pixels = gray[mask > 0]
    threshold, _ = cv.threshold(pixels, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    rim = cv.dilate(mask, np.ones((9, 9), np.uint8)) > mask
    if not np.any(rim):
        return mask
    bright_object = float(np.median(pixels)) > float(np.median(gray[rim]))
    far_side = gray > threshold if bright_object else gray <= threshold
    if np.mean(far_side[rim]) > 0.13:
        return mask
    eligible = (mask > 0) & far_side
    fraction = np.count_nonzero(eligible) / pixels.size
    if not 0.64 <= fraction <= 0.94:
        return mask
    if abs(float(np.median(gray[eligible])) - float(np.median(gray[(mask > 0) & ~far_side]))) < 65:
        return mask
    candidate = np.where(eligible, 255, 0).astype(np.uint8)
    contours, _ = cv.findContours(candidate, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv.contourArea)
    cleaned = np.zeros_like(mask)
    cv.drawContours(cleaned, [outline], -1, 255, cv.FILLED)
    cleaned &= mask
    return cleaned if cv.countNonZero(cleaned) >= 0.64 * pixels.size else mask


def uniform_background_mask(image):
    """Use the border as a background sample when its tones are consistent."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    rim = max(2, round(min(h, w) * 0.04))
    border = np.concatenate((gray[:rim].ravel(), gray[-rim:].ravel(),
                             gray[:, :rim].ravel(), gray[:, -rim:].ravel()))
    low, high = np.percentile(border, (10, 90))
    if high - low > 23:
        return None
    background = np.median(border)
    threshold, high_pixels = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    if abs(background - threshold) < 23:
        return None
    mask = cv.bitwise_not(high_pixels) if background > threshold else high_pixels
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    x, y, width, height, area = stats[largest]
    if (not 0.03 <= area / mask.size <= 0.82 or area < 0.88 * cv.countNonZero(mask)
            or x <= 2 or y <= 2 or x + width >= w - 2 or y + height >= h - 2):
        return None
    foreground = labels == largest
    if abs(float(np.median(gray[foreground])) - background) < 45:
        return None
    core = foreground[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if np.count_nonzero(core) < area * 0.14:
        return None
    mask = np.uint8(foreground) * 255
    holes, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for contour, relation in zip(holes, hierarchy[0]):
            if relation[3] >= 0 and cv.contourArea(contour) < 0.025 * area:
                cv.drawContours(mask, [contour], -1, 255, cv.FILLED)
    return mask


def foreground_mask(image: np.ndarray) -> np.ndarray:
    output_height, output_width = image.shape[:2]
    # Graph cut is expensive on large images. Only the outline is computed
    # at this size; the comparison and fine texture retain their full resolution.
    image = resize_for_analysis(image, limit=510)
    height, width = image.shape[:2]
    fast = uniform_background_mask(image)
    if fast is not None:
        return cv.resize(fast, (output_width, output_height), interpolation=cv.INTER_NEAREST)
    _, variation = cv.meanStdDev(image)
    if float(variation.max()) < 3:
        raise RetakeRequired("Nesne arka plandan ayrılamadı. Daha zıt renkli bir zemin kullan.")
    for margin in (0.045, 0.012, 0.12):
        x_margin, y_margin = max(2, round(width * margin)), max(2, round(height * margin))
        labels = np.zeros((height, width), np.uint8)
        rectangle = (x_margin, y_margin, width - 2 * x_margin, height - 2 * y_margin)
        try:
            cv.grabCut(image, labels, rectangle, None, None, 4, cv.GC_INIT_WITH_RECT)
        except cv.error:
            continue
        mask = np.where((labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD), 255, 0).astype(np.uint8)
        count, components, stats, _ = cv.connectedComponentsWithStats(mask)
        if count < 2:
            continue
        largest = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
        mask = np.where(components == largest, 255, 0).astype(np.uint8)
        mask = remove_background_spill(image, mask)
        area = cv.countNonZero(mask)
        core = mask[height // 4:3 * height // 4, width // 4:3 * width // 4]
        frame = mask[y_margin:y_margin + rectangle[3], x_margin:x_margin + rectangle[2]]
        contact = (max(np.count_nonzero(frame[0]), np.count_nonzero(frame[-1])) / frame.shape[1],
                   max(np.count_nonzero(frame[:, 0]), np.count_nonzero(frame[:, -1])) / frame.shape[0])
        if (0.02 <= area / mask.size <= 0.86
                and cv.countNonZero(core) >= area * 0.14
                and max(contact) < (0.06 if margin > 0.02 else 0.10)):
            if (width, height) != (output_width, output_height):
                return cv.resize(mask, (output_width, output_height), interpolation=cv.INTER_NEAREST)
            return mask

    raise RetakeRequired("Nesne arka plandan ayrılamadı. Eşyanın tamamını göster ve zıt renkli düz zemin kullan.")


def find_product(image: np.ndarray, *, use_learning=True) -> np.ndarray:
    """First outline of the product: by colour, or by its surface when the colours do not separate it."""
    try:
        return foreground_mask(image)
    except RetakeRequired:
        mask = outline_from_patches(image) if use_learning else None
        if mask is None:
            raise
        return mask


def object_reaches_frame_edge(image: np.ndarray, mask: np.ndarray) -> bool:
    """Confirm object-like pixels continue past the segmentation's inset border."""
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.int16)
    for colors, inside in ((lab, mask), (lab[:, ::-1], mask[:, ::-1]),
                           (lab.transpose(1, 0, 2), mask.T),
                           (lab.transpose(1, 0, 2)[:, ::-1], mask.T[:, ::-1])):
        height, width = inside.shape
        rightmost = width - 1 - np.argmax(inside[:, ::-1] > 0, axis=1)
        rows = np.flatnonzero(np.any(inside > 0, axis=1) & (rightmost >= width * .941))
        if rows.size < max(12, height * .06):
            continue
        interior = colors[rows, np.maximum(0, rightmost[rows] - 2)]
        columns = np.minimum(width - 1, rightmost[rows] + max(4, round(width * .012)))
        distance = np.linalg.norm(colors[rows, columns] - interior, axis=1)
        matching = np.count_nonzero(distance < 28)
        if matching >= max(height * .025, rows.size * .40):
            return True
    return False


def outline_follows_frame(mask: np.ndarray) -> bool:
    """The outline runs along the picture border, so its position there says nothing about the product."""
    height, width = mask.shape
    rows, columns = round(height * .03), round(width * .03)
    return (max(np.count_nonzero(np.any(side > 0, axis=1)) for side in (mask[:, :columns], mask[:, -columns:]))
            >= max(12, height * .10)
            or max(np.count_nonzero(np.any(side > 0, axis=0)) for side in (mask[:rows], mask[-rows:]))
            >= max(12, width * .10))


def weak_border_share(image: np.ndarray, mask: np.ndarray) -> float:
    """Share of the outline where product and table have nearly the same colour."""
    small = resize_for_analysis(image, limit=510)
    mask = cv.resize(mask, small.shape[1::-1], interpolation=cv.INTER_NEAREST)
    lab = cv.GaussianBlur(cv.cvtColor(small, cv.COLOR_BGR2LAB), (0, 0), 1.5).astype(np.float32)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv.contourArea)[:, 0].astype(np.float32)
    along = np.roll(outline, -5, axis=0) - np.roll(outline, 5, axis=0)
    across = np.stack((-along[:, 1], along[:, 0]), axis=1)
    across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-6
    height, width = mask.shape
    contrast = np.zeros(len(outline))
    for middle in (-3, 0, 3):  # The outline may lie a few pixels beside the real border.
        sides, seen = [], np.ones(len(outline), bool)
        for offset in (middle - 4, middle + 4):
            x, y = np.rint(outline + across * offset).astype(int).T
            seen &= (x >= 0) & (y >= 0) & (x < width) & (y < height)
            sides.append(lab[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)])
        contrast = np.maximum(contrast, np.linalg.norm(sides[0] - sides[1], axis=1) * seen)
    return float(np.mean(contrast < 12))


SIMILAR_BACKGROUND = .12  # Usual photos stay below .07; a white product on white paper reaches .4.


def capture_problem(image: np.ndarray) -> str | None:
    """Advice given right after a shot, while retaking it is still easy."""
    image = resize_for_analysis(trim_black_bars(image), limit=510)
    try:
        cv.setRNGSeed(0)
        mask = find_product(image)
    except RetakeRequired:
        return "Eşya zeminden ayırt edilemedi. Tamamını göster ve zıt renkli düz bir zemin kullan."
    if outline_follows_frame(mask) or object_reaches_frame_edge(image, mask):
        return "Eşyanın bir kenarı kadrajın dışında kalmış olabilir. Biraz uzaklaşıp yeniden çek."
    if weak_border_share(image, mask) >= SIMILAR_BACKGROUND:
        return "Zemin eşyayla aynı renkte. Açık renkli eşyayı koyu, koyu renkli eşyayı açık renkli düz bir zemine koy."
    return None


def refine_nearby_outline(image, seed):
    """Grow a trusted compact seed using a separate closed contour and GrabCut."""
    seed_area = cv.countNonZero(seed)
    if seed_area < 2400:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 20, 50)
    joined = cv.morphologyEx(edges, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv.findContours(joined, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    choices = []
    for contour in contours:
        hull = cv.convexHull(contour)
        candidate = np.zeros_like(seed)
        cv.drawContours(candidate, [hull], -1, 255, cv.FILLED)
        area = cv.countNonZero(candidate)
        overlap = cv.countNonZero(candidate & seed) / seed_area
        if not 1.15 * seed_area <= area <= 2.0 * seed_area or overlap < .75:
            continue
        hull = cv.convexHull(cv.findNonZero(candidate | seed))
        candidate.fill(0)
        cv.drawContours(candidate, [hull], -1, 255, cv.FILLED)
        x, y, w, h = cv.boundingRect(candidate)
        if cv.countNonZero(candidate) > 2.1 * seed_area or cv.countNonZero(candidate) < .68*w*h:
            continue
        if min(x, y, seed.shape[1]-x-w, seed.shape[0]-y-h) < 8:
            continue
        choices.append((overlap, candidate))
    if not choices:
        return None
    prior = max(choices, key=lambda item: item[0])[1]
    width = max(11, min(35, int(round(np.sqrt(seed_area)*.23)) | 1))
    kernel = np.ones((width, width), np.uint8)
    labels = np.full(seed.shape, cv.GC_BGD, np.uint8)
    labels[cv.dilate(prior, kernel) > 0] = cv.GC_PR_BGD
    labels[prior > 0] = cv.GC_PR_FGD
    labels[cv.erode(prior, kernel) > 0] = cv.GC_FGD
    if not np.any(labels == cv.GC_FGD):
        return None
    try:
        cv.grabCut(image, labels, None, None, None, 5, cv.GC_INIT_WITH_MASK)
    except cv.error:
        return None
    mask = np.uint8((labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD))*255
    count, components, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    mask = np.uint8(components == largest)*255
    area = cv.countNonZero(mask)
    if not 1.20*seed_area <= area <= 2.1*seed_area or cv.countNonZero(mask & seed) < .93*seed_area:
        return None
    return mask


def refine_disagreeing_masks(reference, aligned, seed):
    """Accept mask growth only if independently segmented views agree locally."""
    first = refine_nearby_outline(reference, seed)
    second = refine_nearby_outline(aligned, seed)
    if first is None or second is None:
        return None
    common = first & second
    area = cv.countNonZero(common)
    original = cv.countNonZero(seed)
    if area < 1.25*original or area / max(cv.countNonZero(first), cv.countNonZero(second)) < .88:
        return None
    added = (common > 0) & (seed == 0)
    before, after = [cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32) for image in (reference, aligned)]
    residual = before - after
    residual -= np.median(residual[seed > 0])
    if np.percentile(np.abs(residual[added]), 80) > 23:
        return None
    return first, second, common


def register_outline(reference, current, reference_mask, current_mask, *, adaptive=False):
    """Align a low-texture object only if shape and surface agree after alignment."""
    target_area, source_area = cv.countNonZero(reference_mask), cv.countNonZero(current_mask)
    scale = float(np.sqrt(target_area / source_area))
    minimum_scale, maximum_scale = (.65, 1.55) if adaptive else (.75, 1.33)
    if not minimum_scale <= scale <= maximum_scale:
        raise RetakeRequired("Çekim uzaklığı çok farklı. Ölçek farkı sınır hizalaması için fazla.")

    def center(mask):
        moments = cv.moments(mask, binaryImage=True)
        return np.array([moments["m10"], moments["m01"]]) / moments["m00"]

    target_center, source_center = center(reference_mask), center(current_mask)
    translation = target_center - scale * source_center
    initial = np.array([[scale, 0, translation[0]], [0, scale, translation[1]]], dtype=np.float32)
    size = reference.shape[::-1]
    if adaptive:
        # Estimate the rotation from the silhouettes before local ECC fitting.
        # This route has tighter overlap/surface tests than the normal outline fit.
        def candidate(angle):
            matrix = cv.getRotationMatrix2D(tuple(source_center), angle, scale)
            matrix[:,2] += target_center - source_center
            warped = cv.warpAffine(current_mask, matrix, size, flags=cv.INTER_NEAREST)
            overlap = cv.countNonZero(reference_mask & warped)/max(1,cv.countNonZero(reference_mask | warped))
            return overlap, matrix
        initial = max((candidate(angle) for angle in (0,-12,12,-24,24,-36,36)), key=lambda item:item[0])[1]
    prepared = cv.warpAffine(current_mask, initial, size)
    fixed = cv.GaussianBlur(reference_mask, (9, 9), 0)
    moving = cv.GaussianBlur(prepared, (9, 9), 0)
    message = "Nesne sınırları veya yüzey ayrıntıları yeterince uyuşmadı."
    last_measurements = {}
    best = None
    for motion in (cv.MOTION_EUCLIDEAN, cv.MOTION_AFFINE):
        try:
            score, correction = cv.findTransformECC(
                fixed, moving, np.eye(2, 3, dtype=np.float32), motion,
                (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 45, 1e-5),
            )
        except cv.error:
            continue
        if not np.isfinite(correction).all():
            continue
        singular = np.linalg.svd(correction[:, :2], compute_uv=False)
        if (score < 0.92 or cv.determinant(correction[:, :2]) <= 0
                or singular.min() < 0.82 or singular.max() > 1.20
                or max(abs(correction[0, 1]), abs(correction[1, 0])) > 0.28):
            last_measurements = {"outline_correlation": round(float(score), 3)}
            continue

        transform = np.vstack((cv.invertAffineTransform(correction), [0, 0, 1])) @ np.vstack((initial, [0, 0, 1]))
        aligned_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
        common = cv.bitwise_and(reference_mask, aligned_mask)
        intersection = cv.countNonZero(common)
        overlap = intersection / (target_area + cv.countNonZero(aligned_mask) - intersection)
        last_measurements = {"outline_correlation": round(float(score), 3), "mask_iou": round(overlap, 3)}
        # Affine fitting can absorb shape changes. Require stronger overlap for it.
        required_overlap = .94 if adaptive else (.89 if motion == cv.MOTION_EUCLIDEAN else .92)
        if overlap < required_overlap:
            continue

        interior = cv.erode(common, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) > 0
        if np.count_nonzero(interior) < 1000:
            continue
        aligned = cv.warpPerspective(current, transform, size)
        a = reference[interior].astype(np.float32)
        b = aligned[interior].astype(np.float32)
        a_spread = np.percentile(a, 80) - np.percentile(a, 20)
        b_spread = np.percentile(b, 80) - np.percentile(b, 20)
        gain = float(np.clip(a_spread / max(b_spread, 1), 0.78, 1.28)) if min(a_spread, b_spread) >= 12 else 1.0
        offset = float(np.median(a - b))
        delta = a - gain * (b - np.median(b)) - np.median(a)
        # Ignore a global exposure shift, then require most of the surface to agree.
        if abs(offset) <= 42 and np.percentile(np.abs(delta), 82) <= (12 if adaptive else 16):
            label = "Uyarlamalı nesne sınırı" if adaptive else ("Nesne sınırı" if motion == cv.MOTION_EUCLIDEAN else "Nesne sınırı (afin)")
            if best is None or overlap > best[0] + 0.025:
                best = (overlap, transform, label)
            if overlap >= 0.96:
                break
            continue
        last_measurements["surface_residual_p82"] = round(float(np.percentile(np.abs(delta), 82)), 1)
    if best is not None:
        _, transform, label = best
        return transform, 0, label
    raise RetakeRequired(message, diagnostics=last_measurements)


def refine_planar_outline(reference, current, reference_mask, current_mask, transform):
    """Use four well-defined planar corners when an affine fit misses perspective."""
    def corners(mask):
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv.contourArea)
        hull = cv.convexHull(contour)
        if cv.contourArea(contour) < .985*cv.contourArea(hull):
            return None
        quad = cv.approxPolyDP(hull, .018*cv.arcLength(hull, True), True)
        if len(quad) != 4 or not cv.isContourConvex(quad):
            return None
        points = quad.reshape(4,2).astype(np.float32)
        angles = np.arctan2(points[:,1]-points[:,1].mean(),points[:,0]-points[:,0].mean())
        points = points[np.argsort(angles)]
        if cv.contourArea(points, oriented=True) < 0:
            points = points[::-1].copy()
        return points

    target, source = corners(reference_mask), corners(current_mask)
    if target is None or source is None:
        return transform, False
    projected = cv.perspectiveTransform(source.reshape(-1,1,2), transform).reshape(4,2)
    source = min((np.roll(source, shift, axis=0) for shift in range(4)),
                 key=lambda points: np.linalg.norm(cv.perspectiveTransform(points.reshape(-1,1,2), transform).reshape(4,2)-target))
    def distortion(points):
        return np.linalg.norm(points[0]+points[2]-points[1]-points[3])/max(1,np.linalg.norm(points[0]-points[2]))
    if abs(distortion(source)-distortion(target)) < .035:
        return transform, False
    refined = cv.getPerspectiveTransform(source, target)
    if not np.isfinite(refined).all():
        return transform, False
    size = reference.shape[::-1]
    old_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
    new_mask = cv.warpPerspective(current_mask, refined, size, flags=cv.INTER_NEAREST)
    old_iou = cv.countNonZero(reference_mask & old_mask)/max(1,cv.countNonZero(reference_mask | old_mask))
    new_iou = cv.countNonZero(reference_mask & new_mask)/max(1,cv.countNonZero(reference_mask | new_mask))
    if new_iou < max(.94, old_iou+.025):
        return transform, False
    safe = cv.erode(reference_mask & new_mask, np.ones((11,11),np.uint8))>0
    if np.count_nonzero(safe)<1600:
        return transform, False
    aligned = cv.warpPerspective(current, refined, size)
    a,b = reference[safe].astype(np.float32),aligned[safe].astype(np.float32)
    gain = np.clip((np.percentile(a,85)-np.percentile(a,15))/max(1,np.percentile(b,85)-np.percentile(b,15)),.75,1.33)
    residual = a-gain*(b-np.median(b))-np.median(a)
    if np.percentile(np.abs(residual),80)>12:
        return transform, False
    return refined, True


def refine_outline_alignment(reference, current, reference_mask, current_mask, transform):
    """Refine an outline fit using the unchanged interior, with a small projective correction."""
    size = reference.shape[::-1]
    aligned = cv.warpPerspective(current, transform, size)
    old_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
    common = reference_mask & old_mask
    valid = cv.erode(common, np.ones((9, 9), np.uint8)) > 0
    if np.count_nonzero(valid) < 1600:
        return transform, False

    def residual(image):
        a = reference[valid].astype(np.float32)
        b = image[valid].astype(np.float32)
        spread_a = np.percentile(a, 85) - np.percentile(a, 15)
        spread_b = np.percentile(b, 85) - np.percentile(b, 15)
        gain = np.clip(spread_a/max(spread_b, 1), .75, 1.33)
        return a - gain*(b - np.median(b)) - np.median(a)

    initial_error = residual(aligned)
    initial_p80 = np.percentile(np.abs(initial_error), 80)
    if initial_p80 < 5:
        return transform, False
    reliable = np.zeros_like(common)
    reliable[valid] = np.uint8(np.abs(initial_error) <= max(25, 2.5*initial_p80))*255
    if cv.countNonZero(reliable) < .80*np.count_nonzero(valid):
        return transform, False
    x, y, w, h = cv.boundingRect(reference_mask)
    corners = np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]).reshape(-1,1,2)
    try:
        score, correction = cv.findTransformECC(
            reference, aligned, np.eye(3, dtype=np.float32), cv.MOTION_HOMOGRAPHY,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 65, 1e-5), reliable, 5,
        )
        inverse = np.linalg.inv(correction)
    except (cv.error, np.linalg.LinAlgError):
        return transform, False
    if score < .94 or not np.isfinite(inverse).all():
        return transform, False
    projected = cv.perspectiveTransform(corners, inverse)
    displacement = np.linalg.norm(projected.reshape(-1,2)-corners.reshape(-1,2),axis=1)
    if (not np.isfinite(projected).all() or not cv.isContourConvex(projected)
            or cv.contourArea(projected, oriented=True) <= 0 or np.max(displacement) > .11*max(w,h)):
        return transform, False
    refined = inverse @ transform
    new_mask = cv.warpPerspective(current_mask, refined, size, flags=cv.INTER_NEAREST)
    old_iou = cv.countNonZero(common)/max(1,cv.countNonZero(reference_mask | old_mask))
    new_iou = cv.countNonZero(reference_mask & new_mask)/max(1,cv.countNonZero(reference_mask | new_mask))
    if new_iou < old_iou-.025 or np.mean(new_mask[valid]>0)<.97:
        return transform, False
    corrected = cv.warpPerspective(current, refined, size)
    corrected_p80 = np.percentile(np.abs(residual(corrected)),80)
    if corrected_p80 > min(15, .80*initial_p80):
        return transform, False
    return refined, True


def register(reference, current, reference_mask, current_mask, *, similarity=False, robust_group=False, support_mask=None, adaptive=False):
    if reference.shape == current.shape and np.array_equal(reference, current):
        return np.eye(3), 0

    if adaptive:
        # Local contrast makes weak but repeatable surface texture more usable.
        enhanced = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ref_features, cur_features = enhanced.apply(reference), enhanced.apply(current)
        texture = min(float(np.std(reference[reference_mask > 0])), float(np.std(current[current_mask > 0])))
        contrast = float(np.clip(texture / 1800, .012, .03))
        detector = cv.SIFT_create(nfeatures=2600, contrastThreshold=contrast)
        radius = max(3, min(9, int(round(np.sqrt(min(cv.countNonZero(reference_mask), cv.countNonZero(current_mask))) * .035)) | 1))
        interior = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius, radius))
    else:
        detector = cv.SIFT_create(nfeatures=500 if robust_group else 2200)
        ref_features, cur_features = reference, current
        interior = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    before_points, before_descriptors = detector.detectAndCompute(
        ref_features, cv.erode(reference_mask, interior)
    )
    after_points, after_descriptors = detector.detectAndCompute(
        cur_features, cv.erode(current_mask, interior)
    )
    message = "Yeterli güvenilir özellik eşleşmesi bulunamadı."
    if before_descriptors is None or after_descriptors is None:
        raise RetakeRequired(message)

    matcher = cv.BFMatcher(cv.NORM_L2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(before_descriptors, after_descriptors)}
    # A plain surface may leave a descriptor with fewer than two neighbours.
    good = [
        pair[0] for pair in matcher.knnMatch(after_descriptors, before_descriptors, k=2)
        if len(pair) == 2 and pair[0].distance < (0.73 if robust_group else 0.76) * pair[1].distance
        and (robust_group or reverse.get(pair[0].trainIdx) == pair[0].queryIdx)
    ]
    if len(good) < (24 if robust_group else 7 if similarity else 12):
        raise RetakeRequired(message)

    source = np.float32([after_points[match.queryIdx].pt for match in good])
    target = np.float32([before_points[match.trainIdx].pt for match in good])
    if similarity:
        partial, consensus = cv.estimateAffinePartial2D(source, target, method=cv.RANSAC, ransacReprojThreshold=3.0)
        transform = None if partial is None else np.vstack((partial, [0, 0, 1]))
    else:
        transform, consensus = cv.findHomography(
            source, target, cv.USAC_MAGSAC if robust_group else cv.RANSAC, 3.0
        )
    if transform is None or consensus is None or not np.isfinite(transform).all():
        raise RetakeRequired(message)
    accepted = consensus.ravel().astype(bool)
    inliers = int(accepted.sum())
    minimum = 26 if robust_group else 6 if similarity else 10
    ratio = 0.44 if robust_group else 0.72 if similarity else 0.58
    if inliers < minimum or inliers / len(good) < ratio:
        raise RetakeRequired(message)

    for points, mask in ((source, current_mask), (target, reference_mask)):
        hull_area = cv.contourArea(cv.convexHull(points[accepted]))
        if hull_area < cv.countNonZero(mask) * (0.11 if similarity or robust_group else 0.075):
            raise RetakeRequired("Eşleşmeler nesnenin küçük bir bölümünde toplandı.")

    x, y, width, height = cv.boundingRect(current_mask)
    corners = np.float32([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
    projected = cv.perspectiveTransform(corners.reshape(-1, 1, 2), transform)
    _, _, ref_width, ref_height = cv.boundingRect(reference_mask)
    area_ratio = cv.contourArea(projected, oriented=True) / (ref_width * ref_height)
    if not np.isfinite(projected).all() or not cv.isContourConvex(projected) or not 0.45 <= area_ratio <= 1.9:
        raise RetakeRequired(message)
    if adaptive:
        size = reference.shape[::-1]
        aligned_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
        common = reference_mask & aligned_mask
        interior = cv.erode(common, np.ones((9, 9), np.uint8)) > 0
        if np.count_nonzero(interior) < 1600:
            raise RetakeRequired(message)
        aligned = cv.warpPerspective(current, transform, size)
        old = reference[interior].astype(np.float32)
        new = aligned[interior].astype(np.float32)
        old_spread = np.percentile(old, 85) - np.percentile(old, 15)
        new_spread = np.percentile(new, 85) - np.percentile(new, 15)
        gain = np.clip(old_spread/max(new_spread, 1), .75, 1.33)
        error = old - gain*(new-np.median(new)) - np.median(old)
        if np.percentile(np.abs(error), 80) > 22:
            raise RetakeRequired("Ek özellik eşleşmeleri yüzey görünümüyle yeterince uyuşmadı.")
    if support_mask is not None:
        support_hull = cv.convexHull(np.rint(target[accepted]).astype(np.int32))
        cv.fillConvexPoly(support_mask, support_hull, 255)
    return transform, inliers


def register_almost_identical(reference, current, reference_mask, current_mask):
    """Recover small shifts in re-encoded, identically framed screenshots."""
    message = "Ekran görüntülerindeki ortak detaylar yeterince uyuşmadı."
    if reference.shape != current.shape:
        raise RetakeRequired(message)
    x, y, width, height = cv.boundingRect(reference_mask)
    template = reference[y:y+height, x:x+width]
    if template.std() < 18:
        raise RetakeRequired(message)
    response = cv.matchTemplate(current, template, cv.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv.minMaxLoc(response)
    if score < .87 or max(abs(u - x), abs(v - y)) > .15 * max(reference.shape):
        raise RetakeRequired(message)
    initial = np.float32([[1, 0, x-u], [0, 1, y-v], [0, 0, 1]])
    size = reference.shape[::-1]
    moved = cv.warpPerspective(current, initial, size)
    field = cv.dilate(reference_mask, np.ones((9, 9), np.uint8))
    try:
        score, correction = cv.findTransformECC(
            reference, moved, np.eye(2, 3, dtype=np.float32), cv.MOTION_AFFINE,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 60, 1e-5), field, 5,
        )
    except cv.error as error:
        raise RetakeRequired(message) from error
    if not np.isfinite(correction).all() or score < .90:
        raise RetakeRequired(message)
    if np.max(np.abs(correction[:, :2] - np.eye(2))) > .07 or np.max(np.abs(correction[:, 2])) > 16:
        raise RetakeRequired(message)
    if score < .96:
        # A small new mark may lower ECC even when the rest of the surface
        # agrees. Refine using distributed, unchanged pixels; the original
        # images and full common mask remain available to damage detection.
        preliminary = cv.warpAffine(moved, correction, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        residual = reference.astype(np.float32) - preliminary.astype(np.float32)
        residual -= np.median(residual[field > 0])
        outliers = cv.dilate(np.uint8(np.abs(residual) > 22)*255, np.ones((5, 5), np.uint8))
        reliable = cv.bitwise_and(field, cv.bitwise_not(outliers))
        if cv.countNonZero(reliable) < .78*cv.countNonZero(field):
            raise RetakeRequired(message)
        input_mask = cv.warpAffine(reliable, correction, size, flags=cv.INTER_NEAREST)
        try:
            score, correction = cv.findTransformECC(
                reference, moved, correction, cv.MOTION_AFFINE,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 60, 1e-5), input_mask, 5,
            )
        except cv.error as error:
            raise RetakeRequired(message) from error
        if not np.isfinite(correction).all() or score < .96:
            raise RetakeRequired(message)
        if np.max(np.abs(correction[:, :2] - np.eye(2))) > .07 or np.max(np.abs(correction[:, 2])) > 16:
            raise RetakeRequired(message)
    transform = np.vstack((cv.invertAffineTransform(correction), [0, 0, 1])) @ initial
    warped_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
    common = cv.bitwise_and(reference_mask, warped_mask)
    valid = cv.erode(common, np.ones((5, 5), np.uint8)) > 0
    if np.count_nonzero(valid) < 2400:
        raise RetakeRequired(message)
    aligned = cv.warpPerspective(current, transform, size)
    delta = reference[valid].astype(np.float32) - aligned[valid].astype(np.float32)
    if np.percentile(np.abs(delta - np.median(delta)), 80) > 15:
        raise RetakeRequired(message)
    return transform, 0


def compact_surface_changes(before, after, valid):
    # A puncture or crushed patch can be wider than the narrow-ridge filter.
    # Demand a new local boundary as well as a consistent interior change.
    residual = before.astype(np.float32) - after.astype(np.float32)
    residual -= np.median(residual[valid])
    cutoff = max(19.0, 3.6 * float(np.percentile(np.abs(residual[valid]), 75)))
    gradient_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    old_gradient = cv.morphologyEx(before, cv.MORPH_GRADIENT, gradient_kernel)
    new_gradient = cv.morphologyEx(after, cv.MORPH_GRADIENT, gradient_kernel)
    new_boundary = (new_gradient >= 12) & (cv.subtract(new_gradient, old_gradient) >= 6)
    output = np.zeros_like(after)
    valid_area = np.count_nonzero(valid)
    for direction in (1, -1):
        changed = np.uint8(valid & (direction * residual >= cutoff)) * 255
        changed = cv.morphologyEx(changed, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv.findContours(changed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv.contourArea(contour)
            _, _, width, height = cv.boundingRect(contour)
            if not max(48, valid_area * 0.00055) <= area <= valid_area * 0.065 or min(width, height) < 8:
                continue
            perimeter = cv.arcLength(contour, True)
            polygon = cv.approxPolyDP(contour, 0.035 * perimeter, True)
            (_, _), (rect_width, rect_height), _ = cv.minAreaRect(contour)
            if len(polygon) == 4 and area >= 0.80 * rect_width * rect_height:
                continue
            boundary = np.zeros_like(after)
            cv.drawContours(boundary, [contour], -1, 255, 5)
            boundary = (boundary > 0) & valid
            if np.count_nonzero(boundary & new_boundary) >= max(18, 0.19 * np.count_nonzero(boundary)):
                cv.drawContours(output, [contour], -1, 255, cv.FILLED)
    return output


def contour_losses(reference_mask, aligned_mask, before_gray, after_gray, common):
    # Ignore the thin registration rim and look for localized, deep losses.
    missing_depth = cv.distanceTransform(cv.bitwise_not(aligned_mask), cv.DIST_L2, 5)
    loss = np.uint8((reference_mask > 0) & (missing_depth >= 4)) * 255
    count, labels, stats, _ = cv.connectedComponentsWithStats(loss)
    mask = np.zeros_like(reference_mask)
    reference_area = cv.countNonZero(reference_mask)
    delta = before_gray.astype(np.int16) - after_gray.astype(np.int16)
    exposure = np.median(delta[common > 0])
    visible_change = np.abs(delta - exposure) >= 19
    for number in range(1, count):
        _, _, width, height, area = stats[number]
        pixels = labels == number
        if (min(width, height) >= 7 and max(width, height) <= 4.5 * min(width, height)
                and max(26, reference_area * 0.00024) <= area <= reference_area * 0.032
                and float(missing_depth[pixels].max()) >= 6.0
                and np.count_nonzero(visible_change & pixels) >= 0.57 * area):
            mask[pixels] = 255

    # A tear can be long and only a few pixels wide. Compare local inward
    # recesses separately so they do not merge with a perspective-shifted rim.
    notch_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (29, 29))
    old_notches = cv.subtract(cv.morphologyEx(reference_mask, cv.MORPH_CLOSE, notch_kernel), reference_mask)
    new_notches = cv.subtract(cv.morphologyEx(aligned_mask, cv.MORPH_CLOSE, notch_kernel), aligned_mask)
    known_recess = cv.dilate(old_notches, np.ones((9, 9), np.uint8))
    new_notches = np.uint8((new_notches > 0) & (reference_mask > 0) & (known_recess == 0))
    count, labels, stats, _ = cv.connectedComponentsWithStats(new_notches)
    for number in range(1, count):
        _, _, width, height, area = stats[number]
        if max(width, height) < 12 or not max(35, reference_area * 0.00033) <= area <= reference_area * 0.018:
            continue
        pixels = labels == number
        if (np.percentile(missing_depth[pixels], 90) >= 2.0
                and np.count_nonzero(visible_change & pixels) >= 0.67 * area):
            mask[pixels] = 255
    return mask


def fine_line_changes(before, after, valid, appearance):
    """Find new thin ridges at two scales, accounting for small registration offsets."""
    nearby = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    response = np.zeros_like(before)
    for operation in (cv.MORPH_BLACKHAT, cv.MORPH_TOPHAT):
        for width in (5, 9):
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
            previous = cv.morphologyEx(before, operation, kernel)
            current = cv.morphologyEx(after, operation, kernel)
            change = cv.subtract(current, cv.dilate(previous, nearby))
            response = cv.max(response, change)
    cutoff = max(13, 4 * float(np.percentile(response[valid], 85)))
    seeds = np.uint8(valid & (appearance == 0) & (response >= cutoff)) * 255
    joined = cv.morphologyEx(seeds, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    output = np.zeros_like(before)
    for index in range(1, count):
        if stats[index, cv.CC_STAT_AREA] < 26:
            continue
        pixels = labels == index
        if np.count_nonzero(pixels & (seeds != 0)) < 24:
            continue
        (_, _), (width, height), _ = cv.minAreaRect(cv.findNonZero(np.uint8(pixels)))
        short, long = sorted((width, height))
        if 22 <= long and 1 <= short <= 11 and long >= 3.5 * short:
            output[pixels] = 255
    return output


def describe_findings(grouped, missing, patches, lines):
    contours, _ = cv.findContours(grouped, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    findings = []
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        selection = np.zeros((height, width), dtype=np.uint8)
        cv.drawContours(selection, [contour - np.array([x, y], dtype=np.int32)], -1, 255, cv.FILLED)
        evidence = []
        for kind, mask in (("Kenar kaybı", missing), ("Yüzey bozulması", patches), ("İnce çizik veya çatlak", lines)):
            count = cv.countNonZero(cv.bitwise_and(selection, mask[y:y + height, x:x + width]))
            evidence.append((kind, count))
        (_, _), sizes, _ = cv.minAreaRect(contour)
        short, long = sorted(sizes)
        kind, pixels = max(evidence, key=lambda item: item[1])
        if evidence[0][1] >= max(24, pixels * 0.25):
            kind, pixels = evidence[0]
        elif long >= 2.8 * max(short, 1) and evidence[2][1] >= max(18, pixels * 0.15):
            kind, pixels = evidence[2]
        elif not pixels:
            kind = "Yerel yapısal değişim"
        findings.append(Finding(kind, (x, y, width, height), max(1, round(max(sizes))), pixels))
    paired = sorted(zip(findings, contours), key=lambda item: (item[0].box[1], item[0].box[0]))
    return tuple(finding for finding, _ in paired), [contour for _, contour in paired]


def structural_candidates(before, after, common, analysis_mask):
    """Find new narrow dark ridges and nearby pairs of displaced edges."""
    valid = analysis_mask > 0
    old_pixels = before[valid]
    new_pixels = after[valid]
    low_old, high_old = np.percentile(old_pixels, (15, 85))
    low_new, high_new = np.percentile(new_pixels, (15, 85))
    gain = np.clip((high_old - low_old) / max(high_new - low_new, 1), 0.75, 1.33)
    offset = np.median(old_pixels) - gain * np.median(new_pixels)
    after = np.clip(after.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    before = cv.bitwise_and(before, before, mask=common)
    after = cv.bitwise_and(after, after, mask=common)
    before_smooth = cv.GaussianBlur(before, (5, 5), 0)
    after_smooth = cv.GaussianBlur(after, (5, 5), 0)

    before_edges = cv.Canny(before_smooth, 34, 85)
    after_edges = cv.Canny(after_smooth, 34, 85)
    before_edges[~valid] = 0
    after_edges[~valid] = 0
    edge_distance = cv.distanceTransform(cv.bitwise_not(before_edges), cv.DIST_L2, 5)
    reverse_distance = cv.distanceTransform(cv.bitwise_not(after_edges), cv.DIST_L2, 5)
    appeared = np.where((after_edges > 0) & (edge_distance >= 3.5), 255, 0).astype(np.uint8)
    disappeared = np.where((before_edges > 0) & (reverse_distance >= 3.5), 255, 0).astype(np.uint8)

    edge_neighborhood = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    old_edge_nearby = cv.dilate(disappeared, edge_neighborhood) > 0
    difference = cv.absdiff(before_smooth, after_smooth)
    locally_changed = cv.dilate(difference, np.ones((5, 5), np.uint8)) >= 27
    shifted = (appeared > 0) & old_edge_nearby & locally_changed

    ridge_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
    dark_before = cv.morphologyEx(before_smooth, cv.MORPH_BLACKHAT, ridge_kernel)
    dark_after = cv.morphologyEx(after_smooth, cv.MORPH_BLACKHAT, ridge_kernel)
    new_ridge = (cv.subtract(dark_after, dark_before) >= 24) & (dark_after >= 35)
    new_ridge &= cv.dilate(appeared, np.ones((7, 7), np.uint8)) > 0

    # Broad one-direction intensity changes are weak structural evidence.
    # Exclude their borders too, where a sticker can resemble displaced edges.
    broad_before = cv.GaussianBlur(before_smooth, (0, 0), 5).astype(np.int16)
    broad_after = cv.GaussianBlur(after_smooth, (0, 0), 5).astype(np.int16)
    intensity_change = broad_after - broad_before
    broad_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    appearance = np.zeros_like(common)
    for condition in (intensity_change > 29, intensity_change < -45):
        patch = np.where(valid & condition, 255, 0).astype(np.uint8)
        patch = cv.morphologyEx(patch, cv.MORPH_OPEN, broad_kernel)
        appearance = cv.bitwise_or(appearance, patch)
    appearance = cv.dilate(appearance, cv.getStructuringElement(cv.MORPH_ELLIPSE, (19, 19)))
    signals = np.where(valid & (appearance == 0) & (shifted | new_ridge), 255, 0).astype(np.uint8)
    grouped = cv.morphologyEx(signals, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grouped = cv.dilate(grouped, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    grouped = cv.bitwise_and(grouped, analysis_mask)
    count, labels, stats, _ = cv.connectedComponentsWithStats(grouped)
    marked = np.zeros_like(common)
    common_area = cv.countNonZero(analysis_mask)
    for index in range(1, count):
        _, _, width, height, area = stats[index]
        if area < max(90, common_area * 0.0016) or max(width, height) < 19:
            continue
        region = np.where(labels == index, 255, 0).astype(np.uint8)
        if cv.countNonZero(cv.bitwise_and(region, signals)) < 24:
            continue
        marked[labels == index] = 255
    patches = compact_surface_changes(before_smooth, after_smooth, valid)
    fine = fine_line_changes(before_smooth, after_smooth, valid, appearance)
    lines = cv.bitwise_or(fine, cv.bitwise_and(marked, cv.dilate(np.uint8(new_ridge) * 255, np.ones((5, 5), np.uint8))))
    marked = cv.bitwise_and(cv.bitwise_or(cv.bitwise_or(marked, patches), fine), analysis_mask)
    if cv.countNonZero(marked) / common_area > 0.14:
        raise RetakeRequired("Yüzeyin büyük bölümü değişmiş görünüyor. Işık farkı ile yaygın fiziksel değişim otomatik olarak ayrılamadı.")
    return marked, patches, lines


def explains_local_shift(before, after, finding) -> bool:
    """Detect a shifted copy of existing texture without warping the object."""
    if finding.kind == "Kenar kaybı":
        return False
    x, y, w, h = finding.box
    context, search_radius = 17, 25
    left, top, right, bottom = x - context, y - context, x + w + context, y + h + context
    height, width = before.shape
    if min(left, top) < search_radius or right + search_radius > width or bottom + search_radius > height:
        return False
    template = before[top:bottom, left:right]
    if template.std() < 7:
        return False
    radius = search_radius
    search = after[top-radius:bottom+radius, left-radius:right+radius]
    similarity = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    _, score, _, (sx, sy) = cv.minMaxLoc(similarity)
    dx, dy = sx - radius, sy - radius
    if score < 0.85 or score - similarity[radius, radius] < 0.20 or max(abs(dx), abs(dy)) < 5:
        return False
    reference = before[y:y+h, x:x+w].astype(np.float32)
    zero = reference - after[y:y+h, x:x+w]
    shifted = reference - after[y+dy:y+dy+h, x+dx:x+dx+w]
    error = float(np.percentile(np.abs(zero - np.median(zero)), 85))
    local = float(np.percentile(np.abs(shifted - np.median(shifted)), 85))
    return error >= 24 and local <= min(37, 0.65 * error)


def texture_persists(before, after, finding):
    """Broad shading changes on the same textured surface are uncertain."""
    if finding.kind not in ("Yüzey bozulması", "Yerel yapısal değişim"):
        return False
    x,y,w,h = finding.box
    left,top = max(0,x-8),max(0,y-8)
    right,bottom = min(before.shape[1],x+w+8),min(before.shape[0],y+h+8)
    a,b = before[top:bottom,left:right],after[top:bottom,left:right]
    if min(a.shape) < 16 or min(a.std(),b.std()) < 20:
        return False
    correlation = float(cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED)[0,0])
    if correlation < .91:
        return False
    edges_a,edges_b = [cv.Canny(cv.GaussianBlur(q,(3,3),0),25,65) for q in (a,b)]
    if cv.countNonZero(edges_a) < 60 or cv.countNonZero(edges_b) < 60:
        return False
    old_distance = cv.distanceTransform(cv.bitwise_not(edges_a),cv.DIST_L2,5)
    new_distance = cv.distanceTransform(cv.bitwise_not(edges_b),cv.DIST_L2,5)
    old_missing = np.count_nonzero((edges_a>0)&(new_distance>3))/cv.countNonZero(edges_a)
    new_appeared = np.count_nonzero((edges_b>0)&(old_distance>3))/cv.countNonZero(edges_b)
    return old_missing <= .10 and new_appeared <= .35


def check_look_alikes(novelty, findings, contours, diagnostics, before, after, before_mask, after_mask,
                      inspected, cover, frame, rough):
    """Let the look-alike map confirm, replace or add to the candidates of the edge rules."""
    grays = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in (before, after)]
    shift = viewpoint_shift(*grays, before_mask, after_mask)
    diagnostics["viewpoint_shift"] = round(shift, 2)
    moved = rough or shift >= VIEW_CHANGE
    side = max(cv.boundingRect(before_mask | after_mask)[2:]) * 1.14

    def filled(contour):
        region = np.zeros_like(before_mask)
        cv.drawContours(region, [contour], -1, 255, cv.FILLED)
        return region

    kept, dropped = [], []
    for finding, contour in zip(findings, contours):
        region = filled(contour)
        # A long rim fragment must not borrow the score of a change elsewhere in its bounding box.
        around = (cv.dilate(region, np.ones((13, 13), np.uint8)) > 0) & (after_mask > 0)
        score = float(np.max(novelty, initial=0, where=around))
        if finding.kind == "Kenar kaybı" and finding.extent_px > RIM_STRIP * cv.distanceTransform(region, cv.DIST_L2, 5).max():
            score = float(np.median(novelty[region > 0]))  # A strip along the rim is leftover misalignment.
        if score >= (KEEP_SCORE if moved else STILL_SCORE):
            kept.append((replace(finding, novelty=round(score, 1)), contour, region))
        else:
            dropped.append(contour)

    interior = cv.erode(inspected, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)), borderValue=0)
    covered = cv.dilate(cover, np.ones((9, 9), np.uint8))
    detail = None if moved else fine_change(before, after, before_mask & after_mask & frame)
    reach = np.ones((2 * round(.02 * side) + 1,) * 2, np.uint8)
    added, shadows = [], []
    for contour in novel_regions(novelty, interior, side):
        region = filled(contour)
        area = cv.countNonZero(region)
        if cv.countNonZero(region & covered) >= .15 * area:
            continue
        if detail is not None and np.percentile(detail[region > 0], 95) < FINE_CHANGE:
            continue  # Soft shading in the same view is left to the damage model.
        if moved and is_table_shadow(after, after_mask, region):
            shadows.append(region)
            continue
        nearby = cv.dilate(region, reach)
        same = [item for item in kept if cv.countNonZero(nearby & item[2])]
        if same and not moved:
            seen = cv.boundingRect(np.maximum.reduce([item[2] for item in same]))
            if max(seen[2:]) >= WHOLE_SHARE * max(cv.boundingRect(contour)[2:]):
                continue  # The edge rules drew this change more precisely than the map can.
        # After a view change the edge rules see fragments; the map outlines the whole change.
        kept = [item for item in kept if not any(item is other for other in same)]
        short, long = sorted(cv.minAreaRect(contour)[1])
        kind = "İnce çizik veya çatlak" if long >= 3.5 * max(short, 1) else NEW_KIND if moved or same else "Yüzey bozulması"
        if any(item[0].kind == "Kenar kaybı" for item in same):
            kind = "Kenar kaybı"
        added.append((Finding(kind, cv.boundingRect(contour), max(1, round(long)), area,
                              novelty=round(float(novelty[region > 0].max()), 1)), contour, region))
    known = covered.copy()
    for region in (*shadows, *(item[2] for item in (*kept, *added))):
        known |= region
    doubtful = []
    for contour in novel_regions(novelty, interior, side, CHECK_SCORE):
        region = filled(contour)
        if not cv.countNonZero(region & known) and not is_table_shadow(after, after_mask, region):
            doubtful.append((float(novelty[region > 0].max()), cv.boundingRect(contour)))
    diagnostics["check_again_boxes"] = [box for _, box in sorted(doubtful, reverse=True)]
    diagnostics["look_alike_added_regions"] = len(added)
    if shadows:
        diagnostics["shadow_regions"] = len(shadows)
    kept += added
    # Table slips into the outline only where both look alike. A torn edge is never excused this way.
    on_table = [False] * len(kept)
    if diagnostics.get("similar_background"):
        on_table = [table and item[0].kind != "Kenar kaybı" for item, table in
                    zip(kept, lies_on_table(before, before_mask, [item[2] for item in kept]))]
    if any(on_table):
        diagnostics["table_regions"] = sum(on_table)
        dropped += [item[1] for item, table in zip(kept, on_table) if table]
        kept = [item for item, table in zip(kept, on_table) if not table]
    return tuple(item[0] for item in kept), [item[1] for item in kept], dropped


RIM_STRIP = 14  # Length of an edge loss relative to its half thickness; torn corners are far more compact.
WHOLE_SHARE = .5  # Edge fragments shorter than this share of a new region show only a part of it.
NEW_KIND = "Yeni iz veya eklenen parça"  # The map sees that something is new, not whether it is dirt, a patch or a dent.
OVERLAY_KIND = "Örtülme veya ek malzeme"
PATCH_METHOD = "Yüzey parçası eşleştirme"


def rectangular_cover_candidate(before, after, common):
    """Look for a new solid, straight-sided surface over the shared object."""
    valid = common > 0
    area = cv.countNonZero(common)
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32) for image in (before, after)]
    delta = new - old
    residual = np.linalg.norm(delta - np.median(delta[valid], axis=0), axis=2)
    changed = np.uint8(valid & (residual >= 24)) * 255
    changed = cv.morphologyEx(changed, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    joined = cv.morphologyEx(changed, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    contours, _ = cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    distances = [
        cv.distanceTransform(cv.bitwise_not(cv.Canny(cv.cvtColor(image, cv.COLOR_BGR2GRAY), 25, 65)), cv.DIST_L2, 5)
        for image in (before, after)
    ]
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        contour_area = cv.contourArea(contour)
        if not max(600, .085 * area) <= contour_area <= .65 * area:
            continue
        quad = cv.approxPolyDP(contour, .035 * cv.arcLength(contour, True), True)
        if len(quad) != 4 or not cv.isContourConvex(quad):
            continue
        width, height = cv.minAreaRect(quad)[1]
        if min(width, height) < 25 or max(width, height) > 3.5 * min(width, height):
            continue
        if contour_area < .78 * width * height:
            continue
        vertices = quad.reshape(4, 2)
        sides = np.roll(vertices, -1, axis=0) - vertices
        lengths = np.linalg.norm(sides, axis=1)
        if np.max(np.abs(np.sum(sides * np.roll(sides, -1, axis=0), axis=1) /
                         (lengths * np.roll(lengths, -1)))) > .35:
            continue
        patch = np.zeros_like(common)
        cv.fillConvexPoly(patch, quad, 255)
        patch_pixels = patch > 0
        if np.mean(valid[patch_pixels]) < .88 or np.mean(changed[patch_pixels] > 0) < .58:
            continue
        supported_sides = 0
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            points = np.rint(start + (end - start) * np.linspace(.1, .9, 50)[:, None]).astype(int)
            x, y = points.T
            new_edge = distances[1][y, x] <= 4
            if np.mean(new_edge) >= .65 and np.mean(new_edge & (distances[0][y, x] > 4)) >= .20:
                supported_sides += 1
        if supported_sides < 2:
            continue
        box = cv.boundingRect(quad)
        chroma = np.median(new[patch_pixels, 1:] - 128, axis=0)
        finding = Finding(OVERLAY_KIND, box, max(box[2:]), int(cv.countNonZero(changed & patch)),
                          tuple(map(float, chroma)))
        return finding, cv.dilate(patch, np.ones((9, 9), np.uint8))
    return None, np.zeros_like(common)


def overlay_candidates(before, after, reference_mask, aligned_mask, common, limited):
    """Look for small new chromatic material on otherwise uncolored surfaces."""
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32) for image in (before, after)]
    old_chroma = np.linalg.norm(old[:, :, 1:] - 128, axis=2)
    new_chroma = np.linalg.norm(new[:, :, 1:] - 128, axis=2)
    neighborhood = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    old_color_nearby = cv.dilate(old_chroma, neighborhood)
    bright_surface = cv.blur(new[:, :, 0], (19, 19))
    near_object = cv.dilate(reference_mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (43, 43)))
    supported = common if limited else cv.bitwise_and(aligned_mask, near_object)
    seeds = (supported > 0) & (new_chroma >= 17) & (new_chroma - old_color_nearby >= 9) & (bright_surface >= 140)
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(seeds))
    height, width = common.shape
    results = []
    object_area = cv.countNonZero(reference_mask)
    for number in range(1, count):
        x, y, w, h, pixels = map(int, stats[number])
        if not 8 <= pixels <= min(340, object_area * .007) or min(w, h) < 2:
            continue
        pad = max(10, min(23, round(.06 * np.sqrt(object_area))))
        left, top, right, bottom = max(0, x-pad), max(0, y-pad), min(width, x+w+pad), min(height, y+h+pad)
        box = (left, top, right-left, bottom-top)
        chroma = np.median(new[labels == number, 1:] - 128, axis=0)
        results.append(Finding(OVERLAY_KIND, box, max(w, h), pixels, tuple(map(float, chroma))))
    return tuple(results)


def marked_cover_candidate(before, after, reference_mask, aligned_mask):
    """Find a compact band of newly visible blue/purple ink on a light surface."""
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.int16) for image in (before, after)]
    nearby_blue = cv.erode(old[:, :, 2], np.ones((5, 5), np.uint8))
    seed = ((new[:, :, 2] <= 126) & (new[:, :, 0] >= 100)
            & (nearby_blue - new[:, :, 2] > 5)
            & (reference_mask > 0) & (aligned_mask > 0))
    _, _, subject_width, subject_height = cv.boundingRect(reference_mask)
    kernel = (max(7, round(subject_width * .042)) | 1, 5)
    joined = cv.morphologyEx(np.uint8(seed), cv.MORPH_CLOSE, np.ones(kernel[::-1], np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    candidates = []
    for index in range(1, count):
        x, y, w, h, _ = map(int, stats[index])
        if not max(18, subject_width * .045) <= w <= subject_width * .28 or w < 2.5 * h:
            continue
        evidence = (labels == index) & seed
        pixels = int(evidence.sum())
        if pixels < max(35, w * .9):
            continue
        # The ink anchors a conservative exclusion area on the surrounding material.
        dx, dy = round(subject_width * .11), round(subject_height * .14)
        height, width = reference_mask.shape
        left, top = max(0, x - dx), max(0, y - dy)
        right, bottom = min(width, x + w + dx), min(height, y + h + dy)
        chroma = np.median(new[evidence, 1:] - 128, axis=0)
        candidates.append(Finding(OVERLAY_KIND, (left, top, right-left, bottom-top),
                                  w, pixels, tuple(map(float, chroma))))
    return max(candidates, key=lambda finding: finding.evidence_pixels, default=None)


def capture_measurements(gray: np.ndarray, mask: np.ndarray | None = None) -> dict:
    height, width = gray.shape
    usable = cv.erode(mask, np.ones((5, 5), np.uint8)) > 0 if mask is not None else None
    pixels = gray[usable] if usable is not None and np.any(usable) else gray.ravel()
    laplacian = cv.Laplacian(gray, cv.CV_32F)
    focus = laplacian[usable] if usable is not None and np.any(usable) else laplacian
    return {
        "analysis_size": [width, height],
        "measured_region": "foreground" if usable is not None and np.any(usable) else "frame",
        "sharpness_laplacian_variance": round(float(np.var(focus)), 2),
        "dark_percent": round(float(100 * np.mean(pixels <= 12)), 2),
        "bright_percent": round(float(100 * np.mean(pixels >= 245)), 2),
    }


def compare_photos(reference: np.ndarray, current: np.ndarray, *, inspect_overlays=False, use_learning=True, use_damage_learning=True, closeup=False,
                   complete_outline=True, known_outlines=None) -> Comparison:
    # known_outlines: (first mask, corrected mask) of both images, when the caller already has them.
    # GrabCut and robust registration use random initialization; make repeated
    # comparisons of identical inputs independent of earlier analyses.
    cv.setRNGSeed(0)
    original_reference, original_current = reference, current
    reference, current = trim_black_bars(reference), trim_black_bars(current)
    bars_removed = {"before": reference.shape != original_reference.shape,
                    "after": current.shape != original_current.shape}
    reference, current = resize_for_analysis(reference), resize_for_analysis(current)
    before_gray = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    after_gray = cv.cvtColor(current, cv.COLOR_BGR2GRAY)
    diagnostics = {
        "captures": {"before": capture_measurements(before_gray), "after": capture_measurements(after_gray)},
        "attempts": [],
        "black_bars_removed": bars_removed,
    }
    outlines = None
    if known_outlines is not None and any(first.shape != image.shape[:2] for (first, _), image in
                                          zip(known_outlines, (reference, current))):
        known_outlines = None
    if closeup:
        reference_mask = np.zeros_like(before_gray)
        current_mask = np.zeros_like(after_gray)
        for mask in (reference_mask,current_mask):
            inset = max(8, round(min(mask.shape)*.035))
            mask[inset:-inset,inset:-inset] = 255
        diagnostics["closeup_surface_only"] = True
    elif known_outlines is not None:
        (first_reference_mask, reference_mask), (first_current_mask, current_mask) = known_outlines
        if use_learning and not complete_outline:
            reference_mask, current_mask = [correct_outline(image, first, complete=False) for image, first in
                                            ((reference, first_reference_mask), (current, first_current_mask))]
        diagnostics["captures"].update(before=capture_measurements(before_gray, reference_mask),
                                       after=capture_measurements(after_gray, current_mask))
        outlines = (reference, first_reference_mask), (current, first_current_mask)
    else:
        try:
            reference_mask = find_product(reference, use_learning=use_learning)
        except RetakeRequired as error:
            raise RetakeRequired(f"Önce fotoğrafı: {error}", side="before", code="foreground", diagnostics=diagnostics) from error
        first_reference_mask = reference_mask
        if use_learning:
            reference_mask = correct_outline(reference, reference_mask, complete=complete_outline)
        diagnostics["captures"]["before"] = capture_measurements(before_gray, reference_mask)
        if np.array_equal(reference, current):
            first_current_mask, current_mask = first_reference_mask, reference_mask
        else:
            try:
                current_mask = find_product(current, use_learning=use_learning)
            except RetakeRequired as error:
                raise RetakeRequired(f"Sonra fotoğrafı: {error}", code="foreground", diagnostics=diagnostics) from error
            first_current_mask = current_mask
            if use_learning:
                current_mask = correct_outline(current, current_mask, complete=complete_outline)
        diagnostics["captures"]["after"] = capture_measurements(after_gray, current_mask)
        outlines = (reference, first_reference_mask), (current, first_current_mask)
    if outlines is not None:
        weakest = max(weak_border_share(*pair) for pair in outlines)
        diagnostics["similar_background"] = weakest >= SIMILAR_BACKGROUND
    clipped = not closeup and (object_reaches_frame_edge(reference, reference_mask)
                               or object_reaches_frame_edge(current, current_mask))
    if clipped:
        diagnostics["cropped_product"] = True
    height, width = reference.shape[:2]
    size = (width, height)
    ref_area = cv.countNonZero(reference_mask)
    cur_area = cv.countNonZero(current_mask)
    diagnostics.update(
        foreground_before_percent=round(100 * ref_area / reference_mask.size, 2),
        foreground_after_percent=round(100 * cur_area / current_mask.size, 2),
    )
    methods = ("Özellik eşleştirme", "Özellik eşleştirme (benzerlik)", "Özellik eşleştirme (sağlam küme)",
               "Uyarlamalı özellik eşleştirme", "Uyarlamalı özellik eşleştirme (benzerlik)", "Nesne sınırı", "Uyarlamalı nesne sınırı")
    if before_gray.shape == after_gray.shape:
        methods += ("Ekran görüntüsü hizalaması" if all(bars_removed.values()) else "Yakın kadraj hizalaması",)
    if use_learning:
        methods += (PATCH_METHOD,)  # Only reached when every classical alignment has failed.
    if closeup:
        methods = ("Yakın yüzey (özellik desteği)",)
    for method in methods:
        attempt = {"method": method}
        diagnostics["attempts"].append(attempt)
        robust = method.endswith("(sağlam küme)") or closeup
        support = np.zeros_like(reference_mask) if robust or (clipped and "özellik eşleştirme" in method.lower()) else None
        try:
            if method in ("Nesne sınırı", "Uyarlamalı nesne sınırı"):
                transform, inliers, alignment = register_outline(before_gray, after_gray, reference_mask, current_mask,
                                                                 adaptive=method.startswith("Uyarlamalı"))
                if alignment == "Nesne sınırı (afin)":
                    try:
                        alternative, _, alternate_label = register_outline(
                            before_gray, after_gray, reference_mask, current_mask, adaptive=True)
                        current_fit = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
                        alternate_fit = cv.warpPerspective(current_mask, alternative, size, flags=cv.INTER_NEAREST)
                        current_iou = cv.countNonZero(reference_mask & current_fit)/max(1,cv.countNonZero(reference_mask | current_fit))
                        alternate_iou = cv.countNonZero(reference_mask & alternate_fit)/max(1,cv.countNonZero(reference_mask | alternate_fit))
                        if alternate_iou >= current_iou + .025:
                            transform, alignment = alternative, alternate_label
                            attempt["better_rotated_outline"] = True
                    except RetakeRequired:
                        pass
                transform, planar = refine_planar_outline(before_gray, after_gray, reference_mask, current_mask, transform)
                if planar:
                    attempt["planar_refinement"] = True
                    alignment = "Nesne sınırı (perspektif)"
                else:
                    transform, corrected = refine_outline_alignment(before_gray, after_gray, reference_mask, current_mask, transform)
                    if corrected:
                        attempt["surface_refinement"] = True
            elif method in ("Ekran görüntüsü hizalaması", "Yakın kadraj hizalaması"):
                if cur_area < ref_area:
                    reverse, inliers = register_almost_identical(after_gray, before_gray, current_mask, reference_mask)
                    transform = np.linalg.inv(reverse)
                else:
                    transform, inliers = register_almost_identical(before_gray, after_gray, reference_mask, current_mask)
                alignment = method
            elif method == PATCH_METHOD:
                matched = register_patches(reference, current, reference_mask, current_mask)
                if matched is None:
                    raise RetakeRequired("Yüzey parçaları yeterince eşleşmedi.")
                transform, inliers = matched
                alignment = method
            else:
                transform, inliers = register(
                    before_gray, after_gray, reference_mask, current_mask,
                    similarity=method.endswith("(benzerlik)"), robust_group=robust, support_mask=support,
                    adaptive=method.startswith("Uyarlamalı") or closeup,
                )
                alignment = method
                if closeup and (inliers < 45 or cv.countNonZero(support) < .35 * ref_area):
                    raise RetakeRequired("Yakın yüzeyde yeterli dağılmış özellik eşleşmesi bulunamadı.")
        except RetakeRequired as error:
            attempt.update(status="rejected", reason=str(error), **error.diagnostics)
            continue
        aligned_mask = cv.warpPerspective(current_mask, transform, size, flags=cv.INTER_NEAREST)
        common = cv.bitwise_and(reference_mask, aligned_mask)
        intersection = cv.countNonZero(common)
        aligned_area = cv.countNonZero(aligned_mask)
        overlap = intersection / (ref_area + aligned_area - intersection)
        coverage = intersection / max(ref_area, aligned_area)
        containment = intersection / max(1, min(ref_area, aligned_area))
        attempt.update(mask_iou=round(overlap, 3), common_coverage=round(coverage, 3),
                       smaller_mask_coverage=round(containment, 3), matching_inliers=inliers)
        if method.startswith("Uyarlamalı özellik") and (overlap < .94 or coverage < .97):
            attempt.update(status="rejected", reason="Ek özellik eşleşmesinde nesne sınırları yeterince tutarlı değil.")
            continue
        required_iou = 0.75 if method.endswith("(benzerlik)") else 0.55
        limited = overlap < required_iou or coverage < 0.65
        # When one segmentation spills or loses a part, require strong feature
        # support and near-containment before examining only the shared area.
        screenshot = method in ("Ekran görüntüsü hizalaması", "Yakın kadraj hizalaması")
        enough_local = (inliers >= 20 or screenshot) and containment >= .88 and coverage >= .50
        if screenshot and not enough_local and containment >= .95 and coverage >= .30:
            # A nearly identical recording can have a mask that accidentally
            # includes surrounding texture. Use the smaller, compact object
            # region only after strict template alignment and containment.
            smaller = reference_mask if ref_area <= cur_area else current_mask
            x, y, w, h = cv.boundingRect(smaller)
            mask_area = cv.countNonZero(smaller)
            compact = mask_area / max(1, w*h) >= .68
            centered = abs(x+w/2-smaller.shape[1]/2) <= .22*smaller.shape[1] and abs(y+h/2-smaller.shape[0]/2) <= .22*smaller.shape[0]
            inside = min(x,y,smaller.shape[1]-x-w,smaller.shape[0]-y-h) >= 5
            enough_local = compact and centered and inside and mask_area >= .06*smaller.size
            if enough_local:
                diagnostics["mask_disagreement_recovered"] = True
        if limited and not enough_local:
            attempt.update(status="rejected", reason="Ortak nesne alanı yetersiz.")
            continue
        limited = limited or screenshot or closeup or clipped or method == PATCH_METHOD or attempt.get("planar_refinement", False)
        if support is not None:
            common = cv.bitwise_and(common, support)
            if cv.countNonZero(common) < max(2800, 0.12 * ref_area):
                attempt.update(status="rejected", reason="Yerel eşleşme alanı küçük.")
                continue
            limited = True
            coverage = cv.countNonZero(common) / max(ref_area, aligned_area)
            attempt["inspected_coverage"] = round(coverage, 3)
        attempt["status"] = "partial" if limited else "accepted"
        aligned = cv.warpPerspective(current, transform, size)
        break
    else:
        # Completed outlines can bring in a changed part that a plain product needs to be aligned without.
        if outlines is not None and use_learning and complete_outline and not all(
                np.array_equal(used, correct_outline(*pair, complete=False))
                for used, pair in zip((reference_mask, current_mask), outlines)):
            return compare_photos(original_reference, original_current, inspect_overlays=inspect_overlays,
                                  use_learning=use_learning, use_damage_learning=use_damage_learning,
                                  complete_outline=False, known_outlines=known_outlines)
        raise RetakeRequired(
            "Fotoğraflarda yeterli ortak ve güvenilir hizalama bulunamadı.",
            code="alignment", diagnostics=diagnostics,
        )

    trusted_seed = None
    if diagnostics.get("mask_disagreement_recovered"):
        refined = refine_disagreeing_masks(reference, aligned, common)
        if refined is not None:
            diagnostics["initial_common_coverage"] = round(coverage, 3)
            diagnostics["initial_common_pixels"] = cv.countNonZero(common)
            trusted_seed = common.copy()
            reference_mask, aligned_mask, common = refined
            coverage = cv.countNonZero(common) / max(cv.countNonZero(reference_mask), cv.countNonZero(aligned_mask))
            diagnostics["refined_common_pixels"] = cv.countNonZero(common)
            diagnostics["refined_mask_coverage"] = round(coverage, 3)
            # Recovered contours are approximate; do not evaluate edge losses.
            limited = True
    safe = cv.erode(common, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    if trusted_seed is not None:
        # The expanded edge is less certain than the original shared surface.
        # Retain the trusted seed and inspect new interior pixels away from the
        # reconstructed border, where cast shadows can resemble deformation.
        margin = max(19, min(37, int(round(np.sqrt(cv.countNonZero(trusted_seed)) * .25)) | 1))
        stable_interior = cv.erode(common, cv.getStructuringElement(cv.MORPH_ELLIPSE, (margin, margin)))
        original_interior = cv.erode(trusted_seed, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
        safe = cv.bitwise_and(safe, cv.bitwise_or(original_interior, stable_interior))
        diagnostics["initial_analysis_pixels"] = cv.countNonZero(original_interior)
        diagnostics["refined_analysis_pixels"] = cv.countNonZero(safe)
    if cv.countNonZero(safe) < 1600:
        raise RetakeRequired("İncelenebilen ortak alan çok küçük.", code="small_surface", diagnostics=diagnostics)
    aligned_gray = cv.cvtColor(aligned, cv.COLOR_BGR2GRAY)
    cover, cover_mask = rectangular_cover_candidate(reference, aligned, common)
    if cover is None and use_learning:
        learned = learned_cover_candidate(reference, aligned, common)
        if learned is not None:
            contour, score = learned
            cv.drawContours(cover_mask, [contour], -1, 255, cv.FILLED)
            lab = cv.cvtColor(aligned, cv.COLOR_BGR2LAB).astype(np.float32)
            chroma = np.median(lab[cover_mask > 0, 1:] - 128, axis=0)
            box = cv.boundingRect(contour)
            cover = Finding(OVERLAY_KIND, box, max(box[2:]), cv.countNonZero(cover_mask),
                            tuple(map(float, chroma)))
            cover_mask = cv.dilate(cover_mask, np.ones((9, 9), np.uint8))
            diagnostics["learned_cover_score"] = round(score, 3)
    if cover is not None:
        diagnostics["marked_cover_box"] = cover.box
        diagnostics["covered_common_percent"] = round(100 * cv.countNonZero(common & cover_mask) / cv.countNonZero(common), 2)
        safe = cv.bitwise_and(safe, cv.bitwise_not(cover_mask))
    if method == PATCH_METHOD:
        # Patch votes align to a few pixels; edge rules would mark every rim. The look-alike map decides.
        marked, patches, lines = (np.zeros_like(common) for _ in range(3))
    elif cv.countNonZero(safe) >= 1600:
        try:
            marked, patches, lines = structural_candidates(before_gray, aligned_gray, common, safe)
        except RetakeRequired as error:
            raise RetakeRequired(str(error), code="widespread_difference", diagnostics=diagnostics) from error
    else:
        diagnostics["open_surface_too_small"] = True
        marked, patches, lines = (np.zeros_like(common) for _ in range(3))
    missing = np.zeros_like(common) if limited else contour_losses(
        reference_mask, aligned_mask, before_gray, aligned_gray, common
    )
    rim_unknown = not closeup and (outline_follows_frame(reference_mask) or outline_follows_frame(current_mask))
    frame_support = cv.warpPerspective(np.full(current.shape[:2],255,np.uint8), transform, size,
                                     flags=cv.INTER_NEAREST)
    frame_interior = cv.erode(frame_support, np.ones((9,9),np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    if rim_unknown:
        diagnostics["clipped_edge_pixels_excluded"] = cv.countNonZero(missing)
        missing[:] = 0
    excluded = cv.countNonZero(missing & cv.bitwise_not(frame_interior))
    if excluded:
        diagnostics["clipped_edge_pixels_excluded"] = excluded
    missing = cv.bitwise_and(missing, cv.bitwise_not(cover_mask)) & frame_interior
    findings = cv.bitwise_or(marked, missing)
    grouped = cv.morphologyEx(findings, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    findings, contours = describe_findings(grouped, missing, patches, lines)
    rejected = 0
    uncertain = 0
    if inliers or clipped:
        accepted = []
        for finding, contour in zip(findings, contours):
            if inliers and explains_local_shift(before_gray, aligned_gray, finding):
                rejected += 1
                cv.drawContours(marked, [contour], -1, 0, cv.FILLED)
            elif clipped and texture_persists(before_gray, aligned_gray, finding):
                uncertain += 1
                cv.drawContours(marked, [contour], -1, 0, cv.FILLED)
            else:
                accepted.append((finding, contour))
        findings = tuple(finding for finding, _ in accepted)
        contours = [contour for _, contour in accepted]
    novelty = novelty_map(reference, aligned, reference_mask, aligned_mask, frame_support) if use_learning else None
    if novelty is not None:
        findings, contours, dropped = check_look_alikes(
            novelty, findings, contours, diagnostics, reference, aligned, reference_mask, aligned_mask,
            safe if limited or rim_unknown else frame_interior & aligned_mask, cover_mask, frame_support, method == PATCH_METHOD)
        rejected += len(dropped)
        for mask in (marked, missing):
            cv.drawContours(mask, dropped, -1, 0, cv.FILLED)
        added = np.zeros_like(marked)
        cv.drawContours(added, contours, -1, 255, cv.FILLED)
        marked |= added & safe
    diagnostics["local_shift_filtered_regions"] = rejected
    diagnostics["uncertain_surface_regions"] = uncertain
    if use_learning and use_damage_learning:
        annotated = []
        for finding, contour in zip(findings, contours):
            region = np.zeros_like(common)
            cv.drawContours(region, [contour], -1, 255, cv.FILLED)
            prediction = classify_damage(reference, aligned, region, reference_mask, aligned_mask)
            if prediction is not None:
                kind, score = prediction
                compatible = (
                    (kind == "Yırtılma" and finding.kind == "Kenar kaybı")
                    or (kind == "Çizik veya çatlak" and (
                        finding.kind == "İnce çizik veya çatlak"
                        or (finding.kind in ("Yüzey bozulması", "Yerel yapısal değişim") and score >= .93)
                    ))
                    or (kind == "Ezilme" and finding.kind in ("Yüzey bozulması", "Yerel yapısal değişim"))
                )
                if compatible and score >= MIN_DAMAGE_SCORE:
                    finding = replace(finding, learned_kind=kind, learned_score=round(score, 3))
            annotated.append(finding)
        findings = tuple(annotated)
        # A learned dent candidate needs a localized bright/dark pair, high
        # classifier score, and no overlap with existing structural evidence.
        # Different views of a curved 3D surface can create bright/dark pairs.
        # Only infer a new dent when the common view is close to complete and
        # the existing alignment checks did not identify local texture shifts.
        if not limited and coverage >= .95 and not rejected and cv.countNonZero(safe) >= 1600:
            for region in dent_regions(reference, aligned, common, safe):
                if cv.countNonZero(region & cv.bitwise_or(marked, missing)):
                    continue
                prediction = classify_damage(reference, aligned, region, reference_mask, aligned_mask)
                if prediction is None or prediction[0] != "Ezilme" or prediction[1] < MIN_NEW_DENT_SCORE:
                    continue
                candidates, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                contour = max(candidates, key=cv.contourArea)
                box = cv.boundingRect(contour)
                finding = Finding("Yüzey bozulması", box, max(box[2:]), cv.countNonZero(region),
                                  learned_kind="Ezilme", learned_score=round(prediction[1], 3))
                if explains_local_shift(before_gray, aligned_gray, finding):
                    continue
                findings += (finding,)
                contours.append(contour)
                marked = cv.bitwise_or(marked, region)
        diagnostics["learned_damage_findings"] = sum(finding.learned_kind is not None for finding in findings)
    only_common = cv.bitwise_and(aligned, aligned, mask=common)
    visible = common if limited else cv.bitwise_or(aligned_mask, missing)
    unmarked = cv.bitwise_and(aligned, aligned, mask=visible)
    overlay = unmarked.copy()
    cv.drawContours(overlay, contours, -1, (35, 80, 255), 2)
    if cover is not None:
        findings = findings + (cover,)
        x, y, w, h = cover.box
        cv.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (255, 210, 20), 2)
    elif inspect_overlays:
        cover = marked_cover_candidate(reference, aligned, reference_mask, aligned_mask)
        if cover is not None:
            diagnostics["marked_cover_box"] = cover.box
            findings = findings + (cover,)
        else:
            tinted = overlay_candidates(reference, aligned, reference_mask, aligned_mask, common, limited)
            if novelty is not None:  # Warm light along a white rim is coloured too, but looks like the rim did before.
                tinted = tuple(item for item in tinted if novelty[item.box[1]:item.box[1] + item.box[3],
                                                                  item.box[0]:item.box[0] + item.box[2]].max() >= KEEP_SCORE)
            findings = findings + tinted
    return Comparison(only_common, overlay, coverage, len(findings),
                      100 * cv.countNonZero(marked) / max(1, cv.countNonZero(safe)), inliers, alignment, diagnostics, limited,
                      findings, cv.bitwise_and(reference, reference, mask=reference_mask), unmarked, novelty, outlines)
