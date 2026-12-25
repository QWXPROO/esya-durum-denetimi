"""Separate the product from the table and from its own shadow.

GrabCut only knows colours, so a dark shadow beside the product easily ends up inside the
outline. Patch descriptors know what belongs together: a shadow on the table still resembles
the table. They correct the first outline and GrabCut draws the exact border once more.
"""

import cv2 as cv
import numpy as np

import surface_model

SIZE = 392               # 28 x 28 patches for the whole photo.
GRID = SIZE // surface_model.PATCH
TABLE = .45              # Likeness to the table above this can be background,
PRODUCT = .40            # ... below this it is something else than the table.
WRONG_SHARE = .02        # Smaller disagreements leave the first outline untouched.
CLOSER = .10             # Product likeness minus table likeness of a doubtful patch.
SHARPER = 1.5            # The corrected border must lie on an edge this much stronger.
CLEARLY_PRODUCT = .35    # Patches below this likeness show what the product looks like,
UNLIKE_TABLE = .50       # ... and may extend over patches below this one.
CONTRADICTION = .075     # Share of the product the colour outline must certainly miss before that is used.
SOLID = .88              # Only a compact shape is trusted that far.
_ROWS, _COLUMNS = np.indices((GRID, GRID))
_RIM = np.minimum(np.minimum(_ROWS, _COLUMNS), np.minimum(GRID - 1 - _ROWS, GRID - 1 - _COLUMNS)) < 2


def _ellipse(size):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def _vectors(image):
    return surface_model.patch_vectors(cv.resize(image, (SIZE, SIZE), interpolation=cv.INTER_AREA))


def _likeness(vectors, chosen):
    """Mean similarity of every patch to its closest patches among the chosen ones."""
    similarity = np.sort(vectors @ vectors[chosen.ravel()].T, axis=1)
    return similarity[:, -6:-1].mean(axis=1).reshape(GRID, GRID)


def _main_part(candidate, anchor):
    """The connected part of a patch map that shares most patches with the anchor."""
    _, labels = cv.connectedComponents(np.uint8(candidate), connectivity=4)
    inside = labels[anchor & (labels > 0)]
    return labels == np.bincount(inside).argmax() if inside.size else np.zeros_like(candidate)


def _cut(image, labels):
    """Run GrabCut from the prepared labels and keep the largest part."""
    if not np.any(labels == cv.GC_FGD) or not np.any(labels == cv.GC_BGD):
        return None
    cv.setRNGSeed(0)
    try:
        cv.grabCut(image, labels, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    except cv.error:
        return None
    mask = np.uint8((labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD))
    count, parts, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    return np.uint8(parts == 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))) * 255


def _parts(mask):
    """Separate connected areas, without specks."""
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    return [labels == i for i in range(1, count) if stats[i, cv.CC_STAT_AREA] >= 12]


def _grow(area, size=3):
    return cv.dilate(np.uint8(area), _ellipse(size)) > 0


def _edges(image):
    """Edge strength; the small widening forgives an outline that is a pixel or two off."""
    lab = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32)
    edge = np.hypot(cv.Sobel(lab, cv.CV_32F, 1, 0), cv.Sobel(lab, cv.CV_32F, 0, 1)).max(axis=2)
    return cv.dilate(edge, _ellipse(5))


def _keep_sharper_borders(image, old, new):
    """Accept a change only where the outline moves to a clearly sharper image edge.

    A shadow ends softly and a product ends sharply, so removing a real shadow moves the
    outline onto a sharper edge. Cutting into the product does the opposite.
    """
    edge = _edges(image)
    result = old.copy()
    for removed, changed in ((True, old & ~new), (False, new & ~old)):
        for part in _parts(changed):
            outer = part & _grow(~(old | new))
            inner = part & _grow(old & new)
            if not outer.any() or not inner.any():
                continue
            current, proposed = (outer, inner) if removed else (inner, outer)
            if edge[proposed].mean() > SHARPER * edge[current].mean():
                result[part] = not removed
    return result


def is_table_shadow(image, mask, region):
    """Is a suspicious region only the product's shadow that was left inside the outline?

    A shadow is a darker version of the table beside it, reaches the outline, and has a
    soft edge toward the table but a sharp one toward the product.
    """
    inside, region = mask > 0, region > 0
    side = max(cv.boundingRect(mask)[2:])
    beside = _grow(region, 2 * round(.06 * side) + 1) & ~_grow(inside, 5) & np.any(image > 0, axis=2)
    if np.count_nonzero(beside) < 50:
        return False
    lab = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32)
    table = np.median(lab[beside], axis=0)
    shade = lab[..., 0] / max(table[0], 1)
    colour = np.linalg.norm(lab[..., 1:] - 128 - (table[1:] - 128) * shade[..., None], axis=2)
    dark = inside & (shade > .15) & (shade < 1.05) & (colour < 7)
    outside = _grow(~inside, 5)
    for part in _parts(dark):
        if np.count_nonzero(part & region) < .7 * np.count_nonzero(region):
            continue
        outer = part & outside
        inner = part & _grow(inside & ~part) & ~outside
        edge = _edges(image)
        return bool(outer.any() and inner.any() and edge[inner].mean() > SHARPER * edge[outer].mean())
    return False


def _likeness_fields(vectors, mask):
    """How much every patch resembles the table, and how much closer it is to the product."""
    cover = cv.resize(np.float32(mask > 0), (GRID, GRID), interpolation=cv.INTER_AREA)
    table = _RIM & (cover < .02)
    product = cv.erode(np.uint8(cover > .95), np.ones((3, 3), np.uint8), borderValue=0) > 0
    if np.count_nonzero(product) < 8:
        product = cover > .8
    if np.count_nonzero(product) < 4 or np.count_nonzero(table) < 8:
        return None
    table_likeness = _likeness(vectors, table)
    centres = [vectors[chosen.ravel()].mean(axis=0) for chosen in (product, table)]
    closer = np.subtract(*[vectors @ (centre / np.linalg.norm(centre)) for centre in centres]).reshape(GRID, GRID)
    return cover, table_likeness, closer


def lies_on_table(image, mask, regions):
    """Which regions show the table that slipped into the outline instead of the product?"""
    if not regions or not surface_model.available():
        return [False] * len(regions)
    fields = _likeness_fields(_vectors(image), mask)
    if fields is None:
        return [False] * len(regions)
    _, table_likeness, closer = fields
    table = (closer < CLOSER) & (table_likeness > TABLE)
    shares = [cv.resize(np.float32(region > 0), (GRID, GRID), interpolation=cv.INTER_AREA) for region in regions]
    return [bool((share * table).sum() >= .7 * share.sum()) for share in shares]


def _whole_product(vectors, cover, table_likeness):
    """Patches of the whole product, if they form one compact shape, and the area it may reach."""
    inside = cover > .5
    seed = _main_part(table_likeness < CLEARLY_PRODUCT, inside)
    table = _RIM & (cover < .02) & (table_likeness > UNLIKE_TABLE)
    if np.count_nonzero(seed) < 8 or np.count_nonzero(table) < 8:
        return None
    centres = [vectors[chosen.ravel()].mean(axis=0) for chosen in (seed, table)]
    closer = np.subtract(*[vectors @ (centre / np.linalg.norm(centre)) for centre in centres]).reshape(GRID, GRID)
    unlike = table_likeness < UNLIKE_TABLE
    group = np.uint8(_main_part(unlike & (closer > CLOSER), seed))
    if not .03 <= group.mean() <= .6 or np.count_nonzero(group[_RIM]) > .02 * group.sum():
        return None
    contours, _ = cv.findContours(group, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    outer = max(contours, key=cv.contourArea)
    whole = cv.drawContours(np.zeros_like(group), [outer], -1, 1, cv.FILLED)
    hull = cv.fillConvexPoly(np.zeros_like(group), cv.convexHull(outer), 1)
    if whole.sum() < SOLID * hull.sum():
        return None
    return whole > 0, _grow((whole > 0) | _main_part(unlike, seed))


def _contradicts(whole, inside):
    """Does the colour outline certainly miss a part of the product?

    A white product with black panels on a black table is cut along its own panels by colour alone,
    and the sharpest edge is the one between panel and body. The patches still see one product.
    """
    core = cv.erode(np.uint8(whole), _ellipse(3), borderValue=0) > 0
    return np.count_nonzero(core & ~inside) >= CONTRADICTION * np.count_nonzero(whole)


def outline_from_patches(image):
    """Find the product without a colour outline, or return None when the patches are not clear."""
    if not surface_model.available():
        return None
    vectors = _vectors(image)
    middle = np.zeros((GRID, GRID), bool)
    middle[GRID // 4:-(GRID // 4), GRID // 4:-(GRID // 4)] = True
    table_likeness = _likeness(vectors, _RIM)
    guess = np.float32(_main_part(table_likeness < CLEARLY_PRODUCT, middle))
    found = _whole_product(vectors, guess, table_likeness)
    if found is None:
        return None
    small = _shrink(image)
    outline = _redraw(small, np.zeros(small.shape[:2], bool), *found)
    return None if outline is None else cv.resize(outline, image.shape[1::-1], interpolation=cv.INTER_NEAREST)


def _shrink(image):
    height, width = image.shape[:2]
    scale = min(1.0, 510 / max(height, width))
    return cv.resize(image, (round(width * scale), round(height * scale)), interpolation=cv.INTER_AREA)


def _redraw(image, outline, whole, reach):
    """Keep the colour outline where it can be right and fill in what the patches add."""
    size = image.shape[1], image.shape[0]

    def enlarge(patches):
        return cv.resize(np.float32(patches), size, interpolation=cv.INTER_LINEAR)

    likely, core = enlarge(whole), enlarge(cv.erode(np.uint8(whole), _ellipse(3), borderValue=0)) > .5
    labels = np.where(likely > .5, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    labels[core] = cv.GC_FGD
    labels[likely < .05] = cv.GC_BGD
    cut = _cut(image, labels)
    if cut is None:
        return None
    kept = outline & (enlarge(reach) > .5)
    if np.count_nonzero(kept) < .8 * np.count_nonzero(outline):
        kept &= cut > 0  # An outline that swallowed the background is not trusted near the border either.
    drawn = np.uint8(kept | core)
    hull = cv.fillConvexPoly(np.zeros_like(drawn), cv.convexHull(cv.findNonZero(drawn)), 1)
    drawn |= np.uint8((hull > 0) & (cut > 0) & (likely > .5))
    width = 2 * round(.012 * max(size)) + 1
    drawn = cv.morphologyEx(cv.morphologyEx(drawn, cv.MORPH_CLOSE, _ellipse(width)), cv.MORPH_OPEN, _ellipse(width))
    contours, _ = cv.findContours(drawn, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return cv.drawContours(np.zeros_like(drawn), [max(contours, key=cv.contourArea)], -1, 255, cv.FILLED)


def correct_outline(image, mask, *, complete=True):
    """Take table and shadow out of the outline and bring back product parts it lost."""
    if not surface_model.available():
        return mask
    vectors = _vectors(image)
    fields = _likeness_fields(vectors, mask)
    if fields is None:
        return mask
    cover, table_likeness, closer = fields
    inside = cover > .5
    leaked = inside & (closer < CLOSER) & (table_likeness > TABLE)
    lost = _main_part(inside | (table_likeness < PRODUCT), inside) & (cover < .3) & (table_likeness < PRODUCT)
    whole = _whole_product(vectors, cover, table_likeness) if complete else None
    if whole is not None and not _contradicts(whole[0], inside):
        whole = None
    if whole is None and max(np.count_nonzero(leaked), np.count_nonzero(lost)) < WRONG_SHARE * np.count_nonzero(inside):
        return mask

    height, width = mask.shape
    small = _shrink(image)
    size = small.shape[1], small.shape[0]
    if whole is not None:
        redrawn = _redraw(small, cv.resize(mask, size, interpolation=cv.INTER_NEAREST) > 0, *whole)
        if redrawn is not None:
            return cv.resize(redrawn, (width, height), interpolation=cv.INTER_NEAREST)
    outline = cv.resize(mask, size, interpolation=cv.INTER_NEAREST) > 0
    leaked, lost, closer = [cv.resize(np.float32(field), size) for field in (leaked, lost, closer)]
    labels = np.where(outline | (lost > .5), cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    labels[leaked > .35] = cv.GC_PR_BGD
    labels[leaked > .65] = cv.GC_BGD
    labels[(cv.erode(np.uint8(outline), _ellipse(9), borderValue=0) > 0) & (closer > .3) & (leaked < .2)] = cv.GC_FGD
    labels[lost > .9] = cv.GC_FGD
    near = cv.dilate(np.uint8(outline | (lost > .3)), _ellipse(2 * int(.02 * max(size)) + 1))
    labels[near == 0] = cv.GC_BGD
    corrected = _cut(small, labels)
    if corrected is None:
        return mask
    checked = _keep_sharper_borders(small, outline, corrected > 0)
    if np.array_equal(checked, outline):
        return mask
    return cv.resize(np.uint8(checked) * 255, (width, height), interpolation=cv.INTER_NEAREST)
