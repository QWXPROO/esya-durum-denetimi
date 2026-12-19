"""Bounded local video decoding and same-view frame pairing."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from vision import OVERLAY_KIND, Comparison, Finding, RetakeRequired, compare_photos, foreground_mask, resize_for_analysis, trim_black_bars

MAX_VIDEO_MB = 24
MAX_VIDEO_SECONDS = 20
VIDEO_EXTENSIONS = ("mp4", "mov", "webm", "m4v", "3gp")


@dataclass
class Frame:
    second: float
    image: np.ndarray
    sharpness: float
    descriptors: np.ndarray | None
    thumbnail: np.ndarray
    frame_margin: float
    clipped: bool = False


@dataclass
class VideoView:
    before: Frame
    after: Frame
    result: Comparison
    unconfirmed: tuple[Finding, ...] = ()


@dataclass
class VideoReview:
    views: list[VideoView]
    before_frames: list[Frame]
    after_frames: list[Frame]
    attempted_pairs: int
    rejected_pairs: list[dict]
    excluded_frames: list[dict]


def video_extension(name: str) -> str:
    extension = Path(name).suffix.removeprefix(".").lower()
    if extension not in VIDEO_EXTENSIONS:
        raise ValueError("MP4, MOV, WebM, M4V veya 3GP biçiminde bir video kullan.")
    return extension


def sample_video(data: bytes, name: str) -> list[Frame]:
    if not 0 < len(data) <= MAX_VIDEO_MB * 1024 * 1024:
        raise ValueError(f"Her video en fazla {MAX_VIDEO_MB} MB olabilir.")
    extension = video_extension(name)
    with TemporaryDirectory(prefix="esya-video-") as directory:
        path = Path(directory) / f"capture.{extension}"
        path.write_bytes(data)
        reader = cv.VideoCapture(str(path))
        try:
            if not reader.isOpened():
                raise ValueError("Video açılamadı. Telefonun kamera ayarından H.264 / En Uyumlu biçimiyle çek.")
            fps = reader.get(cv.CAP_PROP_FPS)
            frame_count = reader.get(cv.CAP_PROP_FRAME_COUNT)
            if not np.isfinite([fps, frame_count]).all() or not 1 <= fps <= 240 or frame_count < 2:
                raise ValueError("Videonun zaman bilgisi okunamadı. Kısa bir MP4 çekimi dene.")
            if frame_count / fps > MAX_VIDEO_SECONDS + 0.3:
                raise ValueError(f"En fazla {MAX_VIDEO_SECONDS} saniyelik bir çekim kullan.")
            if max(reader.get(cv.CAP_PROP_FRAME_WIDTH), reader.get(cv.CAP_PROP_FRAME_HEIGHT)) > 4096:
                raise ValueError("Videoyu 1080p veya daha düşük çözünürlükte çek.")
            frames = decode_samples(reader, int(frame_count), fps)
        finally:
            reader.release()
    if not frames:
        raise ValueError("Videodan okunabilir bir ürün karesi seçilemedi.")
    return frames


def decode_samples(reader, count: int, fps: float) -> list[Frame]:
    detector = cv.SIFT_create(nfeatures=500)
    frames = []
    for position in np.unique(np.linspace(0, count - 1, min(count, 9), dtype=int)):
        reader.set(cv.CAP_PROP_POS_FRAMES, int(position))
        ok, image = reader.read()
        if not ok or image is None:
            continue
        frame = describe_frame(image, position / fps, detector)
        if frame is not None:
            frames.append(frame)
    if not frames:
        return []
    cutoff = max(2.0, float(np.percentile([frame.sharpness for frame in frames], 65)) * 0.18)
    usable = [frame for frame in frames if frame.sharpness >= cutoff]
    if not usable and max(frame.sharpness for frame in frames) >= 1:
        return [max(frames, key=lambda frame: frame.sharpness)]
    return usable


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


def describe_frame(image: np.ndarray, second: float, detector) -> Frame | None:
    image = resize_for_analysis(trim_black_bars(image), limit=680)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    try:
        mask = foreground_mask(image)
    except RetakeRequired:
        return None
    focus = cv.erode(mask, np.ones((9, 9), np.uint8))
    covered = focus > 0
    if np.count_nonzero(covered) < 1000:
        return None
    sharpness = float(cv.Laplacian(gray, cv.CV_32F)[covered].var())
    _, descriptors = detector.detectAndCompute(gray, focus)
    x, y, width, height = cv.boundingRect(mask)
    screen_height, screen_width = gray.shape
    margin = min(x / screen_width, (screen_width - x - width) / screen_width,
                 y / screen_height, (screen_height - y - height) / screen_height)
    subject = cv.bitwise_and(gray, gray, mask=mask)[y:y+height, x:x+width]
    thumbnail = cv.resize(subject, (48, 48), interpolation=cv.INTER_AREA)
    clipped = margin < .06 and object_reaches_frame_edge(image, mask)
    return Frame(float(second), image, sharpness, descriptors, thumbnail, margin, clipped)


def feature_matches(first: Frame, second: Frame) -> int:
    if first.descriptors is None or second.descriptors is None:
        return 0
    matcher = cv.BFMatcher(cv.NORM_L2)
    pairs = matcher.knnMatch(first.descriptors, second.descriptors, k=2)
    return sum(len(pair) == 2 and pair[0].distance < 0.73 * pair[1].distance for pair in pairs)


def review_videos(before: list[Frame], after: list[Frame]) -> VideoReview:
    # Prefer complete framing. Retain a close-up if that clip has no wider
    # frame and source pixels show the object actually ends inside the frame.
    def eligible(frames):
        complete = {i for i, frame in enumerate(frames) if not frame.clipped and frame.frame_margin >= .052}
        return complete or {i for i, frame in enumerate(frames) if not frame.clipped}

    before_indices, after_indices = eligible(before), eligible(after)
    excluded = [
        {"stage": stage, "second": round(frame.second, 2), "reason": "near_frame_edge",
         "minimum_margin_percent": round(frame.frame_margin * 100, 1)}
        for stage, frames, indices in (("before", before, before_indices), ("after", after, after_indices))
        for i, frame in enumerate(frames) if i not in indices
    ]
    candidates = sorted(
        ((feature_matches(before[i], after[j]), min(before[i].sharpness, after[j].sharpness), i, j)
         for i in before_indices for j in after_indices),
        reverse=True,
    )
    used_before, used_after = set(), set()
    views = []
    attempts = 0
    rejected = []
    for _, _, i, j in candidates:
        if i in used_before or j in used_after:
            continue
        if any(float(cv.absdiff(before[i].thumbnail, view.before.thumbnail).mean()) < 4
               and float(cv.absdiff(after[j].thumbnail, view.after.thumbnail).mean()) < 4 for view in views):
            continue
        if attempts == 7 or len(views) == 3:
            break
        attempts += 1
        try:
            result = compare_photos(before[i].image, after[j].image, inspect_overlays=True)
        except (RetakeRequired, cv.error) as error:
            rejected.append({
                "before_second": round(before[i].second, 2),
                "after_second": round(after[j].second, 2),
                "reason": error.code if isinstance(error, RetakeRequired) else "processing_error",
            })
            continue
        used_before.add(i)
        used_after.add(j)
        views.append(VideoView(before[i], after[j], result))
    return VideoReview(qualify_views(views), before, after, attempts, rejected, excluded)

def scene_position(finding: Finding, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = finding.box
    bx, by, bw, bh = bounds
    return (x + w / 2 - bx) / max(bw, 1), (y + h / 2 - by) / max(bh, 1)


def agrees(left, right, first_zone, second_zone) -> bool:
    if left.kind != right.kind:
        return False
    dx, dy = (abs(a - b) for a, b in zip(first_zone, second_zone))
    if left.kind == OVERLAY_KIND:
        if left.chroma_signature is None or right.chroma_signature is None or dx > .16 or dy > .30:
            return False
        a, b = np.array(left.chroma_signature), np.array(right.chroma_signature)
        return float(a @ b) >= .92 * float(np.linalg.norm(a) * np.linalg.norm(b))
    width_a, height_a = left.box[2:]
    width_b, height_b = right.box[2:]
    first_aspect = max(width_a, height_a) / max(1, min(width_a, height_a))
    second_aspect = max(width_b, height_b) / max(1, min(width_b, height_b))
    shape_agrees = min(first_aspect, second_aspect) >= .42 * max(first_aspect, second_aspect)
    return (dx <= .07 and dy <= .09 and shape_agrees
            and min(left.extent_px, right.extent_px) >= .48 * max(left.extent_px, right.extent_px))


def covers_agree(first, second, first_position, second_position) -> bool:
    dx, dy = (abs(a - b) for a, b in zip(first_position, second_position))
    first_color = np.asarray(first.chroma_signature)
    second_color = np.asarray(second.chroma_signature)
    return (dx <= .20 and dy <= .65
            and float(first_color @ second_color) >= .85 * np.linalg.norm(first_color) * np.linalg.norm(second_color))


def boxes_overlap(first, second) -> bool:
    x, y, w, h = first
    a, b, c, d = second
    return x < a + c and a < x + w and y < b + d and b < y + h


def qualify_views(views: list[VideoView]) -> list[VideoView]:
    """Show repeated signals; keep single-view candidates in the review record."""
    candidates = []
    for view in views:
        bounds = cv.boundingRect(np.uint8(np.any(view.result.before_view != 0, axis=2)))
        candidates.append([(finding, scene_position(finding, bounds)) for finding in view.result.findings])

    covers = {
        i: (finding, zone)
        for i, (view, rows) in enumerate(zip(views, candidates))
        for finding, zone in rows
        if finding.kind == OVERLAY_KIND and finding.box == view.result.diagnostics.get("marked_cover_box")
    }
    covered_views = {
        i for i, (finding, zone) in covers.items()
        if any(i != j and covers_agree(finding, other, zone, other_zone)
               for j, (other, other_zone) in covers.items())
    }

    qualified = []
    for i, view in enumerate(views):
        repeated, unconfirmed = [], []
        for finding, zone in candidates[i]:
            if i in covered_views and finding == covers[i][0]:
                repeated.append(finding)
                continue
            if covered_views and finding.kind == OVERLAY_KIND:
                unconfirmed.append(finding)
                continue
            if i in covered_views and boxes_overlap(finding.box, covers[i][0].box):
                unconfirmed.append(finding)
                continue
            corroborated = any(
                agrees(finding, other, zone, other_zone)
                for j, rows in enumerate(candidates) if i != j and j not in covered_views
                for other, other_zone in rows
            )
            (repeated if corroborated else unconfirmed).append(finding)

        result = view.result
        base = result.unmarked_view if result.unmarked_view is not None else result.common_view
        marked = base.copy()
        for finding in repeated:
            x, y, width, height = finding.box
            tint = (255, 210, 20) if finding.kind == OVERLAY_KIND else (35, 80, 255)
            cv.rectangle(marked, (x, y), (x + width - 1, y + height - 1), tint, 2)
        details = dict(result.diagnostics, unconfirmed_video_regions=len(unconfirmed),
                       video_cover_confirmed=i in covered_views)
        qualified.append(VideoView(view.before, view.after, replace(
            result, marked_view=marked, region_count=len(repeated), findings=tuple(repeated), diagnostics=details
        ), tuple(unconfirmed)))
    return qualified
