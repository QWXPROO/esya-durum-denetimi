"""Compare the rule-only baseline and learned-cover pipeline on fixed scenarios."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from tests.test_inspection import rotated, scene
from vision import OVERLAY_KIND, RetakeRequired, compare_photos, foreground_mask, resize_for_analysis


def controlled_cases():
    before = scene()
    for angle in (2, 6, 12, 20):
        yield f"angle-{angle}", before, rotated(before, angle), "clean"
    for gain in (.65, .8, 1.2):
        after = np.clip(before.astype(float) * gain, 0, 255).astype(np.uint8)
        yield f"light-{gain}", before, after, "clean"
    for size in (3, 7):
        yield f"blur-{size}", before, cv.GaussianBlur(before, (size, size), 0), "clean"
    damaged = before.copy()
    cv.line(damaged, (137, 275), (174, 299), (30, 33, 36), 5)
    yield "crack", before, rotated(damaged, 6), "damage"
    round_cover = before.copy()
    cv.ellipse(round_cover, (155, 258), (28, 35), 0, 0, 360, (245, 235, 225), -1)
    yield "round-cover", before, rotated(round_cover, 4), "cover"
    card = before.copy()
    cv.rectangle(card, (135, 265), (175, 304), (244, 244, 244), -1)
    yield "small-card", before, rotated(card, 4), "cover"


def real_image_cases(directory):
    """Optional real product photos with controlled illumination or simulated covers."""
    for name in ("bottle-good.png", "metal-nut-good.png", "screw-good.png", "keyboard.jpg"):
        path = directory / name
        if not path.is_file():
            continue
        image = cv.imread(str(path))
        if image is None:
            continue
        image = resize_for_analysis(image, limit=640)
        changed_light = np.clip(image.astype(np.float32) * .82, 0, 255).astype(np.uint8)
        yield f"{name}-light", image, changed_light, "clean"
        cv.setRNGSeed(0)
        try:
            mask = foreground_mask(image)
        except RetakeRequired:
            continue
        _, clearance, _, (x, y) = cv.minMaxLoc(cv.distanceTransform(mask, cv.DIST_L2, 5))
        radius = max(10, min(38, int(clearance * .60)))
        patch = np.zeros_like(mask)
        cv.ellipse(patch, (x, y), (radius, max(8, radius * 2 // 3)), 15, 0, 360, 255, -1)
        after = image.copy()
        bright = np.median(image[patch > 0]).mean() < 150
        after[patch > 0] = 245 if bright else 35
        cv.putText(after, "5", (x - 6, y + 5), cv.FONT_HERSHEY_SIMPLEX, .45,
                   (80, 80, 80) if bright else (220, 220, 220), 1)
        yield f"{name}-simulated-cover", image, after, "cover"


def outcome(before, after, use_learning):
    try:
        result = compare_photos(before, after, use_learning=use_learning)
    except RetakeRequired as error:
        return {"status": "inconclusive", "reason": error.code}
    cover = sum(finding.kind == OVERLAY_KIND for finding in result.findings)
    damage = result.region_count - cover
    status = "mixed" if cover and damage else "cover" if cover else "damage" if damage else "clean"
    return {"status": status, "cover": cover, "damage": damage}


def evaluate(cases):
    rows = []
    for name, before, after, expected in cases:
        row = {"name": name, "expected": expected, "baseline": outcome(before, after, False),
               "learning": outcome(before, after, True)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {}
    for version in ("baseline", "learning"):
        summary[version] = {
            "correct": sum(row[version]["status"] == row["expected"] for row in rows),
            "inconclusive": sum(row[version]["status"] == "inconclusive" for row in rows),
            "cases": len(rows),
        }
    return {"summary": summary, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-samples", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = list(controlled_cases())
    if args.real_samples is not None:
        cases += list(real_image_cases(args.real_samples))
    report = evaluate(cases)
    print(json.dumps(report["summary"], indent=2))
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
