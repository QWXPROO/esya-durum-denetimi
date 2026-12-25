import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from io import BytesIO
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from streamlit.testing.v1 import AppTest

import evidence
from vision import OVERLAY_KIND, Comparison, marked_cover_candidate, compare_photos, overlay_candidates, contour_losses, explains_local_shift, Finding, foreground_mask, RetakeRequired, trim_black_bars, decode_photo, shrink_photo
from comparison_pages import video_status
from shipments import DAMAGE, LOOK
from video_analysis import Frame, VideoView, qualify_views, agrees, sample_video, review_videos

APP = Path(__file__).resolve().parents[1] / "app.py"

def scene():
    # A curved, nonrectangular silhouette with holes and stable surface detail.
    image = np.full((480, 640, 3), (29, 35, 38), dtype=np.uint8)
    cv.ellipse(image, (320, 226), (185, 145), 0, 180, 360, (190, 170, 150), 37)
    cv.ellipse(image, (155, 258), (45, 78), -10, 0, 360, (197, 180, 162), -1)
    cv.ellipse(image, (484, 258), (45, 78), 10, 0, 360, (196, 175, 151), -1)
    cv.line(image, (475, 230), (488, 301), (139, 124, 111), 4)
    rng = np.random.default_rng(8)
    for angle in range(190, 352, 5):
        theta = math.radians(angle)
        x = int(320 + 185 * math.cos(theta))
        y = int(226 + 145 * math.sin(theta))
        size = int(rng.integers(2, 6))
        cv.circle(image, (x, y), size, (90, 80, 80), -1)
        cv.line(image, (x, y), (x + int(rng.integers(1, 8)), y + 3), (120, 99, 116), 1)
    cv.putText(image, "L47", (128, 254), cv.FONT_HERSHEY_SIMPLEX, 0.65, (55, 55, 55), 2)
    cv.putText(image, "R18", (463, 263), cv.FONT_HERSHEY_SIMPLEX, 0.55, (45, 45, 45), 2)
    return image


def rotated(image, degrees=6):
    matrix = cv.getRotationMatrix2D((320, 240), degrees, 1.02)
    matrix[:, 2] += [13, 9]
    return cv.warpAffine(image, matrix, (640, 480), borderValue=(29, 35, 38))


def jpeg(image):
    return cv.imencode(".jpg", image)[1].tobytes()


def open_tool(app, page):
    app.query_params["sayfa"] = page
    return app.run()


class Inspection(unittest.TestCase):
    def test_same_nonrectangular_object_angle_and_background(self):
        before = scene()
        after = rotated(before)
        cv.rectangle(after, (265, 320), (395, 400), (118, 126, 132), -1)
        result = compare_photos(before, after)
        print("ANGLE AND BACKGROUND", result.inliers, result.coverage, result.region_count)
        self.assertGreater(result.coverage, .84)
        self.assertEqual(result.region_count, 0)
        self.assertFalse(result.common_view[360, 330].any())

    def test_plain_label_and_soft_shadow(self):
        before = scene()
        with_label = before.copy()
        cv.rectangle(with_label, (135, 265), (175, 304), (244, 244, 244), -1)
        cv.putText(with_label, "NEW", (138, 288), cv.FONT_HERSHEY_SIMPLEX, .38, (45, 45, 45), 1)
        label_result = compare_photos(before, rotated(with_label))
        print("LABEL", label_result.region_count)
        self.assertEqual([finding.kind for finding in label_result.findings], [OVERLAY_KIND])
        self.assertEqual(label_result.area_percent, 0)

        y, x = np.indices(before.shape[:2])
        fade = 1 - .24 * np.exp(-(((x - 450) / 220) ** 2 + ((y - 30) / 140) ** 2))
        with_shadow = (before * fade[:, :, None]).astype(np.uint8)
        self.assertEqual(compare_photos(before, rotated(with_shadow)).region_count, 0)

    def test_learning_recovers_unseen_cover_shapes_without_damage(self):
        before = scene()
        for shape in ("round", "card"):
            with self.subTest(shape=shape):
                after = before.copy()
                if shape == "round":
                    cv.ellipse(after, (155, 258), (28, 35), 0, 0, 360, (245, 235, 225), -1)
                else:
                    cv.rectangle(after, (135, 265), (175, 304), (244, 244, 244), -1)
                after = rotated(after, 4)
                baseline = compare_photos(before, after, use_learning=False)
                self.assertFalse(baseline.findings)
                result = compare_photos(before, after)
                self.assertEqual([finding.kind for finding in result.findings], [OVERLAY_KIND])
                self.assertGreaterEqual(result.diagnostics["learned_cover_score"], .86)
                self.assertEqual(result.area_percent, 0)

    def test_learned_damage_types_and_previously_missed_dent(self):
        from training.train_damage_model import make_example

        rng = np.random.default_rng(482)
        cases = {}
        for family in ("keyboard", "headphones", "paper"):
            for label in range(4):
                cases[family, label] = make_example(family, label, rng)
        for label, expected in ((1, "Çizik veya çatlak"), (2, "Ezilme"), (3, "Yırtılma")):
            with self.subTest(expected=expected):
                before, after, *_ = cases["paper", label]
                result = compare_photos(before, after)
                self.assertIn(expected, [finding.learned_kind for finding in result.findings])
                if label == 2:
                    baseline = compare_photos(before, after, use_damage_learning=False)
                    self.assertFalse(baseline.findings)
        before, after, *_ = cases["paper", 0]
        unchanged = compare_photos(before, after)
        self.assertTrue(all(finding.kind == OVERLAY_KIND for finding in unchanged.findings))

    def test_damage_learning_result_is_visible_in_photo_interface(self):
        from training.train_damage_model import make_example

        rng = np.random.default_rng(482)
        for family in ("keyboard", "headphones", "paper"):
            for label in range(4):
                example = make_example(family, label, rng)
                if family == "paper" and label == 2:
                    before, after, *_ = example
        app = AppTest.from_file(str(APP), default_timeout=20).run()
        open_tool(app, "deneme")
        app.segmented_control[0].set_value("Fotoğraf yükle").run()
        app.file_uploader[0].upload("before.png", cv.imencode(".png", before)[1].tobytes()).run()
        app.button(key="keep_before").click().run()
        app.segmented_control[0].set_value("Fotoğraf yükle").run()
        app.file_uploader[0].upload("after.png", cv.imencode(".png", after)[1].tobytes()).run()
        app.button(key="compare_pair").click().run()
        self.assertFalse(app.exception)
        result, issue = app.session_state.comparison
        self.assertIsNone(issue)
        self.assertIn("Ezilme", [finding.learned_kind for finding in result.findings])
        selector = app.selectbox(key="finding_photo")
        selector.set_value(selector.options[1]).run()
        self.assertTrue(any("Öğrenilen hasar türü önerisi: Ezilme" in element.value for element in app.info))

    def test_rectangular_cover_is_separate_from_visible_damage(self):
        before = np.full((480, 640, 3), (30, 35, 40), np.uint8)
        cv.rectangle(before, (130, 60), (510, 420), (110, 130, 155), -1)
        rng = np.random.default_rng(63)
        for x, y in rng.integers((150, 80), (490, 400), (140, 2)):
            cv.circle(before, (int(x), int(y)), 2, (85, 103, 127), -1)
        cv.putText(before, "DEVICE", (200, 130), cv.FONT_HERSHEY_SIMPLEX, 1, (50, 60, 75), 2)
        covered = before.copy()
        cv.rectangle(covered, (215, 180), (435, 315), (165, 203, 235), -1)
        cv.putText(covered, "5 TEST", (237, 250), cv.FONT_HERSHEY_SIMPLEX, 1, (50, 96, 120), 2)
        for x in range(230, 420, 13):
            cv.line(covered, (x, 190), (x, 207), (130, 155, 190), 1)
        for after in (covered, rotated(covered, 4)):
            with self.subTest(angled=after is not covered):
                result = compare_photos(before, after)
                self.assertEqual([finding.kind for finding in result.findings], [OVERLAY_KIND])
                self.assertEqual(result.area_percent, 0)
                self.assertGreater(result.diagnostics["covered_common_percent"], 10)

        damaged = covered.copy()
        cv.line(damaged, (160, 347), (195, 380), (30, 33, 36), 5)
        result = compare_photos(before, damaged)
        self.assertCountEqual([finding.kind for finding in result.findings],
                              [OVERLAY_KIND, "İnce çizik veya çatlak"])
        self.assertGreater(result.area_percent, 0)

    def test_local_fracture(self):
        before = scene()
        after = before.copy()
        points = np.array([[137, 275], [144, 282], [151, 280], [159, 295], [167, 289], [174, 299]])
        cv.polylines(after, [points], False, (30, 33, 36), 5)
        result = compare_photos(before, rotated(after))
        print("FRACTURE", result.inliers, result.coverage, result.region_count, result.area_percent)
        self.assertGreaterEqual(result.region_count, 1)
        self.assertGreater(result.area_percent, 0)

    def test_paper_puncture_and_edge_tear_survive_shape_alignment(self):
        before = np.full((480, 640, 3), (36, 40, 43), dtype=np.uint8)
        paper = (176, 194, 213)
        cv.rectangle(before, (125, 88), (512, 392), paper, -1)
        cv.ellipse(before, (322, 232), (82, 65), 12, 0, 360, (169, 187, 205), 2)
        damaged = before.copy()
        cv.fillPoly(damaged, [np.array([[203, 88], [237, 88], [229, 124], [217, 112]])], (36, 40, 43))
        cv.ellipse(damaged, (365, 291), (25, 19), -17, 0, 360, (124, 141, 158), -1)
        result = compare_photos(before, rotated(damaged, degrees=2))
        marked = np.all(result.marked_view == [35, 80, 255], axis=2)
        self.assertTrue(marked[84:127, 200:245].any(), "Kenardaki yırtık işaretlenmeli")
        self.assertTrue(marked[267:316, 335:393].any(), "Yüzeydeki delik işaretlenmeli")
        self.assertEqual(compare_photos(before, rotated(before, degrees=2)).region_count, 0)

    def test_fine_line_on_object_is_localized_and_previewable(self):
        before = np.full((480, 640, 3), (34, 38, 43), np.uint8)
        cv.rectangle(before, (130, 95), (510, 390), (158, 174, 188), cv.FILLED)
        after = before.copy()
        cv.line(after, (239, 192), (331, 236), (120, 136, 150), 3, cv.LINE_AA)
        result = compare_photos(before, rotated(after, degrees=2))
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.kind, "İnce çizik veya çatlak")
        self.assertGreater(finding.extent_px, 65)
        self.assertGreater(finding.evidence_pixels, 24)

        app = AppTest.from_file(str(APP), default_timeout=15).run()
        open_tool(app, "deneme")
        app.camera_input[0].upload("before.jpg", jpeg(before)).run()
        app.button(key="keep_before").click().run()
        app.camera_input[0].upload("after.jpg", jpeg(rotated(after, degrees=2))).run()
        app.button(key="compare_pair").click().run()
        self.assertFalse(app.exception)
        app.selectbox(key="finding_photo").set_value("1. İnce çizik veya çatlak adayı").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("piksel" in caption.value for caption in app.caption))
        result, issue = app.session_state.comparison
        self.assertIsNone(issue)
        self.assertEqual(result.findings[0].kind, finding.kind)

    def test_contour_loss_requires_visible_change_not_only_a_mask_difference(self):
        mask = np.zeros((220, 300), np.uint8)
        cv.rectangle(mask, (40, 35), (260, 185), 255, cv.FILLED)
        shifted_mask = mask.copy()
        cv.ellipse(shifted_mask, (155, 36), (15, 14), 0, 0, 360, 0, cv.FILLED)
        image = np.where(mask > 0, 145, 37).astype(np.uint8)
        common = cv.bitwise_and(mask, shifted_mask)
        self.assertEqual(cv.countNonZero(contour_losses(mask, shifted_mask, image, image, common)), 0)
        real_loss = np.where(shifted_mask > 0, 145, 37).astype(np.uint8)
        self.assertGreater(cv.countNonZero(contour_losses(mask, shifted_mask, image, real_loss, common)), 0)

    def test_narrow_edge_tear_with_small_rim_offset(self):
        before_mask = np.zeros((300, 380), np.uint8)
        cv.rectangle(before_mask, (45, 40), (330, 260), 255, cv.FILLED)
        after_mask = np.zeros_like(before_mask)
        cv.rectangle(after_mask, (48, 40), (330, 260), 255, cv.FILLED)
        clean_mask = after_mask.copy()
        cv.fillPoly(after_mask, [np.array([[48, 149], [77, 151], [48, 155]])], 0)
        before = np.where(before_mask, 165, 36).astype(np.uint8)
        clean = np.where(clean_mask, 165, 36).astype(np.uint8)
        after = np.where(after_mask, 165, 36).astype(np.uint8)
        self.assertFalse(contour_losses(before_mask, clean_mask, before, clean, before_mask & clean_mask).any())
        found = contour_losses(before_mask, after_mask, before, after, before_mask & after_mask)
        self.assertGreater(np.count_nonzero(found[145:159, 48:78]), 35)

    def test_black_screen_bars_are_removed_but_a_dark_surface_is_retained(self):
        image = scene()
        framed = cv.copyMakeBorder(image, 0, 0, 110, 110, cv.BORDER_CONSTANT, value=(0, 0, 0))
        self.assertTrue(np.array_equal(trim_black_bars(framed), image))
        self.assertTrue(np.array_equal(trim_black_bars(image), image))
        result = compare_photos(framed, framed)
        self.assertEqual(result.region_count, 0)
        self.assertEqual(result.diagnostics["black_bars_removed"], {"before": True, "after": True})

    def test_foreign_view_requires_retake(self):
        other = np.full_like(scene(), 25)
        cv.circle(other, (320, 210), 120, (185, 195, 209), -1)
        with self.assertRaises(RetakeRequired):
            compare_photos(scene(), other)

    def test_large_plain_object_and_small_camera_movement(self):
        before = np.full((480, 640, 3), (26, 35, 39), dtype=np.uint8)
        cv.rectangle(before, (17, 27), (615, 451), (158, 184, 210), -1)
        cv.circle(before, (580, 418), 13, (125, 152, 177), -1)
        transform = cv.getRotationMatrix2D((320, 240), 0.8, .97)
        transform[:, 2] += [3, 2]
        after = cv.warpAffine(before, transform, (640, 480), borderValue=(26, 35, 39))
        result = compare_photos(before, after)
        self.assertEqual(result.alignment, "Nesne sınırı")
        self.assertEqual(result.region_count, 0)
        self.assertGreater(result.coverage, .94)

    def test_plain_object_with_perspective_like_aspect_change(self):
        before = np.full((480, 640, 3), (25, 32, 37), dtype=np.uint8)
        cv.rectangle(before, (150, 100), (480, 370), (178, 190, 207), -1)
        warp = np.float32([[1.15, .025, -54], [0, .88, 28.8]])
        after = cv.warpAffine(before, warp, (640, 480), borderValue=(25, 32, 37))
        result = compare_photos(before, after)
        self.assertEqual(result.alignment, "Nesne sınırı (afin)")
        self.assertEqual(result.region_count, 0)
        self.assertFalse(result.limited)

    def test_consistent_keypoints_allow_shared_only_analysis_with_mask_spill(self):
        before = scene()
        after = rotated(before)
        reference_mask = foreground_mask(before)
        after_mask = foreground_mask(after)
        cv.rectangle(after_mask, (224, 270), (440, 396), 255, -1)
        with patch("vision.foreground_mask", side_effect=[reference_mask, after_mask]), patch("vision.dent_regions") as extra_dents:
            result = compare_photos(before, after)
        extra_dents.assert_not_called()
        self.assertTrue(result.limited)
        self.assertEqual(result.diagnostics["attempts"][-1]["status"], "partial")
        self.assertFalse(result.marked_view[355, 337].any())
        self.assertEqual(result.region_count, 0)

    def test_nearly_identical_captures_recover_large_mask_disagreement(self):
        before = np.full((360, 320, 3), (42, 45, 49), np.uint8)
        reference_mask = np.zeros(before.shape[:2], np.uint8)
        cv.rectangle(reference_mask, (95, 125), (224, 224), 255, -1)
        before[reference_mask > 0] = (170, 175, 180)
        cv.line(before, (99, 195), (220, 195), (45, 49, 54), 3)
        cv.putText(before, "CASE", (115, 169), cv.FONT_HERSHEY_SIMPLEX, .65, (65, 65, 65), 2)
        cv.circle(before, (160, 145), 5, (210, 210, 210), -1)
        cv.line(before, (16, 300), (260, 19), (150, 150, 155), 2)
        transform = np.float32([[1, 0, 5], [0, 1, 7]])
        after = cv.warpAffine(before, transform, before.shape[1::-1], borderValue=(42, 45, 49))
        after_mask = cv.warpAffine(reference_mask, transform, reference_mask.shape[::-1], flags=cv.INTER_NEAREST)
        cv.rectangle(after_mask, (40, 70), (240, 235), 255, -1)
        for old, new, first, second in ((before, after, reference_mask, after_mask),
                                        (after, before, after_mask, reference_mask)):
            with patch("vision.foreground_mask", side_effect=[first, second]), \
                    patch("vision.correct_outline", side_effect=lambda image, mask, **_: mask), \
                    patch("vision.register", side_effect=RetakeRequired("Synthetic low texture")), \
                    patch("vision.register_outline", side_effect=RetakeRequired("Synthetic mask discrepancy")):
                result = compare_photos(old, new)
            self.assertEqual(result.alignment, "Yakın kadraj hizalaması")
            self.assertTrue(result.limited)
            self.assertTrue(result.diagnostics["mask_disagreement_recovered"])
            self.assertGreater(result.coverage, .30)
            self.assertLess(result.coverage, .50)
            self.assertEqual(result.region_count, 0)
            self.assertFalse(result.common_view[80, 60].any())

    def test_contour_refinement_recovers_object_interior(self):
        from vision import refine_disagreeing_masks

        before = np.full((360, 320, 3), (40, 45, 50), np.uint8)
        actual = np.zeros(before.shape[:2], np.uint8)
        cv.ellipse(actual, (160, 180), (70, 78), 0, 0, 360, 255, -1)
        y, x = np.indices(actual.shape)
        shading = np.clip(170 + 32*np.cos((x-150)/35) - 35*(y-180)/100, 0, 255).astype(np.uint8)
        before[actual > 0] = np.repeat(shading[:, :, None], 3, axis=2)[actual > 0]
        cv.line(before, (93, 192), (227, 192), (65, 70, 75), 2)
        seed = actual.copy()
        seed[196:] = 0
        after = np.clip(before.astype(float)*.94+3, 0, 255).astype(np.uint8)
        result = refine_disagreeing_masks(before, after, seed)
        self.assertIsNotNone(result)
        first, second, common = result
        self.assertGreater(cv.countNonZero(common), 1.25*cv.countNonZero(seed))
        self.assertGreater(cv.countNonZero(common & actual)/cv.countNonZero(common), .95)
        self.assertGreater(cv.countNonZero(common & actual)/cv.countNonZero(actual), .85)
        self.assertGreater(cv.countNonZero(common)/max(cv.countNonZero(first),cv.countNonZero(second)), .88)

    def test_adaptive_alignment_across_product_views(self):
        from evaluation.evaluate_views import cases

        selected = {
            "synthetic-box-perspective-strong", "synthetic-phone-rotation-28",
            "synthetic-phone-scale-75", "synthetic-mouse-perspective-strong",
            "synthetic-bottle-rotation-28", "synthetic-bottle-scale-75",
            "synthetic-keyboard-perspective-strong", "synthetic-headphones-rotation-12",
        }
        for name, before, after, _ in cases():
            if name not in selected:
                continue
            with self.subTest(name=name):
                result = compare_photos(before, after)
                self.assertEqual(result.region_count, 0)
                self.assertGreater(result.coverage, .85)

    def test_closeup_surface_alignment_rejects_unrelated_texture(self):
        from evaluation.evaluate_views import transformed

        def textured_surface(seed):
            rng = np.random.default_rng(seed)
            image = np.full((320, 420, 3), (45, 50, 54), np.uint8)
            for row, y in enumerate(range(15, 305, 39)):
                for column, x in enumerate(range(13, 405, 45)):
                    tone = int(rng.integers(60, 115))
                    cv.rectangle(image, (x, y), (x+36,y+31), (tone,tone+4,tone+7), -1)
                    letter = chr(65+(column+row*9+seed)%26)
                    cv.putText(image, letter, (x+9,y+22), cv.FONT_HERSHEY_SIMPLEX, .55, (225,225,225), 1)
            for _ in range(120):
                x,y = rng.integers((3,3),(417,317))
                cv.circle(image,(int(x),int(y)),int(rng.integers(1,3)),(155,160,170),-1)
            return image

        before = textured_surface(195)
        after = transformed(before, "rotation-28")
        result = compare_photos(before, after, closeup=True)
        self.assertTrue(result.limited)
        self.assertTrue(result.diagnostics["closeup_surface_only"])
        self.assertEqual(result.region_count, 0)
        self.assertGreater(result.coverage, .5)
        with self.assertRaises(RetakeRequired):
            compare_photos(before, textured_surface(74), closeup=True)

    def test_reference_mask_reports_which_photo_to_replace(self):
        blank = np.full_like(scene(), 110)
        with self.assertRaises(RetakeRequired) as rejected:
            compare_photos(blank, scene())
        self.assertEqual(rejected.exception.side, "before")

    def test_photo_files_can_be_compared_without_export(self):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        open_tool(app, "deneme")
        app.segmented_control[0].set_value("Fotoğraf yükle").run()
        app.file_uploader[0].upload("before.jpg", jpeg(scene())).run()
        app.button(key="keep_before").click().run()
        app.segmented_control[0].set_value("Fotoğraf yükle").run()
        png = cv.imencode(".png", rotated(scene()))[1].tobytes()
        app.file_uploader[0].upload("after.png", png).run()
        app.button(key="compare_pair").click().run()
        self.assertFalse(app.exception)
        result, issue = app.session_state.comparison
        self.assertIsNone(issue)
        self.assertEqual(result.region_count, 0)
        self.assertFalse(app.get("download_button"))

    def test_local_texture_shift_does_not_consume_an_edge_loss(self):
        before = np.full((180, 230), 185, np.uint8)
        cv.putText(before, "VX", (96, 98), cv.FONT_HERSHEY_SIMPLEX, .8, 70, 2)
        after = cv.warpAffine(before, np.float32([[1, 0, 9], [0, 1, -8]]), (230, 180), borderValue=185)
        bounding_box = (90, 77, 37, 24)
        self.assertTrue(explains_local_shift(before, after, Finding("Yüzey bozulması", bounding_box, 37, 50)))
        self.assertFalse(explains_local_shift(before, after, Finding("Kenar kaybı", bounding_box, 37, 50)))

    def test_video_detects_new_cover_marker_and_requires_repeatable_shape(self):
        before = np.full((190, 280, 3), (45, 46, 48), np.uint8)
        cv.rectangle(before, (35, 38), (245, 152), (215, 215, 215), cv.FILLED)
        mask = np.zeros(before.shape[:2], np.uint8)
        cv.rectangle(mask, (35, 38), (245, 152), 255, cv.FILLED)
        cv.circle(before, (150, 90), 5, (245, 70, 45), cv.FILLED)
        after = before.copy()
        cv.circle(after, (61, 92), 4, (210, 145, 130), cv.FILLED)
        findings = overlay_candidates(before, after, mask, mask, mask, False)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, OVERLAY_KIND)
        self.assertLess(findings[0].box[0], 61)
        other_color = Finding(OVERLAY_KIND, findings[0].box, 8, 20, (0, 24))
        self.assertFalse(agrees(findings[0], other_color, (.15, .5), (.15, .5)))
        flat = Finding("Yüzey bozulması", (40, 41, 70, 11), 70, 60)
        blob = Finding("Yüzey bozulması", (41, 39, 53, 36), 53, 80)
        self.assertFalse(agrees(flat, blob, (.5, .2), (.51, .21)))
        self.assertTrue(agrees(flat, flat, (.5, .2), (.52, .24)))

    def test_repeated_cover_does_not_confirm_structural_changes(self):
        before = np.full((160, 280, 3), (215, 215, 215), np.uint8)
        after = before.copy()
        mask = np.full(before.shape[:2], 255, np.uint8)
        cv.line(after, (100, 80), (136, 80), (185, 114, 115), 3)
        cover = marked_cover_candidate(before, after, mask, mask)
        self.assertIsNotNone(cover)
        self.assertIsNone(marked_cover_candidate(before, before, mask, mask))
        unrelated = Finding("Yüzey bozulması", (210, 15, 20, 15), 20, 60)
        thumb = np.zeros((48, 48), np.uint8)
        frame = Frame(0, before, 120, None, thumb, .1)
        covered = Comparison(before, after, .95, 2, 0, 50, "test",
                             {"marked_cover_box": cover.box}, False, (cover, unrelated), before)
        clean = Comparison(before, after, .95, 1, 0, 50, "test", {}, False, (unrelated,), before)
        results = qualify_views([VideoView(frame, frame, covered) for _ in range(2)])
        self.assertEqual([item.result.findings for item in results], [(cover,), (cover,)])
        self.assertTrue(all(item.unconfirmed == (unrelated,) for item in results))
        self.assertTrue(all(item.result.findings == (unrelated,) for item in
                            qualify_views([VideoView(frame, frame, clean) for _ in range(2)])))

    def test_video_keeps_complete_view_and_excludes_cropped_view(self):
        image = scene()
        thumb = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (48, 48))
        complete = Frame(1.0, image, 120, None, thumb, 0.15)
        cropped = Frame(2.0, image, 510, None, thumb, 0.045, clipped=True)
        review = review_videos([cropped, complete], [complete])
        self.assertEqual([(item.before.second, item.result.region_count) for item in review.views], [(1.0, 0)])
        self.assertEqual(review.attempted_pairs, 1)
        self.assertEqual(review.excluded_frames[0]["reason"], "near_frame_edge")
        self.assertFalse(review_videos([cropped], [complete]).views)
        close_but_complete = Frame(3.0, image, 120, None, thumb, 0.045)
        self.assertEqual(len(review_videos([close_but_complete], [close_but_complete]).views), 1)

    def test_clearly_new_region_in_one_video_view_is_kept(self):
        view = np.full((160, 280, 3), 215, np.uint8)
        frame = Frame(0, view, 120, None, np.zeros((48, 48), np.uint8), .1)
        results = {}
        for score in (47.0, 21.0):
            finding = Finding("Yeni iz veya eklenen parça", (60, 40, 40, 30), 40, 900, novelty=score)
            compared = Comparison(view, view, .95, 1, 0, 50, "test", {}, False, (finding,), view)
            results[score] = qualify_views([VideoView(frame, frame, compared)])[0]
        self.assertEqual(len(results[47.0].result.findings), 1)
        self.assertFalse(results[21.0].result.findings)
        self.assertEqual(video_status(results[47.0]), DAMAGE)
        self.assertEqual(video_status(results[21.0]), LOOK)

    def test_full_size_phone_photo_is_made_smaller(self):
        big = cv.resize(scene(), (6000, 4500))
        raw = cv.imencode(".jpg", big)[1].tobytes()
        with self.assertRaises(ValueError):
            decode_photo(raw)
        self.assertEqual(decode_photo(shrink_photo(raw)).shape[:2], (2250, 3000))
        small = cv.imencode(".jpg", scene())[1].tobytes()
        self.assertIs(shrink_photo(small), small)
        with self.assertRaises(ValueError):
            shrink_photo(b"\xff\xd8 broken")

    def test_video_samples_and_local_upload(self):
        def mp4_bytes(folder, name, after):
            path = Path(folder) / name
            writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 8, (640, 480))
            self.assertTrue(writer.isOpened(), "Test ortamı MP4 video yazabilmeli")
            try:
                for index in range(12):
                    frame = scene()
                    if after:
                        points = np.array([[137, 275], [144, 282], [151, 280], [159, 295], [167, 289], [174, 299]])
                        cv.polylines(frame, [points], False, (30, 33, 36), 5)
                    writer.write(rotated(frame, degrees=(index - 6) / 3))
            finally:
                writer.release()
            return path.read_bytes()

        with TemporaryDirectory() as folder:
            first = mp4_bytes(folder, "before.mp4", False)
            second = mp4_bytes(folder, "after.mp4", True)
        with self.assertRaisesRegex(ValueError, "açılamadı"):
            sample_video(b"invalid clip", "sample.mp4")
        frames = sample_video(first, "before.mp4")
        self.assertGreaterEqual(len(frames), 3)
        review = review_videos(frames, sample_video(second, "after.mp4"))
        self.assertTrue(review.views)
        self.assertTrue(any(item.result.region_count or item.unconfirmed for item in review.views))
        self.assertLessEqual(review.attempted_pairs, 10)

        app = AppTest.from_file(str(APP), default_timeout=120).run()
        open_tool(app, "video")
        app.file_uploader[0].upload("once.mp4", first).run()
        app.file_uploader[1].upload("sonra.mp4", second).run()
        app.button(key="video_analyze_standalone").click().run()
        self.assertFalse(app.exception)
        _, app_review, _, message = app.session_state.video_review_standalone
        self.assertIsNone(message)
        self.assertTrue(app_review.views)
        self.assertTrue(any(view.result.region_count or view.unconfirmed for view in app_review.views))
        self.assertFalse(app.get("download_button"))

    def test_evidence_integrity(self):
        with TemporaryDirectory() as folder:
            key = Path(folder) / "key.sqlite"
            detail = evidence.Shot("Üst", evidence.now(), jpeg(scene()))
            with self.assertRaisesRegex(ValueError, "en az bir fotoğraf"):
                evidence.make_package("id", "Kulaklık", evidence.STAGES[0], [], key)
            with self.assertRaisesRegex(ValueError, "Çekim aşaması"):
                evidence.make_package("id", "Kulaklık", "Geçersiz", [detail], key)
            with self.assertRaisesRegex(ValueError, "8 MB"):
                evidence.make_package("id", "Kulaklık", evidence.STAGES[0],
                                      [evidence.Shot("Üst", evidence.now(), b"bozuk")], key)
            raw = evidence.make_package("id", "Kulaklık", evidence.STAGES[0], [detail], key)
            photos = evidence.read_package(raw, key).photos
            self.assertEqual(photos["Üst"].jpeg, detail.jpeg)
            self.assertIsNone(photos["Üst"].challenge)
            stream = BytesIO()
            with ZipFile(BytesIO(raw)) as original, ZipFile(stream, "w") as modified:
                for name in original.namelist():
                    value = original.read(name)
                    modified.writestr(name, value + b"X" if name.endswith(".jpg") else value)
            with self.assertRaisesRegex(ValueError, "eşleşmiyor"):
                evidence.read_package(stream.getvalue(), key)
            with patch.object(evidence.read_package, "__defaults__", (key,)):
                app = open_tool(AppTest.from_file(str(APP), default_timeout=15), "dogrula")
                app.file_uploader[0].upload("kanit.zip", raw).run()
                self.assertFalse(app.exception)
                self.assertTrue(any("doğrulandı" in message.value for message in app.success))
            other_key = Path(folder) / "other.sqlite"
            evidence.signing_key(other_key, create=True)
            with self.assertRaisesRegex(ValueError, "imzası"):
                evidence.read_package(raw, other_key)

    def test_camera_pair_compares_and_resets(self):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(app.exception)
        open_tool(app, "deneme")
        app.context["url"] = "http://192.168.1.2:8501/"
        app.run()
        self.assertTrue(any("HTTPS adresini" in warning.value for warning in app.warning))
        app.context["url"] = "https://ornek.test/"
        app.run()
        self.assertFalse(app.warning)
        open_tool(app, "deneme")
        self.assertFalse(app.exception)
        app.camera_input[0].upload("before.jpg", jpeg(scene())).run()
        self.assertEqual(len(app.camera_input), 1)
        app.button(key="keep_before").click().run()
        self.assertEqual(len(app.camera_input), 1)
        app.camera_input[0].upload("after.jpg", jpeg(rotated(scene()))).run()
        app.button(key="compare_pair").click().run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.session_state.comparison[0])
        self.assertFalse(app.get("download_button"))
        self.assertFalse(app.camera_input)
        app.button(key="retake_after").click().run()
        self.assertTrue(app.session_state.before_photo)
        self.assertTrue(app.button(key="compare_pair").disabled)
        app.camera_input[0].upload("duplicate.jpg", jpeg(scene())).run()
        app.button(key="compare_pair").click().run()
        self.assertTrue(any("aynı" in warning.value for warning in app.warning))
        result, issue = app.session_state.comparison
        self.assertIsNone(result)
        self.assertEqual(issue["code"], "duplicate_photo")
        self.assertFalse(app.get("download_button"))
        app.button(key="reset_comparison").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="keep_before").disabled)


class PlainSurfaceTests(unittest.TestCase):
    def test_surface_with_a_single_descriptor_requests_a_retake(self):
        """One old descriptor used to crash two-neighbour matching."""
        from unittest.mock import patch
        import vision
        gray = np.random.default_rng(1).integers(0, 255, (200, 200), np.uint8)
        mask = np.full((200, 200), 255, np.uint8)
        point = [vision.cv.KeyPoint(50, 50, 5)]

        class Detector:
            calls = 0

            def detectAndCompute(self, *_):
                self.calls += 1
                count = 0 if self.calls == 1 else 3
                return point * count, np.ones((count, 128), np.float32)

        with patch.object(vision.cv, "SIFT_create", return_value=Detector()):
            with self.assertRaises(vision.RetakeRequired):
                vision.register(gray, 255 - gray, mask, mask)


if __name__ == "__main__":
    unittest.main(verbosity=2)

