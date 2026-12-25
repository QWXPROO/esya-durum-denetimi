"""Checks for the look-alike map, the shadow test, patch alignment and product naming."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import product_recognition
import surface_model
from change_map import novelty_picture
from patch_alignment import register_patches
from product_outline import correct_outline, is_table_shadow
from vision import compare_photos


def textured_product(seed=3):
    """A box with printed shapes on a plain table, and its true outline."""
    random = np.random.default_rng(seed)
    image = np.full((420, 420, 3), (150, 165, 175), np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    cv.rectangle(mask, (110, 90), (300, 330), 255, -1)
    image[mask > 0] = (60, 90, 170)
    for _ in range(26):
        x, y = random.integers((125, 105), (285, 315))
        colour = tuple(map(int, random.integers(20, 250, 3)))
        cv.circle(image, (int(x), int(y)), int(random.integers(4, 13)), colour, -1)
    noise = random.normal(0, 3, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), mask


class SurfaceMap(unittest.TestCase):
    def test_shadow_is_told_apart_from_a_new_mark(self):
        image, mask = textured_product()
        shadow = np.zeros_like(mask)
        cv.rectangle(shadow, (301, 120), (345, 330), 255, -1)
        soft = cv.GaussianBlur(shadow.astype(np.float32) / 255, (0, 0), 9)
        soft[mask > 0] = 0
        image = np.uint8(image * (1 - .55 * soft[..., None]))
        self.assertTrue(is_table_shadow(image, mask | shadow, shadow))
        mark = np.zeros_like(mask)
        cv.rectangle(mark, (180, 180), (230, 230), 255, -1)
        image[mark > 0] = (30, 30, 30)
        self.assertFalse(is_table_shadow(image, mask | shadow, mark))

    @unittest.skipUnless(surface_model.available(), "model file is missing")
    def test_a_correct_outline_is_not_cut(self):
        image, mask = textured_product()
        image[mask > 0] = (60, 90, 170)
        kept = correct_outline(image, mask)
        self.assertGreater(np.count_nonzero(kept & mask) / np.count_nonzero(kept | mask), .97)

    def test_a_product_cut_along_its_dark_panel_is_completed(self):
        # White body, black panel, black table: colour keeps the body only, the patches know all three.
        image = np.full((420, 420, 3), 30, np.uint8)
        cv.rectangle(image, (120, 90), (299, 209), (225, 225, 225), -1)
        cv.rectangle(image, (120, 210), (299, 329), (34, 34, 34), -1)
        truth = np.zeros((420, 420), np.uint8)
        cv.rectangle(truth, (120, 90), (299, 329), 255, -1)
        body = truth.copy()
        body[210:] = 0
        product = truth[7::15, 7::15] > 0
        vectors = np.where(product.ravel()[:, None], [[1, 0]], [[.1, .995]]).astype(np.float32)
        with patch.object(surface_model, "available", return_value=True), \
                patch("product_outline._vectors", return_value=vectors):
            whole, unchanged = correct_outline(image, body), correct_outline(image, truth)
        self.assertGreater(np.count_nonzero(whole & truth) / np.count_nonzero(whole | truth), .85)
        self.assertTrue(np.array_equal(unchanged, truth))

    @unittest.skipUnless(surface_model.available(), "model file is missing")
    def test_patch_alignment_recovers_a_known_movement(self):
        image, mask = textured_product()
        movement = cv.getRotationMatrix2D((205, 210), 6, .95)
        moved = cv.warpAffine(image, movement, (420, 420), borderValue=(150, 165, 175))
        moved_mask = cv.warpAffine(mask, movement, (420, 420), flags=cv.INTER_NEAREST)
        matched = register_patches(image, moved, mask, moved_mask)
        self.assertIsNotNone(matched)
        corners = np.float64([[110, 90, 1], [300, 90, 1], [300, 330, 1], [110, 330, 1]])
        returned = (matched[0] @ np.vstack((movement, [0, 0, 1])) @ corners.T).T
        self.assertLess(np.abs(returned[:, :2] / returned[:, 2:] - corners[:, :2]).max(), 6)

    @unittest.skipUnless(surface_model.available(), "model file is missing")
    def test_new_mark_is_found_and_unchanged_view_is_clean(self):
        image, _ = textured_product()
        damaged = image.copy()
        cv.line(damaged, (150, 150), (250, 260), (15, 15, 15), 5)
        self.assertEqual(compare_photos(image, cv.convertScaleAbs(image, alpha=.93)).region_count, 0)
        self.assertGreater(compare_photos(image, damaged).region_count, 0)

    @unittest.skipUnless(surface_model.available(), "model file is missing")
    def test_weak_change_asks_for_a_second_look(self):
        image, _ = textured_product()
        changed = image.copy()
        cv.line(changed, (150, 150), (250, 260), (15, 15, 15), 5)
        novelty = np.zeros(image.shape[:2], np.float32)
        cv.circle(novelty, (200, 205), 22, 22.0, -1)
        with patch("vision.novelty_map", return_value=novelty):
            result = compare_photos(image, cv.convertScaleAbs(image, alpha=.93))
        self.assertEqual(result.region_count, 0)
        self.assertEqual(len(result.diagnostics["check_again_boxes"]), 1)
        found = compare_photos(image, changed)
        self.assertGreater(found.region_count, 0)
        picture = novelty_picture(found.novelty, found.unmarked_view)
        self.assertEqual(picture.shape, image.shape)
        self.assertGreater(int(picture[205, 200, 2]), int(picture[205, 200, 0]))

    def test_everything_still_works_without_the_model_file(self):
        image, _ = textured_product()
        damaged = image.copy()
        cv.line(damaged, (150, 150), (250, 260), (15, 15, 15), 5)
        with patch.object(surface_model, "MODEL", Path("missing.onnx")):
            self.assertGreater(compare_photos(image, damaged).region_count, 0)
            self.assertIsNone(product_recognition.recognize_product(image))


@unittest.skipUnless(surface_model.available(), "model file is missing")
class ProductNames(unittest.TestCase):
    def test_every_learned_name_has_advice(self):
        names = list(map(str, surface_model.heads()["product_names"]))
        self.assertEqual(names[0], "")
        self.assertEqual(set(names[1:]), set(product_recognition.PROFILES))

    def test_two_photos_are_averaged_and_doubt_stays_silent(self):
        names = list(map(str, surface_model.heads()["product_names"]))
        mouse, keyboard = np.zeros((2, len(names)))
        mouse[names.index("Fare")], mouse[names.index("Klavye")] = .9, .1
        keyboard[names.index("Klavye")], keyboard[0] = .55, .45
        with patch("product_recognition.product_probabilities", side_effect=[mouse, mouse]):
            self.assertEqual(product_recognition.agree_on_product(None, None).name, "Fare")
        with patch("product_recognition.product_probabilities", side_effect=[mouse, keyboard]):
            self.assertIsNone(product_recognition.agree_on_product(None, None))

    def test_an_empty_scene_gets_no_name(self):
        noise = np.random.default_rng(1).normal(128, 6, (300, 300, 3)).clip(0, 255).astype(np.uint8)
        self.assertIsNone(product_recognition.recognize_product(noise))


if __name__ == "__main__":
    unittest.main()
