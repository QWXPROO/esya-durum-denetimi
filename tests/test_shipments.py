"""Sender -> receiver flow, storage and the signed report, without touching real shipments."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest

import cv2 as cv
import numpy as np
from streamlit.testing.v1 import AppTest

import evidence
import shipments
import comparison_pages
from shipment_pages import comparison_job, judge
from tests.test_inspection import jpeg, rotated, scene
import shipment_pages
from vision import capture_problem, compare_photos, weak_border_share

APP = Path(__file__).resolve().parents[1] / "app.py"


def scratched():
    image = scene()
    points = np.array([[137, 275], [144, 282], [151, 280], [159, 295], [167, 289], [174, 299]])
    cv.polylines(image, [points], False, (30, 33, 36), 5)
    return image


class ShipmentTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for module, name, value in ((shipments, "STORE", root / "gonderiler"),
                                    (shipments, "PHONE_ADDRESS", root / "adres.json"),
                                    (evidence, "KEY_DB", root / "key.sqlite")):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def open_app(self, **query):
        app = AppTest.from_file(str(APP), default_timeout=60)
        for name, value in query.items():
            app.query_params[name] = value
        return self.checked(app.run())

    def checked(self, app):
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def click(self, app, key):
        return self.checked(app.button(key=key).click().run())

    def shoot(self, app, image):
        app.camera_input[0].upload("shot.jpg", jpeg(image)).run()
        return self.click(app, "use_shot")

    def sealed(self, views=("Üst",)):
        record = shipments.create("Kutu")
        for number, view in enumerate(views):
            shipments.add_photo(record, shipments.SENDER, view, jpeg(rotated(scene(), degrees=number)))
        shipments.seal(record, shipments.SENDER)
        return record

    def test_sender_then_receiver_through_the_screens(self):
        app = self.open_app()
        self.click(app, "go_send")
        app.text_input[0].set_value("Beyaz <b>kutu</b>")
        self.checked(app.button[-1].click().run())
        code = app.query_params["gonderi"]
        self.assertTrue(app.button(key="use_shot").disabled)
        self.shoot(app, scene())
        self.shoot(app, rotated(scene(), degrees=2))
        self.click(app, "skip_rest")
        self.click(app, "redo_Üst")
        self.shoot(app, rotated(scene(), degrees=1))
        self.click(app, "seal_sender")
        self.assertIn(code, [block.value for block in app.code])
        self.assertFalse(app.camera_input)

        receiver = self.open_app(gonderi=code)
        self.assertFalse(any(button.key == "go_home" for button in receiver.button))
        self.shoot(receiver, scratched())
        self.shoot(receiver, rotated(scene(), degrees=3))
        self.click(receiver, "compare_shipment")
        badges = " ".join(str(block.value) for block in receiver.markdown)
        self.assertIn(shipments.DAMAGE, badges)
        self.assertIn(shipments.CLEAN, badges)
        self.click(receiver, "redo_chosen")
        self.shoot(receiver, rotated(scratched(), degrees=2))
        self.click(receiver, "compare_shipment")
        self.click(receiver, "finish_delivery")
        self.assertTrue(receiver.get("download_button"))

        record = shipments.load(code)
        self.assertEqual({view: status for view, (status, _) in record["results"].items()},
                         {"Üst": shipments.DAMAGE, "Alt": shipments.CLEAN})
        report = shipments.report_bytes(record)
        self.assertTrue(shipments.report_is_genuine(report))
        self.assertNotIn(b"<b>kutu</b>", report)
        self.assertEqual(report.count(b"<img "), 6)
        self.assertEqual({path.name for path in (shipments.STORE / code).iterdir()},
                         {"kayit.json", "gonderici.zip", "alici.zip", "teslim-raporu.html"})
        again = self.open_app(sayfa="gonder", gonderi=code)
        self.assertTrue(again.get("download_button"))

    def test_locked_or_changed_photos_are_refused(self):
        record = self.sealed()
        with self.assertRaisesRegex(ValueError, "kilitlendi"):
            shipments.add_photo(record, shipments.SENDER, "Alt", jpeg(scene()))
        package = shipments.STORE / record["code"] / "gonderici.zip"
        other = self.sealed()
        package.write_bytes((shipments.STORE / other["code"] / "gonderici.zip").read_bytes())
        with self.assertRaisesRegex(ValueError, "ait değil"):
            shipments.photos(record, shipments.SENDER)
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params["gonderi"] = record["code"]
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("ait değil" in error.value for error in app.error))

    def test_report_signature_covers_every_byte(self):
        evidence.signing_key(evidence.KEY_DB, create=True)
        report = shipments.sign_report(b"<html>rapor</html>")
        self.assertTrue(shipments.report_is_genuine(report))
        for changed in (report.replace(b"rapor", b"Rapor"), report + b"x", b"<html></html>", b""):
            self.assertFalse(shipments.report_is_genuine(changed))

    def test_codes_never_become_other_paths(self):
        record = self.sealed()
        self.assertEqual(shipments.load(record["code"].lower().replace("-", " "))["code"], record["code"])
        for text in ("", None, "..", "../../app", "AAAA-AAA", "OOOO-1111"):
            self.assertIsNone(shipments.load(text))

    def test_receiver_link_cannot_reach_the_senders_screens(self):
        record = self.sealed()
        with patch.dict(os.environ, {"ESYA_GIRIS_KODU": "gizli"}):
            for query in ({}, {"kod": "yanlis"}, {"sayfa": "gonder"}, {"gonderi": record["code"], "sayfa": "gonder"}):
                app = self.open_app(**query)
                self.assertEqual(app.subheader[0].value, "Teslim alıyorum")
                self.assertFalse(any((button.key or "").startswith(("go_", "open_")) for button in app.button))
            self.assertTrue(any(b.key == "go_send" for b in self.open_app(kod="gizli").button))

    def test_unfinished_shipment_is_hidden_and_can_be_deleted(self):
        record = shipments.create("Kutu")
        app = self.open_app(gonderi=record["code"])
        self.assertTrue(any("bulunamadı" in warning.value for warning in app.warning))
        sender = self.open_app(sayfa="gonder", gonderi=record["code"])
        self.click(sender, "discard")
        self.assertIsNone(shipments.load(record["code"]))
        kept = self.sealed()
        shipments.discard_draft(kept)
        self.assertIsNotNone(shipments.load(kept["code"]))

    def test_shot_is_checked_for_a_product_leaving_the_picture(self):
        self.assertIsNone(capture_problem(scene()))
        image = scene()
        left = np.flatnonzero((np.abs(image.astype(int) - image[0, 0]).sum(axis=2) > 60).any(axis=0))[0]
        self.assertIsNotNone(capture_problem(image[:, left + 45:]))

    def test_small_shared_area_is_not_called_unchanged(self):
        result = compare_photos(scene(), rotated(scene()))
        self.assertEqual(judge(result, None)[0], shipments.CLEAN)
        result.limited, result.coverage = True, 0.25
        self.assertEqual(judge(result, None)[0], shipments.PARTIAL)

    def test_product_like_its_background_is_reported(self):
        image = np.full((640, 480, 3), 205, np.uint8)
        cv.ellipse(image, (240, 320), (110, 190), 0, 0, 360, (214, 214, 214), cv.FILLED)
        cv.rectangle(image, (170, 200), (310, 330), (30, 30, 30), cv.FILLED)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv.ellipse(mask, (240, 320), (110, 190), 0, 0, 360, 255, cv.FILLED)
        self.assertGreater(weak_border_share(image, mask), .9)
        dark = image.copy()
        dark[mask == 0] = 40
        self.assertLess(weak_border_share(dark, mask), .02)
        result = compare_photos(scene(), rotated(scene()))
        result.diagnostics["similar_background"] = True
        self.assertEqual(judge(result, None)[0], shipments.PARTIAL)

    def test_turned_phone_and_black_bars(self):
        upright = scene()[:, 60:420]
        barred = cv.copyMakeBorder(upright, 0, 0, 300, 340, cv.BORDER_CONSTANT, value=(0, 0, 0))
        shown = cv.imdecode(np.frombuffer(comparison_pages.without_bars(jpeg(barred)), np.uint8), cv.IMREAD_COLOR)
        self.assertLess(shown.shape[1], upright.shape[1] + 20)
        self.assertEqual(comparison_pages.without_bars(jpeg(upright)), jpeg(upright))
        self.assertIn("dikey", comparison_pages.shot_problem(jpeg(scene()), jpeg(upright)) or "")

    def test_same_pair_is_compared_once(self):
        pair = jpeg(scene()), jpeg(rotated(scene(), degrees=4))
        with patch.object(shipment_pages, "examine_pair", return_value=(None, None)) as work:
            first = comparison_job(*pair)
            self.assertIs(comparison_job(*pair), first)
            first.result()
        self.assertEqual(work.call_count, 1)
        shipment_pages._JOBS.clear()

    def test_home_offers_every_screen_and_practice_saves_nothing(self):
        app = self.open_app()
        keys = {button.key for button in app.button}
        self.assertTrue({"go_send", "go_receive", "go_video", "go_deneme", "go_dogrula"} <= keys)
        self.click(app, "go_deneme")
        app.camera_input[0].upload("a.jpg", jpeg(scene())).run()
        self.click(app, "keep_before")
        app.camera_input[0].upload("b.jpg", jpeg(scratched())).run()
        self.click(app, "compare_pair")
        self.assertIn(shipments.DAMAGE, " ".join(str(block.value) for block in app.markdown))
        self.assertFalse(shipments.STORE.exists())
        self.click(app, "go_home")
        self.click(app, "go_video")
        self.assertEqual(len(app.file_uploader), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
