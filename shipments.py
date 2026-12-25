"""Keep shipments on this computer: sender photos, receiver photos and the signed delivery report."""

from base64 import b64encode
from datetime import datetime
from html import escape
from pathlib import Path
import hmac
import json
import os
import secrets
import shutil
import socket
import time

import cv2 as cv
import numpy as np

import evidence
from vision import trim_black_bars

STORE = Path(__file__).resolve().parent / "gonderiler"
PHONE_ADDRESS = Path(__file__).resolve().parent / "raporlar" / "telefon-adresi.json"
ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"  # No 0/O or 1/I, which are easy to mistype.
SENDER, RECEIVER = "gonderici", "alici"
STAGE = {SENDER: "Gönderim öncesi", RECEIVER: "Teslim sonrası"}
CLEAN, PARTIAL, LOOK, DAMAGE, RETAKE, MISSING = (
    "Değişim bulunmadı", "Kısmen incelendi", "Yakından bak", "Olası hasar", "Karşılaştırılamadı", "Fotoğraf çekilmedi")
SEAL_MARK = b"\n<!-- imza:"


def clean_code(text: str) -> str | None:
    """Return the canonical code, or None. Only canonical codes are ever used in a path."""
    letters = "".join(c for c in text.upper() if c.isalnum())
    return f"{letters[:4]}-{letters[4:]}" if len(letters) == 8 and set(letters) <= set(ALPHABET) else None


def create(item: str) -> dict:
    while True:
        code = clean_code("".join(secrets.choice(ALPHABET) for _ in range(8)))
        if not (STORE / code).exists():
            break
    (STORE / code).mkdir(parents=True)
    side = {"photos": {}, "skipped": [], "sealed_at": None}
    record = {"code": code, "id": secrets.token_hex(16), "item": item, "created_at": evidence.now().isoformat(),
              SENDER: side, RECEIVER: json.loads(json.dumps(side)), "results": None}
    save(record)
    return record


def save(record: dict) -> None:
    target = STORE / record["code"] / "kayit.json"
    fresh = target.with_suffix(".yeni")
    fresh.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(fresh, target)
            return
        except PermissionError:  # OneDrive can hold the file for a moment.
            if attempt == 9:
                raise
            time.sleep(0.1)


def load(text: str | None) -> dict | None:
    code = clean_code(text or "")
    if code is None:
        return None
    try:
        return json.loads((STORE / code / "kayit.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_all() -> list[dict]:
    records = [load(folder.name) for folder in STORE.iterdir()] if STORE.is_dir() else []
    return sorted((r for r in records if r), key=lambda r: r["created_at"], reverse=True)


def discard_draft(record: dict) -> None:
    if record[SENDER]["sealed_at"] is None:
        shutil.rmtree(STORE / record["code"], ignore_errors=True)


def photo_path(record: dict, side: str, view: str) -> Path:
    return STORE / record["code"] / f"{side}-{evidence.CAPTURE_VIEWS.index(view) + 1}.jpg"


def add_photo(record: dict, side: str, view: str, jpeg: bytes) -> None:
    if record[side]["sealed_at"] is not None:
        raise ValueError("Bu çekimler kilitlendi, değiştirilemez.")
    photo_path(record, side, view).write_bytes(jpeg)
    record[side]["photos"][view] = evidence.now().isoformat()
    record[side]["skipped"] = [v for v in record[side]["skipped"] if v != view]
    save(record)


def skip(record: dict, side: str, views) -> None:
    record[side]["skipped"] = sorted({*record[side]["skipped"], *views} - set(record[side]["photos"]))
    save(record)


def photos(record: dict, side: str) -> dict[str, bytes]:
    """Sealed photos are read through their signature, so a changed file raises ValueError."""
    if record[side]["sealed_at"] is not None:
        package = evidence.read_package((STORE / record["code"] / f"{side}.zip").read_bytes(), evidence.KEY_DB)
        if package.inspection_id != record["id"] or package.stage != STAGE[side]:
            raise ValueError("Fotoğraf paketi bu gönderiye ait değil.")
        return {view: photo.jpeg for view, photo in package.photos.items()}
    return {view: photo_path(record, side, view).read_bytes()
            for view in evidence.CAPTURE_VIEWS if view in record[side]["photos"]}


def seal(record: dict, side: str) -> None:
    pictures = photos(record, side)
    shots = [evidence.Shot(view, datetime.fromisoformat(record[side]["photos"][view]), jpeg)
             for view, jpeg in pictures.items()]
    package = evidence.make_package(record["id"], record["item"], STAGE[side], shots, evidence.KEY_DB)
    (STORE / record["code"] / f"{side}.zip").write_bytes(package)
    record[side]["sealed_at"] = evidence.now().isoformat()
    save(record)
    for view in pictures:  # The signed package now holds the originals.
        photo_path(record, side, view).unlink(missing_ok=True)


def finish(record: dict, results: dict, marked: dict) -> None:
    """Lock the receiver's photos and store the signed report. results: view -> (status, note)."""
    before, after = photos(record, SENDER), photos(record, RECEIVER)
    seal(record, RECEIVER)
    record["results"] = {view: list(value) for view, value in results.items()}
    report = sign_report(report_page(record, before, after, marked))
    (STORE / record["code"] / "teslim-raporu.html").write_bytes(report)
    save(record)


def report_bytes(record: dict) -> bytes:
    return (STORE / record["code"] / "teslim-raporu.html").read_bytes()


def local_time(text: str) -> str:
    return datetime.fromisoformat(text).astimezone().strftime("%d.%m.%Y %H:%M")


def embedded(picture) -> str:
    if isinstance(picture, bytes):
        picture = trim_black_bars(cv.imdecode(np.frombuffer(picture, np.uint8), cv.IMREAD_COLOR))
    scale = min(1, 900 / max(picture.shape[:2]))
    picture = cv.resize(picture, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    jpeg = cv.imencode(".jpg", picture, [cv.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
    return "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")


def report_page(record: dict, before: dict, after: dict, marked: dict) -> bytes:
    colors = {CLEAN: "#1a7f37", PARTIAL: "#0969da", LOOK: "#9a6700", DAMAGE: "#cf222e", RETAKE: "#57606a", MISSING: "#57606a"}
    sections = []
    for view, (status, note) in record["results"].items():
        figures = [("Gönderici", before.get(view)), ("Alıcı", after.get(view)), ("İnceleme", marked.get(view))]
        images = "".join(f'<figure><img src="{embedded(p)}" alt="{escape(view)}, {name}"><figcaption>{name}</figcaption>'
                         "</figure>" for name, p in figures if p is not None)
        sections.append(f'<section><h2>{escape(view)} <span style="color:{colors[status]}">{escape(status)}</span></h2>'
                        f"<p>{escape(note)}</p><div>{images}</div></section>")
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teslim raporu {record["code"]}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:auto;padding:16px;color:#1f2328;background:#fff}}
section{{border-top:1px solid #d0d7de;padding:8px 0;break-inside:avoid}}h2{{font-size:18px}}
section div{{display:flex;gap:8px}}figure{{margin:0;flex:1}}img{{width:100%;border-radius:6px}}
figcaption{{font-size:13px;color:#57606a}}</style></head><body>
<h1>Teslim raporu</h1>
<p><b>{escape(record["item"])}</b><br>Gönderi kodu {record["code"]}<br>
Gönderici çekimleri kilitlendi: {local_time(record[SENDER]["sealed_at"])}<br>
Alıcı teslimi tamamladı: {local_time(record[RECEIVER]["sealed_at"])}</p>
{"".join(sections)}
<p><small>Sonuçlar fotoğrafların otomatik karşılaştırmasıdır, kesin hasar tespiti değildir. Fotoğraflarda görünmeyen
yerler değerlendirilmedi.</small></p>
</body></html>""".encode("utf-8")


def report_signature(page: bytes) -> bytes:
    key = evidence.signing_key(evidence.KEY_DB, create=False)
    return hmac.digest(key, b"teslim-raporu\0" + page, "sha256").hex().encode("ascii")


def sign_report(page: bytes) -> bytes:
    return page + SEAL_MARK + report_signature(page) + b" -->\n"


def report_is_genuine(raw: bytes) -> bool:
    page, mark, _ = raw.rpartition(SEAL_MARK)
    return bool(mark) and hmac.compare_digest(raw, sign_report(page))


def qr_picture(text: str) -> np.ndarray:
    code = cv.QRCodeEncoder_create().encode(text)
    code = cv.copyMakeBorder(code, 4, 4, 4, 4, cv.BORDER_CONSTANT, value=255)
    return np.uint8(cv.resize(code, None, fx=12, fy=12, interpolation=cv.INTER_NEAREST))


def phone_address() -> str | None:
    """The address opened by telefon.py, if that program is still running."""
    try:
        saved = json.loads(PHONE_ADDRESS.read_text(encoding="utf-8"))
        with socket.create_connection(("127.0.0.1", saved["port"]), timeout=0.5):
            return f'https://{saved["host"]}/'
    except (OSError, ValueError, KeyError):
        return None
