"""Package camera bytes with signed session metadata for this installation."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile
import hmac
import json
import secrets
import sqlite3
import zlib

MAX_SHOTS = 6
MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_PACKAGE_BYTES = 50 * 1024 * 1024
CODE_VIEW = "Kodlu genel çekim"
DETAIL_VIEWS = ("Üst", "Alt", "Yan", "Ön", "Arka")
CAPTURE_VIEWS = ("Genel görünüm", *DETAIL_VIEWS)
VIEWS = ("Genel görünüm", "Ön", "Arka", "Sol", "Sağ", "Üst", "Alt", "Ayrıntı / bağlantı")
STAGES = ("Gönderim öncesi", "Teslim sonrası", "Bağımsız durum kaydı")
KEY_DB = Path(__file__).resolve().parent / ".private" / "evidence.sqlite3"


@dataclass(frozen=True)
class Shot:
    view: str
    accepted_at: datetime
    jpeg: bytes


@dataclass(frozen=True)
class VerifiedPhoto:
    challenge: str | None
    accepted_at: str
    jpeg: bytes
    recognized_code: str | None = None


@dataclass(frozen=True)
class VerifiedPackage:
    inspection_id: str
    item: str
    stage: str
    photos: dict[str, VerifiedPhoto]


def now() -> datetime:
    return datetime.now(timezone.utc)


def signing_key(path: Path, *, create: bool) -> bytes:
    if not create and not path.is_file():
        raise ValueError("Bu sunucuda paketi doğrulamak için gereken anahtar bulunamadı.")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        if create:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS signing_key (id INTEGER PRIMARY KEY, secret BLOB NOT NULL)"
            )
            connection.execute(
                "INSERT OR IGNORE INTO signing_key (id, secret) VALUES (1, ?)", (secrets.token_bytes(32),)
            )
        row = connection.execute("SELECT secret FROM signing_key WHERE id = 1").fetchone()
    if row is None:
        raise ValueError("Sunucu anahtarı okunamadı.")
    return row[0]


def make_package(inspection_id, item, stage, shots, key_path: Path = KEY_DB) -> bytes:
    if stage not in STAGES:
        raise ValueError("Çekim aşaması geçersiz.")
    if not 1 <= len(shots) <= MAX_SHOTS:
        raise ValueError("Paket için en az bir fotoğraf gerekli.")
    views = {shot.view for shot in shots}
    if len(views) != len(shots) or not views.issubset(CAPTURE_VIEWS):
        raise ValueError("Çekimlerin görünüm kayıtları geçersiz.")

    entries = []
    photos = {}
    for number, shot in enumerate(shots, start=1):
        if len(shot.jpeg) > MAX_PHOTO_BYTES or not shot.jpeg.startswith(b"\xff\xd8"):
            raise ValueError("Her çekim en fazla 8 MB boyutunda bir JPEG olmalı.")
        name = f"fotograflar/{number:02}.jpg"
        photos[name] = shot.jpeg
        entries.append({
            "file": name,
            "view": shot.view,
            "accepted_by_server_at_utc": shot.accepted_at.isoformat(),
            "sha256": sha256(shot.jpeg).hexdigest(),
        })
    report = {
        "version": 3,
        "inspection_id": inspection_id,
        "item": item,
        "stage": stage,
        "created_at_utc": now().isoformat(),
        "signature_scheme": "HMAC-SHA256",
        "capture_source_declared_by_application": "streamlit.camera_input",
        "captures": entries,
    }
    manifest = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
    signature = hmac.digest(signing_key(key_path, create=True), manifest, "sha256").hex()

    with BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
            archive.writestr("manifest.json", manifest)
            archive.writestr("manifest.hmac", signature)
            for name, jpeg in photos.items():
                archive.writestr(name, jpeg)
        return buffer.getvalue()


def read_package(raw: bytes, key_path: Path = KEY_DB) -> VerifiedPackage:
    if len(raw) > MAX_PACKAGE_BYTES:
        raise ValueError("Kanıt paketi 50 MB sınırını aşıyor.")
    try:
        with ZipFile(BytesIO(raw)) as archive:
            members = archive.infolist()
            names = {member.filename for member in members}
            if len(names) != len(members) or not 3 <= len(members) <= MAX_SHOTS + 2:
                raise ValueError("Kanıt paketinin dosya listesi geçersiz.")
            if archive.getinfo("manifest.json").file_size > 16_384 or archive.getinfo("manifest.hmac").file_size != 64:
                raise ValueError("Kanıt paketinin kayıt dosyaları geçersiz.")
            manifest = archive.read("manifest.json")
            supplied = archive.read("manifest.hmac")
            expected = hmac.digest(signing_key(key_path, create=False), manifest, "sha256").hex().encode("ascii")
            if not hmac.compare_digest(supplied, expected):
                raise ValueError("Paket imzası geçersiz veya paket başka bir sunucudan.")
            report = json.loads(manifest)
            version = report["version"]
            if version not in (1, 2, 3) or report["stage"] not in STAGES:
                raise ValueError("Kanıt paketi biçimi desteklenmiyor.")

            photos = {}
            expected_names = {"manifest.json", "manifest.hmac"}
            for index, entry in enumerate(report["captures"]):
                name, view = entry["file"], entry["view"]
                valid_views = CAPTURE_VIEWS
                if version == 1:
                    valid_views = VIEWS
                elif version == 2:
                    valid_views = (CODE_VIEW,) if index == 0 else DETAIL_VIEWS
                if name in expected_names or view in photos or view not in valid_views:
                    raise ValueError("Fotoğraf kayıtları geçersiz.")
                if archive.getinfo(name).file_size > MAX_PHOTO_BYTES:
                    raise ValueError("Paket içindeki fotoğraf çok büyük.")
                jpeg = archive.read(name)
                if not hmac.compare_digest(sha256(jpeg).hexdigest(), entry["sha256"]):
                    raise ValueError("Paket içindeki fotoğraf kayıtla eşleşmiyor.")
                challenge = entry.get("challenge") if version < 3 else None
                recognized = entry.get("recognized_code") if version == 2 else None
                if version == 2:
                    if index == 0 and (not recognized or recognized != challenge):
                        raise ValueError("Genel çekim kodu kayıtla eşleşmiyor.")
                    if index > 0 and (challenge is not None or recognized is not None):
                        raise ValueError("Detay çekimi kaydı geçersiz.")
                photos[view] = VerifiedPhoto(challenge, entry["accepted_by_server_at_utc"], jpeg, recognized)
                expected_names.add(name)
            if len(photos) < (2 if version == 2 else 1) or expected_names != names:
                raise ValueError("Paketin dosyaları kayıtla eşleşmiyor.")
    except (BadZipFile, KeyError, TypeError, RuntimeError, UnicodeError, NotImplementedError, json.JSONDecodeError, zlib.error) as error:
        raise ValueError("Geçerli bir kanıt ZIP dosyası kullan.") from error

    return VerifiedPackage(report["inspection_id"], report["item"], report["stage"], photos)
