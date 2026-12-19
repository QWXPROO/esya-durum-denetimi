"""Offline MobileNetV2 recognition and optional product-specific guidance."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2 as cv
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "mobilenet-v2.onnx"
_LOCK = Lock()
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

PROFILES = {
    "Fare": "Tekerlek, sol ve sağ tuşlar ve gövde birleşimleri.",
    "Telefon": "Ekran ve gövde köşeleri, kamera çevresi ve şarj bağlantısı.",
    "Klavye": "Tuşlar, kasa köşeleri ve kablo girişi.",
    "Dizüstü bilgisayar": "Ekran, menteşeler, kasa köşeleri ve bağlantılar.",
    "Kulaklık": "Menteşe ve bağlantılar, pedler veya silikon uçlar.",
    "Kutu": "Köşeler, kat çizgileri, bant ve birleşimler.",
    "Kâğıt / peçete": "Dış kenarlar, kat çizgileri ve yüzeydeki delikler.",
    "Şişe": "Ağız ve kapak, boyun, gövde ve taban.",
    "Bardak": "Ağız, gövde ve varsa kulp bağlantısı.",
    "Kumanda": "Tuşlar, pil kapağı ve gövde birleşimi.",
    "Ayakkabı": "Burun, dikişler ve taban birleşimi.",
    "Çanta": "Askı ve sap bağlantıları, dikişler ve fermuar.",
    "Monitör": "Ekran, çerçeve köşeleri, ayak ve bağlantılar.",
    "Kitap / defter": "Kapak, cilt, köşeler ve sayfa kenarları.",
    "Demlik": "Ağız, sap bağlantısı ve kapak.",
}

# ImageNet indices from the OpenCV Zoo MobileNet label list.
_LABELS = {
    414: "Çanta", 478: "Kutu", 487: "Telefon", 504: "Bardak",
    508: "Klavye", 590: "Telefon", 620: "Dizüstü bilgisayar", 664: "Monitör",
    673: "Fare", 681: "Dizüstü bilgisayar", 748: "Çanta", 761: "Kumanda",
    770: "Ayakkabı", 849: "Demlik", 878: "Klavye", 898: "Şişe", 907: "Şişe",
}


@dataclass(frozen=True)
class Product:
    name: str
    score: float


@lru_cache(maxsize=1)
def load_model():
    return cv.dnn.readNet(str(MODEL))


def recognize_product(image: np.ndarray) -> Product | None:
    if not MODEL.is_file():
        return None
    rgb = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2RGB), (224, 224), interpolation=cv.INTER_AREA)
    normalized = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    try:
        with _LOCK:
            model = load_model()
            model.setInput(cv.dnn.blobFromImage(normalized))
            logits = model.forward().reshape(-1)
    except (cv.error, ValueError, OSError):
        return None
    if logits.size != 1000 or not np.isfinite(logits).all():
        return None
    top = np.argsort(logits)[-2:]
    label = _LABELS.get(int(top[-1]))
    exponents = np.exp(logits - logits[top[-1]])
    score = float(1.0 / exponents.sum())
    if label is None or score < 0.24 or logits[top[-1]] - logits[top[-2]] < 0.55:
        return None
    return Product(label, round(score, 3))


def agree_on_product(*images: np.ndarray) -> Product | None:
    predictions = [recognize_product(image) for image in images]
    valid = [prediction for prediction in predictions if prediction is not None]
    if not valid or len({prediction.name for prediction in valid}) != 1:
        return None
    strongest = max(valid, key=lambda prediction: prediction.score)
    return strongest if len(valid) >= 2 or strongest.score >= 0.55 else None

# These are coarse image zones. They deliberately make no claim that a
# specific physical part is visible in a given pose.
def finding_zones(image, findings, profile: str) -> list[dict]:
    subject = np.uint8(np.any(image != 0, axis=2))
    x, y, width, height = cv.boundingRect(subject)
    if width == 0 or height == 0:
        return []
    assigned = []
    for index, finding in enumerate(findings, 1):
        bx, by, bw, bh = finding.box
        px = (bx + bw / 2 - x) / width
        py = (by + bh / 2 - y) / height
        if profile == "Fare":
            narrow = px if height >= width else py
            if narrow < .18 or narrow > .82:
                zone = "Yan gövde"
            elif .39 <= narrow <= .61:
                zone = "Orta şerit"
            else:
                zone = "Üst gövde"
        elif profile in {"Telefon", "Klavye", "Dizüstü bilgisayar", "Monitör"}:
            zone = "Kasa kenarı" if min(px, py, 1-px, 1-py) < .17 else "Orta yüzey"
        elif profile in {"Şişe", "Bardak", "Demlik"}:
            zone = "Uç bölge" if min(py, 1-py) < .23 else "Gövde"
        elif profile in {"Kutu", "Kitap / defter", "Kâğıt / peçete"}:
            near_x = min(px, 1-px) < .22
            near_y = min(py, 1-py) < .22
            zone = "Köşe" if near_x and near_y else ("Kenar" if near_x or near_y else "Yüzey")
        else:
            zone = "Kenar" if min(px, py, 1-px, 1-py) < .16 else "Yüzey"
        assigned.append({"finding": index, "zone": zone})
    return assigned

def recognize_video_product(before_frames, after_frames) -> Product | None:
    groups = []
    for frames in (before_frames, after_frames):
        indices = np.unique(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int))
        groups.append([prediction for i in indices if (prediction := recognize_product(frames[i].image)) is not None])
    candidates = [prediction for group in groups for prediction in group]
    if not candidates:
        return None
    names = {prediction.name for prediction in candidates}
    if len(names) != 1:
        return None
    if all(groups) or len(candidates) >= 3:
        strongest = max(candidates, key=lambda item: item.score)
        return strongest
    return None
