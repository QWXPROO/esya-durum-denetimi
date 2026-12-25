"""Name the photographed product with a small trained layer on top of DINOv2, offline."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

import surface_model
from vision import RetakeRequired, foreground_mask

MIN_SCORE = 0.50         # Below this the app keeps quiet instead of guessing.
INPUT_SIZE = 224

# Product name -> what to look at while comparing. Every name the trained layer knows is here.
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
_SHARED_ADVICE = {
    "Ekran, köşeler, düğmeler ve bağlantı girişleri.":
        ("Tablet", "Hesap makinesi", "Sabit telefon", "Saat", "Oyun kolu", "Fotoğraf makinesi", "Projeksiyon",
         "Radyo / hoparlör", "Drone", "Terazi"),
    "Kasa köşeleri, bağlantı uçları ve kablolar.":
        ("Harici disk", "Modem", "USB bellek", "Priz / fiş",
         "Mikrofon", "Yazıcı"),
    "Gövde, kapak, düğmeler ve elektrik kablosu.":
        ("Blender / mikser", "Kahve makinesi", "Tost makinesi", "Ütü", "Saç kurutma makinesi", "Vantilatör", "Isıtıcı",
         "Dikiş makinesi", "Elektrik süpürgesi", "Mikrodalga fırın", "Buzdolabı", "Çamaşır makinesi", "Fırın / ocak"),
    "Ağız kenarı, sap veya kulp bağlantısı ve taban.":
        ("Sürahi", "Tabak / kâse", "Tava / tencere", "Vazo / saksı", "Termos", "Kova", "İçecek kutusu", "Çöp kutusu",
         "Mum", "Parfüm", "Kozmetik"),
    "Ağız veya uç kısmı, sap ve birleşim yerleri.":
        ("Bıçak", "Kaşık / çatal", "Makas", "Kalem", "Kalemtıraş", "Silgi", "Cetvel", "Diş fırçası", "El aleti",
         "Vida / çivi", "Zımba", "El feneri", "Çakmak", "Kesme tahtası"),
    "Dikişler, kumaş yüzeyi, kenarlar ve varsa fermuar veya düğme.":
        ("Giysi", "Çorap", "Eldiven", "Kravat", "Şapka / kask", "Havlu", "Yastık", "Kemer", "Cüzdan", "Kalemlik",
         "Şemsiye"),
    "Köşeler, ayaklar, birleşim yerleri ve yüzey kaplaması.":
        ("Sandalye", "Masa", "Koltuk", "Dolap / çekmece", "Raf / kitaplık", "Ayna", "Çerçeve", "Merdiven", "Sepet",
         "Lamba", "Ampul"),
    "Tekerlekler, kulplar, bağlantılar ve dış yüzey.":
        ("Valiz", "Bisiklet", "Kaykay", "Tripod", "Dambıl"),
    "Gövde yüzeyi, teller veya tuşlar ve bağlantı yerleri.":
        ("Gitar", "Keman", "Piyano / org", "Davul", "Raket"),
    "Dış yüzey, kenarlar ve varsa bağlantı parçaları.":
        ("Gözlük", "Dürbün", "Oyuncak", "Top", "Madeni para", "Takı", "Kilit"),
}
PROFILES.update({name: advice for advice, names in _SHARED_ADVICE.items() for name in names})


@dataclass(frozen=True)
class Product:
    name: str
    score: float


def _probabilities(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    interpolation = cv.INTER_AREA if min(height, width) > INPUT_SIZE else cv.INTER_CUBIC
    stored = surface_model.heads()
    vector = surface_model.class_vector(cv.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation))
    scores = stored["product_weights"] @ vector + stored["product_bias"]
    exponents = np.exp(scores - scores.max())
    return exponents / exponents.sum()


def product_probabilities(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | None:
    """Probability of every known name; the first entry means that it is not a known product."""
    if not surface_model.available() or "product_weights" not in surface_model.heads():
        return None
    try:
        # A product is often small in the frame, so read only its surroundings.
        x, y, width, height = cv.boundingRect(foreground_mask(image) if mask is None else mask)
        margin = round(.12 * max(width, height))
        image = image[max(0, y - margin):y + height + margin, max(0, x - margin):x + width + margin]
    except RetakeRequired:
        pass  # The whole photo is still useful when the outline is unclear.
    try:
        result = _probabilities(image)
    except (cv.error, ValueError, OSError):
        return None
    return result if np.isfinite(result).all() else None


def _best_product(probabilities: list[np.ndarray]) -> Product | None:
    if not probabilities:
        return None
    mean = np.mean(probabilities, axis=0)
    index = int(np.argmax(mean))
    if index == 0 or mean[index] < MIN_SCORE:
        return None
    return Product(str(surface_model.heads()["product_names"][index]), round(float(mean[index]), 3))


def agree_on_product(*images: np.ndarray, masks=None) -> Product | None:
    """Both photos show the same product, so their evidence is averaged before naming it.

    Finding the outline is the slowest step, so a finished comparison passes its masks on.
    """
    pairs = zip(images, masks or [None] * len(images))
    found = [result for image, mask in pairs if (result := product_probabilities(image, mask)) is not None]
    return _best_product(found)


def recognize_product(image: np.ndarray) -> Product | None:
    return agree_on_product(image)


def recognize_video_product(before_frames, after_frames) -> Product | None:
    chosen = []
    for frames in (before_frames, after_frames):
        indices = np.unique(np.linspace(0, len(frames) - 1, min(3, len(frames)), dtype=int))
        chosen += [frames[i] for i in indices]
    masks = [frame.outlines[0] for frame in chosen] if all(frame.outlines for frame in chosen) else None
    return agree_on_product(*(frame.image for frame in chosen), masks=masks)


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
