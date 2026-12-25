"""Shared access to the small pretrained vision model (DINOv2-small, run by OpenCV)."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2 as cv
import numpy as np

FOLDER = Path(__file__).resolve().parent / "models"
MODEL = FOLDER / "dinov2-small.onnx"
HEADS = FOLDER / "dinov2-heads.npz"
PATCH = 14
_LAYERS = ("last_hidden_state", "/encoder/layer.10/Add_1_output_0",
           "/encoder/layer.9/Add_1_output_0", "/encoder/layer.8/Add_1_output_0")
_LOCK = Lock()
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(maxsize=1)
def _network():
    return cv.dnn.readNetFromONNX(str(MODEL))


@lru_cache(maxsize=1)
def heads() -> dict[str, np.ndarray]:
    with np.load(HEADS) as stored:
        return {name: stored[name].astype(np.float32) if stored[name].dtype == np.float16 else stored[name]
                for name in stored.files}


def available() -> bool:
    return MODEL.is_file() and HEADS.is_file()


def _run(image: np.ndarray) -> list[np.ndarray]:
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = cv.dnn.blobFromImage((rgb - _MEAN) / _STD)
    with _LOCK:
        network = _network()
        network.setInput(blob)
        return [layer[0] for layer in network.forward(_LAYERS)]


def class_vector(image: np.ndarray) -> np.ndarray:
    """Describe a whole picture: the summary token and the mean surface patch."""
    tokens = _run(image)[0]
    return np.concatenate((tokens[0], tokens[1:].mean(axis=0)))


def patch_vectors(image: np.ndarray) -> np.ndarray:
    """Describe every 14 x 14 patch; the product of two rows is their mean cosine similarity."""
    stored = heads()
    vectors = []
    for index, layer in enumerate(_run(image)):
        patches = layer[1:]
        if index:  # Inner layers need the model's own final normalisation.
            patches = patches - patches.mean(axis=1, keepdims=True)
            patches = patches / np.sqrt(patches.var(axis=1, keepdims=True) + 1e-6)
            patches = patches * stored["norm_scale"] + stored["norm_offset"]
        vectors.append(patches / np.linalg.norm(patches, axis=1, keepdims=True))
    return np.concatenate(vectors, axis=1) / np.sqrt(len(vectors))
