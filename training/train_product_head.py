"""Train the product names layer on photos sorted into folders.

    py -3 -m training.train_product_head --photos KLASOR --output models/yeni-baslik.npz

KLASOR/Fare/*.jpg, KLASOR/Klavye/*.jpg ... and KLASOR/_diger/*.jpg for things without a name.
DINOv2 stays frozen; only one linear layer is learned. Every fifth photo is kept for the exam.
"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

import surface_model


def read_photos(folder):
    vectors, names = [], []
    for path in sorted(Path(folder).glob("*/*.*")):
        image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        if image is None:
            continue
        vectors.append(surface_model.class_vector(cv.resize(image, (224, 224), interpolation=cv.INTER_AREA)))
        names.append("" if path.parent.name.startswith("_") else path.parent.name.replace("+", " / "))
    return np.array(vectors, np.float32), names


def train(vectors, labels, classes, steps=500, decay=1e-3, smoothing=.05):
    """Softmax regression with Adam; rare names count more."""
    mean, spread = vectors.mean(axis=0), vectors.std(axis=0) + 1e-3
    inputs = (vectors - mean) / spread
    count = np.bincount(labels, minlength=classes)
    weight = np.clip(count.max() / np.maximum(count, 1), 1, 10)[labels]
    weight = (weight / weight.mean())[:, None]
    target = (1 - smoothing) * np.eye(classes, dtype=np.float32)[labels] + smoothing / classes
    parameters = [np.zeros((classes, vectors.shape[1]), np.float32), np.zeros(classes, np.float32)]
    first, second = [[np.zeros_like(p) for p in parameters] for _ in range(2)]
    for step in range(1, steps + 1):
        scores = inputs @ parameters[0].T + parameters[1]
        exponents = np.exp(scores - scores.max(axis=1, keepdims=True))
        error = (exponents / exponents.sum(axis=1, keepdims=True) - target) * weight / len(inputs)
        rate = .02 * (1 - step / (steps + 1)) + .0003
        for i, gradient in enumerate((error.T @ inputs + decay * parameters[0], error.sum(axis=0))):
            first[i] = .9 * first[i] + .1 * gradient
            second[i] = .999 * second[i] + .001 * gradient ** 2
            parameters[i] -= rate * (first[i] / (1 - .9 ** step)) / (np.sqrt(second[i] / (1 - .999 ** step)) + 1e-8)
    weights = parameters[0] / spread
    return weights.astype(np.float32), (parameters[1] - weights @ mean).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", required=True)
    parser.add_argument("--output", required=True)
    options = parser.parse_args()
    vectors, names = read_photos(options.photos)
    classes = ["", *sorted(set(names) - {""})]
    labels = np.array([classes.index(name) for name in names])
    exam = np.arange(len(labels)) % 5 == 4
    weights, bias = train(vectors[~exam], labels[~exam], len(classes))
    answers = np.argmax(vectors[exam] @ weights.T + bias, axis=1)
    print(f"{len(classes) - 1} names, {np.count_nonzero(~exam)} training photos")
    print(f"exam: {np.count_nonzero(answers == labels[exam])}/{np.count_nonzero(exam)} correct")
    np.savez_compressed(options.output, product_weights=weights, product_bias=bias, product_names=np.array(classes))


if __name__ == "__main__":
    main()
