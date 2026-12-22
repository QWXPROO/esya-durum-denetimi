"""Generate labelled aligned examples and train an offline small NumPy neural network."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from cover_learning import FEATURE_COUNT, MIN_COVER_SCORE, MODEL_PATH, change_proposals, cover_probability, sigmoid

CLASSES = ("clean", "damage", "cover")
TRAIN_FAMILIES = ("box", "phone", "mouse", "bottle")
HELD_OUT_FAMILIES = ("keyboard", "headphones", "paper")


def product(family, rng):
    height, width = 270, 360
    image = np.full((height, width, 3), rng.integers(15, 55, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    if family == "mouse":
        cv.ellipse(mask, (180, 135), (90, 108), 0, 0, 360, 255, -1)
    elif family == "headphones":
        cv.ellipse(mask, (180, 135), (135, 90), 0, 180, 360, 255, 55)
        cv.rectangle(mask, (44, 113), (116, 225), 255, -1)
        cv.rectangle(mask, (244, 113), (316, 225), 255, -1)
    elif family == "bottle":
        cv.rectangle(mask, (144, 30), (216, 80), 255, -1)
        cv.ellipse(mask, (180, 143), (81, 107), 0, 0, 360, 255, -1)
    elif family == "keyboard":
        cv.rectangle(mask, (24, 63), (336, 207), 255, -1)
    elif family == "phone":
        cv.rectangle(mask, (107, 20), (253, 250), 255, -1)
    else:
        cv.rectangle(mask, (48, 36), (312, 234), 255, -1)
    color = rng.integers(65, 210, 3)
    image[mask > 0] = color
    for _ in range(115):
        x, y = rng.integers((0, 0), (width, height))
        if mask[y, x]:
            shade = tuple(map(int, np.clip(color + rng.integers(-45, 45, 3), 0, 255)))
            cv.circle(image, (int(x), int(y)), int(rng.integers(1, 4)), shade, -1)
    if family == "keyboard":
        for x in range(48, 320, 25):
            for y in range(80, 198, 24):
                cv.rectangle(image, (x, y), (x+16, y+16), tuple(map(int, np.clip(color-25,0,255))), 1)
    image[mask == 0] = image[0, 0]
    return image, mask


def scene(family, kind, rng):
    before, mask = product(family, rng)
    after = before.copy()
    truth = np.zeros_like(mask)
    clearance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    xs, ys = np.nonzero(clearance >= 22)[::-1]
    choice = int(rng.integers(len(xs)))
    x, y = int(xs[choice]), int(ys[choice])
    radius = max(9, min(int(clearance[y, x] * .83), int(rng.integers(16, 43))))
    color = before[y, x].astype(np.int32)
    if kind == "cover":
        # Paper, adhesive label, tape-like rectangle, and irregular rounded paper.
        if rng.random() < .48:
            points = cv.boxPoints(((x, y), (radius * 1.7, radius * 1.1), float(rng.integers(-35, 36))))
            cv.fillConvexPoly(truth, np.int32(points), 255)
        elif rng.random() < .65:
            cv.ellipse(truth, (x, y), (radius, max(8, radius*2//3)), int(rng.integers(0,180)), 0, 360, 255, -1)
        else:
            points = np.array([[x-radius,y-6],[x-radius//2,y-radius],[x+radius,y-radius//2],
                               [x+radius-5,y+radius//2],[x-radius//2,y+radius]])
            cv.fillConvexPoly(truth, points.astype(np.int32), 255)
        truth &= mask
        added = np.clip(color + rng.choice((-1,1)) * rng.integers(55, 120, 3), 5, 250)
        after[truth>0] = added
        if rng.random() < .65:
            detail = after.copy()
            cv.putText(detail, "5", (x-8, y+7), cv.FONT_HERSHEY_SIMPLEX, .65,
                       tuple(map(int, np.clip(added-90,0,255))), 2)
            after[truth>0] = detail[truth>0]
    elif kind == "damage":
        mode = int(rng.integers(3))
        if mode == 0:
            cv.line(truth, (x-radius,y-radius//2), (x+radius,y+radius//2), 255, int(rng.integers(2,6)))
        elif mode == 1:
            cv.ellipse(truth, (x,y), (max(5,radius//2),max(4,radius//3)), 0, 0, 360, 255, -1)
        else:
            points=np.array([(x-radius,y),(x-4,y-radius//2),(x+4,y+radius//2),(x+radius,y-5)])
            cv.polylines(truth,[points],False,255,5)
        truth &= mask
        after[truth>0] = np.clip(color - rng.integers(30,100,3),0,255)
    elif kind == "clean":
        # Local soft shadow or illumination gradient, plus minor image noise.
        yy, xx = np.indices(mask.shape)
        fade = 1 - rng.uniform(.12,.45)*np.exp(-(((xx-x)/(radius+15))**2+((yy-y)/(radius+15))**2))
        after = np.clip(after.astype(float)*fade[:,:,None],0,255).astype(np.uint8)
    gain = rng.uniform(.83, 1.16)
    after = np.clip(after.astype(float)*gain + rng.normal(0,1.2,after.shape),0,255).astype(np.uint8)
    return before, after, mask, truth


def samples(families, count, seed):
    rng = np.random.default_rng(seed)
    rows, labels, groups = [], [], []
    for family in families:
        for case in range(count):
            kind = CLASSES[case % len(CLASSES)]
            before, after, mask, truth = scene(family, kind, rng)
            for contour, features in change_proposals(before, after, mask):
                fill = np.zeros_like(mask)
                cv.drawContours(fill, [contour], -1, 255, -1)
                overlap = cv.countNonZero(fill & truth) / max(1,cv.countNonZero(fill))
                rows.append(features)
                labels.append(int(kind == "cover" and overlap >= .6))
                groups.append(family)
    return np.asarray(rows, np.float32).reshape(-1, FEATURE_COUNT), np.asarray(labels, np.int32), groups


def evaluate(model, rows, labels, groups):
    predictions=np.array([cover_probability(model,row)>=MIN_COVER_SCORE for row in rows])
    def metrics(selected):
        truth=labels[selected] == 1
        predicted=predictions[selected]
        tp=int(np.sum(truth & predicted)); fp=int(np.sum(~truth & predicted))
        fn=int(np.sum(truth & ~predicted)); tn=int(np.sum(~truth & ~predicted))
        return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
                "precision":round(tp/max(1,tp+fp),3),"recall":round(tp/max(1,tp+fn),3)}
    return {"all":metrics(np.ones(len(labels),bool)),
            "by_family":{family:metrics(np.asarray(groups)==family) for family in sorted(set(groups))}}


def fit_network(x, y, seed):
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .01)
    data = (x - mean) / scale
    hidden = 24
    model = {
        "mean": mean, "scale": scale,
        "hidden_weights": rng.normal(0, .25, (FEATURE_COUNT, hidden)),
        "hidden_bias": np.zeros(hidden),
        "output_weights": rng.normal(0, .25, hidden),
        "output_bias": np.zeros(()),
    }
    keys = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    moments = {key: np.zeros_like(model[key]) for key in keys}
    squares = {key: np.zeros_like(model[key]) for key in keys}
    class_weight = np.where(y == 1, len(y)/max(1,2*y.sum()), len(y)/max(1,2*(len(y)-y.sum())))
    for step in range(1, 501):
        activations = np.tanh(data @ model["hidden_weights"] + model["hidden_bias"])
        prediction = sigmoid(activations @ model["output_weights"] + model["output_bias"])
        error = (prediction - y) * class_weight / len(y)
        hidden_error = error[:, None] * model["output_weights"] * (1 - activations**2)
        gradients = {
            "hidden_weights": data.T @ hidden_error + .001*model["hidden_weights"],
            "hidden_bias": hidden_error.sum(axis=0),
            "output_weights": activations.T @ error + .001*model["output_weights"],
            "output_bias": error.sum(),
        }
        for key in keys:
            moments[key] = .9*moments[key] + .1*gradients[key]
            squares[key] = .999*squares[key] + .001*gradients[key]**2
            model[key] -= .012*(moments[key]/(1-.9**step))/(np.sqrt(squares[key]/(1-.999**step))+1e-8)
    return model


def train(count, seed):
    x, y, _ = samples(TRAIN_FAMILIES,count,seed)
    model = fit_network(x,y,seed)
    test_x,test_y,test_groups=samples(HELD_OUT_FAMILIES,count//2,seed+1000)
    report={"seed":seed,"train_families":list(TRAIN_FAMILIES),
            "holdout_families":list(HELD_OUT_FAMILIES),"train_proposals":len(y),
            "test_proposals":len(test_y),"train_cover_proposals":int(y.sum()),
            "test_cover_proposals":int(test_y.sum()),
            "threshold":MIN_COVER_SCORE,"holdout":evaluate(model,test_x,test_y,test_groups)}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(MODEL_PATH, **model)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples",type=int,default=96,help="generated pairs per training family")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    report=train(args.examples,args.seed)
    (Path(__file__).resolve().parents[1] / "evaluation/results/cover-model-metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
