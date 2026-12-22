"""Reproducibly train and evaluate scratch, dent and tear candidate classification."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from damage_learning import (DAMAGE_LABELS, FEATURE_COUNT, MIN_DAMAGE_SCORE, MIN_NEW_DENT_SCORE, MODEL_PATH,
                             damage_features, damage_probabilities, dent_regions, softmax)
from training.train_cover_model import TRAIN_FAMILIES, HELD_OUT_FAMILIES, product


def make_example(family, kind, rng):
    before, reference = product(family, rng)
    after = before.copy()
    aligned = reference.copy()
    truth = np.zeros_like(reference)
    clearance = cv.distanceTransform(reference, cv.DIST_L2, 5)
    ys, xs = np.nonzero(clearance >= 24)
    index = int(rng.integers(len(xs)))
    x, y = int(xs[index]), int(ys[index])
    radius = max(10, min(int(clearance[y, x] * .76), int(rng.integers(16, 42))))
    surface = before[y, x].astype(np.float32)
    yy, xx = np.indices(reference.shape)
    if kind == 1:
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        points = np.array([np.array([x,y]) + step * radius * direction + rng.normal(0,1.7,2)
                           for step in np.linspace(-1, 1, 6)], dtype=np.int32)
        cv.polylines(truth, [points], False, 255, int(rng.integers(2, 6)))
        truth &= reference
        shade = rng.choice((-1, 1), p=(.75, .25)) * rng.uniform(38, 105)
        after[truth > 0] = np.clip(after[truth > 0].astype(float) + shade, 0, 255)
    elif kind == 2:
        angle = rng.uniform(0, 2*np.pi)
        axis = ((xx-x)*np.cos(angle) + (yy-y)*np.sin(angle))/max(1,radius)
        cross = (-(xx-x)*np.sin(angle) + (yy-y)*np.cos(angle))/max(1,radius)
        field = np.exp(-2.5*(axis**2 + cross**2)) * axis * rng.uniform(140, 250)
        field[reference == 0] = 0
        truth[np.abs(field) > 8] = 255
        after = np.clip(after.astype(float)+field[:,:,None], 0, 255).astype(np.uint8)
    elif kind == 3:
        # A jagged edge notch or an internal hole removes visible material.
        if rng.random() < .75:
            contours, _ = cv.findContours(reference, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            edge_points = np.concatenate(contours).reshape(-1,2)
            edge = edge_points[int(rng.integers(len(edge_points)))]
            direction = np.array([x,y])-edge
            direction = direction/max(1,np.linalg.norm(direction))
            normal = np.array([-direction[1],direction[0]])
            depth = rng.uniform(11, 27)
            width = rng.uniform(6, 19)
            points = np.array([edge-normal*width-direction*4,
                               edge+direction*depth*.65-normal*width*.35,
                               edge+direction*depth,
                               edge+direction*depth*.45+normal*width*.30,
                               edge+normal*width-direction*4], dtype=np.int32)
            cv.fillPoly(truth,[points],255)
        else:
            angles = np.linspace(0, 2*np.pi, 9, endpoint=False)
            r = rng.uniform(.25, .65, len(angles))*radius
            points = np.column_stack((x+r*np.cos(angles),y+r*np.sin(angles))).astype(np.int32)
            cv.fillPoly(truth,[points],255)
        truth &= reference
        aligned[truth > 0] = 0
        after[truth > 0] = before[0,0]
    else:
        mode = int(rng.integers(5))
        if mode == 0:
            field = -rng.uniform(25, 85)*np.exp(-(((xx-x)/radius)**2+((yy-y)/radius)**2))
            field[reference == 0] = 0
            truth[np.abs(field)>8] = 255
            after = np.clip(after.astype(float)+field[:,:,None],0,255).astype(np.uint8)
        elif mode == 1:
            cv.ellipse(truth,(x,y),(radius,max(7,radius//2)),0,0,360,255,-1)
            truth &= reference
            after[truth>0] = np.clip(surface+rng.choice((-1,1))*rng.integers(45,105,3),0,255)
        elif mode == 2:
            cv.rectangle(truth,(x-radius,y-radius//2),(x+radius,y+radius//2),255,-1)
            truth &= reference
            after[truth>0] = np.clip(surface+rng.choice((-1,1))*rng.integers(40,100,3),0,255)
        elif mode == 3:
            cv.ellipse(truth,(x,y),(radius,max(8,radius*2//3)),0,0,360,255,-1)
            truth &= reference
            moved = np.roll(before, rng.choice([3,5,7]), axis=1)
            after[truth>0] = moved[truth>0]
        else:
            # A reflection changes one sign of illumination over a small area.
            field = rng.uniform(30,90)*np.exp(-(((xx-x)/(radius*.6))**2+((yy-y)/(radius*1.4))**2))
            field[reference == 0] = 0
            truth[np.abs(field)>8] = 255
            after = np.clip(after.astype(float)+field[:,:,None],0,255).astype(np.uint8)
    gain = rng.uniform(.86, 1.14)
    after = np.clip(after.astype(float)*gain+rng.normal(0, 1.5, after.shape),0,255).astype(np.uint8)
    margin = int(rng.choice([3,5,7,9]))
    region = cv.dilate(truth, np.ones((margin, margin), np.uint8))
    region &= reference
    return before, after, region, reference, aligned


def observed_regions(before, after, reference, aligned):
    from vision import RetakeRequired, contour_losses, structural_candidates

    common = reference & aligned
    safe = cv.erode(common, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    if cv.countNonZero(safe) < 1600:
        return []
    old, new = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in (before, after)]
    try:
        marked, _, _ = structural_candidates(old, new, common, safe)
    except RetakeRequired:
        marked = np.zeros_like(common)
    missing = contour_losses(reference, aligned, old, new, common)
    grouped = cv.morphologyEx(marked | missing, cv.MORPH_CLOSE,
                              cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    contours, _ = cv.findContours(grouped, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        region = np.zeros_like(common)
        cv.drawContours(region, [contour], -1, 255, cv.FILLED)
        regions.append(region)
    return regions + dent_regions(before, after, common, safe)


def samples(families, count, seed):
    rng = np.random.default_rng(seed)
    rows, labels, groups = [], [], []
    for family in families:
        for case in range(count):
            label = case % len(DAMAGE_LABELS)
            before, after, truth, reference, aligned = make_example(family, label, rng)
            for region in [truth] + observed_regions(before, after, reference, aligned):
                features = damage_features(before, after, region, reference, aligned)
                if features is None:
                    continue
                overlap = cv.countNonZero(region & truth) / max(1, cv.countNonZero(region))
                if label != 0 and .15 <= overlap < .45:
                    continue
                rows.append(features)
                labels.append(label if overlap >= .45 else 0)
                groups.append(family)
    return np.asarray(rows,np.float32), np.asarray(labels,np.int32), groups


def fit_network(x, y, seed):
    rng = np.random.default_rng(seed)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .005)
    data = (x-mean)/scale
    hidden, classes = 32, len(DAMAGE_LABELS)
    model = {"mean":mean, "scale":scale,
             "hidden_weights":rng.normal(0,.22,(FEATURE_COUNT,hidden)),
             "hidden_bias":np.zeros(hidden),
             "output_weights":rng.normal(0,.22,(hidden,classes)),
             "output_bias":np.zeros(classes)}
    target = np.eye(classes)[y]
    weights = len(y) / np.maximum(1, classes * np.bincount(y, minlength=classes))
    keys = ("hidden_weights","hidden_bias","output_weights","output_bias")
    first = {key:np.zeros_like(model[key]) for key in keys}
    second = {key:np.zeros_like(model[key]) for key in keys}
    for step in range(1, 601):
        h = np.tanh(data@model["hidden_weights"]+model["hidden_bias"])
        scores = softmax(h@model["output_weights"]+model["output_bias"])
        error = (scores-target)*weights[y,None]/len(y)
        hidden_error = (error@model["output_weights"].T)*(1-h**2)
        gradients = {"hidden_weights":data.T@hidden_error+.001*model["hidden_weights"],
                     "hidden_bias":hidden_error.sum(axis=0),
                     "output_weights":h.T@error+.001*model["output_weights"],
                     "output_bias":error.sum(axis=0)}
        for key in keys:
            first[key] = .9*first[key]+.1*gradients[key]
            second[key] = .999*second[key]+.001*gradients[key]**2
            model[key] -= .01*(first[key]/(1-.9**step))/(np.sqrt(second[key]/(1-.999**step))+1e-8)
    return model


def evaluate(model, x, y, groups):
    scores = damage_probabilities(model,x)
    predicted = scores.argmax(axis=1)
    accepted = scores.max(axis=1) >= MIN_DAMAGE_SCORE
    def metrics(selection):
        truth, guess, sure = y[selection], predicted[selection], accepted[selection]
        confusion = [[int(np.sum((truth==a)&(guess==b)&sure)) for b in range(len(DAMAGE_LABELS))]
                     for a in range(len(DAMAGE_LABELS))]
        return {"cases":len(truth), "accepted":int(sure.sum()),
                "correct":int(np.sum((truth==guess)&sure)), "uncertain":int((~sure).sum()),
                "confusion_rows_true_columns_predicted":confusion}
    return {"all":metrics(np.ones(len(y),bool)),
            "by_family":{name:metrics(np.asarray(groups)==name) for name in sorted(set(groups))}}


def calibrate_new_dents(model, seed=813):
    """Measure supplements on fresh simulations from the training families."""
    rng = np.random.default_rng(seed)
    cases = []
    for family in TRAIN_FAMILIES:
        for index in range(28):
            label = index % len(DAMAGE_LABELS)
            before, after, _, reference, aligned = make_example(family, label, rng)
            common = reference & aligned
            safe = cv.erode(common, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
            best = 0.0
            for region in dent_regions(before, after, common, safe):
                features = damage_features(before, after, region, reference, aligned)
                if features is None:
                    continue
                scores = damage_probabilities(model, features)
                if int(scores.argmax()) == 2:
                    best = max(best, float(scores[2]))
            cases.append((label, best))
    return {"seed": seed, "cases":len(cases), "true_dents":sum(label==2 for label,_ in cases),
            "selected_threshold":MIN_NEW_DENT_SCORE,
            "thresholds":[{"threshold":threshold,
                           "true":sum(label==2 and score>=threshold for label,score in cases),
                           "false":sum(label!=2 and score>=threshold for label,score in cases)}
                          for threshold in (.85,.90,.93,.96)]}


def train(count, seed):
    x,y,_ = samples(TRAIN_FAMILIES,count,seed)
    model=fit_network(x,y,seed)
    test_x,test_y,groups=samples(HELD_OUT_FAMILIES,count//2,seed+1000)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(MODEL_PATH,**model)
    return {"seed":seed, "class_order":list(DAMAGE_LABELS), "train_families":list(TRAIN_FAMILIES),
            "holdout_families":list(HELD_OUT_FAMILIES), "training_regions":len(y),
            "threshold":MIN_DAMAGE_SCORE, "holdout":evaluate(model,test_x,test_y,groups),
            "new_dent_calibration":calibrate_new_dents(model)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=96)
    parser.add_argument("--seed", type=int, default=73)
    args=parser.parse_args()
    report=train(args.examples,args.seed)
    (Path(__file__).resolve().parents[1] / "evaluation/results/damage-model-metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
