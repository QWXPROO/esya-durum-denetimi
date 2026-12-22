"""Evaluate candidate detection and learned damage types on controlled examples."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from training.train_damage_model import make_example
from vision import OVERLAY_KIND, RetakeRequired, compare_photos, foreground_mask, resize_for_analysis

KINDS = ("appearance", "scratch", "dent", "tear")
SUBTYPES = {"Çizik veya çatlak":"scratch", "Ezilme":"dent", "Yırtılma":"tear"}
RULE_LABELS = {"İnce çizik veya çatlak":"scratch", "Kenar kaybı":"tear"}


def synthetic_cases():
    rng = np.random.default_rng(482)
    for family in ("keyboard", "headphones", "paper"):
        for kind in range(4):
            before, after, *_ = make_example(family, kind, rng)
            yield f"synthetic-{family}-{KINDS[kind]}", before, after, KINDS[kind]


def photo_cases(directory):
    for name in ("bottle-good.png", "metal-nut-good.png", "screw-good.png", "keyboard.jpg"):
        path = directory/name
        if not path.is_file():
            continue
        image = cv.imread(str(path))
        if image is None:
            continue
        image = resize_for_analysis(image,limit=640)
        yield f"{name}-light", image, np.clip(image.astype(float)*.85,0,255).astype(np.uint8), "clean"
        cv.setRNGSeed(0)
        try:
            mask = foreground_mask(image)
        except RetakeRequired:
            continue
        _,clearance,_,(x,y) = cv.minMaxLoc(cv.distanceTransform(mask,cv.DIST_L2,5))
        radius = min(40,max(12,int(clearance*.56)))
        scratch = image.copy()
        points = np.array([(x-radius,y-radius//3),(x-radius//2,y-5),(x,y+3),
                           (x+radius//2,y-3),(x+radius,y+5)],np.int32)
        color = (45,45,45) if np.median(image[y-4:y+4,x-4:x+4])>115 else (230,230,230)
        cv.polylines(scratch,[points],False,color,4)
        yield f"{name}-simulated-scratch", image, scratch, "scratch"
        yy,xx = np.indices(mask.shape)
        a,b = (xx-x)/radius,(yy-y)/radius
        for amplitude in (125, 180):
            field = np.exp(-2.5*(a*a+b*b))*a*amplitude*(mask>0)
            dent = np.clip(image.astype(float)+field[:,:,None],0,255).astype(np.uint8)
            yield f"{name}-simulated-dent-{amplitude}", image, dent, "dent"
        # Cut a small inward notch in the outline using a nearby background tone.
        contours,_ = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
        contour = max(contours,key=cv.contourArea).reshape(-1,2)
        edge = contour[np.argmin(np.linalg.norm(contour-np.array([x,y]),axis=1))]
        direction = np.array([x,y])-edge
        direction = direction/max(1,np.linalg.norm(direction))
        normal = np.array([-direction[1],direction[0]])
        notch = np.zeros_like(mask)
        points = np.int32([edge-normal*9-direction*3,edge+direction*20,
                           edge+normal*9-direction*3])
        cv.fillPoly(notch,[points],255)
        outside = np.int32(np.clip(edge-direction*7,[0,0],[mask.shape[1]-1,mask.shape[0]-1]))
        torn = image.copy()
        torn[(notch>0)&(mask>0)] = image[outside[1],outside[0]]
        yield f"{name}-simulated-tear", image, torn, "tear"


def known_cases(directory):
    for name, label in (("pecete","tear"),("pecete3","tear"),("inceleme","clean")):
        files = [directory/(name+"-"+side+".jpg") for side in ("once","sonra")]
        if all(path.is_file() for path in files):
            yield f"camera-{name}", *(cv.imread(str(path)) for path in files), label


def outcome(before, after, active):
    try:
        result = compare_photos(before,after,use_damage_learning=active)
    except RetakeRequired as error:
        return {"status":"inconclusive","reason":error.code}
    structural = [finding for finding in result.findings if finding.kind != OVERLAY_KIND]
    subtypes = [SUBTYPES.get(finding.learned_kind) or RULE_LABELS.get(finding.kind)
                for finding in structural]
    return {"status":"damage" if structural else "cover" if result.findings else "clean",
            "findings":len(structural),
            "subtypes":[kind for kind in subtypes if kind],
            "learned":[finding.learned_kind for finding in structural if finding.learned_kind]}


def evaluate(cases):
    rows=[]
    for name,before,after,label in cases:
        row={"name":name,"expected":label,"baseline":outcome(before,after,False),
             "learning":outcome(before,after,True)}
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    totals={}
    for version in ("baseline","learning"):
        def matches(row):
            expected, status = row["expected"], row[version]["status"]
            if expected == "appearance":
                return status in ("clean", "cover")
            return status == ("clean" if expected == "clean" else "damage")
        totals[version]={"cases":len(rows),
                         "correct_detection":sum(matches(row) for row in rows),
                         "correct_subtype":sum(row["expected"] in row[version].get("subtypes",[]) for row in rows),
                         "damaged_cases":sum(row["expected"] in ("scratch", "dent", "tear") for row in rows),
                         "inconclusive":sum(row[version]["status"]=="inconclusive" for row in rows)}
    return {"summary":totals,"cases":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-samples",type=Path)
    parser.add_argument("--known-samples",type=Path)
    parser.add_argument("--same-device-zip",type=Path,help="known unchanged object captured from another angle")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    cases=list(synthetic_cases())
    if args.real_samples is not None: cases+=list(photo_cases(args.real_samples))
    if args.known_samples is not None: cases+=list(known_cases(args.known_samples))
    if args.same_device_zip is not None:
        with ZipFile(args.same_device_zip) as archive:
            before, after = [cv.imdecode(np.frombuffer(archive.read(name), np.uint8), cv.IMREAD_COLOR)
                             for name in ("once.jpg", "sonra.jpg")]
        cases.append(("camera-same-device-angle", before, after, "clean"))
    report=evaluate(cases)
    print(json.dumps(report["summary"],indent=2))
    if args.output is not None:
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
