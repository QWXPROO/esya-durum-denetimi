"""Evaluate viewpoint changes without changing the underlying product."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from training.train_cover_model import product
from vision import OVERLAY_KIND, RetakeRequired, compare_photos, resize_for_analysis


def transformed(image, kind):
    height, width = image.shape[:2]
    if kind in ("rotation-12", "rotation-28", "scale-75", "scale-125"):
        angle = 12 if kind == "rotation-12" else 28 if kind == "rotation-28" else 0
        scale = .75 if kind == "scale-75" else 1.25 if kind == "scale-125" else 1.
        transform = cv.getRotationMatrix2D((width/2, height/2),angle,scale)
        transform[:,2] += [width*.035, height*.025]
        return cv.warpAffine(image,transform,(width,height),borderMode=cv.BORDER_REFLECT101)
    source=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    if kind=="perspective-mild":
        target=np.float32([[width*.08,height*.03],[width*.92,height*.08],[width*.98,height*.96],[width*.03,height*.91]])
    else:
        target=np.float32([[width*.19,height*.08],[width*.88,height*.17],[width*.98,height*.91],[width*.02,height*.96]])
    return cv.warpPerspective(image,cv.getPerspectiveTransform(source,target),(width,height),borderMode=cv.BORDER_REFLECT101)


def cases(real_dir=None):
    rng=np.random.default_rng(20261223)
    for family in ("box","phone","mouse","bottle","keyboard","headphones","paper"):
        image,_=product(family,rng)
        for kind in ("rotation-12","rotation-28","scale-75","perspective-mild","perspective-strong"):
            yield f"synthetic-{family}-{kind}", image, transformed(image,kind), "clean"
    if real_dir is not None:
        for filename in ("bottle-good.png","metal-nut-good.png","screw-good.png","keyboard.jpg"):
            path=real_dir/filename
            if not path.is_file(): continue
            image=cv.imread(str(path))
            if image is None: continue
            image=resize_for_analysis(image,limit=510)
            for kind in ("rotation-12","rotation-28","scale-75","perspective-mild","perspective-strong"):
                yield f"{filename}-{kind}",image,transformed(image,kind),"clean"


def outcome(before,after, *, closeup=False):
    try:
        result=compare_photos(before,after,closeup=closeup)
    except RetakeRequired as error:
        return {"status":"inconclusive","reason":error.code}
    damage=sum(f.kind!=OVERLAY_KIND for f in result.findings)
    cover=result.region_count-damage
    return {"status":"damage" if damage else "cover" if cover else "uncertain" if result.diagnostics.get("uncertain_surface_regions") else "clean",
            "coverage":round(result.coverage,3),"limited":result.limited,
            "method":result.alignment,"damage":damage,"cover":cover}


def evaluate(samples):
    rows=[]
    for name,before,after,expected in samples:
        row={"name":name,"expected":expected,**outcome(before,after)}
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    summary={"cases":len(rows),"clean":sum(r["status"]=="clean" for r in rows),
             "false_damage":sum(r["status"]=="damage" for r in rows),
             "false_cover":sum(r["status"]=="cover" for r in rows),
             "inconclusive":sum(r["status"]=="inconclusive" for r in rows),
             "uncertain":sum(r["status"]=="uncertain" for r in rows)}
    return {"summary":summary,"cases":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-samples",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--same-device-zip",type=Path)
    parser.add_argument("--closeup-keyboard",action="store_true")
    args=parser.parse_args()
    samples=list(cases(args.real_samples))
    if args.same_device_zip:
        with ZipFile(args.same_device_zip) as archive:
            a,b=[cv.imdecode(np.frombuffer(archive.read(n),np.uint8),cv.IMREAD_COLOR) for n in ("once.jpg","sonra.jpg")]
        samples.append(("camera-same-device-different-angle",a,b,"clean"))
    report=evaluate(samples)
    if args.closeup_keyboard and args.real_samples is not None:
        keyboard = args.real_samples/"keyboard.jpg"
        if keyboard.is_file():
            image = resize_for_analysis(cv.imread(str(keyboard)),limit=510)
            details = []
            for kind in ("rotation-12","rotation-28","scale-75","perspective-mild","perspective-strong"):
                details.append({"name":kind,**outcome(image,transformed(image,kind),closeup=True)})
            different = args.real_samples/"metal-nut-good.png"
            if different.is_file():
                other = resize_for_analysis(cv.imread(str(different)),limit=510)
                details.append({"name":"different-product","expected":"inconclusive",**outcome(image,other,closeup=True)})
            report["optional_closeup"] = details
    print(json.dumps(report["summary"],indent=2))
    if args.output: args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
