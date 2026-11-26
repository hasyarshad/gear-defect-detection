"""Score the RF-DETR fold models on perturbed copies of their own test folds.

    CUDA_VISIBLE_DEVICES=1 python scripts/robustness.py --prefix rfdetr_s_cv --data ../data/gear-cv --runs ../runs

The operating threshold of each fold stays the one chosen on its clean validation fold.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rfdetr import RFDETRSmall

from evaluate import at_threshold, coco_ap, gt_from_dict
from perturb import CONDITIONS, apply, rng_for

MIN_VISIBLE = 0.5


def predict(model, images, ids, batch=16):
    dets = []
    for i in range(0, len(images), batch):
        res = model.predict([Image.fromarray(a) for a in images[i:i + batch]], threshold=0.001)
        res = res if isinstance(res, list) else [res]
        for iid, r in zip(ids[i:i + batch], res):
            top = sorted(zip(r.xyxy.tolist(), r.confidence.tolist(), r.class_id.tolist()), key=lambda t: -t[1])[:100]
            dets += [{"image_id": iid, "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s}
                     for (x1, y1, x2, y2), s, c in top]
    return dets


def score(ann, images, anns, dets, thr):
    gt = gt_from_dict({"images": images, "annotations": copy.deepcopy(anns), "categories": ann["categories"]})
    ap = coco_ap(gt, dets)
    return {"ap50": ap["ap50"], "ap50_95": ap["ap50_95"], "images": len(images), **at_threshold(gt, dets, thr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="rfdetr_s_cv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    ap.add_argument("--weights-name", default="checkpoint_best_ema.pth")
    ap.add_argument("--out-name", default="robustness")
    ap.add_argument("--only", nargs="*", help="conditions to run; default all")
    ap.add_argument("--limit", type=int, help="first N test images per fold, for a quick check")
    args = ap.parse_args()

    names = args.only or list(CONDITIONS)
    per_fold = {"clean": []} | {f"{n}/{k}": [] for n in names for k in range(3)}
    for f in range(args.folds):
        run = f"{args.prefix}_f{f}_s{args.seed}"
        thr = json.loads((args.metrics / f"eval_{run}.json").read_text())["threshold_choice"]["threshold"]
        data = args.data / f"fold{f}"
        ann = json.loads((data / "annotations" / "test.json").read_text())
        imgs = ann["images"][:args.limit]
        keep = {im["id"] for im in imgs}
        by_img = {im["id"]: [a for a in ann["annotations"] if a["image_id"] == im["id"]] for im in imgs}
        pix = {im["id"]: np.asarray(Image.open(data / "test" / "images" / im["file_name"]).convert("RGB")) for im in imgs}
        model = RFDETRSmall(pretrain_weights=str(args.runs / run / args.weights_name), resolution=640, num_classes=len(ann["categories"]))

        dets = predict(model, [pix[im["id"]] for im in imgs], [im["id"] for im in imgs])
        per_fold["clean"].append(score(ann, imgs, [a for a in ann["annotations"] if a["image_id"] in keep], dets, thr))
        for n in names:
            for k, v in enumerate(CONDITIONS[n]["levels"]):
                out_imgs, out_anns, arrays = [], [], []
                for im in imgs:
                    a = by_img[im["id"]]
                    arr, boxes, vis = apply(n, v, pix[im["id"]], [x["bbox"] for x in a], rng_for(im["file_name"]))
                    if any(s < MIN_VISIBLE for s in vis):
                        continue    # the defect left the frame, so the photo has no fair label
                    out_imgs.append(im)
                    arrays.append(arr)
                    out_anns += [{**x, "bbox": b, "area": b[2] * b[3]} for x, b in zip(a, boxes)]
                dets = predict(model, arrays, [im["id"] for im in out_imgs])
                per_fold[f"{n}/{k}"].append(score(ann, out_imgs, out_anns, dets, thr))
                r = per_fold[f"{n}/{k}"][-1]
                print(f"fold {f} {n} level {k + 1} ({v}): images {r['images']} AP50 {r['ap50']:.4f} "
                      f"image recall {r['image_level']['defect_recall']:.4f} false alarm {r['image_level']['false_alarm_rate']:.4f}", flush=True)
        del model

    def pool(rows):
        il = [r["image_level"] for r in rows]
        d, c = sum(x["defective_images"] for x in il), sum(x["defect_free_images"] for x in il)
        cls = {n: {k: sum(r["per_class"][n][k] for r in rows) for k in ("tp", "fn")} for n in rows[0]["per_class"]}
        return {
            "images": sum(r["images"] for r in rows),
            "ap50_by_fold": [r["ap50"] for r in rows], "ap50_mean": float(np.mean([r["ap50"] for r in rows])),
            "ap50_95_mean": float(np.mean([r["ap50_95"] for r in rows])),
            "defective_images": d, "with_correct_detection": sum(x["with_correct_detection"] for x in il),
            "image_defect_recall": sum(x["with_correct_detection"] for x in il) / max(d, 1),
            "defect_free_images": c, "with_any_detection": sum(x["with_any_detection"] for x in il),
            "image_false_alarm_rate": sum(x["with_any_detection"] for x in il) / max(c, 1),
            "recall_by_class": {n: v["tp"] / (v["tp"] + v["fn"]) for n, v in cls.items()},
            "image_defect_recall_by_fold": [x["defect_recall"] for x in il],
        }

    out = {
        "model": args.prefix, "seed": args.seed, "folds": args.folds, "data": args.data.name,
        "protocol": "each fold model on its own test fold; threshold fixed from clean validation; "
                    f"photos whose labelled box is less than {MIN_VISIBLE:.0%} in frame after a geometric change are left out",
        "clean": pool(per_fold["clean"]),
        "conditions": {n: {"group": CONDITIONS[n]["group"], "label": CONDITIONS[n]["label"],
                           "levels": [{"value": v, "inside_training_range": CONDITIONS[n]["inside"][k], **pool(per_fold[f"{n}/{k}"])}
                                      for k, v in enumerate(CONDITIONS[n]["levels"])]} for n in names},
    }
    name = args.out_name + ("_check" if args.limit or args.only else "")
    (args.metrics / f"{name}.json").write_text(json.dumps(out, indent=1))
    print("clean AP50 %.4f image recall %.4f" % (out["clean"]["ap50_mean"], out["clean"]["image_defect_recall"]))


if __name__ == "__main__":
    main()
