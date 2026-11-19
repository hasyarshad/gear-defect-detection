"""Score detections against the ground truth: COCO AP on each split, then an operating threshold
chosen on val and applied once to test, with box-level and image-level results.

    python scripts/evaluate.py --data ../data/gear-clean --run ../runs/NAME --name NAME
"""
import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def load_gt(path):
    return gt_from_dict(json.loads(Path(path).read_text()))


def gt_from_dict(d):
    d.setdefault("info", {})
    for a in d["annotations"]:
        a["id"] += 1    # pycocotools treats annotation id 0 as "unmatched"
    gt = COCO()
    gt.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def coco_ap(gt, dets):
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    if not dets:
        zero = {"ap50_95": 0.0, "ap50": 0.0, "ap_small": 0.0}
        return {**zero, "ap75": 0.0, "ap_medium": 0.0, "ap_large": 0.0, "per_class": {n: dict(zero) for n in names.values()}}

    def run(cat=None):
        with contextlib.redirect_stdout(io.StringIO()):
            e = COCOeval(gt, gt.loadRes(dets), "bbox")
            if cat is not None:
                e.params.catIds = [cat]
            e.evaluate()
            e.accumulate()
            e.summarize()
        return e.stats

    s = run()
    out = {"ap50_95": s[0], "ap50": s[1], "ap75": s[2], "ap_small": s[3], "ap_medium": s[4], "ap_large": s[5], "per_class": {}}
    for c, n in names.items():
        s = run(c)
        out["per_class"][n] = {"ap50_95": s[0], "ap50": s[1], "ap_small": s[3]}
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(gt, dets, thr):
    """Greedy matching at IoU 0.5, same class, highest score first. Returns per-image (tp, fp, fn) by class."""
    by_img = defaultdict(list)
    for d in dets:
        if d["score"] >= thr:
            by_img[d["image_id"]].append(d)
    out = {}
    for img in gt.dataset["images"]:
        gts = gt.imgToAnns.get(img["id"], [])
        used, tp, fp = set(), defaultdict(int), defaultdict(int)
        for d in sorted(by_img[img["id"]], key=lambda d: -d["score"]):
            best, arg = 0.5, None
            for k, g in enumerate(gts):
                if k not in used and g["category_id"] == d["category_id"] and iou(g["bbox"], d["bbox"]) >= best:
                    best, arg = iou(g["bbox"], d["bbox"]), k
            if arg is None:
                fp[d["category_id"]] += 1
            else:
                used.add(arg)
                tp[d["category_id"]] += 1
        fn = defaultdict(int)
        for k, g in enumerate(gts):
            if k not in used:
                fn[g["category_id"]] += 1
        out[img["id"]] = (tp, fp, fn, len(gts))
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def at_threshold(gt, dets, thr):
    m = match(gt, dets, thr)
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    tot = lambda i, c=None: sum(sum(v[i].values()) if c is None else v[i][c] for v in m.values())
    defective = [v for v in m.values() if v[3]]
    clean = [v for v in m.values() if not v[3]]
    return {
        "threshold": float(thr), "boxes": prf(tot(0), tot(1), tot(2)),
        "per_class": {n: prf(tot(0, c), tot(1, c), tot(2, c)) for c, n in names.items()},
        "image_level": {
            "defective_images": len(defective), "with_correct_detection": sum(sum(v[0].values()) > 0 for v in defective),
            "defect_recall": sum(sum(v[0].values()) > 0 for v in defective) / max(len(defective), 1),
            "defect_free_images": len(clean), "with_any_detection": sum(sum(v[1].values()) > 0 for v in clean),
            "false_alarm_rate": sum(sum(v[1].values()) > 0 for v in clean) / max(len(clean), 1),
        },
    }


def choose_threshold(gt, dets):
    """Highest box F1 on val; val F1 is often flat over a range, so take the middle of that range."""
    f1 = np.array([at_threshold(gt, dets, t)["boxes"]["f1"] for t in GRID])
    top = GRID[f1 >= f1.max() - 1e-12]
    return float(GRID[np.abs(GRID - (top.min() + top.max()) / 2).argmin()]), top, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="folder holding dets_val.json and dets_test.json")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/metrics"))
    args = ap.parse_args()

    gt = {s: load_gt(args.data / "annotations" / f"{s}.json") for s in ("val", "test")}
    dets = {s: json.loads((args.run / f"dets_{s}.json").read_text()) for s in ("val", "test")}

    thr, top, f1 = choose_threshold(gt["val"], dets["val"])

    out = {
        "name": args.name, "data": args.data.name, "iou_match": 0.5,
        "coco": {s: coco_ap(gt[s], dets[s]) for s in ("val", "test")},
        "threshold_choice": {"rule": "middle of the range of thresholds with the highest box F1 on val",
                             "val_f1_max": float(f1.max()), "range": [float(top.min()), float(top.max())], "threshold": thr},
        "val": at_threshold(gt["val"], dets["val"], thr),
        "test": at_threshold(gt["test"], dets["test"], thr),
        # not used to choose anything: how the test result moves across the range val cannot tell apart
        "test_at_range_ends": [at_threshold(gt["test"], dets["test"], t) for t in (top.min(), top.max())],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"eval_{args.name}.json").write_text(json.dumps(out, indent=1))
    t = out["test"]
    print(args.name, "thr", thr, "range", out["threshold_choice"]["range"],
          "| test AP50 %.4f AP50-95 %.4f APs %.4f" % (out["coco"]["test"]["ap50"], out["coco"]["test"]["ap50_95"], out["coco"]["test"]["ap_small"]),
          "| P %.4f R %.4f F1 %.4f" % (t["boxes"]["precision"], t["boxes"]["recall"], t["boxes"]["f1"]),
          "| image recall %.4f false alarm %.4f" % (t["image_level"]["defect_recall"], t["image_level"]["false_alarm_rate"]))


if __name__ == "__main__":
    main()
