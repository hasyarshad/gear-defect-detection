"""Score the zero-shot models with the protocol of the trained detectors.

    python scripts/zero_shot_eval.py --data ../data/gear-cv --owl ../runs/zero_shot/owlv2.json --vlm ../runs/zero_shot/vlm.json

OWLv2: for every fold, the text queries and the threshold are chosen on the validation fold and applied once to the
test fold. The vision-language model has nothing to choose, so it is scored on every photo.
"""
import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np

from evaluate import at_threshold, choose_threshold, coco_ap, gt_from_dict, iou


def owl_dets(owl, images, queries_by_class):
    q = {name: i for i, name in enumerate(owl["queries"])}
    return [{"image_id": im["id"], "category_id": c, "bbox": r[:4], "score": r[4]}
            for im in images for c, name in queries_by_class.items() for r in owl["detections"][im["file_name"]][q[name]]]


def one_class(ann):
    d = copy.deepcopy(ann)
    d["categories"] = [{"id": 0, "name": "defect"}]
    for a in d["annotations"]:
        a["category_id"] = 0
    return d


def owl_cv(owl, data, folds, configs, merge_classes):
    rows = []
    for f in range(folds):
        ann = {s: json.loads((data / f"fold{f}" / "annotations" / f"{s}.json").read_text()) for s in ("val", "test")}
        if merge_classes:
            ann = {s: one_class(a) for s, a in ann.items()}
        gt = {s: gt_from_dict(a) for s, a in ann.items()}
        val_ap = [coco_ap(gt["val"], owl_dets(owl, ann["val"]["images"], c))["ap50"] for c in configs]
        best = configs[int(np.argmax(val_ap))]
        thr, top, f1 = choose_threshold(gt["val"], owl_dets(owl, ann["val"]["images"], best))
        dets = owl_dets(owl, ann["test"]["images"], best)
        ap = coco_ap(gt["test"], dets)
        t = at_threshold(gt["test"], dets, thr)
        rows.append({"fold": f, "queries": {gt["test"].cats[c]["name"]: n for c, n in best.items()}, "val_ap50": float(max(val_ap)), "val_f1_max": float(f1.max()),
                     "threshold": thr, "ap50": ap["ap50"], "ap50_95": ap["ap50_95"], "boxes": t["boxes"], **t["image_level"]})
        print("one class" if merge_classes else "two classes", "fold", f, rows[-1]["queries"], "thr", thr,
              "AP50 %.4f image recall %.4f false alarm %.4f" % (ap["ap50"], t["image_level"]["defect_recall"], t["image_level"]["false_alarm_rate"]))
    d, c = sum(r["defective_images"] for r in rows), sum(r["defect_free_images"] for r in rows)
    return {"by_fold": rows, "ap50_mean": float(np.mean([r["ap50"] for r in rows])), "ap50_std": float(np.std([r["ap50"] for r in rows])),
            "ap50_95_mean": float(np.mean([r["ap50_95"] for r in rows])),
            "defective_images": d, "with_correct_detection": sum(r["with_correct_detection"] for r in rows),
            "image_defect_recall": sum(r["with_correct_detection"] for r in rows) / d,
            "defect_free_images": c, "with_any_detection": sum(r["with_any_detection"] for r in rows),
            "image_false_alarm_rate": sum(r["with_any_detection"] for r in rows) / c}


def vlm_scores(vlm, data, folds):
    label, box = {}, {}
    for f in range(folds):
        ann = json.loads((data / f"fold{f}" / "annotations" / "test.json").read_text())
        names = {c["id"]: c["name"] for c in ann["categories"]}
        by_img = {}
        for a in ann["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in ann["images"]:
            a = by_img.get(im["id"], [])
            label[im["file_name"]] = names[a[0]["category_id"]] if a else "no_defect"
            box[im["file_name"]] = [x["bbox"] for x in a]
    said = {k: re.sub(r"[^a-z]", "", v.lower())[:3] for k, v in vlm["answers"].items()}
    yes = {k: v == "yes" for k, v in said.items()}
    groups = {c: [k for k in yes if label[k] == c] for c in ("missing_tooth", "chipped_tooth", "no_defect")}
    defective = groups["missing_tooth"] + groups["chipped_tooth"]
    tp, fp = sum(yes[k] for k in defective), sum(yes[k] for k in groups["no_defect"])
    out = {"model": vlm["model"], "question": vlm["question"], "photos": len(yes),
           "answers_not_yes_or_no": sum(1 for v in said.values() if v not in ("yes", "no")),
           "defective_images": len(defective), "answered_yes_on_defective": tp, "image_defect_recall": tp / len(defective),
           "defect_free_images": len(groups["no_defect"]), "answered_yes_on_defect_free": fp, "image_false_alarm_rate": fp / len(groups["no_defect"]),
           "accuracy": (tp + len(groups["no_defect"]) - fp) / len(yes),
           "recall_by_class": {c: sum(yes[k] for k in groups[c]) / len(groups[c]) for c in ("missing_tooth", "chipped_tooth")}}
    rows = []
    for k, text in vlm["box_answers"].items():
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)][:4]
        row = {"file": k, "answer": text, "class": label[k]}
        if len(nums) == 4:
            for name, scale in (("pixels", 1.0), ("thousandths", 640 / 1000)):
                x1, y1, x2, y2 = [v * scale for v in nums]
                row[f"iou_if_{name}"] = max(iou(g, [x1, y1, x2 - x1, y2 - y1]) for g in box[k]) if x2 > x1 and y2 > y1 else 0.0
        rows.append(row)
    out["boxes"] = {"prompt": vlm["box_prompt"], "asked": len(rows), "parsed": sum("iou_if_pixels" in r for r in rows),
                    **{f"hits_iou50_if_{n}": sum(r.get(f"iou_if_{n}", 0) >= 0.5 for r in rows) for n in ("pixels", "thousandths")},
                    **{f"overlaps_label_if_{n}": sum(r.get(f"iou_if_{n}", 0) > 0 for r in rows) for n in ("pixels", "thousandths")}, "rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--owl", type=Path)
    ap.add_argument("--vlm", type=Path)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    args = ap.parse_args()

    path = args.metrics / "zero_shot.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    if args.owl:
        owl = json.loads(args.owl.read_text())
        q = owl["queries"]
        pairs = [{0: m, 1: c} for m in q[:2] for c in q[2:6]]
        out["owlv2"] = {"model": owl["model"], "queries_tried": q, "boxes_kept_per_query": owl["top"],
                        "selection": "per fold: queries with the highest AP50 on the validation fold, then the threshold rule of the trained detectors",
                        "two_classes": owl_cv(owl, args.data, args.folds, pairs, False),
                        "one_class_defect": owl_cv(owl, args.data, args.folds, [{0: n} for n in q], True)}
    if args.vlm:
        out["vlm"] = vlm_scores(json.loads(args.vlm.read_text()), args.data, args.folds)
        v = out["vlm"]
        print("vlm recall %.4f false alarm %.4f accuracy %.4f" % (v["image_defect_recall"], v["image_false_alarm_rate"], v["accuracy"]), v["boxes"]["parsed"], "boxes parsed")
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
