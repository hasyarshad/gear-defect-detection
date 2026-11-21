"""Combine the per-fold evaluation files of one model into a cross-validation summary.

    python scripts/cv_summary.py --prefix yolo26s_cv --seed 0
"""
import argparse
import json
import statistics as st
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    args = ap.parse_args()

    ev = [json.loads((args.metrics / f"eval_{args.prefix}_f{f}_s{args.seed}.json").read_text()) for f in range(args.folds)]
    classes = list(ev[0]["test"]["per_class"])
    rows = {
        "ap50": [e["coco"]["test"]["ap50"] for e in ev],
        "ap50_95": [e["coco"]["test"]["ap50_95"] for e in ev],
        "ap_small": [e["coco"]["test"]["ap_small"] for e in ev],
        **{f"ap50_{c}": [e["coco"]["test"]["per_class"][c]["ap50"] for e in ev] for c in classes},
        "threshold": [e["threshold_choice"]["threshold"] for e in ev],
        "val_f1_tied_from": [e["threshold_choice"]["range"][0] for e in ev],
        "val_f1_tied_to": [e["threshold_choice"]["range"][1] for e in ev],
        "precision": [e["test"]["boxes"]["precision"] for e in ev],
        "recall": [e["test"]["boxes"]["recall"] for e in ev],
        "f1": [e["test"]["boxes"]["f1"] for e in ev],
        **{f"recall_{c}": [e["test"]["per_class"][c]["recall"] for e in ev] for c in classes},
        "image_defect_recall": [e["test"]["image_level"]["defect_recall"] for e in ev],
        "image_false_alarm_rate": [e["test"]["image_level"]["false_alarm_rate"] for e in ev],
    }
    # pooled over folds: every photo is a test photo once, each scored by the run that did not train on it
    pool = lambda *k: sum(_get(e["test"], k) for e in ev)
    tp, fp, fn = pool("boxes", "tp"), pool("boxes", "fp"), pool("boxes", "fn")
    nd, hit = pool("image_level", "defective_images"), pool("image_level", "with_correct_detection")
    nc, fa = pool("image_level", "defect_free_images"), pool("image_level", "with_any_detection")
    out = {
        "model": args.prefix, "seed": args.seed, "folds": args.folds,
        "per_fold": rows,
        "mean": {k: st.mean(v) for k, v in rows.items()},
        "std": {k: st.stdev(v) for k, v in rows.items()},
        "worst_fold": {k: min(v) for k, v in rows.items() if k.startswith(("ap", "recall", "image_defect"))},
        "pooled": {
            "boxes": {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp), "recall": tp / (tp + fn)},
            "per_class": {c: {"tp": pool("per_class", c, "tp"), "fp": pool("per_class", c, "fp"), "fn": pool("per_class", c, "fn"),
                              "recall": pool("per_class", c, "tp") / (pool("per_class", c, "tp") + pool("per_class", c, "fn"))} for c in classes},
            "image_level": {"defective_images": nd, "with_correct_detection": hit, "defect_recall": hit / nd,
                            "defect_free_images": nc, "with_any_detection": fa, "false_alarm_rate": fa / nc},
        },
    }
    (args.metrics / f"cv_{args.prefix}_s{args.seed}.json").write_text(json.dumps(out, indent=1))
    for k, v in rows.items():
        print(f"{k:28s}", " ".join(f"{x:.4f}" for x in v), f"| mean {st.mean(v):.4f} std {st.stdev(v):.4f}")
    print("pooled", json.dumps(out["pooled"]))


def _get(d, keys):
    for k in keys:
        d = d[k]
    return d


if __name__ == "__main__":
    main()
