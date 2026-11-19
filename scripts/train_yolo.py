"""Train an Ultralytics detector, then score the best checkpoint on val and test.

    CUDA_VISIBLE_DEVICES=1 python scripts/train_yolo.py --data ../data/gear-clean/data.yaml --name yolo26s_grouped_s0
"""
import argparse
import csv
import json
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def score(model, data, split, imgsz, batch, run_dir):
    r = model.val(data=data, split=split, imgsz=imgsz, batch=batch, project=str(run_dir), name=f"eval_{split}", exist_ok=True, plots=True)
    names = model.names
    cfg = yaml.safe_load(Path(data).read_text())
    return {
        "images": sum(1 for _ in (Path(cfg["path"]) / cfg[split]).iterdir()), "map50": float(r.box.map50), "map50_95": float(r.box.map),
        "precision": float(r.box.mp), "recall": float(r.box.mr),
        "per_class": {names[c]: {"ap50": float(r.box.ap50[i]), "ap50_95": float(r.box.ap[i]),
                                 "precision": float(r.box.p[i]), "recall": float(r.box.r[i])}
                      for i, c in enumerate(r.box.ap_class_index)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=20, help="early stopping; 0 turns it off")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runs", type=Path, default=Path("../runs"))
    ap.add_argument("--out", type=Path, default=Path("results/metrics"))
    ap.add_argument("--eval-only", action="store_true", help="score an existing run")
    args = ap.parse_args()

    runs = args.runs.resolve()
    if not args.eval_only:
        YOLO(args.model).train(data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, seed=args.seed,
                               workers=args.workers, patience=args.patience or args.epochs, project=str(runs), name=args.name, exist_ok=True,
                               deterministic=True)

    run_dir = runs / args.name
    log = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(open(run_dir / "results.csv"))]
    best = YOLO(run_dir / "weights" / "best.pt")
    out = {
        "name": args.name, "model": args.model, "data": Path(args.data).parent.name, "imgsz": args.imgsz,
        "epochs_requested": args.epochs, "epochs_run": len(log),
        "batch": args.batch, "seed": args.seed, "patience": args.patience, "train_seconds": float(log[-1]["time"]),
        "gpu": torch.cuda.get_device_name(0), "augmentation": "ultralytics defaults",
        "note": "default confidence sweep of the validator; no operating threshold chosen yet",
        "val": score(best, args.data, "val", args.imgsz, args.batch, run_dir),
        "test": score(best, args.data, "test", args.imgsz, args.batch, run_dir),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
