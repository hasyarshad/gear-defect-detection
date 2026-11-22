"""Train RF-DETR on a dataset built by make_clean.py.

    CUDA_VISIBLE_DEVICES=1 python scripts/train_rfdetr.py --data ../data/gear-clean --name rfdetr_s_grouped_s0
"""
import argparse
import json
import os
from pathlib import Path

from rfdetr import RFDETRSmall


def coco_view(data, view):
    # rfdetr reads <dir>/{train,valid,test}/_annotations.coco.json next to the images
    for split, theirs in (("train", "train"), ("val", "valid"), ("test", "test")):
        d = view / theirs
        if d.exists():
            continue
        d.mkdir(parents=True)
        ann = json.loads((data / "annotations" / f"{split}.json").read_text())
        for im in ann["images"]:
            os.symlink((data / split / "images" / im["file_name"]).resolve(), d / im["file_name"])
        (d / "_annotations.coco.json").write_text(json.dumps(ann))
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--resolution", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=Path, default=Path("../runs"))
    args = ap.parse_args()

    out = (args.runs / args.name).resolve()
    view = coco_view(args.data.resolve(), out / "coco_view")
    model = RFDETRSmall(resolution=args.resolution)
    model.train(dataset_dir=str(view), output_dir=str(out), epochs=args.epochs, batch_size=args.batch, grad_accum_steps=1,
                seed=args.seed, num_workers=6, early_stopping=True, early_stopping_patience=10, tensorboard=False)


if __name__ == "__main__":
    main()
