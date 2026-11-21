"""Build one dataset folder per cross-validation fold from the clean dataset. Images are symlinks.

    python scripts/make_folds.py --src ../data/gear-clean --dst ../data/gear-cv
"""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    args = ap.parse_args()

    folds = yaml.safe_load((args.configs / "splits" / "folds.yaml").read_text())["folds"]
    fold_of = {b: f for f, bursts in folds.items() for b in bursts}
    names = yaml.safe_load((args.src / "data.yaml").read_text())["names"]
    rows = list(csv.DictReader(open(args.configs / "splits" / "manifest.csv")))
    assert sorted(fold_of) == sorted({int(r["burst"]) for r in rows})
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")

    k = len(folds)
    for f in range(k):
        root = args.dst / f"fold{f}"
        (root / "annotations").mkdir(parents=True)
        coco = {s: {"images": [], "annotations": [], "categories": [{"id": i, "name": n} for i, n in names.items()]}
                for s in ("train", "val", "test")}
        count = Counter()
        for r in rows:
            g = fold_of[int(r["burst"])]
            split = "test" if g == f else "val" if g == (f + 1) % k else "train"
            img = (args.src / r["split"] / "images" / r["file"]).resolve()
            lab = (args.src / r["split"] / "labels" / r["file"]).with_suffix(".txt").resolve()
            for kind, target in (("images", img), ("labels", lab)):
                (root / split / kind).mkdir(parents=True, exist_ok=True)
                os.symlink(target, root / split / kind / target.name)
            with Image.open(img) as im:
                W, H = im.size
            js = coco[split]
            img_id = len(js["images"])
            js["images"].append({"id": img_id, "file_name": r["file"], "width": W, "height": H})
            for line in lab.read_text().splitlines():
                c, x, y, w, h = line.split()
                x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                js["annotations"].append({"id": len(js["annotations"]), "image_id": img_id, "category_id": int(c), "iscrowd": 0,
                                          "bbox": [x - w / 2, y - h / 2, w, h], "area": w * h})
            count[(split, r["session"])] += 1
        for s, js in coco.items():
            (root / "annotations" / f"{s}.json").write_text(json.dumps(js))
        (root / "data.yaml").write_text(yaml.safe_dump(
            {"path": str(root.resolve()), "train": "train/images", "val": "val/images", "test": "test/images", "names": names},
            sort_keys=False))
        print(f"fold{f}", {s: {k_[1]: v for k_, v in sorted(count.items()) if k_[0] == s} for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
