"""Baseline dataset on the published split: the Camera_601 files of the Roboflow export, every
copy, in the split the export assigns, with the two named classes. Only the split differs from
the clean dataset.

    python scripts/make_published.py --src ../data/gear-fork-v1/yolo --dst ../data/gear-published
"""
import argparse
import shutil
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    args = ap.parse_args()

    classes = yaml.safe_load((args.configs / "classes.yaml").read_text())["keep"]
    remap = {old: new for new, old in enumerate(sorted(classes))}
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")
    for src_split, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        (args.dst / split / "images").mkdir(parents=True)
        (args.dst / split / "labels").mkdir(parents=True)
        n = 0
        for p in sorted((args.src / src_split / "images").iterdir()):
            if not p.name.startswith("Camera_601"):
                continue
            rows = [l.split() for l in (args.src / src_split / "labels" / (p.stem + ".txt")).read_text().splitlines() if l.strip()]
            shutil.copyfile(p, args.dst / split / "images" / p.name)
            (args.dst / split / "labels" / (p.stem + ".txt")).write_text(
                "".join(f"{remap[int(r[0])]} {' '.join(r[1:5])}\n" for r in rows if int(r[0]) in remap))
            n += 1
        print(split, n)
    (args.dst / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(args.dst.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
         "names": {i: classes[old] for old, i in remap.items()}}, sort_keys=False))


if __name__ == "__main__":
    main()
