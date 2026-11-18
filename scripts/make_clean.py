"""Build the clean dataset from the Roboflow export: Camera_601 photos only, one file per source
photo, two named classes, whole recording bursts per split.

    python scripts/make_clean.py --src ../data/gear-fork-v1/yolo --dst ../data/gear-clean
"""
import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    args = ap.parse_args()

    classes = yaml.safe_load((args.configs / "classes.yaml").read_text())["keep"]
    remap = {old: new for new, old in enumerate(sorted(classes))}
    names = [classes[old] for old in sorted(classes)]
    cfg = yaml.safe_load((args.configs / "splits" / "bursts.yaml").read_text())

    # one file per source photo: the first copy by file name (the .rf hash carries no meaning)
    copies = defaultdict(list)
    for s in ("train", "valid", "test"):
        for p in (args.src / s / "images").iterdir():
            if p.name.startswith("Camera_601"):
                copies[re.sub(r"\.rf\..*", "", p.name)].append((p.name, s, p))
    photos = []
    for stem, c in copies.items():
        m = re.search(r"Snapshot-(\d{14})-(\d+)", stem)
        photos.append((datetime.strptime(m.group(1), "%Y%m%d%H%M%S"), int(m.group(2)), stem, min(c)))
    photos.sort()

    bursts = [[photos[0]]]
    for a, b in zip(photos, photos[1:]):
        if (b[0] - a[0]).total_seconds() > cfg["gap_seconds"]:
            bursts.append([])
        bursts[-1].append(b)
    assert len(bursts) == len(cfg["bursts"])
    for b, c in zip(bursts, cfg["bursts"]):
        assert b[0][0].strftime("%H%M%S") == c["start"] and len(b) == c["photos"], c

    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")
    rows, coco = [], {}
    for k, (b, c) in enumerate(zip(bursts, cfg["bursts"])):
        split = c["split"]
        (args.dst / split / "images").mkdir(parents=True, exist_ok=True)
        (args.dst / split / "labels").mkdir(parents=True, exist_ok=True)
        js = coco.setdefault(split, {"images": [], "annotations": [],
                                     "categories": [{"id": i, "name": n} for i, n in enumerate(names)]})
        for t, _, stem, (fname, src_split, path) in b:
            new = stem.removesuffix("_JPG_jpg")
            lines = [l.split() for l in (path.parent.parent / "labels" / (path.stem + ".txt")).read_text().splitlines() if l.strip()]
            if stem in cfg["drop_boxes"]:
                lines = []
            lines = [(remap[int(l[0])], *map(float, l[1:5])) for l in lines if int(l[0]) in remap]
            shutil.copyfile(path, args.dst / split / "images" / f"{new}.jpg")
            (args.dst / split / "labels" / f"{new}.txt").write_text("".join(f"{c_} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c_, x, y, w, h in lines))
            with Image.open(path) as im:
                W, H = im.size
            img_id = len(js["images"])
            js["images"].append({"id": img_id, "file_name": f"{new}.jpg", "width": W, "height": H})
            for c_, x, y, w, h in lines:
                js["annotations"].append({"id": len(js["annotations"]), "image_id": img_id, "category_id": c_, "iscrowd": 0,
                                          "bbox": [(x - w / 2) * W, (y - h / 2) * H, w * W, h * H], "area": w * W * h * H})
            rows.append({"file": f"{new}.jpg", "split": split, "burst": k, "session": c["session"], "time": t.strftime("%H:%M:%S"),
                         "boxes": len(lines), "export_file": fname, "export_split": src_split})

    (args.dst / "annotations").mkdir()
    for split, js in coco.items():
        (args.dst / "annotations" / f"{split}.json").write_text(json.dumps(js))
    (args.dst / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(args.dst.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
         "names": dict(enumerate(names))}, sort_keys=False))
    with open(args.configs / "splits" / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = Counter((r["split"], r["session"]) for r in rows)
    for split in ("train", "val", "test"):
        tot = sum(v for (s, _), v in n.items() if s == split)
        print(split, tot, f"{tot / len(rows):.4f}", {k: v for (s, k), v in sorted(n.items()) if s == split})


if __name__ == "__main__":
    main()
