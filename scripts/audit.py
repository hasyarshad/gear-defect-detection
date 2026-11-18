"""Dataset audit: counts, class crops, repeated source photos and near-duplicates across splits.

    python scripts/audit.py --data ../data/gear-fork-v1/yolo --out results
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import imagehash
import matplotlib
import numpy as np
import yaml
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLITS = ("train", "valid", "test")
SOURCES = ("Camera_601", "WIN_", "Damaged-bevel-gear", "Damaged-Helical-Gear", "Screenshot", "gear")
THUMB = 160


def stem_of(name):
    # Roboflow appends .rf.<hash> to each exported copy; the part before it is the uploaded file name
    return re.sub(r"\.rf\..*", "", name)


def source_of(stem):
    for s in SOURCES:
        if stem.startswith(s):
            return s.rstrip("_")
    return "other"


def time_of(stem):
    m = re.search(r"Snapshot-(\d{14})", stem)
    return m.group(1) if m else None


def read_image_record(args):
    split, path = args
    with Image.open(path) as im:
        w, h = im.size
        ph = imagehash.phash(im.convert("L"))
    rows = [l.split() for l in (path.parent.parent / "labels" / (path.stem + ".txt")).read_text().splitlines() if l.strip()]
    boxes = [(int(r[0]), *map(float, r[1:5])) for r in rows]
    stem = stem_of(path.name)
    return {
        "split": split, "path": str(path), "name": path.name, "stem": stem, "source": source_of(stem),
        "time": time_of(stem), "w": w, "h": h, "boxes": boxes,
        "phash": np.packbits(ph.hash.flatten()).tobytes(),
    }


def hamming_to_nearest(a, b):
    # a: (n, 8) uint8, b: (m, 8) uint8 -> for each row of a, distance and index of the nearest row of b
    table = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    best, arg = np.empty(len(a), int), np.empty(len(a), int)
    for i in range(0, len(a), 256):
        d = table[a[i:i + 256, None, :] ^ b[None, :, :]].sum(-1)
        arg[i:i + 256] = d.argmin(1)
        best[i:i + 256] = d.min(1)
    return best, arg


def thumb(rec, size=THUMB, boxes=True):
    im = Image.open(rec["path"]).convert("RGB")
    if boxes:
        d = ImageDraw.Draw(im)
        for _, x, y, bw, bh in rec["boxes"]:
            d.rectangle([(x - bw / 2) * rec["w"], (y - bh / 2) * rec["h"], (x + bw / 2) * rec["w"], (y + bh / 2) * rec["h"]],
                        outline=(0, 255, 0), width=3)
    return im.resize((size, size))


def grid(tiles, cols, labels=None, size=THUMB):
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for i, t in enumerate(tiles):
        if labels:
            ImageDraw.Draw(t).text((4, 4), labels[i], fill=(255, 255, 0))
        sheet.paste(t, ((i % cols) * size, (i // cols) * size))
    return sheet


def class_crops(recs, cls, n, rng, size=THUMB):
    cand = [(r, b) for r in recs for b in r["boxes"] if b[0] == cls]
    picks = [cand[i] for i in rng.permutation(len(cand))[:n]]
    tiles = []
    for r, (_, x, y, bw, bh) in picks:
        im = Image.open(r["path"]).convert("RGB")
        # show the box with context: three box sizes, at least 96 px
        half = max(1.5 * max(bw * r["w"], bh * r["h"]), 48)
        cx, cy = x * r["w"], y * r["h"]
        d = ImageDraw.Draw(im)
        d.rectangle([cx - bw * r["w"] / 2, cy - bh * r["h"] / 2, cx + bw * r["w"] / 2, cy + bh * r["h"] / 2], outline=(0, 255, 0), width=2)
        tiles.append(im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((size, size)))
    return tiles, len(cand)


def md_table(header, rows):
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="YOLO export with train/valid/test and data.yaml")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    names = yaml.safe_load((args.data / "data.yaml").read_text())["names"]

    jobs = [(s, p) for s in SPLITS for p in sorted((args.data / s / "images").iterdir())]
    with Pool(args.workers) as pool:
        recs = pool.map(read_image_record, jobs, chunksize=64)
    by_split = {s: [r for r in recs if r["split"] == s] for s in SPLITS}
    by_stem = defaultdict(list)
    for r in recs:
        by_stem[r["stem"]].append(r)

    out = {"images": len(recs), "source_photos": len(by_stem)}
    md = ["# Data audit", "", f"Export: `{args.data}`. {len(recs)} image files, {len(by_stem)} distinct uploaded file names (source photos).", ""]

    # counts
    sources = sorted({r["source"] for r in recs}, key=lambda s: -sum(r["source"] == s for r in recs))
    rows = []
    for src in sources:
        sub = [r for r in recs if r["source"] == src]
        rows.append([src, len({r["stem"] for r in sub})] + [sum(r["split"] == s for r in sub) for s in SPLITS] + [len(sub)])
    rows.append(["all", len(by_stem)] + [len(by_split[s]) for s in SPLITS] + [len(recs)])
    out["per_source"] = {r[0]: dict(zip(("source_photos", *SPLITS, "files"), r[1:])) for r in rows}
    md += ["## Images per split and source", "", md_table(["source", "source photos", *SPLITS, "files"], rows), ""]

    box_rows, out["boxes_per_class"] = [], {}
    for c, n in enumerate(names):
        per = [sum(b[0] == c for r in by_split[s] for b in r["boxes"]) for s in SPLITS]
        imgs = sum(any(b[0] == c for b in r["boxes"]) for r in recs)
        srcs = Counter(r["source"] for r in recs for b in r["boxes"] if b[0] == c)
        box_rows.append([c, f"`{n}`", *per, sum(per), imgs, ", ".join(f"{k} {v}" for k, v in srcs.most_common())])
        out["boxes_per_class"][c] = {"exported_name": n, **dict(zip(SPLITS, per)), "images": imgs, "by_source": dict(srcs)}
    md += ["## Boxes per class ID", "", md_table(["id", "exported name", *SPLITS, "boxes", "images", "boxes by source"], box_rows), ""]

    empty = {s: sum(not r["boxes"] for r in by_split[s]) for s in SPLITS}
    empty_src = Counter(r["source"] for r in recs if not r["boxes"])
    out["images_without_boxes"] = {**empty, "by_source": dict(empty_src)}
    md += ["## Images without boxes", "",
           md_table(["", *SPLITS, "all"], [["no boxes", *empty.values(), sum(empty.values())],
                                           ["share", *[f"{empty[s] / len(by_split[s]):.4f}" for s in SPLITS], f"{sum(empty.values()) / len(recs):.4f}"]]),
           "", "By source: " + ", ".join(f"{k} {v}" for k, v in empty_src.most_common()) + ".", ""]

    sizes = Counter((r["w"], r["h"]) for r in recs)
    out["image_sizes"] = {f"{w}x{h}": n for (w, h), n in sizes.most_common()}
    md += ["## Image sizes", "", ", ".join(f"{w}x{h}: {n}" for (w, h), n in sizes.most_common(8))
           + (f", and {len(sizes) - 8} other sizes" if len(sizes) > 8 else "") + ".", ""]

    # box sizes, in pixels of the exported image
    bw = np.array([b[3] * r["w"] for r in recs for b in r["boxes"]])
    bh = np.array([b[4] * r["h"] for r in recs for b in r["boxes"]])
    share = np.array([b[3] * b[4] for r in recs for b in r["boxes"]])
    area = bw * bh
    q = [5, 25, 50, 75, 95]
    out["box_size"] = {
        "boxes": len(area), "area_share_percentiles": dict(zip(map(str, q), np.percentile(share, q).tolist())),
        "side_px_percentiles": dict(zip(map(str, q), np.percentile(np.sqrt(area), q).tolist())),
        "share_under_32x32": float((area < 32 ** 2).mean()), "share_under_96x96": float((area < 96 ** 2).mean()),
    }
    md += ["## Box sizes", "", f"{len(area)} boxes, measured in pixels of the exported images.", "",
           md_table(["percentile", *q], [["box area / image area", *[f"{v:.5f}" for v in np.percentile(share, q)]],
                                         ["sqrt(box area), px", *[f"{v:.1f}" for v in np.percentile(np.sqrt(area), q)]]]),
           "", f"Share of boxes with area under 32x32 px (COCO small): {(area < 32 ** 2).mean():.4f}. Under 96x96 px: {(area < 96 ** 2).mean():.4f}.", ""]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(np.sqrt(area), bins=60, color="0.3")
    ax.axvline(32, color="C3", lw=1)
    ax.set_xlabel("sqrt(box area), px")
    ax.set_ylabel("boxes")
    fig.tight_layout()
    fig.savefig(fig_dir / "box_size_hist.png", dpi=150)
    plt.close(fig)

    # repeated source photos
    copies = Counter(len(v) for v in by_stem.values())
    crossing = {k: v for k, v in by_stem.items() if len({r["split"] for r in v}) > 1}
    combos = Counter("+".join(s for s in SPLITS if any(r["split"] == s for r in v)) for v in by_stem.values())
    held = {s: sum(any(o["split"] == "train" for o in by_stem[r["stem"]]) for r in by_split[s]) for s in ("valid", "test")}
    out["copies"] = {
        "files_per_source_photo": {str(k): v for k, v in sorted(copies.items())},
        "source_photos_in_more_than_one_split": len(crossing), "split_combinations": dict(combos),
        "valid_files_with_copy_in_train": held["valid"], "test_files_with_copy_in_train": held["test"],
    }
    md += ["## Copies of the same source photo", "",
           "The export has no augmentation, yet most uploaded file names occur three times with different geometry "
           "(rotated, flipped, sheared), so the uploaded images were already augmented copies.", "",
           md_table(["files per source photo", "source photos"], sorted(copies.items())), "",
           md_table(["splits holding copies of one photo", "source photos"], combos.most_common()), "",
           f"Source photos with copies in more than one split: {len(crossing)} of {len(by_stem)}.",
           f"Test files whose source photo also has a copy in train: {held['test']} of {len(by_split['test'])} ({held['test'] / len(by_split['test']):.4f}).",
           f"Valid files whose source photo also has a copy in train: {held['valid']} of {len(by_split['valid'])} ({held['valid'] / len(by_split['valid']):.4f}).", ""]
    ex = [v for v in crossing.values() if len(v) == 3 and v[0]["source"] == "Camera_601"]
    ex = [ex[i] for i in rng.permutation(len(ex))[:4]]
    grid([thumb(r, 240) for v in ex for r in v], 3, [r["split"] for v in ex for r in v], 240).save(fig_dir / "copies_across_splits.jpg", quality=88)

    # perceptual-hash near-duplicates between different source photos
    H = {s: np.frombuffer(b"".join(r["phash"] for r in by_split[s]), np.uint8).reshape(-1, 8) for s in SPLITS}
    cuts = [0, 2, 4, 6, 8, 10, 12, 16]
    out["phash"], near = {}, {}
    rows = []
    for s in ("valid", "test"):
        d, j = hamming_to_nearest(H[s], H["train"])
        near[s] = (d, j)
        other = np.array([by_split[s][i]["stem"] != by_split["train"][j[i]]["stem"] for i in range(len(d))])
        out["phash"][s] = {"n": len(d), "median_nearest": float(np.median(d)),
                           "at_or_under": {str(c): int((d <= c).sum()) for c in cuts},
                           "at_or_under_nearest_is_other_photo": {str(c): int(((d <= c) & other).sum()) for c in cuts}}
        rows.append([f"{s} (n={len(d)})", *[int((d <= c).sum()) for c in cuts]])
        rows.append([f"{s}, nearest train file is another photo", *[int(((d <= c) & other).sum()) for c in cuts]])
    md += ["## Near-duplicates by perceptual hash", "",
           "64-bit pHash per file; for each valid and test file, the Hamming distance to the nearest train file. "
           "The table counts files at or under each distance. pHash is not rotation-invariant, so it misses most "
           "of the copies counted in the previous section.", "",
           md_table(["nearest train file at distance <=", *cuts], rows), ""]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(near["test"][0], bins=np.arange(0, 34) - 0.5, color="0.3")
    ax.set_xlabel("Hamming distance, test file to nearest train file")
    ax.set_ylabel("test files")
    fig.tight_layout()
    fig.savefig(fig_dir / "phash_nearest_hist.png", dpi=150)
    plt.close(fig)
    d, j = near["test"]
    tiles, labels = [], []
    for lo, hi in ((0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 16), (17, 64)):
        idx = np.flatnonzero((d >= lo) & (d <= hi))
        for i in idx[rng.permutation(len(idx))[:3]]:
            tiles += [thumb(by_split["test"][i], boxes=False), thumb(by_split["train"][j[i]], boxes=False)]
            labels += [f"test d={d[i]}", "train"]
    grid(tiles, 6, labels).save(fig_dir / "phash_pairs.jpg", quality=88)

    # class contact sheets
    for c in range(len(names)):
        tiles, n = class_crops(recs, c, 20, rng)
        if tiles:
            grid(tiles, 5).save(fig_dir / f"class_{c}_crops.jpg", quality=90)

    # Camera_601 over time: one copy per source photo
    cam = sorted((v[0] for v in by_stem.values() if v[0]["time"]), key=lambda r: (r["time"], r["stem"]))
    per_second = Counter(r["time"] for r in cam)
    out["camera_601"] = {"source_photos": len(cam), "first": cam[0]["time"], "last": cam[-1]["time"],
                         "distinct_seconds": len(per_second), "max_photos_in_one_second": max(per_second.values())}
    md += ["## Camera_601 frames over time", "",
           f"{len(cam)} source photos, time stamps {cam[0]['time']} to {cam[-1]['time']}, in {len(per_second)} distinct seconds "
           f"(up to {max(per_second.values())} photos in one second).", ""]
    pick = [cam[i] for i in np.linspace(0, len(cam) - 1, 48).astype(int)]
    grid([thumb(r) for r in pick], 8, [r["time"][8:] for r in pick]).save(fig_dir / "camera601_timeline.jpg", quality=88)
    start = len(cam) // 2
    run = cam[start:start + 32]
    grid([thumb(r) for r in run], 8, [r["time"][8:] for r in run]).save(fig_dir / "camera601_consecutive.jpg", quality=88)
    others = [v[0] for v in by_stem.values() if not v[0]["time"]]
    pick = [others[i] for i in rng.permutation(len(others))[:48]]
    grid([thumb(r) for r in pick], 8, [r["source"] for r in pick]).save(fig_dir / "other_sources.jpg", quality=88)

    md += ["## Figures", "", "\n".join(f"- `figures/{p.name}`" for p in sorted(fig_dir.iterdir())), ""]
    (args.out / "data_audit.md").write_text("\n".join(md))
    (args.out / "metrics" / "data_audit.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out / 'data_audit.md'}")


if __name__ == "__main__":
    main()
