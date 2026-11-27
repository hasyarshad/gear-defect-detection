"""Zero-shot detections of an open-vocabulary detector (OWLv2) for a list of text queries.

    CUDA_VISIBLE_DEVICES=1 python scripts/zero_shot_owl.py --data ../data/gear-clean --out ../runs/zero_shot/owlv2.json

Writes, for every photo and every query, the highest-scoring boxes. Nothing is chosen here; see zero_shot_eval.py.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

QUERIES = ["a missing gear tooth", "a gap where a gear tooth is missing", "a chipped gear tooth", "a broken gear tooth",
           "a damaged gear tooth", "a chipped tooth", "a crack", "a defect on a gear"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--top", type=int, default=20, help="boxes kept per query and photo")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained(args.model)
    model = Owlv2ForObjectDetection.from_pretrained(args.model).to(dev).eval()
    files = sorted(p for s in ("train", "val", "test") for p in (args.data / s / "images").iterdir())[:args.limit]
    out = {}
    for i in range(0, len(files), args.batch):
        chunk = files[i:i + args.batch]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        inputs = proc(text=[QUERIES] * len(imgs), images=imgs, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inputs)
        scores = torch.sigmoid(o.logits)                       # photo x box x query
        for p, im, s, b in zip(chunk, imgs, scores, o.pred_boxes):
            w, h = im.size
            side = max(w, h)                                   # the processor pads to a square before resizing
            val, idx = s.topk(args.top, dim=0)
            rows = []
            for q in range(len(QUERIES)):
                cx, cy, bw, bh = (b[idx[:, q]] * side).T
                rows.append([[round(float(x), 2) for x in r] for r in
                             torch.stack([cx - bw / 2, cy - bh / 2, bw, bh, val[:, q]], 1).cpu().tolist()])
            out[p.name] = rows
        if i % 400 == 0:
            print(i, len(files), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "queries": QUERIES, "top": args.top, "boxes": "x, y, w, h, score", "detections": out}))
    print(len(out), "photos ->", args.out)


if __name__ == "__main__":
    main()
