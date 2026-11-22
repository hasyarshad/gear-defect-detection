"""Write detections of an RF-DETR checkpoint for one split as a COCO results file.

    python scripts/predict_rfdetr.py --weights ../runs/NAME/checkpoint_best_ema.pth --data ../data/gear-clean --split test --out ../runs/NAME/dets_test.json
"""
import argparse
import json
from pathlib import Path

from PIL import Image
from rfdetr import RFDETRSmall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resolution", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    ann = json.loads((args.data / "annotations" / f"{args.split}.json").read_text())
    model = RFDETRSmall(pretrain_weights=args.weights, resolution=args.resolution, num_classes=len(ann["categories"]))
    dets = []
    for i in range(0, len(ann["images"]), 16):
        chunk = ann["images"][i:i + 16]
        res = model.predict([Image.open(args.data / args.split / "images" / im["file_name"]).convert("RGB") for im in chunk],
                            threshold=args.conf)
        res = res if isinstance(res, list) else [res]
        for im, r in zip(chunk, res):
            # keep the 100 highest scores per image, as the YOLO export and COCO AP do
            top = sorted(zip(r.xyxy.tolist(), r.confidence.tolist(), r.class_id.tolist()), key=lambda t: -t[1])[:100]
            for (x1, y1, x2, y2), s, c in top:
                dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    args.out.write_text(json.dumps(dets))
    print(f"{len(dets)} detections on {len(ann['images'])} images -> {args.out}")


if __name__ == "__main__":
    main()
