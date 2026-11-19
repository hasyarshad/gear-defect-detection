"""Write detections of an Ultralytics checkpoint for one split as a COCO results file.

    python scripts/predict_yolo.py --weights ../runs/NAME/weights/best.pt --data ../data/gear-clean --split test --out ../runs/NAME/dets_test.json
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    images = json.loads((args.data / "annotations" / f"{args.split}.json").read_text())["images"]
    model = YOLO(args.weights)
    dets = []
    for i in range(0, len(images), 64):
        chunk = images[i:i + 64]
        res = model.predict([str(args.data / args.split / "images" / im["file_name"]) for im in chunk],
                            imgsz=args.imgsz, conf=args.conf, max_det=100, verbose=False)
        for im, r in zip(chunk, res):
            for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    args.out.write_text(json.dumps(dets))
    print(f"{len(dets)} detections on {len(images)} images -> {args.out}")


if __name__ == "__main__":
    main()
