"""Export the RF-DETR fold models to ONNX, make an INT8 variant, and measure accuracy, size and latency.

    python scripts/deploy.py build    --fold 1               # ONNX FP32 and INT8 (calibrated on train images)
    python scripts/deploy.py parity   --fold 1               # ONNX against PyTorch on 50 test images
    python scripts/deploy.py accuracy --variant int8         # every fold on its own test fold, ONNX Runtime on CPU
    python scripts/deploy.py latency  --variant fp32 --threads 4
    python scripts/deploy.py gpu      --half                 # PyTorch on the GPU, FP32 or FP16: accuracy and latency

Results are merged into results/metrics/deployment.json.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FILES = {"fp32": "rfdetr-small.onnx", "int8": "rfdetr-small-int8.onnx"}


def run_name(args, fold):
    return f"{args.prefix}_f{fold}_s{args.seed}"


def load(path):
    img = Image.open(path).convert("RGB")
    assert img.size == (640, 640), (path, img.size)
    return np.asarray(img)


def preprocess(arr):
    return ((arr.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


def postprocess(boxes, logits, size=640, top=100):
    p = 1 / (1 + np.exp(-logits[0].astype(np.float32)))
    idx = np.argsort(-p.ravel())[:top]
    q, c = np.divmod(idx, p.shape[1])
    cx, cy, w, h = (boxes[0][q].astype(np.float32) * size).T
    return np.stack([cx - w / 2, cy - h / 2, w, h], 1), p.ravel()[idx], c


def session(path, threads=None):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def merge(args, key, value):
    path = args.metrics / "deployment.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    node = d
    for k in key[:-1]:
        node = node.setdefault(k, {})
    node[key[-1]] = value
    path.write_text(json.dumps(d, indent=1))


def build(args):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from rfdetr import RFDETRSmall

    out = args.deploy / run_name(args, args.fold)
    if not (out / FILES["fp32"]).exists():
        m = RFDETRSmall(pretrain_weights=str(args.runs / run_name(args, args.fold) / "checkpoint_best_ema.pth"), resolution=640, num_classes=2)
        m.export(output_dir=str(out), verbose=False)

    train = sorted((args.data / f"fold{args.fold}" / "train" / "images").iterdir())
    pick = [train[i] for i in np.linspace(0, len(train) - 1, args.calib).astype(int)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(pick)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"input": preprocess(load(p))}

    quant_pre_process(str(out / FILES["fp32"]), str(out / "prep.onnx"), skip_symbolic_shape=True)
    quantize_static(str(out / "prep.onnx"), str(out / FILES["int8"]), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax)
    (out / "prep.onnx").unlink()
    sizes = {v: (out / f).stat().st_size / 1e6 for v, f in FILES.items()}
    merge(args, ["build", f"fold{args.fold}"], {"size_mb": sizes, "int8": {
        "method": "ONNX Runtime static quantisation, QDQ, per-channel weights, MinMax calibration",
        "calibration_images": len(pick), "calibration_source": "train images of the fold, evenly spaced by file name"}})
    print(sizes)


def parity(args):
    import torch
    from rfdetr import RFDETRSmall

    name = run_name(args, args.fold)
    data = args.data / f"fold{args.fold}"
    ann = json.loads((data / "annotations" / "test.json").read_text())
    imgs = [ann["images"][i] for i in np.linspace(0, len(ann["images"]) - 1, 50).astype(int)]
    m = RFDETRSmall(pretrain_weights=str(args.runs / name / "checkpoint_best_ema.pth"), resolution=640, num_classes=2)
    s = session(args.deploy / name / FILES["fp32"])
    dbox, dscore, same_cls, n = [], [], 0, 0
    for im in imgs:
        arr = load(data / "test" / "images" / im["file_name"])
        r = m.predict(Image.fromarray(arr), threshold=0.3)
        b, sc, c = postprocess(*s.run(None, {"input": preprocess(arr)}))
        keep = sc >= 0.3
        order = np.argsort(-r.confidence)
        tb, ts, tc = r.xyxy[order], r.confidence[order], r.class_id[order]
        ob = np.concatenate([b[keep][:, :2], b[keep][:, :2] + b[keep][:, 2:]], 1)
        if len(tb) != keep.sum():
            n += 1
            continue
        if len(tb):
            dbox.append(np.abs(tb - ob).max())
            dscore.append(np.abs(ts - sc[keep]).max())
            same_cls += int((tc == c[keep]).all())
        else:
            same_cls += 1
    out = {"images": len(imgs), "score_threshold": 0.3, "images_with_different_detection_count": n,
           "images_with_same_classes": same_cls, "max_box_difference_px": float(max(dbox)), "max_score_difference": float(max(dscore)),
           "pytorch_device": str(next(m.model.model.parameters()).device), "onnx_provider": "CPUExecutionProvider"}
    merge(args, ["parity", f"fold{args.fold}"], out)
    print(out)


def accuracy(args):
    from evaluate import at_threshold, coco_ap, load_gt

    rows = []
    for f in range(args.folds):
        name = run_name(args, f)
        data = args.data / f"fold{f}"
        thr = json.loads((args.metrics / f"eval_{name}.json").read_text())["threshold_choice"]["threshold"]
        gt = load_gt(data / "annotations" / "test.json")
        s = session(args.deploy / name / FILES[args.variant])
        dets = []
        for im in gt.dataset["images"]:
            b, sc, c = postprocess(*s.run(None, {"input": preprocess(load(data / "test" / "images" / im["file_name"]))}))
            dets += [{"image_id": im["id"], "category_id": int(k), "bbox": [float(v) for v in bb], "score": float(x)} for bb, x, k in zip(b, sc, c)]
        ap = coco_ap(gt, dets)
        t = at_threshold(gt, dets, thr)
        rows.append({"fold": f, "threshold": thr, "ap50": ap["ap50"], "ap50_95": ap["ap50_95"], **t["image_level"]})
        print(args.variant, "fold", f, "AP50 %.4f image recall %.4f false alarm %.4f" % (ap["ap50"], t["image_level"]["defect_recall"], t["image_level"]["false_alarm_rate"]), flush=True)
    d, c = sum(r["defective_images"] for r in rows), sum(r["defect_free_images"] for r in rows)
    merge(args, ["accuracy", args.variant], {
        "provider": "CPUExecutionProvider", "by_fold": rows,
        "ap50_mean": float(np.mean([r["ap50"] for r in rows])), "ap50_95_mean": float(np.mean([r["ap50_95"] for r in rows])),
        "defective_images": d, "with_correct_detection": sum(r["with_correct_detection"] for r in rows),
        "image_defect_recall": sum(r["with_correct_detection"] for r in rows) / d,
        "defect_free_images": c, "with_any_detection": sum(r["with_any_detection"] for r in rows),
        "image_false_alarm_rate": sum(r["with_any_detection"] for r in rows) / c})


def latency(args):
    name = run_name(args, args.fold)
    data = args.data / f"fold{args.fold}" / "test" / "images"
    files = sorted(data.iterdir())
    x = [preprocess(load(files[i])) for i in np.linspace(0, len(files) - 1, 50).astype(int)]
    s = session(args.deploy / name / FILES[args.variant], args.threads)
    for i in range(20):
        s.run(None, {"input": x[i % len(x)]})
    t = []
    for i in range(200):
        t0 = time.perf_counter()
        s.run(None, {"input": x[i % len(x)]})
        t.append((time.perf_counter() - t0) * 1e3)
    out = {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "warmup_runs": 20, "timed_runs": 200, "batch": 1,
           "provider": "CPUExecutionProvider", "threads": args.threads, "load_average_1min": float(Path("/proc/loadavg").read_text().split()[0]),
           "includes": "model forward only; image decoding, normalisation and box decoding are outside the timer"}
    key = f"cpu_{args.threads}_threads"
    merge(args, ["latency", args.variant, key], out)
    print(args.variant, key, out["median_ms"], out["p95_ms"])


def gpu(args):
    """PyTorch on the GPU. ONNX Runtime's GPU build needs a newer driver than this machine has."""
    import torch
    from evaluate import at_threshold, coco_ap, load_gt
    from rfdetr import RFDETRSmall

    tag = "pytorch_fp16" if args.half else "pytorch_fp32"

    def forward(net, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.half):
            o = net(torch.from_numpy(x).cuda())
        return o["pred_boxes"].float().cpu().numpy(), o["pred_logits"].float().cpu().numpy()

    rows = []
    for f in range(args.folds):
        name = run_name(args, f)
        data = args.data / f"fold{f}"
        thr = json.loads((args.metrics / f"eval_{name}.json").read_text())["threshold_choice"]["threshold"]
        gt = load_gt(data / "annotations" / "test.json")
        net = RFDETRSmall(pretrain_weights=str(args.runs / name / "checkpoint_best_ema.pth"), resolution=640, num_classes=2).model.model.cuda().eval()
        dets = []
        for im in gt.dataset["images"]:
            b, sc, c = postprocess(*forward(net, preprocess(load(data / "test" / "images" / im["file_name"]))))
            dets += [{"image_id": im["id"], "category_id": int(k), "bbox": [float(v) for v in bb], "score": float(x)} for bb, x, k in zip(b, sc, c)]
        ap = coco_ap(gt, dets)
        t = at_threshold(gt, dets, thr)
        rows.append({"fold": f, "threshold": thr, "ap50": ap["ap50"], "ap50_95": ap["ap50_95"], **t["image_level"]})
        print(tag, "fold", f, "AP50 %.4f image recall %.4f false alarm %.4f" % (ap["ap50"], t["image_level"]["defect_recall"], t["image_level"]["false_alarm_rate"]), flush=True)
        if f == args.fold:
            files = sorted((data / "test" / "images").iterdir())
            x = [preprocess(load(files[i])) for i in np.linspace(0, len(files) - 1, 50).astype(int)]
            ts = []
            for i in range(220):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                forward(net, x[i % len(x)])
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            lat = {"median_ms": float(np.median(ts[20:])), "p95_ms": float(np.percentile(ts[20:], 95)), "warmup_runs": 20, "timed_runs": 200, "batch": 1,
                   "runtime": f"PyTorch {torch.__version__}", "gpu": torch.cuda.get_device_name(0),
                   "includes": "copy to the GPU, model forward and copy back; image decoding, normalisation and box decoding are outside the timer"}
    d, c = sum(r["defective_images"] for r in rows), sum(r["defect_free_images"] for r in rows)
    merge(args, ["accuracy", tag], {
        "runtime": "PyTorch on GPU" + (", autocast to float16" if args.half else ""), "by_fold": rows,
        "ap50_mean": float(np.mean([r["ap50"] for r in rows])), "ap50_95_mean": float(np.mean([r["ap50_95"] for r in rows])),
        "defective_images": d, "with_correct_detection": sum(r["with_correct_detection"] for r in rows),
        "image_defect_recall": sum(r["with_correct_detection"] for r in rows) / d,
        "defect_free_images": c, "with_any_detection": sum(r["with_any_detection"] for r in rows),
        "image_false_alarm_rate": sum(r["with_any_detection"] for r in rows) / c})
    merge(args, ["latency", tag, "gpu"], lat)
    print(tag, "gpu", lat["median_ms"], lat["p95_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "parity", "accuracy", "latency", "gpu"])
    ap.add_argument("--prefix", default="rfdetr_s_cv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--variant", choices=list(FILES), default="fp32")
    ap.add_argument("--half", action="store_true", help="gpu step: FP16 through autocast")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--data", type=Path, default=Path("../data/gear-cv"))
    ap.add_argument("--runs", type=Path, default=Path("../runs"))
    ap.add_argument("--deploy", type=Path, default=Path("../runs/deploy"))
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    args = ap.parse_args()
    merge(args, ["hardware"], {"cpu": "AMD Ryzen 9 9950X", "gpu": "NVIDIA GeForce RTX 5090", "onnxruntime": ort.__version__, "python": platform.python_version()})
    {"build": build, "parity": parity, "accuracy": accuracy, "latency": latency, "gpu": gpu}[args.step](args)


if __name__ == "__main__":
    main()
