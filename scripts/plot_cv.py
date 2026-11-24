"""Figures comparing the two detectors on the four folds.

    python scripts/plot_cv.py --data ../data/gear-cv --runs ../runs
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

BLUE, RED, INK, GREY = "#0F4D92", "#B64342", "#272727", "#4D4D4D"
MODELS = {"yolo26s_cv": ("YOLO26s", RED), "rfdetr_s_cv": ("RF-DETR Small", BLUE)}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 8.5, "legend.frameon": False})


def bars(ax, groups, series, title, ylabel=None):
    x = np.arange(len(groups))
    for k, (vals, color) in enumerate(series):
        b = ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=color, edgecolor="white", linewidth=0.6)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=color, rotation=90)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)


def comparison(metrics, out, seed):
    cv = {m: json.loads((metrics / f"cv_{m}_s{seed}.json").read_text()) for m in MODELS}
    pub = json.loads((metrics / f"yolo26s_published_s{seed}.json").read_text())
    folds = [f"fold {i}" for i in range(4)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [4, 4, 3.2]})
    bars(axes[0], folds, [(cv[m]["per_fold"]["ap50"], c) for m, (_, c) in MODELS.items()], "AP50 on the held-out fold", "score")
    axes[0].axhline(pub["test"]["map50"], color=GREY, lw=0.9, ls=":")
    bars(axes[1], folds, [(cv[m]["per_fold"]["recall_chipped_tooth"], c) for m, (_, c) in MODELS.items()], "Chipped-tooth recall by fold")
    pooled = lambda d: [d["pooled"]["per_class"]["missing_tooth"]["recall"], d["pooled"]["per_class"]["chipped_tooth"]["recall"],
                        d["pooled"]["image_level"]["defect_recall"]]
    bars(axes[2], ["missing\ntooth", "chipped\ntooth", "all\ndefects"], [(pooled(cv[m]), c) for m, (_, c) in MODELS.items()],
         "Recall pooled over folds")
    handles = [Patch(color=c, label=n) for n, c in MODELS.values()] + [Line2D([], [], color=GREY, lw=0.9, ls=":", label="YOLO26s on the published split")]
    fig.legend(handles=handles, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "cv_comparison.pdf")
    plt.close(fig)


def examples(data, runs, metrics, out, fold, seed, n=6, half=56):
    gt = json.loads((data / f"fold{fold}" / "annotations" / "test.json").read_text())
    ann = {a["image_id"]: a for a in gt["annotations"]}
    dets, thr = {}, {}
    for m in MODELS:
        name = f"{m}_f{fold}_s{seed}"
        thr[m] = json.loads((metrics / f"eval_{name}.json").read_text())["threshold_choice"]["threshold"]
        dets[m] = defaultdict(list)
        for d in json.loads((runs / name / "dets_test.json").read_text()):
            if d["score"] >= thr[m]:
                dets[m][d["image_id"]].append(d)
    # evenly spaced defective test photos per class, not picked by outcome
    picks = []
    for c in (0, 1):
        ims = [im for im in gt["images"] if im["id"] in ann and ann[im["id"]]["category_id"] == c]
        picks += [ims[i] for i in np.linspace(0, len(ims) - 1, n // 2 + 2).astype(int)[1:-1]]
    names = {c["id"]: c["name"].replace("_", " ") for c in gt["categories"]}
    fig, axes = plt.subplots(len(MODELS), n, figsize=(7.2, 2.75))
    for r, (m, (label, color)) in enumerate(MODELS.items()):
        for k, im in enumerate(picks):
            ax = axes[r, k]
            x, y, w, h = ann[im["id"]]["bbox"]
            cx, cy = x + w / 2, y + h / 2
            ax.imshow(Image.open(data / f"fold{fold}" / "test" / "images" / im["file_name"]).convert("RGB"))
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=INK, lw=1.0, ls="--"))
            found = sorted(dets[m][im["id"]], key=lambda d: -d["score"])
            for d in found:
                bx, by, bw, bh = d["bbox"]
                ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=color, lw=1.4))
            if found:    # label the highest score only; lower ones overlap it
                ax.text(cx - half + 3, cy + half - 4, f"{names[found[0]['category_id']]} {found[0]['score']:.2f}", color=color, fontsize=5.8, va="bottom")
            else:
                ax.text(cx - half + 3, cy + half - 4, "no detection", color=GREY, fontsize=5.8, va="bottom")
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("#CFCECE")
            if r == 0:
                ax.set_title(names[ann[im["id"]]["category_id"]], fontweight="normal", fontsize=7)
            if k == 0:
                ax.set_ylabel(f"{label}\nthreshold {thr[m]:.2f}", fontsize=7)
    handles = [Line2D([], [], color=INK, lw=1.0, ls="--", label="labelled box")] + [Line2D([], [], color=c, lw=1.4, label=f"{n_} detection") for n_, c in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.3, h_pad=0.3)
    fig.savefig(out / f"cv_examples_fold{fold}.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    comparison(args.metrics, args.out, args.seed)
    for fold in (0, 1):
        examples(args.data, args.runs, args.metrics, args.out, fold, args.seed)


if __name__ == "__main__":
    main()
