"""Image-level defect recall and AP50 against severity for every perturbation.

    python scripts/plot_robustness.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, TEAL, INK, GREY = "#0F4D92", "#2A9D8F", "#272727", "#4D4D4D"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 8, "legend.frameon": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    ap.add_argument("--name", default="robustness")
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()

    d = json.loads((args.metrics / f"{args.name}.json").read_text())
    names = list(d["conditions"])
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.0), sharey=True)
    for ax, n in zip(axes.ravel(), names):
        c = d["conditions"][n]
        x = [0, 1, 2, 3]
        for key, color, clean in (("image_defect_recall", BLUE, d["clean"]["image_defect_recall"]), ("ap50_mean", TEAL, d["clean"]["ap50_mean"])):
            y = [clean] + [lv[key] for lv in c["levels"]]
            ax.plot(x, y, color=color, lw=1.4, zorder=2)
            inside = [True] + [lv["inside_training_range"] for lv in c["levels"]]
            ax.scatter(x, y, s=22, zorder=3, edgecolor=color, linewidth=1.2, color=[("white" if i else color) for i in inside])
        ax.set_title(n.replace("_", " "))
        ax.set_xticks(x, ["clean"] + [f"{lv['value']:g}" for lv in c["levels"]])
        ax.set_xlabel(c["label"], fontsize=6.5, color=GREY)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for ax in axes[:, 0]:
        ax.set_ylabel("score")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.4, label="image-level defect recall"), Line2D([], [], color=TEAL, lw=1.4, label="AP50 (mean of folds)"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="inside training range"),
                        Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="outside training range")],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"{args.name}.pdf")


if __name__ == "__main__":
    main()
