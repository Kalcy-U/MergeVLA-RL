"""Plot the MetaWorld ML45 Pass@4 checkpoint comparison used in the paper."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "passk" / "ML45_passk_summary.csv"
OUTPUT = ROOT.parent / "figures" / "pass_at_k_comparison.pdf"

# Match the training-dynamics figures.
COLORS = {"merged": "#E13F6B", "sft": "#7397F5"}
MARKERS = {"merged": "s", "sft": "o"}
LINE_WIDTH = 1.6


def load_curves(max_epoch=140):
    curves = {"merged": {}, "sft": {}}
    with DATA.open(newline="") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            if epoch <= max_epoch:
                curves[row["group"]][epoch] = float(row["mean_pass_at_4"])

    # merge(10, 10) is the epoch-10 SFT checkpoint.
    curves["merged"][10] = curves["sft"][10]
    return curves


def main():
    curves = load_curves()
    fig, ax = plt.subplots(figsize=(4, 3.1))

    for key, label in [("sft", "SFT"), ("merged", "Merged")]:
        epochs = sorted(curves[key])
        values = [curves[key][epoch] for epoch in epochs]
        ax.plot(
            epochs,
            values,
            color=COLORS[key],
            linewidth=LINE_WIDTH,
            marker=MARKERS[key],
            markersize=4.8,
            markerfacecolor=(1.0, 1.0, 1.0, 0.78),
            markeredgecolor=COLORS[key],
            markeredgewidth=1.3,
            label=label,
        )

    ax.set_xlabel(
        "SFT Epoch", fontsize=12, fontweight="bold", fontfamily="sans-serif"
    )
    ax.set_ylabel(
        "Mean Pass@4", fontsize=12, fontweight="bold", fontfamily="sans-serif"
    )
    ax.set_xlim(0, 145)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 145])
    ax.grid(color="#D8D8D8", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.tick_params(axis="both", labelsize=10)
    for tick_label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        tick_label.set_fontfamily("sans-serif")
    for spine in ax.spines.values():
        spine.set_color("#C9C9C9")
        spine.set_linewidth(1.2)

    legend = ax.legend(
        loc="lower right",
        frameon=True,
        fancybox=True,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#C7C7C7",
        prop={"family": "sans-serif", "size": 9},
    )
    legend.get_frame().set_linewidth(1.2)
    fig.tight_layout()
    fig.savefig(OUTPUT)
    plt.close(fig)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
