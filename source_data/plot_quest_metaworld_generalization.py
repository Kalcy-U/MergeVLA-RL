"""Plot QueST MetaWorld generalization diagnostics from the aggregated CSV."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
INPUT = (
    ROOT
    / "quest_metaworld"
    / "generalize_curve"
    / "quest_metaworld_sft_merge_generalization.csv"
)
OUTPUT = ROOT.parent / "figures" / "quest_metaworld_generalization"

METRICS = [
    ("metaworld_5_id_mean", "ID", "#E69F00", "o"),
    ("seen_40_ood_mean", "Gen.", "#009E73", "s"),
    ("unseen_5_ood_mean", "Unseen", "#7A5195", "^"),
]


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["epoch"] = int(row["epoch"])
        for field, _, _, _ in METRICS:
            row[field] = float(row[field])
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    rows = load_rows(INPUT)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(5.2, 2.55),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        layout="constrained",
    )

    sft_rows = sorted(
        (row for row in rows if row["checkpoint_type"] == "sft"),
        key=lambda row: row["epoch"],
    )
    merged_rows = sorted(
        (row for row in rows if row["checkpoint_type"] == "merged"),
        key=lambda row: row["epoch"],
    )
    epoch10_row = next(row for row in sft_rows if row["epoch"] == 10)
    merged_generalize_rows = [epoch10_row, *merged_rows]
    for field, label, color, marker in METRICS:
        axes[0].plot(
            [row["epoch"] for row in sft_rows],
            [row[field] for row in sft_rows],
            color=color,
            marker=marker,
            linewidth=1.6,
            markersize=4,
            label=label,
        )
    axes[0].plot(
        [row["epoch"] for row in merged_generalize_rows],
        [row["seen_40_ood_mean"] for row in merged_generalize_rows],
        color="#009E73",
        linestyle="--",
        linewidth=1.6,
        label="Gen. (Merged)",
    )

    arrow_epoch = 145
    lower = np.interp(
        arrow_epoch,
        [row["epoch"] for row in sft_rows],
        [row["seen_40_ood_mean"] for row in sft_rows],
    )
    upper = np.interp(
        arrow_epoch,
        [row["epoch"] for row in merged_generalize_rows],
        [row["seen_40_ood_mean"] for row in merged_generalize_rows],
    )
    axes[0].annotate(
        "",
        xy=(arrow_epoch, upper),
        xytext=(arrow_epoch, lower),
        arrowprops={"arrowstyle": "-|>", "color": "#C44E52", "linewidth": 1.3},
    )
    axes[0].text(
        arrow_epoch + 4,
        (lower + upper) / 2,
        "Merge",
        color="#C44E52",
        fontsize=6.5,
        ha="left",
        va="center",
    )
    axes[0].set_xlabel("SFT epoch")
    axes[0].set_ylabel("Mean success rate")
    axes[0].set_title("SFT trajectory", fontsize=9.5)
    axes[0].set_xticks([row["epoch"] for row in sft_rows])
    axes[0].tick_params(axis="x", labelrotation=45)
    for label in axes[0].get_xticklabels():
        label.set_horizontalalignment("right")
    axes[0].set_ylim(0.1, 0.55)
    axes[0].grid(axis="y", alpha=0.25)
    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    legend_order = [0, 1, 3, 2]
    axes[0].legend(
        [legend_handles[index] for index in legend_order],
        [legend_labels[index] for index in legend_order],
        loc="upper center",
        ncol=4,
        fontsize=6.5,
        handlelength=1.3,
        columnspacing=0.8,
    )

    sft_by_epoch = {row["epoch"]: row for row in sft_rows}
    merged_by_epoch = {row["epoch"]: row for row in merged_rows}
    matched_epochs = sorted(sft_by_epoch.keys() & merged_by_epoch.keys())
    if not matched_epochs:
        raise ValueError("no matched SFT/merged epochs available for bar comparison")

    sft_means = [
        mean([sft_by_epoch[epoch][field] for epoch in matched_epochs])
        for field, _, _, _ in METRICS
    ]
    merged_means = [
        mean([merged_by_epoch[epoch][field] for epoch in matched_epochs])
        for field, _, _, _ in METRICS
    ]
    x = np.arange(len(METRICS))
    width = 0.34
    sft_bars = axes[1].bar(
        x - width / 2, sft_means, width, color="#5286E8", label="SFT"
    )
    merged_bars = axes[1].bar(
        x + width / 2, merged_means, width, color="#D83466", label="Merged"
    )
    for sft_bar, merged_bar in zip(sft_bars, merged_bars):
        # Nudge labels outward so near-equal paired values remain readable.
        for bar, x_offset in (
            (sft_bar, -3),
            (merged_bar, 3),
        ):
            axes[1].annotate(
                f"{bar.get_height():.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(x_offset, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["ID", "Gen.", "Unseen"])
    axes[1].set_title("Matched-epoch mean", fontsize=9.5)
    axes[1].set_ylim(0, 0.56)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(
        loc="upper center",
        ncol=2,
        fontsize=6.5,
        handlelength=1.3,
        columnspacing=0.8,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    plt.close(fig)

    print(f"matched epochs for bars: {matched_epochs}")
    print(f"SFT averages: {[round(value, 6) for value in sft_means]}")
    print(f"merged averages: {[round(value, 6) for value in merged_means]}")
    print(f"wrote {OUTPUT.with_suffix('.pdf')} and {OUTPUT.with_suffix('.png')}")


if __name__ == "__main__":
    main()
