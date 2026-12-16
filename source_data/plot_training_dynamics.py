"""Generate the four RL training-dynamics figures with one shared style.

Run from the repository root with:

    RLinf/.venv-openpi-metaworld/bin/python \
        paper/source_data/plot_training_dynamics.py

Each experiment keeps its established smoothing and step range, while all
visual settings are shared.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parent
FIGURE_DIR = ROOT.parent / "figures"

COLORS = {"Merged": "#E13F6B", "SFT-best": "#7397F5"}
FIGURE_SIZE = (4, 4)
DPI = 300
LINE_WIDTH = 1.8
TARGET_FRACTION = 0.95

plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    }
)


def ema(values: np.ndarray, alpha: float) -> np.ndarray:
    """TensorBoard-style causal EMA; alpha=0 returns the raw values."""
    smoothed = np.empty_like(values, dtype=float)
    smoothed[0] = values[0]
    for index in range(1, len(values)):
        smoothed[index] = alpha * smoothed[index - 1] + (1.0 - alpha) * values[index]
    return smoothed


def load_wide_csv(path: Path, column: int) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    steps = np.asarray([row[0] for row in rows], dtype=float)
    values = np.asarray([row[column] for row in rows], dtype=float)
    return steps, values


def load_curve_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    values = np.asarray(rows, dtype=float)
    return values[:, 0], values[:, 1]


def load_tensorboard(path: Path) -> tuple[np.ndarray, np.ndarray]:
    accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
    accumulator.Reload()
    scalars = accumulator.Scalars("env/success_once")
    steps = np.asarray([scalar.step for scalar in scalars], dtype=float)
    values = np.asarray([scalar.value for scalar in scalars], dtype=float)
    return steps, values


def plot_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    output_name: str,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    ranges: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    entropy_style: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    best_steps, best_values = curves["SFT-best"]
    threshold = best_values[0] + TARGET_FRACTION * (
        best_values.max() - best_values[0]
    )
    crossing_steps = {}
    for label in ("Merged", "SFT-best"):
        steps, values = curves[label]
        if ranges is not None and label in ranges:
            lower, upper = ranges[label]
            ax.fill_between(
                steps,
                lower,
                upper,
                color=COLORS[label],
                alpha=0.18,
                linewidth=0,
                zorder=0,
            )
        crossings = np.flatnonzero(values >= threshold)
        if len(crossings) == 0:
            crossing_steps[label] = np.nan
            print(f"{output_name}: {label} does not reach the 95% target")
            continue
        optimum_index = int(crossings[0])
        optimum_step = steps[optimum_index]
        crossing_steps[label] = optimum_step
        ax.plot(
            steps,
            values,
            color=COLORS[label],
            linewidth=1.6 if entropy_style else LINE_WIDTH,
            label=label,
            zorder=2,
        )
        print(f"{output_name}: {label} first reaches target at step {optimum_step:g}")

    ax.axhline(
        threshold,
        color="#000000",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="95% target",
        zorder=1,
    )
    if all(np.isfinite(crossing_steps[label]) for label in ("Merged", "SFT-best")):
        merged_step = crossing_steps["Merged"]
        best_step = crossing_steps["SFT-best"]
        reduction = (best_step - merged_step) / best_step * 100.0
        print(
            f"{output_name}: target={threshold:.6f}; "
            f"step reduction={reduction:.1f}%"
        )

    label_kwargs = {}
    if entropy_style:
        label_kwargs = {
            "fontsize": 12,
            "fontweight": "bold",
            "fontfamily": "sans-serif",
        }
    ax.set_xlabel("RL Global Step" if entropy_style else "RL global step", **label_kwargs)
    ax.set_ylabel("Success Rate" if entropy_style else "Success rate", **label_kwargs)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if entropy_style:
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
    else:
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right")
    fig.tight_layout()

    output = FIGURE_DIR / output_name
    fig.savefig(output, dpi=DPI)
    plt.close(fig)
    print(f"saved {output}")


def quest_libero() -> None:
    path = ROOT / "quest_libero" / "quest_rl_libero_10.csv"
    curves = {
        "Merged": load_wide_csv(path, 1),
        "SFT-best": load_wide_csv(path, 7),
    }
    plot_curves(
        curves,
        "quest_libero_training_curve.png",
        xlim=(0, 25),
        ylim=(0.75, 0.95),
    )


def pi05_libero() -> None:
    directory = ROOT / "pi_libero"
    paths = {
        "Merged": directory / "events.out.tfevents.sftmerge.4126.0",
        "SFT-best": directory / "events.out.tfevents.sftbest.81608.0",
    }
    curves = {}
    for label, path in paths.items():
        steps, values = load_tensorboard(path)
        keep = steps <= 250
        curves[label] = steps[keep], ema(values[keep], 0.9)
    plot_curves(
        curves,
        "pi05_libero_training_progress_2.png",
        xlim=(0, 250),
        ylim=(0.90, 1.00),
    )


def quest_metaworld() -> None:
    directory = ROOT / "quest_metaworld" / "rl_curves"
    paths = {
        "Merged": (
            directory / "merged_e010_e090_rl_overall_sr.csv",
            directory / "merged_e010_e090_seed1_rl_overall_sr.csv",
        ),
        "SFT-best": (
            directory / "best_e090_rl_overall_sr.csv",
            directory / "best_e090_seed1_rl_overall_sr.csv",
        ),
    }
    curves = {}
    ranges = {}
    for label, seed_paths in paths.items():
        common_steps = None
        seed_values = []
        for path in seed_paths:
            steps, values = load_curve_csv(path)
            keep = steps <= 120
            steps = steps[keep]
            values = ema(values[keep], 0.2)
            if common_steps is None:
                common_steps = steps
            elif not np.array_equal(common_steps, steps):
                raise ValueError(f"step mismatch for {label}: {path}")
            seed_values.append(values)

        stacked = np.stack(seed_values)
        curves[label] = common_steps, stacked.mean(axis=0)
        ranges[label] = stacked.min(axis=0), stacked.max(axis=0)
    plot_curves(
        curves,
        "quest_metaworld_training_curve.png",
        xlim=(0, 120),
        ylim=(0.35, 0.90),
        ranges=ranges,
        entropy_style=True,
    )


def pi05_metaworld() -> None:
    directory = ROOT / "pi_metaworld" / "rl_curve"
    paths = {
        "Merged": directory
        / "merge_012054"
        / "events.out.tfevents.1783041680.compute-node-a.28.0",
        "SFT-best": directory
        / "best_140211"
        / "events.out.tfevents.1783087359.compute-node-b.27.0",
    }
    grid = np.arange(0, 100, dtype=float)
    curves = {}
    for label, path in paths.items():
        steps, values = load_tensorboard(path)
        keep = (grid >= steps.min()) & (grid <= steps.max())
        curve_steps = grid[keep]
        interpolated = np.interp(curve_steps, steps, values)
        curves[label] = curve_steps, ema(interpolated, 0.8)
    plot_curves(
        curves,
        "pi_metaworld_training_curves.png",
        xlim=(0, 99),
        ylim=(0.25, 0.70),
    )


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    quest_libero()
    pi05_libero()
    quest_metaworld()
    pi05_metaworld()


if __name__ == "__main__":
    main()
