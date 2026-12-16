"""Export MetaWorld evaluation data into readable CSV and Markdown tables.

This script mirrors the data assumptions in:
  - plot_passk_curves.py
  - plot_sft_curves.py

Outputs:
  - passk_summary.csv / passk_summary.md
  - passk_by_task.csv
  - sft_group_success.csv / sft_group_success.md
  - sft_task_success.csv
"""

import argparse
import csv
import glob
import json
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PASSK_RESULTS = REPO_ROOT / "results" / "passk" / "pass@k_results.jsonl"
DEFAULT_SFT_BASE = (
    REPO_ROOT
    / "experiments"
    / "metaworld"
    / "ML45_PRISE"
    / "quest"
    / "quest_sft_eval_ML45"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "eval_tables"

FINETUNED = [
    "box-close-v2",
    "disassemble-v2",
    "hand-insert-v2",
    "pick-place-wall-v2",
    "stick-pull-v2",
]
UNSEEN = [
    "handle-press-side-v2",
    "plate-slide-side-v2",
    "push-v2",
    "window-close-v2",
    "button-press-wall-v2",
]
PREFIX = "rollout_success_rate/"

POINTS = [
    (0, "eval_only_pretrained"),
    (1, "eval_only_sft_e001"),
    (10, "eval_only_sft_e010"),
    (40, "eval_only_sft_e040"),
    (70, "eval_only_sft_e070"),
    (100, "eval_only_sft_e100"),
    (130, "eval_only_sft_e130"),
    (160, "eval_only_sft_e160"),
    (190, "eval_only_sft_e190"),
]


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k, "")) for k in fieldnames})


def write_markdown(path, rows, fieldnames):
    with open(path, "w") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fieldnames)) + " |\n")
        for row in rows:
            f.write("| " + " | ".join(str(fmt(row.get(k, ""))) for k in fieldnames) + " |\n")


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def passk_tables(records, k):
    key = f"mean_pass_at_{k}"
    latest = {}
    for record in records:
        if record.get("k") != k:
            continue
        latest[(record["group"], record["epoch"])] = record

    summary_rows = []
    task_rows = []
    task_names = sorted({task for r in latest.values() for task in r.get("per_task", {})})
    fields = ["group", "epoch", "variant", "k", key] + [f"{t}_pass_at_{k}" for t in task_names]
    fields += [f"{t}_success_rate" for t in task_names]

    for _, record in sorted(latest.items(), key=lambda item: (item[0][0], item[0][1])):
        row = {
            "group": record["group"],
            "epoch": record["epoch"],
            "variant": record.get("variant", ""),
            "k": record.get("k", ""),
            key: record.get(key, ""),
        }
        for task in task_names:
            row[f"{task}_pass_at_{k}"] = record.get("per_task", {}).get(task, "")
            row[f"{task}_success_rate"] = (
                record.get("per_task_meta", {}).get(task, {}).get("mean_success_rate", "")
            )
        summary_rows.append(row)

        for task in task_names:
            meta = record.get("per_task_meta", {}).get(task, {})
            task_rows.append(
                {
                    "group": record["group"],
                    "epoch": record["epoch"],
                    "variant": record.get("variant", ""),
                    "k": record.get("k", ""),
                    "task": task,
                    f"pass_at_{k}": record.get("per_task", {}).get(task, ""),
                    "mean_success_rate": meta.get("mean_success_rate", ""),
                    "n_inits": meta.get("n_inits", ""),
                    "reps_per_init": meta.get("reps_per_init", ""),
                }
            )

    task_fields = [
        "group",
        "epoch",
        "variant",
        "k",
        "task",
        f"pass_at_{k}",
        "mean_success_rate",
        "n_inits",
        "reps_per_init",
    ]
    return summary_rows, fields, task_rows, task_fields


def load_summary(base, variant):
    matches = glob.glob(str(base / variant / "**" / "wandb-summary.json"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"no wandb-summary.json for {variant} under {base}")
    return sorted(matches)[0], json.load(open(sorted(matches)[0]))


def sft_tables(base):
    group_rows = []
    task_rows = []
    held = set(FINETUNED) | set(UNSEEN)

    for epoch, variant in POINTS:
        summary_path, summary = load_summary(base, variant)
        per_task = {k[len(PREFIX) :]: v for k, v in summary.items() if k.startswith(PREFIX)}
        seen_tasks = sorted(t for t in per_task if t not in held)
        if len(seen_tasks) != 40:
            raise ValueError(f"{variant}: expected 40 seen tasks, got {len(seen_tasks)}")

        groups = {
            "seen": seen_tasks,
            "unseen": UNSEEN,
            "finetuned": FINETUNED,
        }
        group_rows.append(
            {
                "epoch": epoch,
                "variant": variant,
                "seen_40_mean": sum(per_task[t] for t in groups["seen"]) / 40,
                "unseen_5_mean": sum(per_task[t] for t in groups["unseen"]) / 5,
                "finetuned_5_mean": sum(per_task[t] for t in groups["finetuned"]) / 5,
                "summary_path": summary_path,
            }
        )

        for group, tasks in groups.items():
            for task in tasks:
                task_rows.append(
                    {
                        "epoch": epoch,
                        "variant": variant,
                        "group": group,
                        "task": task,
                        "success_rate": per_task[task],
                        "summary_path": summary_path,
                    }
                )

    group_fields = [
        "epoch",
        "variant",
        "seen_40_mean",
        "unseen_5_mean",
        "finetuned_5_mean",
        "summary_path",
    ]
    task_fields = ["epoch", "variant", "group", "task", "success_rate", "summary_path"]
    return group_rows, group_fields, task_rows, task_fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--passk-results", default=str(DEFAULT_PASSK_RESULTS))
    parser.add_argument("--sft-base", default=str(DEFAULT_SFT_BASE))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(args.passk_results)
    passk_summary, passk_summary_fields, passk_task, passk_task_fields = passk_tables(
        records, args.k
    )
    write_csv(out_dir / "passk_summary.csv", passk_summary, passk_summary_fields)
    write_markdown(out_dir / "passk_summary.md", passk_summary, passk_summary_fields[:5])
    write_csv(out_dir / "passk_by_task.csv", passk_task, passk_task_fields)

    sft_group, sft_group_fields, sft_task, sft_task_fields = sft_tables(Path(args.sft_base))
    write_csv(out_dir / "sft_group_success.csv", sft_group, sft_group_fields)
    write_markdown(out_dir / "sft_group_success.md", sft_group, sft_group_fields[:5])
    write_csv(out_dir / "sft_task_success.csv", sft_task, sft_task_fields)

    print(f"wrote {len(passk_summary)} pass@{args.k} summary rows")
    print(f"wrote {len(passk_task)} pass@{args.k} per-task rows")
    print(f"wrote {len(sft_group)} SFT group rows")
    print(f"wrote {len(sft_task)} SFT per-task rows")
    print(f"output dir: {out_dir}")


if __name__ == "__main__":
    main()
