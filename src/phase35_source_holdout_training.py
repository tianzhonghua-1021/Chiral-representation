from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from phase32_rdkit_real_diastereomer_conformers import eval_model, train_one


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase34_multisource_family_expansion_outputs" / "phase34_multisource_real_diastereomer_library.jsonl"
OUT = ROOT / "phase35_source_holdout_outputs"


def load_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def relabel(rows, holdout):
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["dataset"] == holdout else "train"
        out.append(item)
    return out


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(metrics):
    seed_rows = []
    for key in sorted({(r["holdout"], r["seed"]) for r in metrics}):
        holdout, seed = key
        group = [r for r in metrics if (r["holdout"], r["seed"]) == key]
        seed_rows.append(
            {
                "holdout": holdout,
                "seed": seed,
                "n": len(group),
                "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
                "dia_recall": sum((r["dia1_ok"] + r["dia2_ok"]) / 2 for r in group) / len(group),
                "all_recall": sum(r["all_ok"] for r in group) / len(group),
                "mirror_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "dia_ratio_mean": float(np.mean([(r["dia1_conformer_ratio"] + r["dia2_conformer_ratio"]) / 2 for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    holdout_rows = []
    for holdout in sorted({r["holdout"] for r in seed_rows}):
        group = [r for r in seed_rows if r["holdout"] == holdout]
        holdout_rows.append(
            {
                "holdout": holdout,
                "test_n": group[0]["n"],
                "all_recall_mean": stats.mean(r["all_recall"] for r in group),
                "all_recall_std": stats.stdev(r["all_recall"] for r in group) if len(group) > 1 else 0.0,
                "mirror_recall_mean": stats.mean(r["mirror_recall"] for r in group),
                "dia_recall_mean": stats.mean(r["dia_recall"] for r in group),
                "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in group),
                "dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in group),
                "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in group),
            }
        )
    return {
        "holdout_rows": holdout_rows,
        "seed_rows": seed_rows,
        "overall_all_recall_mean": stats.mean(r["all_recall_mean"] for r in holdout_rows),
        "overall_dia_recall_mean": stats.mean(r["dia_recall_mean"] for r in holdout_rows),
        "overall_dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in holdout_rows),
    }


def plot(summary, histories):
    labels = [r["holdout"] for r in summary["holdout_rows"]]
    all_recall = [r["all_recall_mean"] for r in summary["holdout_rows"]]
    dia_ratio = [r["dia_ratio_mean"] for r in summary["holdout_rows"]]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=170)
    axes[0].bar(labels, all_recall, color="#2563eb")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("all-negative Recall@1")
    axes[0].set_title("Source holdout")
    axes[1].bar(labels, dia_ratio, color="#dc2626")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("diastereomer / conformer ratio")
    axes[1].set_title("Separation margin")
    fig.tight_layout()
    fig.savefig(OUT / "phase35_source_holdout_bars.png")
    plt.close(fig)

    plt.figure(figsize=(7.8, 4.2), dpi=170)
    for key in sorted({(h["holdout"], h["seed"]) for h in histories}):
        part = [h for h in histories if (h["holdout"], h["seed"]) == key]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], alpha=0.7, label=f"{key[0]}:{key[1]}")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Phase35 source-holdout training loss")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "phase35_source_holdout_loss.png")
    plt.close()


def write_report(summary, args, counts):
    source_rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counts.items()))
    result_rows = "\n".join(
        f"| {r['holdout']} | {r['test_n']} | {r['all_recall_mean']:.3f}+-{r['all_recall_std']:.3f} | {r['mirror_recall_mean']:.3f} | {r['dia_recall_mean']:.3f} | {r['dia_ratio_mean']:.3f} | {r['rotation_distance_mean']:.2e} |"
        for r in summary["holdout_rows"]
    )
    report = f"""# Phase35 Source Holdout On Expanded Families

## Purpose

Phase34 expanded the real RDKit four-variant stereoisomer library to multiple MoleculeNet sources. Phase35 tests whether the same representation logic transfers across source datasets.

## Dataset

- source library: `{SOURCE.as_posix()}`
- total families: {sum(counts.values())}

| source | families |
|---|---:|
{source_rows}

HIV is not used as a holdout because strict filtering found no exactly two-center assigned tetrahedral families.

## Training

- holdout sources: {args.holdouts}
- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- noise: {args.noise}
- mirror weight: {args.mirror_weight}
- diastereomer weight: {args.dia_weight}

For each run, the held-out source is used only for evaluation. All other sources are training families.

## Results

- overall all-negative Recall@1: **{summary['overall_all_recall_mean']:.3f}**
- overall diastereomer Recall@1: **{summary['overall_dia_recall_mean']:.3f}**
- overall diastereomer/conformer ratio: **{summary['overall_dia_ratio_mean']:.3f}**

| held-out source | test n | all recall | mirror recall | diastereomer recall | dia ratio | rotation distance |
|---|---:|---:|---:|---:|---:|---:|
{result_rows}

## Figures

![Phase35 source holdout bars]({(OUT / 'phase35_source_holdout_bars.png').as_posix()})

![Phase35 source holdout loss]({(OUT / 'phase35_source_holdout_loss.png').as_posix()})

## Interpretation

This is stricter than random family split because the model must generalize from one collection bias to another. A high Recall@1 with ratio > 1 means the representation keeps conformer/rotation variants closer than mirror and single-center-flipped diastereomers on unseen source chemistry.
"""
    (OUT / "PHASE35_SOURCE_HOLDOUT_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase35 Source Holdout On Expanded Families\n" in text:
        return
    addition = f"""

# Phase35 Source Holdout On Expanded Families

Phase35 trained on all sources except one held-out dataset and evaluated the expanded real RDKit stereoisomer representation on the held-out source.

![Phase35 source holdout bars]({(OUT / 'phase35_source_holdout_bars.png').as_posix()})

Overall all-negative Recall@1: **{summary['overall_all_recall_mean']:.3f}**. Overall diastereomer Recall@1: **{summary['overall_dia_recall_mean']:.3f}**. Full report: `phase35_source_holdout_outputs/PHASE35_SOURCE_HOLDOUT_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdouts", nargs="+", default=["BBBP", "BACE", "SIDER", "TOXCAST"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--dia-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    metrics, histories = [], []
    for holdout in args.holdouts:
        if counts.get(holdout, 0) < 5:
            continue
        run_rows = relabel(rows, holdout)
        for seed in args.seeds:
            model, history = train_one(seed, args, run_rows)
            for h in history:
                h["holdout"] = holdout
            histories.extend(history)
            for m in eval_model(model, seed, run_rows, args):
                m["holdout"] = holdout
                metrics.append(m)
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed, "holdout": holdout}, OUT / f"checkpoint_{holdout}_seed{seed}.pt")
    summary = summarize(metrics)
    write_csv(OUT / "phase35_metrics.csv", metrics)
    write_csv(OUT / "phase35_history.csv", histories)
    (OUT / "phase35_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories)
    write_report(summary, args, counts)
    append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
