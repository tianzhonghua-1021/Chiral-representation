from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from phase32_rdkit_real_diastereomer_conformers import OUT as PHASE32_OUT
from phase32_rdkit_real_diastereomer_conformers import eval_model, train_one


ROOT = Path(__file__).resolve().parent
SOURCE = PHASE32_OUT / "phase32_real_diastereomer_library.jsonl"
OUT = ROOT / "phase33_cip_pattern_holdout_outputs"


def load_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def cip(row):
    return row["variants"]["parent"]["cip"]


def relabel_for_holdout(rows, heldout):
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if cip(row) == heldout else "train"
        out.append(item)
    return out


def summarize(metrics):
    by_group = {}
    for r in metrics:
        by_group.setdefault((r["holdout"], r["seed"]), []).append(r)
    seed_rows = []
    for (holdout, seed), group in sorted(by_group.items()):
        seed_rows.append(
            {
                "holdout": holdout,
                "seed": seed,
                "n": len(group),
                "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
                "dia1_recall": sum(r["dia1_ok"] for r in group) / len(group),
                "dia2_recall": sum(r["dia2_ok"] for r in group) / len(group),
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
                "diastereomer_recall_mean": stats.mean((r["dia1_recall"] + r["dia2_recall"]) / 2 for r in group),
                "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in group),
                "dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in group),
                "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in group),
            }
        )
    return {
        "holdout_rows": holdout_rows,
        "seed_rows": seed_rows,
        "overall_all_recall_mean": stats.mean(r["all_recall_mean"] for r in holdout_rows),
        "overall_mirror_recall_mean": stats.mean(r["mirror_recall_mean"] for r in holdout_rows),
        "overall_diastereomer_recall_mean": stats.mean(r["diastereomer_recall_mean"] for r in holdout_rows),
        "overall_mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in holdout_rows),
        "overall_dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in holdout_rows),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, histories, tag):
    labels = [r["holdout"] for r in summary["holdout_rows"]]
    all_recall = [r["all_recall_mean"] for r in summary["holdout_rows"]]
    dia_ratio = [r["dia_ratio_mean"] for r in summary["holdout_rows"]]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=170)
    axes[0].bar(labels, all_recall, color="#2563eb")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("all-negative Recall@1")
    axes[0].set_title("Held-out CIP pattern")
    axes[1].bar(labels, dia_ratio, color="#dc2626")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("diastereomer / conformer ratio")
    axes[1].set_title("Separation margin")
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_holdout_bars.png")
    plt.close(fig)

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for key in sorted({(h["holdout"], h["seed"]) for h in histories}):
        part = [h for h in histories if (h["holdout"], h["seed"]) == key]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], alpha=0.65, label=f"{key[0]}:{key[1]}")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Phase33 CIP-holdout training loss")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def write_report(summary, args, counts):
    holdout_rows = "\n".join(
        f"| {r['holdout']} | {r['test_n']} | {r['all_recall_mean']:.3f}+-{r['all_recall_std']:.3f} | {r['mirror_recall_mean']:.3f} | {r['diastereomer_recall_mean']:.3f} | {r['dia_ratio_mean']:.3f} |"
        for r in summary["holdout_rows"]
    )
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counts.items()))
    report = f"""# Phase33 CIP Pattern Holdout

## Purpose

Phase32 proved that the model separates real RDKit enantiomer and diastereomer conformers under the original scaffold split. Phase33 adds a stricter pattern holdout: train on three parent CIP patterns and test on the fourth.

## Dataset

- source library: `{SOURCE.as_posix()}`
- total real stereoisomer families: {sum(counts.values())}

| parent CIP pattern | family count |
|---|---:|
{count_rows}

## Configuration

- held-out patterns: {args.holdouts}
- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- diastereomer weight: {args.dia_weight}

## Results

- overall all-negative Recall@1: **{summary['overall_all_recall_mean']:.3f}**
- overall mirror Recall@1: **{summary['overall_mirror_recall_mean']:.3f}**
- overall diastereomer Recall@1: **{summary['overall_diastereomer_recall_mean']:.3f}**
- overall mirror/conformer ratio: **{summary['overall_mirror_ratio_mean']:.3f}**
- overall diastereomer/conformer ratio: **{summary['overall_dia_ratio_mean']:.3f}**

| held-out parent pattern | test n | all recall | mirror recall | diastereomer recall | dia ratio |
|---|---:|---:|---:|---:|---:|
{holdout_rows}

## Figures

![Holdout bars]({(OUT / 'phase33_holdout_bars.png').as_posix()})

![Loss]({(OUT / 'phase33_loss.png').as_posix()})

## Interpretation

This is a stronger generalization test than Phase32 because the model does not see the held-out parent stereochemical pattern during training. It still tests families generated by RDKit from the same Tox21 source; the next stricter version should combine CIP-pattern holdout with scaffold-family holdout and larger external sources.
"""
    (OUT / "PHASE33_CIP_PATTERN_HOLDOUT_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase33 CIP Pattern Holdout\n" in text:
        return
    addition = f"""

# Phase33 CIP Pattern Holdout

Phase33 trained on three parent CIP patterns and tested on the fourth, using the real RDKit stereoisomer families from Phase32.

![Phase33 holdout bars]({(OUT / 'phase33_holdout_bars.png').as_posix()})

Overall all-negative Recall@1: **{summary['overall_all_recall_mean']:.3f}**. Overall diastereomer Recall@1: **{summary['overall_diastereomer_recall_mean']:.3f}**. Full report: `phase33_cip_pattern_holdout_outputs/PHASE33_CIP_PATTERN_HOLDOUT_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdouts", nargs="+", default=["R/R", "S/S", "R/S", "S/R"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--dia-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase33")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    counts = {h: sum(cip(r) == h for r in rows) for h in sorted({cip(r) for r in rows})}
    metrics, histories = [], []
    for heldout in args.holdouts:
        run_rows = relabel_for_holdout(rows, heldout)
        if sum(r["split"] == "test" for r in run_rows) < 5:
            continue
        for seed in args.seeds:
            model, history = train_one(seed, args, run_rows)
            for h in history:
                h["holdout"] = heldout
            histories.extend(history)
            for m in eval_model(model, seed, run_rows, args):
                m["holdout"] = heldout
                metrics.append(m)
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed, "holdout": heldout}, OUT / f"checkpoint_holdout_{heldout.replace('/', '-')}_seed{seed}.pt")
    summary = summarize(metrics)
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.tag)
    write_report(summary, args, counts)
    if args.tag == "phase33":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
