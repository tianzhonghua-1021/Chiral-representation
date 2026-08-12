from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from phase25_full_graph_encoder import OUT as PHASE25_OUT
from phase25_full_graph_encoder import eval_model, load_library, train_one


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase26_strict_holdout_training_outputs"


def is_nitrile(row):
    return "C#N" in row["smiles_at"]


def is_acid(row):
    return "C(=O)O" in row["smiles_at"]


def is_large(row):
    return row["n_atoms"] >= 18


RULES = {
    "nitrile_holdout": is_nitrile,
    "acid_holdout": is_acid,
    "large_holdout": is_large,
    "union_holdout": lambda r: is_nitrile(r) or is_acid(r) or is_large(r),
}


def apply_split(rows, rule_name):
    rule = RULES[rule_name]
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if rule(row) else "train"
        out.append(item)
    return out


def summarize(metrics):
    by_seed = {}
    for r in metrics:
        by_seed.setdefault(r["seed"], []).append(r)
    seed_rows = []
    for seed, group in sorted(by_seed.items()):
        seed_rows.append(
            {
                "seed": seed,
                "n": len(group),
                "recall_at1": sum(r["retrieval_ok"] for r in group) / len(group),
                "ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "seeds": len(seed_rows),
        "test_n": seed_rows[0]["n"],
        "recall_at1_mean": stats.mean(r["recall_at1"] for r in seed_rows),
        "recall_at1_std": stats.stdev(r["recall_at1"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "ratio_mean": stats.mean(r["ratio_mean"] for r in seed_rows),
        "ratio_std": stats.stdev(r["ratio_mean"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_distance_mean": stats.mean(r["mirror_distance_mean"] for r in seed_rows),
        "conformer_distance_mean": stats.mean(r["conformer_distance_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summaries, histories, tag):
    names = list(summaries)
    x = np.arange(len(names))
    plt.figure(figsize=(8.8, 4.6), dpi=170)
    plt.bar(x, [summaries[n]["recall_at1_mean"] for n in names], color="#2563eb")
    plt.errorbar(x, [summaries[n]["recall_at1_mean"] for n in names], yerr=[summaries[n]["recall_at1_std"] for n in names], fmt="none", color="black", capsize=3)
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylim(0, 1.04)
    plt.ylabel("Recall@1")
    plt.title("Phase26 strict holdout full-graph training")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_recall.png")
    plt.close()

    plt.figure(figsize=(8.8, 4.6), dpi=170)
    plt.bar(x, [summaries[n]["ratio_mean"] for n in names], color="#dc2626")
    plt.errorbar(x, [summaries[n]["ratio_mean"] for n in names], yerr=[summaries[n]["ratio_std"] for n in names], fmt="none", color="black", capsize=3)
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylabel("mirror / conformer ratio")
    plt.title("Phase26 strict holdout separation")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio.png")
    plt.close()

    plt.figure(figsize=(8.8, 4.6), dpi=170)
    for rule in names:
        part = [h for h in histories if h["rule"] == rule]
        by_epoch = {}
        for h in part:
            by_epoch.setdefault(h["epoch"], []).append(h["loss"])
        xs = sorted(by_epoch)
        plt.plot(xs, [float(np.mean(by_epoch[e])) for e in xs], label=rule)
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase26 training loss")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def write_report(summaries, args):
    rows = "\n".join(
        f"| {name} | {s['test_n']} | {s['recall_at1_mean']:.3f}+-{s['recall_at1_std']:.3f} | {s['ratio_mean']:.3f}+-{s['ratio_std']:.3f} | {s['mirror_distance_mean']:.3f} | {s['conformer_distance_mean']:.3f} |"
        for name, s in summaries.items()
    )
    report = f"""# Phase26 Strict Holdout Training

## Purpose

Phase25 used the RDKit full-graph library but kept the original simple split. Phase26 repeats full-graph training with stricter chemistry holdouts.

## Holdout Rules

- `nitrile_holdout`: all `C#N` molecules are test only
- `acid_holdout`: all `C(=O)O` molecules are test only
- `large_holdout`: molecules with at least 18 explicit atoms are test only
- `union_holdout`: any of the above is test only

## Model

Same as Phase25: a minimal full-graph encoder using atoms, bonds, full 3D coordinates, and one RDKit stereocenter signed scalar channel.

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- learning rate: {args.lr}

## Results

| holdout | test n | Recall@1 mean+-std | ratio mean+-std | mirror dist | conformer dist |
|---|---:|---:|---:|---:|---:|
{rows}

## Figures

![Recall]({(OUT / 'phase26_recall.png').as_posix()})

![Ratio]({(OUT / 'phase26_ratio.png').as_posix()})

![Loss]({(OUT / 'phase26_loss.png').as_posix()})

## Interpretation

These splits are stricter than Phase25 because the test molecules contain held-out chemical motifs or size regimes. Strong performance here means the full-graph representation is not only separating mirrored coordinate views within near-duplicate train/test chemistry.
"""
    (OUT / "PHASE26_STRICT_HOLDOUT_TRAINING_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summaries):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase26 Strict Holdout Training\n" in text:
        return
    worst = min(s["recall_at1_mean"] for s in summaries.values())
    addition = f"""

# Phase26 Strict Holdout Training

Phase26 repeated full-graph encoder training with chemistry holdouts: nitrile, acid, large-molecule, and union holdout.

![Phase26 recall]({(OUT / 'phase26_recall.png').as_posix()})

Worst strict-holdout Recall@1: **{worst:.3f}**. Full report: `phase26_strict_holdout_training_outputs/PHASE26_STRICT_HOLDOUT_TRAINING_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", nargs="+", default=list(RULES))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase26")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    base_rows = load_library()
    all_metrics, all_histories, summaries = [], [], {}
    for rule in args.rules:
        rows = apply_split(base_rows, rule)
        metrics = []
        for seed in args.seeds:
            model, history = train_one(seed, args, rows)
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed, "rule": rule}, OUT / f"checkpoint_{rule}_seed{seed}.pt")
            for h in history:
                all_histories.append({"rule": rule, **h})
            part = eval_model(model, seed, rows, args)
            for m in part:
                all_metrics.append({"rule": rule, **m})
            metrics.extend(part)
        summaries[rule] = summarize(metrics)
    write_csv(OUT / f"{args.tag}_metrics.csv", all_metrics)
    write_csv(OUT / f"{args.tag}_history.csv", all_histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    plot(summaries, all_histories, args.tag)
    write_report(summaries, args)
    if args.tag == "phase26":
        append_current_report(summaries)
    print(json.dumps({"out": str(OUT), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
