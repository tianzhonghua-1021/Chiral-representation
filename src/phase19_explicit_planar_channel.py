from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE16 = ROOT / "phase16_planar_weight_scan_outputs"
OUT = ROOT / "phase19_explicit_planar_channel_outputs"
SEEDS = [20260809, 20260810, 20260811]
EVAL_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase10_chem_like_planar_helical import pairwise_distances  # noqa: E402
from phase18_planar_generator_diversity import make_eval_family  # noqa: E402


class ExplicitPlanarChannel(nn.Module):
    def __init__(self, encoder, alpha):
        super().__init__()
        self.encoder = encoder
        self.alpha = float(alpha)

    def forward(self, coords):
        z = self.encoder(coords)
        centered = coords - coords.mean(dim=1, keepdim=True)
        normal = torch.cross(centered[:, 1] - centered[:, 0], centered[:, 2] - centered[:, 0], dim=-1)
        handle = centered[:, 4] - centered[:, :4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1, keepdim=True)
        scale = torch.linalg.norm(normal, dim=-1, keepdim=True) * torch.linalg.norm(handle, dim=-1, keepdim=True) + 1e-9
        signed = torch.tanh(signed / scale)
        out = torch.cat([z, self.alpha * signed], dim=-1)
        return nn.functional.normalize(out, dim=-1)


def load_model(seed, alpha):
    encoder = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE16 / f"checkpoint_planar_weight_3x_seed{seed}.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(ckpt["model"])
    encoder.eval()
    return ExplicitPlanarChannel(encoder, alpha).eval()


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, stage, seed, family, n_eval):
    parent, mirror, rot, conf = make_eval_family(family, n_eval, NOISE, seed=20291000 + seed % 1000)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "stage": stage,
        "checkpoint_seed": seed,
        "family": family,
        "noise": NOISE,
        "n": n_eval,
        "distance_delta_max": float(np.max(np.abs(pairwise_distances(parent) - pairwise_distances(mirror)))),
        "rotation_distance_mean": float(rot_dist.mean()),
        "mirror_distance_mean": float(mirror_dist.mean()),
        "conformer_distance_mean": float(conf_dist.mean()),
        "mirror_conformer_ratio": float(mirror_dist.mean() / (conf_dist.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


def mean_std(values):
    return stats.mean(values), stats.stdev(values) if len(values) > 1 else 0.0


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], row["family"]), []).append(row)
    out = []
    for (stage, family), group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        out.append(
            {
                "stage": stage,
                "family": family,
                "noise": NOISE,
                "seeds": len(group),
                "distance_delta_max": max(r["distance_delta_max"] for r in group),
                "rotation_distance_mean": mean_std([r["rotation_distance_mean"] for r in group])[0],
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose(summary, alphas):
    base = {r["family"]: r for r in summary if r["stage"] == "phase16_best"}
    planar_eval = ["planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset"]
    non_planar = ["central_skewed", "axial_wide", "helical_irregular"]
    choices = []
    for alpha in alphas:
        stage = f"explicit_alpha_{alpha:g}"
        rows = {r["family"]: r for r in summary if r["stage"] == stage}
        choices.append(
            {
                "stage": stage,
                "alpha": alpha,
                "planar_mean_delta": float(np.mean([rows[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval])),
                "planar_min_delta": float(min(rows[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval)),
                "nonplanar_min_delta": float(min(rows[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in non_planar)),
                "planar_triangle_recall": rows["planar_triangle"]["conformer_retrieval_at1_mean"],
                "planar_offset_recall": rows["planar_offset"]["conformer_retrieval_at1_mean"],
            }
        )
    ok = [c for c in choices if c["nonplanar_min_delta"] >= -0.01]
    return max(ok or choices, key=lambda c: (c["planar_mean_delta"], c["planar_min_delta"]))


def plot(summary, alphas, tag):
    stages = ["phase16_best"] + [f"explicit_alpha_{a:g}" for a in alphas]
    colors = ["#7c3aed", "#2563eb", "#ea580c", "#dc2626", "#16a34a"]
    x = np.arange(len(EVAL_FAMILIES))
    width = min(0.16, 0.75 / len(stages))
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1 at noise 0.15", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        plt.figure(figsize=(11.0, 5.0), dpi=170)
        for i, stage in enumerate(stages):
            vals, errs = [], []
            for family in EVAL_FAMILIES:
                row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
                vals.append(row[metric])
                errs.append(row[err])
            xpos = x + (i - (len(stages) - 1) / 2) * width
            plt.bar(xpos, vals, width, label=stage, color=colors[i % len(colors)])
            plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=2, linewidth=0.7)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        if ylim:
            plt.ylim(*ylim)
        plt.xticks(x, EVAL_FAMILIES, rotation=16, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"Phase19 explicit planar channel: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()


def table(rows):
    lines = ["| stage | eval family | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def write_report(summary, best, args, tag):
    report = f"""# Phase19 Explicit Planar Channel

## Purpose

The auxiliary-head probe showed that a classifier on the existing 16D embedding does not create a stable global handedness axis. This test adds a direct reflection-sensitive scalar to the representation:

```text
signed = tanh(dot(cross(x1 - x0, x2 - x0), x4 - mean(x0..x3)) / scale)
representation = normalize([phase16_embedding, alpha * signed])
```

No model training is used here; this isolates whether an explicit planar invariant helps the retrieval geometry.

## Configuration

- base checkpoint: Phase16 `planar_weight_3x`
- alphas scanned: {args.alphas}
- seeds: {args.seeds}
- eval examples per family: {args.n_eval}
- eval noise: {NOISE}

## Main Result

Best accepted setting: **{best['stage']}**.

- mean planar Recall@1 delta vs Phase16: **{best['planar_mean_delta']:+.3f}**
- worst planar Recall@1 delta vs Phase16: **{best['planar_min_delta']:+.3f}**
- worst non-planar Recall@1 delta vs Phase16: **{best['nonplanar_min_delta']:+.3f}**
- `planar_triangle` Recall@1: **{best['planar_triangle_recall']:.3f}**
- unseen `planar_offset` Recall@1: **{best['planar_offset_recall']:.3f}**

## Figures

![Recall]({(OUT / f"{tag}_recall.png").as_posix()})

![Ratio]({(OUT / f"{tag}_ratio.png").as_posix()})

## Full Summary

{table(summary)}

## Interpretation

This is the first Phase19 variant that directly changes the representation geometry rather than only adding a supervised readout. If a small alpha improves planar Recall@1 without hurting non-planar families, the next step is to fold this scalar channel into the trainable encoder instead of keeping it as a post-hoc append.
"""
    (OUT / "PHASE19_EXPLICIT_PLANAR_CHANNEL_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(best):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase19 Explicit Planar Channel\n" in text:
        return
    addition = f"""

# Phase19 Explicit Planar Channel

Phase19 first tested an auxiliary handedness head, then added a direct signed planar scalar to the Phase16 representation.

![Phase19 explicit channel recall]({(OUT / 'phase19_explicit_recall.png').as_posix()})

Best setting: **{best['stage']}**. Mean planar Recall@1 delta vs Phase16: **{best['planar_mean_delta']:+.3f}**. Worst non-planar delta: **{best['nonplanar_min_delta']:+.3f}**. Full report: `phase19_explicit_planar_channel_outputs/PHASE19_EXPLICIT_PLANAR_CHANNEL_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--n-eval", type=int, default=3000)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase19_explicit")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw = []
    for seed in args.seeds:
        raw.extend([eval_one(load_model(seed, 0.0), "phase16_best", seed, family, args.n_eval) for family in EVAL_FAMILIES])
        for alpha in args.alphas:
            stage = f"explicit_alpha_{alpha:g}"
            model = load_model(seed, alpha)
            raw.extend([eval_one(model, stage, seed, family, args.n_eval) for family in EVAL_FAMILIES])
    summary = summarize(raw)
    best = choose(summary, args.alphas)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, args.alphas, args.tag)
    write_report(summary, best, args, args.tag)
    if args.tag == "phase19_explicit":
        append_current_report(best)
    print(json.dumps({"out": str(OUT), "best": best, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
