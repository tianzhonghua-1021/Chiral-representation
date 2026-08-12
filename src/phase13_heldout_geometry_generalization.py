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
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE8 = ROOT / "phase8_central_conformer_ssl_outputs"
PHASE12 = ROOT / "phase12_mixed_family_adaptation_outputs"
OUT = ROOT / "phase13_heldout_geometry_outputs"
SEEDS = [20260809, 20260810, 20260811]
FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "helical_irregular"]
NOISES = [0.03, 0.10, 0.15]

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase10_chem_like_planar_helical import pairwise_distances, random_rotation  # noqa: E402


def normalize_bonds(p, bonds, target=1.0, passes=4):
    p = p.copy()
    for _ in range(passes):
        for i, j in bonds:
            vec = p[:, j] - p[:, i]
            dist = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            delta = 0.5 * (dist - target) * vec / dist
            p[:, i] += delta
            p[:, j] -= delta
    return p.astype("float32")


def score(family, x):
    if family == "central_skewed":
        a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
        return np.einsum("ij,ij->i", np.cross(a, b), c)
    if family == "axial_wide":
        lower = x[:, 1] - x[:, 2]
        upper = x[:, 3] - x[:, 4]
        axis = 0.5 * (x[:, 3] + x[:, 4]) - 0.5 * (x[:, 1] + x[:, 2])
        return np.einsum("ij,ij->i", np.cross(lower, upper), axis)
    if family == "planar_triangle":
        normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        handle = x[:, 3] - x[:, :3].mean(axis=1)
        return np.einsum("ij,ij->i", normal, handle)
    if family == "helical_irregular":
        a = x[:, 1] - x[:, 0]
        b = x[:, 2] - x[:, 1]
        c = x[:, 3] - x[:, 2]
        d = x[:, 4] - x[:, 3]
        return np.einsum("ij,ij->i", np.cross(a, b), c) + np.einsum("ij,ij->i", np.cross(b, c), d)
    raise ValueError(family)


def make_parent(family, n, seed):
    rng = np.random.default_rng(seed)
    if family == "central_skewed":
        p = rng.normal(size=(n, 5, 3)).astype("float32")
        p[:, 0] *= 0.08
        p[:, 1:] *= rng.uniform(0.65, 1.65, size=(n, 4, 1)).astype("float32")
        p[:, 4] = 0.45 * p[:, 1] - 0.25 * p[:, 2] + rng.normal(scale=0.35, size=(n, 3)).astype("float32")
        return (p - p.mean(axis=1, keepdims=True)).astype("float32")
    if family == "axial_wide":
        rows = []
        for _ in range(n):
            z = rng.uniform(0.55, 1.75)
            theta = rng.uniform(0.25, 1.55)
            lower = rng.uniform(0, 2 * np.pi)
            upper = lower + theta
            radii = rng.uniform(0.45, 1.85, size=4)
            p = np.zeros((5, 3), dtype=np.float32)
            p[0] = [0, 0, rng.normal(scale=0.05)]
            p[1] = [radii[0] * np.cos(lower), radii[0] * np.sin(lower), -z]
            p[2] = [radii[1] * np.cos(lower + np.pi), radii[1] * np.sin(lower + np.pi), -z * rng.uniform(0.75, 1.25)]
            p[3] = [radii[2] * np.cos(upper), radii[2] * np.sin(upper), z]
            p[4] = [radii[3] * np.cos(upper + np.pi), radii[3] * np.sin(upper + np.pi), z * rng.uniform(0.75, 1.25)]
            rows.append(p - p.mean(axis=0, keepdims=True))
        return np.stack(rows).astype("float32")
    if family == "planar_triangle":
        base = np.array([[-0.85, -0.50, 0.0], [0.85, -0.45, 0.0], [0.05, 0.95, 0.0], [0.0, 0.0, 0.9], [0.0, -0.2, -0.45]], dtype=np.float32)
        p = np.repeat(base[None], n, axis=0)
        p[:, :3, :2] += rng.normal(scale=0.08, size=(n, 3, 2)).astype("float32")
        p[:, :3, 2] += rng.normal(scale=0.018, size=(n, 3)).astype("float32")
        p[:, 3, :2] += rng.normal(scale=0.18, size=(n, 2)).astype("float32")
        p[:, 3, 2] = rng.uniform(0.45, 1.25, size=n)
        p[:, 4] += rng.normal(scale=0.12, size=(n, 3)).astype("float32")
        p = normalize_bonds(p, [(0, 1), (1, 2), (2, 0)], target=1.45, passes=3)
        return (p - p.mean(axis=1, keepdims=True)).astype("float32")
    if family == "helical_irregular":
        rows = []
        for _ in range(n):
            phase = rng.uniform(0, 2 * np.pi)
            p = np.zeros((5, 3), dtype=np.float32)
            z = 0.0
            angle = phase
            for i in range(5):
                radius = rng.uniform(0.45, 1.20)
                angle += rng.uniform(0.55, 1.55)
                z += rng.uniform(0.12, 0.62)
                p[i] = [radius * np.cos(angle), radius * np.sin(angle), z]
            p += rng.normal(scale=0.035, size=p.shape).astype("float32")
            rows.append(p - p.mean(axis=0, keepdims=True))
        p = normalize_bonds(np.stack(rows), [(0, 1), (1, 2), (2, 3), (3, 4)], target=1.0, passes=4)
        return (p - p.mean(axis=1, keepdims=True)).astype("float32")
    raise ValueError(family)


def make_family(family, n, noise, seed):
    rng = np.random.default_rng(seed + int(noise * 10000))
    parent = make_parent(family, n, seed)
    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([x @ random_rotation(rng).T for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    if family in {"planar_triangle", "helical_irregular"}:
        bonds = [(0, 1), (1, 2), (2, 0)] if family == "planar_triangle" else [(0, 1), (1, 2), (2, 3), (3, 4)]
        conf = normalize_bonds(conf, bonds, target=1.0, passes=2)
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(score(family, conf)) != np.sign(score(family, parent))
    conf[bad] = parent[bad]
    return parent, mirror, rot, conf


def load_model(stage, seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    if stage == "phase8_base":
        path = PHASE8 / f"checkpoint_final_phase8_seed{seed}_mw3.pt"
    elif stage == "phase12_mixed":
        path = PHASE12 / f"checkpoint_mixed_adapted_seed{seed}.pt"
    else:
        raise ValueError(stage)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, stage, seed, family, noise, n):
    parent, mirror, rot, conf = make_family(family, n, noise, seed=20270000)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "stage": stage,
        "checkpoint_seed": seed,
        "family": family,
        "noise": noise,
        "n": n,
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
        groups.setdefault((row["stage"], row["family"], row["noise"]), []).append(row)
    out = []
    for (stage, family, noise), group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        rot_m, rot_s = mean_std([r["rotation_distance_mean"] for r in group])
        out.append(
            {
                "stage": stage,
                "family": family,
                "noise": noise,
                "seeds": len(group),
                "distance_delta_max": max(r["distance_delta_max"] for r in group),
                "rotation_distance_mean": rot_m,
                "rotation_distance_std": rot_s,
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["noise"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, tag):
    stages = ["phase8_base", "phase12_mixed"]
    labels = {"phase8_base": "Phase8 base", "phase12_mixed": "Phase12 mixed"}
    colors = {"phase8_base": "#6b7280", "phase12_mixed": "#2563eb"}
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        for noise in NOISES:
            plt.figure(figsize=(9.0, 4.8), dpi=170)
            x = np.arange(len(FAMILIES))
            width = 0.36
            for i, stage in enumerate(stages):
                vals, errs = [], []
                for family in FAMILIES:
                    row = next(r for r in summary if r["family"] == family and r["noise"] == noise and r["stage"] == stage)
                    vals.append(row[metric])
                    errs.append(row[err])
                plt.bar(x + (i - 0.5) * width, vals, width, label=labels[stage], color=colors[stage])
                plt.errorbar(x + (i - 0.5) * width, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=1)
            if "ratio" in metric:
                plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
            if ylim:
                plt.ylim(*ylim)
            plt.xticks(x, FAMILIES, rotation=15, ha="right")
            plt.ylabel(ylabel)
            plt.title(f"Phase13 held-out geometry, noise={noise}: {ylabel}")
            plt.grid(axis="y", alpha=0.25)
            plt.legend()
            plt.tight_layout()
            plt.savefig(OUT / f"{tag}_{suffix}_noise_{noise:.2f}.png")
            plt.close()


def table(rows):
    lines = ["| stage | family | noise | dist delta max | rot dist | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['noise']:.2f} | {r['distance_delta_max']:.2e} | "
            f"{r['rotation_distance_mean']:.2e} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def write_report(summary, args, tag):
    hard = [r for r in summary if r["noise"] == max(NOISES)]
    report = f"""# Phase13 Held-out Geometry Generalization

## Purpose

Phase12 improved the trained synthetic families. Phase13 asks a stricter question: does the representation generalize to geometry distributions that were not used during mixed-family adaptation?

The held-out families keep the same 5-point input size but change the geometry distribution:

- `central_skewed`: irregular central chirality with non-tetrahedral scaling.
- `axial_wide`: wider axial radius and torsion distribution.
- `planar_triangle`: triangular planar frame with an out-of-plane handle.
- `helical_irregular`: uneven helical radius, rise, and twist.

## Configuration

- seeds: {args.seeds}
- eval examples per family/noise: {args.n}
- stages compared: Phase8 base vs Phase12 mixed checkpoint
- noise levels: {NOISES}

## How To Read The Metrics

- `dist delta max`: mirror pairs have the same pairwise distances. Values near zero confirm the task cannot be solved by distance-only geometry.
- `rot dist`: embedding distance after random rotation. Near zero means rotation consistency is preserved.
- `ratio`: mirror distance divided by same-handed conformer distance. Above 1 means mirror is farther than conformer.
- `Recall@1`: whether the conformer embedding is closer to its parent than to its mirror. Higher is better.

## Figures

![Recall noise 0.03]({(OUT / f"{tag}_recall_noise_0.03.png").as_posix()})

![Recall noise 0.10]({(OUT / f"{tag}_recall_noise_0.10.png").as_posix()})

![Recall noise 0.15]({(OUT / f"{tag}_recall_noise_0.15.png").as_posix()})

![Ratio noise 0.15]({(OUT / f"{tag}_ratio_noise_0.15.png").as_posix()})

## Hard-noise Summary

{table(hard)}

## Full Summary

{table(summary)}

## Interpretation

Phase12 is considered robust if it improves or preserves Recall@1 across these held-out families while keeping `dist delta max` near zero and `rot dist` near zero.

If one held-out family drops below the Phase8 base, the next task should add that family as an explicit generator to the mixed adaptation library rather than increasing epochs blindly.
"""
    (OUT / "PHASE13_HELDOUT_GEOMETRY_GENERALIZATION_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    report_path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = report_path.read_text(encoding="utf-8")
    if "\n# Phase13 Held-out Geometry Generalization\n" in text:
        return
    hard = [r for r in summary if r["noise"] == max(NOISES) and r["stage"] == "phase12_mixed"]
    min_recall = min(r["conformer_retrieval_at1_mean"] for r in hard)
    addition = f"""

# Phase13 Held-out Geometry Generalization

Phase13 tested whether the Phase12 mixed checkpoint generalizes to unseen synthetic geometry distributions rather than only the four trained templates.

![Phase13 held-out recall]({(OUT / 'phase13_recall_noise_0.15.png').as_posix()})

At the hardest held-out noise (`0.15`), the minimum Phase12 Recall@1 across held-out families was **{min_recall:.3f}**. Full report: `phase13_heldout_geometry_outputs/PHASE13_HELDOUT_GEOMETRY_GENERALIZATION_REPORT.md`.
"""
    with report_path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase13")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in tqdm(args.seeds, desc="Phase13 checkpoint seeds"):
        for stage in ["phase8_base", "phase12_mixed"]:
            model = load_model(stage, seed)
            for family in tqdm(FAMILIES, desc=f"{stage} seed {seed}", leave=False):
                for noise in NOISES:
                    rows.append(eval_one(model, stage, seed, family, noise, args.n))

    summary = summarize(rows)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", rows)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, args.tag)
    write_report(summary, args, args.tag)
    if args.tag == "phase13":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
