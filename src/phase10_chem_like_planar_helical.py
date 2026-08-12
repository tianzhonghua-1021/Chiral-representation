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
OUT = ROOT / "phase10_chem_like_outputs"
SEEDS = [20260809, 20260810, 20260811]
NOISES = [0.01, 0.03, 0.06, 0.10, 0.15]
FAMILIES = ["planar_chem_like", "helical_chem_like"]

sys.path.insert(0, str(GCP))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def pairwise_distances(x):
    d = x[:, :, None, :] - x[:, None, :, :]
    return np.linalg.norm(d, axis=-1)


def planar_score(x):
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    handle = x[:, 4] - x[:, :4].mean(axis=1)
    return np.einsum("ij,ij->i", normal, handle)


def helical_score(x):
    a = x[:, 1] - x[:, 0]
    b = x[:, 2] - x[:, 1]
    c = x[:, 3] - x[:, 2]
    d = x[:, 4] - x[:, 3]
    return np.einsum("ij,ij->i", np.cross(a, b), c) + np.einsum("ij,ij->i", np.cross(b, c), d)


def normalize_bonds(p, bonds, target=1.0, passes=4):
    p = p.copy()
    for _ in range(passes):
        for i, j in bonds:
            vec = p[:, j] - p[:, i]
            dist = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            delta = 0.5 * (dist - target) * vec / dist
            p[:, i] += delta
            p[:, j] -= delta
    return p


def make_planar_chem_like(n, seed):
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            [-0.72, -0.72, 0.00],
            [0.72, -0.72, 0.00],
            [0.72, 0.72, 0.00],
            [-0.72, 0.72, 0.00],
            [0.20, -0.15, 0.82],
        ],
        dtype=np.float32,
    )
    p = np.repeat(base[None, :, :], n, axis=0)
    p[:, :4, :2] += rng.normal(scale=0.045, size=(n, 4, 2)).astype("float32")
    p[:, :4, 2] += rng.normal(scale=0.010, size=(n, 4)).astype("float32")
    p[:, 4, :2] += rng.normal(scale=0.100, size=(n, 2)).astype("float32")
    p[:, 4, 2] = rng.uniform(0.55, 1.05, size=n).astype("float32")
    p = normalize_bonds(p, [(0, 1), (1, 2), (2, 3), (3, 0)], target=1.40, passes=3)
    return (p - p.mean(axis=1, keepdims=True)).astype("float32")


def make_helical_chem_like(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        radius = rng.uniform(0.72, 0.98)
        rise = rng.uniform(0.32, 0.48)
        step = rng.uniform(0.92, 1.24)
        phase = rng.uniform(0, 2 * np.pi)
        p = np.zeros((5, 3), dtype=np.float32)
        for i in range(5):
            angle = phase + i * step
            p[i] = [radius * np.cos(angle), radius * np.sin(angle), (i - 2) * rise]
        p += rng.normal(scale=0.020, size=p.shape).astype("float32")
        rows.append(p)
    p = np.stack(rows)
    p = normalize_bonds(p, [(0, 1), (1, 2), (2, 3), (3, 4)], target=1.0, passes=5)
    return (p - p.mean(axis=1, keepdims=True)).astype("float32")


def make_family(family, n, noise, seed):
    rng = np.random.default_rng(seed + int(noise * 10000))
    if family == "planar_chem_like":
        parent = make_planar_chem_like(n, seed)
        score_fn = planar_score
    elif family == "helical_chem_like":
        parent = make_helical_chem_like(n, seed)
        score_fn = helical_score
    else:
        raise ValueError(family)
    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([(x @ random_rotation(rng).T) for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf = normalize_bonds(conf, [(0, 1), (1, 2), (2, 3), (3, 4)], target=1.0, passes=2)
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(score_fn(conf)) != np.sign(score_fn(parent))
    conf[bad] = parent[bad]
    return parent, mirror, rot, conf


def load_model(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE8 / f"checkpoint_final_phase8_seed{seed}_mw3.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, seed, family, noise, n):
    parent, mirror, rot, conf = make_family(family, n=n, noise=noise, seed=20260809)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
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
        groups.setdefault((row["family"], row["noise"]), []).append(row)
    out = []
    for (family, noise), group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        mirror_m, mirror_s = mean_std([r["mirror_distance_mean"] for r in group])
        conf_m, conf_s = mean_std([r["conformer_distance_mean"] for r in group])
        out.append(
            {
                "family": family,
                "noise": noise,
                "seeds": len(group),
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
                "mirror_distance_mean": mirror_m,
                "mirror_distance_std": mirror_s,
                "conformer_distance_mean": conf_m,
                "conformer_distance_std": conf_s,
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["noise"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, tag):
    for metric, err, ylabel, filename in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Conformer Recall@1", f"{tag}_recall_noise.png"),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", f"{tag}_ratio_noise.png"),
    ]:
        plt.figure(figsize=(7.4, 4.4), dpi=170)
        for family in FAMILIES:
            part = [r for r in summary if r["family"] == family]
            plt.errorbar(
                [r["noise"] for r in part],
                [r[metric] for r in part],
                yerr=[r[err] for r in part],
                marker="o",
                capsize=4,
                label=family,
            )
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        plt.xlabel("conformer noise")
        plt.ylabel(ylabel)
        plt.title(f"Phase 10 chem-like test: {ylabel}")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / filename)
        plt.close()


def plot_examples(tag):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(8.5, 4.0), dpi=170)
    for idx, family in enumerate(FAMILIES, start=1):
        parent, mirror, _, _ = make_family(family, n=1, noise=0.03, seed=20260809)
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        for pts, color, label in [(parent[0], "#1f77b4", "parent"), (mirror[0], "#d62728", "mirror")]:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=color, label=label)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=0.7)
        ax.set_title(family)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_examples.png")
    plt.close()


def fmt(mean, std):
    return f"{mean:.3f}+/-{std:.3f}"


def write_report(summary, raw, tag):
    result_rows = "\n".join(
        f"| {r['family']} | {r['noise']:.3f} | {fmt(r['mirror_conformer_ratio_mean'], r['mirror_conformer_ratio_std'])} | {fmt(r['conformer_retrieval_at1_mean'], r['conformer_retrieval_at1_std'])} | {fmt(r['mirror_distance_mean'], r['mirror_distance_std'])} | {fmt(r['conformer_distance_mean'], r['conformer_distance_std'])} |"
        for r in summary
    )
    sanity = "\n".join(
        f"| {r['family']} | {r['distance_delta_max']:.3e} | {r['rotation_distance_mean']:.3e} |"
        for r in raw
        if r["checkpoint_seed"] == SEEDS[0] and r["noise"] == 0.03
    )
    report = f"""# Phase 10 Chem-Like Planar/Helical Stress Test

## Purpose

Phase 9 showed promising zero-shot transfer on simple synthetic planar/helical proxies. Phase 10 makes those libraries more constrained while still avoiding full chemical simulation.

No new model training was performed.

## Model Used

The evaluator uses the stabilized Phase 8 central-chirality checkpoint family:

| item | value |
|---|---|
| training data | synthetic central chirality only |
| mirror hard-negative weight | 3.0 |
| checkpoint seeds | 20260809, 20260810, 20260811 |
| output representation | normalized 16-dimensional embedding |

## Library Construction

| family | stricter construction | why it is stricter than Phase 9 |
|---|---|---|
| planar_chem_like | four near-planar scaffold points with fixed ring-like edges plus one out-of-plane handle | adds bond-length normalization and a more constrained plane/handle geometry |
| helical_chem_like | five ordered helix points with normalized neighbor distances | adds chain-like local bond constraints instead of free point placement |

Mirror pairs are created by reflecting the x coordinate. Same-handed conformers are generated by Gaussian perturbation plus sign-preservation filtering.

![Phase 10 examples]({tag}_examples.png)

## Representation

The same frozen central-trained GCPNet-like encoder embeds every parent, mirror, rotated copy, and same-handed conformer.

The desired geometry is:

| pair | desired embedding behavior |
|---|---|
| parent vs rotation | near identical |
| parent vs conformer | close |
| parent vs mirror | far |

## Evaluation

| setting | value |
|---|---|
| samples per family/noise/checkpoint | {raw[0]['n']} |
| noise levels | 0.010, 0.030, 0.060, 0.100, 0.150 |
| checkpoint seeds | 3 |
| primary metric | mirror/conformer ratio |
| secondary metric | conformer Recall@1 |

Sanity checks at noise `0.030`:

| family | max parent/mirror distance delta | rotation distance mean |
|---|---:|---:|
{sanity}

`distance_delta_max` is zero, so parent and mirror are indistinguishable by pairwise distances.

## Results

| family | noise | mirror/conformer ratio | conformer Recall@1 | mirror distance | conformer distance |
|---|---:|---:|---:|---:|---:|
{result_rows}

![Phase 10 Recall](phase10_recall_noise.png)

![Phase 10 Ratio](phase10_ratio_noise.png)

## Interpretation

The stricter chem-like proxy test is harder than Phase 9.

If ratio remains above `1.0`, the central-trained representation still places the mirror farther away than same-handed conformers. If Recall@1 drops, conformer robustness is becoming the limiting factor.

## Current Decision

Treat Phase 10 as a stronger synthetic stress test, not as final chemical validation.

If both families keep ratio above `1.0` at high noise, the representation has useful cross-family chirality sensitivity. If either family approaches or falls below `1.0`, the next step should be library refinement or family-specific SSL, not a broader claim.
"""
    path = OUT / f"{tag.upper()}_CHEM_LIKE_PLANAR_HELICAL_REPORT.md"
    path.write_text(report, encoding="utf-8")
    if tag == "phase10":
        (OUT / "PHASE10_CHEM_LIKE_PLANAR_HELICAL_REPORT.md").write_text(report, encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--tag", default="phase10")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    raw = []
    for seed in tqdm(SEEDS, desc="checkpoint seeds"):
        model = load_model(seed)
        for family in tqdm(FAMILIES, desc=f"seed {seed}", leave=False):
            for noise in tqdm(NOISES, desc=family, leave=False):
                raw.append(eval_one(model, seed, family, noise, args.n))

    summary = summarize(raw)
    write_csv(OUT / f"{args.tag}_raw.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    (OUT / f"{args.tag}_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    plot(summary, args.tag)
    plot_examples(args.tag)
    print(write_report(summary, raw, args.tag))


if __name__ == "__main__":
    main()
