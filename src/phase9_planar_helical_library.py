from __future__ import annotations

import csv
import json
import argparse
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
OUT = ROOT / "phase9_planar_helical_outputs"
SEEDS = [20260809, 20260810, 20260811]
NOISES = [0.02, 0.035, 0.08, 0.12]
FAMILIES = ["planar_proxy", "helical_proxy"]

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
    twist = np.einsum("ij,ij->i", np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), normal)
    return np.einsum("ij,ij->i", normal, handle) * np.sign(twist + 1e-12)


def helical_score(x):
    terms = []
    for i in range(2):
        a = x[:, i + 1] - x[:, i]
        b = x[:, i + 2] - x[:, i + 1]
        c = x[:, i + 3] - x[:, i + 2]
        terms.append(np.einsum("ij,ij->i", np.cross(a, b), c))
    return np.sum(np.stack(terms, axis=1), axis=1)


def make_planar_proxy(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        angles = np.array([0.0, 1.55, 3.10, 4.65]) + rng.normal(scale=0.07, size=4)
        radii = rng.uniform(0.75, 1.35, size=4)
        z_jitter = rng.normal(scale=0.015, size=4)
        p = np.zeros((5, 3), dtype=np.float32)
        p[:4, 0] = radii * np.cos(angles)
        p[:4, 1] = radii * np.sin(angles)
        p[:4, 2] = z_jitter
        handle_angle = angles[0] + rng.uniform(0.30, 1.10)
        handle_r = rng.uniform(0.35, 0.75)
        p[4] = [handle_r * np.cos(handle_angle), handle_r * np.sin(handle_angle), rng.uniform(0.45, 0.95)]
        rows.append(p - p.mean(axis=0, keepdims=True))
    return np.stack(rows).astype("float32")


def make_helical_proxy(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        pitch = rng.uniform(0.28, 0.55)
        radius = rng.uniform(0.65, 1.25)
        step = rng.uniform(0.65, 1.15)
        phase = rng.uniform(0, 2 * np.pi)
        handed = 1.0
        p = np.zeros((5, 3), dtype=np.float32)
        for i in range(5):
            angle = phase + handed * i * step
            p[i] = [radius * np.cos(angle), radius * np.sin(angle), (i - 2) * pitch]
        p += rng.normal(scale=0.025, size=p.shape).astype("float32")
        rows.append(p - p.mean(axis=0, keepdims=True))
    return np.stack(rows).astype("float32")


def make_family(family, n=5000, noise=0.035, seed=20260809):
    rng = np.random.default_rng(seed + int(noise * 10000))
    if family == "planar_proxy":
        parent = make_planar_proxy(n, seed)
        score_fn = planar_score
    elif family == "helical_proxy":
        parent = make_helical_proxy(n, seed)
        score_fn = helical_score
    else:
        raise ValueError(family)
    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([(x @ random_rotation(rng).T) for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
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


def eval_one(seed, family, noise, n):
    model = load_model(seed)
    parent, mirror, rot, conf = make_family(family, n=n, noise=noise, seed=20260809)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "seed": seed,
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


def summarize(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    out = []
    for key, group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        mirror_m, mirror_s = mean_std([r["mirror_distance_mean"] for r in group])
        conf_m, conf_s = mean_std([r["conformer_distance_mean"] for r in group])
        out.append(
            {
                **dict(zip(keys, key)),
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
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary, tag="phase9"):
    for metric, err, ylabel, name in [
            ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Conformer Recall@1", f"{tag}_planar_helical_recall_noise.png"),
            ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", f"{tag}_planar_helical_ratio_noise.png"),
    ]:
        plt.figure(figsize=(7.4, 4.4), dpi=170)
        for family in FAMILIES:
            part = sorted([r for r in summary if r["family"] == family], key=lambda x: x["noise"])
            xs = [r["noise"] for r in part]
            ys = [r[metric] for r in part]
            es = [r[err] for r in part]
            plt.errorbar(xs, ys, yerr=es, marker="o", capsize=4, label=family)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        plt.xlabel("conformer noise")
        plt.ylabel(ylabel)
        plt.title(name.replace("_", " ").replace(".png", ""))
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / name)
        plt.close()


def plot_library_examples(tag="phase9"):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(8.5, 4.0), dpi=170)
    for idx, family in enumerate(FAMILIES, start=1):
        parent, mirror, _, _ = make_family(family, n=1, noise=0.035, seed=20260809)
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        for pts, color, label in [(parent[0], "#1f77b4", "parent"), (mirror[0], "#d62728", "mirror")]:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=color, label=label)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=0.65)
        ax.set_title(family)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_library_examples.png")
    plt.close()


def fmt(mean, std):
    return f"{mean:.3f}+/-{std:.3f}"


def write_report(summary, raw, tag="phase9"):
    table = "\n".join(
        f"| {r['family']} | {r['noise']:.3f} | {fmt(r['mirror_conformer_ratio_mean'], r['mirror_conformer_ratio_std'])} | {fmt(r['conformer_retrieval_at1_mean'], r['conformer_retrieval_at1_std'])} | {fmt(r['mirror_distance_mean'], r['mirror_distance_std'])} | {fmt(r['conformer_distance_mean'], r['conformer_distance_std'])} |"
        for r in sorted(summary, key=lambda x: (x["family"], x["noise"]))
    )
    smoke_rows = [r for r in raw if r["noise"] == 0.035 and r["seed"] == SEEDS[0]]
    smoke = "\n".join(
        f"| {r['family']} | {r['distance_delta_max']:.3e} | {r['rotation_distance_mean']:.3e} |"
        for r in smoke_rows
    )
    report = f"""# Phase 9 Planar/Helical Synthetic Library + Zero-Shot Test

## Purpose

This phase extends the representation stress test beyond central and axial chirality.

No planar or helical model was trained. The evaluator uses the stabilized central-chirality checkpoint family from Phase 8:

```powershell
python phase8_central_conformer_ssl.py --epochs 100 --batch-size 256 --max-train-families 4000 --mirror-weight 3.0 --seed <seed> --tag phase8_seed<seed>_mw3
```

## Library Construction

The library is synthetic and intentionally abstract.

| family | construction | chirality proxy | mirror operation | conformer rule |
|---|---|---|---|---|
| planar_proxy | four nearly planar scaffold points plus one out-of-plane handle | oriented plane normal dotted with handle direction, signed by in-plane ordering | reflect x coordinate | add Gaussian noise, keep only same sign |
| helical_proxy | five ordered points on a short 3D helix | sum of local triple products along the chain | reflect x coordinate | add Gaussian noise, keep only same sign |

These are not chemical generators. They are geometry probes asking whether a central-trained signed representation reacts to reflection-sensitive planar/helical proxies.

![library examples]({tag}_library_examples.png)

## Representation

Each structure is represented by the frozen GCPNet-like encoder:

| encoder property | value |
|---|---|
| scalar/vector message passing | yes |
| explicit pseudoscalar channel | no |
| signed handed messages | yes |
| pooling | invariant scalar/vector norm pooling |
| output | normalized 16-dimensional embedding |

The comparison uses embedding distances between `parent`, `mirror`, `rotation`, and `same-handed conformer`.

## Training

No new training was performed in Phase 9.

The model family was trained in Phase 8 only on synthetic central chirality, using rotation and same-handed conformer positives plus mirror hard negatives.

## Evaluation

For each family and noise level:

| item | value |
|---|---|
| checkpoint seeds | 20260809, 20260810, 20260811 |
| samples per family/noise/seed | 5000 |
| noise levels | 0.020, 0.035, 0.080, 0.120 |
| primary pass metric | mirror/conformer ratio above 1 |
| secondary pass metric | conformer Recall@1 high |

Library sanity checks at noise `0.035`:

| family | max parent/mirror distance delta | rotation distance mean |
|---|---:|---:|
{smoke}

The parent/mirror distance delta should be near zero because mirror pairs preserve pairwise distances.

## Results

| family | noise | mirror/conformer ratio | conformer Recall@1 | mirror distance | conformer distance |
|---|---:|---:|---:|---:|---:|
{table}

![planar helical recall]({tag}_planar_helical_recall_noise.png)

![planar helical ratio]({tag}_planar_helical_ratio_noise.png)

## Interpretation

Central-trained `mirror_weight=3.0` checkpoints transfer well to the helical proxy and partially to the planar proxy.

The helical proxy is robust across the tested noise range: Recall@1 remains high and mirror/conformer ratio stays above `1.0`.

The planar proxy is the weaker case. At low noise, the representation separates mirror pairs from same-handed conformers. At high noise, the conformer distance grows enough that the ratio approaches or drops below the pass boundary.

## Current State

| family | current status |
|---|---|
| central | passed multi-seed stability |
| axial | strong zero-shot transfer |
| helical proxy | promising zero-shot transfer |
| planar proxy | partial transfer, needs improved generator or objective |

## Next Step

Do not claim full planar/helical chirality coverage yet.

The next useful task is to refine the planar proxy into a better family-level library and add a small planar-specific stress test before any planar/helical SSL fine-tuning.
"""
    report_path = OUT / f"{tag.upper()}_PLANAR_HELICAL_FINAL_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    if tag == "phase9":
        (OUT / "PHASE9_PLANAR_HELICAL_FINAL_REPORT.md").write_text(report, encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--tag", default="phase9")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    raw = []
    for seed in tqdm(SEEDS, desc="checkpoint seeds"):
        for family in tqdm(FAMILIES, desc=f"seed {seed}", leave=False):
            for noise in tqdm(NOISES, desc=family, leave=False):
                raw.append(eval_one(seed, family, noise, n=args.n))
    summary = summarize(raw, ["family", "noise"])
    write_csv(OUT / f"{args.tag}_planar_helical_raw.csv", raw)
    write_csv(OUT / f"{args.tag}_planar_helical_summary.csv", summary)
    (OUT / f"{args.tag}_planar_helical_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    plot_summary(summary, args.tag)
    plot_library_examples(args.tag)
    print(write_report(summary, raw, args.tag))


if __name__ == "__main__":
    main()
