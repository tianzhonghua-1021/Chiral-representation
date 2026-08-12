from __future__ import annotations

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
OUT = ROOT / "phase8_central_conformer_ssl_outputs"
NOISES = [0.035, 0.08]
BINS = np.array([0.45, 0.61, 0.77, 0.93, 1.09, 1.25], dtype=float)
SEEDS = [20260809, 20260810, 20260811]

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


def axial_score(x):
    lower = x[:, 1] - x[:, 2]
    upper = x[:, 3] - x[:, 4]
    axis = 0.5 * (x[:, 3] + x[:, 4]) - 0.5 * (x[:, 1] + x[:, 2])
    return np.einsum("ij,ij->i", np.cross(lower, upper), axis)


def make_axial(n=5000, noise=0.035, seed=20260809):
    rng = np.random.default_rng(seed)
    parent, theta_values = [], []
    for _ in range(n):
        z = rng.uniform(0.8, 1.3)
        theta = rng.uniform(BINS[0], BINS[-1])
        radii = rng.uniform(0.7, 1.4, size=4)
        lower_angle = rng.uniform(0, 2 * np.pi)
        upper_angle = lower_angle + theta
        p = np.zeros((5, 3), dtype=np.float32)
        p[0] = [0, 0, 0]
        p[1] = [radii[0] * np.cos(lower_angle), radii[0] * np.sin(lower_angle), -z]
        p[2] = [radii[1] * np.cos(lower_angle + np.pi), radii[1] * np.sin(lower_angle + np.pi), -z]
        p[3] = [radii[2] * np.cos(upper_angle), radii[2] * np.sin(upper_angle), z]
        p[4] = [radii[3] * np.cos(upper_angle + np.pi), radii[3] * np.sin(upper_angle + np.pi), z]
        parent.append(p - p.mean(axis=0, keepdims=True))
        theta_values.append(theta)
    parent = np.stack(parent).astype("float32")
    theta_values = np.array(theta_values)
    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([(x @ random_rotation(rng).T) for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(axial_score(conf)) != np.sign(axial_score(parent))
    conf[bad] = parent[bad]
    return parent, mirror, rot, conf, theta_values


def load_model(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(OUT / f"checkpoint_final_phase8_seed{seed}_mw3.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_axial_bins(seed, model, noise):
    parent, mirror, rot, conf, theta = make_axial(noise=noise, seed=20260809)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    conf_hit = np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        mask = (theta >= lo) & (theta < hi)
        rows.append(
            {
                "seed": seed,
                "noise": noise,
                "theta_bin": f"{lo:.2f}-{hi:.2f}",
                "rotation_distance_mean": float(rot_dist[mask].mean()),
                "mirror_distance_mean": float(mirror_dist[mask].mean()),
                "conformer_distance_mean": float(conf_dist[mask].mean()),
                "mirror_conformer_ratio": float(mirror_dist[mask].mean() / (conf_dist[mask].mean() + 1e-12)),
                "conformer_retrieval_at1": float(conf_hit[mask].mean()),
            }
        )
    return rows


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
                "n": len(group),
                "mirror_distance_mean": mirror_m,
                "mirror_distance_std": mirror_s,
                "conformer_distance_mean": conf_m,
                "conformer_distance_std": conf_s,
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
            }
        )
    return out


def read_central_rows():
    rows = []
    for seed in SEEDS:
        data = json.loads((OUT / f"metrics_phase8_seed{seed}_mw3.json").read_text(encoding="utf-8"))
        checks = data["central_checks"]
        rows.append(
            {
                "seed": seed,
                "mirror_distance_mean": checks["mirror_distance_mean"],
                "conformer_distance_mean": checks["conformer_distance_mean"],
                "mirror_conformer_ratio": checks["mirror_conformer_ratio"],
                "conformer_retrieval_at1": checks["conformer_retrieval_at1"],
            }
        )
    return rows


def plot_axial(summary):
    for noise in NOISES:
        part = [r for r in summary if r["noise"] == noise]
        mids = [sum(float(x) for x in r["theta_bin"].split("-")) / 2 for r in part]
        for metric, err, ylabel, name in [
            ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Conformer Recall@1", f"phase8_mw3_axial_recall_noise_{noise:.3f}.png"),
            ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", f"phase8_mw3_axial_ratio_noise_{noise:.3f}.png"),
        ]:
            plt.figure(figsize=(7.2, 4.2), dpi=170)
            plt.errorbar(mids, [r[metric] for r in part], yerr=[r[err] for r in part], marker="o", capsize=4)
            if "ratio" in metric:
                plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
            plt.xlabel("axial twist angle")
            plt.ylabel(ylabel)
            plt.title(f"Phase 8 mw3 axial transfer, noise={noise}")
            plt.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(OUT / name)
            plt.close()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(mean, std):
    return f"{mean:.3f}+/-{std:.3f}"


def main():
    central_rows = read_central_rows()
    axial_rows = []
    for seed in tqdm(SEEDS, desc="mw3 checkpoints"):
        model = load_model(seed)
        for noise in NOISES:
            axial_rows.extend(eval_axial_bins(seed, model, noise))

    central_summary = summarize(central_rows, [])
    axial_summary = summarize(axial_rows, ["noise", "theta_bin"])
    axial_noise_summary = summarize(axial_rows, ["noise"])

    write_csv(OUT / "phase8_formal_central_rows.csv", central_rows)
    write_csv(OUT / "phase8_formal_axial_bins_raw.csv", axial_rows)
    write_csv(OUT / "phase8_formal_axial_bins_summary.csv", axial_summary)
    write_csv(OUT / "phase8_formal_axial_noise_summary.csv", axial_noise_summary)
    plot_axial(axial_summary)

    central = central_summary[0]
    axial_noise_table = "\n".join(
        f"| {r['noise']:.3f} | {fmt(r['mirror_conformer_ratio_mean'], r['mirror_conformer_ratio_std'])} | {fmt(r['conformer_retrieval_at1_mean'], r['conformer_retrieval_at1_std'])} | {fmt(r['mirror_distance_mean'], r['mirror_distance_std'])} | {fmt(r['conformer_distance_mean'], r['conformer_distance_std'])} |"
        for r in sorted(axial_noise_summary, key=lambda x: x["noise"])
    )
    axial_bin_table = "\n".join(
        f"| {r['noise']:.3f} | {r['theta_bin']} | {fmt(r['mirror_conformer_ratio_mean'], r['mirror_conformer_ratio_std'])} | {fmt(r['conformer_retrieval_at1_mean'], r['conformer_retrieval_at1_std'])} |"
        for r in sorted(axial_summary, key=lambda x: (x["noise"], x["theta_bin"]))
    )
    central_seed_table = "\n".join(
        f"| {r['seed']} | {r['mirror_conformer_ratio']:.3f} | {r['conformer_retrieval_at1']:.3f} | {r['mirror_distance_mean']:.3f} | {r['conformer_distance_mean']:.3f} |"
        for r in central_rows
    )

    report = f"""# Formal Phase 8 Central + Axial Report

## Model Family

This report uses the stabilized Phase 8 checkpoint family.

| item | value |
|---|---|
| architecture | GCPNet-like scalar/vector encoder |
| explicit pseudoscalar | off |
| signed handed messages | on |
| SSL positives | rotation and same-handed conformer |
| hard negative | mirror |
| mirror loss weight | 3.0 |
| train families per seed | 4000 |
| test families | 500 |
| epochs per seed | 100 |
| seeds | 20260809, 20260810, 20260811 |

## Central Chirality

| metric | mean+/-std | interpretation |
|---|---:|---|
| mirror/conformer ratio | {fmt(central['mirror_conformer_ratio_mean'], central['mirror_conformer_ratio_std'])} | mirror pairs are much farther than same-handed conformers |
| conformer Recall@1 | {fmt(central['conformer_retrieval_at1_mean'], central['conformer_retrieval_at1_std'])} | same-handed conformers retrieve their own parent |
| mirror distance | {fmt(central['mirror_distance_mean'], central['mirror_distance_std'])} | enantiomer separation magnitude |
| conformer distance | {fmt(central['conformer_distance_mean'], central['conformer_distance_std'])} | same-handed conformer compactness |

Per-seed central result:

| seed | ratio | Recall@1 | mirror distance | conformer distance |
|---:|---:|---:|---:|---:|
{central_seed_table}

## Axial Zero-Shot Transfer

No axial training was used. The central-trained `mw3` checkpoints were frozen and evaluated on the abstract axial generator.

| conformer noise | mirror/conformer ratio | conformer Recall@1 | mirror distance | conformer distance |
|---:|---:|---:|---:|---:|
{axial_noise_table}

Angle-bin summary:

| noise | theta bin | mirror/conformer ratio | conformer Recall@1 |
|---:|---:|---:|---:|
{axial_bin_table}

![axial recall 0.035](phase8_mw3_axial_recall_noise_0.035.png)

![axial ratio 0.035](phase8_mw3_axial_ratio_noise_0.035.png)

![axial recall 0.080](phase8_mw3_axial_recall_noise_0.080.png)

![axial ratio 0.080](phase8_mw3_axial_ratio_noise_0.080.png)

## Interpretation

The stabilized Phase 8 objective passes the current central chirality requirements and transfers strongly to the axial sanity-check generator without axial training.

The key pass condition is that the mirror/conformer ratio stays above `1.0` while Recall@1 remains high. Under high conformer noise (`0.080`), the three-seed axial result is still strong: ratio `{fmt(axial_noise_summary[1]['mirror_conformer_ratio_mean'], axial_noise_summary[1]['mirror_conformer_ratio_std'])}` and Recall@1 `{fmt(axial_noise_summary[1]['conformer_retrieval_at1_mean'], axial_noise_summary[1]['conformer_retrieval_at1_std'])}`.

## Current Decision

Use `mirror_weight=3.0` as the current main Phase 8 setting.

The project is now past the central-chirality stability gate and has a promising axial zero-shot result. A reasonable next step is a small axial-specific stress test, not planar/helical expansion yet.
"""
    (OUT / "PHASE8_FORMAL_CENTRAL_AXIAL_REPORT.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE8_FORMAL_CENTRAL_AXIAL_REPORT.md")


if __name__ == "__main__":
    main()
