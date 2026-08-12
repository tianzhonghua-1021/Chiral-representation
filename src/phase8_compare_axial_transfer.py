from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE8 = ROOT / "phase8_central_conformer_ssl_outputs"
OUT = PHASE8
NOISES = [0.035, 0.08]
BINS = np.array([0.45, 0.61, 0.77, 0.93, 1.09, 1.25], dtype=float)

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


def load_old():
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(GCP / "outputs" / "checkpoint_final_no_pseudoscalar.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_new():
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE8 / "checkpoint_final_central_conformer_no_pseudoscalar.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_model(label, model, noise):
    parent, mirror, rot, conf, theta = make_axial(noise=noise)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    conf_hit = np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        mask = (theta >= lo) & (theta < hi)
        rows.append(
            {
                "model": label,
                "noise": noise,
                "theta_min": float(lo),
                "theta_max": float(hi),
                "mirror_distance_mean": float(mirror_dist[mask].mean()),
                "conformer_distance_mean": float(conf_dist[mask].mean()),
                "mirror_conformer_ratio": float(mirror_dist[mask].mean() / (conf_dist[mask].mean() + 1e-12)),
                "conformer_retrieval_at1": float(conf_hit[mask].mean()),
            }
        )
    return rows


def plot(rows):
    for noise in NOISES:
        for metric, ylabel, name in [
            ("conformer_retrieval_at1", "conformer Recall@1", f"phase8_axial_retrieval_noise_{noise:.3f}.png"),
            ("mirror_conformer_ratio", "mirror/conformer ratio", f"phase8_axial_margin_noise_{noise:.3f}.png"),
        ]:
            plt.figure(figsize=(7.4, 4.4), dpi=160)
            for label in ["old_no_pseudoscalar", "central_conformer_ssl"]:
                part = [r for r in rows if r["model"] == label and r["noise"] == noise]
                mids = [(r["theta_min"] + r["theta_max"]) / 2 for r in part]
                plt.plot(mids, [r[metric] for r in part], marker="o", label=label)
            if metric == "mirror_conformer_ratio":
                plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
            plt.xlabel("axial twist angle")
            plt.ylabel(ylabel)
            plt.title(f"{metric}, noise={noise}")
            plt.grid(alpha=0.25)
            plt.legend()
            plt.tight_layout()
            plt.savefig(OUT / name)
            plt.close()


def main():
    models = {"old_no_pseudoscalar": load_old(), "central_conformer_ssl": load_new()}
    rows = []
    for label, model in tqdm(models.items(), desc="models"):
        for noise in NOISES:
            rows.extend(eval_model(label, model, noise))
    with (OUT / "phase8_axial_transfer_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "phase8_axial_transfer_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot(rows)

    table = "\n".join(
        f"| {r['model']} | {r['noise']:.3f} | {r['theta_min']:.2f}-{r['theta_max']:.2f} | {r['mirror_conformer_ratio']:.3f} | {r['conformer_retrieval_at1']:.3f} |"
        for r in rows
    )
    report = f"""# Phase 8 Axial Transfer Comparison

## Design

Compare the old central checkpoint against the new central-conformer SSL checkpoint.

Both use `no_pseudoscalar` architecture with signed handed messages.

## Results

| model | noise | theta bin | mirror/conformer ratio | conformer Recall@1 |
|---|---:|---:|---:|---:|
{table}

![retrieval 0.035](phase8_axial_retrieval_noise_0.035.png)

![margin 0.035](phase8_axial_margin_noise_0.035.png)

![retrieval 0.080](phase8_axial_retrieval_noise_0.080.png)

![margin 0.080](phase8_axial_margin_noise_0.080.png)

## Interpretation

If the new checkpoint stays above the old one across bins, Option C improved same-handed robustness without axial training.
"""
    (OUT / "PHASE8_AXIAL_TRANSFER_COMPARISON.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE8_AXIAL_TRANSFER_COMPARISON.md")


if __name__ == "__main__":
    main()
