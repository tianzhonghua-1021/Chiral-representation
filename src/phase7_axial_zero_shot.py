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
OUT = ROOT / "phase7_axial_zero_shot_outputs"
SEED = 20260809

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


def pairwise_distances(x):
    d = x[:, :, None, :] - x[:, None, :, :]
    return np.linalg.norm(d, axis=-1)


def make_axial(n=1000, noise=0.035):
    rng = np.random.default_rng(SEED)
    parent = []
    for _ in range(n):
        z = rng.uniform(0.8, 1.3)
        theta = rng.uniform(0.45, 1.25)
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
    parent = np.stack(parent).astype("float32")
    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([(x @ random_rotation(rng).T) for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(axial_score(conf)) != np.sign(axial_score(parent))
    conf[bad] = parent[bad]
    return parent, mirror, rot, conf


def embed(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_checkpoint(tag, ckpt):
    metrics_path = GCP / "outputs" / f"metrics_{tag}.json"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = TinyGCPNetLike(use_pseudoscalar=m["use_pseudoscalar"], use_handed=m.get("use_handed_messages", True))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(state)
    parent, mirror, rot, conf = make_axial()
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    rot_retrieval = np.mean(np.linalg.norm(zr - zp, axis=1) < np.linalg.norm(zr - zm, axis=1))
    conf_retrieval = np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))
    return {
        "tag": tag,
        "mirror_distance_mean": float(mirror_dist.mean()),
        "rotation_distance_mean": float(rot_dist.mean()),
        "conformer_distance_mean": float(conf_dist.mean()),
        "mirror_rotation_ratio": float(mirror_dist.mean() / (rot_dist.mean() + 1e-12)),
        "mirror_conformer_ratio": float(mirror_dist.mean() / (conf_dist.mean() + 1e-12)),
        "rotation_cosine_mean": float(np.mean(np.sum(zp * zr, axis=1))),
        "rot_retrieval_at1": float(rot_retrieval),
        "conformer_retrieval_at1": float(conf_retrieval),
    }, mirror_dist, rot_dist, conf_dist


def main():
    OUT.mkdir(exist_ok=True)
    parent, mirror, rot, conf = make_axial()
    np.savez_compressed(OUT / "axial_pilot_dataset.npz", parent=parent, mirror=mirror, rot=rot, conformer=conf)
    dist_delta = float(np.max(np.abs(pairwise_distances(parent) - pairwise_distances(mirror))))
    score = axial_score(parent)
    score_mirror = axial_score(mirror)
    score_conf = axial_score(conf)
    oracle_acc = float(np.mean(np.sign(score) == -np.sign(score_mirror)))
    conformer_sign_keep = float(np.mean(np.sign(score) == np.sign(score_conf)))

    checkpoints = {
        "pseudoscalar": GCP / "outputs" / "checkpoint_final_pseudoscalar.pt",
        "no_pseudoscalar": GCP / "outputs" / "checkpoint_final_no_pseudoscalar.pt",
        "no_handed": GCP / "outputs" / "checkpoint_final_no_handed.pt",
    }
    rows = []
    distances = {}
    for tag, ckpt in tqdm(checkpoints.items(), desc="axial zero-shot checkpoints"):
        row, md, rd, cd = eval_checkpoint(tag, ckpt)
        rows.append(row)
        distances[tag] = (md, rd, cd)

    metrics = {
        "families": len(parent),
        "max_parent_mirror_distance_delta": dist_delta,
        "axial_oracle_sign_flip_accuracy": oracle_acc,
        "conformer_sign_keep_accuracy": conformer_sign_keep,
        "models": rows,
    }
    (OUT / "axial_zero_shot_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (OUT / "axial_zero_shot_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(7.5, 4.2), dpi=160)
    x = np.arange(len(rows))
    plt.bar(x - 0.24, [r["mirror_distance_mean"] for r in rows], width=0.24, label="parent-mirror")
    plt.bar(x, [r["rotation_distance_mean"] for r in rows], width=0.24, label="parent-rot")
    plt.bar(x + 0.24, [r["conformer_distance_mean"] for r in rows], width=0.24, label="parent-conformer")
    plt.xticks(x, [r["tag"] for r in rows], rotation=15)
    plt.ylabel("embedding distance")
    plt.title("axial zero-shot distances")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "axial_zero_shot_distances.png")
    plt.close()

    plt.figure(figsize=(7.5, 4.2), dpi=160)
    plt.bar(x - 0.18, [r["rot_retrieval_at1"] for r in rows], width=0.36, label="rot query")
    plt.bar(x + 0.18, [r["conformer_retrieval_at1"] for r in rows], width=0.36, label="conformer query")
    plt.xticks(x, [r["tag"] for r in rows], rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Recall@1")
    plt.title("same-handed retrieval against mirror")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "axial_retrieval_at1.png")
    plt.close()

    report_rows = "\n".join(
        f"| {r['tag']} | {r['mirror_distance_mean']:.6f} | {r['rotation_distance_mean']:.3e} | {r['conformer_distance_mean']:.6f} | {r['mirror_rotation_ratio']:.3g} | {r['mirror_conformer_ratio']:.3g} | {r['rot_retrieval_at1']:.3f} | {r['conformer_retrieval_at1']:.3f} |"
        for r in rows
    )
    report = f"""# Phase 7 Axial Zero-Shot Pilot

## Design

This is a minimal abstract axial-chirality generator. It does not train a new model.

The central-chirality GCPNet-like checkpoints are frozen and evaluated directly on axial mirror pairs.

## Generator Checks

| Check | Value |
|---|---:|
| families | {len(parent)} |
| max parent/mirror distance delta | {dist_delta:.3e} |
| axial oracle sign-flip accuracy | {oracle_acc:.3f} |
| conformer sign-keep accuracy | {conformer_sign_keep:.3f} |

## Zero-Shot Results

| checkpoint | mirror distance | rotation distance | conformer distance | mirror/rotation ratio | mirror/conformer ratio | rot Recall@1 | conformer Recall@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{report_rows}

![axial zero-shot distances](axial_zero_shot_distances.png)

![axial retrieval](axial_retrieval_at1.png)

## Interpretation

If mirror distance is high while rotation distance is near zero, the central-trained representation transfers to this axial template.

If conformer distance is smaller than mirror distance, the model preserves same-handed neighborhood structure.

If `no_handed` stays near zero mirror distance, the axial result still depends on signed reflection-sensitive geometry.
"""
    (OUT / "PHASE7_AXIAL_ZERO_SHOT_REPORT.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE7_AXIAL_ZERO_SHOT_REPORT.md")


if __name__ == "__main__":
    main()
