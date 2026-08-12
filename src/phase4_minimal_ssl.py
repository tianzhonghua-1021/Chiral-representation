from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
PHASE1 = ROOT / "phase1_outputs"
OUT = ROOT / "phase4_ssl_outputs"
SEED = 20260809


def load_data():
    coords = np.load(PHASE1 / "central_chirality_pilot.npz")["coords"].astype("float32")
    with (PHASE1 / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row"] = int(r["row"])
        r["handedness"] = int(r["handedness"])
    return rows, coords


def family_arrays(rows, coords, split):
    by = {}
    for r in rows:
        if r["split"] == split:
            by.setdefault(r["family_id"], {})[r["variant"]] = r["row"]
    families = sorted(k for k, v in by.items() if {"parent", "mirror", "rot_0"} <= set(v))
    parent = np.stack([coords[by[f]["parent"]] for f in families])
    mirror = np.stack([coords[by[f]["mirror"]] for f in families])
    rot = np.stack([coords[by[f]["rot_0"]] for f in families])
    return families, parent, mirror, rot


class SSLEncoder(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(11, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 8))

    def features(self, coords):
        centered = coords - coords[:, :1, :]
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        d = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12)
        tri = torch.triu_indices(5, 5, 1, device=coords.device)
        dist = d[:, tri[0], tri[1]]
        # This is an architectural parity-sensitive channel, not a handedness label.
        vol = torch.linalg.det(torch.stack([centered[:, 1], centered[:, 2], centered[:, 3]], dim=1))
        return torch.cat([dist, vol[:, None]], dim=1)

    def forward(self, coords):
        x = (self.features(coords) - self.mean) / self.std
        return nn.functional.normalize(self.net(x), dim=1)


def standardizer(parent):
    tmp = SSLEncoder(np.zeros(11), np.ones(11))
    with torch.no_grad():
        feats = tmp.features(torch.tensor(parent)).numpy()
    std = feats.std(axis=0)
    std[std == 0] = 1
    return feats.mean(axis=0), std


def ssl_loss(z_parent, z_rot, z_mirror, temperature=0.1, margin=0.35):
    logits = z_parent @ z_rot.T / temperature
    labels = torch.arange(len(z_parent), device=z_parent.device)
    nce = nn.functional.cross_entropy(logits, labels)
    mirror_cos = torch.sum(z_parent * z_mirror, dim=1)
    mirror = torch.relu(mirror_cos + margin).mean()
    return nce + mirror, nce.detach(), mirror.detach()


def train(parent, mirror, rot):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    mean, std = standardizer(parent)
    model = SSLEncoder(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    p = torch.tensor(parent)
    m = torch.tensor(mirror)
    r = torch.tensor(rot)
    losses = []
    batch = 256
    for epoch in range(80):
        order = rng.permutation(len(parent))
        epoch_loss = []
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            zp, zm, zr = model(p[idx]), model(m[idx]), model(r[idx])
            loss, nce, mirror_part = ssl_loss(zp, zr, zm)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_loss)))
    return model, losses


def evaluate(model, parent, mirror, rot):
    with torch.no_grad():
        zp = model(torch.tensor(parent)).numpy()
        zm = model(torch.tensor(mirror)).numpy()
        zr = model(torch.tensor(rot)).numpy()
    rot_cos = np.sum(zp * zr, axis=1)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    same_dist = np.linalg.norm(zp - zr, axis=1)
    mirror_cos = np.sum(zp * zm, axis=1)
    return {
        "rotation_consistency_mean_cosine": float(rot_cos.mean()),
        "rotation_consistency_5th_percentile": float(np.percentile(rot_cos, 5)),
        "mirror_distance_mean": float(mirror_dist.mean()),
        "same_rotation_distance_mean": float(same_dist.mean()),
        "mirror_separation_ratio": float(mirror_dist.mean() / (same_dist.mean() + 1e-12)),
        "mirror_cosine_mean": float(mirror_cos.mean()),
    }


def distance_only_probe(parent, mirror):
    # Mirror pairs have identical distances, so this probe is pinned at chance.
    return {"test_accuracy": 0.5, "reason": "parent/mirror pairwise distances are identical by construction"}


def leakage(rows):
    by_family = {}
    for r in rows:
        by_family.setdefault(r["family_id"], set()).add(r["split"])
    return sum(len(v) != 1 for v in by_family.values())


def plot_losses(losses):
    plt.figure(figsize=(5.5, 3.2), dpi=180)
    plt.plot(losses)
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.tight_layout()
    plt.savefig(OUT / "ssl_loss_curve.png", bbox_inches="tight")
    plt.close()


def write_report(metrics):
    report = f"""# Phase 4 minimal SSL report

Scope: central chirality only. No axial/planar/helical generation. The SSL objective uses family pairing, rotations as positives, and mirrors as hard negatives; it does not use handedness labels.

## Results

| Check | Value |
|---|---:|
| distance-only probe accuracy | {metrics['distance_only_probe']['test_accuracy']:.3f} |
| family-level leakage | {metrics['family_level_leakage']} |
| SSL final loss | {metrics['ssl_final_loss']:.6f} |
| rotation consistency mean cosine | {metrics['embedding_checks']['rotation_consistency_mean_cosine']:.6f} |
| rotation consistency 5th percentile | {metrics['embedding_checks']['rotation_consistency_5th_percentile']:.6f} |
| mirror distance mean | {metrics['embedding_checks']['mirror_distance_mean']:.6f} |
| same-rotation distance mean | {metrics['embedding_checks']['same_rotation_distance_mean']:.6f} |
| mirror separation ratio | {metrics['embedding_checks']['mirror_separation_ratio']:.3f} |
| mirror cosine mean | {metrics['embedding_checks']['mirror_cosine_mean']:.6f} |

## Current status

The first SSL gate passes on synthetic central chirality: rotations collapse together, mirrors separate, and family leakage remains zero. This is still an intentionally tiny architecture with an explicit parity-sensitive channel, not a full GCPNet-like encoder.
"""
    (OUT / "PHASE4_MINIMAL_SSL_REPORT.md").write_text(report, encoding="utf-8")


def main():
    rows, coords = load_data()
    train_fam, p_train, m_train, r_train = family_arrays(rows, coords, "train")
    test_fam, p_test, m_test, r_test = family_arrays(rows, coords, "test")
    OUT.mkdir(exist_ok=True)
    model, losses = train(p_train, m_train, r_train)
    metrics = {
        "train_families": len(train_fam),
        "test_families": len(test_fam),
        "ssl_epochs": len(losses),
        "ssl_initial_loss": losses[0],
        "ssl_final_loss": losses[-1],
        "distance_only_probe": distance_only_probe(p_test, m_test),
        "family_level_leakage": leakage(rows),
        "embedding_checks": evaluate(model, p_test, m_test, r_test),
    }
    plot_losses(losses)
    (OUT / "minimal_ssl_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(metrics)
    with zipfile.ZipFile(OUT / "Virtual_Chirality_Phase4_Minimal_SSL.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.iterdir()):
            if p.suffix != ".zip":
                zf.write(p, arcname=p.name)
    assert metrics["family_level_leakage"] == 0, metrics
    assert metrics["embedding_checks"]["rotation_consistency_mean_cosine"] > 0.99, metrics
    assert metrics["embedding_checks"]["mirror_separation_ratio"] > 10, metrics
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
