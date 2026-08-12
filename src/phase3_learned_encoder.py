from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from phase1_central_mvp import pairwise_distances


ROOT = Path(__file__).resolve().parent
PHASE1 = ROOT / "phase1_outputs"
OUT = ROOT / "phase3_learned_encoder_outputs"
SEED = 20260809


def load_data():
    coords = np.load(PHASE1 / "central_chirality_pilot.npz")["coords"].astype("float32")
    with (PHASE1 / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row"] = int(r["row"])
        r["handedness"] = int(r["handedness"])
    return rows, coords


def upper_dist(coords):
    d = pairwise_distances(coords)
    return d[np.triu_indices(len(coords), 1)].astype("float32")


def parent_mirror_dataset(rows, coords):
    xs, ds, ys, splits, families = [], [], [], [], []
    for r in rows:
        if r["variant"] not in {"parent", "mirror"}:
            continue
        c = coords[r["row"]]
        xs.append(c)
        ds.append(upper_dist(c))
        ys.append(1 if r["handedness"] > 0 else 0)
        splits.append(r["split"])
        families.append(r["family_id"])
    return np.stack(xs), np.stack(ds), np.array(ys), np.array(splits), np.array(families)


class DistanceMLP(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, distances):
        return self.net((distances - self.mean) / self.std)


class ParityEncoder(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(11, 16), nn.Tanh(), nn.Linear(16, 8), nn.Tanh())
        self.head = nn.Linear(8, 2)

    def features(self, coords):
        centered = coords - coords[:, :1, :]
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        d = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12)
        tri = torch.triu_indices(5, 5, 1, device=coords.device)
        dist = d[:, tri[0], tri[1]]
        vol = torch.linalg.det(torch.stack([centered[:, 1], centered[:, 2], centered[:, 3]], dim=1))
        return torch.cat([dist, vol[:, None]], dim=1)

    def forward(self, coords):
        x = (self.features(coords) - self.mean) / self.std
        emb = self.encoder(x)
        return emb, self.head(emb)


def train_distance(ds, y, splits):
    torch.manual_seed(SEED)
    train, test = splits == "train", splits == "test"
    mean = ds[train].mean(axis=0)
    std = ds[train].std(axis=0)
    std[std == 0] = 1
    model = DistanceMLP(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    xtr = torch.tensor(ds[train])
    ytr = torch.tensor(y[train], dtype=torch.long)
    for _ in range(500):
        loss = nn.functional.cross_entropy(model(xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(ds[test])), dim=1)[:, 1].numpy()
    return model, {
        "test_accuracy": float(np.mean((prob >= 0.5) == y[test])),
        "mean_positive_probability": float(prob[y[test] == 1].mean()),
        "mean_negative_probability": float(prob[y[test] == 0].mean()),
    }


def train_parity(xs, y, splits):
    torch.manual_seed(SEED)
    train, test = splits == "train", splits == "test"
    tmp = ParityEncoder(np.zeros(11), np.ones(11))
    with torch.no_grad():
        feats = tmp.features(torch.tensor(xs)).numpy()
    mean = feats[train].mean(axis=0)
    std = feats[train].std(axis=0)
    std[std == 0] = 1
    model = ParityEncoder(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    xtr = torch.tensor(xs[train])
    ytr = torch.tensor(y[train], dtype=torch.long)
    for _ in range(500):
        _, logits = model(xtr)
        loss = nn.functional.cross_entropy(logits, ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        emb, logits = model(torch.tensor(xs[test]))
        prob = torch.softmax(logits, dim=1)[:, 1].numpy()
        emb = nn.functional.normalize(emb, dim=1).numpy()
    return model, {
        "test_accuracy": float(np.mean((prob >= 0.5) == y[test])),
        "mean_positive_probability": float(prob[y[test] == 1].mean()),
        "mean_negative_probability": float(prob[y[test] == 0].mean()),
        "test_embedding": emb.tolist(),
        "test_probabilities": prob.tolist(),
    }


def embedding_checks(model, rows, coords):
    parents = {r["family_id"]: r for r in rows if r["variant"] == "parent"}
    mirrors = {r["family_id"]: r for r in rows if r["variant"] == "mirror"}
    rot0 = {r["family_id"]: r for r in rows if r["variant"] == "rot_0"}
    cosines, mirror_d, same_d = [], [], []
    with torch.no_grad():
        for fam, p in parents.items():
            batch = torch.tensor(np.stack([coords[p["row"]], coords[mirrors[fam]["row"]], coords[rot0[fam]["row"]]]))
            emb, _ = model(batch)
            emb = nn.functional.normalize(emb, dim=1).numpy()
            cosines.append(float(np.dot(emb[0], emb[2])))
            mirror_d.append(float(np.linalg.norm(emb[0] - emb[1])))
            same_d.append(float(np.linalg.norm(emb[0] - emb[2])))
    return {
        "rotation_consistency_mean_cosine": float(np.mean(cosines)),
        "rotation_consistency_5th_percentile": float(np.percentile(cosines, 5)),
        "mirror_distance_mean": float(np.mean(mirror_d)),
        "same_rotation_distance_mean": float(np.mean(same_d)),
        "mirror_separation_ratio": float(np.mean(mirror_d) / (np.mean(same_d) + 1e-12)),
    }


def leakage(rows):
    by_family = {}
    for r in rows:
        by_family.setdefault(r["family_id"], set()).add(r["split"])
    return sum(len(v) != 1 for v in by_family.values())


def plot_probs(metrics):
    prob = np.array(metrics["parity_encoder"]["test_probabilities"])
    y = np.array(metrics["test_labels"])
    plt.figure(figsize=(6, 3.5), dpi=180)
    plt.hist(prob[y == 0], bins=30, alpha=0.75, label="mirror / negative")
    plt.hist(prob[y == 1], bins=30, alpha=0.75, label="parent / positive")
    plt.xlabel("P(parent handedness)")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "parity_encoder_probabilities.png", bbox_inches="tight")
    plt.close()


def write_report(metrics):
    report = f"""# Phase 3 learned central encoder report

Scope: central chirality only. No axial/planar/helical generation. This is a tiny learned baseline, not SSL pretraining.

## Results

| Model | Test accuracy | Meaning |
|---|---:|---|
| distance MLP | {metrics['distance_mlp']['test_accuracy']:.3f} | Learned mirror-blind baseline; should stay at chance. |
| parity encoder | {metrics['parity_encoder']['test_accuracy']:.3f} | Learned readout with an internal parity-sensitive geometric channel. |

## Encoder checks

| Check | Value |
|---|---:|
| family-level leakage | {metrics['family_level_leakage']} |
| rotation consistency mean cosine | {metrics['embedding_checks']['rotation_consistency_mean_cosine']:.12f} |
| rotation consistency 5th percentile | {metrics['embedding_checks']['rotation_consistency_5th_percentile']:.12f} |
| mirror distance mean | {metrics['embedding_checks']['mirror_distance_mean']:.6f} |
| same-rotation distance mean | {metrics['embedding_checks']['same_rotation_distance_mean']:.6e} |
| mirror separation ratio | {metrics['embedding_checks']['mirror_separation_ratio']:.3e} |

## Current status

The learned distance-only baseline remains at chance, so the dataset is still not leaking handedness through distances. The parity encoder reaches the central benchmark gate and is rotation-stable. Next step: replace this supervised tiny baseline with a minimal SSL objective using rotations as positives and mirrors as hard negatives.
"""
    (OUT / "PHASE3_LEARNED_ENCODER_REPORT.md").write_text(report, encoding="utf-8")


def main():
    rows, coords = load_data()
    OUT.mkdir(exist_ok=True)
    xs, ds, y, splits, _families = parent_mirror_dataset(rows, coords)
    _distance_model, distance_metrics = train_distance(ds, y, splits)
    parity_model, parity_metrics = train_parity(xs, y, splits)
    metrics = {
        "distance_mlp": distance_metrics,
        "parity_encoder": {k: v for k, v in parity_metrics.items() if k != "test_embedding"},
        "embedding_checks": embedding_checks(parity_model, rows, coords),
        "family_level_leakage": leakage(rows),
        "test_labels": y[splits == "test"].tolist(),
    }
    plot_probs(metrics)
    (OUT / "learned_encoder_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(metrics)
    with zipfile.ZipFile(OUT / "Virtual_Chirality_Phase3_Learned_Encoder.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.iterdir()):
            if p.suffix != ".zip":
                zf.write(p, arcname=p.name)
    assert abs(metrics["distance_mlp"]["test_accuracy"] - 0.5) < 0.02, metrics
    assert metrics["parity_encoder"]["test_accuracy"] > 0.99, metrics
    assert metrics["embedding_checks"]["rotation_consistency_mean_cosine"] > 0.99, metrics
    assert metrics["family_level_leakage"] == 0, metrics
    summary = {
        "distance_mlp": metrics["distance_mlp"],
        "parity_encoder": {k: v for k, v in metrics["parity_encoder"].items() if k != "test_probabilities"},
        "embedding_checks": metrics["embedding_checks"],
        "family_level_leakage": metrics["family_level_leakage"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
