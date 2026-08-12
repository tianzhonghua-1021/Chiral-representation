from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from phase1_central_mvp import invariant_representation, pairwise_distances, signed_volume


ROOT = Path(__file__).resolve().parent
PHASE1 = ROOT / "phase1_outputs"
OUT = ROOT / "phase2_baseline_outputs"


def load_data():
    coords = np.load(PHASE1 / "central_chirality_pilot.npz")["coords"]
    with (PHASE1 / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row"] = int(r["row"])
        r["handedness"] = int(r["handedness"])
    return rows, coords


def upper_dist(coords):
    d = pairwise_distances(coords)
    return d[np.triu_indices(len(coords), 1)]


def make_balanced_pairs(rows, coords, feature):
    xs, ys, splits, families = [], [], [], []
    for r in rows:
        if r["variant"] not in {"parent", "mirror"}:
            continue
        c = coords[r["row"]]
        if feature == "distance":
            x = upper_dist(c)
        elif feature == "signed_volume":
            x = np.array([signed_volume(c)])
        elif feature == "distance_plus_signed_volume":
            x = np.r_[upper_dist(c), signed_volume(c)]
        else:
            raise ValueError(feature)
        xs.append(x)
        ys.append(1 if r["handedness"] > 0 else 0)
        splits.append(r["split"])
        families.append(r["family_id"])
    return np.vstack(xs), np.array(ys), np.array(splits), np.array(families)


def standardize(train_x, x):
    mu = train_x.mean(axis=0)
    sig = train_x.std(axis=0)
    sig[sig == 0] = 1
    return (x - mu) / sig


def fit_logistic(x, y, steps=1200, lr=0.2):
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(steps):
        z = x @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        w -= lr * (x.T @ (p - y) / len(y))
        b -= lr * float(np.mean(p - y))
    return w, b


def evaluate(feature, rows, coords):
    x, y, splits, families = make_balanced_pairs(rows, coords, feature)
    train = splits == "train"
    test = splits == "test"
    x_train = standardize(x[train], x[train])
    x_test = standardize(x[train], x[test])
    w, b = fit_logistic(x_train, y[train])
    prob = 1 / (1 + np.exp(-np.clip(x_test @ w + b, -30, 30)))
    pred = (prob >= 0.5).astype(int)
    return {
        "feature": feature,
        "train_families": int(len(set(families[train]))),
        "test_families": int(len(set(families[test]))),
        "test_accuracy": float(np.mean(pred == y[test])),
        "mean_positive_probability": float(prob[y[test] == 1].mean()),
        "mean_negative_probability": float(prob[y[test] == 0].mean()),
        "weight_norm": float(np.linalg.norm(w)),
    }


def leakage(rows):
    by_family = {}
    for r in rows:
        by_family.setdefault(r["family_id"], set()).add(r["split"])
    return sum(len(v) != 1 for v in by_family.values())


def mirror_separation(rows, coords):
    parents = {r["family_id"]: r for r in rows if r["variant"] == "parent"}
    mirrors = {r["family_id"]: r for r in rows if r["variant"] == "mirror"}
    rot0 = {r["family_id"]: r for r in rows if r["variant"] == "rot_0"}
    mirror_d, same_d, cosines = [], [], []
    for fam, p in parents.items():
        z = invariant_representation(coords[p["row"]])
        zm = invariant_representation(coords[mirrors[fam]["row"]])
        zr = invariant_representation(coords[rot0[fam]["row"]])
        mirror_d.append(float(np.linalg.norm(z - zm)))
        same_d.append(float(np.linalg.norm(z - zr)))
        cosines.append(float(np.dot(z, zr)))
    return {
        "explicit_representation_mirror_distance_mean": float(np.mean(mirror_d)),
        "explicit_representation_same_rotation_distance_mean": float(np.mean(same_d)),
        "explicit_representation_mirror_separation_ratio": float(np.mean(mirror_d) / (np.mean(same_d) + 1e-12)),
        "explicit_representation_rotation_consistency_mean_cosine": float(np.mean(cosines)),
    }


def write_report(metrics):
    report = f"""# Phase 2 central baseline report

Scope: balanced parent/mirror central chirality only. No axial/planar/helical generation and no SSL training yet.

## Classifier baselines

| Feature set | Test accuracy | Meaning |
|---|---:|---|
| distance only | {metrics['distance_only']['test_accuracy']:.3f} | Pairwise distances are mirror-blind. Expected chance. |
| signed volume only | {metrics['signed_volume']['test_accuracy']:.3f} | Explicit handedness oracle. Expected perfect. |
| distance + signed volume | {metrics['distance_plus_signed_volume']['test_accuracy']:.3f} | Minimal parity-aware readout. Expected perfect. |

## Representation checks

| Check | Value |
|---|---:|
| family-level leakage | {metrics['family_level_leakage']} |
| explicit rotation consistency mean cosine | {metrics['separation']['explicit_representation_rotation_consistency_mean_cosine']:.12f} |
| mirror distance mean | {metrics['separation']['explicit_representation_mirror_distance_mean']:.6f} |
| same-rotation distance mean | {metrics['separation']['explicit_representation_same_rotation_distance_mean']:.6e} |
| mirror separation ratio | {metrics['separation']['explicit_representation_mirror_separation_ratio']:.3e} |

## Current status

The central synthetic benchmark is still clean. Distance-only features cannot classify mirror pairs, signed volume is a perfect oracle, and the explicit parity-aware representation is rotation-stable. The next real risk is learned SSL: proving a learned encoder can recover this behavior without being handed the signed-volume scalar directly.
"""
    (OUT / "PHASE2_BASELINE_REPORT.md").write_text(report, encoding="utf-8")


def main():
    rows, coords = load_data()
    OUT.mkdir(exist_ok=True)
    results = {
        "distance_only": evaluate("distance", rows, coords),
        "signed_volume": evaluate("signed_volume", rows, coords),
        "distance_plus_signed_volume": evaluate("distance_plus_signed_volume", rows, coords),
        "family_level_leakage": leakage(rows),
        "separation": mirror_separation(rows, coords),
    }
    (OUT / "baseline_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results)
    with zipfile.ZipFile(OUT / "Virtual_Chirality_Phase2_Baselines.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.iterdir()):
            if p.suffix != ".zip":
                zf.write(p, arcname=p.name)
    assert abs(results["distance_only"]["test_accuracy"] - 0.5) < 0.02, results
    assert results["signed_volume"]["test_accuracy"] > 0.99, results
    assert results["distance_plus_signed_volume"]["test_accuracy"] > 0.99, results
    assert results["family_level_leakage"] == 0, results
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
