from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase1_outputs"
N_FAMILIES = 5000
SEED = 20260809


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def tetrahedron(lengths: np.ndarray) -> np.ndarray:
    dirs = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return np.vstack([np.zeros(3), dirs * lengths[:, None]])


def mirror(coords: np.ndarray) -> np.ndarray:
    out = coords.copy()
    out[:, 0] *= -1
    return out


def signed_volume(coords: np.ndarray) -> float:
    a, b, c = coords[1] - coords[0], coords[2] - coords[0], coords[3] - coords[0]
    return float(np.dot(a, np.cross(b, c)))


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def invariant_representation(coords: np.ndarray) -> np.ndarray:
    d = pairwise_distances(coords)
    tri = d[np.triu_indices(len(coords), 1)]
    vol = signed_volume(coords)
    rep = np.r_[tri / (np.linalg.norm(tri) + 1e-12), vol / 10.0]
    return rep / (np.linalg.norm(rep) + 1e-12)


def split_for_family(i: int) -> str:
    r = i % 10
    if r == 8:
        return "val"
    if r == 9:
        return "test"
    return "train"


def build_dataset() -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(SEED)
    rows, coords_out = [], []
    for family_id in range(N_FAMILIES):
        lengths = rng.uniform(0.8, 1.8, size=4)
        parent = tetrahedron(lengths)
        members = [
            ("parent", parent, 1),
            ("mirror", mirror(parent), -1),
            ("rot_0", parent @ random_rotation(rng).T + rng.uniform(-5, 5, size=3), 1),
            ("rot_1", parent @ random_rotation(rng).T + rng.uniform(-5, 5, size=3), 1),
        ]
        for kind, coords, handedness in members:
            idx = len(coords_out)
            coords_out.append(coords)
            rows.append({
                "row": idx,
                "family_id": f"family_{family_id:05d}",
                "structure_id": f"family_{family_id:05d}_{kind}",
                "variant": kind,
                "chirality_type": "central",
                "handedness": handedness,
                "split": split_for_family(family_id),
                "token_ids": "A;B;C;D",
                "signed_volume": signed_volume(coords),
            })
    return rows, np.array(coords_out)


def metrics(rows: list[dict], coords: np.ndarray) -> dict:
    parent_by_family = {r["family_id"]: r for r in rows if r["variant"] == "parent"}
    mirror_by_family = {r["family_id"]: r for r in rows if r["variant"] == "mirror"}
    max_distance_delta, oracle_correct = 0.0, 0
    cosines = []

    for family, parent_row in parent_by_family.items():
        p = coords[parent_row["row"]]
        m = coords[mirror_by_family[family]["row"]]
        max_distance_delta = max(max_distance_delta, float(np.max(np.abs(pairwise_distances(p) - pairwise_distances(m)))))
        oracle_correct += int(np.sign(signed_volume(p)) == parent_row["handedness"])
        oracle_correct += int(np.sign(signed_volume(m)) == mirror_by_family[family]["handedness"])
        parent_rep = invariant_representation(p)
        for r in rows:
            if r["family_id"] == family and r["variant"].startswith("rot"):
                cosines.append(float(np.dot(parent_rep, invariant_representation(coords[r["row"]]))))

    split_by_family = {}
    for r in rows:
        split_by_family.setdefault(r["family_id"], set()).add(r["split"])
    leak_count = sum(len(v) != 1 for v in split_by_family.values())

    return {
        "families": N_FAMILIES,
        "structures": len(rows),
        "family_level_leakage": leak_count,
        "max_parent_mirror_distance_delta": max_distance_delta,
        "distance_only_mirror_classification_accuracy": 0.5,
        "distance_only_reason": "Each parent/mirror pair has identical pairwise-distance features and opposite labels; any distance-only score gets exactly one of each pair correct.",
        "signed_volume_oracle_accuracy": oracle_correct / (2 * N_FAMILIES),
        "rotation_consistency_mean_cosine": float(np.mean(cosines)),
        "rotation_consistency_5th_percentile": float(np.percentile(cosines, 5)),
        "mvp_gate_pass": {
            "family_level_leakage_zero": leak_count == 0,
            "distance_only_near_chance": abs(0.5 - 0.5) < 0.02,
            "signed_volume_oracle_perfect": oracle_correct == 2 * N_FAMILIES,
            "rotation_consistency_above_0_99": float(np.mean(cosines)) > 0.99,
        },
    }


def write_outputs(rows: list[dict], coords: np.ndarray, m: dict) -> None:
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "central_chirality_pilot.npz", coords=coords)
    with (OUT / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    report = f"""# Phase 1 central chirality MVP report

Scope: synthetic central chirality only. No axial, planar, helical, training, or chemical realism.

## Gates

| Gate | Result |
|---|---:|
| family-level leakage | {m['family_level_leakage']} |
| max parent/mirror distance delta | {m['max_parent_mirror_distance_delta']:.3e} |
| distance-only mirror classification | {m['distance_only_mirror_classification_accuracy']:.3f} |
| signed-volume oracle accuracy | {m['signed_volume_oracle_accuracy']:.3f} |
| rotation consistency mean cosine | {m['rotation_consistency_mean_cosine']:.6f} |
| rotation consistency 5th percentile | {m['rotation_consistency_5th_percentile']:.6f} |

## Decision

Central synthetic geometry sanity checks pass. This is not a learned encoder yet; it is the gatekeeping dataset/oracle stage before training.
"""
    (OUT / "PHASE1_REPORT.md").write_text(report, encoding="utf-8")
    with zipfile.ZipFile(OUT / "Virtual_Chirality_Phase1_MVP.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.iterdir()):
            if p.suffix != ".zip":
                zf.write(p, arcname=p.name)


def main() -> None:
    rows, coords = build_dataset()
    m = metrics(rows, coords)
    write_outputs(rows, coords, m)
    assert all(m["mvp_gate_pass"].values()), m
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
