from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase23_rdkit_virtual_chemical_dataset_outputs"
sys.path.insert(0, str(ROOT))
from phase10_chem_like_planar_helical import random_rotation  # noqa: E402
from phase21_export_representation import embed, load_model  # noqa: E402


LEFT = ["C", "CC", "C#C", "N", "O", "F", "Cl", "Br", "c1ccccc1"]
BRANCH = ["F", "Cl", "Br", "O", "N", "C", "C#N"]
RIGHT = ["C", "CC", "C(=O)O", "C#N", "F", "Cl", "Br", "O", "N"]


def chiral_smiles(left, branch, right, tag="@"):
    return f"{left}[C{tag}H]({branch}){right}"


def mol_from_smiles(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    if len(Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)) != 1:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.enforceChirality = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=250)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=250)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def center_and_neighbor_coords(mol):
    heavy = Chem.RemoveHs(mol)
    centers = Chem.FindMolChiralCenters(heavy, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 1:
        raise ValueError("expected one assigned chiral center")
    center = centers[0][0]
    atom = mol.GetAtomWithIdx(center)
    neigh = [n.GetIdx() for n in atom.GetNeighbors()]
    if len(neigh) != 4:
        raise ValueError("expected four explicit neighbors")
    order = [center] + sorted(neigh, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
    conf = mol.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in order], dtype="float32")
    coords -= coords.mean(axis=0, keepdims=True)
    return coords, order, centers[0][1]


def pairwise_distances(x):
    d = x[:, :, None, :] - x[:, None, :, :]
    return np.linalg.norm(d, axis=-1)


def signed_volume(x):
    a, b, c = x[1] - x[0], x[2] - x[0], x[3] - x[0]
    return float(np.dot(np.cross(a, b), c))


def make_candidates(max_mols, seed):
    rows = []
    seen = set()
    for left in LEFT:
        for branch in BRANCH:
            for right in RIGHT:
                if len({left, branch, right}) < 3:
                    continue
                smi_at = chiral_smiles(left, branch, right, "@")
                smi_att = chiral_smiles(left, branch, right, "@@")
                can = Chem.MolToSmiles(Chem.MolFromSmiles(smi_at), isomericSmiles=True) if Chem.MolFromSmiles(smi_at) else None
                if not can or can in seen:
                    continue
                mol_at = mol_from_smiles(smi_at, seed + len(rows) * 17)
                mol_att = mol_from_smiles(smi_att, seed + len(rows) * 17 + 1)
                if mol_at is None or mol_att is None:
                    continue
                coords_at, order, cip_at = center_and_neighbor_coords(mol_at)
                coords_att, _order2, cip_att = center_and_neighbor_coords(mol_att)
                if cip_at == cip_att:
                    continue
                mirror = coords_at.copy()
                mirror[:, 0] *= -1
                rows.append(
                    {
                        "id": f"rdkit_virtual_{len(rows):04d}",
                        "smiles_at": Chem.MolToSmiles(Chem.RemoveHs(mol_at), isomericSmiles=True),
                        "smiles_att": Chem.MolToSmiles(Chem.RemoveHs(mol_att), isomericSmiles=True),
                        "cip_at": cip_at,
                        "cip_att": cip_att,
                        "atom_order": order,
                        "coords": coords_at,
                        "mirror": mirror,
                        "enantiomer_coords": coords_att,
                        "signed_volume": signed_volume(coords_at),
                        "mirror_signed_volume": signed_volume(mirror),
                        "pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(coords_at[None]) - pairwise_distances(mirror[None])))),
                        "mol": mol_at,
                    }
                )
                seen.add(can)
                if len(rows) >= max_mols:
                    return rows
    return rows


def make_arrays(rows, noise, seed):
    rng = np.random.default_rng(seed)
    parent = np.stack([r["coords"] for r in rows]).astype("float32")
    mirror = np.stack([r["mirror"] for r in rows]).astype("float32")
    rot = np.stack([x @ random_rotation(rng).T for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf -= conf.mean(axis=1, keepdims=True)
    return parent, mirror, rot, conf


def evaluate(rows, args):
    model = load_model("phase19", args.seed)
    parent, mirror, rot, conf = make_arrays(rows, args.noise, args.seed)
    zp, zm, zr, zc = [embed(model, x) for x in [parent, mirror, rot, conf]]
    out = []
    for i, row in enumerate(rows):
        out.append(
            {
                "id": row["id"],
                "smiles_at": row["smiles_at"],
                "smiles_att": row["smiles_att"],
                "cip_pair": f"{row['cip_at']}/{row['cip_att']}",
                "signed_volume": row["signed_volume"],
                "mirror_signed_volume": row["mirror_signed_volume"],
                "pairwise_delta_mirror_max": row["pairwise_delta_mirror_max"],
                "mirror_distance": float(np.linalg.norm(zp[i] - zm[i])),
                "rotation_distance": float(np.linalg.norm(zp[i] - zr[i])),
                "conformer_distance": float(np.linalg.norm(zp[i] - zc[i])),
                "mirror_conformer_ratio": float(np.linalg.norm(zp[i] - zm[i]) / (np.linalg.norm(zp[i] - zc[i]) + 1e-12)),
                "retrieval_ok": bool(np.linalg.norm(zp[i] - zc[i]) < np.linalg.norm(zp[i] - zm[i])),
            }
        )
    return out, {"parent": zp, "mirror": zm, "rot": zr, "conf": zc, "coords": parent, "mirror_coords": mirror}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, tag):
    vals = [r["mirror_conformer_ratio"] for r in metrics]
    plt.figure(figsize=(7.2, 4.2), dpi=170)
    plt.hist(vals, bins=18, color="#2563eb", edgecolor="white")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("mirror / conformer distance ratio")
    plt.ylabel("count")
    plt.title("Phase23 RDKit virtual chemistry dataset")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.2, 4.2), dpi=170)
    plt.scatter([r["conformer_distance"] for r in metrics], [r["mirror_distance"] for r in metrics], s=18, color="#dc2626")
    plt.xlabel("conformer distance")
    plt.ylabel("mirror distance")
    plt.title("Phase23 Phase19 representation distances")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_distance_scatter.png")
    plt.close()


def write_report(metrics, args):
    ok = sum(1 for r in metrics if r["retrieval_ok"])
    ratios = [r["mirror_conformer_ratio"] for r in metrics]
    rows = "\n".join(
        f"| {r['id']} | `{r['smiles_at']}` | `{r['smiles_att']}` | {r['cip_pair']} | {r['mirror_distance']:.3f} | {r['conformer_distance']:.3f} | {r['mirror_conformer_ratio']:.2f} |"
        for r in metrics[:20]
    )
    report = f"""# Phase23 RDKit Virtual Chemical Dataset

## Purpose

Previous training/evaluation libraries were synthetic geometry libraries. Phase23 builds a virtual dataset that is still generated automatically, but every molecule must pass RDKit chemical validity checks.

## RDKit Constraints

- valid, sanitized chiral SMILES
- exactly one assigned tetrahedral stereocenter
- paired `@` and `@@` enantiomer SMILES with opposite CIP labels
- explicit hydrogens
- ETKDGv3 conformer generation with chirality enforcement
- MMFF optimization when possible, otherwise UFF
- extraction of `[chiral center + four explicit neighbors]`

## Dataset

- generated molecules: {len(metrics)}
- requested maximum: {args.max_mols}
- conformer noise used for representation test: {args.noise}
- representation tested: Phase19 explicit planar channel

## Result

- retrieval success: **{ok}/{len(metrics)} = {ok / len(metrics):.3f}**
- mean mirror/conformer ratio: **{float(np.mean(ratios)):.3f}**
- median mirror/conformer ratio: **{float(np.median(ratios)):.3f}**
- minimum mirror/conformer ratio: **{float(np.min(ratios)):.3f}**

## Figures

![Ratio histogram]({(OUT / 'phase23_ratio_hist.png').as_posix()})

![Distance scatter]({(OUT / 'phase23_distance_scatter.png').as_posix()})

## Example Molecules

| id | @ SMILES | @@ SMILES | CIP pair | mirror dist | conformer dist | ratio |
|---|---|---|---|---:|---:|---:|
{rows}

## Interpretation

This is now a chemically constrained virtual central-chirality dataset, not an unconstrained point-cloud generator. It is still a 5-point bridge, so it tests whether the current representation survives RDKit-valid local stereocenters. It does not yet train on full molecular graphs or arbitrary atom counts.
"""
    (OUT / "PHASE23_RDKIT_VIRTUAL_CHEMICAL_DATASET_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(metrics):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase23 RDKit Virtual Chemical Dataset\n" in text:
        return
    ok = sum(1 for r in metrics if r["retrieval_ok"])
    addition = f"""

# Phase23 RDKit Virtual Chemical Dataset

Phase23 replaced unconstrained virtual geometry with an RDKit-validated virtual central-chirality dataset. Every generated molecule is a sanitized chiral SMILES pair with opposite CIP labels and an optimized ETKDG conformer.

![Phase23 ratio histogram]({(OUT / 'phase23_ratio_hist.png').as_posix()})

Phase19 retrieval success on this RDKit virtual dataset: **{ok}/{len(metrics)} = {ok / len(metrics):.3f}**. Full report: `phase23_rdkit_virtual_chemical_dataset_outputs/PHASE23_RDKIT_VIRTUAL_CHEMICAL_DATASET_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mols", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--tag", default="phase23")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = make_candidates(args.max_mols, args.seed)
    if not rows:
        raise RuntimeError("no RDKit-valid molecules generated")
    metrics, arrays = evaluate(rows, args)
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    (OUT / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / f"{args.tag}_dataset_and_phase19_vectors.npz", **arrays)
    for row in rows[:12]:
        Draw.MolToFile(Chem.RemoveHs(row["mol"]), str(OUT / f"{args.tag}_{row['id']}.png"), size=(380, 280))
    plot(metrics, args.tag)
    write_report(metrics, args)
    if args.tag == "phase23":
        append_current_report(metrics)
    print(json.dumps({"out": str(OUT), "n": len(metrics), "retrieval_success": sum(r["retrieval_ok"] for r in metrics), "mean_ratio": float(np.mean([r["mirror_conformer_ratio"] for r in metrics]))}, indent=2))


if __name__ == "__main__":
    main()
