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
OUT = ROOT / "phase24_rdkit_full_graph_library_outputs"
sys.path.insert(0, str(ROOT))
from phase10_chem_like_planar_helical import random_rotation  # noqa: E402
from phase21_export_representation import embed, load_model  # noqa: E402


LEFT = ["C", "CC", "CCC", "C#C", "C=C", "N", "O", "F", "Cl", "Br", "c1ccccc1", "CO", "CN"]
BRANCH = ["F", "Cl", "Br", "O", "N", "C", "CC", "C#N", "C(=O)O"]
RIGHT = ["C", "CC", "CCC", "C(=O)O", "C#N", "F", "Cl", "Br", "O", "N", "CO", "CN"]


def chiral_smiles(left, branch, right, tag="@"):
    return f"{left}[C{tag}H]({branch}){right}"


def embed_mol(smiles, seed):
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
        AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=300)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def mol_graph(mol):
    conf = mol.GetConformer()
    atoms = []
    coords = []
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        atoms.append(
            {
                "idx": atom.GetIdx(),
                "atomic_num": atom.GetAtomicNum(),
                "symbol": atom.GetSymbol(),
                "formal_charge": atom.GetFormalCharge(),
                "degree": atom.GetDegree(),
                "hybridization": str(atom.GetHybridization()),
                "is_aromatic": atom.GetIsAromatic(),
                "chiral_tag": str(atom.GetChiralTag()),
            }
        )
        coords.append([p.x, p.y, p.z])
    bonds = []
    for bond in mol.GetBonds():
        bonds.append(
            {
                "begin": bond.GetBeginAtomIdx(),
                "end": bond.GetEndAtomIdx(),
                "type": str(bond.GetBondType()),
                "is_aromatic": bond.GetIsAromatic(),
            }
        )
    coords = np.asarray(coords, dtype="float32")
    coords -= coords.mean(axis=0, keepdims=True)
    return atoms, bonds, coords


def local_center_coords(mol):
    heavy = Chem.RemoveHs(mol)
    centers = Chem.FindMolChiralCenters(heavy, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 1:
        raise ValueError("expected one assigned chiral center")
    center = centers[0][0]
    atom = mol.GetAtomWithIdx(center)
    neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
    if len(neighbors) != 4:
        raise ValueError("expected tetrahedral center with four explicit neighbors")
    order = [center] + sorted(neighbors, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
    atoms, _bonds, coords = mol_graph(mol)
    local = coords[order].copy()
    local -= local.mean(axis=0, keepdims=True)
    return local.astype("float32"), order, centers[0][1], atoms, coords


def pairwise_distances(x):
    d = x[:, None, :] - x[None, :, :]
    return np.linalg.norm(d, axis=-1)


def signed_volume(x):
    a, b, c = x[1] - x[0], x[2] - x[0], x[3] - x[0]
    return float(np.dot(np.cross(a, b), c))


def build_library(max_pairs, seed):
    rows = []
    seen = set()
    for left in LEFT:
        for branch in BRANCH:
            for right in RIGHT:
                if len({left, branch, right}) < 3:
                    continue
                smi_at = chiral_smiles(left, branch, right, "@")
                smi_att = chiral_smiles(left, branch, right, "@@")
                base = Chem.MolFromSmiles(smi_at)
                if base is None:
                    continue
                can = Chem.MolToSmiles(base, isomericSmiles=True)
                if can in seen:
                    continue
                mol_at = embed_mol(smi_at, seed + len(rows) * 29)
                mol_att = embed_mol(smi_att, seed + len(rows) * 29 + 1)
                if mol_at is None or mol_att is None:
                    continue
                try:
                    local, order, cip_at, atoms, coords = local_center_coords(mol_at)
                    local_att, _order2, cip_att, _atoms2, _coords2 = local_center_coords(mol_att)
                except ValueError:
                    continue
                if cip_at == cip_att:
                    continue
                atoms, bonds, coords = mol_graph(mol_at)
                mirror_coords = coords.copy()
                mirror_coords[:, 0] *= -1
                mirror_local = local.copy()
                mirror_local[:, 0] *= -1
                rows.append(
                    {
                        "id": f"rdkit_graph_{len(rows):04d}",
                        "split": "train" if len(rows) % 10 < 8 else "test",
                        "smiles_at": Chem.MolToSmiles(Chem.RemoveHs(mol_at), isomericSmiles=True),
                        "smiles_att": Chem.MolToSmiles(Chem.RemoveHs(mol_att), isomericSmiles=True),
                        "cip_at": cip_at,
                        "cip_att": cip_att,
                        "n_atoms": len(atoms),
                        "n_bonds": len(bonds),
                        "center_order": order,
                        "local_coords": local,
                        "local_mirror": mirror_local,
                        "local_enantiomer": local_att,
                        "atoms": atoms,
                        "bonds": bonds,
                        "coords": coords,
                        "mirror_coords": mirror_coords,
                        "signed_volume": signed_volume(local),
                        "mirror_signed_volume": signed_volume(mirror_local),
                        "local_pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(local) - pairwise_distances(mirror_local)))),
                        "full_pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(coords) - pairwise_distances(mirror_coords)))),
                        "mol": mol_at,
                    }
                )
                seen.add(can)
                if len(rows) >= max_pairs:
                    return rows
    return rows


def evaluate(rows, seed, noise):
    model = load_model("phase19", seed)
    rng = np.random.default_rng(seed)
    parent = np.stack([r["local_coords"] for r in rows]).astype("float32")
    mirror = np.stack([r["local_mirror"] for r in rows]).astype("float32")
    rot = np.stack([x @ random_rotation(rng).T for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf -= conf.mean(axis=1, keepdims=True)
    zp, zm, zr, zc = [embed(model, x) for x in [parent, mirror, rot, conf]]
    metrics = []
    for i, row in enumerate(rows):
        mirror_dist = float(np.linalg.norm(zp[i] - zm[i]))
        conf_dist = float(np.linalg.norm(zp[i] - zc[i]))
        metrics.append(
            {
                "id": row["id"],
                "split": row["split"],
                "smiles_at": row["smiles_at"],
                "smiles_att": row["smiles_att"],
                "cip_pair": f"{row['cip_at']}/{row['cip_att']}",
                "n_atoms": row["n_atoms"],
                "n_bonds": row["n_bonds"],
                "signed_volume": row["signed_volume"],
                "mirror_signed_volume": row["mirror_signed_volume"],
                "local_pairwise_delta_mirror_max": row["local_pairwise_delta_mirror_max"],
                "full_pairwise_delta_mirror_max": row["full_pairwise_delta_mirror_max"],
                "mirror_distance": mirror_dist,
                "rotation_distance": float(np.linalg.norm(zp[i] - zr[i])),
                "conformer_distance": conf_dist,
                "mirror_conformer_ratio": float(mirror_dist / (conf_dist + 1e-12)),
                "retrieval_ok": bool(conf_dist < mirror_dist),
            }
        )
    arrays = {"local_parent": parent, "local_mirror": mirror, "local_rot": rot, "local_conf": conf, "z_parent": zp, "z_mirror": zm, "z_rot": zr, "z_conf": zc}
    return metrics, arrays


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            item = {k: v for k, v in row.items() if k != "mol"}
            for key in ["local_coords", "local_mirror", "local_enantiomer", "coords", "mirror_coords"]:
                item[key] = item[key].tolist()
            f.write(json.dumps(item) + "\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, tag):
    ratios = [m["mirror_conformer_ratio"] for m in metrics]
    atoms = [m["n_atoms"] for m in metrics]
    plt.figure(figsize=(7.4, 4.3), dpi=170)
    plt.hist(ratios, bins=24, color="#2563eb", edgecolor="white")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("mirror / conformer distance ratio")
    plt.ylabel("molecule count")
    plt.title("Phase24 full-graph RDKit library")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.3), dpi=170)
    plt.scatter(atoms, ratios, s=18, color="#dc2626", alpha=0.8)
    plt.xlabel("full graph atom count including H")
    plt.ylabel("mirror / conformer distance ratio")
    plt.title("Phase24 graph size vs representation separation")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_graph_size_scatter.png")
    plt.close()


def write_report(rows, metrics, args):
    ok = sum(m["retrieval_ok"] for m in metrics)
    ratios = np.array([m["mirror_conformer_ratio"] for m in metrics])
    atom_counts = np.array([m["n_atoms"] for m in metrics])
    train = sum(1 for r in rows if r["split"] == "train")
    test = len(rows) - train
    examples = "\n".join(
        f"| {m['id']} | {m['split']} | `{m['smiles_at']}` | `{m['smiles_att']}` | {m['cip_pair']} | {m['n_atoms']} | {m['mirror_conformer_ratio']:.2f} |"
        for m in metrics[:24]
    )
    report = f"""# Phase24 RDKit Full Molecular Graph Library

## Purpose

Phase23 proved that RDKit-valid local stereocenters work. Phase24 expands this into a full molecular graph library while preserving the previous local 5-point projection for direct comparison with Phase19.

## Library Rules

Every accepted molecule must satisfy:

- RDKit sanitized chiral SMILES
- exactly one assigned tetrahedral stereocenter
- paired `@` and `@@` enantiomers with opposite CIP labels
- explicit hydrogens
- ETKDGv3 conformer generation with enforced chirality
- MMFF optimization when possible, UFF fallback otherwise
- full atom list, bond list, 3D coordinates, mirrored 3D coordinates
- local `[chiral center + four explicit neighbors]` projection

## Dataset Size

- accepted enantiomer pairs: {len(rows)}
- train split: {train}
- test split: {test}
- atom count including H: {int(atom_counts.min())} to {int(atom_counts.max())}
- mean atom count: {float(atom_counts.mean()):.2f}

## Tests Repeated

- RDKit validity and CIP assignment
- distance-only mirror failure: full and local pairwise distance deltas are zero up to numerical precision
- signed-volume oracle: mirror signed volume flips sign
- Phase19 retrieval: conformer should be closer than mirror in representation space

## Result

- retrieval success: **{ok}/{len(metrics)} = {ok / len(metrics):.3f}**
- mean mirror/conformer ratio: **{float(ratios.mean()):.3f}**
- median mirror/conformer ratio: **{float(np.median(ratios)):.3f}**
- minimum mirror/conformer ratio: **{float(ratios.min()):.3f}**
- max full-graph pairwise mirror delta: **{max(m['full_pairwise_delta_mirror_max'] for m in metrics):.2e}**
- max local pairwise mirror delta: **{max(m['local_pairwise_delta_mirror_max'] for m in metrics):.2e}**

## Figures

![Ratio histogram]({(OUT / 'phase24_ratio_hist.png').as_posix()})

![Graph size scatter]({(OUT / 'phase24_graph_size_scatter.png').as_posix()})

## Example Rows

| id | split | @ SMILES | @@ SMILES | CIP | atoms | ratio |
|---|---|---|---|---|---:|---:|
{examples}

## Files

- full graph JSONL: `phase24_rdkit_full_graph_library_outputs/phase24_full_graph_library.jsonl`
- metrics CSV: `phase24_rdkit_full_graph_library_outputs/phase24_metrics.csv`
- arrays/vectors NPZ: `phase24_rdkit_full_graph_library_outputs/phase24_arrays_and_phase19_vectors.npz`
- molecule preview PNGs: `phase24_rdkit_full_graph_library_outputs/phase24_rdkit_graph_*.png`

## Interpretation

This is the first library in the project that is both chemically constrained and full-graph. The current model still consumes the local 5-point projection, so this phase validates data quality and representation continuity. The next architectural step is a variable-size graph encoder that consumes the saved atom and bond lists directly.
"""
    (OUT / "PHASE24_RDKIT_FULL_GRAPH_LIBRARY_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(metrics):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase24 RDKit Full Molecular Graph Library\n" in text:
        return
    ok = sum(m["retrieval_ok"] for m in metrics)
    addition = f"""

# Phase24 RDKit Full Molecular Graph Library

Phase24 created a chemically constrained full molecular graph library with atom features, bond features, full 3D coordinates, mirrored coordinates, and local stereocenter projections.

![Phase24 ratio histogram]({(OUT / 'phase24_ratio_hist.png').as_posix()})

Phase19 local-projection retrieval success on the full-graph RDKit library: **{ok}/{len(metrics)} = {ok / len(metrics):.3f}**. Full report: `phase24_rdkit_full_graph_library_outputs/PHASE24_RDKIT_FULL_GRAPH_LIBRARY_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=360)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--tag", default="phase24")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = build_library(args.max_pairs, args.seed)
    if not rows:
        raise RuntimeError("no full-graph RDKit molecules generated")
    metrics, arrays = evaluate(rows, args.seed, args.noise)
    write_jsonl(rows, OUT / f"{args.tag}_full_graph_library.jsonl")
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    (OUT / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / f"{args.tag}_arrays_and_phase19_vectors.npz", **arrays)
    for row in rows[:16]:
        Draw.MolToFile(Chem.RemoveHs(row["mol"]), str(OUT / f"{args.tag}_{row['id']}.png"), size=(380, 280))
    plot(metrics, args.tag)
    write_report(rows, metrics, args)
    if args.tag == "phase24":
        append_current_report(metrics)
    print(json.dumps({"out": str(OUT), "n": len(rows), "retrieval_success": sum(m["retrieval_ok"] for m in metrics), "mean_ratio": float(np.mean([m["mirror_conformer_ratio"] for m in metrics]))}, indent=2))


if __name__ == "__main__":
    main()
