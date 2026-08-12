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
OUT = ROOT / "phase22_rdkit_real_chemistry_outputs"
sys.path.insert(0, str(ROOT))
from phase21_export_representation import embed, load_model  # noqa: E402


EXAMPLES = {
    "lactic_at": "C[C@H](O)C(=O)O",
    "lactic_att": "C[C@@H](O)C(=O)O",
}


def mol_from_smiles(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"bad SMILES: {smiles}")
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    if not centers:
        raise ValueError(f"no assigned chiral center in SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.enforceChirality = True
    ok = AllChem.EmbedMolecule(mol, params)
    if ok != 0:
        raise RuntimeError(f"RDKit embedding failed for {smiles}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=300)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def chiral_five_atom_coords(mol):
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    center = centers[0][0]
    atom = mol.GetAtomWithIdx(center)
    neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
    if len(neighbors) != 4:
        raise ValueError("this minimal bridge only supports tetrahedral centers with four explicit neighbors")
    order = [center] + sorted(neighbors, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
    conf = mol.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in order], dtype="float32")
    coords -= coords.mean(axis=0, keepdims=True)
    return coords, order


def signed_volume(coords):
    a, b, c = coords[1] - coords[0], coords[2] - coords[0], coords[3] - coords[0]
    return float(np.dot(np.cross(a, b), c))


def pairwise_distances(x):
    d = x[:, :, None, :] - x[:, None, :, :]
    return np.linalg.norm(d, axis=-1)


def molecule_row(name, smiles, seed, model):
    mol = mol_from_smiles(smiles, seed)
    conf_mol = mol_from_smiles(smiles, seed + 17)
    coords, atom_order = chiral_five_atom_coords(mol)
    conf_coords, _ = chiral_five_atom_coords(conf_mol)
    mirror = coords.copy()
    mirror[:, 0] *= -1
    z_parent, z_mirror, z_conf = [embed(model, x[None])[0] for x in [coords, mirror, conf_coords]]
    centers = Chem.FindMolChiralCenters(Chem.RemoveHs(mol), includeUnassigned=False, useLegacyImplementation=False)
    return {
        "name": name,
        "smiles": smiles,
        "cip": ";".join(f"{idx}:{label}" for idx, label in centers),
        "atom_order": atom_order,
        "signed_volume": signed_volume(coords),
        "mirror_signed_volume": signed_volume(mirror),
        "pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(coords[None]) - pairwise_distances(mirror[None])))),
        "phase19_dim": int(z_parent.shape[0]),
        "mirror_distance": float(np.linalg.norm(z_parent - z_mirror)),
        "conformer_distance": float(np.linalg.norm(z_parent - z_conf)),
        "mirror_conformer_ratio": float(np.linalg.norm(z_parent - z_mirror) / (np.linalg.norm(z_parent - z_conf) + 1e-12)),
        "parent_vector": z_parent,
        "mirror_vector": z_mirror,
        "conformer_vector": z_conf,
        "mol": mol,
    }


def write_csv(path, rows):
    keys = [k for k in rows[0] if k not in {"parent_vector", "mirror_vector", "conformer_vector", "mol"}]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in keys})


def plot(rows, tag):
    names = [r["name"] for r in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(7.2, 4.2), dpi=170)
    plt.bar(x - 0.17, [r["mirror_distance"] for r in rows], 0.34, label="mirror", color="#2563eb")
    plt.bar(x + 0.17, [r["conformer_distance"] for r in rows], 0.34, label="conformer", color="#16a34a")
    plt.xticks(x, names)
    plt.ylabel("Phase19 representation distance")
    plt.title("RDKit real-molecule Phase19 distances")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_distances.png")
    plt.close()


def preview(v, n=10):
    return ", ".join(f"{x:.4f}" for x in v[:n]) + ", ..."


def write_report(rows, args):
    table = "\n".join(
        f"| {r['name']} | `{r['smiles']}` | {r['cip']} | {r['signed_volume']:.3f} | {r['mirror_signed_volume']:.3f} | "
        f"{r['mirror_distance']:.3f} | {r['conformer_distance']:.3f} | {r['mirror_conformer_ratio']:.3f} |"
        for r in rows
    )
    vectors = "\n".join(f"| {r['name']} | `{preview(r['parent_vector'])}` |" for r in rows)
    report = f"""# Phase22 RDKit Real Chemistry Bridge

## Purpose

This phase introduces real RDKit chemistry constraints without changing any previous synthetic tests.

## What Is Now RDKit-constrained

- SMILES parsing and sanitization
- explicit hydrogens
- assigned tetrahedral chirality from SMILES
- ETKDGv3 3D conformer generation with `enforceChirality=True`
- MMFF optimization when parameters exist, otherwise UFF
- CIP label extraction
- a real tetrahedral center is required

## Minimal Representation Bridge

The current GCPNet-like encoder accepts 5 coordinate points, so this bridge extracts:

```text
[chiral center, four explicit neighbors]
```

Then it evaluates Phase19, the current practical representation.

## Run

```powershell
cd "{ROOT}"
python phase22_rdkit_real_chemistry_bridge.py --seed {args.seed}
```

## Results

| molecule | SMILES | CIP | signed volume | mirror signed volume | mirror dist | conformer dist | ratio |
|---|---|---|---:|---:|---:|---:|---:|
{table}

## Vector Preview

| molecule | Phase19 parent vector preview |
|---|---:|
{vectors}

## Figure

![RDKit distances]({(OUT / 'phase22_distances.png').as_posix()})

## Interpretation

This is now a real-chemistry input path, but intentionally still minimal. It validates that real RDKit-generated L/D-lactic-acid-like stereochemical structures can be converted into the same 5-point representation used by the synthetic central chirality pipeline. It does not yet handle arbitrary atom counts or graph-aware atom typing.
"""
    (OUT / "PHASE22_RDKIT_REAL_CHEMISTRY_BRIDGE_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report():
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase22 RDKit Real Chemistry Bridge\n" in text:
        return
    addition = f"""

# Phase22 RDKit Real Chemistry Bridge

Phase22 introduced a real RDKit input path without changing previous synthetic tests. It parses chiral SMILES, generates ETKDG/MMFF 3D conformers with enforced chirality, extracts `[chiral center + four neighbors]`, and exports Phase19 vectors.

![Phase22 RDKit distances]({(OUT / 'phase22_distances.png').as_posix()})

Full report: `phase22_rdkit_real_chemistry_outputs/PHASE22_RDKIT_REAL_CHEMISTRY_BRIDGE_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--tag", default="phase22")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    model = load_model("phase19", args.seed)
    rows = [molecule_row(name, smiles, args.seed + i * 101, model) for i, (name, smiles) in enumerate(EXAMPLES.items())]
    write_csv(OUT / f"{args.tag}_metrics.csv", rows)
    (OUT / f"{args.tag}_metrics.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k not in {"parent_vector", "mirror_vector", "conformer_vector", "mol"}} for r in rows], indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        OUT / f"{args.tag}_vectors_phase19.npz",
        **{f"{r['name']}_parent": r["parent_vector"] for r in rows},
        **{f"{r['name']}_mirror": r["mirror_vector"] for r in rows},
        **{f"{r['name']}_conformer": r["conformer_vector"] for r in rows},
    )
    for row in rows:
        Draw.MolToFile(Chem.RemoveHs(row["mol"]), str(OUT / f"{args.tag}_{row['name']}.png"), size=(420, 320))
    plot(rows, args.tag)
    write_report(rows, args)
    if args.tag == "phase22":
        append_current_report()
    print(json.dumps({"out": str(OUT), "metrics": [{k: v for k, v in r.items() if k not in {"parent_vector", "mirror_vector", "conformer_vector", "mol"}} for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
