from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
IN_CSV = ROOT / "phase59_pubchem_expanded_four_chirality" / "phase59_pubchem_expanded_four_chirality.csv"
OUT = ROOT / "phase60_expanded_real_dataset_qc_outputs"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_centers(value: str) -> list:
    try:
        return ast.literal_eval(value) if value else []
    except Exception:
        return []


def embed_coords(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 4:
        return None, None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20260812
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return mol, None
    try:
        AllChem.UFFOptimizeMolecule(mol, maxIters=80)
    except Exception:
        pass
    conf = mol.GetConformer()
    coords = np.asarray(conf.GetPositions(), dtype=np.float64)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return mol, coords[heavy]


def signed_global_volume(coords: np.ndarray) -> float:
    if coords is None or len(coords) < 4:
        return float("nan")
    centered = coords - coords.mean(axis=0, keepdims=True)
    d = np.linalg.norm(centered[:, None, :] - centered[None, :, :], axis=-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    k = int(np.argmax(np.abs(np.cross(centered[i], centered[j]) @ centered.T)))
    normal = np.cross(centered[j] - centered[i], centered[k] - centered[i])
    l = int(np.argmax(np.abs((centered - centered[i]) @ normal)))
    return float(np.dot(np.cross(centered[j] - centered[i], centered[k] - centered[i]), centered[l] - centered[i]))


def distance_fingerprint(coords: np.ndarray) -> np.ndarray:
    if coords is None or len(coords) < 2:
        return np.full(6, np.nan)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    tri = d[np.triu_indices(len(coords), 1)]
    return np.asarray([tri.min(), tri.mean(), tri.std(), tri.max(), np.percentile(tri, 25), np.percentile(tri, 75)])


def row_qc(row: dict) -> dict:
    smiles = row["isomeric_smiles"] or row["canonical_smiles"]
    mol0 = Chem.MolFromSmiles(smiles)
    if mol0 is None:
        return {**row, "rdkit_parse_ok": False}
    Chem.AssignStereochemistry(mol0, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol0, includeUnassigned=True, useLegacyImplementation=False)
    assigned = [c for c in centers if c[1] != "?"]
    stereo_bonds = sum(1 for b in mol0.GetBonds() if str(b.GetStereo()) not in {"STEREONONE", "STEREOANY"})
    mol3d, coords = embed_coords(smiles)
    signed = signed_global_volume(coords)
    mirror_signed = signed_global_volume(coords * np.array([-1.0, 1.0, 1.0])) if coords is not None else float("nan")
    fp = distance_fingerprint(coords)
    mirror_fp = distance_fingerprint(coords * np.array([-1.0, 1.0, 1.0])) if coords is not None else np.full(6, np.nan)
    return {
        "chirality_type": row["chirality_type"],
        "source_query": row["source_query"],
        "pubchem_cid": row["pubchem_cid"],
        "pubchem_url": row["pubchem_url"],
        "isomeric_smiles": smiles,
        "inchikey": row.get("inchikey", ""),
        "rdkit_parse_ok": True,
        "rdkit_3d_embed_ok": coords is not None,
        "heavy_atoms": mol0.GetNumHeavyAtoms(),
        "mol_wt": round(float(Descriptors.MolWt(mol0)), 3),
        "ring_count": mol0.GetRingInfo().NumRings(),
        "assigned_central_centers": len(assigned),
        "all_rdkit_chiral_centers": len(centers),
        "stereo_bonds": stereo_bonds,
        "signed_volume": signed,
        "mirror_signed_volume": mirror_signed,
        "signed_flip_ok": bool(np.isfinite(signed) and np.isfinite(mirror_signed) and abs(signed + mirror_signed) < 1e-6),
        "distance_mirror_delta": float(np.nanmax(np.abs(fp - mirror_fp))) if coords is not None else float("nan"),
        "representation_ready": bool(coords is not None and np.all(np.isfinite(fp)) and np.isfinite(signed)),
    }


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for ctype in ["central", "axial", "planar", "helical"]:
        part = [r for r in rows if r.get("chirality_type") == ctype]
        if not part:
            continue
        out.append(
            {
                "chirality_type": ctype,
                "n": len(part),
                "parse_ok": sum(r.get("rdkit_parse_ok") is True for r in part),
                "embed_ok": sum(r.get("rdkit_3d_embed_ok") is True for r in part),
                "representation_ready": sum(r.get("representation_ready") is True for r in part),
                "with_assigned_central_center": sum(int(r.get("assigned_central_centers") or 0) > 0 for r in part),
                "with_stereo_bond": sum(int(r.get("stereo_bonds") or 0) > 0 for r in part),
                "signed_flip_ok": sum(r.get("signed_flip_ok") is True for r in part),
                "distance_mirror_delta_max": float(np.nanmax([r.get("distance_mirror_delta", np.nan) for r in part])),
                "heavy_atoms_mean": float(np.mean([r.get("heavy_atoms", 0) for r in part])),
            }
        )
    return out


def plot(summary: list[dict]) -> None:
    labels = [r["chirality_type"] for r in summary]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=180)
    axes[0].bar(x - 0.25, [r["n"] for r in summary], 0.25, label="SMILES rows", color="#64748b")
    axes[0].bar(x, [r["embed_ok"] for r in summary], 0.25, label="3D embed OK", color="#2563eb")
    axes[0].bar(x + 0.25, [r["representation_ready"] for r in summary], 0.25, label="representation-ready", color="#059669")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("molecules")
    axes[0].set_title("Phase60 Dataset Readiness")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(x - 0.18, [r["with_assigned_central_center"] for r in summary], 0.36, label="assigned central center", color="#7c3aed")
    axes[1].bar(x + 0.18, [r["with_stereo_bond"] for r in summary], 0.36, label="stereo bond", color="#ea580c")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("molecules")
    axes[1].set_title("RDKit Stereo Signals")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase60_readiness_summary.png")
    plt.close(fig)


def draw_ready_examples(rows: list[dict]) -> None:
    for ctype in ["central", "axial", "planar", "helical"]:
        part = [r for r in rows if r.get("chirality_type") == ctype and r.get("representation_ready")]
        mols, legends = [], []
        for row in part[:8]:
            mol = Chem.MolFromSmiles(row["isomeric_smiles"])
            if mol:
                mols.append(mol)
                legends.append(f"{row['source_query']}\nCID {row['pubchem_cid']}")
        if mols:
            Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 220), legends=legends).save(
                OUT / f"phase60_{ctype}_ready_examples.png"
            )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    input_rows = read_csv(IN_CSV)
    qc = [row_qc(r) for r in input_rows]
    summary = summarize(qc)
    write_csv(OUT / "phase60_molecule_qc.csv", qc)
    write_csv(OUT / "phase60_summary.csv", summary)
    (OUT / "phase60_summary.json").write_text(
        json.dumps(
            {
                "protocol": "phase60_expanded_pubchem_smiles_ready_qc_and_representation_sanity",
                "input": str(IN_CSV),
                "tests": [
                    "RDKit parse",
                    "ETKDG 3D embedding",
                    "central stereocenter/stereo bond detection",
                    "distance-only mirror invariance",
                    "signed pseudoscalar mirror sign flip",
                ],
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plot(summary)
    draw_ready_examples(qc)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
