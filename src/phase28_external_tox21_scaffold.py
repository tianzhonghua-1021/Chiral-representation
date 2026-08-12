from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics as stats
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm.auto import tqdm

from phase24_rdkit_full_graph_library import mol_graph, pairwise_distances, signed_volume
from phase25_full_graph_encoder import eval_model, train_one


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase28_external_tox21_scaffold_outputs"
URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"


def download_raw():
    OUT.mkdir(exist_ok=True)
    path = OUT / "tox21.csv.gz"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    return path


def embed_mol(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 1:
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


def center_order_and_cip(mol):
    heavy = Chem.RemoveHs(mol)
    centers = Chem.FindMolChiralCenters(heavy, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 1:
        raise ValueError("expected one center")
    center, cip = centers[0]
    neigh = [n.GetIdx() for n in mol.GetAtomWithIdx(center).GetNeighbors()]
    if len(neigh) != 4:
        raise ValueError("expected four explicit neighbors")
    order = [center] + sorted(neigh, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
    return order, cip


def row_from_smiles(idx, smiles, seed):
    mol = embed_mol(smiles, seed)
    if mol is None:
        return None
    try:
        order, cip = center_order_and_cip(mol)
    except ValueError:
        return None
    atoms, bonds, coords = mol_graph(mol)
    mirror_coords = coords.copy()
    mirror_coords[:, 0] *= -1
    local = coords[order].copy()
    local -= local.mean(axis=0, keepdims=True)
    mirror_local = local.copy()
    mirror_local[:, 0] *= -1
    heavy = Chem.RemoveHs(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=heavy, includeChirality=False) or Chem.MolToSmiles(heavy, isomericSmiles=False)
    return {
        "id": f"tox21_chiral_{idx:05d}",
        "source": "DeepChem MoleculeNet Tox21",
        "smiles_at": Chem.MolToSmiles(heavy, isomericSmiles=True),
        "smiles_att": "",
        "cip_at": cip,
        "cip_att": "S" if cip == "R" else "R",
        "scaffold": scaffold,
        "n_atoms": len(atoms),
        "n_bonds": len(bonds),
        "center_order": order,
        "local_coords": local.astype("float32").tolist(),
        "local_mirror": mirror_local.astype("float32").tolist(),
        "atoms": atoms,
        "bonds": bonds,
        "coords": coords.astype("float32").tolist(),
        "mirror_coords": mirror_coords.astype("float32").tolist(),
        "signed_volume": signed_volume(local),
        "mirror_signed_volume": signed_volume(mirror_local),
        "full_pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(coords) - pairwise_distances(mirror_coords)))),
    }


def load_tox21_smiles(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [r["smiles"] for r in reader if r.get("smiles")]


def scaffold_split(rows, test_fraction):
    groups = {}
    for row in rows:
        groups.setdefault(row["scaffold"], []).append(row)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]["scaffold"]))
    target = max(1, int(len(rows) * test_fraction))
    test_ids = set()
    for group in ordered:
        if len(test_ids) >= target:
            break
        test_ids.update(r["id"] for r in group)
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["id"] in test_ids else "train"
        out.append(item)
    return out


def build_rows(args):
    smiles = load_tox21_smiles(download_raw())
    rows = []
    skipped = 0
    for smi in tqdm(smiles, desc="filter/embed Tox21"):
        row = row_from_smiles(len(rows), smi, args.seed + len(rows) * 31)
        if row is None:
            skipped += 1
            continue
        rows.append(row)
        if args.max_mols and len(rows) >= args.max_mols:
            break
    return scaffold_split(rows, args.test_fraction), {"raw_smiles_seen": len(smiles), "skipped_or_not_single_center": skipped}


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(metrics):
    by_seed = {}
    for r in metrics:
        by_seed.setdefault(r["seed"], []).append(r)
    seed_rows = []
    for seed, group in sorted(by_seed.items()):
        seed_rows.append(
            {
                "seed": seed,
                "n": len(group),
                "recall_at1": sum(r["retrieval_ok"] for r in group) / len(group),
                "ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "seeds": len(seed_rows),
        "test_n": seed_rows[0]["n"],
        "recall_at1_mean": stats.mean(r["recall_at1"] for r in seed_rows),
        "recall_at1_std": stats.stdev(r["recall_at1"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "ratio_mean": stats.mean(r["ratio_mean"] for r in seed_rows),
        "ratio_std": stats.stdev(r["ratio_mean"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_distance_mean": stats.mean(r["mirror_distance_mean"] for r in seed_rows),
        "conformer_distance_mean": stats.mean(r["conformer_distance_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def plot(metrics, histories, tag):
    plt.figure(figsize=(7.4, 4.2), dpi=170)
    plt.hist([r["mirror_conformer_ratio"] for r in metrics], bins=30, color="#0f766e", edgecolor="white")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("mirror / conformer distance ratio")
    plt.ylabel("external Tox21 test graphs across seeds")
    plt.title("Phase28 Tox21 scaffold-split retrieval")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase28 training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def write_report(rows, summary, args, filter_stats):
    train_n = sum(r["split"] == "train" for r in rows)
    test_n = len(rows) - train_n
    scaffolds = len({r["scaffold"] for r in rows})
    seed_rows = "\n".join(f"| {r['seed']} | {r['recall_at1']:.3f} | {r['ratio_mean']:.3f} | {r['rotation_distance_mean']:.2e} |" for r in summary["seed_rows"])
    examples = "\n".join(f"| {r['id']} | {r['split']} | `{r['smiles_at']}` | {r['cip_at']} | {r['n_atoms']} | `{r['scaffold']}` |" for r in rows[:20])
    report = f"""# Phase28 External Tox21 Scaffold Split

## Purpose

Phase28 repeats the external real-molecule test on a larger MoleculeNet source: DeepChem/MoleculeNet Tox21.

## Source

- URL used: `{URL}`
- Dataset description: Tox21 contains roughly 8k toxicity-screening compounds with SMILES and 12 qualitative toxicity tasks.
- Labels are not used here; this phase only tests molecular representation.

## Filtering

The script keeps only molecules that RDKit can validate as a single assigned tetrahedral stereocenter:

- sanitized SMILES
- exactly one assigned chiral center
- explicit hydrogens
- ETKDGv3 with `enforceChirality=True`
- MMFF or UFF optimization
- full graph atoms/bonds/3D coordinates
- Bemis-Murcko scaffold split

## Dataset

- raw SMILES scanned: {filter_stats['raw_smiles_seen']}
- skipped or not single-center: {filter_stats['skipped_or_not_single_center']}
- chiral molecules kept: {len(rows)}
- scaffolds: {scaffolds}
- train molecules: {train_n}
- scaffold-held-out test molecules: {test_n}

## Model

Same minimal full-graph encoder as Phase25-27: atoms, bonds, full 3D coordinates, and a RDKit stereocenter signed scalar channel.

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- learning rate: {args.lr}

## Result

- Recall@1 mean+-std: **{summary['recall_at1_mean']:.3f}+-{summary['recall_at1_std']:.3f}**
- mirror/conformer ratio mean+-std: **{summary['ratio_mean']:.3f}+-{summary['ratio_std']:.3f}**
- rotation distance mean: **{summary['rotation_distance_mean']:.2e}**
- mirror distance mean: **{summary['mirror_distance_mean']:.3f}**
- conformer distance mean: **{summary['conformer_distance_mean']:.3f}**

## Per-seed

| seed | Recall@1 | ratio mean | rotation distance |
|---|---:|---:|---:|
{seed_rows}

## Figures

![Ratio histogram]({(OUT / 'phase28_ratio_hist.png').as_posix()})

![Loss]({(OUT / 'phase28_loss.png').as_posix()})

## Example Rows

| id | split | SMILES | CIP | atoms | scaffold |
|---|---|---|---|---:|---|
{examples}

## Interpretation

This is stricter than Phase27 because the source pool is larger and more chemically diverse. It is still limited to single-center tetrahedral chirality, deliberately matching the current MVP boundary.
"""
    (OUT / "PHASE28_EXTERNAL_TOX21_SCAFFOLD_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase28 External Tox21 Scaffold Split\n" in text:
        return
    addition = f"""

# Phase28 External Tox21 Scaffold Split

Phase28 moved the external validation from ClinTox to the larger DeepChem/MoleculeNet Tox21 source, again keeping only RDKit-valid single-center tetrahedral chiral molecules and evaluating with a Bemis-Murcko scaffold split.

![Phase28 ratio histogram]({(OUT / 'phase28_ratio_hist.png').as_posix()})

Recall@1: **{summary['recall_at1_mean']:.3f}+-{summary['recall_at1_std']:.3f}**. Mean mirror/conformer ratio: **{summary['ratio_mean']:.3f}+-{summary['ratio_std']:.3f}**. Full report: `phase28_external_tox21_scaffold_outputs/PHASE28_EXTERNAL_TOX21_SCAFFOLD_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mols", type=int, default=600)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase28")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, filter_stats = build_rows(args)
    if len(rows) < 80:
        raise RuntimeError(f"too few chiral Tox21 molecules after filtering: {len(rows)}")
    write_jsonl(rows, OUT / f"{args.tag}_tox21_chiral_graph_library.jsonl")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_tox21_scaffold_seed{seed}.pt")
        histories.extend(history)
        metrics.extend(eval_model(model, seed, rows, args))
    summary = summarize(metrics)
    summary["filter_stats"] = filter_stats
    summary["n_molecules"] = len(rows)
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(metrics, histories, args.tag)
    write_report(rows, summary, args, filter_stats)
    if args.tag == "phase28":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "n": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
