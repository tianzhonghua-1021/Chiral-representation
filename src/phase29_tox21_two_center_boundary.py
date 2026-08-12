from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch import nn
from tqdm.auto import tqdm

from phase10_chem_like_planar_helical import random_rotation
from phase24_rdkit_full_graph_library import mol_graph, pairwise_distances, signed_volume
from phase25_full_graph_encoder import BOND_TYPES, ssl_loss


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase28_external_tox21_scaffold_outputs" / "tox21.csv.gz"
OUT = ROOT / "phase29_tox21_two_center_boundary_outputs"


def load_smiles():
    with gzip.open(SOURCE, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [r["smiles"] for r in reader if r.get("smiles")]


def embed_mol(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 2:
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


def center_orders_and_cips(mol):
    heavy = Chem.RemoveHs(mol)
    centers = Chem.FindMolChiralCenters(heavy, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 2:
        raise ValueError("expected two centers")
    out = []
    for center, cip in sorted(centers):
        neigh = [n.GetIdx() for n in mol.GetAtomWithIdx(center).GetNeighbors()]
        if len(neigh) != 4:
            raise ValueError("expected four explicit neighbors")
        order = [center] + sorted(neigh, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
        out.append({"order": order, "cip": cip})
    return out


def row_from_smiles(idx, smiles, seed):
    mol = embed_mol(smiles, seed)
    if mol is None:
        return None
    try:
        centers = center_orders_and_cips(mol)
    except ValueError:
        return None
    atoms, bonds, coords = mol_graph(mol)
    mirror_coords = coords.copy()
    mirror_coords[:, 0] *= -1
    local_coords = []
    local_mirror = []
    signed = []
    mirror_signed = []
    for c in centers:
        local = coords[c["order"]].copy()
        local -= local.mean(axis=0, keepdims=True)
        mirror_local = local.copy()
        mirror_local[:, 0] *= -1
        local_coords.append(local.astype("float32").tolist())
        local_mirror.append(mirror_local.astype("float32").tolist())
        signed.append(signed_volume(local))
        mirror_signed.append(signed_volume(mirror_local))
    heavy = Chem.RemoveHs(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=heavy, includeChirality=False) or Chem.MolToSmiles(heavy, isomericSmiles=False)
    cips = [c["cip"] for c in centers]
    return {
        "id": f"tox21_two_center_{idx:05d}",
        "source": "DeepChem MoleculeNet Tox21",
        "smiles_at": Chem.MolToSmiles(heavy, isomericSmiles=True),
        "smiles_att": "",
        "cip_at": "/".join(cips),
        "cip_att": "/".join("S" if c == "R" else "R" for c in cips),
        "scaffold": scaffold,
        "n_atoms": len(atoms),
        "n_bonds": len(bonds),
        "center_orders": [c["order"] for c in centers],
        "local_coords": local_coords,
        "local_mirror": local_mirror,
        "atoms": atoms,
        "bonds": bonds,
        "coords": coords.astype("float32").tolist(),
        "mirror_coords": mirror_coords.astype("float32").tolist(),
        "signed_volumes": signed,
        "mirror_signed_volumes": mirror_signed,
        "mirror_signed_volume": float(np.mean(mirror_signed)),
        "full_pairwise_delta_mirror_max": float(np.max(np.abs(pairwise_distances(coords) - pairwise_distances(mirror_coords)))),
    }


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
    rows = []
    skipped = 0
    for smi in tqdm(load_smiles(), desc="filter/embed Tox21 two-center"):
        row = row_from_smiles(len(rows), smi, args.seed + len(rows) * 31)
        if row is None:
            skipped += 1
            continue
        rows.append(row)
        if args.max_mols and len(rows) >= args.max_mols:
            break
    return scaffold_split(rows, args.test_fraction), {"skipped_or_not_two_center": skipped}


def graph_arrays(row, variant, rng=None, noise=0.08):
    coords = np.asarray(row["coords"], dtype="float32")
    if variant == "mirror":
        coords = np.asarray(row["mirror_coords"], dtype="float32")
    elif variant == "rot":
        coords = coords @ random_rotation(rng).T
    elif variant == "conf":
        coords = coords + rng.normal(scale=noise, size=coords.shape).astype("float32")
    coords = coords - coords.mean(axis=0, keepdims=True)
    z = np.asarray([a["atomic_num"] for a in row["atoms"]], dtype="int64")
    edges, etypes = [], []
    for b in row["bonds"]:
        i, j = b["begin"], b["end"]
        t = BOND_TYPES.get(b["type"], 0)
        edges.extend([(i, j), (j, i)])
        etypes.extend([t, t])
    return z, coords.astype("float32"), np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), np.asarray(row["center_orders"], dtype="int64")


def pack_graphs(graphs):
    zs, coords, edges, etypes, center_orders, batch = [], [], [], [], [], []
    offset = 0
    for gid, (z, xyz, e, t, orders) in enumerate(graphs):
        zs.append(torch.tensor(z))
        coords.append(torch.tensor(xyz))
        center_orders.append(torch.tensor(orders + offset))
        if len(e):
            edges.append(torch.tensor(e + offset))
            etypes.append(torch.tensor(t))
        batch.extend([gid] * len(z))
        offset += len(z)
    return (
        torch.cat(zs),
        torch.cat(coords),
        torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long),
        torch.cat(etypes) if etypes else torch.empty((0,), dtype=torch.long),
        torch.stack(center_orders),
        torch.tensor(batch),
        len(graphs),
    )


class TwoCenterGraphEncoder(nn.Module):
    def __init__(self, hidden=64, layers=3, out_dim=32):
        super().__init__()
        self.atom = nn.Embedding(119, hidden)
        self.bond = nn.Embedding(4, 8)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 8 + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.alpha = nn.Parameter(torch.tensor(0.35))
        self.out = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, z, coords, edge_index, edge_type, center_orders, batch, n_graphs):
        h = self.atom(z.clamp(max=118))
        src, dst = edge_index
        for msg, norm in zip(self.msgs, self.norms):
            rij = coords[dst] - coords[src]
            dist = torch.linalg.norm(rij, dim=-1, keepdim=True)
            radial = (coords[src] * coords[dst]).sum(dim=-1, keepdim=True)
            m = msg(torch.cat([h[src], h[dst], self.bond(edge_type), dist, radial], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            h = norm(h + agg)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        local = coords[center_orders]
        normal = torch.cross(local[:, :, 1] - local[:, :, 0], local[:, :, 2] - local[:, :, 0], dim=-1)
        handle = local[:, :, 4] - local[:, :, 1:4].mean(dim=2)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        signed = torch.tanh(signed / scale) * self.alpha
        stereo = torch.stack([signed.mean(dim=1), signed.prod(dim=1)], dim=-1)
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


def batch_graphs(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def train_one_two(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = TwoCenterGraphEncoder(hidden=args.hidden, layers=args.layers, out_dim=args.out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase29 two-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch_graphs(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch_graphs(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch_graphs(train_rows, idx, "conf", rng, args.noise)))
            zm = model(*pack_graphs(batch_graphs(train_rows, idx, "mirror", rng, args.noise)))
            loss = ssl_loss(zp, zr, zc, zm, mirror_weight=args.mirror_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def eval_model_two(model, seed, rows, args):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    parent = [graph_arrays(r, "parent", rng, args.noise) for r in test_rows]
    mirror = [graph_arrays(r, "mirror", rng, args.noise) for r in test_rows]
    rot = [graph_arrays(r, "rot", rng, args.noise) for r in test_rows]
    conf = [graph_arrays(r, "conf", rng, args.noise) for r in test_rows]
    zp, zm, zr, zc = [encode(model, g) for g in [parent, mirror, rot, conf]]
    out = []
    for i, row in enumerate(test_rows):
        md = float(np.linalg.norm(zp[i] - zm[i]))
        cd = float(np.linalg.norm(zp[i] - zc[i]))
        out.append(
            {
                "seed": seed,
                "id": row["id"],
                "n_atoms": row["n_atoms"],
                "n_bonds": row["n_bonds"],
                "cip_pair": f"{row['cip_at']}/{row['cip_att']}",
                "signed_volume_mean": float(np.mean(row["signed_volumes"])),
                "mirror_signed_volume_mean": float(np.mean(row["mirror_signed_volumes"])),
                "full_pairwise_delta_mirror_max": float(row["full_pairwise_delta_mirror_max"]),
                "mirror_distance": md,
                "rotation_distance": float(np.linalg.norm(zp[i] - zr[i])),
                "conformer_distance": cd,
                "mirror_conformer_ratio": float(md / (cd + 1e-12)),
                "retrieval_ok": bool(cd < md),
            }
        )
    return out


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


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, histories, tag):
    plt.figure(figsize=(7.4, 4.2), dpi=170)
    plt.hist([r["mirror_conformer_ratio"] for r in metrics], bins=30, color="#7c2d12", edgecolor="white")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("mirror / conformer distance ratio")
    plt.ylabel("two-center Tox21 test graphs across seeds")
    plt.title("Phase29 two-center boundary retrieval")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase29 training loss")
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
    report = f"""# Phase29 Tox21 Two-Center Boundary

## Purpose

Phase29 tests the first controlled step beyond the single-center MVP: real Tox21 molecules with exactly two assigned tetrahedral stereocenters.

## Representation

The molecular graph path remains minimal:

- atom and bond message passing over the full RDKit graph
- full 3D coordinates
- two local stereocenter signed scalar channels
- aggregated as mean signed handedness and product signed handedness

This is not yet a final multi-center chirality representation; it is a boundary probe to see whether the single-center logic extends cleanly.

## Dataset

- source file: `{SOURCE.as_posix()}`
- skipped or not exactly two-center: {filter_stats['skipped_or_not_two_center']}
- two-center molecules kept: {len(rows)}
- scaffolds: {scaffolds}
- train molecules: {train_n}
- scaffold-held-out test molecules: {test_n}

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

![Ratio histogram]({(OUT / 'phase29_ratio_hist.png').as_posix()})

![Loss]({(OUT / 'phase29_loss.png').as_posix()})

## Example Rows

| id | split | SMILES | CIP pattern | atoms | scaffold |
|---|---|---|---|---:|---|
{examples}

## Interpretation

If Recall@1 remains high, the signed local stereocenter channel is probably extendable from one center to two centers. The next stricter test should distinguish diastereomer changes, not only whole-molecule mirror inversion.
"""
    (OUT / "PHASE29_TOX21_TWO_CENTER_BOUNDARY_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase29 Tox21 Two-Center Boundary\n" in text:
        return
    addition = f"""

# Phase29 Tox21 Two-Center Boundary

Phase29 moved beyond the single-center MVP by filtering real Tox21 molecules with exactly two assigned tetrahedral stereocenters and adding a minimal two-center signed-stereo aggregation channel.

![Phase29 ratio histogram]({(OUT / 'phase29_ratio_hist.png').as_posix()})

Recall@1: **{summary['recall_at1_mean']:.3f}+-{summary['recall_at1_std']:.3f}**. Mean mirror/conformer ratio: **{summary['ratio_mean']:.3f}+-{summary['ratio_std']:.3f}**. Full report: `phase29_tox21_two_center_boundary_outputs/PHASE29_TOX21_TWO_CENTER_BOUNDARY_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mols", type=int, default=0)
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
    parser.add_argument("--tag", default="phase29")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, filter_stats = build_rows(args)
    if len(rows) < 80:
        raise RuntimeError(f"too few two-center Tox21 molecules after filtering: {len(rows)}")
    write_jsonl(rows, OUT / f"{args.tag}_tox21_two_center_graph_library.jsonl")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one_two(seed, args, rows)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_two_center_seed{seed}.pt")
        histories.extend(history)
        metrics.extend(eval_model_two(model, seed, rows, args))
    summary = summarize(metrics)
    summary["filter_stats"] = filter_stats
    summary["n_molecules"] = len(rows)
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(metrics, histories, args.tag)
    write_report(rows, summary, args, filter_stats)
    if args.tag == "phase29":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "n": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
