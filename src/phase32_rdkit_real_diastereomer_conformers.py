from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch import nn
from tqdm.auto import tqdm

from phase10_chem_like_planar_helical import random_rotation
from phase24_rdkit_full_graph_library import mol_graph, signed_volume
from phase25_full_graph_encoder import BOND_TYPES


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase29_tox21_two_center_boundary_outputs" / "phase29_tox21_two_center_graph_library.jsonl"
OUT = ROOT / "phase32_rdkit_real_diastereomer_conformers_outputs"
FLIP = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}


def source_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def center_indices(mol):
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != 2:
        return None
    return [idx for idx, _cip in sorted(centers)]


def variant_heavy_mol(smiles, variant):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    centers = center_indices(mol)
    if centers is None:
        return None
    flip = {
        "parent": [],
        "mirror": [0, 1],
        "dia1": [0],
        "dia2": [1],
    }[variant]
    for pos in flip:
        atom = mol.GetAtomWithIdx(centers[pos])
        tag = atom.GetChiralTag()
        if tag not in FLIP:
            return None
        atom.SetChiralTag(FLIP[tag])
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    if center_indices(mol) is None:
        return None
    return mol


def embed_variant(smiles, variant, seed):
    heavy = variant_heavy_mol(smiles, variant)
    if heavy is None:
        return None
    mol = Chem.AddHs(heavy)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.enforceChirality = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=300)
    except Exception:
        return None
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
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


def variant_payload(smiles, variant, seed):
    mol = embed_variant(smiles, variant, seed)
    if mol is None:
        return None
    try:
        centers = center_orders_and_cips(mol)
    except ValueError:
        return None
    atoms, bonds, coords = mol_graph(mol)
    signed = []
    for c in centers:
        local = coords[c["order"]].copy()
        local -= local.mean(axis=0, keepdims=True)
        signed.append(signed_volume(local))
    return {
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
        "cip": "/".join(c["cip"] for c in centers),
        "center_orders": [c["order"] for c in centers],
        "signed_volumes": signed,
        "coords": coords.astype("float32").tolist(),
        "atoms": atoms,
        "bonds": bonds,
    }


def build_rows(args):
    rows = []
    skipped = 0
    for i, src in enumerate(tqdm(source_rows(), desc="build real RDKit diastereomers")):
        variants = {}
        for j, variant in enumerate(["parent", "mirror", "dia1", "dia2"]):
            payload = variant_payload(src["smiles_at"], variant, args.seed + i * 101 + j * 17)
            if payload is None:
                break
            variants[variant] = payload
        if len(variants) != 4:
            skipped += 1
            continue
        smiles_set = {v["smiles"] for v in variants.values()}
        cip_set = {v["cip"] for v in variants.values()}
        if len(smiles_set) < 4 or len(cip_set) < 4:
            skipped += 1
            continue
        rows.append(
            {
                "id": f"phase32_{len(rows):05d}",
                "source_id": src["id"],
                "split": src["split"],
                "scaffold": src["scaffold"],
                "n_atoms": len(variants["parent"]["atoms"]),
                "n_bonds": len(variants["parent"]["bonds"]),
                "variants": variants,
            }
        )
        if args.max_mols and len(rows) >= args.max_mols:
            break
    return rows, {"skipped": skipped}


def graph_arrays(row, variant, rng=None, noise=0.08):
    item = row["variants"]["parent" if variant in {"rot", "conf"} else variant]
    coords = np.asarray(item["coords"], dtype="float32")
    if variant == "rot":
        coords = coords @ random_rotation(rng).T
    elif variant == "conf":
        coords = coords + rng.normal(scale=noise, size=coords.shape).astype("float32")
    coords = coords - coords.mean(axis=0, keepdims=True)
    z = np.asarray([a["atomic_num"] for a in item["atoms"]], dtype="int64")
    edges, etypes = [], []
    for b in item["bonds"]:
        i, j = b["begin"], b["end"]
        t = BOND_TYPES.get(b["type"], 0)
        edges.extend([(i, j), (j, i)])
        etypes.extend([t, t])
    return z, coords.astype("float32"), np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), np.asarray(item["center_orders"], dtype="int64")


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


class RealDiastereomerEncoder(nn.Module):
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
        stereo = torch.tanh(signed / scale) * self.alpha
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


def batch_graphs(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def loss_fn(zp, zr, zc, zm, zd1, zd2, temperature=0.1, margin=0.25, mirror_weight=3.0, dia_weight=3.0):
    labels = torch.arange(len(zp), device=zp.device)
    nce_rot = nn.functional.cross_entropy(zp @ zr.T / temperature, labels)
    nce_conf = nn.functional.cross_entropy(zp @ zc.T / temperature, labels)
    mirror = torch.relu((zp * zm).sum(dim=-1) + margin).mean()
    dia1 = torch.relu((zp * zd1).sum(dim=-1) + margin).mean()
    dia2 = torch.relu((zp * zd2).sum(dim=-1) + margin).mean()
    return 0.5 * (nce_rot + nce_conf) + mirror_weight * mirror + dia_weight * 0.5 * (dia1 + dia2)


def train_one(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = RealDiastereomerEncoder(hidden=args.hidden, layers=args.layers, out_dim=args.out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase32 real diastereomer seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch_graphs(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch_graphs(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch_graphs(train_rows, idx, "conf", rng, args.noise)))
            zm = model(*pack_graphs(batch_graphs(train_rows, idx, "mirror", rng, args.noise)))
            zd1 = model(*pack_graphs(batch_graphs(train_rows, idx, "dia1", rng, args.noise)))
            zd2 = model(*pack_graphs(batch_graphs(train_rows, idx, "dia2", rng, args.noise)))
            loss = loss_fn(zp, zr, zc, zm, zd1, zd2, mirror_weight=args.mirror_weight, dia_weight=args.dia_weight)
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


def eval_model(model, seed, rows, args):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    variants = ["parent", "mirror", "dia1", "dia2", "rot", "conf"]
    encoded = {v: encode(model, [graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        d1 = float(np.linalg.norm(parent - encoded["dia1"][i]))
        d2 = float(np.linalg.norm(parent - encoded["dia2"][i]))
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        out.append(
            {
                "seed": seed,
                "id": row["id"],
                "source_id": row["source_id"],
                "parent_cip": row["variants"]["parent"]["cip"],
                "mirror_cip": row["variants"]["mirror"]["cip"],
                "dia1_cip": row["variants"]["dia1"]["cip"],
                "dia2_cip": row["variants"]["dia2"]["cip"],
                "mirror_distance": md,
                "dia1_distance": d1,
                "dia2_distance": d2,
                "rotation_distance": rd,
                "conformer_distance": cd,
                "mirror_conformer_ratio": float(md / (cd + 1e-12)),
                "dia1_conformer_ratio": float(d1 / (cd + 1e-12)),
                "dia2_conformer_ratio": float(d2 / (cd + 1e-12)),
                "mirror_ok": bool(cd < md),
                "dia1_ok": bool(cd < d1),
                "dia2_ok": bool(cd < d2),
                "all_ok": bool(cd < md and cd < d1 and cd < d2),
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
                "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
                "dia1_recall": sum(r["dia1_ok"] for r in group) / len(group),
                "dia2_recall": sum(r["dia2_ok"] for r in group) / len(group),
                "all_recall": sum(r["all_ok"] for r in group) / len(group),
                "mirror_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "dia_ratio_mean": float(np.mean([(r["dia1_conformer_ratio"] + r["dia2_conformer_ratio"]) / 2 for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "seeds": len(seed_rows),
        "test_n": seed_rows[0]["n"],
        "mirror_recall_mean": stats.mean(r["mirror_recall"] for r in seed_rows),
        "mirror_recall_std": stats.stdev(r["mirror_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "diastereomer_recall_mean": stats.mean((r["dia1_recall"] + r["dia2_recall"]) / 2 for r in seed_rows),
        "all_recall_mean": stats.mean(r["all_recall"] for r in seed_rows),
        "all_recall_std": stats.stdev(r["all_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in seed_rows),
        "dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in seed_rows),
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
    plt.figure(figsize=(7.5, 4.2), dpi=170)
    plt.hist([r["mirror_conformer_ratio"] for r in metrics], bins=30, alpha=0.72, label="real enantiomer", color="#2563eb")
    plt.hist([r["dia1_conformer_ratio"] for r in metrics] + [r["dia2_conformer_ratio"] for r in metrics], bins=30, alpha=0.55, label="real diastereomer", color="#dc2626")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("negative / conformer distance ratio")
    plt.ylabel("test comparisons across seeds")
    plt.title("Phase32 real RDKit diastereomer conformers")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_real_negative_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL + real diastereomer loss")
    plt.title("Phase32 training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def write_report(rows, summary, args, build_stats):
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['mirror_recall']:.3f} | {r['dia1_recall']:.3f} | {r['dia2_recall']:.3f} | {r['all_recall']:.3f} |"
        for r in summary["seed_rows"]
    )
    examples = "\n".join(
        f"| {r['id']} | {r['split']} | `{r['variants']['parent']['smiles']}` | {r['variants']['parent']['cip']} | {r['variants']['mirror']['cip']} | {r['variants']['dia1']['cip']} | {r['variants']['dia2']['cip']} |"
        for r in rows[:12]
    )
    report = f"""# Phase32 Real RDKit Diastereomer Conformers

## Purpose

Phase31 used representation-level signed-stereo interventions. Phase32 makes the test stricter by changing RDKit chiral tags, then regenerating and optimizing actual 3D conformers for:

```text
parent
mirror: flip both centers
dia1: flip center 1 only
dia2: flip center 2 only
```

## Dataset Construction

- source library: `{SOURCE.as_posix()}`
- successful four-variant families: {len(rows)}
- skipped families: {build_stats['skipped']}
- scaffold-held-out test families per seed: {summary['test_n']}
- each family contains parent, mirror, dia1, and dia2 RDKit-valid conformers

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- diastereomer weight: {args.dia_weight}
- learning rate: {args.lr}

## Results

- mirror Recall@1 mean+-std: **{summary['mirror_recall_mean']:.3f}+-{summary['mirror_recall_std']:.3f}**
- diastereomer Recall@1 mean: **{summary['diastereomer_recall_mean']:.3f}**
- all-negative Recall@1 mean+-std: **{summary['all_recall_mean']:.3f}+-{summary['all_recall_std']:.3f}**
- mirror/conformer ratio mean: **{summary['mirror_ratio_mean']:.3f}**
- diastereomer/conformer ratio mean: **{summary['dia_ratio_mean']:.3f}**
- rotation distance mean: **{summary['rotation_distance_mean']:.2e}**

## Per-seed

| seed | mirror recall | dia1 recall | dia2 recall | all recall |
|---|---:|---:|---:|---:|
{seed_rows}

## Example Families

| id | split | parent SMILES | parent | mirror | dia1 | dia2 |
|---|---|---|---|---|---|---|
{examples}

## Figures

![Real negative ratio histogram]({(OUT / 'phase32_real_negative_ratio_hist.png').as_posix()})

![Loss]({(OUT / 'phase32_loss.png').as_posix()})

## Interpretation

This is the first multi-center test using actual RDKit regenerated stereoisomer conformers rather than signed-channel edits. Remaining caveat: the generated stereoisomers are based on RDKit tag flipping and ETKDG/MMFF or UFF conformers, not experimentally observed conformer ensembles.
"""
    (OUT / "PHASE32_RDKIT_REAL_DIASTEREOMER_CONFORMERS_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase32 Real RDKit Diastereomer Conformers\n" in text:
        return
    addition = f"""

# Phase32 Real RDKit Diastereomer Conformers

Phase32 replaced Phase31's signed-channel intervention with actual RDKit chiral-tag flipping and regenerated parent, mirror, dia1, and dia2 conformers.

![Phase32 real negative ratio histogram]({(OUT / 'phase32_real_negative_ratio_hist.png').as_posix()})

Mirror Recall@1: **{summary['mirror_recall_mean']:.3f}+-{summary['mirror_recall_std']:.3f}**. Diastereomer Recall@1: **{summary['diastereomer_recall_mean']:.3f}**. All-negative Recall@1: **{summary['all_recall_mean']:.3f}+-{summary['all_recall_std']:.3f}**. Full report: `phase32_rdkit_real_diastereomer_conformers_outputs/PHASE32_RDKIT_REAL_DIASTEREOMER_CONFORMERS_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mols", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--dia-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase32")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, build_stats = build_rows(args)
    if len(rows) < 60:
        raise RuntimeError(f"too few real diastereomer families: {len(rows)}")
    write_jsonl(rows, OUT / f"{args.tag}_real_diastereomer_library.jsonl")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_real_diastereomer_seed{seed}.pt")
        histories.extend(history)
        metrics.extend(eval_model(model, seed, rows, args))
    summary = summarize(metrics)
    summary["n_families"] = len(rows)
    summary["build_stats"] = build_stats
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(metrics, histories, args.tag)
    write_report(rows, summary, args, build_stats)
    if args.tag == "phase32":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "n": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
