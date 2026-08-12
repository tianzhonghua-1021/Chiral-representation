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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from torch import nn
from tqdm.auto import tqdm

from phase10_chem_like_planar_helical import random_rotation
from phase24_rdkit_full_graph_library import mol_graph, signed_volume
from phase25_full_graph_encoder import BOND_TYPES
from phase32_rdkit_real_diastereomer_conformers import FLIP
from phase34_multisource_family_expansion import DATASETS, open_text


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase37_three_center_real_outputs"
TOX21 = {
    "url": "",
    "file": str(ROOT / "phase28_external_tox21_scaffold_outputs" / "tox21.csv.gz"),
    "smiles": "smiles",
}
SOURCES = dict(DATASETS)
SOURCES["TOX21"] = TOX21


def source_path(name):
    meta = SOURCES[name]
    path = Path(meta["file"])
    if path.is_absolute():
        return path
    return ROOT / "phase34_multisource_family_expansion_outputs" / path


def center_indices(mol, n_centers=3):
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != n_centers:
        return None
    return [idx for idx, _cip in sorted(centers)]


def canonical_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def candidate_smiles(name, n_centers):
    meta = SOURCES[name]
    path = source_path(name)
    seen, out = set(), []
    with open_text(path) as f:
        for row in csv.DictReader(f):
            smiles = row.get(meta["smiles"], "")
            if not smiles:
                continue
            key = canonical_key(smiles)
            if key is None or key in seen:
                continue
            seen.add(key)
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and center_indices(mol, n_centers) is not None:
                out.append(smiles)
    return out


def heavy_variant(smiles, flip_positions, n_centers):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    centers = center_indices(mol, n_centers)
    if centers is None:
        return None
    for pos in flip_positions:
        atom = mol.GetAtomWithIdx(centers[pos])
        tag = atom.GetChiralTag()
        if tag not in FLIP:
            return None
        atom.SetChiralTag(FLIP[tag])
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    return mol if center_indices(mol, n_centers) is not None else None


def embed_variant(smiles, flip_positions, seed, n_centers):
    heavy = heavy_variant(smiles, flip_positions, n_centers)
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


def center_orders_and_cips(mol, n_centers):
    heavy = Chem.RemoveHs(mol)
    centers = Chem.FindMolChiralCenters(heavy, includeUnassigned=False, useLegacyImplementation=False)
    if len(centers) != n_centers:
        raise ValueError("wrong center count")
    out = []
    for center, cip in sorted(centers):
        neigh = [n.GetIdx() for n in mol.GetAtomWithIdx(center).GetNeighbors()]
        if len(neigh) != 4:
            raise ValueError("expected four explicit neighbors")
        order = [center] + sorted(neigh, key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, i))
        out.append({"order": order, "cip": cip})
    return out


def variant_payload(smiles, flip_positions, seed, n_centers):
    mol = embed_variant(smiles, flip_positions, seed, n_centers)
    if mol is None:
        return None
    try:
        centers = center_orders_and_cips(mol, n_centers)
    except ValueError:
        return None
    atoms, bonds, coords = mol_graph(mol)
    signed = []
    for center in centers:
        local = coords[center["order"]].copy()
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


def build_family(dataset, idx, smiles, seed, n_centers):
    variants = {"parent": [], "mirror": list(range(n_centers))}
    variants.update({f"flip{i + 1}": [i] for i in range(n_centers)})
    payloads = {}
    for j, (name, flips) in enumerate(variants.items()):
        payload = variant_payload(smiles, flips, seed + idx * 101 + j * 17, n_centers)
        if payload is None:
            return None
        payloads[name] = payload
    if len({v["smiles"] for v in payloads.values()}) < len(payloads):
        return None
    if len({v["cip"] for v in payloads.values()}) < len(payloads):
        return None
    mol = Chem.MolFromSmiles(payloads["parent"]["smiles"])
    return {
        "id": f"phase37_{dataset.lower()}_{idx:05d}",
        "source_id": f"{dataset}_{idx:05d}",
        "dataset": dataset,
        "split": "train",
        "n_centers": n_centers,
        "n_atoms": len(payloads["parent"]["atoms"]),
        "n_bonds": len(payloads["parent"]["bonds"]),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rings": Lipinski.RingCount(mol),
        "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "mol_wt": float(Descriptors.MolWt(mol)),
        "variants": payloads,
    }


def build_rows(args):
    rows, stats_out, seen = [], {}, set()
    for dataset in args.datasets:
        candidates = candidate_smiles(dataset, args.n_centers)
        made = skipped = 0
        for smiles in tqdm(candidates, desc=f"build {dataset} 3-center families"):
            key = canonical_key(smiles)
            if key is None or key in seen:
                skipped += 1
                continue
            family = build_family(dataset, made, smiles, args.seed + len(rows) * 131, args.n_centers)
            if family is None:
                skipped += 1
                continue
            rows.append(family)
            seen.add(key)
            made += 1
            if args.max_per_source and made >= args.max_per_source:
                break
        stats_out[dataset] = {"candidates": len(candidates), "families_added": made, "skipped": skipped}
    return rows, stats_out


def split_complex(rows, test_fraction):
    def score(row):
        return row["heavy_atoms"] + 2 * row["rings"] + 0.5 * row["rotatable_bonds"]
    n_test = max(10, round(len(rows) * test_fraction))
    test_ids = {r["id"] for r in sorted(rows, key=score, reverse=True)[:n_test]}
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["id"] in test_ids else "train"
        out.append(item)
    return out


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
    for bond in item["bonds"]:
        i, j = bond["begin"], bond["end"]
        t = BOND_TYPES.get(bond["type"], 0)
        edges.extend([(i, j), (j, i)])
        etypes.extend([t, t])
    return z, coords.astype("float32"), np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), np.asarray(item["center_orders"], dtype="int64")


def pack_graphs(graphs):
    zs, coords, edges, etypes, center_orders, batch = [], [], [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, etype, orders) in enumerate(graphs):
        zs.append(torch.tensor(z))
        coords.append(torch.tensor(xyz))
        center_orders.append(torch.tensor(orders + offset))
        if len(edge):
            edges.append(torch.tensor(edge + offset))
            etypes.append(torch.tensor(etype))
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


class ThreeCenterEncoder(nn.Module):
    def __init__(self, hidden=64, layers=3, out_dim=32, n_centers=3):
        super().__init__()
        self.atom = nn.Embedding(119, hidden)
        self.bond = nn.Embedding(4, 8)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 8 + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.alpha = nn.Parameter(torch.tensor(0.35))
        self.out = nn.Sequential(nn.Linear(hidden + n_centers, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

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


def batch(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def loss_fn(zp, zr, zc, negatives, mirror_weight=3.0, flip_weight=3.0, temperature=0.1, margin=0.25):
    labels = torch.arange(len(zp), device=zp.device)
    loss = 0.5 * (
        nn.functional.cross_entropy(zp @ zr.T / temperature, labels)
        + nn.functional.cross_entropy(zp @ zc.T / temperature, labels)
    )
    loss = loss + mirror_weight * torch.relu((zp * negatives[0]).sum(dim=-1) + margin).mean()
    flips = [torch.relu((zp * z).sum(dim=-1) + margin).mean() for z in negatives[1:]]
    return loss + flip_weight * sum(flips) / len(flips)


def train_one(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = ThreeCenterEncoder(args.hidden, args.layers, args.out_dim, args.n_centers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase37 3-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch(train_rows, idx, "conf", rng, args.noise)))
            negs = [model(*pack_graphs(batch(train_rows, idx, v, rng, args.noise))) for v in ["mirror", "flip1", "flip2", "flip3"]]
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_one(model, seed, rows, args):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    variants = ["parent", "mirror", "flip1", "flip2", "flip3", "rot", "conf"]
    encoded = {v: encode(model, [graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        fds = [float(np.linalg.norm(parent - encoded[f"flip{j}"][i])) for j in range(1, 4)]
        out.append({
            "seed": seed,
            "id": row["id"],
            "dataset": row["dataset"],
            "parent_cip": row["variants"]["parent"]["cip"],
            "mirror_cip": row["variants"]["mirror"]["cip"],
            "conformer_distance": cd,
            "rotation_distance": rd,
            "mirror_distance": md,
            "flip1_distance": fds[0],
            "flip2_distance": fds[1],
            "flip3_distance": fds[2],
            "mirror_ratio": md / (cd + 1e-12),
            "flip_ratio_mean": float(np.mean([d / (cd + 1e-12) for d in fds])),
            "mirror_ok": cd < md,
            "flip_ok": all(cd < d for d in fds),
            "all_ok": cd < md and all(cd < d for d in fds),
        })
    return out


def summarize(metrics):
    seed_rows = []
    for seed in sorted({r["seed"] for r in metrics}):
        group = [r for r in metrics if r["seed"] == seed]
        seed_rows.append({
            "seed": seed,
            "n": len(group),
            "all_recall": sum(r["all_ok"] for r in group) / len(group),
            "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
            "single_flip_recall": sum(r["flip_ok"] for r in group) / len(group),
            "mirror_ratio_mean": float(np.mean([r["mirror_ratio"] for r in group])),
            "flip_ratio_mean": float(np.mean([r["flip_ratio_mean"] for r in group])),
            "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
        })
    return {
        "test_n": seed_rows[0]["n"],
        "seeds": len(seed_rows),
        "all_recall_mean": stats.mean(r["all_recall"] for r in seed_rows),
        "all_recall_std": stats.stdev(r["all_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_recall_mean": stats.mean(r["mirror_recall"] for r in seed_rows),
        "single_flip_recall_mean": stats.mean(r["single_flip_recall"] for r in seed_rows),
        "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in seed_rows),
        "flip_ratio_mean": stats.mean(r["flip_ratio_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def plot(rows, metrics, histories, summary):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=170)
    axes[0].bar(list(counts), list(counts.values()), color="#2563eb")
    axes[0].set_title("3-center real families")
    axes[0].set_ylabel("families")
    axes[1].hist([r["heavy_atoms"] for r in rows], bins=18, color="#059669")
    axes[1].set_title("Heavy atoms")
    axes[2].hist([r["rings"] for r in rows], bins=12, color="#dc2626")
    axes[2].set_title("Ring count")
    fig.tight_layout()
    fig.savefig(OUT / "phase37_three_center_library.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=170)
    axes[0].bar(["all", "mirror", "flip"], [summary["all_recall_mean"], summary["mirror_recall_mean"], summary["single_flip_recall_mean"]], color=["#2563eb", "#059669", "#dc2626"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[0].set_title("3-center complex holdout")
    axes[1].bar(["mirror", "single flip"], [summary["mirror_ratio_mean"], summary["flip_ratio_mean"]], color=["#059669", "#dc2626"])
    axes[1].axhline(1, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("negative / conformer ratio")
    axes[1].set_title("Separation")
    fig.tight_layout()
    fig.savefig(OUT / "phase37_three_center_results.png")
    plt.close(fig)

    plt.figure(figsize=(7.5, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Phase37 three-center training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "phase37_three_center_loss.png")
    plt.close()


def write_reports(rows, stats_out, summary, args):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    stat_rows = "\n".join(f"| {k} | {v['candidates']} | {v['families_added']} | {v['skipped']} |" for k, v in stats_out.items())
    seed_rows = "\n".join(f"| {r['seed']} | {r['n']} | {r['all_recall']:.3f} | {r['mirror_recall']:.3f} | {r['single_flip_recall']:.3f} | {r['flip_ratio_mean']:.3f} |" for r in summary["seed_rows"])
    report = f"""# Phase37 三中心真实分子测试

## 目的

Phase36 证明二中心真实复杂分子 holdout 仍然稳定。Phase37 继续推进到 **exactly 3 assigned tetrahedral stereocenters**，检查 ordered stereocenter channel 是否还能工作。

## 真实分子选择

来源仍然是本地已有的真实 MoleculeNet-style 数据：BBBP、BACE、SIDER、TOXCAST、TOX21。筛选规则：

```text
exactly 3 assigned tetrahedral centers
RDKit sanitize 成功
parent / mirror / flip1 / flip2 / flip3 都能 ETKDG 嵌入
MMFF 或 UFF 优化成功
所有 variant 的 isomeric SMILES 和 CIP pattern 唯一
```

| source | 3-center candidates | accepted families | skipped |
|---|---:|---:|---:|
{stat_rows}

| source | accepted families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

![Phase37 library](<D:/Postgraduate study/Chiral/Notes/Common representation/phase37_three_center_real_outputs/phase37_three_center_library.png>)

## Representation

Phase37 使用三中心 ordered channel：

```text
stereo = [s1, s2, s3]
```

这里的 `s1/s2/s3` 是每个手性中心局部 signed volume，经 RDKit atom index 固定顺序排列。训练负样本包括：

```text
mirror: flip all 3 centers
flip1: flip center 1 only
flip2: flip center 2 only
flip3: flip center 3 only
```

## 测试方式

按复杂度选择 top {args.test_fraction:.0%} family 作为测试集，只用剩余较简单分子训练。

训练配置：

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- noise: {args.noise}
- mirror weight: {args.mirror_weight}
- single-flip weight: {args.flip_weight}

## 结果

| metric | value |
|---|---:|
| test families | {summary['test_n']} |
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| mirror Recall@1 | {summary['mirror_recall_mean']:.3f} |
| single-flip Recall@1 | {summary['single_flip_recall_mean']:.3f} |
| mirror/conformer ratio | {summary['mirror_ratio_mean']:.3f} |
| single-flip/conformer ratio | {summary['flip_ratio_mean']:.3f} |
| rotation distance | {summary['rotation_distance_mean']:.2e} |

Per seed:

| seed | test n | all recall | mirror recall | single-flip recall | flip ratio |
|---:|---:|---:|---:|---:|---:|
{seed_rows}

![Phase37 results](<D:/Postgraduate study/Chiral/Notes/Common representation/phase37_three_center_real_outputs/phase37_three_center_results.png>)

![Phase37 loss](<D:/Postgraduate study/Chiral/Notes/Common representation/phase37_three_center_real_outputs/phase37_three_center_loss.png>)

## 解释

这一步比 Phase36 更严格：它不只是更复杂分子，而是更多 stereocenter。若 Recall@1 仍然接近 1，说明 ordered local stereocenter channel 从二中心自然延伸到三中心。若下降，则说明需要 stereocenter interaction graph，而不是继续简单拼接。
"""
    (OUT / "PHASE37_THREE_CENTER_REAL_REPORT.md").write_text(report, encoding="utf-8")

    current = ROOT / "CURRENT_STAGE_REAL_COMPLEX_SYNTHESIS_REPORT.md"
    text = current.read_text(encoding="utf-8")
    addition = f"""

## Phase37：三中心真实分子测试

Phase37 进一步从真实 MoleculeNet-style 来源筛选 exactly 3 assigned tetrahedral stereocenters，并构建 `parent / mirror / flip1 / flip2 / flip3` 五变体 family。

| 指标 | 结果 |
|---|---:|
| accepted 3-center families | {len(rows)} |
| high-complexity test families | {summary['test_n']} |
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| single-flip Recall@1 | {summary['single_flip_recall_mean']:.3f} |
| single-flip/conformer ratio | {summary['flip_ratio_mean']:.3f} |

![Phase37 results](<D:/Postgraduate study/Chiral/Notes/Common representation/phase37_three_center_real_outputs/phase37_three_center_results.png>)

完整报告：`phase37_three_center_real_outputs/PHASE37_THREE_CENTER_REAL_REPORT.md`。
"""
    if "## Phase37：三中心真实分子测试" not in text:
        current.write_text(text + addition, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["BBBP", "BACE", "SIDER", "TOXCAST", "TOX21"])
    parser.add_argument("--n-centers", type=int, default=3)
    parser.add_argument("--max-per-source", type=int, default=35)
    parser.add_argument("--min-families", type=int, default=40)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, stats_out = build_rows(args)
    if len(rows) < args.min_families:
        raise RuntimeError(f"too few accepted 3-center families: {len(rows)}")
    rows = split_complex(rows, args.test_fraction)
    write_jsonl(OUT / "phase37_three_center_library.jsonl", rows)
    (OUT / "phase37_build_stats.json").write_text(json.dumps({"stats": stats_out, "total": len(rows)}, indent=2), encoding="utf-8")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        histories.extend(history)
        metrics.extend(eval_one(model, seed, rows, args))
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_seed{seed}.pt")
    summary = summarize(metrics)
    write_csv(OUT / "phase37_metrics.csv", metrics)
    write_csv(OUT / "phase37_history.csv", histories)
    (OUT / "phase37_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(rows, metrics, histories, summary)
    write_reports(rows, stats_out, summary, args)
    print(json.dumps({"out": str(OUT), "families": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
