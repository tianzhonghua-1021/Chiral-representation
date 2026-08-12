from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from external_baselines.egnn_official.egnn_clean import EGNN
from phase37_three_center_real_test import graph_arrays, loss_fn, write_jsonl
from phase39_four_center_expansion import build_external_families, eval_one_dynamic, filter_candidates, summarize, train_one_dynamic
from phase40_strict_holdout_and_baselines import PHASE39_OUT, read_csv, write_csv_any


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase41_expand_5center_and_egnn_baseline_outputs"

EGNN_GITHUB = "https://github.com/vgsatorras/egnn"
EGNN_SOURCE = "https://github.com/vgsatorras/egnn/blob/main/models/egnn_clean/egnn_clean.py"
EGNN_PAPER = "E(n) Equivariant Graph Neural Networks, ICML 2021"


def split_complex(rows, test_fraction):
    def score(row):
        return row["heavy_atoms"] + 2 * row["rings"] + 0.5 * row["rotatable_bonds"]

    n_test = max(1, round(len(rows) * test_fraction))
    n_test = min(n_test, max(1, len(rows) - 1))
    test_ids = {r["id"] for r in sorted(rows, key=score, reverse=True)[:n_test]}
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["id"] in test_ids else "train"
        out.append(item)
    return out


def build_5center(args):
    chembl = read_csv(PHASE39_OUT / "chembl_candidates.csv")
    pubchem = read_csv(PHASE39_OUT / "pubchem_candidates.csv")
    chembl_5, chembl_counts = filter_candidates(chembl, args.n_centers)
    pubchem_5, pubchem_counts = filter_candidates(pubchem, args.n_centers)
    chembl_rows, chembl_skipped = build_external_families("CHEMBL5", chembl_5, args)
    pubchem_rows, pubchem_skipped = build_external_families("PUBCHEM5", pubchem_5, args)
    rows = split_complex(chembl_rows + pubchem_rows, args.test_fraction)
    stats_out = {
        "chembl_counts": chembl_counts,
        "pubchem_counts": pubchem_counts,
        "build_stats": {
            "CHEMBL5": {"accepted": len(chembl_rows), "skipped": chembl_skipped},
            "PUBCHEM5": {"accepted": len(pubchem_rows), "skipped": pubchem_skipped},
        },
        "total": len(rows),
    }
    return rows, stats_out


def egnn_pack(graphs, atom_dim=119, edge_dim=4):
    hs, coords, edges, eattrs, batch = [], [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, etype, _orders) in enumerate(graphs):
        h = torch.zeros((len(z), atom_dim), dtype=torch.float32)
        h[torch.arange(len(z)), torch.tensor(z).clamp(max=atom_dim - 1)] = 1.0
        hs.append(h)
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        if len(edge):
            edges.append(torch.tensor(edge + offset, dtype=torch.long))
            ea = torch.zeros((len(etype), edge_dim), dtype=torch.float32)
            ea[torch.arange(len(etype)), torch.tensor(etype).clamp(max=edge_dim - 1)] = 1.0
            eattrs.append(ea)
        batch.extend([gid] * len(z))
        offset += len(z)
    return (
        torch.cat(hs),
        torch.cat(coords),
        torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long),
        torch.cat(eattrs) if eattrs else torch.empty((0, edge_dim), dtype=torch.float32),
        torch.tensor(batch, dtype=torch.long),
        len(graphs),
    )


class EGNNPool(torch.nn.Module):
    def __init__(self, hidden=64, out_dim=32, layers=4):
        super().__init__()
        self.egnn = EGNN(in_node_nf=119, hidden_nf=hidden, out_node_nf=out_dim, in_edge_nf=4, n_layers=layers)

    def forward(self, h, coords, edge_index, edge_attr, batch, n_graphs):
        h, _coords = self.egnn(h, coords, edge_index, edge_attr)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        return torch.nn.functional.normalize(pooled / counts, dim=-1)


def egnn_batch(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def egnn_encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*egnn_pack(graphs)).cpu().numpy()


def train_egnn(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = EGNNPool(args.egnn_hidden, args.out_dim, args.egnn_layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    for epoch in tqdm(range(args.egnn_epochs), desc=f"official EGNN 5-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            zp = model(*egnn_pack(egnn_batch(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*egnn_pack(egnn_batch(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*egnn_pack(egnn_batch(train_rows, idx, "conf", rng, args.noise)))
            negs = [model(*egnn_pack(egnn_batch(train_rows, idx, v, rng, args.noise))) for v in ["mirror"] + flip_names]
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"experiment": "official_egnn_5center", "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_egnn(model, seed, args, rows):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    variants = ["parent", "mirror", *flip_names, "rot", "conf"]
    encoded = {v: egnn_encode(model, [graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        fds = [float(np.linalg.norm(parent - encoded[v][i])) for v in flip_names]
        item = {
            "experiment": "official_egnn_5center",
            "seed": seed,
            "id": row["id"],
            "dataset": row["dataset"],
            "conformer_distance": cd,
            "rotation_distance": rd,
            "mirror_distance": md,
            "mirror_ratio": md / (cd + 1e-12),
            "flip_ratio_mean": float(np.mean([d / (cd + 1e-12) for d in fds])),
            "mirror_ok": cd < md,
            "flip_ok": all(cd < d for d in fds),
            "all_ok": cd < md and all(cd < d for d in fds),
        }
        for j, d in enumerate(fds, 1):
            item[f"flip{j}_distance"] = d
        out.append(item)
    return out


def summarize_named(experiment, summary):
    return {"experiment": experiment, **summary}


def plot(results):
    labels = [r["experiment"] for r in results]
    recall = [r["all_recall_mean"] for r in results]
    flip = [r["flip_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=170)
    axes[0].bar(labels, recall, color=["#2563eb", "#7c3aed"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, flip, color=["#2563eb", "#7c3aed"])
    axes[1].axhline(1, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("single-flip / conformer ratio")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT / "phase41_5center_egnn_baseline.png")
    plt.close(fig)


def write_report(results, build_stats):
    rows = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    report = f"""# Phase41 扩大 5-center 并引入官方 EGNN baseline

## 目的

本阶段把 5-center family 数量扩大，并引入真正模型级 baseline。baseline 不凭空构建，而是调用官方 EGNN 代码。

## Baseline 来源

| baseline | paper | GitHub | source file |
|---|---|---|---|
| Official EGNN | {EGNN_PAPER} | {EGNN_GITHUB} | {EGNN_SOURCE} |

本项目 vendored 文件：

`external_baselines/egnn_official/egnn_clean.py`

## 5-center library

| source | accepted | skipped |
|---|---:|---:|
| CHEMBL5 | {build_stats['build_stats']['CHEMBL5']['accepted']} | {build_stats['build_stats']['CHEMBL5']['skipped']} |
| PUBCHEM5 | {build_stats['build_stats']['PUBCHEM5']['accepted']} | {build_stats['build_stats']['PUBCHEM5']['skipped']} |

Total families: **{build_stats['total']}**

## 对比结果

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{rows}

![Phase41 5-center EGNN baseline](<D:/Postgraduate study/Chiral/Notes/Common representation/phase41_expand_5center_and_egnn_baseline_outputs/phase41_5center_egnn_baseline.png>)

## 解读

Official EGNN 是 E(n)-equivariant 模型 baseline。这里调用其官方 `EGNN` 类，只用原子类型、键类型与 3D 坐标，不加入 signed stereocenter channel。若它在 mirror 或 single-flip 上低于 learned encoder，说明 signed stereocenter channel 对该任务是有效增益。
"""
    (OUT / "PHASE41_5CENTER_EGNN_BASELINE_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=5)
    parser.add_argument("--max-families-per-source", type=int, default=16)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--egnn-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--egnn-hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--egnn-layers", type=int, default=4)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, build_stats = build_5center(args)
    write_jsonl(OUT / "phase41_5center_expanded_library.jsonl", rows)

    results, metrics, histories = [], [], []
    learned_metrics, learned_histories = [], []
    for seed in args.seeds:
        model, history = train_one_dynamic(seed, args, rows)
        learned_histories.extend({"experiment": "learned_signed_5center", **h} for h in history)
        learned_metrics.extend({"experiment": "learned_signed_5center", **m} for m in eval_one_dynamic(model, seed, rows, args))
    results.append(summarize_named("learned_signed_5center", summarize(learned_metrics)))
    metrics.extend(learned_metrics)
    histories.extend(learned_histories)

    egnn_metrics, egnn_histories = [], []
    for seed in args.seeds:
        model, history = train_egnn(seed, args, rows)
        egnn_histories.extend(history)
        egnn_metrics.extend(eval_egnn(model, seed, args, rows))
    results.append(summarize_named("official_egnn_5center", summarize(egnn_metrics)))
    metrics.extend(egnn_metrics)
    histories.extend(egnn_histories)

    write_csv_any(OUT / "phase41_metrics.csv", metrics)
    write_csv_any(OUT / "phase41_history.csv", histories)
    (OUT / "phase41_summary.json").write_text(json.dumps({"results": results, "build_stats": build_stats, "baseline": {"name": "Official EGNN", "paper": EGNN_PAPER, "github": EGNN_GITHUB, "source_file": EGNN_SOURCE}}, indent=2), encoding="utf-8")
    plot(results)
    write_report(results, build_stats)
    print(json.dumps({"out": str(OUT), "results": results, "build_stats": build_stats}, indent=2))


if __name__ == "__main__":
    main()
