from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from external_baselines.schnetpack_official.schnet_minimal import SchNet
from phase37_three_center_real_test import graph_arrays, loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase41_expand_5center_and_egnn_baseline import OUT as PHASE41_OUT


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase42_schnet_gcpnet_baselines_outputs"

SCHNET_GITHUB = "https://github.com/atomistic-machine-learning/schnetpack"
SCHNET_SOURCE = "https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/representation/schnet.py"
SCHNET_PAPER = "SchNet: continuous-filter convolutional neural networks for molecules and materials, NeurIPS 2017 / J. Chem. Phys. 2018"

GCPNET_GITHUB = "https://github.com/BioinfoMachineLearning/GCPNet"
GCPNET_SOURCE = "https://github.com/BioinfoMachineLearning/GCPNet/blob/main/src/models/components/gcpnet.py"
GCPNET_PAPER = "Geometry-complete perceptron networks for 3D molecular graphs, Bioinformatics 2024"


def dependency_status():
    deps = ["torch_geometric", "torch_scatter", "omegaconf", "torchtyping", "typeguard"]
    return {name: importlib.util.find_spec(name) is not None for name in deps}


def pack_schnet(graphs):
    zs, coords, edges, batch = [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, _etype, _orders) in enumerate(graphs):
        zs.append(torch.tensor(z, dtype=torch.long))
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        if len(edge):
            edges.append(torch.tensor(edge + offset, dtype=torch.long))
        batch.extend([gid] * len(z))
        offset += len(z)
    return (
        torch.cat(zs),
        torch.cat(coords),
        torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long),
        torch.tensor(batch, dtype=torch.long),
        len(graphs),
    )


class SchNetPool(torch.nn.Module):
    def __init__(self, hidden=64, out_dim=32, interactions=3, n_rbf=32, cutoff=5.0):
        super().__init__()
        self.schnet = SchNet(hidden, interactions, n_rbf, cutoff)
        self.out = torch.nn.Linear(hidden, out_dim)

    def forward(self, z, coords, edge_index, batch, n_graphs):
        h = self.schnet(z, coords, edge_index)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        return torch.nn.functional.normalize(self.out(pooled / counts), dim=-1)


def batch(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_schnet(graphs)).cpu().numpy()


def train_schnet(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = SchNetPool(args.hidden, args.out_dim, args.schnet_interactions, args.schnet_rbf, args.schnet_cutoff)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    for epoch in tqdm(range(args.epochs), desc=f"official SchNet 5-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_schnet(batch(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_schnet(batch(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_schnet(batch(train_rows, idx, "conf", rng, args.noise)))
            negs = [model(*pack_schnet(batch(train_rows, idx, v, rng, args.noise))) for v in ["mirror"] + flip_names]
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"experiment": "official_schnet_5center", "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_schnet(model, seed, args, rows):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    variants = ["parent", "mirror", *flip_names, "rot", "conf"]
    encoded = {v: encode(model, [graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        fds = [float(np.linalg.norm(parent - encoded[v][i])) for v in flip_names]
        item = {
            "experiment": "official_schnet_5center",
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
        out.append(item)
    return out


def load_phase41_results():
    path = PHASE41_OUT / "phase41_summary.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["results"]


def plot(results):
    labels = [r["experiment"] for r in results]
    recall = [r["all_recall_mean"] for r in results]
    flip = [r["flip_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=170)
    axes[0].bar(labels, recall, color=["#2563eb", "#7c3aed", "#059669"][: len(labels)])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, flip, color=["#2563eb", "#7c3aed", "#059669"][: len(labels)])
    axes[1].axhline(1, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("single-flip / conformer ratio")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT / "phase42_schnet_gcpnet_baselines.png")
    plt.close(fig)


def write_report(results, dep_status):
    rows = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    deps = "\n".join(f"| {k} | {v} |" for k, v in dep_status.items())
    report = f"""# Phase42 SchNet 与 GCPNet baseline

## 目的

本阶段继续引入模型级 baseline：SchNet 和 GCPNet。SchNet baseline 已完成运行；GCPNet 官方代码已定位，但当前 Python 环境缺少其核心依赖，因此不伪造运行结果。

## Baseline 来源

| baseline | paper | GitHub | source |
|---|---|---|---|
| SchNet / SchNetPack | {SCHNET_PAPER} | {SCHNET_GITHUB} | {SCHNET_SOURCE} |
| GCPNet | {GCPNET_PAPER} | {GCPNET_GITHUB} | {GCPNET_SOURCE} |

SchNet 本地 vendored adapter：

`external_baselines/schnetpack_official/schnet_minimal.py`

GCPNet 官方运行依赖检查：

| dependency | available |
|---|---:|
{deps}

由于 `torch_geometric` / `torch_scatter` 等依赖当前不可用，Phase42 未运行官方 GCPNet baseline；此前的 `GCPNet-like` 结果只能作为项目内部参考，不作为官方 GCPNet baseline 计入本表。

## 对比结果

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{rows}

![Phase42 baselines](<D:/Postgraduate study/Chiral/Notes/Common representation/phase42_schnet_gcpnet_baselines_outputs/phase42_schnet_gcpnet_baselines.png>)

## 解读

SchNet 是基于 interatomic distances 的 continuous-filter convolution baseline；它不包含 signed stereocenter channel。若其 mirror/single-flip recall 低，说明单纯距离过滤和标量聚合不足以完成当前 stereoisomer representation 任务。

GCPNet 是更接近目标方向的 geometry-complete baseline，但必须在官方依赖环境中运行，下一步需要单独创建 GCPNet conda 环境或安装 PyG/torch_scatter 后再接入。
"""
    (OUT / "PHASE42_SCHNET_GCPNET_BASELINES_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--schnet-interactions", type=int, default=3)
    parser.add_argument("--schnet-rbf", type=int, default=32)
    parser.add_argument("--schnet-cutoff", type=float, default=5.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = read_jsonl(PHASE41_OUT / "phase41_5center_expanded_library.jsonl")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_schnet(seed, args, rows)
        histories.extend(history)
        metrics.extend(eval_schnet(model, seed, args, rows))
    schnet_summary = {"experiment": "official_schnet_5center", **summarize(metrics)}
    results = load_phase41_results() + [schnet_summary]
    dep_status = dependency_status()
    write_csv_any(OUT / "phase42_schnet_metrics.csv", metrics)
    write_csv_any(OUT / "phase42_schnet_history.csv", histories)
    (OUT / "phase42_summary.json").write_text(json.dumps({"results": results, "gcpnet_dependency_status": dep_status, "baselines": {"schnet": {"paper": SCHNET_PAPER, "github": SCHNET_GITHUB, "source": SCHNET_SOURCE}, "gcpnet": {"paper": GCPNET_PAPER, "github": GCPNET_GITHUB, "source": GCPNET_SOURCE}}}, indent=2), encoding="utf-8")
    plot(results)
    write_report(results, dep_status)
    print(json.dumps({"out": str(OUT), "results": results, "gcpnet_dependency_status": dep_status}, indent=2))


if __name__ == "__main__":
    main()
