from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from phase37_three_center_real_test import graph_arrays, loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase41_expand_5center_and_egnn_baseline import OUT as PHASE41_OUT


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase43_gcpnet_official_baseline_outputs"
GCPNET_REPO = ROOT / "external_baselines" / "GCPNet_official_repo"
GCPNET_GITHUB = "https://github.com/BioinfoMachineLearning/GCPNet"
GCPNET_SOURCE = "https://github.com/BioinfoMachineLearning/GCPNet/blob/main/src/models/components/gcpnet.py"
GCPNET_PAPER = "Geometry-complete SE(3)-Equivariant Perceptron Networks, Bioinformatics 2024"

sys.path.insert(0, str(GCPNET_REPO))
from src.models.components import ScalarVector, localize  # noqa: E402
from src.models.components.gcpnet import GCP  # noqa: E402


def pack_graphs(graphs, atom_dim=119):
    hs, coords, edges, batch = [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, _etype, _orders) in enumerate(graphs):
        h = torch.zeros((len(z), atom_dim), dtype=torch.float32)
        h[torch.arange(len(z)), torch.tensor(z).clamp(max=atom_dim - 1)] = 1.0
        hs.append(h)
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        if len(edge):
            edges.append(torch.tensor(edge + offset, dtype=torch.long))
        batch.extend([gid] * len(z))
        offset += len(z)
    h = torch.cat(hs)
    x = torch.cat(coords)
    batch_t = torch.tensor(batch, dtype=torch.long)
    centers = torch.zeros((len(graphs), 3), dtype=torch.float32)
    centers.index_add_(0, batch_t, x)
    counts = torch.bincount(batch_t, minlength=len(graphs)).float().unsqueeze(-1)
    x = x - centers[batch_t] / counts[batch_t]
    edge_index = torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long)
    return h, x, edge_index, batch_t, len(graphs)


class OfficialGCPCorePool(torch.nn.Module):
    def __init__(self, hidden=64, vector_hidden=8, out_dim=32, layers=2):
        super().__init__()
        self.input_gcp = GCP((119, 1), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid"))
        self.layers = torch.nn.ModuleList(
            [GCP((hidden, vector_hidden), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid")) for _ in range(layers)]
        )
        self.out = torch.nn.Linear(hidden + vector_hidden, out_dim)

    def forward(self, h, x, edge_index, batch, n_graphs):
        frames = localize(x, edge_index)
        rep = ScalarVector(h, x.unsqueeze(1))
        rep = self.input_gcp(rep, edge_index, frames, node_inputs=True)
        for layer in self.layers:
            rep = layer(rep, edge_index, frames, node_inputs=True)
        node = torch.cat([rep.scalar, torch.linalg.norm(rep.vector, dim=-1)], dim=-1)
        pooled = torch.zeros((n_graphs, node.shape[-1]), dtype=node.dtype, device=node.device)
        pooled.index_add_(0, batch, node)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(node.device)
        return torch.nn.functional.normalize(self.out(pooled / counts), dim=-1)


def make_batch(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def train_one(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = OfficialGCPCorePool(args.hidden, args.vector_hidden, args.out_dim, args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    for epoch in tqdm(range(args.epochs), desc=f"official GCP core 5-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(make_batch(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(make_batch(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(make_batch(train_rows, idx, "conf", rng, args.noise)))
            negs = [model(*pack_graphs(make_batch(train_rows, idx, v, rng, args.noise))) for v in ["mirror"] + flip_names]
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"experiment": "official_gcp_core_5center", "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_one(model, seed, args, rows):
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
            "experiment": "official_gcp_core_5center",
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


def load_previous_results():
    out = []
    for path in [
        PHASE41_OUT / "phase41_summary.json",
        ROOT / "phase42_schnet_gcpnet_baselines_outputs" / "phase42_summary.json",
    ]:
        if path.exists():
            for row in json.loads(path.read_text(encoding="utf-8")).get("results", []):
                if row["experiment"] not in {r["experiment"] for r in out}:
                    out.append(row)
    return out


def plot(results):
    labels = [r["experiment"].replace("_", "\n") for r in results]
    recall = [r["all_recall_mean"] for r in results]
    mirror = [r["mirror_ratio_mean"] for r in results]
    flip = [r["flip_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=170)
    colors = ["#2563eb", "#7c3aed", "#059669", "#dc2626"][: len(labels)]
    axes[0].bar(labels, recall, color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[1].bar(labels, mirror, color=colors)
    axes[1].axhline(1, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("mirror / conformer distance")
    axes[2].bar(labels, flip, color=colors)
    axes[2].axhline(1, color="black", linestyle="--", linewidth=1)
    axes[2].set_ylabel("single-flip / conformer distance")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase43_gcpnet_official_baseline_comparison.png")
    plt.close(fig)


def write_report(results, summary, args):
    rows = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    report = f"""# Phase43 官方 GCPNet baseline 阶段报告

## 本阶段做了什么

1. 重新按 GCPNet 官方仓库和 `environment.yaml` 搭建独立 conda 环境：`gcpnet_official`。
2. 克隆官方代码到 `external_baselines/GCPNet_official_repo`。
3. 修正 Windows/CPU 下的关键版本：`python=3.9`、`pytorch=1.12.1 cpu`、`pyg=2.1.0 cpu`、`pytorch-lightning=1.7.7`、`torchmetrics=0.10.0`、`torchtyping=0.1.4`。
4. 完成官方模块导入检查：`src.models.components.gcpnet.GCP` 可以直接导入。
5. 在现有 Phase41 的 5-center family library 上训练一个最小官方 GCP 核心层 baseline。

## Baseline 来源

| baseline | 论文/方法 | GitHub | 本地调用 |
|---|---|---|---|
| Official GCPNet core | {GCPNET_PAPER} | {GCPNET_GITHUB} | `src.models.components.gcpnet.GCP` |

说明：这里没有跑官方蛋白任务的 Lightning pipeline，而是直接调用官方 `GCP` 层作为 molecular representation encoder 的核心。外层 pooling/head 是本项目的最小适配层，用来对齐前面 SchNet/EGNN 的相同 contrastive representation 评估。

## 训练设置

| item | value |
|---|---:|
| dataset | Phase41 5-center expanded library |
| epochs | {args.epochs} |
| seeds | {", ".join(map(str, args.seeds))} |
| batch size | {args.batch_size} |
| hidden scalar dim | {args.hidden} |
| hidden vector dim | {args.vector_hidden} |
| GCP layers after input | {args.layers} |
| noise | {args.noise} |
| mirror/flip weight | {args.mirror_weight} / {args.flip_weight} |

## 结果对比

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{rows}

![Phase43 GCPNet official baseline](<D:/Postgraduate study/Chiral/Notes/Common representation/phase43_gcpnet_official_baseline_outputs/phase43_gcpnet_official_baseline_comparison.png>)

## 如何看这些指标

`all recall` 表示同一 family 内，parent 到 conformer/rotation 应该近，parent 到 mirror/single-flip 应该远；越接近 1 越好。

`mirror ratio` 和 `flip ratio` 是负样本距离除以 conformer 距离；大于 1 表示模型把手性改变看得比构象扰动更远。

当前官方 GCP core 的阶段结果：all recall = **{summary['all_recall_mean']:.3f}**，mirror recall = **{summary['mirror_recall_mean']:.3f}**，single-flip recall = **{summary['single_flip_recall_mean']:.3f}**。

## 当前判断

官方 GCPNet 的完整环境已经在 Windows CPU 下跑通到核心模块导入。这个 baseline 不是“凭空构建”的 GNN，而是直接调用官方 GCPNet 仓库的 `GCP` 层；为了适配本项目的小分子 stereochemistry task，只加了必要的 batch/pooling/head。

如果该结果明显优于 SchNet/EGNN，说明 geometry-complete local frame 对手性 representation 是有效信号；如果仍低于我们自己的 signed-volume encoder，则说明仅靠官方 GCP core 还需要更贴近分子图任务的 message passing/edge embedding 才能充分利用多中心翻转信息。
"""
    (OUT / "PHASE43_GCPNET_OFFICIAL_BASELINE_REPORT_CN.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--vector-hidden", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = read_jsonl(PHASE41_OUT / "phase41_5center_expanded_library.jsonl")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        histories.extend(history)
        metrics.extend(eval_one(model, seed, args, rows))
    summary = {"experiment": "official_gcp_core_5center", **summarize(metrics)}
    results = load_previous_results() + [summary]

    write_csv_any(OUT / "phase43_gcpnet_official_metrics.csv", metrics)
    write_csv_any(OUT / "phase43_gcpnet_official_history.csv", histories)
    (OUT / "phase43_summary.json").write_text(
        json.dumps(
            {
                "official_source": {"paper": GCPNET_PAPER, "github": GCPNET_GITHUB, "source": GCPNET_SOURCE},
                "env": "gcpnet_official",
                "summary": summary,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(results)
    write_report(results, summary, args)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
