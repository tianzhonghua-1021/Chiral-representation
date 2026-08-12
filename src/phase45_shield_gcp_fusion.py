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
OUT = ROOT / "phase45_shield_gcp_fusion_outputs"
GCPNET_REPO = ROOT / "external_baselines" / "GCPNet_official_repo"
PHASE43 = ROOT / "phase43_gcpnet_official_baseline_outputs" / "phase43_summary.json"

sys.path.insert(0, str(GCPNET_REPO))
from src.models.components import ScalarVector, localize  # noqa: E402
from src.models.components.gcpnet import GCP  # noqa: E402


METHOD_NAME = "SHIELD-GCP"
METHOD_FULL = "Signed Handedness-Informed Equivariant Local-frame Descriptor with GCP"
GCPNET_GITHUB = "https://github.com/BioinfoMachineLearning/GCPNet"


def pack_graphs(graphs, atom_dim=119):
    hs, coords, edges, center_orders, batch = [], [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, _etype, orders) in enumerate(graphs):
        h = torch.zeros((len(z), atom_dim), dtype=torch.float32)
        h[torch.arange(len(z)), torch.tensor(z).clamp(max=atom_dim - 1)] = 1.0
        hs.append(h)
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        center_orders.append(torch.tensor(orders + offset, dtype=torch.long))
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
    return h, x, edge_index, torch.stack(center_orders), batch_t, len(graphs)


def signed_stereo(coords, center_orders):
    local = coords[center_orders]
    normal = torch.cross(local[:, :, 1] - local[:, :, 0], local[:, :, 2] - local[:, :, 0], dim=-1)
    handle = local[:, :, 4] - local[:, :, 1:4].mean(dim=2)
    signed = (normal * handle).sum(dim=-1)
    scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
    return torch.tanh(signed / scale)


class SHIELDGCP(torch.nn.Module):
    def __init__(self, hidden=64, vector_hidden=8, out_dim=32, layers=2, n_centers=5, stereo_scale=1.5):
        super().__init__()
        self.input_gcp = GCP((119, 1), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid"))
        self.layers = torch.nn.ModuleList(
            [GCP((hidden, vector_hidden), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid")) for _ in range(layers)]
        )
        self.stereo_scale = torch.nn.Parameter(torch.tensor(float(stereo_scale)))
        self.out = torch.nn.Linear(hidden + vector_hidden + n_centers, out_dim)

    def forward(self, h, x, edge_index, center_orders, batch, n_graphs):
        frames = localize(x, edge_index)
        rep = ScalarVector(h, x.unsqueeze(1))
        rep = self.input_gcp(rep, edge_index, frames, node_inputs=True)
        for layer in self.layers:
            rep = layer(rep, edge_index, frames, node_inputs=True)
        node = torch.cat([rep.scalar, torch.linalg.norm(rep.vector, dim=-1)], dim=-1)
        pooled = torch.zeros((n_graphs, node.shape[-1]), dtype=node.dtype, device=node.device)
        pooled.index_add_(0, batch, node)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(node.device)
        stereo = signed_stereo(x, center_orders) * self.stereo_scale
        return torch.nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


class SHIELDGCPWithExplicitTail(SHIELDGCP):
    def forward(self, h, x, edge_index, center_orders, batch, n_graphs):
        z = super().forward(h, x, edge_index, center_orders, batch, n_graphs)
        stereo = signed_stereo(x, center_orders) * self.stereo_scale
        return torch.nn.functional.normalize(torch.cat([z, stereo], dim=-1), dim=-1)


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
    cls = SHIELDGCPWithExplicitTail if args.explicit_tail else SHIELDGCP
    model = cls(args.hidden, args.vector_hidden, args.out_dim, args.layers, args.n_centers, args.stereo_scale)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    for epoch in tqdm(range(args.epochs), desc=f"SHIELD-GCP 5-center seed {seed}"):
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
        history.append({"experiment": "shield_gcp_5center", "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_one(model, seed, args, rows, noise=None):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    variants = ["parent", "mirror", *flip_names, "rot", "conf"]
    use_noise = args.noise if noise is None else noise
    encoded = {v: encode(model, [graph_arrays(r, v, rng, use_noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        fds = [float(np.linalg.norm(parent - encoded[v][i])) for v in flip_names]
        item = {
            "experiment": "shield_gcp_5center",
            "seed": seed,
            "id": row["id"],
            "dataset": row["dataset"],
            "noise": use_noise,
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


def previous_results():
    rows = []
    for path in [PHASE41_OUT / "phase41_summary.json", ROOT / "phase42_schnet_gcpnet_baselines_outputs" / "phase42_summary.json", PHASE43]:
        if path.exists():
            for row in json.loads(path.read_text(encoding="utf-8")).get("results", []):
                if row["experiment"] not in {r["experiment"] for r in rows}:
                    rows.append(row)
    return rows


def plot(results):
    labels = [r["experiment"].replace("_", "\n") for r in results]
    recall = [r["all_recall_mean"] for r in results]
    mirror = [r["mirror_ratio_mean"] for r in results]
    flip = [r["flip_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=170)
    colors = ["#2563eb" if "learned" in r["experiment"] else "#dc2626" if r["all_recall_mean"] == 0 else "#059669" if "gcp_core" in r["experiment"] else "#7c3aed" for r in results]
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
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase45_shield_gcp_baseline_comparison.png")
    plt.close(fig)


def write_report(results, summary, noise_results, args):
    rows = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    noise_rows = "\n".join(
        f"| {r['noise']} | {r['all_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} | {r['rotation_distance_mean']:.2e} |"
        for r in noise_results
    )
    report = f"""# Phase45 {METHOD_NAME} 融合 representation 报告

## 方法命名

**{METHOD_NAME}** = **{METHOD_FULL}**

中文名：**手性符号保护的 GCP 局部框架表示**。

这个名字强调 representation，而不是只强调模型层：它把你的 `center-wise signed handedness` 作为显式 stereochemical channel，接到 GCPNet 的 complete local-frame geometric representation 上。

## 针对的问题

GCPNet 的优势是 local frame 表达能力强，但缺陷是：

1. 不显式告诉模型哪个 stereocenter 发生了翻转。
2. 输出 embedding 难以解释到 center-wise R/S 或 signed volume。
3. 在非常具体的 stereoisomer family retrieval 中，local frame 学到了什么不容易定位。

你的方法的优势是：

1. 显式 center-wise signed local geometry。
2. 可解释：能知道 mirror 或 single-flip 改变了哪些中心。
3. 对 central tetrahedral chirality 的 inductive bias 很强。

SHIELD-GCP 的融合逻辑：

```text
RDKit 3D conformer + full molecular graph
→ official GCPNet GCP local-frame layers
→ molecule-level GCP geometry embedding
→ center-wise signed stereochemical vector
→ concat / normalize
→ SHIELD-GCP representation
```

## 训练设置

| item | value |
|---|---:|
| dataset | Phase41 5-center expanded library |
| train/test | 24 / 8 families |
| epochs | {args.epochs} |
| seeds | {", ".join(map(str, args.seeds))} |
| batch size | {args.batch_size} |
| hidden scalar dim | {args.hidden} |
| hidden vector dim | {args.vector_hidden} |
| GCP layers | {args.layers} |
| explicit signed tail | {args.explicit_tail} |
| initial stereo scale | {args.stereo_scale} |

## baseline 对比

![Phase45 SHIELD-GCP comparison](<D:/Postgraduate study/Chiral/Notes/Common representation/phase45_shield_gcp_fusion_outputs/phase45_shield_gcp_baseline_comparison.png>)

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{rows}

## 噪声稳定性

| conformer noise | all recall | mirror ratio | flip ratio | rotation distance |
|---:|---:|---:|---:|---:|
{noise_rows}

## 当前结论

在当前 5-center expanded test 上，SHIELD-GCP 的 all-negative Recall@1 = **{summary['all_recall_mean']:.3f}**，mirror ratio = **{summary['mirror_ratio_mean']:.3f}**，flip ratio = **{summary['flip_ratio_mean']:.3f}**。

如果它的 ratio 超过 official GCP core，说明显式 signed stereochemistry channel 在 GCP local frame 之外提供了额外分离度；如果 recall 同为 1.000，则优势主要体现在 margin/separation，而不是二分类式通过率。

## 文件

| 内容 | 路径 |
|---|---|
| Phase45 脚本 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase45_shield_gcp_fusion.py` |
| summary JSON | `D:/Postgraduate study/Chiral/Notes/Common representation/phase45_shield_gcp_fusion_outputs/phase45_summary.json` |
| metrics CSV | `D:/Postgraduate study/Chiral/Notes/Common representation/phase45_shield_gcp_fusion_outputs/phase45_shield_gcp_metrics.csv` |
| report | `D:/Postgraduate study/Chiral/Notes/Common representation/phase45_shield_gcp_fusion_outputs/PHASE45_SHIELD_GCP_FUSION_REPORT_CN.md` |

## 来源

- GCPNet official GitHub: {GCPNET_GITHUB}
"""
    (OUT / "PHASE45_SHIELD_GCP_FUSION_REPORT_CN.md").write_text(report, encoding="utf-8")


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
    parser.add_argument("--noise-scan", nargs="+", type=float, default=[0.04, 0.08, 0.12])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--stereo-scale", type=float, default=1.5)
    parser.add_argument("--no-explicit-tail", action="store_false", dest="explicit_tail")
    parser.set_defaults(explicit_tail=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = read_jsonl(PHASE41_OUT / "phase41_5center_expanded_library.jsonl")
    metrics, histories, trained = [], [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        trained.append((seed, model))
        histories.extend(history)
        metrics.extend(eval_one(model, seed, args, rows))
    summary = {"experiment": "shield_gcp_5center", **summarize(metrics)}
    noise_results = []
    for noise in args.noise_scan:
        noise_metrics = []
        for seed, model in trained:
            noise_metrics.extend(eval_one(model, seed, args, rows, noise=noise))
        noise_results.append({"experiment": f"shield_gcp_noise_{noise}", "noise": noise, **summarize(noise_metrics)})
    results = previous_results() + [summary]
    write_csv_any(OUT / "phase45_shield_gcp_metrics.csv", metrics)
    write_csv_any(OUT / "phase45_shield_gcp_history.csv", histories)
    write_csv_any(OUT / "phase45_shield_gcp_noise_metrics.csv", noise_results)
    plot(results)
    payload = {
        "method": {"name": METHOD_NAME, "full_name": METHOD_FULL},
        "summary": summary,
        "noise_results": noise_results,
        "results": results,
        "official_gcpnet": GCPNET_GITHUB,
    }
    (OUT / "phase45_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(results, summary, noise_results, args)
    print(json.dumps({"out": str(OUT), "summary": summary, "noise_results": noise_results}, indent=2))


if __name__ == "__main__":
    main()
