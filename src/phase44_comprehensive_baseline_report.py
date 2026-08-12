from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phase1_central_mvp import invariant_representation, mirror, pairwise_distances, signed_volume, tetrahedron


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase44_comprehensive_baseline_outputs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_results():
    phase2 = read_json(ROOT / "phase2_baseline_outputs" / "baseline_metrics.json")
    phase40 = read_json(ROOT / "phase40_strict_holdout_and_baselines_outputs" / "phase40_summary.json")["results"]
    phase43 = read_json(ROOT / "phase43_gcpnet_official_baseline_outputs" / "phase43_summary.json")["results"]
    rows = []
    for row in phase40 + phase43:
        if row["experiment"] not in {r["experiment"] for r in rows}:
            rows.append(row)
    return phase2, rows


def plot_cloud(ax, coords, title, color):
    ax.scatter(coords[1:, 0], coords[1:, 1], coords[1:, 2], s=55, color=color)
    ax.scatter([coords[0, 0]], [coords[0, 1]], [coords[0, 2]], s=85, color="#111827", marker="x")
    for i in range(1, len(coords)):
        ax.plot([coords[0, 0], coords[i, 0]], [coords[0, 1], coords[i, 1]], [coords[0, 2], coords[i, 2]], color="#6b7280", lw=1)
        ax.text(coords[i, 0], coords[i, 1], coords[i, 2], f"L{i}", fontsize=8)
    ax.set_title(title)
    ax.set_axis_off()
    ax.view_init(elev=18, azim=35)


def make_virtual_schematics():
    fig = plt.figure(figsize=(13, 8), dpi=170)
    parent = tetrahedron(np.array([1.0, 1.18, 1.36, 1.55]))
    mir = mirror(parent)
    ax1 = fig.add_subplot(2, 4, 1, projection="3d")
    ax2 = fig.add_subplot(2, 4, 2, projection="3d")
    plot_cloud(ax1, parent, "central parent", "#2563eb")
    plot_cloud(ax2, mir, "central mirror", "#dc2626")

    axial = np.array([[-1.2, 0, 0], [1.2, 0, 0], [-1.9, 0.8, 0.45], [-1.9, -0.8, -0.45], [1.9, 0.8, -0.45], [1.9, -0.8, 0.45]])
    axial_m = axial.copy()
    axial_m[:, 2] *= -1
    ax3 = fig.add_subplot(2, 4, 3, projection="3d")
    ax4 = fig.add_subplot(2, 4, 4, projection="3d")
    ax3.scatter(axial[:, 0], axial[:, 1], axial[:, 2], s=45, color="#059669")
    ax4.scatter(axial_m[:, 0], axial_m[:, 1], axial_m[:, 2], s=45, color="#dc2626")
    for ax, title in [(ax3, "axial parent"), (ax4, "axial mirror")]:
        ax.plot([-1.2, 1.2], [0, 0], [0, 0], color="#111827", lw=2)
        ax.set_title(title)
        ax.set_axis_off()
        ax.view_init(elev=18, azim=35)

    planar = np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [0.35, 0.15, 0.9]])
    planar_m = planar.copy()
    planar_m[:, 2] *= -1
    helix = np.array([[np.cos(i * 0.9), np.sin(i * 0.9), (i - 2) * 0.35] for i in range(5)])
    helix_m = helix.copy()
    helix_m[:, 0] *= -1
    for j, (pts, title, color) in enumerate(
        [(planar, "planar parent", "#7c3aed"), (planar_m, "planar mirror", "#dc2626"), (helix, "helical parent", "#0891b2"), (helix_m, "helical mirror", "#dc2626")],
        start=5,
    ):
        ax = fig.add_subplot(2, 4, j, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=45, color=color)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#6b7280", lw=1)
        ax.set_title(title)
        ax.set_axis_off()
        ax.view_init(elev=18, azim=35)
    fig.suptitle("Virtual chiral library schematics: parent vs mirror", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "phase44_virtual_library_schematics.png")
    plt.close(fig)


def make_representation_examples():
    parent = tetrahedron(np.array([1.0, 1.18, 1.36, 1.55]))
    mir = mirror(parent)
    dp, dm = pairwise_distances(parent), pairwise_distances(mir)
    explicit_parent = invariant_representation(parent)
    explicit_mirror = invariant_representation(mir)
    z = np.load(ROOT / "phase21_representation_export_outputs" / "phase21_vectors_phase19.npz")
    learned_parent = z["central_skewed_parent"][0]
    learned_mirror = z["central_skewed_mirror"][0]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=170)
    im0 = axes[0, 0].imshow(dp, cmap="Blues")
    axes[0, 0].set_title("parent distance matrix")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)
    im1 = axes[0, 1].imshow(dm, cmap="Blues")
    axes[0, 1].set_title("mirror distance matrix")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)
    im2 = axes[0, 2].imshow(np.abs(dp - dm), cmap="Reds")
    axes[0, 2].set_title("|distance delta|")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    axes[1, 0].bar(["parent", "mirror"], [signed_volume(parent), signed_volume(mir)], color=["#2563eb", "#dc2626"])
    axes[1, 0].set_title("signed volume scalar")
    axes[1, 0].axhline(0, color="black", lw=1)
    axes[1, 1].plot(explicit_parent[:7], marker="o", label="parent")
    axes[1, 1].plot(explicit_mirror[:7], marker="o", label="mirror")
    axes[1, 1].set_title("explicit vector preview")
    axes[1, 1].legend()
    axes[1, 2].plot(learned_parent[:10], marker="o", label="parent")
    axes[1, 2].plot(learned_mirror[:10], marker="o", label="mirror")
    axes[1, 2].set_title("learned embedding preview")
    axes[1, 2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "phase44_representation_examples.png")
    plt.close(fig)
    return {
        "distance_parent": dp.round(4).tolist(),
        "distance_mirror": dm.round(4).tolist(),
        "signed_volume_parent": signed_volume(parent),
        "signed_volume_mirror": signed_volume(mir),
        "explicit_parent_preview": explicit_parent[:7].round(6).tolist(),
        "explicit_mirror_preview": explicit_mirror[:7].round(6).tolist(),
        "phase19_parent_preview": learned_parent[:10].round(6).tolist(),
        "phase19_mirror_preview": learned_mirror[:10].round(6).tolist(),
    }


def plot_model_architecture():
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=170)
    ax.axis("off")
    rows = [
        ("Distance-only", "3D coordinates -> pairwise distances -> classifier", "No orientation sign"),
        ("Signed encoder", "local center order -> signed volume -> graph/MLP embedding", "Mirror-sensitive"),
        ("ECFP", "isomeric SMILES -> Morgan fingerprint", "2D stereochemical bits"),
        ("SchNet", "Z, coordinates -> distance filters -> scalar pooling", "Official SchNetPack"),
        ("EGNN", "node/edge features + coordinates -> equivariant message passing", "Official EGNN"),
        ("GCPNet core", "node scalars + vectors -> local frames -> GCP layers -> pooling", "Official GCP layer"),
    ]
    y = np.linspace(0.88, 0.12, len(rows))
    for yi, (name, flow, note) in zip(y, rows):
        ax.text(0.02, yi, name, fontsize=11, weight="bold", va="center")
        ax.annotate("", xy=(0.42, yi), xytext=(0.23, yi), arrowprops=dict(arrowstyle="->", lw=1.4, color="#374151"))
        ax.text(0.45, yi, flow, fontsize=10, va="center")
        ax.text(0.88, yi, note, fontsize=9, va="center", ha="right", color="#4b5563")
    ax.set_title("Baseline model / representation pathways", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "phase44_model_architecture_summary.png")
    plt.close(fig)


def plot_baselines(results, phase2):
    selected_names = [
        "learned_source_holdout_test_PUBCHEM",
        "learned_source_holdout_test_CHEMBL",
        "learned_scaffold_holdout",
        "learned_5center_stress",
        "ecfp_no_chirality",
        "ecfp_with_chirality",
        "simple_descriptors",
        "learned_signed_5center",
        "official_egnn_5center",
        "official_schnet_5center",
        "official_gcp_core_5center",
    ]
    rows = [r for name in selected_names for r in results if r["experiment"] == name]
    labels = [r["experiment"].replace("_", "\n") for r in rows]
    recall = [r["all_recall_mean"] for r in rows]
    ratio = [min(r["flip_ratio_mean"], 120) for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), dpi=170)
    colors = ["#2563eb" if "learned" in r["experiment"] else "#059669" if "gcp" in r["experiment"] else "#dc2626" if r["all_recall_mean"] == 0 else "#7c3aed" for r in rows]
    axes[0].bar(labels, recall, color=colors)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[0].set_title("Baseline recall: what passes the chiral retrieval test")
    axes[1].bar(labels, ratio, color=colors)
    axes[1].axhline(1, color="black", linestyle="--", lw=1)
    axes[1].set_ylabel("flip/conformer ratio (clipped at 120)")
    axes[1].set_title("Distance separation: >1 means chirality change is farther than conformer noise")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase44_baseline_comprehensive_results.png")
    plt.close(fig)

    gates = {
        "distance_only_accuracy": phase2["distance_only"]["test_accuracy"],
        "signed_volume_accuracy": phase2["signed_volume"]["test_accuracy"],
        "distance_plus_signed_volume_accuracy": phase2["distance_plus_signed_volume"]["test_accuracy"],
    }
    fig, ax = plt.subplots(figsize=(7, 4), dpi=170)
    ax.bar(list(gates), list(gates.values()), color=["#dc2626", "#2563eb", "#059669"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Virtual central-chirality sanity baselines")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(OUT / "phase44_virtual_baseline_gates.png")
    plt.close(fig)
    return rows


def fmt_vec(values):
    return ", ".join(f"{v:.4f}" for v in values)


def write_report(results, phase2, rep):
    rows = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    report = f"""# Phase44 baseline 全面测试与阶段总结报告

更新时间：2026-08-11

## 本阶段做了什么

本阶段没有重新跑大规模训练，而是把已有 baseline 测试推进成一份统一可读的结果包：汇总 Phase2/40/41/42/43 的 baseline，补充虚拟库示意图、模型结构示意图、representation 示例矩阵/向量，以及一张综合 baseline 对比图。

输出目录：

```text
D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs
```

## 虚拟库如何构建

最早的 synthetic central chirality MVP 只构建中心手性，不引入轴手性、平面手性或螺旋手性训练。每个 family 使用一个四面体中心：

```text
parent:  中心原子 + 四个不同长度/方向的取代基
mirror:  对 parent 做镜像反射
rot:     对 parent 做随机 3D 旋转和平移
conf:    对 parent 做小幅构象噪声
```

关键 gate：

| gate | result |
|---|---:|
| family-level leakage | {phase2['family_level_leakage']} |
| distance-only mirror classification | {phase2['distance_only']['test_accuracy']:.3f} |
| signed-volume oracle | {phase2['signed_volume']['test_accuracy']:.3f} |
| distance + signed-volume | {phase2['distance_plus_signed_volume']['test_accuracy']:.3f} |
| explicit mirror separation ratio | {phase2['separation']['explicit_representation_mirror_separation_ratio']:.3e} |

![Virtual library schematics](<D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_virtual_library_schematics.png>)

图中 central/axial/planar/helical 只是不同手性结构的几何示意。当前主线训练与真实分子测试主要集中在 central tetrahedral chirality；早期 planar/helical 仍是探索性 proxy，不作为当前真实分子结论的核心证据。

## 模型测试如何进行

每个测试都遵循同一个 retrieval 逻辑：

```text
parent 与 conf/rot 应该近
parent 与 mirror/flip 应该远
all-negative Recall@1 = parent 是否比所有负样本更接近自己的 conf
mirror ratio = mirror_distance / conformer_distance
flip ratio = single_flip_distance / conformer_distance
```

![Model architecture summary](<D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_model_architecture_summary.png>)

模型来源：

| baseline | 来源 | 本项目如何调用 |
|---|---|---|
| distance-only | 几何距离矩阵基线 | pairwise distance vector |
| signed-volume oracle | 手性体积符号基线 | local tetrahedral signed volume |
| ECFP no chirality | RDKit Morgan fingerprint | `useChirality=False` |
| ECFP with chirality | RDKit Morgan fingerprint | `useChirality=True` |
| simple descriptors | RDKit descriptors | atom counts + rings + rotatable bonds + MW |
| official EGNN | https://github.com/vgsatorras/egnn | vendored `egnn_clean.py` |
| official SchNet | https://github.com/atomistic-machine-learning/schnetpack | minimal adapter from SchNetPack `schnet.py` |
| official GCPNet core | https://github.com/BioinfoMachineLearning/GCPNet | cloned repo, direct import `src.models.components.gcpnet.GCP` |

## representation 具体是什么样

下面的图展示了同一 synthetic central family 的 parent/mirror 表示差异：

![Representation examples](<D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_representation_examples.png>)

观察重点：

1. parent 与 mirror 的 pairwise distance matrix 完全相同，所以 distance-only baseline 必然无法区分镜像。
2. signed volume 在镜像后变号，因此可以作为 central chirality 的最小显式信号。
3. learned embedding 与 GCP-like/GCP core 表示不再只是距离矩阵，而是学习到 mirror-sensitive 的向量空间。

示例数值：

```text
signed_volume(parent) = {rep['signed_volume_parent']:.6f}
signed_volume(mirror) = {rep['signed_volume_mirror']:.6f}

explicit_parent_preview = [{fmt_vec(rep['explicit_parent_preview'])}]
explicit_mirror_preview = [{fmt_vec(rep['explicit_mirror_preview'])}]

phase19_learned_parent_preview = [{fmt_vec(rep['phase19_parent_preview'])}]
phase19_learned_mirror_preview = [{fmt_vec(rep['phase19_mirror_preview'])}]
```

## baseline 对比结果

![Comprehensive baseline results](<D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_baseline_comprehensive_results.png>)

![Virtual baseline gates](<D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_virtual_baseline_gates.png>)

详细表：

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{rows}

## 每一种测试用了什么

| 测试 | 数据 | 目的 | 包含的 baseline |
|---|---|---|---|
| Phase2 synthetic gate | 4000 train / 500 test synthetic central families | 验证 distance-only 是否 chance，signed-volume 是否 perfect | distance-only, signed-volume, distance+signed |
| Phase40 source-holdout | 4-center ChEMBL/PubChem 互相外推 | 检查来源泄漏与跨来源泛化 | learned signed encoder |
| Phase40 scaffold-holdout | 4-center Murcko scaffold split，leakage=0 | 检查 scaffold 外推 | learned signed encoder, ECFP, descriptors |
| Phase40 5-center stress | 16 个 5-center family | 小规模多中心压力测试 | learned signed encoder |
| Phase41 expanded 5-center | 32 个 5-center family | 扩大 5-center 并加入模型级 baseline | learned signed encoder, official EGNN |
| Phase42 SchNet | 同一 5-center expanded test | 测试 distance-filter scalar GNN | official SchNet |
| Phase43 GCPNet core | 同一 5-center expanded test | 测试 geometry-complete local-frame GCP 层 | official GCPNet core |

## 当前结论

1. distance-only 在虚拟中心手性上为 0.500，说明镜像 pair 的距离矩阵本身不含手性符号。
2. signed-volume oracle 为 1.000，说明 central tetrahedral chirality 的最小必要信号是有符号的局部体积/取向。
3. ECFP with chirality 可以区分 SMILES 层面的立体差异，但它不是 3D learned representation，也不检验 rotation consistency。
4. official EGNN 与 official SchNet 在当前 5-center stereoisomer retrieval 上失败，说明普通 equivariant/distance-filter GNN 在没有明确取向信号时不够。
5. official GCPNet core 达到 1.000，且 mirror/flip ratio 很高，说明 complete local frame 是与手性 representation 高度相关的结构。
6. 当前 learned signed encoder 仍是最可解释、最稳定的项目主线；GCPNet core 是目前最强的官方模型级 baseline。

## 文件索引

| 内容 | 路径 |
|---|---|
| Phase44 脚本 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_report.py` |
| Phase44 报告 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/PHASE44_COMPREHENSIVE_BASELINE_REPORT_CN.md` |
| 虚拟库示意图 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_virtual_library_schematics.png` |
| representation 示例图 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_representation_examples.png` |
| 模型结构示意图 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_model_architecture_summary.png` |
| baseline 综合结果图 | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_baseline_comprehensive_results.png` |
| baseline 汇总 JSON | `D:/Postgraduate study/Chiral/Notes/Common representation/phase44_comprehensive_baseline_outputs/phase44_summary.json` |

## 外部来源

- GCPNet official GitHub: https://github.com/BioinfoMachineLearning/GCPNet
- EGNN official GitHub: https://github.com/vgsatorras/egnn
- SchNetPack official GitHub: https://github.com/atomistic-machine-learning/schnetpack
"""
    (OUT / "PHASE44_COMPREHENSIVE_BASELINE_REPORT_CN.md").write_text(report, encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    phase2, all_results = load_results()
    make_virtual_schematics()
    rep = make_representation_examples()
    plot_model_architecture()
    selected = plot_baselines(all_results, phase2)
    write_report(selected, phase2, rep)
    (OUT / "phase44_summary.json").write_text(
        json.dumps({"phase2": phase2, "results": selected, "representation_example": rep}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(OUT), "n_results": len(selected)}, indent=2))


if __name__ == "__main__":
    main()
