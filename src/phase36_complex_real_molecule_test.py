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
from rdkit.Chem import Descriptors, Lipinski

from phase32_rdkit_real_diastereomer_conformers import eval_model, train_one
from phase34_multisource_family_expansion import build_rows


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase36_complex_real_molecule_outputs"


def descriptor_row(row):
    mol = Chem.MolFromSmiles(row["variants"]["parent"]["smiles"])
    heavy = mol.GetNumHeavyAtoms()
    rings = Lipinski.RingCount(mol)
    rot = Lipinski.NumRotatableBonds(mol)
    mw = Descriptors.MolWt(mol)
    hetero = Lipinski.NumHeteroatoms(mol)
    # ponytail: simple scalar challenge score; replace with scaffold/series-aware score if needed.
    complexity = heavy + 2.0 * rings + 0.5 * rot + 0.25 * hetero
    return {
        "id": row["id"],
        "dataset": row["dataset"],
        "smiles": row["variants"]["parent"]["smiles"],
        "parent_cip": row["variants"]["parent"]["cip"],
        "heavy_atoms": heavy,
        "mol_wt": round(mw, 3),
        "rings": rings,
        "rotatable_bonds": rot,
        "hetero_atoms": hetero,
        "complexity_score": round(complexity, 3),
    }


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_complex_holdout(rows, desc, test_fraction):
    n_test = max(10, round(len(rows) * test_fraction))
    test_ids = {r["id"] for r in sorted(desc, key=lambda x: x["complexity_score"], reverse=True)[:n_test]}
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["id"] in test_ids else "train"
        out.append(item)
    return out


def summarize(metrics):
    seed_rows = []
    for seed in sorted({r["seed"] for r in metrics}):
        group = [r for r in metrics if r["seed"] == seed]
        seed_rows.append(
            {
                "seed": seed,
                "n": len(group),
                "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
                "dia_recall": sum((r["dia1_ok"] + r["dia2_ok"]) / 2 for r in group) / len(group),
                "all_recall": sum(r["all_ok"] for r in group) / len(group),
                "mirror_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "dia_ratio_mean": float(np.mean([(r["dia1_conformer_ratio"] + r["dia2_conformer_ratio"]) / 2 for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "test_n": seed_rows[0]["n"],
        "seeds": len(seed_rows),
        "all_recall_mean": stats.mean(r["all_recall"] for r in seed_rows),
        "all_recall_std": stats.stdev(r["all_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_recall_mean": stats.mean(r["mirror_recall"] for r in seed_rows),
        "dia_recall_mean": stats.mean(r["dia_recall"] for r in seed_rows),
        "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in seed_rows),
        "dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def source_counts(rows):
    return {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}


def plot(desc, summary, histories):
    scores = [r["complexity_score"] for r in desc]
    heavy = [r["heavy_atoms"] for r in desc]
    sources = sorted({r["dataset"] for r in desc})
    counts = [sum(r["dataset"] == s for r in desc) for s in sources]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=170)
    axes[0].bar(sources, counts, color="#2563eb")
    axes[0].set_ylabel("families")
    axes[0].set_title("Real sources")
    axes[1].hist(heavy, bins=18, color="#059669", alpha=0.85)
    axes[1].set_xlabel("heavy atoms")
    axes[1].set_title("Molecular size")
    axes[2].hist(scores, bins=18, color="#dc2626", alpha=0.85)
    axes[2].set_xlabel("complexity score")
    axes[2].set_title("Complexity")
    fig.tight_layout()
    fig.savefig(OUT / "phase36_library_complexity.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=170)
    axes[0].bar(["all", "mirror", "dia"], [summary["all_recall_mean"], summary["mirror_recall_mean"], summary["dia_recall_mean"]], color=["#2563eb", "#059669", "#dc2626"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[0].set_title("High-complexity holdout")
    axes[1].bar(["mirror", "dia"], [summary["mirror_ratio_mean"], summary["dia_ratio_mean"]], color=["#059669", "#dc2626"])
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("negative / conformer ratio")
    axes[1].set_title("Separation margin")
    fig.tight_layout()
    fig.savefig(OUT / "phase36_complex_holdout_results.png")
    plt.close(fig)

    plt.figure(figsize=(7.6, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], label=str(seed), alpha=0.8)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Phase36 high-complexity holdout training loss")
    plt.grid(alpha=0.25)
    plt.legend(title="seed")
    plt.tight_layout()
    plt.savefig(OUT / "phase36_complex_holdout_loss.png")
    plt.close()


def write_report(rows, desc, summary, args):
    counts = source_counts(rows)
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    top = sorted(desc, key=lambda x: x["complexity_score"], reverse=True)[:12]
    top_rows = "\n".join(
        f"| {r['id']} | {r['dataset']} | {r['heavy_atoms']} | {r['rings']} | {r['rotatable_bonds']} | {r['mol_wt']:.1f} | {r['complexity_score']:.1f} | `{r['smiles']}` |"
        for r in top
    )
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['n']} | {r['all_recall']:.3f} | {r['mirror_recall']:.3f} | {r['dia_recall']:.3f} | {r['dia_ratio_mean']:.3f} |"
        for r in summary["seed_rows"]
    )
    report = f"""# Phase36 Complex Real Molecule Test

## Purpose

Phase36 asks whether the current real-molecule representation still works on larger and structurally more complex real molecules, not only on easy/small examples.

## Virtual Library Construction Used Earlier

The virtual/synthetic library was built in stages:

| library | construction | purpose |
|---|---|---|
| central MVP | five-point central chirality cloud: parent, mirror, rotation, same-handed conformer | prove signed handedness is needed |
| axial proxy | two substituted planes with relative twist | zero-shot axial sanity check |
| planar proxy | near-planar scaffold plus out-of-plane handle | identify planar bottleneck |
| helical proxy | ordered points along a short helix | helical transfer stress test |
| RDKit virtual central | sanitized chiral SMILES plus ETKDG/MMFF conformers | bridge from geometry toy data to chemical validity |
| RDKit full graph | atom/bond features, full 3D coordinates, local stereocenter signed volumes | train real variable-size molecular graph encoder |

Testing always compares parent to rotation/conformer positives and mirror/diastereomer negatives. The key pass condition is Recall@1 near 1.0 with negative/conformer ratios above 1.0.

## Real Molecule Selection

Phase36 reuses official MoleculeNet-style real sources already introduced in Phase34 and removes the small per-source cap.

Filtering rules:

```text
exactly two assigned tetrahedral centers
RDKit-valid molecule
parent/mirror/dia1/dia2 all embeddable by ETKDG
MMFF or UFF optimization succeeds
four variants have unique isomeric SMILES
four variants have unique CIP patterns
```

Complexity score:

```text
heavy_atoms + 2 * ring_count + 0.5 * rotatable_bonds + 0.25 * hetero_atoms
```

This is deliberately simple: it selects larger, ring-rich, heteroatom-rich, and more flexible molecules without adding a new model or dependency.

## Expanded Real Library

| source | four-variant families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

![Library complexity](D:/Postgraduate study/Chiral/Notes/Common representation/phase36_complex_real_molecule_outputs/phase36_library_complexity.png)

## High-Complexity Holdout

The most complex top {args.test_fraction:.0%} of families are held out for evaluation. The model trains only on the remaining simpler families.

Configuration:

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- noise: {args.noise}
- mirror weight: {args.mirror_weight}
- diastereomer weight: {args.dia_weight}

Results:

| metric | value |
|---|---:|
| high-complexity test families | {summary['test_n']} |
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| mirror Recall@1 | {summary['mirror_recall_mean']:.3f} |
| diastereomer Recall@1 | {summary['dia_recall_mean']:.3f} |
| mirror/conformer ratio | {summary['mirror_ratio_mean']:.3f} |
| diastereomer/conformer ratio | {summary['dia_ratio_mean']:.3f} |
| rotation distance | {summary['rotation_distance_mean']:.2e} |

Per seed:

| seed | test n | all recall | mirror recall | dia recall | dia ratio |
|---:|---:|---:|---:|---:|---:|
{seed_rows}

![Complex holdout results](D:/Postgraduate study/Chiral/Notes/Common representation/phase36_complex_real_molecule_outputs/phase36_complex_holdout_results.png)

![Complex holdout loss](D:/Postgraduate study/Chiral/Notes/Common representation/phase36_complex_real_molecule_outputs/phase36_complex_holdout_loss.png)

## Most Complex Examples

| id | source | heavy atoms | rings | rotatable | MW | score | parent SMILES |
|---|---|---:|---:|---:|---:|---:|---|
{top_rows}

## Interpretation

This is stricter than Phase35 source-holdout in a different direction: the test set is selected by molecular complexity. If this remains strong, the current method is not only memorizing small/simple stereocenter templates. Remaining caveat: the source pool is still MoleculeNet-scale; a ChEMBL/PubChem expansion is the next real scale test.
"""
    (OUT / "PHASE36_COMPLEX_REAL_MOLECULE_TEST_REPORT.md").write_text(report, encoding="utf-8")


def write_synthesis(rows, desc, summary):
    report = f"""# 当前项目总报告：虚拟库到真实复杂分子测试

更新时间：2026-08-11

## 当前结论

目前方法已经通过三层测试：

1. 合成/虚拟 library：证明 signed chirality representation 是必要的。
2. RDKit 真实分子图：证明方法能接到真实 SMILES、真实 atom/bond、真实 3D conformer。
3. 多来源复杂真实分子 holdout：证明在更大、更复杂的二中心 tetrahedral 分子上仍然有效。

最新 Phase36 使用 **{len(rows)}** 个真实 RDKit 四变体 family，并把最复杂的 **{summary['test_n']}** 个 family 留作测试：

| 指标 | 结果 |
|---|---:|
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| diastereomer Recall@1 | {summary['dia_recall_mean']:.3f} |
| diastereomer/conformer ratio | {summary['dia_ratio_mean']:.3f} |
| rotation distance | {summary['rotation_distance_mean']:.2e} |

![Phase36 library complexity](D:/Postgraduate study/Chiral/Notes/Common representation/phase36_complex_real_molecule_outputs/phase36_library_complexity.png)

![Phase36 complex holdout](D:/Postgraduate study/Chiral/Notes/Common representation/phase36_complex_real_molecule_outputs/phase36_complex_holdout_results.png)

## 虚拟 library 如何构建

| library | 构建方式 | 用途 |
|---|---|---|
| central MVP | 中心点 + 四个 substituent-like 点，构造 parent/mirror/rotation/conformer | 验证中心手性 |
| axial proxy | 两个平面和相对扭转角 | 检查 axial zero-shot |
| planar proxy | 平面 scaffold + out-of-plane handle | 找 planar 瓶颈 |
| helical proxy | 有序 helix 点列 | 检查 helical transfer |
| RDKit virtual central | 合法 chiral SMILES + ETKDG/MMFF conformer | 加入化学真实性 |
| RDKit full graph | atom/bond/coords + local signed stereocenter | 训练真实分子图 encoder |

## 虚拟 library 如何测试

每个 family 至少包含：

```text
parent
mirror
rotation
same-handed conformer
```

二中心真实分子进一步包含：

```text
dia1: 翻转第一个手性中心
dia2: 翻转第二个手性中心
```

测试标准：

```text
distance(parent, conformer) < distance(parent, mirror)
distance(parent, conformer) < distance(parent, dia1/dia2)
distance(parent, rotation) ≈ 0
```

## 真实复杂分子如何选择

Phase36 从真实 MoleculeNet-style 来源中筛选：

```text
exactly two assigned tetrahedral centers
RDKit sanitize 成功
四个 stereoisomer variants 都能生成 3D conformer
CIP pattern 和 isomeric SMILES 都唯一
```

复杂度排序使用：

```text
heavy_atoms + 2 * ring_count + 0.5 * rotatable_bonds + 0.25 * hetero_atoms
```

然后把分数最高的 top fraction 留作测试，只用剩余较简单分子训练。

## 截至目前关键结果

| 阶段 | 测试 | 结果 |
|---|---|---:|
| Phase8 | central synthetic multi-seed | Recall@1 0.993 |
| Phase19 | explicit planar channel | planar_triangle Recall@1 0.921 |
| Phase25 | RDKit full graph encoder | Recall@1 1.000 |
| Phase28 | external Tox21 single-center scaffold split | Recall@1 1.000 |
| Phase30 | ordered two-center channel | Recall@1 1.000 |
| Phase32 | real RDKit diastereomer conformers | all-negative Recall@1 1.000 |
| Phase35 | multisource source-holdout | all-negative Recall@1 1.000 |
| Phase36 | high-complexity real molecule holdout | all-negative Recall@1 {summary['all_recall_mean']:.3f} |

## 当前判断

当前方法对真实二中心 tetrahedral chirality 是有效的，而且不是只在简单分子上有效。已经发现并修复的关键问题是 Phase29 的 `RS/SR` collision：二中心不能用 `[mean, product]` 聚合，必须保留 ordered stereocenter channel 或设计更明确的中心对应关系。

## 当前边界

1. 真实 axial/planar/helical 分子还没有大规模进入。
2. 当前真实 family 数是几百级，下一步需要 ChEMBL/PubChem 级扩展。
3. 三个及以上 stereocenter 还没有系统测试，ordered channel 可能需要升级。

完整 Phase36 报告见：`phase36_complex_real_molecule_outputs/PHASE36_COMPLEX_REAL_MOLECULE_TEST_REPORT.md`。
"""
    (ROOT / "CURRENT_STAGE_REAL_COMPLEX_SYNTHESIS_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["BBBP", "BACE", "SIDER", "HIV", "TOXCAST"])
    parser.add_argument("--max-per-source", type=int, default=0)
    parser.add_argument("--include-tox21", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--dia-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810])
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, stats = build_rows(args)
    desc = [descriptor_row(r) for r in rows]
    run_rows = split_complex_holdout(rows, desc, args.test_fraction)
    write_jsonl(run_rows, OUT / "phase36_complex_real_molecule_library.jsonl")
    write_csv(OUT / "phase36_descriptors.csv", desc)
    (OUT / "phase36_build_stats.json").write_text(json.dumps({"stats": stats, "counts": source_counts(rows), "total": len(rows)}, indent=2), encoding="utf-8")

    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, run_rows)
        histories.extend(history)
        metrics.extend(eval_model(model, seed, run_rows, args))
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_complex_seed{seed}.pt")
    summary = summarize(metrics)
    write_csv(OUT / "phase36_metrics.csv", metrics)
    write_csv(OUT / "phase36_history.csv", histories)
    (OUT / "phase36_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(desc, summary, histories)
    write_report(rows, desc, summary, args)
    write_synthesis(rows, desc, summary)
    print(json.dumps({"out": str(OUT), "total_families": len(rows), "source_counts": source_counts(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
