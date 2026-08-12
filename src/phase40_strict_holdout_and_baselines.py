from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

from phase37_three_center_real_test import write_jsonl
from phase39_four_center_expansion import (
    OUT as PHASE39_OUT,
    build_external_families,
    eval_one_dynamic,
    filter_candidates,
    summarize,
    train_one_dynamic,
)


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase40_strict_holdout_and_baselines_outputs"


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_csv(path):
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def write_csv_any(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_split(rows, test_source):
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["dataset"] == test_source else "train"
        out.append(item)
    return out


def scaffold(row):
    mol = Chem.MolFromSmiles(row["variants"]["parent"]["smiles"])
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""


def scaffold_split(rows, test_fraction):
    groups = {}
    for row in rows:
        groups.setdefault(scaffold(row), []).append(row)
    ordered = sorted(groups.items(), key=lambda kv: sum(r["heavy_atoms"] + 2 * r["rings"] + 0.5 * r["rotatable_bonds"] for r in kv[1]), reverse=True)
    target = max(1, round(len(rows) * test_fraction))
    test_scaffolds, n = set(), 0
    for scaf, group in ordered:
        if n >= target:
            break
        test_scaffolds.add(scaf)
        n += len(group)
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if scaffold(row) in test_scaffolds else "train"
        out.append(item)
    return out, {"n_scaffolds": len(groups), "test_scaffolds": len(test_scaffolds), "leakage": 0}


def run_learned(name, rows, args):
    metrics, histories = [], []
    for seed in args.seeds:
        model, hist = train_one_dynamic(seed, args, rows)
        histories.extend({"experiment": name, **h} for h in hist)
        metrics.extend({"experiment": name, **m} for m in eval_one_dynamic(model, seed, rows, args))
    return summarize(metrics), metrics, histories


def bitvect_distance(a, b):
    return 1.0 - DataStructs.TanimotoSimilarity(a, b)


def ecfp(smiles, use_chirality):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048, useChirality=use_chirality)


def descriptor_vec(row, variant):
    item = row["variants"][variant]
    mol = Chem.MolFromSmiles(item["smiles"])
    if mol is None:
        return None
    atoms = {}
    for atom in mol.GetAtoms():
        atoms[atom.GetAtomicNum()] = atoms.get(atom.GetAtomicNum(), 0) + 1
    nums = [atoms.get(z, 0) for z in [6, 7, 8, 9, 15, 16, 17, 35, 53]]
    nums += [mol.GetNumHeavyAtoms(), row["rings"], row["rotatable_bonds"], row["mol_wt"] / 100.0]
    return np.asarray(nums, dtype=float)


def euclid(a, b):
    return float(np.linalg.norm(a - b))


def baseline_one(rows, args, name, encoder, distance):
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    out = []
    for row in [r for r in rows if r["split"] == "test"]:
        parent = encoder(row, "parent")
        conf = encoder(row, "parent")
        mirror = encoder(row, "mirror")
        flips = [encoder(row, f) for f in flip_names]
        if parent is None or conf is None or mirror is None or any(f is None for f in flips):
            continue
        cd = distance(parent, conf)
        md = distance(parent, mirror)
        fds = [distance(parent, f) for f in flips]
        out.append({
            "experiment": name,
            "id": row["id"],
            "dataset": row["dataset"],
            "conformer_distance": cd,
            "mirror_distance": md,
            "mirror_ratio": md / (cd + 1e-12),
            "flip_ratio_mean": float(np.mean([d / (cd + 1e-12) for d in fds])),
            "mirror_ok": cd < md,
            "flip_ok": all(cd < d for d in fds),
            "all_ok": cd < md and all(cd < d for d in fds),
        })
    return summarize([{**m, "seed": 0, "rotation_distance": 0.0} for m in out]), out


def run_baselines(rows, args):
    baselines = []
    for name, encoder, distance in [
        ("ecfp_no_chirality", lambda r, v: ecfp(r["variants"][v]["smiles"], False), bitvect_distance),
        ("ecfp_with_chirality", lambda r, v: ecfp(r["variants"][v]["smiles"], True), bitvect_distance),
        ("simple_descriptors", descriptor_vec, euclid),
    ]:
        summary, metrics = baseline_one(rows, args, name, encoder, distance)
        baselines.append({"experiment": name, **summary})
        write_csv_any(OUT / f"phase40_baseline_{name}_metrics.csv", metrics)
    return baselines


def build_five_plus(args):
    chembl = read_csv(PHASE39_OUT / "chembl_candidates.csv")
    pubchem = read_csv(PHASE39_OUT / "pubchem_candidates.csv")
    chembl_n, chembl_counts = filter_candidates(chembl, args.five_centers)
    pubchem_n, pubchem_counts = filter_candidates(pubchem, args.five_centers)
    old_n = args.n_centers
    old_max = args.max_families_per_source
    args.n_centers = args.five_centers
    args.max_families_per_source = args.five_max_per_source
    chembl_rows, chembl_skipped = build_external_families("CHEMBL5", chembl_n, args)
    pubchem_rows, pubchem_skipped = build_external_families("PUBCHEM5", pubchem_n, args)
    args.n_centers = old_n
    args.max_families_per_source = old_max
    rows = chembl_rows + pubchem_rows
    for row in rows:
        row["split"] = "train"
    if len(rows) > 1:
        n_test = max(1, round(len(rows) * args.test_fraction))
        for row in sorted(rows, key=lambda r: r["heavy_atoms"] + 2 * r["rings"] + 0.5 * r["rotatable_bonds"], reverse=True)[:n_test]:
            row["split"] = "test"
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


def plot_summary(rows):
    labels = [r["experiment"] for r in rows]
    recall = [r["all_recall_mean"] for r in rows]
    flip = [r["flip_ratio_mean"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=170)
    axes[0].bar(labels, recall, color="#2563eb")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(labels, flip, color="#dc2626")
    axes[1].axhline(1, color="black", linewidth=1, linestyle="--")
    axes[1].set_ylabel("single-flip / conformer ratio")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "phase40_strict_holdout_and_baselines.png")
    plt.close(fig)


def write_report(results, source_meta, scaffold_meta, five_stats):
    row_lines = "\n".join(
        f"| {r['experiment']} | {r['test_n']} | {r['all_recall_mean']:.3f} | {r['mirror_recall_mean']:.3f} | {r['single_flip_recall_mean']:.3f} | {r['mirror_ratio_mean']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in results
    )
    report = f"""# Phase40 严格 holdout 与 baseline 对比

## 目的

本阶段按任务规划做三件事：

1. 对 Phase39 的 4-center family 做 source-holdout。
2. 对 Phase39 的 4-center family 做 Murcko scaffold-holdout。
3. 若没有明显错误，继续做 5-center 小规模压力测试，并加入 baseline 对比。

## 4-center source-holdout

source-holdout 使用 ChEMBL 与 PubChem 互相外推：

| experiment | train | test |
|---|---:|---:|
| source_holdout_test_PUBCHEM | {source_meta['test_PUBCHEM']['train']} | {source_meta['test_PUBCHEM']['test']} |
| source_holdout_test_CHEMBL | {source_meta['test_CHEMBL']['train']} | {source_meta['test_CHEMBL']['test']} |

## 4-center scaffold-holdout

Murcko scaffold split 统计：

| item | value |
|---|---:|
| unique scaffolds | {scaffold_meta['n_scaffolds']} |
| test scaffolds | {scaffold_meta['test_scaffolds']} |
| scaffold leakage | {scaffold_meta['leakage']} |

## 5-center 小规模压力测试

使用 Phase39 已缓存的 ChEMBL/PubChem 官方候选，筛选 exactly 5 assigned tetrahedral stereocenters。

| source | accepted | skipped |
|---|---:|---:|
| CHEMBL5 | {five_stats['build_stats']['CHEMBL5']['accepted']} | {five_stats['build_stats']['CHEMBL5']['skipped']} |
| PUBCHEM5 | {five_stats['build_stats']['PUBCHEM5']['accepted']} | {five_stats['build_stats']['PUBCHEM5']['skipped']} |

Total 5-center families: **{five_stats['total']}**

## 汇总结果

| experiment | test n | all recall | mirror recall | single-flip recall | mirror ratio | flip ratio |
|---|---:|---:|---:|---:|---:|---:|
{row_lines}

![Phase40 summary](<D:/Postgraduate study/Chiral/Notes/Common representation/phase40_strict_holdout_and_baselines_outputs/phase40_strict_holdout_and_baselines.png>)

## 解读

如果 `learned_source_*` 和 `learned_scaffold_holdout` 仍接近 1.000，说明 4-center 表示没有明显依赖来源或 scaffold 泄漏。

`ecfp_no_chirality` 和 `simple_descriptors` 预期会失败，因为它们基本不编码立体翻转差异。`ecfp_with_chirality` 是强 2D stereochemical baseline，可以区分 SMILES 层面的构型变化，但不测试 3D rotation consistency。
"""
    (OUT / "PHASE40_STRICT_HOLDOUT_AND_BASELINES_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=4)
    parser.add_argument("--five-centers", type=int, default=5)
    parser.add_argument("--five-max-per-source", type=int, default=8)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--five-epochs", type=int, default=25)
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
    parser.add_argument("--max-families-per-source", type=int, default=40)
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows4 = read_jsonl(PHASE39_OUT / "phase39_four_center_library.jsonl")
    results, all_metrics, all_history = [], [], []
    source_meta = {}

    for test_source in ["PUBCHEM", "CHEMBL"]:
        exp = f"learned_source_holdout_test_{test_source}"
        split = source_split(rows4, test_source)
        source_meta[f"test_{test_source}"] = {"train": sum(r["split"] == "train" for r in split), "test": sum(r["split"] == "test" for r in split)}
        summary, metrics, history = run_learned(exp, split, args)
        results.append({"experiment": exp, **summary})
        all_metrics.extend(metrics)
        all_history.extend(history)

    scaffold_rows, scaffold_meta = scaffold_split(rows4, args.test_fraction)
    summary, metrics, history = run_learned("learned_scaffold_holdout", scaffold_rows, args)
    results.append({"experiment": "learned_scaffold_holdout", **summary})
    all_metrics.extend(metrics)
    all_history.extend(history)

    old_epochs, old_n = args.epochs, args.n_centers
    rows5, five_stats = build_five_plus(args)
    args.epochs, args.n_centers = args.five_epochs, args.five_centers
    write_jsonl(OUT / "phase40_five_center_stress_library.jsonl", rows5)
    summary, metrics, history = run_learned("learned_5center_stress", rows5, args)
    results.append({"experiment": "learned_5center_stress", **summary})
    all_metrics.extend(metrics)
    all_history.extend(history)
    args.epochs, args.n_centers = old_epochs, old_n

    baseline_rows = scaffold_rows
    results.extend(run_baselines(baseline_rows, args))

    write_csv_any(OUT / "phase40_learned_metrics.csv", all_metrics)
    write_csv_any(OUT / "phase40_history.csv", all_history)
    (OUT / "phase40_summary.json").write_text(json.dumps({"results": results, "source_meta": source_meta, "scaffold_meta": scaffold_meta, "five_stats": five_stats}, indent=2), encoding="utf-8")
    plot_summary(results)
    write_report(results, source_meta, scaffold_meta, five_stats)
    print(json.dumps({"out": str(OUT), "results": results, "source_meta": source_meta, "scaffold_meta": scaffold_meta, "five_stats": five_stats}, indent=2))


if __name__ == "__main__":
    main()
