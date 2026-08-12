from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger

from phase37_three_center_real_test import OUT as PHASE37_OUT
from phase37_three_center_real_test import build_family, split_complex, train_one, eval_one, summarize, write_csv, write_jsonl


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase38_chembl_pubchem_expansion_outputs"


def url_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_chembl(args):
    cache = OUT / "chembl_candidates.csv"
    if cache.exists() and not args.refresh:
        return list(csv.DictReader(cache.open(encoding="utf-8")))
    rows, offset = [], 0
    while len(rows) < args.chembl_max_records:
        query = urllib.parse.urlencode(
            {
                "limit": args.chembl_page_size,
                "offset": offset,
                "molecule_structures__canonical_smiles__isnull": "false",
            }
        )
        data = url_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?{query}")
        for mol in data.get("molecules", []):
            struct = mol.get("molecule_structures") or {}
            smi = struct.get("canonical_smiles")
            if smi:
                rows.append({"source": "CHEMBL", "id": mol.get("molecule_chembl_id", ""), "smiles": smi})
                if len(rows) >= args.chembl_max_records:
                    break
        if not data.get("page_meta", {}).get("next"):
            break
        offset += args.chembl_page_size
        time.sleep(args.sleep)
    write_csv(cache, rows)
    return rows


def pubchem_post(cids):
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/IsomericSMILES,CanonicalSMILES,MolecularWeight/CSV"
    data = urllib.parse.urlencode({"cid": ",".join(map(str, cids))}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8")
    return list(csv.DictReader(text.splitlines()))


def fetch_pubchem(args):
    cache = OUT / "pubchem_candidates.csv"
    if cache.exists() and not args.refresh:
        return list(csv.DictReader(cache.open(encoding="utf-8")))
    rows = []
    start = args.pubchem_cid_start
    while start <= args.pubchem_cid_end and len(rows) < args.pubchem_max_records:
        stop = min(args.pubchem_cid_end, start + args.pubchem_chunk_size - 1)
        try:
            for row in pubchem_post(range(start, stop + 1)):
                smi = row.get("IsomericSMILES") or row.get("CanonicalSMILES") or row.get("SMILES") or row.get("ConnectivitySMILES")
                if smi:
                    rows.append({"source": "PUBCHEM", "id": row.get("CID", ""), "smiles": smi})
                    if len(rows) >= args.pubchem_max_records:
                        break
        except Exception:
            pass
        start = stop + 1
        time.sleep(args.sleep)
    write_csv(cache, rows)
    return rows


def center_count(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False))


def filter_candidates(rows, n_centers):
    out, seen = [], set()
    counts = {}
    for row in rows:
        smi = row["smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key in seen:
            continue
        seen.add(key)
        n = center_count(smi)
        counts[n] = counts.get(n, 0) + 1
        if n == n_centers:
            out.append(row)
    return out, counts


def build_external_families(source, candidates, args):
    rows, skipped = [], 0
    for row in candidates:
        fam = build_family(source, len(rows), row["smiles"], args.seed + len(rows) * 131, args.n_centers)
        if fam is None:
            skipped += 1
            continue
        fam["source_id"] = f"{source}_{row.get('id', len(rows))}"
        rows.append(fam)
        if args.max_families_per_source and len(rows) >= args.max_families_per_source:
            break
    return rows, skipped


def load_phase37_rows():
    path = PHASE37_OUT / "phase37_three_center_library.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def plot_counts(rows, summary):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=170)
    axes[0].bar(list(counts), list(counts.values()), color="#2563eb")
    axes[0].set_ylabel("3-center families")
    axes[0].set_title("Phase38 source expansion")
    axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(["all", "mirror", "flip"], [summary["all_recall_mean"], summary["mirror_recall_mean"], summary["single_flip_recall_mean"]], color=["#2563eb", "#059669", "#dc2626"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Recall@1")
    axes[1].set_title("Holdout result")
    fig.tight_layout()
    fig.savefig(OUT / "phase38_source_and_results.png")
    plt.close(fig)


def write_report(rows, chembl_counts, pubchem_counts, build_stats, summary, args):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['n']} | {r['all_recall']:.3f} | {r['mirror_recall']:.3f} | {r['single_flip_recall']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in summary["seed_rows"]
    )
    report = f"""# Phase38 ChEMBL/PubChem 级真实来源扩展

## 目的

Phase37 证明三中心真实 MoleculeNet-style family 可行。Phase38 开始引入更大级别外部来源：

- ChEMBL：EBI ChEMBL web services molecule endpoint
- PubChem：NCBI PubChem PUG-REST compound property endpoint

这一步不是下载全库，而是用官方 API 取可复现候选池，筛 exactly 3 assigned tetrahedral stereocenters，再复用 Phase37 的五变体测试。

## 候选来源

| source | API 策略 |
|---|---|
| ChEMBL | 分页读取 `molecule.json`，优先按分子量降序，取 canonical SMILES |
| PubChem | 批量 CID 查询 `IsomericSMILES,CanonicalSMILES,MolecularWeight` |

ChEMBL center-count 分布：`{chembl_counts}`

PubChem center-count 分布：`{pubchem_counts}`

## Family 构建规则

```text
exactly 3 assigned tetrahedral centers
parent / mirror / flip1 / flip2 / flip3 全部可生成 RDKit ETKDG conformer
MMFF 或 UFF 优化成功
variant 的 isomeric SMILES 和 CIP pattern 唯一
```

外部 family 构建统计：

| source | accepted | skipped |
|---|---:|---:|
| CHEMBL | {build_stats['CHEMBL']['accepted']} | {build_stats['CHEMBL']['skipped']} |
| PUBCHEM | {build_stats['PUBCHEM']['accepted']} | {build_stats['PUBCHEM']['skipped']} |

## 合并后的训练库

默认保留 Phase37 的 160 个三中心 MoleculeNet-style family，再加入 ChEMBL/PubChem family。

| source | families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

## 测试方式

按复杂度 top {args.test_fraction:.0%} 做 holdout，只用剩余 family 训练。

训练配置：

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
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

![Phase38 source and result](<D:/Postgraduate study/Chiral/Notes/Common representation/phase38_chembl_pubchem_expansion_outputs/phase38_source_and_results.png>)

## 解释

Phase38 的意义是把数据来源从 MoleculeNet 小任务扩展到 ChEMBL/PubChem 级官方大库接口。当前仍是 API 抽样，不是全库枚举；如果结果稳定，下一步再扩大 ChEMBL 页数和 PubChem CID 范围。
"""
    (OUT / "PHASE38_CHEMBL_PUBCHEM_EXPANSION_REPORT.md").write_text(report, encoding="utf-8")

    current = ROOT / "CURRENT_STAGE_REAL_COMPLEX_SYNTHESIS_REPORT.md"
    if current.exists():
        text = current.read_text(encoding="utf-8")
        addition = f"""

## Phase38：ChEMBL/PubChem 级真实来源扩展

Phase38 通过官方 API 引入 ChEMBL 和 PubChem 候选池，筛 exactly 3 assigned tetrahedral stereocenters，并复用 Phase37 的 `parent / mirror / flip1 / flip2 / flip3` 测试。

| 指标 | 结果 |
|---|---:|
| total 3-center families | {len(rows)} |
| holdout test families | {summary['test_n']} |
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| single-flip Recall@1 | {summary['single_flip_recall_mean']:.3f} |
| single-flip/conformer ratio | {summary['flip_ratio_mean']:.3f} |

![Phase38 source and result](<D:/Postgraduate study/Chiral/Notes/Common representation/phase38_chembl_pubchem_expansion_outputs/phase38_source_and_results.png>)

完整报告：`phase38_chembl_pubchem_expansion_outputs/PHASE38_CHEMBL_PUBCHEM_EXPANSION_REPORT.md`。
"""
        if "## Phase38：ChEMBL/PubChem 级真实来源扩展" not in text:
            current.write_text(text + addition, encoding="utf-8")


def write_report_clean(rows, chembl_counts, pubchem_counts, build_stats, summary, args):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['n']} | {r['all_recall']:.3f} | {r['mirror_recall']:.3f} | {r['single_flip_recall']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in summary["seed_rows"]
    )
    report = f"""# Phase38 ChEMBL/PubChem 级真实来源扩展

## 目的

Phase38 把三中心手性 family 的来源从本地 MoleculeNet-style 文件，扩展到更大的官方外部来源：

- ChEMBL：通过 EBI ChEMBL web services 的 molecule endpoint 获取 canonical SMILES。
- PubChem：通过 NCBI PubChem PUG-REST 获取 CID 对应的 IsomericSMILES / CanonicalSMILES。

本阶段仍然不是全库下载，而是官方 API 抽样：先筛选 exactly 3 assigned tetrahedral stereocenters，再复用 Phase37 的五变体 representation。

## 候选过滤

ChEMBL center-count 分布：`{chembl_counts}`

PubChem center-count 分布：`{pubchem_counts}`

## Family 构建规则

```text
exactly 3 assigned tetrahedral centers
parent / mirror / flip1 / flip2 / flip3 都能生成 RDKit ETKDG conformer
MMFF 或 UFF 优化成功
variant 的 isomeric SMILES 和 CIP pattern 唯一
```

| source | accepted | skipped |
|---|---:|---:|
| CHEMBL | {build_stats['CHEMBL']['accepted']} | {build_stats['CHEMBL']['skipped']} |
| PUBCHEM | {build_stats['PUBCHEM']['accepted']} | {build_stats['PUBCHEM']['skipped']} |

## 合并后的训练库

默认保留 Phase37 的 160 个三中心 MoleculeNet-style family，再加入 ChEMBL/PubChem family。

| source | families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

## 训练与评估

测试集按复杂度 top {args.test_fraction:.0%} holdout，只用剩余 family 训练。

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- mirror weight: {args.mirror_weight}
- single-flip weight: {args.flip_weight}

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

![Phase38 source and result](<D:/Postgraduate study/Chiral/Notes/Common representation/phase38_chembl_pubchem_expansion_outputs/phase38_source_and_results.png>)

## 当前解释

如果外部 family accepted 数量较少，说明当前抽样窗口内 exactly 3 assigned tetrahedral stereocenters 的真实分子不多，下一步应扩大 ChEMBL page 数和 PubChem CID 范围。

如果 Recall@1 继续稳定为 1.000，并且 mirror/single-flip 距离远高于 conformer 距离，说明当前 representation 对真实复杂三中心分子仍然能保持旋转不变、镜像/非对映异构体可分。
"""
    (OUT / "PHASE38_CHEMBL_PUBCHEM_EXPANSION_REPORT.md").write_text(report, encoding="utf-8")

    current = ROOT / "CURRENT_STAGE_REAL_COMPLEX_SYNTHESIS_REPORT.md"
    if current.exists():
        text = current.read_text(encoding="utf-8")
        addition = f"""

## Phase38：ChEMBL/PubChem 级真实来源扩展

Phase38 通过官方 API 引入 ChEMBL 和 PubChem 候选池，筛选 exactly 3 assigned tetrahedral stereocenters，并复用 Phase37 的 `parent / mirror / flip1 / flip2 / flip3` 测试。

| 指标 | 结果 |
|---|---:|
| total 3-center families | {len(rows)} |
| holdout test families | {summary['test_n']} |
| all-negative Recall@1 | {summary['all_recall_mean']:.3f} +/- {summary['all_recall_std']:.3f} |
| single-flip Recall@1 | {summary['single_flip_recall_mean']:.3f} |
| single-flip/conformer ratio | {summary['flip_ratio_mean']:.3f} |

![Phase38 source and result](<D:/Postgraduate study/Chiral/Notes/Common representation/phase38_chembl_pubchem_expansion_outputs/phase38_source_and_results.png>)

完整报告：`phase38_chembl_pubchem_expansion_outputs/PHASE38_CHEMBL_PUBCHEM_EXPANSION_REPORT.md`。
"""
        marker = "## Phase38：ChEMBL/PubChem 级真实来源扩展"
        if marker not in text:
            current.write_text(text + addition, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=3)
    parser.add_argument("--chembl-max-records", type=int, default=2500)
    parser.add_argument("--chembl-page-size", type=int, default=500)
    parser.add_argument("--pubchem-cid-start", type=int, default=1)
    parser.add_argument("--pubchem-cid-end", type=int, default=20000)
    parser.add_argument("--pubchem-chunk-size", type=int, default=500)
    parser.add_argument("--pubchem-max-records", type=int, default=20000)
    parser.add_argument("--max-families-per-source", type=int, default=40)
    parser.add_argument("--include-phase37", action="store_true", default=True)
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
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    chembl, pubchem = fetch_chembl(args), fetch_pubchem(args)
    chembl_3, chembl_counts = filter_candidates(chembl, args.n_centers)
    pubchem_3, pubchem_counts = filter_candidates(pubchem, args.n_centers)
    chembl_rows, chembl_skipped = build_external_families("CHEMBL", chembl_3, args)
    pubchem_rows, pubchem_skipped = build_external_families("PUBCHEM", pubchem_3, args)
    rows = (load_phase37_rows() if args.include_phase37 else []) + chembl_rows + pubchem_rows
    rows = split_complex(rows, args.test_fraction)
    write_jsonl(OUT / "phase38_three_center_chembl_pubchem_library.jsonl", rows)
    build_stats = {
        "CHEMBL": {"accepted": len(chembl_rows), "skipped": chembl_skipped},
        "PUBCHEM": {"accepted": len(pubchem_rows), "skipped": pubchem_skipped},
    }
    (OUT / "phase38_build_stats.json").write_text(json.dumps({"chembl_counts": chembl_counts, "pubchem_counts": pubchem_counts, "build_stats": build_stats, "total": len(rows)}, indent=2), encoding="utf-8")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        histories.extend(history)
        metrics.extend(eval_one(model, seed, rows, args))
    summary = summarize(metrics)
    write_csv(OUT / "phase38_metrics.csv", metrics)
    write_csv(OUT / "phase38_history.csv", histories)
    (OUT / "phase38_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_counts(rows, summary)
    write_report_clean(rows, chembl_counts, pubchem_counts, build_stats, summary, args)
    print(json.dumps({"out": str(OUT), "families": len(rows), "build_stats": build_stats, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
