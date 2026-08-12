from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem, RDLogger
from tqdm import tqdm

from phase37_three_center_real_test import (
    ThreeCenterEncoder,
    build_family,
    graph_arrays,
    loss_fn,
    pack_graphs,
    write_csv,
    write_jsonl,
)


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase39_four_center_expansion_outputs"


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
        return list(csv.DictReader(r.read().decode("utf-8").splitlines()))


def fetch_pubchem(args):
    cache = OUT / "pubchem_candidates.csv"
    if cache.exists() and not args.refresh:
        return list(csv.DictReader(cache.open(encoding="utf-8")))
    rows, start = [], args.pubchem_cid_start
    while start <= args.pubchem_cid_end and len(rows) < args.pubchem_max_records:
        stop = min(args.pubchem_cid_end, start + args.pubchem_chunk_size - 1)
        try:
            for row in pubchem_post(range(start, stop + 1)):
                smi = row.get("IsomericSMILES") or row.get("CanonicalSMILES") or row.get("SMILES") or row.get("ConnectivitySMILES")
                if smi:
                    rows.append({"source": "PUBCHEM", "id": row.get("CID", ""), "smiles": smi})
                    if len(rows) >= args.pubchem_max_records:
                        break
        except Exception as e:
            print(f"skip PubChem CID {start}-{stop}: {e}")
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
    out, seen, counts = [], set(), {}
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key in seen:
            continue
        seen.add(key)
        n = center_count(row["smiles"])
        counts[n] = counts.get(n, 0) + 1
        if n == n_centers:
            out.append(row)
    return out, counts


def build_external_families(source, candidates, args):
    rows, skipped = [], 0
    for row in tqdm(candidates, desc=f"build {source} {args.n_centers}-center"):
        fam = build_family(source, len(rows), row["smiles"], args.seed + len(rows) * 131, args.n_centers)
        if fam is None:
            skipped += 1
            continue
        fam["source_id"] = f"{source}_{row.get('id', len(rows))}"
        rows.append(fam)
        if args.max_families_per_source and len(rows) >= args.max_families_per_source:
            break
    return rows, skipped


def split_holdout(rows, test_fraction):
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


def batch(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def train_one_dynamic(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = ThreeCenterEncoder(args.hidden, args.layers, args.out_dim, args.n_centers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    flip_names = [f"flip{i}" for i in range(1, args.n_centers + 1)]
    for epoch in tqdm(range(args.epochs), desc=f"Phase39 {args.n_centers}-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch(train_rows, idx, "conf", rng, args.noise)))
            negs = [model(*pack_graphs(batch(train_rows, idx, v, rng, args.noise))) for v in ["mirror"] + flip_names]
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_one_dynamic(model, seed, rows, args):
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
            "seed": seed,
            "id": row["id"],
            "dataset": row["dataset"],
            "parent_cip": row["variants"]["parent"]["cip"],
            "mirror_cip": row["variants"]["mirror"]["cip"],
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


def plot(rows, summary):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=170)
    axes[0].bar(list(counts), list(counts.values()), color="#2563eb")
    axes[0].set_ylabel("4-center families")
    axes[0].set_title("Phase39 source expansion")
    axes[1].bar(["all", "mirror", "flip"], [summary["all_recall_mean"], summary["mirror_recall_mean"], summary["single_flip_recall_mean"]], color=["#2563eb", "#059669", "#dc2626"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Recall@1")
    axes[1].set_title("High-complexity holdout")
    fig.tight_layout()
    fig.savefig(OUT / "phase39_four_center_results.png")
    plt.close(fig)


def write_report(rows, chembl_counts, pubchem_counts, build_stats, summary, args):
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})}
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['n']} | {r['all_recall']:.3f} | {r['mirror_recall']:.3f} | {r['single_flip_recall']:.3f} | {r['flip_ratio_mean']:.3f} |"
        for r in summary["seed_rows"]
    )
    report = f"""# Phase39 四中心真实分子扩大测试

## 目的

Phase39 把真实分子测试从 exactly 3 assigned tetrahedral stereocenters 扩大到 exactly 4 assigned tetrahedral stereocenters。核心问题是：ordered stereocenter channel 在更高阶手性组合下，是否仍能区分整体 mirror 和任意 single-center flip。

## 候选来源

ChEMBL center-count 分布：`{chembl_counts}`

PubChem center-count 分布：`{pubchem_counts}`

| source | accepted | skipped |
|---|---:|---:|
| CHEMBL | {build_stats['CHEMBL']['accepted']} | {build_stats['CHEMBL']['skipped']} |
| PUBCHEM | {build_stats['PUBCHEM']['accepted']} | {build_stats['PUBCHEM']['skipped']} |

## Family 规则

```text
exactly 4 assigned tetrahedral centers
parent / mirror / flip1 / flip2 / flip3 / flip4
每个 variant 都需要 RDKit ETKDG conformer
MMFF 或 UFF 优化成功
isomeric SMILES 和 CIP pattern 唯一
```

## 合并库

| source | families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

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

![Phase39 results](<D:/Postgraduate study/Chiral/Notes/Common representation/phase39_four_center_expansion_outputs/phase39_four_center_results.png>)
"""
    (OUT / "PHASE39_FOUR_CENTER_EXPANSION_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-centers", type=int, default=4)
    parser.add_argument("--chembl-max-records", type=int, default=5000)
    parser.add_argument("--chembl-page-size", type=int, default=500)
    parser.add_argument("--pubchem-cid-start", type=int, default=500000)
    parser.add_argument("--pubchem-cid-end", type=int, default=508000)
    parser.add_argument("--pubchem-chunk-size", type=int, default=500)
    parser.add_argument("--pubchem-max-records", type=int, default=8000)
    parser.add_argument("--max-families-per-source", type=int, default=40)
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
    chembl_n, chembl_counts = filter_candidates(chembl, args.n_centers)
    pubchem_n, pubchem_counts = filter_candidates(pubchem, args.n_centers)
    chembl_rows, chembl_skipped = build_external_families("CHEMBL", chembl_n, args)
    pubchem_rows, pubchem_skipped = build_external_families("PUBCHEM", pubchem_n, args)
    rows = split_holdout(chembl_rows + pubchem_rows, args.test_fraction)
    build_stats = {
        "CHEMBL": {"accepted": len(chembl_rows), "skipped": chembl_skipped},
        "PUBCHEM": {"accepted": len(pubchem_rows), "skipped": pubchem_skipped},
    }
    write_jsonl(OUT / "phase39_four_center_library.jsonl", rows)
    (OUT / "phase39_build_stats.json").write_text(json.dumps({"chembl_counts": chembl_counts, "pubchem_counts": pubchem_counts, "build_stats": build_stats, "total": len(rows)}, indent=2), encoding="utf-8")
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one_dynamic(seed, args, rows)
        histories.extend(history)
        metrics.extend(eval_one_dynamic(model, seed, rows, args))
    summary = summarize(metrics)
    write_csv(OUT / "phase39_metrics.csv", metrics)
    write_csv(OUT / "phase39_history.csv", histories)
    (OUT / "phase39_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(rows, summary)
    write_report(rows, chembl_counts, pubchem_counts, build_stats, summary, args)
    print(json.dumps({"out": str(OUT), "families": len(rows), "build_stats": build_stats, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
