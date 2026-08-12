from __future__ import annotations

import argparse
import csv
import gzip
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
from rdkit import Chem
from tqdm.auto import tqdm

from phase32_rdkit_real_diastereomer_conformers import OUT as PHASE32_OUT
from phase32_rdkit_real_diastereomer_conformers import variant_payload


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase34_multisource_family_expansion_outputs"
DATASETS = {
    "BBBP": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "file": "BBBP.csv",
        "smiles": "smiles",
    },
    "BACE": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        "file": "bace.csv",
        "smiles": "mol",
    },
    "SIDER": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz",
        "file": "sider.csv.gz",
        "smiles": "smiles",
    },
    "HIV": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv",
        "file": "HIV.csv",
        "smiles": "smiles",
    },
    "TOXCAST": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz",
        "file": "toxcast_data.csv.gz",
        "smiles": "smiles",
    },
}


def download_dataset(name):
    OUT.mkdir(exist_ok=True)
    meta = DATASETS[name]
    path = OUT / meta["file"]
    if not path.exists():
        urllib.request.urlretrieve(meta["url"], path)
    return path


def open_text(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def canonical_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def has_two_centers(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)) == 2


def load_candidate_smiles(dataset):
    meta = DATASETS[dataset]
    path = download_dataset(dataset)
    out = []
    seen = set()
    with open_text(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            smiles = row.get(meta["smiles"], "")
            if not smiles:
                continue
            key = canonical_key(smiles)
            if key is None or key in seen:
                continue
            seen.add(key)
            if has_two_centers(smiles):
                out.append(smiles)
    return out


def load_phase32_rows():
    path = PHASE32_OUT / "phase32_real_diastereomer_library.jsonl"
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            item = dict(row)
            item["dataset"] = "TOX21"
            item["source_dataset"] = "TOX21"
            rows.append(item)
    return rows


def build_family(dataset, idx, smiles, seed):
    variants = {}
    for j, variant in enumerate(["parent", "mirror", "dia1", "dia2"]):
        payload = variant_payload(smiles, variant, seed + idx * 101 + j * 17)
        if payload is None:
            return None
        variants[variant] = payload
    if len({v["smiles"] for v in variants.values()}) < 4:
        return None
    if len({v["cip"] for v in variants.values()}) < 4:
        return None
    return {
        "id": f"phase34_{dataset.lower()}_{idx:05d}",
        "source_id": f"{dataset}_{idx:05d}",
        "dataset": dataset,
        "source_dataset": dataset,
        "split": "train",
        "scaffold": "",
        "n_atoms": len(variants["parent"]["atoms"]),
        "n_bonds": len(variants["parent"]["bonds"]),
        "variants": variants,
    }


def build_rows(args):
    rows = load_phase32_rows() if args.include_tox21 else []
    stats = {}
    global_seen = {canonical_key(r["variants"]["parent"]["smiles"]) for r in rows}
    for dataset in args.datasets:
        candidates = load_candidate_smiles(dataset)
        made = 0
        skipped = 0
        for smiles in tqdm(candidates, desc=f"build {dataset} families"):
            key = canonical_key(smiles)
            if key is None or key in global_seen:
                skipped += 1
                continue
            family = build_family(dataset, made, smiles, args.seed + len(rows) * 131)
            if family is None:
                skipped += 1
                continue
            rows.append(family)
            global_seen.add(key)
            made += 1
            if args.max_per_source and made >= args.max_per_source:
                break
        stats[dataset] = {"two_center_candidates": len(candidates), "families_added": made, "skipped": skipped}
    return rows, stats


def split_by_source(rows, test_source):
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = "test" if row["dataset"] == test_source else "train"
        out.append(item)
    return out


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_report(rows, stats, args):
    counts = {}
    for row in rows:
        counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
    count_rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counts.items()))
    stat_rows = "\n".join(
        f"| {k} | {v['two_center_candidates']} | {v['families_added']} | {v['skipped']} |"
        for k, v in sorted(stats.items())
    )
    examples = "\n".join(
        f"| {r['id']} | {r['dataset']} | `{r['variants']['parent']['smiles']}` | {r['variants']['parent']['cip']} | {r['variants']['mirror']['cip']} | {r['variants']['dia1']['cip']} | {r['variants']['dia2']['cip']} |"
        for r in rows[:20]
    )
    report = f"""# Phase34 Multisource Family Expansion

## Purpose

Phase34 expands the real RDKit stereoisomer family library beyond Tox21 by adding MoleculeNet sources from DeepChem's official S3 bucket.

## Sources

| dataset | two-center candidates | families added | skipped |
|---|---:|---:|---:|
{stat_rows}

Existing Phase32 Tox21 families were included: {args.include_tox21}.

## Family Counts

| dataset | real four-variant families |
|---|---:|
{count_rows}

Total families: **{len(rows)}**

## Construction

For each source molecule with exactly two assigned tetrahedral centers:

```text
parent: original chiral tags
mirror: flip both chiral tags
dia1: flip center 1 only
dia2: flip center 2 only
```

Each variant is re-embedded with RDKit ETKDGv3 and optimized with MMFF or UFF. Families are kept only if all four variants produce unique isomeric SMILES and four unique CIP patterns.

## Example Families

| id | dataset | parent SMILES | parent | mirror | dia1 | dia2 |
|---|---|---|---|---|---|---|
{examples}

## Output

- library: `phase34_multisource_real_diastereomer_library.jsonl`
- summary: `phase34_summary.json`

## Interpretation

This phase focuses on expanding the family library rather than retraining every downstream stress test. The next step is source-holdout training on sources with enough strict two-center families, such as BBBP, BACE, SIDER, and ToxCast.
"""
    (OUT / "PHASE34_MULTISOURCE_FAMILY_EXPANSION_REPORT.md").write_text(report, encoding="utf-8")


def plot_counts(rows, stats):
    counts = {}
    for row in rows:
        counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
    plt.figure(figsize=(7.2, 4.0), dpi=170)
    plt.bar(list(counts), [counts[k] for k in counts], color="#2563eb")
    plt.ylabel("real four-variant families")
    plt.title("Phase34 multisource family expansion")
    plt.tight_layout()
    plt.savefig(OUT / "phase34_family_counts.png")
    plt.close()


def append_current_report(n):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase34 Multisource Family Expansion\n" in text:
        return
    addition = f"""

# Phase34 Multisource Family Expansion

Phase34 expanded the real RDKit four-variant stereoisomer family library beyond Tox21 using additional official DeepChem/MoleculeNet sources.

![Phase34 family counts]({(OUT / 'phase34_family_counts.png').as_posix()})

Total real stereoisomer families: **{n}**. Full report: `phase34_multisource_family_expansion_outputs/PHASE34_MULTISOURCE_FAMILY_EXPANSION_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["BBBP", "BACE", "SIDER", "HIV", "TOXCAST"])
    parser.add_argument("--max-per-source", type=int, default=80)
    parser.add_argument("--include-tox21", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--tag", default="phase34")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, stats = build_rows(args)
    write_jsonl(rows, OUT / f"{args.tag}_multisource_real_diastereomer_library.jsonl")
    summary = {
        "datasets": args.datasets,
        "max_per_source": args.max_per_source,
        "total_families": len(rows),
        "stats": stats,
        "counts": {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})},
    }
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_counts(rows, stats)
    write_report(rows, stats, args)
    if args.tag == "phase34":
        append_current_report(len(rows))
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
