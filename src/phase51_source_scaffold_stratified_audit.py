from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import REAL_LIBS


ROOT = Path(__file__).resolve().parent
PHASE50 = ROOT / "phase50_centerwise_virchal_real_zero_shot_outputs"
OUT = ROOT / "phase51_source_scaffold_stratified_audit_outputs"


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""


def load_meta():
    meta = {}
    for n, path in REAL_LIBS.items():
        for row in read_jsonl(path):
            parent = row["variants"]["parent"]
            meta[row["id"]] = {
                "id": row["id"],
                "source_id": row.get("source_id", ""),
                "dataset": row["dataset"],
                "n_centers": n,
                "n_atoms": row.get("n_atoms", ""),
                "heavy_atoms": row.get("heavy_atoms", ""),
                "rings": row.get("rings", ""),
                "rotatable_bonds": row.get("rotatable_bonds", ""),
                "mol_wt": row.get("mol_wt", ""),
                "smiles": parent.get("smiles", ""),
                "scaffold": scaffold(parent.get("smiles", "")),
            }
    return meta


def to_float(row, key):
    return float(row[key])


def boolish(x):
    return str(x).lower() == "true"


def summarize_group(name, rows):
    enriched = []
    for row in rows:
        enriched.append(
            {
                **row,
                "seed": int(row.get("seed", 0)),
                "rotation_distance": to_float(row, "rotation_distance"),
                "mirror_ratio": to_float(row, "mirror_ratio"),
                "flip_ratio_mean": to_float(row, "flip_ratio_mean"),
                "all_ok": boolish(row["all_ok"]),
                "mirror_ok": boolish(row["mirror_ok"]),
                "flip_ok": boolish(row["flip_ok"]),
            }
        )
    return {"group": name, **summarize(enriched)}


def add_strata(metrics, meta):
    out = []
    for row in metrics:
        m = meta[row["id"]]
        out.append({**row, **{f"meta_{k}": v for k, v in m.items() if k != "id"}})
    return out


def stratify(metrics):
    rows = []
    for method in sorted({r["experiment"].rsplit("_", 1)[0] for r in metrics}):
        method_rows = [r for r in metrics if r["experiment"].startswith(method)]
        rows.append({"stratum_type": "overall", "stratum": "all", "method": method, **summarize_group(method, method_rows)})
        for n in [3, 4, 5]:
            group = [r for r in method_rows if int(r["n_centers"]) == n]
            rows.append({"stratum_type": "n_centers", "stratum": f"{n}center", "method": method, **summarize_group(f"{method}_{n}", group)})
        for source in sorted({r["dataset"] for r in method_rows}):
            group = [r for r in method_rows if r["dataset"] == source]
            rows.append({"stratum_type": "source", "stratum": source, "method": method, **summarize_group(f"{method}_{source}", group)})
        scaffold_groups = {}
        for r in method_rows:
            scaffold_groups.setdefault(r["meta_scaffold"], []).append(r)
        multi_seed_groups = [(s, g) for s, g in scaffold_groups.items() if len(g) >= 2]
        for scaf, group in sorted(multi_seed_groups, key=lambda kv: len(kv[1]), reverse=True)[:12]:
            label = scaf if scaf else "no_scaffold"
            rows.append({"stratum_type": "top_scaffold", "stratum": label[:80], "method": method, **summarize_group(f"{method}_{label}", group)})
    return rows


def plot(strata):
    source_rows = [r for r in strata if r["stratum_type"] == "source"]
    methods = sorted({r["method"] for r in source_rows})
    sources = sorted({r["stratum"] for r in source_rows})
    x = np.arange(len(sources))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=180)
    colors = ["#2563eb", "#dc2626"]
    for i, method in enumerate(methods):
        vals = [next(r for r in source_rows if r["method"] == method and r["stratum"] == s) for s in sources]
        pos = x + (i - 0.5) * width
        axes[0].bar(pos, [v["all_recall_mean"] for v in vals], width, label=method.replace("_real_zero_shot", ""), color=colors[i % len(colors)])
        axes[1].bar(pos, [v["flip_ratio_mean"] for v in vals], width, label=method.replace("_real_zero_shot", ""), color=colors[i % len(colors)])
    axes[0].set_ylabel("Recall@1")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Source-stratified real test")
    axes[1].set_ylabel("flip / conformer")
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_title("Single-flip separation")
    for ax in axes:
        ax.set_xticks(x, sources)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", rotation=20)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase51_source_stratified.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    meta = load_meta()
    metrics = read_csv(PHASE50 / "phase50_centerwise_real_zero_shot_metrics.csv")
    enriched = add_strata(metrics, meta)
    strata = stratify(enriched)
    write_csv_any(OUT / "phase51_enriched_metrics.csv", enriched)
    write_csv_any(OUT / "phase51_stratified_summary.csv", strata)
    summary = {
        "protocol": "virtual_only_training_real_source_and_scaffold_stratified_audit",
        "note": "Real molecules are never used for training; source/scaffold are test strata.",
        "n_metric_rows": len(enriched),
        "n_unique_families": len({r["id"] for r in enriched}),
        "n_scaffolds": len({r["meta_scaffold"] for r in enriched}),
        "strata": strata,
    }
    (OUT / "phase51_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(strata)
    print(json.dumps({k: summary[k] for k in ["protocol", "n_metric_rows", "n_unique_families", "n_scaffolds"]}, indent=2))


if __name__ == "__main__":
    main()
