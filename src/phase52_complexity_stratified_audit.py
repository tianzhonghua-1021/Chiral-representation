from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import write_csv_any


ROOT = Path(__file__).resolve().parent
PHASE51 = ROOT / "phase51_source_scaffold_stratified_audit_outputs"
OUT = ROOT / "phase52_complexity_stratified_audit_outputs"


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def boolish(x):
    return str(x).lower() == "true"


def clean(row):
    out = dict(row)
    for key in ["seed", "n_centers"]:
        out[key] = int(float(out[key]))
    for key in ["rotation_distance", "mirror_ratio", "flip_ratio_mean", "meta_heavy_atoms", "meta_rings", "meta_rotatable_bonds", "meta_mol_wt"]:
        out[key] = float(out[key])
    for key in ["all_ok", "mirror_ok", "flip_ok"]:
        out[key] = boolish(out[key])
    return out


def bin_value(v, cuts):
    lo = "-inf"
    for c in cuts:
        if v <= c:
            return f"<= {c:g}" if lo == "-inf" else f"({lo}, {c:g}]"
        lo = f"{c:g}"
    return f"> {cuts[-1]:g}"


def summarize_group(name, rows):
    return {"group": name, **summarize(rows)}


def main():
    OUT.mkdir(exist_ok=True)
    metrics = [clean(r) for r in read_csv(PHASE51 / "phase51_enriched_metrics.csv")]
    specs = [
        ("heavy_atoms", "meta_heavy_atoms", [20, 35, 50]),
        ("rings", "meta_rings", [1, 3, 5]),
        ("rotatable_bonds", "meta_rotatable_bonds", [3, 8, 15]),
        ("mol_wt", "meta_mol_wt", [300, 500, 750]),
    ]
    rows = []
    for method in sorted({r["experiment"].rsplit("_", 1)[0] for r in metrics}):
        method_rows = [r for r in metrics if r["experiment"].startswith(method)]
        for name, key, cuts in specs:
            groups = {}
            for row in method_rows:
                groups.setdefault(bin_value(row[key], cuts), []).append(row)
            for label, group in sorted(groups.items()):
                rows.append({"stratum_type": name, "stratum": label, "method": method, **summarize_group(f"{method}_{name}_{label}", group)})
    write_csv_any(OUT / "phase52_complexity_summary.csv", rows)
    (OUT / "phase52_summary.json").write_text(
        json.dumps(
            {
                "protocol": "virtual_only_training_real_complexity_stratified_audit",
                "note": "Uses Phase50 predictions enriched by Phase51 metadata; no retraining.",
                "strata": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    heavy = [r for r in rows if r["stratum_type"] == "heavy_atoms"]
    labels = sorted({r["stratum"] for r in heavy})
    methods = sorted({r["method"] for r in heavy})
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=180)
    colors = ["#2563eb", "#dc2626"]
    for i, method in enumerate(methods):
        vals = [next(r for r in heavy if r["method"] == method and r["stratum"] == label) for label in labels]
        ax.bar(x + (i - 0.5) * width, [v["all_recall_mean"] for v in vals], width, label=method.replace("_real_zero_shot", ""), color=colors[i % len(colors)])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall@1")
    ax.set_title("Heavy-atom complexity strata")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase52_heavy_atom_strata.png")
    print(json.dumps({"out": str(OUT), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
