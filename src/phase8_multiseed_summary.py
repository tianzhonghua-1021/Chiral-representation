from __future__ import annotations

import csv
import json
import argparse
import statistics as stats
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase8_central_conformer_ssl_outputs"


def mean_std(values):
    if len(values) == 1:
        return values[0], 0.0
    return stats.mean(values), stats.stdev(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="metrics_phase8_seed*.json")
    parser.add_argument("--tag", default="phase8_multiseed")
    args = parser.parse_args()

    paths = sorted(OUT.glob(args.pattern))
    if not paths:
        raise SystemExit(f"No {args.pattern} files found.")

    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        central = data["central_checks"]
        rows.append({
            "seed": data["seed"],
            "split": "central",
            "noise": "",
            "mirror_conformer_ratio": central["mirror_conformer_ratio"],
            "conformer_retrieval_at1": central["conformer_retrieval_at1"],
            "mirror_distance_mean": central["mirror_distance_mean"],
            "conformer_distance_mean": central["conformer_distance_mean"],
        })
        for axial in data["axial_zero_shot"]:
            rows.append({
                "seed": data["seed"],
                "split": "axial_zero_shot",
                "noise": axial["noise"],
                "mirror_conformer_ratio": axial["mirror_conformer_ratio"],
                "conformer_retrieval_at1": axial["conformer_retrieval_at1"],
                "mirror_distance_mean": axial["mirror_distance_mean"],
                "conformer_distance_mean": axial["conformer_distance_mean"],
            })

    csv_path = OUT / f"{args.tag}_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = {}
    for row in rows:
        key = (row["split"], row["noise"])
        groups.setdefault(key, []).append(row)

    lines = [
        f"# Phase 8 Multi-Seed Summary: {args.tag}",
        "",
        "| split | noise | seeds | ratio mean+/-std | Recall@1 mean+/-std |",
        "|---|---:|---:|---:|---:|",
    ]
    for (split, noise), group in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        ratios = [float(r["mirror_conformer_ratio"]) for r in group]
        recalls = [float(r["conformer_retrieval_at1"]) for r in group]
        ratio_m, ratio_s = mean_std(ratios)
        recall_m, recall_s = mean_std(recalls)
        noise_label = noise if noise != "" else "-"
        lines.append(
            f"| {split} | {noise_label} | {len(group)} | "
            f"{ratio_m:.3f}+/-{ratio_s:.3f} | {recall_m:.3f}+/-{recall_s:.3f} |"
        )

    lines.extend([
        "",
        "Interpretation:",
        "",
        "- A stable result should keep central Recall@1 near 1.0 across seeds.",
        "- Axial zero-shot is considered robust only if high-noise Recall@1 stays high and the mirror/conformer ratio remains above 1.0.",
    ])
    md_path = OUT / f"PHASE8_MULTI_SEED_SUMMARY_{args.tag}.md"
    if args.tag == "phase8_multiseed":
        (OUT / "PHASE8_MULTI_SEED_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)


if __name__ == "__main__":
    main()
