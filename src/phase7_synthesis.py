from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase7_axial_zero_shot_outputs"


def read_csv(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x, n=3):
    return f"{float(x):.{n}f}"


def main():
    zero = json.loads((OUT / "axial_zero_shot_metrics.json").read_text(encoding="utf-8"))
    noise = read_csv("axial_noise_scan_metrics.csv")
    angle = read_csv("axial_angle_bin_metrics.csv")

    noise_008 = [r for r in noise if r["noise"] == "0.08"]
    angle_0035 = [r for r in angle if r["noise"] == "0.035"]
    angle_008 = [r for r in angle if r["noise"] == "0.08"]

    zero_rows = "\n".join(
        f"| {r['tag']} | {f(r['mirror_distance_mean'])} | {float(r['rotation_distance_mean']):.2e} | {f(r['conformer_distance_mean'])} | {f(r['conformer_retrieval_at1'])} |"
        for r in zero["models"]
    )
    noise_rows = "\n".join(
        f"| {r['tag']} | {f(r['mirror_conformer_ratio'])} | {f(r['conformer_retrieval_at1'])} |"
        for r in noise_008
    )

    def best_worst(rows, tag):
        part = [r for r in rows if r["tag"] == tag]
        vals = [(float(r["conformer_retrieval_at1"]), r) for r in part]
        lo = min(vals, key=lambda x: x[0])[1]
        hi = max(vals, key=lambda x: x[0])[1]
        return lo, hi

    angle_rows = []
    for tag in ["pseudoscalar", "no_pseudoscalar", "no_handed"]:
        lo35, hi35 = best_worst(angle_0035, tag)
        lo80, hi80 = best_worst(angle_008, tag)
        angle_rows.append(
            f"| {tag} | {lo35['theta_min']}-{lo35['theta_max']} / {f(lo35['conformer_retrieval_at1'])} | "
            f"{hi35['theta_min']}-{hi35['theta_max']} / {f(hi35['conformer_retrieval_at1'])} | "
            f"{lo80['theta_min']}-{lo80['theta_max']} / {f(lo80['conformer_retrieval_at1'])} | "
            f"{hi80['theta_min']}-{hi80['theta_max']} / {f(hi80['conformer_retrieval_at1'])} |"
        )

    report = f"""# Phase 7 Axial Transfer Synthesis

## What Was Tested

Central-chirality checkpoints were frozen and evaluated on an abstract axial-chirality generator.

No axial training was performed.

The tests covered:

1. parent/mirror/rotation zero-shot separation;
2. same-handed conformer retrieval under noise;
3. twist-angle bins to locate failure zones.

## Core Zero-Shot Result

| checkpoint | mirror distance | rotation distance | conformer distance | conformer Recall@1 |
|---|---:|---:|---:|---:|
{zero_rows}

## High-Noise Robustness

At conformer noise `0.08`:

| checkpoint | mirror/conformer ratio | conformer Recall@1 |
|---|---:|---:|
{noise_rows}

## Angle-Bin Failure Zones

Each cell shows `theta bin / conformer Recall@1`.

| checkpoint | worst bin, noise 0.035 | best bin, noise 0.035 | worst bin, noise 0.08 | best bin, noise 0.08 |
|---|---:|---:|---:|---:|
{chr(10).join(angle_rows)}

## Interpretation

The axial zero-shot signal is real but not uniformly robust.

- `no_handed` is a clean negative control: it collapses mirror separation and fails retrieval.
- `no_pseudoscalar` is currently the best axial-transfer checkpoint. It remains stable across twist-angle bins and keeps useful retrieval even at high conformer noise.
- `pseudoscalar` is less transferable. It improves as twist angle increases, which suggests it is biased toward a central/local handedness template rather than a broadly axial notion of chirality.

## Decision Point

This is the first point where manual scientific choice matters.

Option A: keep the project as zero-shot representation analysis and report `no_pseudoscalar` as the main central-to-axial transfer result.

Option B: start axial SSL fine-tuning. This would test whether the same architecture can become robust to axial conformers, but it changes the claim from zero-shot transfer to adaptation.

Option C: redesign the representation objective before more training, adding explicit same-handed conformer positives for central data so the central encoder learns robustness before axial evaluation.

## Recommendation

Choose Option C before any new chirality family is added. The current weakness is not mirror separation; it is same-handed conformer stability under axial geometry changes.

## Files

- `PHASE7_AXIAL_ZERO_SHOT_REPORT.md`
- `PHASE7_AXIAL_NOISE_SCAN_REPORT.md`
- `PHASE7_AXIAL_ANGLE_BIN_REPORT.md`
- `axial_noise_retrieval.png`
- `axial_angle_retrieval_noise_0.035.png`
- `axial_angle_retrieval_noise_0.080.png`
"""
    (OUT / "PHASE7_AXIAL_TRANSFER_SYNTHESIS.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE7_AXIAL_TRANSFER_SYNTHESIS.md")


if __name__ == "__main__":
    main()
