from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE16 = ROOT / "phase16_planar_weight_scan_outputs"
PHASE20 = ROOT / "phase20_trainable_planar_channel_outputs"
OUT = ROOT / "phase21_representation_export_outputs"
FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset", "helical_irregular"]

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase18_planar_generator_diversity import make_eval_family  # noqa: E402
from phase20_trainable_planar_channel import TrainablePlanarChannel  # noqa: E402


class ExplicitPlanarChannel(nn.Module):
    def __init__(self, encoder, alpha=0.35):
        super().__init__()
        self.encoder = encoder
        self.alpha = float(alpha)

    def forward(self, coords):
        z = self.encoder(coords)
        centered = coords - coords.mean(dim=1, keepdim=True)
        normal = torch.cross(centered[:, 1] - centered[:, 0], centered[:, 2] - centered[:, 0], dim=-1)
        handle = centered[:, 4] - centered[:, :4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1, keepdim=True)
        scale = torch.linalg.norm(normal, dim=-1, keepdim=True) * torch.linalg.norm(handle, dim=-1, keepdim=True) + 1e-9
        signed = torch.tanh(signed / scale)
        return nn.functional.normalize(torch.cat([z, self.alpha * signed], dim=-1), dim=-1)


def load_phase16(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE16 / f"checkpoint_planar_weight_3x_seed{seed}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def load_model(stage, seed):
    if stage == "phase16":
        return load_phase16(seed)
    if stage == "phase19":
        return ExplicitPlanarChannel(load_phase16(seed), alpha=0.35).eval()
    if stage == "phase20":
        encoder = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
        model = TrainablePlanarChannel(encoder, alpha=0.35)
        ckpt = torch.load(PHASE20 / f"checkpoint_trainable_planar_channel_seed{seed}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        return model.eval()
    raise ValueError(stage)


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def export_stage(stage, seed, n, noise):
    model = load_model(stage, seed)
    rows = []
    arrays = {}
    for family in FAMILIES:
        parent, mirror, rot, conf = make_eval_family(family, n, noise, seed=20293000 + seed % 1000)
        zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
        arrays[f"{family}_parent"] = zp
        arrays[f"{family}_mirror"] = zm
        arrays[f"{family}_rot"] = zr
        arrays[f"{family}_conf"] = zc
        rows.append(
            {
                "stage": stage,
                "seed": seed,
                "family": family,
                "dim": zp.shape[1],
                "n": n,
                "noise": noise,
                "mirror_distance_mean": float(np.linalg.norm(zp - zm, axis=1).mean()),
                "rotation_distance_mean": float(np.linalg.norm(zp - zr, axis=1).mean()),
                "conformer_distance_mean": float(np.linalg.norm(zp - zc, axis=1).mean()),
                "recall_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
            }
        )
    return rows, arrays


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(rows, tag):
    stages = ["phase16", "phase19", "phase20"]
    colors = {"phase16": "#7c3aed", "phase19": "#2563eb", "phase20": "#dc2626"}
    x = np.arange(len(FAMILIES))
    width = 0.24
    for metric, ylabel, suffix in [("recall_at1", "Recall@1", "recall"), ("mirror_distance_mean", "Mirror distance", "mirror_distance")]:
        plt.figure(figsize=(10.5, 4.8), dpi=170)
        for i, stage in enumerate(stages):
            vals = [next(r for r in rows if r["stage"] == stage and r["family"] == f)[metric] for f in FAMILIES]
            plt.bar(x + (i - 1) * width, vals, width, label=stage, color=colors[stage])
        plt.xticks(x, FAMILIES, rotation=16, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"Phase21 exported representation: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()


def write_vector_preview(stage, arrays, max_dims=8):
    lines = ["| family | variant | first vector preview |", "|---|---|---:|"]
    for family in FAMILIES:
        for variant in ["parent", "mirror", "conf"]:
            v = arrays[f"{family}_{variant}"][0]
            preview = ", ".join(f"{x:.4f}" for x in v[:max_dims])
            if len(v) > max_dims:
                preview += ", ..."
            lines.append(f"| {family} | {variant} | `{preview}` |")
    return "\n".join(lines)


def write_report(rows, previews, args):
    best = [r for r in rows if r["stage"] == "phase19"]
    report = f"""# Phase21 Representation Export

## Purpose

This phase packages the current representation into one runnable exporter. It does not train. It loads existing checkpoints, generates synthetic chiral examples, exports vectors, and writes quick comparison plots.

## Run

```powershell
cd "{ROOT}"
python phase21_export_representation.py --stage all --seed 20260809 --n 64 --noise 0.15
```

## Stages Exported

- `phase16`: learned 16D GCPNet-like representation
- `phase19`: Phase16 plus explicit signed planar scalar, 17D, current best practical representation
- `phase20`: trainable planar-channel representation, 17D

## Outputs

- metrics: `phase21_representation_export_outputs/phase21_metrics.csv`
- vectors: `phase21_representation_export_outputs/phase21_vectors_*.npz`
- figures: `phase21_representation_export_outputs/phase21_recall.png`, `phase21_representation_export_outputs/phase21_mirror_distance.png`

## Current Practical Choice

Use **Phase19** for now. It is simpler than Phase20 and has slightly better formal results from Phase20 comparison.

## Phase19 Export Summary

| family | dim | recall@1 | mirror distance | conformer distance |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {r['family']} | {r['dim']} | {r['recall_at1']:.3f} | {r['mirror_distance_mean']:.3f} | {r['conformer_distance_mean']:.3f} |" for r in best)}

## Figures

![Recall]({(OUT / 'phase21_recall.png').as_posix()})

![Mirror distance]({(OUT / 'phase21_mirror_distance.png').as_posix()})

## Vector Preview

The table shows the first exported vector for each family and variant. Full vectors are in the `.npz` files.

{previews['phase19']}
"""
    (OUT / "PHASE21_REPRESENTATION_EXPORT_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report():
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase21 Representation Export\n" in text:
        return
    addition = f"""

# Phase21 Representation Export

Phase21 packaged the current representation into a reusable exporter. It loads Phase16, Phase19, and Phase20 representations and writes vector `.npz`, metric `.csv`, and comparison plots.

![Phase21 recall]({(OUT / 'phase21_recall.png').as_posix()})

Current practical choice remains **Phase19 explicit planar channel** because it is simpler and slightly stronger than the trainable Phase20 variant. Full report: `phase21_representation_export_outputs/PHASE21_REPRESENTATION_EXPORT_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["phase16", "phase19", "phase20", "all"], default="all")
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--tag", default="phase21")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    stages = ["phase16", "phase19", "phase20"] if args.stage == "all" else [args.stage]
    rows, previews = [], {}
    for stage in stages:
        stage_rows, arrays = export_stage(stage, args.seed, args.n, args.noise)
        rows.extend(stage_rows)
        previews[stage] = write_vector_preview(stage, arrays)
        np.savez_compressed(OUT / f"{args.tag}_vectors_{stage}.npz", **arrays)
    write_rows(OUT / f"{args.tag}_metrics.csv", rows)
    (OUT / f"{args.tag}_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.stage == "all":
        plot_metrics(rows, args.tag)
        write_report(rows, previews, args)
        if args.tag == "phase21":
            append_current_report()
    print(json.dumps({"out": str(OUT), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
