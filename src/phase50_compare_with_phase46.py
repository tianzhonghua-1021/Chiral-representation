from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
P46 = ROOT / "phase46_virchal_virtual_to_real_outputs" / "phase46_summary.json"
P50 = ROOT / "phase50_centerwise_virchal_real_zero_shot_outputs" / "phase50_summary.json"
OUT = ROOT / "phase50_centerwise_virchal_real_zero_shot_outputs"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))["summaries"]


def find(rows, prefix, n):
    for row in rows:
        if row["experiment"] == f"{prefix}_{n}center":
            return row
    raise KeyError((prefix, n))


def main():
    old = load(P46)
    new = load(P50)
    centers = [3, 4, 5]
    x = np.arange(len(centers))
    width = 0.25
    series = [
        ("VIRCHAL summary", [find(old, "virchal_virtual_to_real", n) for n in centers], "#64748b"),
        ("VIRCHAL center-wise", [find(new, "centerwise_virchal_signed_real_zero_shot", n) for n in centers], "#2563eb"),
        ("distance-only", [find(new, "strict_distance_only_real_zero_shot", n) for n in centers], "#dc2626"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=180)
    for i, (name, rows, color) in enumerate(series):
        pos = x + (i - 1) * width
        axes[0].bar(pos, [r["all_recall_mean"] for r in rows], width, label=name, color=color)
        axes[1].bar(pos, [r["mirror_ratio_mean"] for r in rows], width, label=name, color=color)
        axes[2].bar(pos, [r["flip_ratio_mean"] for r in rows], width, label=name, color=color)
    titles = ["Real Variant Recall", "Mirror Separation", "Single-Flip Separation"]
    ylabels = ["Recall@1", "mirror / conformer", "flip / conformer"]
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_xticks(x, [f"{n}-center" for n in centers])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        if "Separation" in title:
            ax.axhline(1, color="black", lw=1, ls="--")
    axes[0].set_ylim(0, 1.05)
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase50_vs_phase46_real_zero_shot.png")
    print(OUT / "phase50_vs_phase46_real_zero_shot.png")


if __name__ == "__main__":
    main()
