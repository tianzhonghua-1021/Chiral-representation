from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
P48 = ROOT / "phase48_virchal_matched_reflection_outputs" / "phase48_summary.json"
P49 = ROOT / "phase49_centerwise_virchal_matched_reflection_outputs" / "phase49_summary.json"
OUT = ROOT / "phase49_centerwise_virchal_matched_reflection_outputs"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))["summaries"]


def find(rows, prefix, n):
    for row in rows:
        if row["experiment"] == f"{prefix}_matched_reflection_{n}center":
            return row
    raise KeyError((prefix, n))


def main():
    old = load(P48)
    new = load(P49)
    centers = [3, 4, 5]
    labels = [f"{n}-center" for n in centers]
    x = np.arange(len(centers))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=180)
    series = [
        ("VIRCHAL summary", [find(old, "virchal_signed", n) for n in centers], "#64748b"),
        ("VIRCHAL center-wise", [find(new, "centerwise_virchal_signed", n) for n in centers], "#2563eb"),
        ("distance-only", [find(new, "strict_distance_only", n) for n in centers], "#dc2626"),
    ]
    for i, (name, rows, color) in enumerate(series):
        axes[0].bar(x + (i - 1) * width, [r["all_recall_mean"] for r in rows], width, label=name, color=color)
        axes[1].bar(x + (i - 1) * width, [r["mirror_ratio_mean"] for r in rows], width, label=name, color=color)

    axes[0].set_title("Matched Reflection Recall")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[1].set_title("Mirror Separation")
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer distance")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase49_centerwise_vs_summary.png")
    print(OUT / "phase49_centerwise_vs_summary.png")


if __name__ == "__main__":
    main()
