from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase46_virchal_virtual_to_real_outputs"


def load(name):
    path = OUT / name
    if not path.exists() and name == "phase46_signed_summary.json":
        path = OUT / "phase46_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["summaries"]


def main():
    rows = []
    for label, file in [
        ("VIRCHAL signed", "phase46_signed_summary.json"),
        ("no signed\norientation allowed", "phase46_no_signed_summary.json"),
        ("distance-only\nstrict", "phase46_distance_only_summary.json"),
    ]:
        for r in load(file):
            item = dict(r)
            item["method"] = label
            item["centers"] = r["experiment"].split("_")[-1].replace("center", "c")
            rows.append(item)
    centers = ["3c", "4c", "5c"]
    methods = ["VIRCHAL signed", "no signed\norientation allowed", "distance-only\nstrict"]
    colors = {"VIRCHAL signed": "#2563eb", "no signed\norientation allowed": "#f59e0b", "distance-only\nstrict": "#dc2626"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=170)
    width = 0.24
    xs = range(len(centers))
    for offset, method in zip([-width, 0, width], methods):
        subset = [next(r for r in rows if r["method"] == method and r["centers"] == c) for c in centers]
        x = [v + offset for v in xs]
        axes[0].bar(x, [r["all_recall_mean"] for r in subset], width, color=colors[method], label=method)
        axes[1].bar(x, [r["mirror_ratio_mean"] for r in subset], width, color=colors[method])
        axes[2].bar(x, [r["flip_ratio_mean"] for r in subset], width, color=colors[method])
    for ax, title, ylabel in [
        (axes[0], "Zero-shot recall", "All-negative Recall@1"),
        (axes[1], "Mirror separation", "mirror / conformer"),
        (axes[2], "Single-flip separation", "flip / conformer"),
    ]:
        ax.set_title(title)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(centers)
        ax.set_ylabel(ylabel)
        ax.axhline(1, color="black", linestyle="--", lw=1)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase46_virchal_ablation_comparison.png")
    plt.close(fig)
    print(OUT / "phase46_virchal_ablation_comparison.png")


if __name__ == "__main__":
    main()
