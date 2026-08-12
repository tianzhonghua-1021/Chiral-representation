from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phase37_three_center_real_test import graph_arrays
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase47_virchal_signal_audit_outputs"
LIBS = {
    "real_3c": (3, ROOT / "phase37_three_center_real_outputs" / "phase37_three_center_library.jsonl"),
    "real_4c": (4, ROOT / "phase39_four_center_expansion_outputs" / "phase39_four_center_library.jsonl"),
    "real_5c": (5, ROOT / "phase41_expand_5center_and_egnn_baseline_outputs" / "phase41_5center_expanded_library.jsonl"),
}


def pairwise_distance_vector(z, coords):
    keys = []
    vals = []
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            keys.append((min(int(z[i]), int(z[j])), max(int(z[i]), int(z[j]))))
            vals.append(float(np.linalg.norm(coords[i] - coords[j])))
    order = np.lexsort((np.asarray(vals), np.asarray([k[1] for k in keys]), np.asarray([k[0] for k in keys])))
    return np.asarray(vals, dtype="float32")[order]


def edge_distance_vector(z, coords, edge):
    vals = []
    for i, j in edge:
        if i < j:
            vals.append((min(int(z[i]), int(z[j])), max(int(z[i]), int(z[j])), float(np.linalg.norm(coords[i] - coords[j]))))
    vals.sort()
    return np.asarray([v[2] for v in vals], dtype="float32")


def orientation_vector(coords, edge):
    vals = []
    for i, j in edge:
        if i < j:
            vals.append(float(np.dot(coords[i], coords[j])))
    return np.asarray(sorted(vals), dtype="float32")


def signed_summary(coords, orders):
    local = coords[orders]
    normal = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    handle = local[:, 4] - local[:, 1:4].mean(axis=1)
    signed = np.einsum("ij,ij->i", normal, handle)
    scale = np.linalg.norm(normal, axis=1) * np.linalg.norm(handle, axis=1) + 1e-9
    return np.tanh(signed / scale).astype("float32")


def l2(a, b):
    n = min(len(a), len(b))
    return float(np.linalg.norm(a[:n] - b[:n]))


def features(row, variant, rng):
    z, coords, edge, _etype, orders = graph_arrays(row, variant, rng, noise=0.08)
    return {
        "pairwise": pairwise_distance_vector(z, coords),
        "edge": edge_distance_vector(z, coords, edge),
        "orientation": orientation_vector(coords, edge),
        "signed": signed_summary(coords, orders),
    }


def audit_library(name, n_centers, rows):
    rng = np.random.default_rng(20260811 + n_centers)
    test_rows = [r for r in rows if r.get("split") == "test"] or rows[-max(1, len(rows) // 4):]
    variants = ["mirror", *[f"flip{i}" for i in range(1, n_centers + 1)], "conf", "rot"]
    out = []
    for row in test_rows:
        parent = features(row, "parent", rng)
        for variant in variants:
            fv = features(row, variant, rng)
            item = {"library": name, "id": row["id"], "dataset": row["dataset"], "variant": variant}
            for key in parent:
                item[f"{key}_delta"] = l2(parent[key], fv[key])
            out.append(item)
    return out


def summarize(rows):
    out = []
    for lib in sorted({r["library"] for r in rows}):
        for variant in sorted({r["variant"] for r in rows}):
            group = [r for r in rows if r["library"] == lib and r["variant"] == variant]
            if not group:
                continue
            item = {"library": lib, "variant": variant, "n": len(group)}
            for key in ["pairwise_delta", "edge_delta", "orientation_delta", "signed_delta"]:
                item[key] = float(np.mean([r[key] for r in group]))
            out.append(item)
    return out


def plot(summary):
    keys = ["pairwise_delta", "edge_delta", "orientation_delta", "signed_delta"]
    pretty = ["atom-type pairwise", "bond-edge distance", "orientation dot", "signed stereo"]
    libs = ["real_3c", "real_4c", "real_5c"]
    variants = ["mirror", "flip1", "conf", "rot"]
    fig, axes = plt.subplots(len(libs), 1, figsize=(11, 8), dpi=170, sharex=True)
    xlabels = []
    for ax, lib in zip(axes, libs):
        vals_by_key = []
        xlabels = variants
        x = np.arange(len(variants))
        width = 0.19
        for i, key in enumerate(keys):
            vals = []
            for variant in variants:
                row = next((r for r in summary if r["library"] == lib and r["variant"] == variant), None)
                vals.append(row[key] if row else 0.0)
            ax.bar(x + (i - 1.5) * width, vals, width, label=pretty[i])
        ax.set_title(lib)
        ax.set_ylabel("mean L2 delta")
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(np.arange(len(xlabels)))
    axes[-1].set_xticklabels(xlabels)
    axes[0].legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "phase47_signal_audit.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for name, (n_centers, path) in LIBS.items():
        rows.extend(audit_library(name, n_centers, read_jsonl(path)))
    summary = summarize(rows)
    write_csv_any(OUT / "phase47_signal_audit_raw.csv", rows)
    write_csv_any(OUT / "phase47_signal_audit_summary.csv", summary)
    (OUT / "phase47_signal_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
