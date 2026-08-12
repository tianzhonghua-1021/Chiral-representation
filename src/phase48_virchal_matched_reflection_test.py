from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from phase37_three_center_real_test import graph_arrays
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import (
    OUT as PHASE46_OUT,
    VIRCHALEncoder,
    build_virtual_rows,
    pack_graphs,
    row_to_graph,
    train_virtual,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase48_virchal_matched_reflection_outputs"
REAL_LIBS = {
    3: ROOT / "phase37_three_center_real_outputs" / "phase37_three_center_library.jsonl",
    4: ROOT / "phase39_four_center_expansion_outputs" / "phase39_four_center_library.jsonl",
    5: ROOT / "phase41_expand_5center_and_egnn_baseline_outputs" / "phase41_5center_expanded_library.jsonl",
}


class Args:
    virtual_families = 900
    epochs = 6
    batch_size = 64
    hidden = 64
    layers = 3
    out_dim = 32
    noise = 0.08
    lr = 1e-3
    mirror_weight = 3.0
    flip_weight = 3.0
    seeds = [20260809, 20260810]


def matched_graph(row, variant, rng, noise=0.08):
    z, coords, edge, etype, orders = graph_arrays(row, "parent", rng, noise)
    if variant == "mirror":
        coords = coords.copy()
        coords[:, 0] *= -1
    elif variant == "rot":
        z, coords, edge, etype, orders = graph_arrays(row, "rot", rng, noise)
    elif variant == "conf":
        z, coords, edge, etype, orders = graph_arrays(row, "conf", rng, noise)
    coords = coords - coords.mean(axis=0, keepdims=True)
    return z, coords.astype("float32"), edge, etype, orders


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def eval_matched(model, seed, rows, n_centers, label):
    rng = np.random.default_rng(seed + 4242)
    test_rows = [r for r in rows if r.get("split") == "test"] or rows[-max(1, len(rows) // 4):]
    parent = [matched_graph(r, "parent", rng) for r in test_rows]
    mirror = [matched_graph(r, "mirror", rng) for r in test_rows]
    rot = [matched_graph(r, "rot", rng) for r in test_rows]
    conf = [matched_graph(r, "conf", rng) for r in test_rows]
    zp, zm, zr, zc = [encode(model, g) for g in [parent, mirror, rot, conf]]
    out = []
    for i, row in enumerate(test_rows):
        cd = float(np.linalg.norm(zp[i] - zc[i]))
        md = float(np.linalg.norm(zp[i] - zm[i]))
        rd = float(np.linalg.norm(zp[i] - zr[i]))
        out.append(
            {
                "experiment": f"{label}_matched_reflection_{n_centers}center",
                "seed": seed,
                "id": row["id"],
                "dataset": row["dataset"],
                "n_centers": n_centers,
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_ratio": md / (cd + 1e-12),
                "flip_ratio_mean": md / (cd + 1e-12),
                "mirror_ok": cd < md,
                "flip_ok": cd < md,
                "all_ok": cd < md,
            }
        )
    return out


def pairwise_delta_check(rows, n=8):
    vals = []
    rng = np.random.default_rng(123)
    for row in rows[:n]:
        _z, p, _e, _t, _o = matched_graph(row, "parent", rng)
        _z, m, _e, _t, _o = matched_graph(row, "mirror", rng)
        dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        dm = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=-1)
        vals.append(float(np.max(np.abs(dp - dm))))
    return float(np.max(vals))


def plot(results):
    labels = [r["experiment"].replace("_matched_reflection_", "\n").replace("center", "c").replace("_", " ") for r in results]
    recall = [r["all_recall_mean"] for r in results]
    ratio = [r["mirror_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=170)
    colors = ["#2563eb" if "signed" in r["experiment"] else "#dc2626" for r in results]
    axes[0].bar(labels, recall, color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Matched mirror Recall@1")
    axes[1].bar(labels, ratio, color=colors)
    axes[1].axhline(1, color="black", linestyle="--", lw=1)
    axes[1].set_ylabel("mirror / conformer")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase48_matched_reflection.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    args = Args()
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics = []
    for use_signed, label in [(True, "virchal_signed"), (False, "strict_distance_only")]:
        args.use_signed = use_signed
        args.distance_only = not use_signed
        for seed in args.seeds:
            model, _history = train_virtual(seed, args, virtual_rows)
            for n_centers, path in REAL_LIBS.items():
                all_metrics.extend(eval_matched(model, seed, read_jsonl(path), n_centers, label))
    summaries = []
    for label in ["virchal_signed", "strict_distance_only"]:
        for n in [3, 4, 5]:
            group = [m for m in all_metrics if m["experiment"] == f"{label}_matched_reflection_{n}center"]
            summaries.append({"experiment": f"{label}_matched_reflection_{n}center", **summarize(group)})
    delta_checks = {f"{n}center": pairwise_delta_check(read_jsonl(path)) for n, path in REAL_LIBS.items()}
    write_csv_any(OUT / "phase48_matched_reflection_metrics.csv", all_metrics)
    (OUT / "phase48_summary.json").write_text(
        json.dumps({"protocol": "virtual_only_train_real_matched_reflection_test", "pairwise_delta_checks": delta_checks, "summaries": summaries}, indent=2),
        encoding="utf-8",
    )
    plot(summaries)
    print(json.dumps({"out": str(OUT), "pairwise_delta_checks": delta_checks, "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
