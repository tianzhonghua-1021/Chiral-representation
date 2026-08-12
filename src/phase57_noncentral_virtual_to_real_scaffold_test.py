from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phase55_noncentral_chirality_signed_validation import (
    FAMILIES,
    MODES,
    SEEDS,
    build_split,
    encode,
    features,
    train,
    write_csv,
)
from phase7_axial_zero_shot import axial_score
from phase10_chem_like_planar_helical import helical_score, planar_score


ROOT = Path(__file__).resolve().parent
PHASE56 = ROOT / "phase56_real_noncentral_benchmark_outputs" / "phase56_real_noncentral_benchmark.jsonl"
OUT = ROOT / "phase57_noncentral_virtual_to_real_scaffold_outputs"


SCORE_FN = {"axial": axial_score, "planar": planar_score, "helical": helical_score}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def local_array(row, variant):
    coords = np.asarray(row["variants"][variant]["coords"], dtype="float32")
    return coords[row["score_atom_indices"]][None, :, :]


def real_features(row, variant, mode):
    family = row["family"]
    return features(local_array(row, variant), SCORE_FN[family], mode)


def eval_real(model, rows, mode, seed):
    out = []
    for row in rows:
        zp = encode(model, real_features(row, "parent", mode))[0]
        zc = encode(model, real_features(row, "conf", mode))[0]
        zr = encode(model, real_features(row, "rot", mode))[0]
        zm = encode(model, real_features(row, "mirror", mode))[0]
        cd = float(np.linalg.norm(zp - zc))
        rd = float(np.linalg.norm(zp - zr))
        md = float(np.linalg.norm(zp - zm))
        out.append(
            {
                "mode": mode,
                "seed": seed,
                "family": row["family"],
                "id": row["id"],
                "name": row["name"],
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_conformer_ratio": md / (cd + 1e-12),
                "ok": cd < md,
                "distance_delta_parent_mirror": row["distance_delta_parent_mirror"],
            }
        )
    return out


def summarize(metrics):
    out = []
    for mode in MODES:
        for family in FAMILIES:
            group = [r for r in metrics if r["mode"] == mode and r["family"] == family]
            out.append(
                {
                    "mode": mode,
                    "family": family,
                    "test_n": len({r["id"] for r in group}),
                    "seeds": len({r["seed"] for r in group}),
                    "recall_mean": float(np.mean([r["ok"] for r in group])),
                    "ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                    "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                    "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                    "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
                    "distance_delta_max": float(max(r["distance_delta_parent_mirror"] for r in group)),
                }
            )
    return out


def plot(summary):
    x = np.arange(len(FAMILIES))
    width = 0.24
    colors = {"signed": "#2563eb", "abs": "#dc2626", "distance_only": "#64748b"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=180)
    for i, mode in enumerate(MODES):
        part = [next(r for r in summary if r["mode"] == mode and r["family"] == fam) for fam in FAMILIES]
        pos = x + (i - 1) * width
        axes[0].bar(pos, [r["recall_mean"] for r in part], width, label=mode, color=colors[mode])
        axes[1].bar(pos, [r["ratio_mean"] for r in part], width, label=mode, color=colors[mode])
    axes[0].set_xticks(x, FAMILIES)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[0].set_title("Real-scaffold zero-shot")
    axes[1].set_xticks(x, FAMILIES)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer")
    axes[1].set_title("Mirror separation")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase57_noncentral_virtual_to_real_scaffold.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    synthetic_rows = build_split()
    real_rows = read_jsonl(PHASE56)
    metrics, history = [], []
    for mode in MODES:
        for seed in SEEDS:
            model, hist = train(seed, synthetic_rows, mode)
            history.extend(hist)
            metrics.extend(eval_real(model, real_rows, mode, seed))
    summary = summarize(metrics)
    write_csv(OUT / "phase57_metrics.csv", metrics)
    write_csv(OUT / "phase57_history.csv", history)
    write_csv(OUT / "phase57_summary.csv", summary)
    (OUT / "phase57_summary.json").write_text(
        json.dumps(
            {
                "protocol": "synthetic_noncentral_virtual_train_real_scaffold_zero_shot",
                "training": "synthetic axial/planar/helical virtual libraries only",
                "test": "curated real RDKit scaffold benchmark from Phase56",
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
