from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import REAL_LIBS, build_virtual_rows, eval_real
from phase49_centerwise_virchal_matched_reflection import Args, train_centerwise


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase50_centerwise_virchal_real_zero_shot_outputs"


def plot(summaries):
    labels = [
        r["experiment"]
        .replace("centerwise_virchal_signed_real_zero_shot_", "center-wise\n")
        .replace("strict_distance_only_real_zero_shot_", "distance-only\n")
        .replace("center", "c")
        for r in summaries
    ]
    colors = ["#2563eb" if "centerwise" in r["experiment"] else "#dc2626" for r in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), dpi=180)
    axes[0].bar(labels, [r["all_recall_mean"] for r in summaries], color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("all-negative Recall@1")
    axes[1].bar(labels, [r["mirror_ratio_mean"] for r in summaries], color=colors)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer")
    axes[2].bar(labels, [r["flip_ratio_mean"] for r in summaries], color=colors)
    axes[2].axhline(1, color="black", lw=1, ls="--")
    axes[2].set_ylabel("flip / conformer")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase50_centerwise_real_zero_shot.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    args = Args()
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics, all_history = [], []

    for use_signed, label in [(True, "centerwise_virchal_signed"), (False, "strict_distance_only")]:
        args.use_signed = use_signed
        args.distance_only = not use_signed
        args.experiment_name = f"{label}_real_zero_shot"
        for seed in args.seeds:
            model, history = train_centerwise(seed, args, virtual_rows)
            all_history.extend({"method": label, **h} for h in history)
            for n_centers, path in REAL_LIBS.items():
                all_metrics.extend(eval_real(model, seed, args, read_jsonl(path), n_centers))

    summaries = []
    for label in ["centerwise_virchal_signed", "strict_distance_only"]:
        for n in [3, 4, 5]:
            experiment = f"{label}_real_zero_shot_{n}center"
            group = [m for m in all_metrics if m["experiment"] == experiment]
            summaries.append({"experiment": experiment, **summarize(group)})

    write_csv_any(OUT / "phase50_centerwise_real_zero_shot_metrics.csv", all_metrics)
    write_csv_any(OUT / "phase50_centerwise_real_zero_shot_history.csv", all_history)
    (OUT / "phase50_summary.json").write_text(
        json.dumps(
            {
                "protocol": "virtual_only_train_real_rdkit_variants_zero_shot_test",
                "representation": "center-wise signed pseudoscalar vector + graph pooling",
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(summaries)
    print(json.dumps({"out": str(OUT), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
