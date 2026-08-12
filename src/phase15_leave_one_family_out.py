from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE8 = ROOT / "phase8_central_conformer_ssl_outputs"
PHASE14 = ROOT / "phase14_planar_diverse_outputs"
OUT = ROOT / "phase15_leave_one_family_out_outputs"
SEEDS = [20260809, 20260810, 20260811]
TRAIN_FAMILIES = ["central", "axial", "planar_chem", "helical_chem", "planar_triangle"]
HELDOUT_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import family_arrays, load_rows_and_coords, make_conformer, ssl_loss  # noqa: E402
from phase8_formal_central_axial_report import make_axial  # noqa: E402
from phase10_chem_like_planar_helical import make_family as make_chem_family  # noqa: E402
from phase13_heldout_geometry_generalization import eval_one as eval_heldout  # noqa: E402
from phase13_heldout_geometry_generalization import make_family as make_heldout_family  # noqa: E402


def load_model(path):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model


def load_phase8(seed):
    return load_model(PHASE8 / f"checkpoint_final_phase8_seed{seed}_mw3.pt")


def load_phase14(seed):
    return load_model(PHASE14 / f"checkpoint_planar_diverse_seed{seed}.pt")


def make_central(n, seed):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "train")
    parent, mirror, rot = parent[:n], mirror[:n], rot[:n]
    conf = make_conformer(parent, 0.035, np.random.default_rng(seed))
    return parent, mirror, rot, conf


def make_train_family(name, n, noise, seed):
    if name == "central":
        return make_central(n, seed)
    if name == "axial":
        return make_axial(n=n, noise=0.08, seed=seed)[:4]
    if name == "planar_chem":
        return make_chem_family("planar_chem_like", n, noise, seed)
    if name == "helical_chem":
        return make_chem_family("helical_chem_like", n, noise, seed)
    if name == "planar_triangle":
        return make_heldout_family("planar_triangle", n, noise, seed)
    raise ValueError(name)


def make_train_set(n_each, noise, seed, omit):
    chunks = [make_train_family(name, n_each, noise, seed) for name in TRAIN_FAMILIES if name != omit]
    return [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]


def adapt(seed, omit, epochs, batch_size, n_each, train_noise, lr, mirror_weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase8(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf = make_train_set(n_each, train_noise, seed, omit)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase15 omit {omit} seed {seed}"):
        order = rng.permutation(len(parent))
        losses = []
        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + batch_size])
            loss = ssl_loss(model(p_t[idx]), model(r_t[idx]), model(c_t[idx]), model(m_t[idx]), mirror_weight=mirror_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"omit": omit, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_suite(model, stage, seed, n_eval):
    model.eval()
    rows = []
    for family in HELDOUT_FAMILIES:
        rows.append(eval_heldout(model, stage, seed, family, NOISE, n_eval))
    return rows


def mean_std(values):
    return stats.mean(values), stats.stdev(values) if len(values) > 1 else 0.0


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], row["family"], row["noise"]), []).append(row)
    out = []
    for (stage, family, noise), group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        out.append(
            {
                "stage": stage,
                "family": family,
                "noise": noise,
                "seeds": len(group),
                "distance_delta_max": max(r["distance_delta_max"] for r in group),
                "rotation_distance_mean": mean_std([r["rotation_distance_mean"] for r in group])[0],
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, histories, tag):
    stages = ["phase8_base", "phase14_full"] + [f"omit_{name}" for name in TRAIN_FAMILIES]
    colors = {"phase8_base": "#6b7280", "phase14_full": "#059669"}
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(TRAIN_FAMILIES):
        colors[f"omit_{name}"] = cmap(i)

    x = np.arange(len(HELDOUT_FAMILIES))
    width = 0.11
    plt.figure(figsize=(11.5, 5.4), dpi=170)
    for i, stage in enumerate(stages):
        vals, errs = [], []
        for family in HELDOUT_FAMILIES:
            row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
            vals.append(row["conformer_retrieval_at1_mean"])
            errs.append(row["conformer_retrieval_at1_std"])
        xpos = x + (i - (len(stages) - 1) / 2) * width
        plt.bar(xpos, vals, width, label=stage, color=colors[stage])
        plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=2, linewidth=0.8)
    plt.xticks(x, HELDOUT_FAMILIES, rotation=10, ha="right")
    plt.ylim(0.0, 1.04)
    plt.ylabel("Recall@1 at noise 0.15")
    plt.title("Phase15 leave-one-family-out")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(ncols=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_recall_leave_one_out.png")
    plt.close()

    plt.figure(figsize=(7.5, 4.4), dpi=170)
    for omit in TRAIN_FAMILIES:
        part = [r for r in histories if r["omit"] == omit]
        by_epoch = {}
        for r in part:
            by_epoch.setdefault(r["epoch"], []).append(r["loss"])
        xs = sorted(by_epoch)
        ys = [mean_std(by_epoch[e])[0] for e in xs]
        plt.plot(xs, ys, marker="o", label=f"omit_{omit}")
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase15 training loss")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def impact_table(summary):
    full = {(r["family"]): r for r in summary if r["stage"] == "phase14_full"}
    rows = []
    for omit in TRAIN_FAMILIES:
        stage = f"omit_{omit}"
        for family in HELDOUT_FAMILIES:
            row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
            rows.append(
                {
                    "omitted": omit,
                    "heldout_family": family,
                    "full_recall": full[family]["conformer_retrieval_at1_mean"],
                    "omit_recall": row["conformer_retrieval_at1_mean"],
                    "delta_vs_full": row["conformer_retrieval_at1_mean"] - full[family]["conformer_retrieval_at1_mean"],
                }
            )
    return sorted(rows, key=lambda r: r["delta_vs_full"])


def md_table(rows):
    lines = ["| omitted train family | held-out family | full Recall@1 | omit Recall@1 | delta |", "|---|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['omitted']} | {r['heldout_family']} | {r['full_recall']:.3f} | {r['omit_recall']:.3f} | {r['delta_vs_full']:+.3f} |")
    return "\n".join(lines)


def summary_table(rows):
    lines = ["| stage | held-out family | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def write_report(summary, impacts, args, tag):
    worst = impacts[0]
    report = f"""# Phase15 Leave-one-family-out Library Ablation

## Purpose

Phase14 showed that adding planar diversity improves held-out planar generalization. Phase15 asks which synthetic training families are actually necessary.

Each ablation starts from the same Phase8 central checkpoint family and trains a mixed library with one training family omitted:

- `central`
- `axial`
- `planar_chem`
- `helical_chem`
- `planar_triangle`

Evaluation uses the held-out geometry families at hard noise `{NOISE}`.

## Configuration

- seeds: {args.seeds}
- epochs per ablation: {args.epochs}
- train examples per remaining family: {args.n_each}
- eval examples per held-out family: {args.n_eval}
- learning rate: {args.lr}
- mirror weight: {args.mirror_weight}

## Main Finding

The largest drop relative to Phase14 full is caused by omitting **{worst['omitted']}** on held-out **{worst['heldout_family']}**: Recall@1 changes from **{worst['full_recall']:.3f}** to **{worst['omit_recall']:.3f}** (`{worst['delta_vs_full']:+.3f}`).

## Figures

![Leave-one-out Recall]({(OUT / f"{tag}_recall_leave_one_out.png").as_posix()})

![Training Loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Impact Ranking

{md_table(impacts)}

## Full Summary

{summary_table(summary)}

## Interpretation

- Large negative `delta` means the omitted family is important for that held-out geometry.
- Near-zero `delta` means the omitted family is redundant under the current synthetic setup.
- Positive `delta` means omission acted like regularization; that family may need lower weight rather than more examples.
"""
    (OUT / "PHASE15_LEAVE_ONE_FAMILY_OUT_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(impacts):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase15 Leave-one-family-out Library Ablation\n" in text:
        return
    worst = impacts[0]
    addition = f"""

# Phase15 Leave-one-family-out Library Ablation

Phase15 trained five ablated mixed libraries, each omitting one synthetic training family, then evaluated hard-noise held-out geometry.

![Phase15 leave-one-out recall]({(OUT / 'phase15_recall_leave_one_out.png').as_posix()})

Largest dependency: omitting **{worst['omitted']}** on held-out **{worst['heldout_family']}** changed Recall@1 by **{worst['delta_vs_full']:+.3f}**. Full report: `phase15_leave_one_family_out_outputs/PHASE15_LEAVE_ONE_FAMILY_OUT_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=1000)
    parser.add_argument("--n-eval", type=int, default=3000)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase15")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, histories = [], []
    for seed in args.seeds:
        raw.extend(eval_suite(load_phase8(seed), "phase8_base", seed, args.n_eval))
        raw.extend(eval_suite(load_phase14(seed), "phase14_full", seed, args.n_eval))
        for omit in TRAIN_FAMILIES:
            model, history = adapt(seed, omit, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight)
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed, "omit": omit}, OUT / f"checkpoint_omit_{omit}_seed{seed}.pt")
            histories.extend(history)
            raw.extend(eval_suite(model, f"omit_{omit}", seed, args.n_eval))

    summary = summarize(raw)
    impacts = impact_table(summary)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_impact.csv", impacts)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.tag)
    write_report(summary, impacts, args, args.tag)
    if args.tag == "phase15":
        append_current_report(impacts)
    print(json.dumps({"out": str(OUT), "worst": impacts[0], "impact": impacts[:8]}, indent=2))


if __name__ == "__main__":
    main()
