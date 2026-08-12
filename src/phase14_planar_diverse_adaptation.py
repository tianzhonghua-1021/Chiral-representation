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
PHASE12 = ROOT / "phase12_mixed_family_adaptation_outputs"
OUT = ROOT / "phase14_planar_diverse_outputs"
SEEDS = [20260809, 20260810, 20260811]
HELDOUT_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "helical_irregular"]
NOISES = [0.03, 0.10, 0.15]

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


def load_phase12(seed):
    return load_model(PHASE12 / f"checkpoint_mixed_adapted_seed{seed}.pt")


def make_central_train(n, seed):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "train")
    parent, mirror, rot = parent[:n], mirror[:n], rot[:n]
    conf = make_conformer(parent, 0.035, np.random.default_rng(seed))
    return parent, mirror, rot, conf


def make_train_set(n_each, train_noise, seed):
    chunks = [make_central_train(n_each, seed)]
    chunks.append(make_axial(n=n_each, noise=0.08, seed=seed)[:4])
    chunks.append(make_chem_family("planar_chem_like", n_each, train_noise, seed))
    chunks.append(make_chem_family("helical_chem_like", n_each, train_noise, seed))
    chunks.append(make_heldout_family("planar_triangle", n_each, train_noise, seed))
    return [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]


def adapt(seed, epochs, batch_size, n_each, train_noise, lr, mirror_weight, start_from):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase12(seed) if start_from == "phase12" else load_phase8(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf = make_train_set(n_each, train_noise, seed)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase14 planar-diverse seed {seed}"):
        order = rng.permutation(len(parent))
        losses = []
        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + batch_size])
            loss = ssl_loss(model(p_t[idx]), model(r_t[idx]), model(c_t[idx]), model(m_t[idx]), mirror_weight=mirror_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_suite(model, stage, seed, n_eval):
    model.eval()
    rows = []
    for family in HELDOUT_FAMILIES:
        for noise in NOISES:
            rows.append(eval_heldout(model, stage, seed, family, noise, n_eval))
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
    return sorted(out, key=lambda r: (r["family"], r["noise"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, histories, tag):
    stages = ["phase8_base", "phase12_mixed", "phase14_planar_diverse"]
    labels = {"phase8_base": "Phase8", "phase12_mixed": "Phase12", "phase14_planar_diverse": "Phase14"}
    colors = {"phase8_base": "#6b7280", "phase12_mixed": "#2563eb", "phase14_planar_diverse": "#059669"}
    width = 0.25
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        for noise in NOISES:
            plt.figure(figsize=(9.4, 4.9), dpi=170)
            x = np.arange(len(HELDOUT_FAMILIES))
            for i, stage in enumerate(stages):
                vals, errs = [], []
                for family in HELDOUT_FAMILIES:
                    row = next(r for r in summary if r["stage"] == stage and r["family"] == family and r["noise"] == noise)
                    vals.append(row[metric])
                    errs.append(row[err])
                xpos = x + (i - 1) * width
                plt.bar(xpos, vals, width, color=colors[stage], label=labels[stage])
                plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=1)
            if "ratio" in metric:
                plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
            if ylim:
                plt.ylim(*ylim)
            plt.xticks(x, HELDOUT_FAMILIES, rotation=15, ha="right")
            plt.ylabel(ylabel)
            plt.title(f"Phase14 held-out geometry, noise={noise}: {ylabel}")
            plt.grid(axis="y", alpha=0.25)
            plt.legend()
            plt.tight_layout()
            plt.savefig(OUT / f"{tag}_{suffix}_noise_{noise:.2f}.png")
            plt.close()

    plt.figure(figsize=(7.2, 4.2), dpi=170)
    for seed in sorted({r["seed"] for r in histories}):
        part = [r for r in histories if r["seed"] == seed]
        plt.plot([r["epoch"] for r in part], [r["loss"] for r in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase14 planar-diverse adaptation loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def table(rows):
    lines = ["| stage | family | noise | dist delta max | rot dist | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['noise']:.2f} | {r['distance_delta_max']:.2e} | "
            f"{r['rotation_distance_mean']:.2e} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def write_report(summary, args, tag):
    hard = [r for r in summary if r["noise"] == 0.15]
    p12 = next(r for r in hard if r["stage"] == "phase12_mixed" and r["family"] == "planar_triangle")
    p14 = next(r for r in hard if r["stage"] == "phase14_planar_diverse" and r["family"] == "planar_triangle")
    min14 = min(r["conformer_retrieval_at1_mean"] for r in hard if r["stage"] == "phase14_planar_diverse")
    report = f"""# Phase14 Planar-diverse Mixed Adaptation

## Purpose

Phase13 found that Phase12 generalized to held-out central, axial, and helical geometries, but not to held-out `planar_triangle`.

Phase14 adds `planar_triangle` to the mixed adaptation library while keeping the original central, axial, chem-like planar, and chem-like helical families.

## Configuration

- start checkpoint: {args.start_from}
- seeds: {args.seeds}
- epochs: {args.epochs}
- train examples per family: {args.n_each}
- eval examples per family/noise: {args.n_eval}
- train noise for planar/helical families: {args.train_noise}
- learning rate: {args.lr}
- mirror weight: {args.mirror_weight}

## Main Result

At held-out `planar_triangle`, hard noise `0.15`, Recall@1 changed from Phase12 **{p12['conformer_retrieval_at1_mean']:.3f}+-{p12['conformer_retrieval_at1_std']:.3f}** to Phase14 **{p14['conformer_retrieval_at1_mean']:.3f}+-{p14['conformer_retrieval_at1_std']:.3f}**.

The minimum Phase14 hard-noise Recall@1 across all held-out families is **{min14:.3f}**.

## Figures

![Recall noise 0.15]({(OUT / f"{tag}_recall_noise_0.15.png").as_posix()})

![Ratio noise 0.15]({(OUT / f"{tag}_ratio_noise_0.15.png").as_posix()})

![Training loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Hard-noise Summary

{table(hard)}

## Full Summary

{table(summary)}

## Interpretation

- If `planar_triangle` improves without lowering other held-out families, adding planar diversity is sufficient.
- If it improves but other families drop, the next step is family-balanced or replay-weighted adaptation.
- If it still does not improve, the model needs a more explicit planar handedness representation rather than more synthetic samples.
"""
    (OUT / "PHASE14_PLANAR_DIVERSE_ADAPTATION_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase14 Planar-diverse Mixed Adaptation\n" in text:
        return
    p14 = next(r for r in summary if r["stage"] == "phase14_planar_diverse" and r["family"] == "planar_triangle" and r["noise"] == 0.15)
    addition = f"""

# Phase14 Planar-diverse Mixed Adaptation

Phase14 added the Phase13 bottleneck family `planar_triangle` into mixed adaptation and re-ran the held-out geometry test.

![Phase14 held-out recall]({(OUT / 'phase14_recall_noise_0.15.png').as_posix()})

At held-out `planar_triangle`, hard noise (`0.15`) Phase14 Recall@1 is **{p14['conformer_retrieval_at1_mean']:.3f}+-{p14['conformer_retrieval_at1_std']:.3f}**. Full report: `phase14_planar_diverse_outputs/PHASE14_PLANAR_DIVERSE_ADAPTATION_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=1200)
    parser.add_argument("--n-eval", type=int, default=5000)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--start-from", choices=["phase8", "phase12"], default="phase12")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase14")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, histories = [], []
    for seed in args.seeds:
        raw.extend(eval_suite(load_phase8(seed), "phase8_base", seed, args.n_eval))
        raw.extend(eval_suite(load_phase12(seed), "phase12_mixed", seed, args.n_eval))
        model, history = adapt(seed, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight, args.start_from)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_planar_diverse_seed{seed}.pt")
        histories.extend(history)
        raw.extend(eval_suite(model, "phase14_planar_diverse", seed, args.n_eval))

    summary = summarize(raw)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.tag)
    write_report(summary, args, args.tag)
    if args.tag == "phase14":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
