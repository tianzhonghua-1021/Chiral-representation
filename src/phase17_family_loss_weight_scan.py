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
from torch import nn
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE14 = ROOT / "phase14_planar_diverse_outputs"
OUT = ROOT / "phase17_family_loss_weight_outputs"
SEEDS = [20260809, 20260810, 20260811]
TRAIN_FAMILIES = ["central", "axial", "planar_chem", "helical_chem", "planar_triangle"]
HELDOUT_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import family_arrays, load_rows_and_coords, make_conformer  # noqa: E402
from phase8_formal_central_axial_report import make_axial  # noqa: E402
from phase10_chem_like_planar_helical import make_family as make_chem_family  # noqa: E402
from phase13_heldout_geometry_generalization import eval_one as eval_heldout  # noqa: E402
from phase13_heldout_geometry_generalization import make_family as make_heldout_family  # noqa: E402


def load_phase14(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE14 / f"checkpoint_planar_diverse_seed{seed}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model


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


def make_train_set(n_each, train_noise, seed):
    chunks, labels = [], []
    for family_id, name in enumerate(TRAIN_FAMILIES):
        chunks.append(make_train_family(name, n_each, train_noise, seed))
        labels.extend([family_id] * n_each)
    arrays = [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]
    return (*arrays, np.array(labels, dtype=np.int64))


def nce_loss(z_anchor, z_positive, temperature=0.1):
    labels = torch.arange(len(z_anchor), device=z_anchor.device)
    return nn.functional.cross_entropy(z_anchor @ z_positive.T / temperature, labels)


def weighted_ssl_loss(z_parent, z_rot, z_conf, z_mirror, family_ids, planar_loss_weight, margin=0.25, mirror_weight=3.0):
    positives = 0.5 * (nce_loss(z_parent, z_rot) + nce_loss(z_parent, z_conf))
    sample_w = torch.ones_like(family_ids, dtype=z_parent.dtype)
    sample_w = torch.where(family_ids == TRAIN_FAMILIES.index("planar_triangle"), sample_w * planar_loss_weight, sample_w)
    mirror_cos = (z_parent * z_mirror).sum(dim=-1)
    mirror_penalty = torch.relu(mirror_cos + margin)
    mirror = (mirror_penalty * sample_w).sum() / sample_w.sum()
    return positives + mirror_weight * mirror


def adapt(seed, loss_weight, epochs, batch_size, n_each, train_noise, lr, mirror_weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase14(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf, family_ids = make_train_set(n_each, train_noise, seed)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    f_t = torch.tensor(family_ids)
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase17 planar loss weight {loss_weight} seed {seed}"):
        order = rng.permutation(len(parent))
        losses = []
        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + batch_size])
            loss = weighted_ssl_loss(
                model(p_t[idx]),
                model(r_t[idx]),
                model(c_t[idx]),
                model(m_t[idx]),
                f_t[idx],
                planar_loss_weight=loss_weight,
                mirror_weight=mirror_weight,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"loss_weight": loss_weight, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_suite(model, stage, seed, n_eval):
    model.eval()
    return [eval_heldout(model, stage, seed, family, NOISE, n_eval) for family in HELDOUT_FAMILIES]


def mean_std(values):
    return stats.mean(values), stats.stdev(values) if len(values) > 1 else 0.0


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], row["family"]), []).append(row)
    out = []
    for (stage, family), group in groups.items():
        ratio_m, ratio_s = mean_std([r["mirror_conformer_ratio"] for r in group])
        recall_m, recall_s = mean_std([r["conformer_retrieval_at1"] for r in group])
        out.append(
            {
                "stage": stage,
                "family": family,
                "noise": NOISE,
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


def choose_best(summary, weights, tolerance=0.02):
    full = {r["family"]: r for r in summary if r["stage"] == "phase14_full"}
    candidates = []
    for weight in weights:
        stage = f"planar_loss_weight_{weight:g}x"
        rows = [r for r in summary if r["stage"] == stage]
        min_delta = min(r["conformer_retrieval_at1_mean"] - full[r["family"]]["conformer_retrieval_at1_mean"] for r in rows if r["family"] != "planar_triangle")
        planar = next(r for r in rows if r["family"] == "planar_triangle")
        candidates.append({"stage": stage, "weight": weight, "planar_recall": planar["conformer_retrieval_at1_mean"], "min_nonplanar_delta": min_delta})
    ok = [c for c in candidates if c["min_nonplanar_delta"] >= -tolerance]
    return max(ok or candidates, key=lambda c: (c["planar_recall"], c["min_nonplanar_delta"]))


def plot(summary, histories, weights, tag):
    stages = ["phase14_full"] + [f"planar_loss_weight_{w:g}x" for w in weights]
    colors = {"phase14_full": "#059669", "planar_loss_weight_2x": "#2563eb", "planar_loss_weight_3x": "#7c3aed", "planar_loss_weight_4x": "#dc2626"}
    x = np.arange(len(HELDOUT_FAMILIES))
    width = 0.22
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1 at noise 0.15", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        plt.figure(figsize=(9.5, 4.8), dpi=170)
        for i, stage in enumerate(stages):
            vals, errs = [], []
            for family in HELDOUT_FAMILIES:
                row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
                vals.append(row[metric])
                errs.append(row[err])
            xpos = x + (i - (len(stages) - 1) / 2) * width
            plt.bar(xpos, vals, width, label=stage, color=colors.get(stage))
            plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=0.8)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        if ylim:
            plt.ylim(*ylim)
        plt.xticks(x, HELDOUT_FAMILIES, rotation=12, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"Phase17 family loss weight scan: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()

    plt.figure(figsize=(7.5, 4.4), dpi=170)
    for weight in weights:
        part = [r for r in histories if r["loss_weight"] == weight]
        by_epoch = {}
        for r in part:
            by_epoch.setdefault(r["epoch"], []).append(r["loss"])
        xs = sorted(by_epoch)
        ys = [mean_std(by_epoch[e])[0] for e in xs]
        plt.plot(xs, ys, marker="o", label=f"{weight:g}x")
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase17 training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def table(rows):
    lines = ["| stage | held-out family | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | {r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |")
    return "\n".join(lines)


def write_report(summary, best, args, tag):
    full_planar = next(r for r in summary if r["stage"] == "phase14_full" and r["family"] == "planar_triangle")
    best_planar = next(r for r in summary if r["stage"] == best["stage"] and r["family"] == "planar_triangle")
    report = f"""# Phase17 Family Loss Weight Scan

## Purpose

Phase16 improved planar generalization by oversampling `planar_triangle`. Phase17 tests a cleaner alternative: keep the family counts balanced, but increase the `planar_triangle` mirror-negative loss weight.

## Configuration

- start checkpoint: Phase14 full
- planar loss weights tested: {args.weights}
- seeds: {args.seeds}
- epochs per weight: {args.epochs}
- train examples per family: {args.n_each}
- eval examples per held-out family: {args.n_eval}
- eval noise: {NOISE}
- learning rate: {args.lr}
- base mirror weight: {args.mirror_weight}

## Main Result

Best accepted setting: **{best['stage']}**.

Held-out `planar_triangle` Recall@1 changed from Phase14 **{full_planar['conformer_retrieval_at1_mean']:.3f}+-{full_planar['conformer_retrieval_at1_std']:.3f}** to **{best_planar['conformer_retrieval_at1_mean']:.3f}+-{best_planar['conformer_retrieval_at1_std']:.3f}**.

Worst non-planar delta for the selected setting is **{best['min_nonplanar_delta']:+.3f}**.

## Figures

![Recall]({(OUT / f"{tag}_recall.png").as_posix()})

![Ratio]({(OUT / f"{tag}_ratio.png").as_posix()})

![Loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Full Summary

{table(summary)}

## Interpretation

- If loss weighting beats Phase16 oversampling, it is the cleaner training rule.
- If it matches or underperforms oversampling, keep Phase16 `3x` as the practical checkpoint and treat further planar improvement as an architecture or generator-diversity problem.
"""
    (OUT / "PHASE17_FAMILY_LOSS_WEIGHT_SCAN_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(best):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase17 Family Loss Weight Scan\n" in text:
        return
    addition = f"""

# Phase17 Family Loss Weight Scan

Phase17 kept family counts balanced and increased only the `planar_triangle` mirror-negative loss weight.

![Phase17 recall]({(OUT / 'phase17_recall.png').as_posix()})

Best accepted setting: **{best['stage']}**, with planar Recall@1 **{best['planar_recall']:.3f}** and worst non-planar delta **{best['min_nonplanar_delta']:+.3f}**. Full report: `phase17_family_loss_weight_outputs/PHASE17_FAMILY_LOSS_WEIGHT_SCAN_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=float, default=[2.0, 3.0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=900)
    parser.add_argument("--n-eval", type=int, default=3000)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase17")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, histories = [], []
    for seed in args.seeds:
        raw.extend(eval_suite(load_phase14(seed), "phase14_full", seed, args.n_eval))
        for weight in args.weights:
            model, history = adapt(seed, weight, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight)
            weight_tag = f"{weight:g}x"
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed, "loss_weight": weight}, OUT / f"checkpoint_planar_loss_weight_{weight_tag}_seed{seed}.pt")
            histories.extend(history)
            raw.extend(eval_suite(model, f"planar_loss_weight_{weight:g}x", seed, args.n_eval))

    summary = summarize(raw)
    best = choose_best(summary, args.weights)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.weights, args.tag)
    write_report(summary, best, args, args.tag)
    if args.tag == "phase17":
        append_current_report(best)
    print(json.dumps({"out": str(OUT), "best": best, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
