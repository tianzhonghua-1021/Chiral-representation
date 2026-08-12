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
OUT = ROOT / "phase12_mixed_family_adaptation_outputs"
SEEDS = [20260809, 20260810, 20260811]
PLANAR_NOISES = [0.03, 0.10, 0.15]

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import evaluate as eval_central  # noqa: E402
from phase8_central_conformer_ssl import family_arrays, load_rows_and_coords, make_conformer, ssl_loss  # noqa: E402
from phase8_formal_central_axial_report import make_axial  # noqa: E402
from phase10_chem_like_planar_helical import embed, eval_one, make_family  # noqa: E402


def load_phase8_model(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE8 / f"checkpoint_final_phase8_seed{seed}_mw3.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model


def make_central_train(n, noise, seed):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "train")
    parent, mirror, rot = parent[:n], mirror[:n], rot[:n]
    conf = make_conformer(parent, noise, np.random.default_rng(seed))
    return parent, mirror, rot, conf


def make_mixed_train(n_each, noise, seed):
    chunks = [make_central_train(n_each, 0.035, seed)]
    axial = make_axial(n=n_each, noise=0.08, seed=seed)
    chunks.append(axial[:4])
    chunks.append(make_family("planar_chem_like", n_each, noise, seed))
    chunks.append(make_family("helical_chem_like", n_each, noise, seed))
    return [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]


def train_mixed_adapter(seed, epochs, batch_size, n_each, train_noise, lr, mirror_weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase8_model(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf = make_mixed_train(n_each, train_noise, seed)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase12 mixed adapt seed {seed}"):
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


def eval_axial(model, seed, noise=0.08, n=3000):
    parent, mirror, rot, conf, _theta = make_axial(n=n, noise=noise, seed=20260809)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "checkpoint_seed": seed,
        "family": "axial",
        "noise": noise,
        "n": n,
        "mirror_distance_mean": float(mirror_dist.mean()),
        "rotation_distance_mean": float(rot_dist.mean()),
        "conformer_distance_mean": float(conf_dist.mean()),
        "mirror_conformer_ratio": float(mirror_dist.mean() / (conf_dist.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


def eval_central_retention(model, seed, noise=0.035):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "test")
    conf = make_conformer(parent, noise, np.random.default_rng(20260809))
    out = eval_central(model, parent, mirror, rot, conf)
    return {
        "checkpoint_seed": seed,
        "family": "central",
        "noise": noise,
        "n": len(parent),
        "mirror_distance_mean": out["mirror_distance_mean"],
        "rotation_distance_mean": out["rotation_distance_mean"],
        "conformer_distance_mean": out["conformer_distance_mean"],
        "mirror_conformer_ratio": out["mirror_conformer_ratio"],
        "conformer_retrieval_at1": out["conformer_retrieval_at1"],
    }


def eval_suite(model, seed, stage, n_eval):
    rows = []
    for noise in PLANAR_NOISES:
        row = eval_one(model, seed, "planar_chem_like", noise, n_eval)
        row["stage"] = stage
        rows.append(row)
    row = eval_one(model, seed, "helical_chem_like", 0.15, n_eval)
    row["stage"] = stage
    rows.append(row)
    for row in [eval_axial(model, seed), eval_central_retention(model, seed)]:
        row["stage"] = stage
        rows.append(row)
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
                "mirror_conformer_ratio_mean": ratio_m,
                "mirror_conformer_ratio_std": ratio_s,
                "conformer_retrieval_at1_mean": recall_m,
                "conformer_retrieval_at1_std": recall_s,
                "mirror_distance_mean": mean_std([r["mirror_distance_mean"] for r in group])[0],
                "conformer_distance_mean": mean_std([r["conformer_distance_mean"] for r in group])[0],
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["noise"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary, histories, tag):
    stages = ["base", "mixed_adapted"]
    labels = {"base": "Phase8 base", "mixed_adapted": "Mixed adapted"}
    x = np.arange(len(PLANAR_NOISES))
    width = 0.36
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Conformer Recall@1", "planar_recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "planar_ratio", None),
    ]:
        plt.figure(figsize=(8.0, 4.6), dpi=170)
        for i, stage in enumerate(stages):
            part = sorted([r for r in summary if r["family"] == "planar_chem_like" and r["stage"] == stage], key=lambda r: r["noise"])
            vals = [r[metric] for r in part]
            errs = [r[err] for r in part]
            plt.bar(x + (i - 0.5) * width, vals, width, label=labels[stage])
            plt.errorbar(x + (i - 0.5) * width, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=1)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        if ylim:
            plt.ylim(*ylim)
        plt.xticks(x, [str(n) for n in PLANAR_NOISES])
        plt.xlabel("planar conformer noise")
        plt.ylabel(ylabel)
        plt.title(f"Phase12 mixed adaptation: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}_before_after.png")
        plt.close()

    keep = [("central", 0.035, "central"), ("axial", 0.08, "axial"), ("helical_chem_like", 0.15, "helical")]
    x = np.arange(len(keep))
    plt.figure(figsize=(7.4, 4.4), dpi=170)
    for i, stage in enumerate(stages):
        vals, errs = [], []
        for family, noise, _label in keep:
            row = next(r for r in summary if r["family"] == family and r["noise"] == noise and r["stage"] == stage)
            vals.append(row["conformer_retrieval_at1_mean"])
            errs.append(row["conformer_retrieval_at1_std"])
        plt.bar(x + (i - 0.5) * width, vals, width, label=labels[stage])
        plt.errorbar(x + (i - 0.5) * width, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=1)
    plt.xticks(x, [k[2] for k in keep])
    plt.ylim(0.0, 1.04)
    plt.ylabel("Conformer Recall@1")
    plt.title("Phase12 retention check")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_retention_recall_before_after.png")
    plt.close()

    plt.figure(figsize=(7.2, 4.2), dpi=170)
    for seed in sorted({r["seed"] for r in histories}):
        part = [r for r in histories if r["seed"] == seed]
        plt.plot([r["epoch"] for r in part], [r["loss"] for r in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase12 mixed adaptation loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def table(rows):
    lines = ["| stage | family | noise | ratio mean+-std | Recall@1 mean+-std |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['family']} | {r['noise']:.3f} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | {r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |")
    return "\n".join(lines)


def write_report(summary, args, tag):
    p_base = next(r for r in summary if r["stage"] == "base" and r["family"] == "planar_chem_like" and r["noise"] == 0.15)
    p_adapt = next(r for r in summary if r["stage"] == "mixed_adapted" and r["family"] == "planar_chem_like" and r["noise"] == 0.15)
    c_base = next(r for r in summary if r["stage"] == "base" and r["family"] == "central")
    c_adapt = next(r for r in summary if r["stage"] == "mixed_adapted" and r["family"] == "central")
    report = f"""# Phase12 Mixed-family Adaptation

## Why This Phase Exists

Phase11 showed that planar-only adaptation is not enough: it narrowed seed variance but reduced planar retrieval and hurt central/axial retention.

Phase12 therefore uses a mixed synthetic library during adaptation:

- central chirality
- axial chirality
- chem-like planar chirality
- chem-like helical chirality

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- train examples per family: {args.n_each}
- eval examples: {args.n_eval}
- planar/helical train noise: {args.train_noise}
- learning rate: {args.lr}
- mirror weight: {args.mirror_weight}

## Main Result

Hard planar noise (`0.15`) Recall@1 changed from **{p_base['conformer_retrieval_at1_mean']:.3f}+-{p_base['conformer_retrieval_at1_std']:.3f}** to **{p_adapt['conformer_retrieval_at1_mean']:.3f}+-{p_adapt['conformer_retrieval_at1_std']:.3f}**.

Central retention changed from **{c_base['conformer_retrieval_at1_mean']:.3f}+-{c_base['conformer_retrieval_at1_std']:.3f}** to **{c_adapt['conformer_retrieval_at1_mean']:.3f}+-{c_adapt['conformer_retrieval_at1_std']:.3f}**.

## Figures

![Planar Recall]({(OUT / f"{tag}_planar_recall_before_after.png").as_posix()})

![Planar Ratio]({(OUT / f"{tag}_planar_ratio_before_after.png").as_posix()})

![Retention Recall]({(OUT / f"{tag}_retention_recall_before_after.png").as_posix()})

![Loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Full Summary

{table(summary)}

## Current Interpretation

- Mixed-family adaptation is accepted only if planar improves without a material central/axial/helical drop.
- If planar still does not improve, the bottleneck is probably representational, not just training coverage.
- In that case the next practical move is an explicit planar handedness feature/channel, then re-run this same mixed-family protocol.
"""
    (OUT / "PHASE12_MIXED_FAMILY_ADAPTATION_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    report_path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = report_path.read_text(encoding="utf-8")
    if "\n# Phase12 Mixed-family Adaptation\n" in text:
        return
    p_base = next(r for r in summary if r["stage"] == "base" and r["family"] == "planar_chem_like" and r["noise"] == 0.15)
    p_adapt = next(r for r in summary if r["stage"] == "mixed_adapted" and r["family"] == "planar_chem_like" and r["noise"] == 0.15)
    addition = f"""

# Phase12 Mixed-family Adaptation

Phase12 tested a mixed synthetic adaptation set after Phase11 showed planar-only adaptation caused forgetting.

![Phase12 planar recall]({(OUT / 'phase12_planar_recall_before_after.png').as_posix()})

![Phase12 retention]({(OUT / 'phase12_retention_recall_before_after.png').as_posix()})

Hard planar noise (`0.15`) Recall@1 changed from **{p_base['conformer_retrieval_at1_mean']:.3f}+-{p_base['conformer_retrieval_at1_std']:.3f}** to **{p_adapt['conformer_retrieval_at1_mean']:.3f}+-{p_adapt['conformer_retrieval_at1_std']:.3f}**. Full table: `phase12_mixed_family_adaptation_outputs/PHASE12_MIXED_FAMILY_ADAPTATION_REPORT.md`.
"""
    with report_path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=1500)
    parser.add_argument("--n-eval", type=int, default=5000)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase12")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw_rows, histories = [], []
    for seed in args.seeds:
        base = load_phase8_model(seed)
        raw_rows.extend(eval_suite(base, seed, "base", args.n_eval))
        adapted, history = train_mixed_adapter(seed, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight)
        torch.save({"model": adapted.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_mixed_adapted_seed{seed}.pt")
        histories.extend(history)
        raw_rows.extend(eval_suite(adapted, seed, "mixed_adapted", args.n_eval))

    summary = summarize(raw_rows)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw_rows)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_results(summary, histories, args.tag)
    write_report(summary, args, args.tag)
    if args.tag == "phase12":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
