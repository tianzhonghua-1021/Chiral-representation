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
PHASE16 = ROOT / "phase16_planar_weight_scan_outputs"
OUT = ROOT / "phase20_trainable_planar_channel_outputs"
SEEDS = [20260809, 20260810, 20260811]
TRAIN_FAMILIES = ["central", "axial", "planar_chem", "helical_chem", "planar_triangle", "planar_rectangle", "planar_trapezoid"]
EVAL_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import ssl_loss  # noqa: E402
from phase10_chem_like_planar_helical import pairwise_distances  # noqa: E402
from phase18_planar_generator_diversity import make_eval_family, make_train_family  # noqa: E402


class TrainablePlanarChannel(nn.Module):
    def __init__(self, encoder, alpha=0.35):
        super().__init__()
        self.encoder = encoder
        init = -20.0 if alpha <= 0 else float(np.log(np.exp(alpha) - 1.0))
        self.log_alpha = nn.Parameter(torch.tensor(init, dtype=torch.float32))

    def signed_planar(self, coords):
        centered = coords - coords.mean(dim=1, keepdim=True)
        normal = torch.cross(centered[:, 1] - centered[:, 0], centered[:, 2] - centered[:, 0], dim=-1)
        handle = centered[:, 4] - centered[:, :4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1, keepdim=True)
        scale = torch.linalg.norm(normal, dim=-1, keepdim=True) * torch.linalg.norm(handle, dim=-1, keepdim=True) + 1e-9
        return torch.tanh(signed / scale)

    def forward(self, coords):
        z = self.encoder(coords)
        alpha = nn.functional.softplus(self.log_alpha)
        return nn.functional.normalize(torch.cat([z, alpha * self.signed_planar(coords)], dim=-1), dim=-1)


def load_phase16(seed, alpha):
    encoder = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE16 / f"checkpoint_planar_weight_3x_seed{seed}.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(ckpt["model"])
    return TrainablePlanarChannel(encoder, alpha)


def make_train(n_each, train_noise, seed):
    chunks = [make_train_family(name, n_each, train_noise, seed + i * 1009) for i, name in enumerate(TRAIN_FAMILIES)]
    return [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]


def adapt(seed, args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase16(seed, args.init_alpha)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    parent, mirror, rot, conf = make_train(args.n_each, args.train_noise, seed)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase20 trainable channel seed {seed}"):
        order = rng.permutation(len(parent))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + args.batch_size])
            loss = ssl_loss(model(p_t[idx]), model(r_t[idx]), model(c_t[idx]), model(m_t[idx]), mirror_weight=args.mirror_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses)), "alpha": float(nn.functional.softplus(model.log_alpha).detach())})
    return model, history


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, stage, seed, family, n_eval):
    parent, mirror, rot, conf = make_eval_family(family, n_eval, NOISE, seed=20292000 + seed % 1000)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "stage": stage,
        "checkpoint_seed": seed,
        "family": family,
        "noise": NOISE,
        "n": n_eval,
        "distance_delta_max": float(np.max(np.abs(pairwise_distances(parent) - pairwise_distances(mirror)))),
        "rotation_distance_mean": float(rot_dist.mean()),
        "mirror_distance_mean": float(mirror_dist.mean()),
        "conformer_distance_mean": float(conf_dist.mean()),
        "mirror_conformer_ratio": float(mirror_dist.mean() / (conf_dist.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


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


def verdict(summary):
    base = {r["family"]: r for r in summary if r["stage"] == "explicit_alpha_0.35"}
    new = {r["family"]: r for r in summary if r["stage"] == "phase20_trainable"}
    planar = ["planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset"]
    nonplanar = ["central_skewed", "axial_wide", "helical_irregular"]
    return {
        "planar_mean_delta_vs_phase19": float(np.mean([new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar])),
        "planar_min_delta_vs_phase19": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar)),
        "nonplanar_min_delta_vs_phase19": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in nonplanar)),
        "planar_triangle_recall": new["planar_triangle"]["conformer_retrieval_at1_mean"],
        "planar_trapezoid_recall": new["planar_trapezoid"]["conformer_retrieval_at1_mean"],
        "planar_offset_recall": new["planar_offset"]["conformer_retrieval_at1_mean"],
    }


def plot(summary, history, tag):
    stages = ["phase16_best", "explicit_alpha_0.35", "phase20_trainable"]
    colors = {"phase16_best": "#7c3aed", "explicit_alpha_0.35": "#2563eb", "phase20_trainable": "#dc2626"}
    x = np.arange(len(EVAL_FAMILIES))
    width = 0.24
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1 at noise 0.15", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        plt.figure(figsize=(10.8, 5.0), dpi=170)
        for i, stage in enumerate(stages):
            vals, errs = [], []
            for family in EVAL_FAMILIES:
                row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
                vals.append(row[metric])
                errs.append(row[err])
            xpos = x + (i - 1) * width
            plt.bar(xpos, vals, width, label=stage, color=colors[stage])
            plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=0.8)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        if ylim:
            plt.ylim(*ylim)
        plt.xticks(x, EVAL_FAMILIES, rotation=16, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"Phase20 trainable planar channel: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()

    plt.figure(figsize=(7.5, 4.4), dpi=170)
    for key, color in [("loss", "#111827"), ("alpha", "#dc2626")]:
        by_epoch = {}
        for row in history:
            by_epoch.setdefault(row["epoch"], []).append(row[key])
        xs = sorted(by_epoch)
        plt.plot(xs, [mean_std(by_epoch[e])[0] for e in xs], marker="o", label=key, color=color)
    plt.xlabel("epoch")
    plt.title("Phase20 training trace")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_training_trace.png")
    plt.close()


def table(rows):
    lines = ["| stage | eval family | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def write_report(summary, history, v, args, tag):
    final_alpha = mean_std([r["alpha"] for r in history if r["epoch"] == args.epochs])
    report = f"""# Phase20 Trainable Planar Channel

## Purpose

Phase19 showed that appending an explicit signed planar scalar improves planar retrieval. Phase20 makes that scalar part of a trainable encoder and continues SSL adaptation from the Phase16 `planar_weight_3x` checkpoints.

## Representation

```text
z = TinyGCPNetLike(coords)
signed = tanh(dot(cross(x1 - x0, x2 - x0), x4 - mean(x0..x3)) / scale)
representation = normalize([z, softplus(log_alpha) * signed])
```

Both the original encoder and `log_alpha` are trainable.

## Configuration

- start checkpoint: Phase16 `planar_weight_3x`
- comparison baselines: Phase16 and Phase19 `explicit_alpha_0.35`
- seeds: {args.seeds}
- epochs: {args.epochs}
- train examples per family: {args.n_each}
- eval examples per family: {args.n_eval}
- train noise: {args.train_noise}
- eval noise: {NOISE}
- init alpha: {args.init_alpha}
- final alpha mean+-std: {final_alpha[0]:.3f}+-{final_alpha[1]:.3f}
- learning rate: {args.lr}
- mirror weight: {args.mirror_weight}

## Main Result

Compared with Phase19 explicit post-hoc channel:

- mean planar Recall@1 delta: **{v['planar_mean_delta_vs_phase19']:+.3f}**
- worst planar Recall@1 delta: **{v['planar_min_delta_vs_phase19']:+.3f}**
- worst non-planar Recall@1 delta: **{v['nonplanar_min_delta_vs_phase19']:+.3f}**
- `planar_triangle` Recall@1: **{v['planar_triangle_recall']:.3f}**
- `planar_trapezoid` Recall@1: **{v['planar_trapezoid_recall']:.3f}**
- unseen `planar_offset` Recall@1: **{v['planar_offset_recall']:.3f}**

## Figures

![Recall]({(OUT / f"{tag}_recall.png").as_posix()})

![Ratio]({(OUT / f"{tag}_ratio.png").as_posix()})

![Training trace]({(OUT / f"{tag}_training_trace.png").as_posix()})

## Full Summary

{table(summary)}

## Interpretation

If Phase20 beats Phase19, the trainable channel should replace the post-hoc representation. If it does not, Phase19 remains the cleaner practical representation and Phase20 tells us that further fine-tuning is not needed for this synthetic benchmark.
"""
    (OUT / "PHASE20_TRAINABLE_PLANAR_CHANNEL_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(v):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase20 Trainable Planar Channel\n" in text:
        return
    addition = f"""

# Phase20 Trainable Planar Channel

Phase20 folded the Phase19 signed planar scalar into a trainable encoder and continued SSL adaptation from the Phase16 checkpoints.

![Phase20 recall]({(OUT / 'phase20_recall.png').as_posix()})

Mean planar delta vs Phase19: **{v['planar_mean_delta_vs_phase19']:+.3f}**. Worst non-planar delta vs Phase19: **{v['nonplanar_min_delta_vs_phase19']:+.3f}**. Full report: `phase20_trainable_planar_channel_outputs/PHASE20_TRAINABLE_PLANAR_CHANNEL_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=750)
    parser.add_argument("--n-eval", type=int, default=3000)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--init-alpha", type=float, default=0.35)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase20")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, history = [], []
    for seed in args.seeds:
        raw.extend([eval_one(load_phase16(seed, 0.0), "phase16_best", seed, f, args.n_eval) for f in EVAL_FAMILIES])
        raw.extend([eval_one(load_phase16(seed, 0.35), "explicit_alpha_0.35", seed, f, args.n_eval) for f in EVAL_FAMILIES])
        model, h = adapt(seed, args)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_trainable_planar_channel_seed{seed}.pt")
        history.extend(h)
        raw.extend([eval_one(model, "phase20_trainable", seed, f, args.n_eval) for f in EVAL_FAMILIES])

    summary = summarize(raw)
    v = verdict(summary)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", history)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, history, args.tag)
    write_report(summary, history, v, args, args.tag)
    if args.tag == "phase20":
        append_current_report(v)
    print(json.dumps({"out": str(OUT), "verdict": v, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
