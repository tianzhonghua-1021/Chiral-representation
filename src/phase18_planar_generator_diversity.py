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
PHASE16 = ROOT / "phase16_planar_weight_scan_outputs"
OUT = ROOT / "phase18_planar_generator_diversity_outputs"
SEEDS = [20260809, 20260810, 20260811]
TRAIN_FAMILIES = ["central", "axial", "planar_chem", "helical_chem", "planar_triangle", "planar_rectangle", "planar_trapezoid"]
EVAL_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import family_arrays, load_rows_and_coords, make_conformer, ssl_loss  # noqa: E402
from phase8_formal_central_axial_report import make_axial  # noqa: E402
from phase10_chem_like_planar_helical import make_family as make_chem_family  # noqa: E402
from phase10_chem_like_planar_helical import pairwise_distances, random_rotation  # noqa: E402
from phase13_heldout_geometry_generalization import make_family as make_heldout_family  # noqa: E402


def normalize_bonds(p, bonds, target=1.0, passes=4):
    p = p.copy()
    for _ in range(passes):
        for i, j in bonds:
            vec = p[:, j] - p[:, i]
            dist = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            delta = 0.5 * (dist - target) * vec / dist
            p[:, i] += delta
            p[:, j] -= delta
    return p.astype("float32")


def planar_score(x):
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    handle = x[:, 4] - x[:, :4].mean(axis=1)
    return np.einsum("ij,ij->i", normal, handle)


def make_central(n, seed):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "train")
    parent, mirror, rot = parent[:n], mirror[:n], rot[:n]
    conf = make_conformer(parent, 0.035, np.random.default_rng(seed))
    return parent, mirror, rot, conf


def planar_base(family):
    if family == "planar_rectangle":
        return np.array([[-1.05, -0.55, 0], [1.05, -0.55, 0], [1.05, 0.55, 0], [-1.05, 0.55, 0], [0.35, -0.10, 0.90]], dtype=np.float32)
    if family == "planar_trapezoid":
        return np.array([[-1.00, -0.62, 0], [1.00, -0.62, 0], [0.58, 0.72, 0], [-0.78, 0.52, 0], [-0.25, 0.05, 0.90]], dtype=np.float32)
    if family == "planar_offset":
        return np.array([[-0.82, -0.68, 0], [0.88, -0.48, 0], [0.62, 0.82, 0], [-0.72, 0.60, 0], [0.82, 0.18, 0.90]], dtype=np.float32)
    raise ValueError(family)


def make_planar_variant(family, n, noise, seed):
    rng = np.random.default_rng(seed + int(noise * 10000))
    parent = np.repeat(planar_base(family)[None], n, axis=0)
    parent[:, :4, :2] += rng.normal(scale=0.10, size=(n, 4, 2)).astype("float32")
    parent[:, :4, 2] += rng.normal(scale=0.018, size=(n, 4)).astype("float32")
    parent[:, 4, :2] += rng.normal(scale=0.22, size=(n, 2)).astype("float32")
    parent[:, 4, 2] = rng.uniform(0.45, 1.30, size=n).astype("float32")
    parent = normalize_bonds(parent, [(0, 1), (1, 2), (2, 3), (3, 0)], target=1.25, passes=3)
    parent -= parent.mean(axis=1, keepdims=True)

    mirror = parent.copy()
    mirror[:, :, 0] *= -1
    rot = np.stack([x @ random_rotation(rng).T for x in parent]).astype("float32")
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf = normalize_bonds(conf, [(0, 1), (1, 2), (2, 3), (3, 0)], target=1.25, passes=2)
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(planar_score(conf)) != np.sign(planar_score(parent))
    conf[bad] = parent[bad]
    return parent.astype("float32"), mirror.astype("float32"), rot.astype("float32"), conf.astype("float32")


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
    if name in {"planar_rectangle", "planar_trapezoid"}:
        return make_planar_variant(name, n, noise, seed)
    raise ValueError(name)


def make_eval_family(name, n, noise, seed):
    if name in {"central_skewed", "axial_wide", "planar_triangle", "helical_irregular"}:
        return make_heldout_family(name, n, noise, seed)
    if name in {"planar_rectangle", "planar_trapezoid", "planar_offset"}:
        return make_planar_variant(name, n, noise, seed)
    raise ValueError(name)


def load_phase16(seed):
    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE16 / f"checkpoint_planar_weight_3x_seed{seed}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model


def make_train(n_each, train_noise, seed):
    chunks = [make_train_family(name, n_each, train_noise, seed + i * 1009) for i, name in enumerate(TRAIN_FAMILIES)]
    return [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]


def adapt(seed, epochs, batch_size, n_each, train_noise, lr, mirror_weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase16(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf = make_train(n_each, train_noise, seed)
    p_t, m_t, r_t, c_t = [torch.tensor(x) for x in [parent, mirror, rot, conf]]
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase18 diversity seed {seed}"):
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


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, stage, seed, family, n_eval):
    parent, mirror, rot, conf = make_eval_family(family, n_eval, NOISE, seed=20288000 + seed % 1000)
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


def eval_suite(model, stage, seed, n_eval):
    model.eval()
    return [eval_one(model, stage, seed, family, n_eval) for family in EVAL_FAMILIES]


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


def plot(summary, histories, tag):
    stages = ["phase16_best", "phase18_planar_diverse"]
    colors = {"phase16_best": "#7c3aed", "phase18_planar_diverse": "#dc2626"}
    x = np.arange(len(EVAL_FAMILIES))
    width = 0.34
    for metric, err, ylabel, suffix, ylim in [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1 at noise 0.15", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
    ]:
        plt.figure(figsize=(10.5, 4.9), dpi=170)
        for i, stage in enumerate(stages):
            vals, errs = [], []
            for family in EVAL_FAMILIES:
                row = next(r for r in summary if r["stage"] == stage and r["family"] == family)
                vals.append(row[metric])
                errs.append(row[err])
            xpos = x + (i - 0.5) * width
            plt.bar(xpos, vals, width, label=stage, color=colors[stage])
            plt.errorbar(xpos, vals, yerr=errs, fmt="none", color="black", capsize=3, linewidth=0.8)
        if "ratio" in metric:
            plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
        if ylim:
            plt.ylim(*ylim)
        plt.xticks(x, EVAL_FAMILIES, rotation=16, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"Phase18 planar generator diversity: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()

    plt.figure(figsize=(7.2, 4.2), dpi=170)
    by_epoch = {}
    for row in histories:
        by_epoch.setdefault(row["epoch"], []).append(row["loss"])
    xs = sorted(by_epoch)
    plt.plot(xs, [mean_std(by_epoch[e])[0] for e in xs], marker="o", color="#dc2626")
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase18 training loss")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def table(rows):
    lines = ["| stage | eval family | ratio mean+-std | Recall@1 mean+-std |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} |"
        )
    return "\n".join(lines)


def choose(summary):
    base = {r["family"]: r for r in summary if r["stage"] == "phase16_best"}
    new = {r["family"]: r for r in summary if r["stage"] == "phase18_planar_diverse"}
    planar_eval = ["planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset"]
    non_planar = ["central_skewed", "axial_wide", "helical_irregular"]
    return {
        "planar_mean_delta": float(np.mean([new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval])),
        "planar_min_delta": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval)),
        "nonplanar_min_delta": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in non_planar)),
        "new_planar_offset_recall": new["planar_offset"]["conformer_retrieval_at1_mean"],
    }


def write_report(summary, verdict, args, tag):
    report = f"""# Phase18 Planar Generator Diversity

## Purpose

Phase16 showed that repeated `planar_triangle` replay is the best practical checkpoint so far. Phase18 tests the next minimal hypothesis: planar generalization may improve if the adaptation library contains more planar shapes instead of only more copies of the same triangular shape.

## Construction

Training starts from the Phase16 `planar_weight_3x` checkpoint family and adapts with these synthetic families:

- central
- axial
- planar_chem
- helical_chem
- planar_triangle
- planar_rectangle
- planar_trapezoid

Evaluation uses high-noise `0.15` held-out families, including a new unseen planar shape `planar_offset`.

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- train examples per family: {args.n_each}
- eval examples per family: {args.n_eval}
- train noise: {args.train_noise}
- eval noise: {NOISE}
- mirror weight: {args.mirror_weight}
- learning rate: {args.lr}

## Main Result

- mean planar Recall@1 delta vs Phase16: **{verdict['planar_mean_delta']:+.3f}**
- worst planar Recall@1 delta vs Phase16: **{verdict['planar_min_delta']:+.3f}**
- worst non-planar Recall@1 delta vs Phase16: **{verdict['nonplanar_min_delta']:+.3f}**
- unseen `planar_offset` Recall@1 after Phase18: **{verdict['new_planar_offset_recall']:.3f}**

## Figures

![Recall]({(OUT / f"{tag}_recall.png").as_posix()})

![Ratio]({(OUT / f"{tag}_ratio.png").as_posix()})

![Loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Full Summary

{table(summary)}

## Interpretation

If Phase18 improves unseen planar families without reducing central, axial, or helical transfer, planar generator diversity is a useful next step. If it mainly improves seen planar variants but not `planar_offset`, the next bottleneck is architectural: the encoder may need a more explicit local planar handedness channel.
"""
    (OUT / "PHASE18_PLANAR_GENERATOR_DIVERSITY_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(verdict):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase18 Planar Generator Diversity\n" in text:
        return
    addition = f"""

# Phase18 Planar Generator Diversity

Phase18 continued from the Phase16 `planar_weight_3x` checkpoints and added `planar_rectangle` plus `planar_trapezoid` to the adaptation library.

![Phase18 recall]({(OUT / 'phase18_recall.png').as_posix()})

Mean planar Recall@1 delta vs Phase16: **{verdict['planar_mean_delta']:+.3f}**. Worst non-planar delta: **{verdict['nonplanar_min_delta']:+.3f}**. Full report: `phase18_planar_generator_diversity_outputs/PHASE18_PLANAR_GENERATOR_DIVERSITY_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-each", type=int, default=650)
    parser.add_argument("--n-eval", type=int, default=2500)
    parser.add_argument("--train-noise", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase18")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, histories = [], []
    for seed in args.seeds:
        raw.extend(eval_suite(load_phase16(seed), "phase16_best", seed, args.n_eval))
        model, history = adapt(seed, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_planar_generator_diverse_seed{seed}.pt")
        histories.extend(history)
        raw.extend(eval_suite(model, "phase18_planar_diverse", seed, args.n_eval))

    summary = summarize(raw)
    verdict = choose(summary)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.tag)
    write_report(summary, verdict, args, args.tag)
    if args.tag == "phase18":
        append_current_report(verdict)
    print(json.dumps({"out": str(OUT), "verdict": verdict, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
