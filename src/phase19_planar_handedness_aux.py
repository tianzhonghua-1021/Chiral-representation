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
OUT = ROOT / "phase19_planar_handedness_aux_outputs"
SEEDS = [20260809, 20260810, 20260811]
TRAIN_FAMILIES = ["central", "axial", "planar_chem", "helical_chem", "planar_triangle", "planar_rectangle", "planar_trapezoid"]
EVAL_FAMILIES = ["central_skewed", "axial_wide", "planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset", "helical_irregular"]
NOISE = 0.15

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase8_central_conformer_ssl import family_arrays, load_rows_and_coords, make_conformer, ssl_loss  # noqa: E402
from phase8_formal_central_axial_report import make_axial  # noqa: E402
from phase10_chem_like_planar_helical import helical_score, make_family as make_chem_family  # noqa: E402
from phase10_chem_like_planar_helical import pairwise_distances, planar_score as chem_planar_score, random_rotation  # noqa: E402
from phase13_heldout_geometry_generalization import make_family as make_heldout_family  # noqa: E402
from phase13_heldout_geometry_generalization import score as heldout_score  # noqa: E402
from phase18_planar_generator_diversity import make_planar_variant, planar_score as variant_planar_score  # noqa: E402


def sign01(x):
    return (x > 0).astype("float32")


class EncoderWithHandedHead(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, coords, return_logit=False):
        z = self.encoder(coords)
        if return_logit:
            return z, self.head(z).squeeze(-1)
        return z


def load_phase16(seed):
    encoder = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    ckpt = torch.load(PHASE16 / f"checkpoint_planar_weight_3x_seed{seed}.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(ckpt["model"])
    return EncoderWithHandedHead(encoder)


def make_central(n, seed):
    rows, coords = load_rows_and_coords()
    _fams, parent, mirror, rot = family_arrays(rows, coords, "train")
    parent, mirror, rot = parent[:n], mirror[:n], rot[:n]
    conf = make_conformer(parent, 0.035, np.random.default_rng(seed))
    return parent, mirror, rot, conf


def central_score(x):
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    return np.einsum("ij,ij->i", np.cross(a, b), c)


def axial_score(x):
    lower = x[:, 1] - x[:, 2]
    upper = x[:, 3] - x[:, 4]
    axis = 0.5 * (x[:, 3] + x[:, 4]) - 0.5 * (x[:, 1] + x[:, 2])
    return np.einsum("ij,ij->i", np.cross(lower, upper), axis)


def family_score(name, x):
    if name == "central":
        return central_score(x)
    if name == "axial":
        return axial_score(x)
    if name == "planar_chem":
        return chem_planar_score(x)
    if name == "helical_chem":
        return helical_score(x)
    if name == "planar_triangle":
        return heldout_score("planar_triangle", x)
    if name in {"planar_rectangle", "planar_trapezoid", "planar_offset"}:
        return variant_planar_score(x)
    if name in {"central_skewed", "axial_wide", "helical_irregular"}:
        return heldout_score(name, x)
    raise ValueError(name)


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


def make_train(n_each, train_noise, seed):
    chunks = []
    labels = []
    for i, name in enumerate(TRAIN_FAMILIES):
        parent, mirror, rot, conf = make_train_family(name, n_each, train_noise, seed + i * 1009)
        chunks.append((parent, mirror, rot, conf))
        labels.append(sign01(family_score(name, parent)))
    arrays = [np.concatenate(parts, axis=0).astype("float32") for parts in zip(*chunks)]
    return (*arrays, np.concatenate(labels, axis=0).astype("float32"))


def aux_loss(model, x, y):
    _z, logit = model(x, return_logit=True)
    return nn.functional.binary_cross_entropy_with_logits(logit, y)


def adapt(seed, epochs, batch_size, n_each, train_noise, lr, mirror_weight, aux_weight, freeze_encoder):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_phase16(seed)
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    parent, mirror, rot, conf, y = make_train(n_each, train_noise, seed)
    p_t, m_t, r_t, c_t, y_t = [torch.tensor(x) for x in [parent, mirror, rot, conf, y]]
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase19 aux seed {seed}"):
        order = rng.permutation(len(parent))
        losses, ssl_losses, aux_losses = [], [], []
        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + batch_size])
            ssl = ssl_loss(model(p_t[idx]), model(r_t[idx]), model(c_t[idx]), model(m_t[idx]), mirror_weight=mirror_weight)
            aux_x = torch.cat([p_t[idx], m_t[idx]], dim=0)
            aux_y = torch.cat([y_t[idx], 1.0 - y_t[idx]], dim=0)
            aux = aux_loss(model, aux_x, aux_y)
            loss = ssl + aux_weight * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            ssl_losses.append(float(ssl.detach()))
            aux_losses.append(float(aux.detach()))
        history.append(
            {
                "seed": seed,
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "ssl_loss": float(np.mean(ssl_losses)),
                "aux_loss": float(np.mean(aux_losses)),
            }
        )
    return model, history


def embed(model, x):
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_one(model, stage, seed, family, n_eval):
    parent, mirror, rot, conf = make_eval_family(family, n_eval, NOISE, seed=20289000 + seed % 1000)
    with torch.no_grad():
        zp, logit_p = model(torch.tensor(parent), return_logit=True)
        zm, logit_m = model(torch.tensor(mirror), return_logit=True)
        zr = model(torch.tensor(rot))
        zc = model(torch.tensor(conf))
    zp, zm, zr, zc = [x.cpu().numpy() for x in [zp, zm, zr, zc]]
    y = sign01(family_score(family, parent))
    pred_p = (logit_p.cpu().numpy() > 0).astype("float32")
    pred_m = (logit_m.cpu().numpy() > 0).astype("float32")
    aux_acc = float(0.5 * (np.mean(pred_p == y) + np.mean(pred_m == (1.0 - y))))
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
        "aux_handedness_acc": aux_acc,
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
        aux_m, aux_s = mean_std([r["aux_handedness_acc"] for r in group])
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
                "aux_handedness_acc_mean": aux_m,
                "aux_handedness_acc_std": aux_s,
            }
        )
    return sorted(out, key=lambda r: (r["family"], r["stage"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, histories, tag):
    stages = ["phase16_best", "phase19_aux"]
    colors = {"phase16_best": "#7c3aed", "phase19_aux": "#ea580c"}
    x = np.arange(len(EVAL_FAMILIES))
    width = 0.34
    specs = [
        ("conformer_retrieval_at1_mean", "conformer_retrieval_at1_std", "Recall@1 at noise 0.15", "recall", (0, 1.04)),
        ("mirror_conformer_ratio_mean", "mirror_conformer_ratio_std", "Mirror/conformer ratio", "ratio", None),
        ("aux_handedness_acc_mean", "aux_handedness_acc_std", "Aux handedness accuracy", "aux_acc", (0, 1.04)),
    ]
    for metric, err, ylabel, suffix, ylim in specs:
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
        plt.title(f"Phase19 planar handedness auxiliary: {ylabel}")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{suffix}.png")
        plt.close()

    plt.figure(figsize=(7.2, 4.2), dpi=170)
    for key, color in [("loss", "#111827"), ("ssl_loss", "#7c3aed"), ("aux_loss", "#ea580c")]:
        by_epoch = {}
        for row in histories:
            by_epoch.setdefault(row["epoch"], []).append(row[key])
        xs = sorted(by_epoch)
        plt.plot(xs, [mean_std(by_epoch[e])[0] for e in xs], marker="o", label=key, color=color)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Phase19 training losses")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def table(rows):
    lines = ["| stage | eval family | ratio mean+-std | Recall@1 mean+-std | aux acc mean+-std |", "|---|---|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['family']} | {r['mirror_conformer_ratio_mean']:.3f}+-{r['mirror_conformer_ratio_std']:.3f} | "
            f"{r['conformer_retrieval_at1_mean']:.3f}+-{r['conformer_retrieval_at1_std']:.3f} | "
            f"{r['aux_handedness_acc_mean']:.3f}+-{r['aux_handedness_acc_std']:.3f} |"
        )
    return "\n".join(lines)


def choose(summary):
    base = {r["family"]: r for r in summary if r["stage"] == "phase16_best"}
    new = {r["family"]: r for r in summary if r["stage"] == "phase19_aux"}
    planar_eval = ["planar_triangle", "planar_rectangle", "planar_trapezoid", "planar_offset"]
    non_planar = ["central_skewed", "axial_wide", "helical_irregular"]
    return {
        "planar_mean_delta": float(np.mean([new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval])),
        "planar_min_delta": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in planar_eval)),
        "nonplanar_min_delta": float(min(new[f]["conformer_retrieval_at1_mean"] - base[f]["conformer_retrieval_at1_mean"] for f in non_planar)),
        "planar_aux_acc_mean": float(np.mean([new[f]["aux_handedness_acc_mean"] for f in planar_eval])),
    }


def write_report(summary, verdict, args, tag):
    report = f"""# Phase19 Planar Handedness Auxiliary

## Purpose

Phase18 showed that adding more planar generator shapes is stable but gives only a small average gain. Phase19 tests a slightly more architectural intervention: add an auxiliary handedness classifier on top of the 16-dimensional representation, while keeping the SSL objective.

## Design

The base encoder is still `TinyGCPNetLike` loaded from the Phase16 `planar_weight_3x` checkpoints. Phase19 wraps it with:

```text
coordinates -> TinyGCPNetLike encoder -> 16D representation
                                      -> handedness auxiliary head
```

The auxiliary target is the sign of the corresponding synthetic chirality oracle for each training family. Parent and mirror samples are both supervised, with opposite labels, so the auxiliary head must learn a reflection-sensitive signal rather than a family-level bias. This keeps the representation task minimal: no full supervised molecular task and no train/test benchmark training.

## Configuration

- start checkpoint: Phase16 `planar_weight_3x`
- training families: {TRAIN_FAMILIES}
- eval families: {EVAL_FAMILIES}
- seeds: {args.seeds}
- epochs: {args.epochs}
- train examples per family: {args.n_each}
- eval examples per family: {args.n_eval}
- train noise: {args.train_noise}
- eval noise: {NOISE}
- mirror weight: {args.mirror_weight}
- auxiliary loss weight: {args.aux_weight}
- freeze encoder: {args.freeze_encoder}

## Main Result

- mean planar Recall@1 delta vs Phase16: **{verdict['planar_mean_delta']:+.3f}**
- worst planar Recall@1 delta vs Phase16: **{verdict['planar_min_delta']:+.3f}**
- worst non-planar Recall@1 delta vs Phase16: **{verdict['nonplanar_min_delta']:+.3f}**
- mean planar auxiliary handedness accuracy: **{verdict['planar_aux_acc_mean']:.3f}**

## Figures

![Recall]({(OUT / f"{tag}_recall.png").as_posix()})

![Auxiliary accuracy]({(OUT / f"{tag}_aux_acc.png").as_posix()})

![Ratio]({(OUT / f"{tag}_ratio.png").as_posix()})

![Loss]({(OUT / f"{tag}_loss.png").as_posix()})

## Full Summary

{table(summary)}

## Interpretation

If auxiliary accuracy becomes high but Recall@1 does not improve, the model can read handedness from the embedding but the embedding geometry itself is already near the current SSL objective's limit. If Recall@1 improves on `planar_triangle` and `planar_offset` without hurting central, axial, or helical transfer, Phase19 becomes the new practical checkpoint family.
"""
    (OUT / "PHASE19_PLANAR_HANDEDNESS_AUX_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(verdict):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase19 Planar Handedness Auxiliary\n" in text:
        return
    addition = f"""

# Phase19 Planar Handedness Auxiliary

Phase19 added a minimal auxiliary handedness head on top of the Phase16 `planar_weight_3x` representation.

![Phase19 recall]({(OUT / 'phase19_recall.png').as_posix()})

Mean planar Recall@1 delta vs Phase16: **{verdict['planar_mean_delta']:+.3f}**. Mean planar auxiliary handedness accuracy: **{verdict['planar_aux_acc_mean']:.3f}**. Worst non-planar delta: **{verdict['nonplanar_min_delta']:+.3f}**. Full report: `phase19_planar_handedness_aux_outputs/PHASE19_PLANAR_HANDEDNESS_AUX_REPORT.md`.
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
    parser.add_argument("--aux-weight", type=float, default=0.2)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tag", default="phase19")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    raw, histories = [], []
    for seed in args.seeds:
        raw.extend(eval_suite(load_phase16(seed), "phase16_best", seed, args.n_eval))
        model, history = adapt(seed, args.epochs, args.batch_size, args.n_each, args.train_noise, args.lr, args.mirror_weight, args.aux_weight, args.freeze_encoder)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_planar_handed_aux_seed{seed}.pt")
        histories.extend(history)
        raw.extend(eval_suite(model, "phase19_aux", seed, args.n_eval))

    summary = summarize(raw)
    verdict = choose(summary)
    write_csv(OUT / f"{args.tag}_raw_metrics.csv", raw)
    write_csv(OUT / f"{args.tag}_summary.csv", summary)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, histories, args.tag)
    write_report(summary, verdict, args, args.tag)
    if args.tag == "phase19":
        append_current_report(verdict)
    print(json.dumps({"out": str(OUT), "verdict": verdict, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
