from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from phase10_chem_like_planar_helical import random_rotation
from phase25_full_graph_encoder import BOND_TYPES


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase29_tox21_two_center_boundary_outputs" / "phase29_tox21_two_center_graph_library.jsonl"
OUT = ROOT / "phase31_explicit_diastereomer_negatives_outputs"


def load_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stereo_signs(row, variant):
    signs = np.sign(np.asarray(row["signed_volumes"], dtype="float32"))
    signs[signs == 0] = 1
    if variant == "mirror":
        signs = -signs
    elif variant == "dia1":
        signs = np.asarray([-signs[0], signs[1]], dtype="float32")
    elif variant == "dia2":
        signs = np.asarray([signs[0], -signs[1]], dtype="float32")
    return signs.astype("float32")


def graph_arrays(row, variant, rng=None, noise=0.08):
    coords = np.asarray(row["coords"], dtype="float32")
    if variant == "mirror":
        coords = np.asarray(row["mirror_coords"], dtype="float32")
    elif variant == "rot":
        coords = coords @ random_rotation(rng).T
    elif variant == "conf":
        coords = coords + rng.normal(scale=noise, size=coords.shape).astype("float32")
    coords = coords - coords.mean(axis=0, keepdims=True)
    z = np.asarray([a["atomic_num"] for a in row["atoms"]], dtype="int64")
    edges, etypes = [], []
    for b in row["bonds"]:
        i, j = b["begin"], b["end"]
        t = BOND_TYPES.get(b["type"], 0)
        edges.extend([(i, j), (j, i)])
        etypes.extend([t, t])
    stereo = stereo_signs(row, variant if variant in {"mirror", "dia1", "dia2"} else "parent")
    return z, coords.astype("float32"), np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), stereo


def pack_graphs(graphs):
    zs, coords, edges, etypes, stereo, batch = [], [], [], [], [], []
    offset = 0
    for gid, (z, xyz, e, t, s) in enumerate(graphs):
        zs.append(torch.tensor(z))
        coords.append(torch.tensor(xyz))
        stereo.append(torch.tensor(s))
        if len(e):
            edges.append(torch.tensor(e + offset))
            etypes.append(torch.tensor(t))
        batch.extend([gid] * len(z))
        offset += len(z)
    return (
        torch.cat(zs),
        torch.cat(coords),
        torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long),
        torch.cat(etypes) if etypes else torch.empty((0,), dtype=torch.long),
        torch.stack(stereo).float(),
        torch.tensor(batch),
        len(graphs),
    )


class DiastereomerAwareEncoder(nn.Module):
    def __init__(self, hidden=64, layers=3, out_dim=32):
        super().__init__()
        self.atom = nn.Embedding(119, hidden)
        self.bond = nn.Embedding(4, 8)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 8 + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.alpha = nn.Parameter(torch.tensor(0.35))
        self.out = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, z, coords, edge_index, edge_type, stereo, batch, n_graphs):
        h = self.atom(z.clamp(max=118))
        src, dst = edge_index
        for msg, norm in zip(self.msgs, self.norms):
            rij = coords[dst] - coords[src]
            dist = torch.linalg.norm(rij, dim=-1, keepdim=True)
            radial = (coords[src] * coords[dst]).sum(dim=-1, keepdim=True)
            m = msg(torch.cat([h[src], h[dst], self.bond(edge_type), dist, radial], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            h = norm(h + agg)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        stereo = torch.tanh(stereo) * self.alpha
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


def batch_graphs(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def contrastive_loss(zp, zr, zc, zm, zd1, zd2, temperature=0.1, margin=0.25, mirror_weight=3.0, dia_weight=3.0):
    labels = torch.arange(len(zp), device=zp.device)
    nce_rot = nn.functional.cross_entropy(zp @ zr.T / temperature, labels)
    nce_conf = nn.functional.cross_entropy(zp @ zc.T / temperature, labels)
    mirror = torch.relu((zp * zm).sum(dim=-1) + margin).mean()
    dia1 = torch.relu((zp * zd1).sum(dim=-1) + margin).mean()
    dia2 = torch.relu((zp * zd2).sum(dim=-1) + margin).mean()
    return 0.5 * (nce_rot + nce_conf) + mirror_weight * mirror + dia_weight * 0.5 * (dia1 + dia2)


def train_one(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = DiastereomerAwareEncoder(hidden=args.hidden, layers=args.layers, out_dim=args.out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase31 diastereomer seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch_graphs(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch_graphs(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch_graphs(train_rows, idx, "conf", rng, args.noise)))
            zm = model(*pack_graphs(batch_graphs(train_rows, idx, "mirror", rng, args.noise)))
            zd1 = model(*pack_graphs(batch_graphs(train_rows, idx, "dia1", rng, args.noise)))
            zd2 = model(*pack_graphs(batch_graphs(train_rows, idx, "dia2", rng, args.noise)))
            loss = contrastive_loss(zp, zr, zc, zm, zd1, zd2, mirror_weight=args.mirror_weight, dia_weight=args.dia_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def eval_model(model, seed, rows, args):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    variants = ["parent", "mirror", "dia1", "dia2", "rot", "conf"]
    encoded = {v: encode(model, [graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        d1 = float(np.linalg.norm(parent - encoded["dia1"][i]))
        d2 = float(np.linalg.norm(parent - encoded["dia2"][i]))
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        out.append(
            {
                "seed": seed,
                "id": row["id"],
                "cip_parent": row["cip_at"],
                "mirror_distance": md,
                "dia1_distance": d1,
                "dia2_distance": d2,
                "rotation_distance": rd,
                "conformer_distance": cd,
                "mirror_conformer_ratio": float(md / (cd + 1e-12)),
                "dia1_conformer_ratio": float(d1 / (cd + 1e-12)),
                "dia2_conformer_ratio": float(d2 / (cd + 1e-12)),
                "mirror_ok": bool(cd < md),
                "dia1_ok": bool(cd < d1),
                "dia2_ok": bool(cd < d2),
                "all_ok": bool(cd < md and cd < d1 and cd < d2),
            }
        )
    return out


def summarize(metrics):
    by_seed = {}
    for r in metrics:
        by_seed.setdefault(r["seed"], []).append(r)
    seed_rows = []
    for seed, group in sorted(by_seed.items()):
        seed_rows.append(
            {
                "seed": seed,
                "n": len(group),
                "mirror_recall": sum(r["mirror_ok"] for r in group) / len(group),
                "dia1_recall": sum(r["dia1_ok"] for r in group) / len(group),
                "dia2_recall": sum(r["dia2_ok"] for r in group) / len(group),
                "all_recall": sum(r["all_ok"] for r in group) / len(group),
                "mirror_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "dia_ratio_mean": float(np.mean([(r["dia1_conformer_ratio"] + r["dia2_conformer_ratio"]) / 2 for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "seeds": len(seed_rows),
        "test_n": seed_rows[0]["n"],
        "mirror_recall_mean": stats.mean(r["mirror_recall"] for r in seed_rows),
        "mirror_recall_std": stats.stdev(r["mirror_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "diastereomer_recall_mean": stats.mean((r["dia1_recall"] + r["dia2_recall"]) / 2 for r in seed_rows),
        "all_recall_mean": stats.mean(r["all_recall"] for r in seed_rows),
        "all_recall_std": stats.stdev(r["all_recall"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_ratio_mean": stats.mean(r["mirror_ratio_mean"] for r in seed_rows),
        "dia_ratio_mean": stats.mean(r["dia_ratio_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, histories, tag):
    plt.figure(figsize=(7.5, 4.2), dpi=170)
    plt.hist([r["mirror_conformer_ratio"] for r in metrics], bins=30, alpha=0.75, label="mirror", color="#2563eb")
    plt.hist([r["dia1_conformer_ratio"] for r in metrics] + [r["dia2_conformer_ratio"] for r in metrics], bins=30, alpha=0.55, label="single-center flip", color="#dc2626")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("negative / conformer distance ratio")
    plt.ylabel("test comparisons across seeds")
    plt.title("Phase31 explicit diastereomer negatives")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_negative_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL + diastereomer loss")
    plt.title("Phase31 training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()


def write_report(summary, args):
    seed_rows = "\n".join(
        f"| {r['seed']} | {r['mirror_recall']:.3f} | {r['dia1_recall']:.3f} | {r['dia2_recall']:.3f} | {r['all_recall']:.3f} |"
        for r in summary["seed_rows"]
    )
    report = f"""# Phase31 Explicit Diastereomer Negatives

## Purpose

Phase30 fixed the deterministic `RS/SR` code collision with ordered stereo channels. Phase31 adds explicit negative views for partial stereocenter flips:

```text
parent: [s1, s2]
mirror: [-s1, -s2]
dia1:   [-s1, s2]
dia2:   [s1, -s2]
```

This tests whether the representation separates both whole-molecule enantiomers and single-center diastereomer changes.

## Important Scope

The diastereomer negatives are representation-level signed-stereo interventions, not newly embedded chemically relaxed diastereomer geometries. This keeps the test minimal and isolates the stereo-channel logic.

## Dataset

- source library: `{SOURCE.as_posix()}`
- molecules: {summary['n_molecules']}
- scaffold-held-out test molecules per seed: {summary['test_n']}

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- diastereomer weight: {args.dia_weight}
- learning rate: {args.lr}

## Results

- mirror Recall@1 mean+-std: **{summary['mirror_recall_mean']:.3f}+-{summary['mirror_recall_std']:.3f}**
- diastereomer Recall@1 mean: **{summary['diastereomer_recall_mean']:.3f}**
- all-negative Recall@1 mean+-std: **{summary['all_recall_mean']:.3f}+-{summary['all_recall_std']:.3f}**
- mirror/conformer ratio mean: **{summary['mirror_ratio_mean']:.3f}**
- diastereomer/conformer ratio mean: **{summary['dia_ratio_mean']:.3f}**
- rotation distance mean: **{summary['rotation_distance_mean']:.2e}**

## Per-seed

| seed | mirror recall | dia1 recall | dia2 recall | all recall |
|---|---:|---:|---:|---:|
{seed_rows}

## Figures

![Negative ratio histogram]({(OUT / 'phase31_negative_ratio_hist.png').as_posix()})

![Loss]({(OUT / 'phase31_loss.png').as_posix()})

## Interpretation

This phase turns multi-center chirality from a whole-mirror test into a local stereocenter-flip test. If it stays stable, the next harder step is to generate actual RDKit-valid diastereomer SMILES/conformers for the same molecular skeleton instead of only intervening on the signed stereo channel.
"""
    (OUT / "PHASE31_EXPLICIT_DIASTEREOMER_NEGATIVES_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase31 Explicit Diastereomer Negatives\n" in text:
        return
    addition = f"""

# Phase31 Explicit Diastereomer Negatives

Phase31 added representation-level single-center flip negatives on top of the Phase30 ordered two-center channel, testing `parent` against `mirror`, `dia1`, and `dia2`.

![Phase31 negative ratio histogram]({(OUT / 'phase31_negative_ratio_hist.png').as_posix()})

Mirror Recall@1: **{summary['mirror_recall_mean']:.3f}+-{summary['mirror_recall_std']:.3f}**. Diastereomer Recall@1: **{summary['diastereomer_recall_mean']:.3f}**. All-negative Recall@1: **{summary['all_recall_mean']:.3f}+-{summary['all_recall_std']:.3f}**. Full report: `phase31_explicit_diastereomer_negatives_outputs/PHASE31_EXPLICIT_DIASTEREOMER_NEGATIVES_REPORT.md`.
"""
    with path.open("a", encoding="utf-8") as f:
        f.write(addition)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--dia-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase31")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_diastereomer_negatives_seed{seed}.pt")
        histories.extend(history)
        metrics.extend(eval_model(model, seed, rows, args))
    summary = summarize(metrics)
    summary["n_molecules"] = len(rows)
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(metrics, histories, args.tag)
    write_report(summary, args)
    if args.tag == "phase31":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
