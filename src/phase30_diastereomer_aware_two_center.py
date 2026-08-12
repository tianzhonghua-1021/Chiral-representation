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
from phase25_full_graph_encoder import BOND_TYPES, ssl_loss


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase29_tox21_two_center_boundary_outputs" / "phase29_tox21_two_center_graph_library.jsonl"
OUT = ROOT / "phase30_diastereomer_aware_two_center_outputs"


def load_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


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
    return z, coords.astype("float32"), np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), np.asarray(row["center_orders"], dtype="int64")


def pack_graphs(graphs):
    zs, coords, edges, etypes, center_orders, batch = [], [], [], [], [], []
    offset = 0
    for gid, (z, xyz, e, t, orders) in enumerate(graphs):
        zs.append(torch.tensor(z))
        coords.append(torch.tensor(xyz))
        center_orders.append(torch.tensor(orders + offset))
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
        torch.stack(center_orders),
        torch.tensor(batch),
        len(graphs),
    )


class OrderedTwoCenterGraphEncoder(nn.Module):
    def __init__(self, hidden=64, layers=3, out_dim=32):
        super().__init__()
        self.atom = nn.Embedding(119, hidden)
        self.bond = nn.Embedding(4, 8)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 8 + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.alpha = nn.Parameter(torch.tensor(0.35))
        self.out = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, z, coords, edge_index, edge_type, center_orders, batch, n_graphs):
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
        local = coords[center_orders]
        normal = torch.cross(local[:, :, 1] - local[:, :, 0], local[:, :, 2] - local[:, :, 0], dim=-1)
        handle = local[:, :, 4] - local[:, :, 1:4].mean(dim=2)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        stereo = torch.tanh(signed / scale) * self.alpha
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


def batch_graphs(rows, idx, variant, rng, noise):
    return [graph_arrays(rows[i], variant, rng, noise) for i in idx]


def train_one(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    model = OrderedTwoCenterGraphEncoder(hidden=args.hidden, layers=args.layers, out_dim=args.out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(args.epochs), desc=f"Phase30 ordered two-center seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in tqdm(range(0, len(order), args.batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = order[start:start + args.batch_size]
            zp = model(*pack_graphs(batch_graphs(train_rows, idx, "parent", rng, args.noise)))
            zr = model(*pack_graphs(batch_graphs(train_rows, idx, "rot", rng, args.noise)))
            zc = model(*pack_graphs(batch_graphs(train_rows, idx, "conf", rng, args.noise)))
            zm = model(*pack_graphs(batch_graphs(train_rows, idx, "mirror", rng, args.noise)))
            loss = ssl_loss(zp, zr, zc, zm, mirror_weight=args.mirror_weight)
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
    parent = [graph_arrays(r, "parent", rng, args.noise) for r in test_rows]
    mirror = [graph_arrays(r, "mirror", rng, args.noise) for r in test_rows]
    rot = [graph_arrays(r, "rot", rng, args.noise) for r in test_rows]
    conf = [graph_arrays(r, "conf", rng, args.noise) for r in test_rows]
    zp, zm, zr, zc = [encode(model, g) for g in [parent, mirror, rot, conf]]
    out = []
    for i, row in enumerate(test_rows):
        md = float(np.linalg.norm(zp[i] - zm[i]))
        cd = float(np.linalg.norm(zp[i] - zc[i]))
        out.append(
            {
                "seed": seed,
                "id": row["id"],
                "cip_pair": f"{row['cip_at']}/{row['cip_att']}",
                "mirror_distance": md,
                "rotation_distance": float(np.linalg.norm(zp[i] - zr[i])),
                "conformer_distance": cd,
                "mirror_conformer_ratio": float(md / (cd + 1e-12)),
                "retrieval_ok": bool(cd < md),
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
                "recall_at1": sum(r["retrieval_ok"] for r in group) / len(group),
                "ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
            }
        )
    return {
        "seeds": len(seed_rows),
        "test_n": seed_rows[0]["n"],
        "recall_at1_mean": stats.mean(r["recall_at1"] for r in seed_rows),
        "recall_at1_std": stats.stdev(r["recall_at1"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "ratio_mean": stats.mean(r["ratio_mean"] for r in seed_rows),
        "ratio_std": stats.stdev(r["ratio_mean"] for r in seed_rows) if len(seed_rows) > 1 else 0.0,
        "mirror_distance_mean": stats.mean(r["mirror_distance_mean"] for r in seed_rows),
        "conformer_distance_mean": stats.mean(r["conformer_distance_mean"] for r in seed_rows),
        "rotation_distance_mean": stats.mean(r["rotation_distance_mean"] for r in seed_rows),
        "seed_rows": seed_rows,
    }


def stereo_code_rows():
    states = {"RR": (1, 1), "SS": (-1, -1), "RS": (1, -1), "SR": (-1, 1)}
    rows = []
    for name, signs in states.items():
        agg = (float(np.mean(signs)), float(np.prod(signs)))
        ordered = tuple(float(x) for x in signs)
        rows.append({"state": name, "aggregate_code": agg, "ordered_code": ordered})
    return rows


def stereo_collision_summary():
    rows = stereo_code_rows()
    agg_unique = {r["aggregate_code"] for r in rows}
    ordered_unique = {r["ordered_code"] for r in rows}
    return {
        "aggregate_unique_codes": len(agg_unique),
        "ordered_unique_codes": len(ordered_unique),
        "aggregate_collision": "RS and SR share aggregate code (0, -1)",
        "ordered_collision": "none for the four two-center sign states",
        "rows": rows,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, histories, code_summary, tag):
    plt.figure(figsize=(7.4, 4.2), dpi=170)
    plt.hist([r["mirror_conformer_ratio"] for r in metrics], bins=30, color="#4338ca", edgecolor="white")
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("mirror / conformer distance ratio")
    plt.ylabel("two-center Tox21 test graphs across seeds")
    plt.title("Phase30 ordered two-center retrieval")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_ratio_hist.png")
    plt.close()

    plt.figure(figsize=(7.4, 4.2), dpi=170)
    for seed in sorted({h["seed"] for h in histories}):
        part = [h for h in histories if h["seed"] == seed]
        plt.plot([h["epoch"] for h in part], [h["loss"] for h in part], marker="o", label=str(seed))
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("Phase30 training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()

    labels = [r["state"] for r in code_summary["rows"]]
    agg = np.asarray([r["aggregate_code"] for r in code_summary["rows"]])
    ordered = np.asarray([r["ordered_code"] for r in code_summary["rows"]])
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=170)
    axes[0].scatter(agg[:, 0], agg[:, 1], s=80, color="#b91c1c")
    axes[1].scatter(ordered[:, 0], ordered[:, 1], s=80, color="#047857")
    for ax, data, title in [(axes[0], agg, "aggregate: mean/product"), (axes[1], ordered, "ordered: center1/center2")]:
        for label, xy in zip(labels, data):
            ax.annotate(label, xy, xytext=(5, 5), textcoords="offset points")
        ax.set_title(title)
        ax.set_xlabel("code dimension 1")
        ax.set_ylabel("code dimension 2")
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.axvline(0, color="0.7", linewidth=0.8)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_stereo_code_collision.png")
    plt.close(fig)


def write_report(rows, summary, code_summary, args):
    train_n = sum(r["split"] == "train" for r in rows)
    test_n = len(rows) - train_n
    seed_rows = "\n".join(f"| {r['seed']} | {r['recall_at1']:.3f} | {r['ratio_mean']:.3f} | {r['rotation_distance_mean']:.2e} |" for r in summary["seed_rows"])
    code_rows = "\n".join(f"| {r['state']} | `{r['aggregate_code']}` | `{r['ordered_code']}` |" for r in code_summary["rows"])
    report = f"""# Phase30 Diastereomer-Aware Two-Center Test

## Purpose

Phase29 showed that simply compressing two stereocenters into `mean signed handedness + product signed handedness` is not enough. Phase30 makes that failure explicit and tests a minimal ordered two-center replacement.

## Key Representation Issue

For two centers, four sign states exist:

| state | aggregate code | ordered code |
|---|---|---|
{code_rows}

The aggregate code has only **{code_summary['aggregate_unique_codes']}** unique states, because `RS` and `SR` collide. The ordered code has **{code_summary['ordered_unique_codes']}** unique states.

## Model Change

Phase29:

```text
stereo = [mean(s1, s2), product(s1, s2)]
```

Phase30:

```text
stereo = [s1, s2]
```

The centers are ordered by RDKit atom index, so this is still deterministic and minimal.

## Dataset

- source library: `{SOURCE.as_posix()}`
- molecules: {len(rows)}
- train molecules: {train_n}
- scaffold-held-out test molecules: {test_n}

## Configuration

- seeds: {args.seeds}
- epochs: {args.epochs}
- batch size: {args.batch_size}
- hidden dim: {args.hidden}
- layers: {args.layers}
- output dim: {args.out_dim}
- conformer noise: {args.noise}
- mirror weight: {args.mirror_weight}
- learning rate: {args.lr}

## Result

- Recall@1 mean+-std: **{summary['recall_at1_mean']:.3f}+-{summary['recall_at1_std']:.3f}**
- mirror/conformer ratio mean+-std: **{summary['ratio_mean']:.3f}+-{summary['ratio_std']:.3f}**
- rotation distance mean: **{summary['rotation_distance_mean']:.2e}**
- mirror distance mean: **{summary['mirror_distance_mean']:.3f}**
- conformer distance mean: **{summary['conformer_distance_mean']:.3f}**

## Per-seed

| seed | Recall@1 | ratio mean | rotation distance |
|---|---:|---:|---:|
{seed_rows}

## Figures

![Stereo code collision]({(OUT / 'phase30_stereo_code_collision.png').as_posix()})

![Ratio histogram]({(OUT / 'phase30_ratio_hist.png').as_posix()})

![Loss]({(OUT / 'phase30_loss.png').as_posix()})

## Interpretation

Phase30 fixes the deterministic RS/SR code collision at the representation-design level. The training objective is still only parent-rotation-conformer-mirror SSL, so the next step should add explicit diastereomer negatives rather than expecting the mirror-only loss to fully solve multi-center stereochemistry.
"""
    (OUT / "PHASE30_DIASTEREOMER_AWARE_TWO_CENTER_REPORT.md").write_text(report, encoding="utf-8")


def append_current_report(summary):
    path = ROOT / "CURRENT_STAGE_FULL_REPORT.md"
    text = path.read_text(encoding="utf-8")
    if "\n# Phase30 Diastereomer-Aware Two-Center Test\n" in text:
        return
    addition = f"""

# Phase30 Diastereomer-Aware Two-Center Test

Phase30 replaced the Phase29 two-center stereo aggregation `[mean(s1,s2), product(s1,s2)]` with an ordered `[s1,s2]` channel, because the aggregate code collapses `RS` and `SR`.

![Phase30 stereo code collision]({(OUT / 'phase30_stereo_code_collision.png').as_posix()})

Recall@1: **{summary['recall_at1_mean']:.3f}+-{summary['recall_at1_std']:.3f}**. Mean mirror/conformer ratio: **{summary['ratio_mean']:.3f}+-{summary['ratio_std']:.3f}**. Full report: `phase30_diastereomer_aware_two_center_outputs/PHASE30_DIASTEREOMER_AWARE_TWO_CENTER_REPORT.md`.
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809, 20260810, 20260811])
    parser.add_argument("--tag", default="phase30")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    code_summary = stereo_collision_summary()
    metrics, histories = [], []
    for seed in args.seeds:
        model, history = train_one(seed, args, rows)
        torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed}, OUT / f"checkpoint_ordered_two_center_seed{seed}.pt")
        histories.extend(history)
        metrics.extend(eval_model(model, seed, rows, args))
    summary = summarize(metrics)
    summary["n_molecules"] = len(rows)
    summary["stereo_code"] = code_summary
    write_csv(OUT / f"{args.tag}_metrics.csv", metrics)
    write_csv(OUT / f"{args.tag}_history.csv", histories)
    (OUT / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(metrics, histories, code_summary, args.tag)
    write_report(rows, summary, code_summary, args)
    if args.tag == "phase30":
        append_current_report(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
