from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from phase10_chem_like_planar_helical import random_rotation
from phase37_three_center_real_test import graph_arrays as real_graph_arrays
from phase37_three_center_real_test import loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase46_virchal_virtual_to_real_outputs"
REAL_LIBS = {
    3: ROOT / "phase37_three_center_real_outputs" / "phase37_three_center_library.jsonl",
    4: ROOT / "phase39_four_center_expansion_outputs" / "phase39_four_center_library.jsonl",
    5: ROOT / "phase41_expand_5center_and_egnn_baseline_outputs" / "phase41_5center_expanded_library.jsonl",
}
METHOD = "VIRCHAL"
METHOD_FULL = "Virtual-to-Real Chirality-Aware Learning"
BOND_TYPES = {"SINGLE": 0, "DOUBLE": 1, "TRIPLE": 2, "AROMATIC": 3}


def variant_payload(coords, atoms, bonds, center_orders):
    return {
        "coords": coords.astype("float32").tolist(),
        "atoms": [{"atomic_num": int(z)} for z in atoms],
        "bonds": bonds,
        "center_orders": np.asarray(center_orders, dtype="int64").tolist(),
    }


def virtual_family(fid, n_centers, rng):
    coords, atoms, bonds, orders = [], [], [], []
    for c in range(n_centers):
        base = np.array([c * 4.0, 0.0, 0.0], dtype="float32")
        lengths = rng.uniform(0.85, 1.65, size=4)
        dirs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype="float32")
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        center_idx = len(coords)
        coords.append(base)
        atoms.append(int(rng.choice([6, 7, 8, 15, 16])))
        local_order = [center_idx]
        for j in range(4):
            idx = len(coords)
            coords.append(base + dirs[j] * lengths[j])
            atoms.append(int(rng.choice([1, 6, 7, 8, 9, 17])))
            bonds.append({"begin": center_idx, "end": idx, "type": "SINGLE"})
            local_order.append(idx)
        orders.append(local_order)
        if c > 0:
            bonds.append({"begin": center_idx - 5, "end": center_idx, "type": "SINGLE"})
    parent = np.asarray(coords, dtype="float32")

    def swapped(flip_centers):
        x = parent.copy()
        for ci in flip_centers:
            a, b = orders[ci][1], orders[ci][2]
            x[[a, b]] = x[[b, a]]
        return x - x.mean(axis=0, keepdims=True)

    variants = {"parent": swapped([]), "mirror": swapped(range(n_centers))}
    variants.update({f"flip{i + 1}": swapped([i]) for i in range(n_centers)})
    return {
        "id": f"virtual_{n_centers}c_{fid:06d}",
        "dataset": "VIRTUAL",
        "split": "train",
        "n_centers": n_centers,
        "variants": {k: variant_payload(v, atoms, bonds, orders) for k, v in variants.items()},
    }


def build_virtual_rows(n_families, n_centers_list, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_families):
        n_centers = int(n_centers_list[i % len(n_centers_list)])
        rows.append(virtual_family(i, n_centers, rng))
    return rows


def row_to_graph(row, variant, rng, noise):
    item = row["variants"]["parent" if variant in {"rot", "conf"} else variant]
    coords = np.asarray(item["coords"], dtype="float32")
    if variant == "rot":
        coords = coords @ random_rotation(rng).T
    elif variant == "conf":
        coords = coords + rng.normal(scale=noise, size=coords.shape).astype("float32")
    coords = coords - coords.mean(axis=0, keepdims=True)
    z = np.asarray([a["atomic_num"] for a in item["atoms"]], dtype="int64")
    edges, etypes = [], []
    for bond in item["bonds"]:
        i, j = bond["begin"], bond["end"]
        t = BOND_TYPES.get(bond["type"], 0)
        edges.extend([(i, j), (j, i)])
        etypes.extend([t, t])
    return z, coords, np.asarray(edges, dtype="int64"), np.asarray(etypes, dtype="int64"), np.asarray(item["center_orders"], dtype="int64")


def pack_graphs(graphs):
    zs, coords, edges, etypes, center_orders, center_batch, batch = [], [], [], [], [], [], []
    offset = 0
    for gid, (z, xyz, edge, etype, orders) in enumerate(graphs):
        zs.append(torch.tensor(z, dtype=torch.long))
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        if len(edge):
            edges.append(torch.tensor(edge + offset, dtype=torch.long))
            etypes.append(torch.tensor(etype, dtype=torch.long))
        center_orders.append(torch.tensor(orders + offset, dtype=torch.long))
        center_batch.extend([gid] * len(orders))
        batch.extend([gid] * len(z))
        offset += len(z)
    return (
        torch.cat(zs),
        torch.cat(coords),
        torch.cat(edges).T if edges else torch.empty((2, 0), dtype=torch.long),
        torch.cat(etypes) if etypes else torch.empty((0,), dtype=torch.long),
        torch.cat(center_orders),
        torch.tensor(center_batch, dtype=torch.long),
        torch.tensor(batch, dtype=torch.long),
        len(graphs),
    )


class VIRCHALEncoder(nn.Module):
    def __init__(self, hidden=64, layers=3, out_dim=32, use_signed=True, distance_only=False):
        super().__init__()
        self.use_signed = use_signed
        self.distance_only = distance_only
        self.atom = nn.Embedding(119, hidden)
        self.bond = nn.Embedding(4, 8)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 8 + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hidden + 6, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def stereo_summary(self, coords, center_orders, center_batch, n_graphs):
        local = coords[center_orders]
        normal = torch.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0], dim=-1)
        handle = local[:, 4] - local[:, 1:4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        s = torch.tanh(signed / scale)
        feats = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            feats.append(torch.stack([v.mean(), v.std(unbiased=False), v.min(), v.max(), v.abs().mean(), v.sum() / torch.sqrt(torch.tensor(float(len(v)), device=v.device))]))
        return torch.stack(feats)

    def forward(self, z, coords, edge_index, edge_type, center_orders, center_batch, batch, n_graphs):
        h = self.atom(z.clamp(max=118))
        src, dst = edge_index
        for msg, norm in zip(self.msgs, self.norms):
            rij = coords[dst] - coords[src]
            dist = torch.linalg.norm(rij, dim=-1, keepdim=True)
            radial = torch.zeros_like(dist) if self.distance_only else (coords[src] * coords[dst]).sum(dim=-1, keepdim=True)
            m = msg(torch.cat([h[src], h[dst], self.bond(edge_type.clamp(max=3)), dist, radial], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            h = norm(h + agg)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        stereo = self.stereo_summary(coords, center_orders, center_batch, n_graphs)
        if not self.use_signed:
            stereo = torch.zeros_like(stereo)
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo], dim=-1)), dim=-1)


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def make_batch(rows, idx, variant, rng, noise, graph_fn=row_to_graph):
    return [graph_fn(rows[i], variant, rng, noise) for i in idx]


def train_virtual(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VIRCHALEncoder(args.hidden, args.layers, args.out_dim, use_signed=args.use_signed, distance_only=args.distance_only)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    max_centers = max(r["n_centers"] for r in rows)
    for epoch in tqdm(range(args.epochs), desc=f"VIRCHAL virtual train seed {seed}"):
        order = rng.permutation(len(rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            batch_rows = [rows[i] for i in idx]
            zp = model(*pack_graphs([row_to_graph(r, "parent", rng, args.noise) for r in batch_rows]))
            zr = model(*pack_graphs([row_to_graph(r, "rot", rng, args.noise) for r in batch_rows]))
            zc = model(*pack_graphs([row_to_graph(r, "conf", rng, args.noise) for r in batch_rows]))
            negs = [model(*pack_graphs([row_to_graph(r, "mirror", rng, args.noise) for r in batch_rows]))]
            for j in range(1, max_centers + 1):
                graphs = [row_to_graph(r, f"flip{min(j, r['n_centers'])}", rng, args.noise) for r in batch_rows]
                negs.append(model(*pack_graphs(graphs)))
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_real(model, seed, args, rows, n_centers):
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r.get("split") == "test"]
    if not test_rows:
        test_rows = rows[-max(1, len(rows) // 4):]
    variants = ["parent", "mirror", *[f"flip{i}" for i in range(1, n_centers + 1)], "rot", "conf"]
    encoded = {v: encode(model, [real_graph_arrays(r, v, rng, args.noise) for r in test_rows]) for v in variants}
    out = []
    for i, row in enumerate(test_rows):
        parent = encoded["parent"][i]
        cd = float(np.linalg.norm(parent - encoded["conf"][i]))
        rd = float(np.linalg.norm(parent - encoded["rot"][i]))
        md = float(np.linalg.norm(parent - encoded["mirror"][i]))
        fds = [float(np.linalg.norm(parent - encoded[f"flip{j}"][i])) for j in range(1, n_centers + 1)]
        out.append(
            {
                "experiment": f"{args.experiment_name}_{n_centers}center",
                "seed": seed,
                "id": row["id"],
                "dataset": row["dataset"],
                "n_centers": n_centers,
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_ratio": md / (cd + 1e-12),
                "flip_ratio_mean": float(np.mean([d / (cd + 1e-12) for d in fds])),
                "mirror_ok": cd < md,
                "flip_ok": all(cd < d for d in fds),
                "all_ok": cd < md and all(cd < d for d in fds),
            }
        )
    return out


def plot(results):
    labels = [r["experiment"].replace("virchal_virtual_to_real_", "VIRCHAL\n").replace("virchal_no_signed_", "no-signed\n").replace("center", "c") for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=170)
    axes[0].bar(labels, [r["all_recall_mean"] for r in results], color="#2563eb")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("All-negative Recall@1")
    axes[1].bar(labels, [r["mirror_ratio_mean"] for r in results], color="#059669")
    axes[1].axhline(1, color="black", linestyle="--", lw=1)
    axes[1].set_ylabel("mirror / conformer")
    axes[2].bar(labels, [r["flip_ratio_mean"] for r in results], color="#7c3aed")
    axes[2].axhline(1, color="black", linestyle="--", lw=1)
    axes[2].set_ylabel("flip / conformer")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase46_virchal_virtual_to_real.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--virtual-families", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out-dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirror-weight", type=float, default=3.0)
    parser.add_argument("--flip-weight", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260809])
    parser.add_argument("--no-signed", action="store_false", dest="use_signed")
    parser.add_argument("--distance-only", action="store_true")
    parser.set_defaults(use_signed=True)
    args = parser.parse_args()
    args.experiment_name = "virchal_distance_only" if args.distance_only else ("virchal_virtual_to_real" if args.use_signed else "virchal_no_signed")

    OUT.mkdir(exist_ok=True)
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics, all_history = [], []
    for seed in args.seeds:
        model, hist = train_virtual(seed, args, virtual_rows)
        all_history.extend(hist)
        for n_centers, path in REAL_LIBS.items():
            rows = read_jsonl(path)
            all_metrics.extend(eval_real(model, seed, args, rows, n_centers))
    summaries = [{"experiment": f"{args.experiment_name}_{n}center", **summarize([m for m in all_metrics if m["n_centers"] == n])} for n in [3, 4, 5]]
    suffix = "distance_only" if args.distance_only else ("signed" if args.use_signed else "no_signed")
    write_csv_any(OUT / f"phase46_{suffix}_metrics.csv", all_metrics)
    write_csv_any(OUT / f"phase46_{suffix}_history.csv", all_history)
    write_jsonl = OUT / f"phase46_{suffix}_virtual_library.jsonl"
    with write_jsonl.open("w", encoding="utf-8") as f:
        for row in virtual_rows:
            f.write(json.dumps(row) + "\n")
    (OUT / f"phase46_{suffix}_summary.json").write_text(
        json.dumps({"method": METHOD, "full_name": METHOD_FULL, "use_signed": args.use_signed, "distance_only": args.distance_only, "training": "virtual_only", "testing": "real_zero_shot", "summaries": summaries}, indent=2),
        encoding="utf-8",
    )
    plot(summaries)
    print(json.dumps({"out": str(OUT), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
