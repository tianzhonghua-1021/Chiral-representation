from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from phase37_three_center_real_test import graph_arrays
from phase37_three_center_real_test import loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import (
    VIRCHALEncoder,
    build_virtual_rows,
    pack_graphs,
    row_to_graph,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase49_centerwise_virchal_matched_reflection_outputs"
REAL_LIBS = {
    3: ROOT / "phase37_three_center_real_outputs" / "phase37_three_center_library.jsonl",
    4: ROOT / "phase39_four_center_expansion_outputs" / "phase39_four_center_library.jsonl",
    5: ROOT / "phase41_expand_5center_and_egnn_baseline_outputs" / "phase41_5center_expanded_library.jsonl",
}


class Args:
    virtual_families = 900
    epochs = 6
    batch_size = 64
    hidden = 64
    layers = 3
    out_dim = 32
    noise = 0.08
    lr = 1e-3
    mirror_weight = 3.0
    flip_weight = 3.0
    seeds = [20260809, 20260810]
    center_slots = 5


class CenterwiseVIRCHALEncoder(VIRCHALEncoder):
    def __init__(self, hidden=64, layers=3, out_dim=32, use_signed=True, distance_only=False, center_slots=5):
        super().__init__(hidden, layers, out_dim, use_signed=use_signed, distance_only=distance_only)
        self.center_slots = center_slots
        self.out = nn.Sequential(nn.Linear(hidden + 6 + center_slots, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def stereo_vector(self, coords, center_orders, center_batch, n_graphs):
        local = coords[center_orders]
        normal = torch.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0], dim=-1)
        handle = local[:, 4] - local[:, 1:4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        s = torch.tanh(signed / scale)
        rows = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            padded = torch.zeros(self.center_slots, device=v.device)
            n = min(len(v), self.center_slots)
            padded[:n] = v[:n]
            rows.append(padded)
        return torch.stack(rows)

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
        centerwise = self.stereo_vector(coords, center_orders, center_batch, n_graphs)
        if not self.use_signed:
            stereo = torch.zeros_like(stereo)
            centerwise = torch.zeros_like(centerwise)
        return nn.functional.normalize(self.out(torch.cat([pooled / counts, stereo, centerwise], dim=-1)), dim=-1)


def train_centerwise(seed, args, rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CenterwiseVIRCHALEncoder(
        args.hidden,
        args.layers,
        args.out_dim,
        use_signed=args.use_signed,
        distance_only=args.distance_only,
        center_slots=args.center_slots,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    max_centers = max(r["n_centers"] for r in rows)
    for epoch in tqdm(range(args.epochs), desc=f"centerwise VIRCHAL seed {seed}"):
        order = rng.permutation(len(rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch_rows = [rows[i] for i in order[start:start + args.batch_size]]
            zp = model(*pack_graphs([row_to_graph(r, "parent", rng, args.noise) for r in batch_rows]))
            zr = model(*pack_graphs([row_to_graph(r, "rot", rng, args.noise) for r in batch_rows]))
            zc = model(*pack_graphs([row_to_graph(r, "conf", rng, args.noise) for r in batch_rows]))
            negs = [model(*pack_graphs([row_to_graph(r, "mirror", rng, args.noise) for r in batch_rows]))]
            for j in range(1, max_centers + 1):
                negs.append(model(*pack_graphs([row_to_graph(r, f"flip{min(j, r['n_centers'])}", rng, args.noise) for r in batch_rows])))
            loss = loss_fn(zp, zr, zc, negs, args.mirror_weight, args.flip_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def matched_graph(row, variant, rng, noise=0.08):
    z, coords, edge, etype, orders = graph_arrays(row, "parent", rng, noise)
    if variant == "mirror":
        coords = coords.copy()
        coords[:, 0] *= -1
    elif variant == "rot":
        z, coords, edge, etype, orders = graph_arrays(row, "rot", rng, noise)
    elif variant == "conf":
        z, coords, edge, etype, orders = graph_arrays(row, "conf", rng, noise)
    coords = coords - coords.mean(axis=0, keepdims=True)
    return z, coords.astype("float32"), edge, etype, orders


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack_graphs(graphs)).cpu().numpy()


def eval_matched(model, seed, rows, n_centers, label):
    rng = np.random.default_rng(seed + 4242)
    test_rows = [r for r in rows if r.get("split") == "test"] or rows[-max(1, len(rows) // 4):]
    parent = [matched_graph(r, "parent", rng) for r in test_rows]
    mirror = [matched_graph(r, "mirror", rng) for r in test_rows]
    rot = [matched_graph(r, "rot", rng) for r in test_rows]
    conf = [matched_graph(r, "conf", rng) for r in test_rows]
    zp, zm, zr, zc = [encode(model, g) for g in [parent, mirror, rot, conf]]
    out = []
    for i, row in enumerate(test_rows):
        cd = float(np.linalg.norm(zp[i] - zc[i]))
        md = float(np.linalg.norm(zp[i] - zm[i]))
        rd = float(np.linalg.norm(zp[i] - zr[i]))
        out.append(
            {
                "experiment": f"{label}_matched_reflection_{n_centers}center",
                "seed": seed,
                "id": row["id"],
                "dataset": row["dataset"],
                "n_centers": n_centers,
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_ratio": md / (cd + 1e-12),
                "flip_ratio_mean": md / (cd + 1e-12),
                "mirror_ok": cd < md,
                "flip_ok": cd < md,
                "all_ok": cd < md,
            }
        )
    return out


def pairwise_delta_check(rows, n=8):
    vals = []
    rng = np.random.default_rng(123)
    for row in rows[:n]:
        _z, p, _e, _t, _o = matched_graph(row, "parent", rng)
        _z, m, _e, _t, _o = matched_graph(row, "mirror", rng)
        dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        dm = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=-1)
        vals.append(float(np.max(np.abs(dp - dm))))
    return float(np.max(vals))


def plot(results):
    labels = [r["experiment"].replace("_matched_reflection_", "\n").replace("center", "c").replace("_", " ") for r in results]
    recall = [r["all_recall_mean"] for r in results]
    ratio = [r["mirror_ratio_mean"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=170)
    colors = ["#2563eb" if "signed" in r["experiment"] else "#dc2626" for r in results]
    axes[0].bar(labels, recall, color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Matched mirror Recall@1")
    axes[1].bar(labels, ratio, color=colors)
    axes[1].axhline(1, color="black", linestyle="--", lw=1)
    axes[1].set_ylabel("mirror / conformer")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase49_centerwise_matched_reflection.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    args = Args()
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics = []
    all_history = []
    for use_signed, label in [(True, "centerwise_virchal_signed"), (False, "strict_distance_only")]:
        args.use_signed = use_signed
        args.distance_only = not use_signed
        for seed in args.seeds:
            model, history = train_centerwise(seed, args, virtual_rows)
            all_history.extend({"method": label, **h} for h in history)
            for n_centers, path in REAL_LIBS.items():
                all_metrics.extend(eval_matched(model, seed, read_jsonl(path), n_centers, label))
    summaries = []
    for label in ["centerwise_virchal_signed", "strict_distance_only"]:
        for n in [3, 4, 5]:
            group = [m for m in all_metrics if m["experiment"] == f"{label}_matched_reflection_{n}center"]
            summaries.append({"experiment": f"{label}_matched_reflection_{n}center", **summarize(group)})
    delta_checks = {f"{n}center": pairwise_delta_check(read_jsonl(path)) for n, path in REAL_LIBS.items()}
    write_csv_any(OUT / "phase49_centerwise_matched_reflection_metrics.csv", all_metrics)
    write_csv_any(OUT / "phase49_centerwise_history.csv", all_history)
    (OUT / "phase49_summary.json").write_text(
        json.dumps({"protocol": "virtual_only_train_real_matched_reflection_centerwise_test", "pairwise_delta_checks": delta_checks, "summaries": summaries}, indent=2),
        encoding="utf-8",
    )
    plot(summaries)
    print(json.dumps({"out": str(OUT), "pairwise_delta_checks": delta_checks, "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
