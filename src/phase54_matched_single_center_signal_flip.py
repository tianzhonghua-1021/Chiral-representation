from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from phase37_three_center_real_test import graph_arrays, loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import REAL_LIBS, build_virtual_rows, pack_graphs, row_to_graph
from phase49_centerwise_virchal_matched_reflection import Args, CenterwiseVIRCHALEncoder


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase54_matched_single_center_signal_flip_outputs"


class MatchedSignalEncoder(CenterwiseVIRCHALEncoder):
    def __init__(self, *args, signal_mode="signed", **kwargs):
        super().__init__(*args, **kwargs)
        self.signal_mode = signal_mode
        self.flip_slot = None

    def raw_signed(self, coords, center_orders):
        local = coords[center_orders]
        normal = torch.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0], dim=-1)
        handle = local[:, 4] - local[:, 1:4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        return torch.tanh(signed / scale)

    def signal_values(self, coords, center_orders, center_batch, n_graphs):
        s = self.raw_signed(coords, center_orders)
        if self.flip_slot is not None:
            s = s.clone()
            for gid in range(n_graphs):
                idx = torch.nonzero(center_batch == gid, as_tuple=False).flatten()
                if self.flip_slot < len(idx):
                    s[idx[self.flip_slot]] *= -1
        if self.signal_mode == "abs":
            return s.abs()
        return s

    def stereo_summary(self, coords, center_orders, center_batch, n_graphs):
        s = self.signal_values(coords, center_orders, center_batch, n_graphs)
        feats = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            feats.append(torch.stack([v.mean(), v.std(unbiased=False), v.min(), v.max(), v.abs().mean(), v.sum() / torch.sqrt(torch.tensor(float(len(v)), device=v.device))]))
        return torch.stack(feats)

    def stereo_vector(self, coords, center_orders, center_batch, n_graphs):
        s = self.signal_values(coords, center_orders, center_batch, n_graphs)
        rows = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            padded = torch.zeros(self.center_slots, device=v.device)
            n = min(len(v), self.center_slots)
            padded[:n] = v[:n]
            rows.append(padded)
        return torch.stack(rows)


def train_model(seed, args, rows, signal_mode):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MatchedSignalEncoder(
        args.hidden,
        args.layers,
        args.out_dim,
        use_signed=True,
        distance_only=True,
        center_slots=args.center_slots,
        signal_mode=signal_mode,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    max_centers = max(r["n_centers"] for r in rows)
    for epoch in tqdm(range(args.epochs), desc=f"Phase54 {signal_mode} seed {seed}"):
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
        history.append({"signal_mode": signal_mode, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def encode(model, graphs, flip_slot=None):
    model.eval()
    model.flip_slot = flip_slot
    with torch.no_grad():
        z = model(*pack_graphs(graphs)).cpu().numpy()
    model.flip_slot = None
    return z


def eval_matched_single(model, seed, args, rows, n_centers, signal_mode):
    rng = np.random.default_rng(seed + 5400)
    test_rows = [r for r in rows if r.get("split") == "test"] or rows[-max(1, len(rows) // 4):]
    parent_graphs = [graph_arrays(r, "parent", rng, args.noise) for r in test_rows]
    conf_graphs = [graph_arrays(r, "conf", rng, args.noise) for r in test_rows]
    zp = encode(model, parent_graphs)
    zc = encode(model, conf_graphs)
    zflips = [encode(model, parent_graphs, flip_slot=i) for i in range(n_centers)]
    out = []
    for i, row in enumerate(test_rows):
        cd = float(np.linalg.norm(zp[i] - zc[i]))
        fds = [float(np.linalg.norm(zp[i] - zf[i])) for zf in zflips]
        out.append(
            {
                "experiment": f"matched_single_signal_{signal_mode}_{n_centers}center",
                "signal_mode": signal_mode,
                "seed": seed,
                "id": row["id"],
                "dataset": row["dataset"],
                "n_centers": n_centers,
                "conformer_distance": cd,
                "rotation_distance": 0.0,
                "mirror_distance": float(np.mean(fds)),
                "mirror_ratio": float(np.mean([d / (cd + 1e-12) for d in fds])),
                "flip_ratio_mean": float(np.mean([d / (cd + 1e-12) for d in fds])),
                "mirror_ok": all(cd < d for d in fds),
                "flip_ok": all(cd < d for d in fds),
                "all_ok": all(cd < d for d in fds),
                **{f"flip{i + 1}_distance": fds[i] for i in range(n_centers)},
            }
        )
    return out


def plot(summaries):
    labels = [r["experiment"].replace("matched_single_signal_", "").replace("_", "\n").replace("center", "c") for r in summaries]
    colors = ["#2563eb" if r["signal_mode"] == "signed" else "#dc2626" for r in summaries]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=180)
    axes[0].bar(labels, [r["all_recall_mean"] for r in summaries], color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("matched single-center Recall@1")
    axes[1].bar(labels, [r["flip_ratio_mean"] for r in summaries], color=colors)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("matched flip / conformer")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase54_matched_single_center_signal_flip.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    args = Args()
    args.epochs = 6
    args.virtual_families = 900
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics, all_history = [], []
    for mode in ["signed", "abs"]:
        for seed in args.seeds:
            model, history = train_model(seed, args, virtual_rows, mode)
            all_history.extend(history)
            for n_centers, path in REAL_LIBS.items():
                all_metrics.extend(eval_matched_single(model, seed, args, read_jsonl(path), n_centers, mode))
    summaries = []
    for mode in ["signed", "abs"]:
        for n in [3, 4, 5]:
            experiment = f"matched_single_signal_{mode}_{n}center"
            group = [m for m in all_metrics if m["experiment"] == experiment]
            summaries.append({"signal_mode": mode, "experiment": experiment, **summarize(group)})
    write_csv_any(OUT / "phase54_matched_single_signal_metrics.csv", all_metrics)
    write_csv_any(OUT / "phase54_matched_single_signal_history.csv", all_history)
    (OUT / "phase54_summary.json").write_text(
        json.dumps(
            {
                "protocol": "matched_single_center_signal_flip",
                "note": "Coordinates and graph are identical; only one center-wise signed signal is flipped at evaluation.",
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(summaries)
    print(json.dumps({"out": str(OUT), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
