from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from phase37_three_center_real_test import loss_fn
from phase39_four_center_expansion import summarize
from phase40_strict_holdout_and_baselines import read_jsonl, write_csv_any
from phase46_virchal_virtual_to_real import REAL_LIBS, build_virtual_rows, eval_real, pack_graphs, row_to_graph
from phase49_centerwise_virchal_matched_reflection import Args, CenterwiseVIRCHALEncoder


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase53_signed_signal_negative_controls_outputs"


class SignalControlEncoder(CenterwiseVIRCHALEncoder):
    def __init__(self, *args, signal_mode="signed", **kwargs):
        super().__init__(*args, **kwargs)
        self.signal_mode = signal_mode

    def signed_values(self, coords, center_orders):
        local = coords[center_orders]
        normal = torch.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0], dim=-1)
        handle = local[:, 4] - local[:, 1:4].mean(dim=1)
        signed = (normal * handle).sum(dim=-1)
        scale = torch.linalg.norm(normal, dim=-1) * torch.linalg.norm(handle, dim=-1) + 1e-9
        s = torch.tanh(signed / scale)
        if self.signal_mode == "abs":
            return s.abs()
        if self.signal_mode == "fixed_positive":
            return torch.ones_like(s)
        if self.signal_mode == "random_sign":
            # Deterministic but chemically meaningless sign from atom indices.
            sign = torch.where((center_orders[:, 0] % 2) == 0, 1.0, -1.0).to(s.device)
            return s.abs() * sign
        return s

    def stereo_summary(self, coords, center_orders, center_batch, n_graphs):
        s = self.signed_values(coords, center_orders)
        feats = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            feats.append(torch.stack([v.mean(), v.std(unbiased=False), v.min(), v.max(), v.abs().mean(), v.sum() / torch.sqrt(torch.tensor(float(len(v)), device=v.device))]))
        return torch.stack(feats)

    def stereo_vector(self, coords, center_orders, center_batch, n_graphs):
        s = self.signed_values(coords, center_orders)
        rows = []
        for gid in range(n_graphs):
            v = s[center_batch == gid]
            padded = torch.zeros(self.center_slots, device=v.device)
            n = min(len(v), self.center_slots)
            padded[:n] = v[:n]
            rows.append(padded)
        return torch.stack(rows)


def train_control(seed, args, rows, signal_mode):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SignalControlEncoder(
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
    for epoch in tqdm(range(args.epochs), desc=f"Phase53 {signal_mode} seed {seed}"):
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


def plot(summaries):
    labels = [r["experiment"].replace("_real_zero_shot_", "\n").replace("center", "c") for r in summaries]
    colors = ["#2563eb" if r["signal_mode"] == "signed" else "#dc2626" for r in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.1), dpi=180)
    axes[0].bar(labels, [r["all_recall_mean"] for r in summaries], color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("all-negative Recall@1")
    axes[1].bar(labels, [r["mirror_ratio_mean"] for r in summaries], color=colors)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer")
    axes[2].bar(labels, [r["flip_ratio_mean"] for r in summaries], color=colors)
    axes[2].axhline(1, color="black", lw=1, ls="--")
    axes[2].set_ylabel("flip / conformer")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "phase53_signed_signal_controls.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    args = Args()
    args.epochs = 6
    args.virtual_families = 900
    virtual_rows = build_virtual_rows(args.virtual_families, [3, 4, 5], args.seeds[0])
    all_metrics, all_history = [], []
    modes = ["signed", "abs", "fixed_positive", "random_sign"]
    for mode in modes:
        args.experiment_name = f"signal_{mode}_distance_graph_real_zero_shot"
        args.distance_only = True
        args.use_signed = True
        for seed in args.seeds:
            model, history = train_control(seed, args, virtual_rows, mode)
            all_history.extend(history)
            for n_centers, path in REAL_LIBS.items():
                for row in eval_real(model, seed, args, read_jsonl(path), n_centers):
                    row["signal_mode"] = mode
                    all_metrics.append(row)

    summaries = []
    for mode in modes:
        for n in [3, 4, 5]:
            experiment = f"signal_{mode}_distance_graph_real_zero_shot_{n}center"
            group = [m for m in all_metrics if m["experiment"] == experiment]
            summaries.append({"signal_mode": mode, "experiment": experiment, **summarize(group)})

    write_csv_any(OUT / "phase53_signed_signal_control_metrics.csv", all_metrics)
    write_csv_any(OUT / "phase53_signed_signal_control_history.csv", all_history)
    (OUT / "phase53_summary.json").write_text(
        json.dumps(
            {
                "protocol": "negative_controls_for_centerwise_signed_signal",
                "graph_message": "distance_only",
                "modes": modes,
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
