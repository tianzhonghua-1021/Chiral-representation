from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from phase7_axial_zero_shot import axial_score, make_axial, pairwise_distances
from phase10_chem_like_planar_helical import helical_score, make_family as make_chem_like, planar_score


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase55_noncentral_chirality_signed_validation_outputs"
FAMILIES = ["axial", "planar", "helical"]
MODES = ["signed", "abs", "distance_only"]
SEEDS = [20260809, 20260810]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def make_noncentral_family(family, n, noise, seed):
    rng = np.random.default_rng(seed + int(noise * 10000))
    if family == "axial":
        parent, mirror, _rot, conf = make_axial(n=n, noise=noise)
        score = axial_score
    elif family == "planar":
        parent, mirror, _rot, conf = make_chem_like("planar_chem_like", n=n, noise=noise, seed=seed)
        score = planar_score
    elif family == "helical":
        parent, mirror, _rot, conf = make_chem_like("helical_chem_like", n=n, noise=noise, seed=seed)
        score = helical_score
    else:
        raise ValueError(family)
    rot = np.stack([(x @ random_rotation(rng).T) for x in parent]).astype("float32")
    return parent, mirror, rot, conf, score


def features(x, score_fn, mode):
    d = pairwise_distances(x)
    iu = np.triu_indices(d.shape[1], 1)
    dist = d[:, iu[0], iu[1]]
    s = np.tanh(score_fn(x)).reshape(-1, 1).astype("float32")
    if mode == "abs":
        s = np.abs(s)
    elif mode == "distance_only":
        s = np.zeros_like(s)
    return np.concatenate([dist.astype("float32"), s], axis=1)


class FeatureEncoder(nn.Module):
    def __init__(self, in_dim=11, out_dim=24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, out_dim))

    def forward(self, x):
        return nn.functional.normalize(self.net(x), dim=-1)


def loss_fn(zp, zr, zc, zm, margin=0.35):
    pos = ((zp - zr) ** 2).sum(dim=1).mean() + ((zp - zc) ** 2).sum(dim=1).mean()
    neg = torch.relu(margin - torch.linalg.norm(zp - zm, dim=1)).pow(2).mean()
    return pos + 3.0 * neg


def build_split(n_train=450, n_test=180, noise=0.04, seed=20260809):
    rows = {}
    for family in FAMILIES:
        parent, mirror, rot, conf, score = make_noncentral_family(family, n_train + n_test, noise, seed)
        rows[family] = {
            "train": {k: v[:n_train] for k, v in {"parent": parent, "mirror": mirror, "rot": rot, "conf": conf}.items()},
            "test": {k: v[n_train:] for k, v in {"parent": parent, "mirror": mirror, "rot": rot, "conf": conf}.items()},
            "score": score,
            "distance_delta_max": float(np.max(np.abs(pairwise_distances(parent) - pairwise_distances(mirror)))),
        }
    return rows


def train(seed, rows, mode, epochs=12, batch_size=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FeatureEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_feats = []
    for family in FAMILIES:
        score = rows[family]["score"]
        data = rows[family]["train"]
        train_feats.append({k: features(v, score, mode) for k, v in data.items()})
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase55 {mode} seed {seed}"):
        losses = []
        for family_data in train_feats:
            n = len(family_data["parent"])
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                zp = model(torch.tensor(family_data["parent"][idx]))
                zr = model(torch.tensor(family_data["rot"][idx]))
                zc = model(torch.tensor(family_data["conf"][idx]))
                zm = model(torch.tensor(family_data["mirror"][idx]))
                loss = loss_fn(zp, zr, zc, zm)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
        history.append({"mode": mode, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def encode(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x)).cpu().numpy()


def eval_model(model, rows, mode, seed):
    out = []
    for family in FAMILIES:
        score = rows[family]["score"]
        data = {k: features(v, score, mode) for k, v in rows[family]["test"].items()}
        zp, zr, zc, zm = [encode(model, data[k]) for k in ["parent", "rot", "conf", "mirror"]]
        cd = np.linalg.norm(zp - zc, axis=1)
        rd = np.linalg.norm(zp - zr, axis=1)
        md = np.linalg.norm(zp - zm, axis=1)
        ok = cd < md
        out.append(
            {
                "mode": mode,
                "seed": seed,
                "family": family,
                "test_n": len(cd),
                "distance_delta_max": rows[family]["distance_delta_max"],
                "recall": float(np.mean(ok)),
                "mirror_conformer_ratio": float(np.mean(md / (cd + 1e-12))),
                "mirror_distance_mean": float(md.mean()),
                "conformer_distance_mean": float(cd.mean()),
                "rotation_distance_mean": float(rd.mean()),
            }
        )
    return out


def summarize(rows):
    out = []
    for mode in MODES:
        for family in FAMILIES:
            group = [r for r in rows if r["mode"] == mode and r["family"] == family]
            out.append(
                {
                    "mode": mode,
                    "family": family,
                    "test_n": group[0]["test_n"],
                    "seeds": len(group),
                    "recall_mean": float(np.mean([r["recall"] for r in group])),
                    "recall_std": float(np.std([r["recall"] for r in group])),
                    "ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                    "ratio_std": float(np.std([r["mirror_conformer_ratio"] for r in group])),
                    "distance_delta_max": float(max(r["distance_delta_max"] for r in group)),
                }
            )
    return out


def plot(summary):
    labels = FAMILIES
    x = np.arange(len(labels))
    width = 0.24
    colors = {"signed": "#2563eb", "abs": "#dc2626", "distance_only": "#64748b"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=180)
    for i, mode in enumerate(MODES):
        part = [next(r for r in summary if r["mode"] == mode and r["family"] == fam) for fam in labels]
        pos = x + (i - 1) * width
        axes[0].bar(pos, [r["recall_mean"] for r in part], width, label=mode, color=colors[mode])
        axes[1].bar(pos, [r["ratio_mean"] for r in part], width, label=mode, color=colors[mode])
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[0].set_title("Non-central chirality retrieval")
    axes[1].set_xticks(x, labels)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer")
    axes[1].set_title("Mirror separation")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase55_noncentral_signed_validation.png")
    plt.close(fig)


def plot_examples(rows):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10.5, 3.6), dpi=180)
    for i, family in enumerate(FAMILIES, start=1):
        parent = rows[family]["test"]["parent"][0]
        mirror = rows[family]["test"]["mirror"][0]
        ax = fig.add_subplot(1, 3, i, projection="3d")
        for pts, color, label in [(parent, "#2563eb", "parent"), (mirror, "#dc2626", "mirror")]:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=color, s=18, label=label)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=0.55)
        ax.set_title(family)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    fig.tight_layout()
    fig.savefig(OUT / "phase55_noncentral_examples.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = build_split()
    all_metrics, all_history = [], []
    for mode in MODES:
        for seed in SEEDS:
            model, history = train(seed, rows, mode)
            all_history.extend(history)
            all_metrics.extend(eval_model(model, rows, mode, seed))
    summary = summarize(all_metrics)
    write_csv(OUT / "phase55_metrics.csv", all_metrics)
    write_csv(OUT / "phase55_history.csv", all_history)
    write_csv(OUT / "phase55_summary.csv", summary)
    (OUT / "phase55_summary.json").write_text(
        json.dumps(
            {
                "protocol": "synthetic_axial_planar_helical_signed_channel_validation",
                "training": "synthetic non-central virtual libraries only",
                "test": "held-out synthetic axial/planar/helical families",
                "modes": MODES,
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(summary)
    plot_examples(rows)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
