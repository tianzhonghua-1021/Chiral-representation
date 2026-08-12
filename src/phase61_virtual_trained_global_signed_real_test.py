from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch import nn
from tqdm import tqdm


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
DEFAULT_IN_CSV = ROOT / "phase60_expanded_real_dataset_qc_outputs" / "phase60_molecule_qc.csv"
DEFAULT_OUT = ROOT / "phase61_virtual_trained_global_signed_real_outputs"
MODES = ["signed", "abs", "distance_only"]
SEEDS = [20260812, 20260813, 20260814]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def embed_heavy_coords(smiles: str, seed: int = 20260812) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 4:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    try:
        AllChem.UFFOptimizeMolecule(mol, maxIters=80)
    except Exception:
        pass
    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    x = coords[heavy]
    return x - x.mean(axis=0, keepdims=True)


def signed_volume(coords: np.ndarray) -> float:
    if len(coords) < 4:
        return 0.0
    x = coords - coords.mean(axis=0, keepdims=True)
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    k = int(np.argmax(np.abs(np.cross(x[i], x[j]) @ x.T)))
    normal = np.cross(x[j] - x[i], x[k] - x[i])
    l = int(np.argmax(np.abs((x - x[i]) @ normal)))
    scale = np.linalg.norm(normal) * np.linalg.norm(x[l] - x[i]) + 1e-9
    return float(np.tanh(np.dot(normal, x[l] - x[i]) / scale))


def distance_stats(coords: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    tri = d[np.triu_indices(len(coords), 1)]
    return np.asarray(
        [tri.min(), tri.mean(), tri.std(), tri.max(), np.percentile(tri, 25), np.percentile(tri, 75)],
        dtype=np.float32,
    )


def featurize(coords: np.ndarray, mode: str) -> np.ndarray:
    s = signed_volume(coords)
    if mode == "abs":
        s = abs(s)
    elif mode == "distance_only":
        s = 0.0
    return np.concatenate([distance_stats(coords), np.asarray([s], dtype=np.float32)]).astype(np.float32)


def virtual_family(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    base = rng.normal(size=(n, 3)).astype(np.float32)
    base[:, 0] *= 1.5
    base[:, 1] *= 0.8
    base[:, 2] *= 0.5
    base -= base.mean(axis=0, keepdims=True)
    return {
        "parent": base,
        "rot": base @ random_rotation(rng).T,
        "conf": base + rng.normal(scale=0.025, size=base.shape).astype(np.float32),
        "mirror": base * np.asarray([-1, 1, 1], dtype=np.float32),
    }


def build_virtual(n_families: int, seed: int) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [virtual_family(rng, int(rng.integers(8, 64))) for _ in range(n_families)]


class Encoder(nn.Module):
    def __init__(self, out_dim: int = 24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, out_dim))

    def forward(self, x):
        return nn.functional.normalize(self.net(x), dim=-1)


def encode(model: Encoder, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).cpu().numpy()


def loss_fn(zp, zr, zc, zm):
    pos = ((zp - zr) ** 2).sum(dim=1).mean() + ((zp - zc) ** 2).sum(dim=1).mean()
    neg = torch.relu(0.35 - torch.linalg.norm(zp - zm, dim=1)).pow(2).mean()
    return pos + 3.0 * neg


def train(mode: str, seed: int, epochs: int = 18, n_families: int = 2500, batch_size: int = 256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = build_virtual(n_families, seed)
    feats = {k: np.stack([featurize(r[k], mode) for r in rows]) for k in ["parent", "rot", "conf", "mirror"]}
    model = Encoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    hist = []
    for epoch in tqdm(range(epochs), desc=f"Phase61 virtual train {mode} seed {seed}"):
        order = rng.permutation(n_families)
        losses = []
        for start in range(0, n_families, batch_size):
            idx = order[start : start + batch_size]
            zp = model(torch.tensor(feats["parent"][idx]))
            zr = model(torch.tensor(feats["rot"][idx]))
            zc = model(torch.tensor(feats["conf"][idx]))
            zm = model(torch.tensor(feats["mirror"][idx]))
            loss = loss_fn(zp, zr, zc, zm)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        hist.append({"mode": mode, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, hist


def real_variants(row: dict, seed: int):
    coords = row.get("_coords")
    if coords is None:
        coords = embed_heavy_coords(row["isomeric_smiles"], seed)
    if coords is None:
        return None
    rng = np.random.default_rng(seed)
    return {
        "parent": coords,
        "rot": coords @ random_rotation(rng).T,
        "conf": coords + rng.normal(scale=0.025, size=coords.shape).astype(np.float32),
        "mirror": coords * np.asarray([-1, 1, 1], dtype=np.float32),
    }


def eval_real(model: Encoder, rows: list[dict], mode: str, seed: int) -> list[dict]:
    out = []
    for row in tqdm(rows, desc=f"Phase61 real eval {mode} seed {seed}", leave=False):
        if str(row.get("representation_ready")).lower() != "true":
            continue
        variants = real_variants(row, seed)
        if variants is None:
            continue
        z = {k: encode(model, featurize(v, mode)[None, :])[0] for k, v in variants.items()}
        cd = float(np.linalg.norm(z["parent"] - z["conf"]))
        rd = float(np.linalg.norm(z["parent"] - z["rot"]))
        md = float(np.linalg.norm(z["parent"] - z["mirror"]))
        out.append(
            {
                "mode": mode,
                "seed": seed,
                "chirality_type": row["chirality_type"],
                "source_query": row["source_query"],
                "pubchem_cid": row["pubchem_cid"],
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_conformer_ratio": md / (cd + 1e-12),
                "rotation_conformer_ratio": rd / (cd + 1e-12),
                "ok": cd < md,
            }
        )
    return out


def precompute_real_coords(rows: list[dict]) -> list[dict]:
    ready = []
    for row in tqdm(rows, desc="Phase61 precompute real 3D coords"):
        if str(row.get("representation_ready")).lower() != "true":
            continue
        coords = embed_heavy_coords(row["isomeric_smiles"], 20260812)
        if coords is None:
            continue
        item = dict(row)
        item["_coords"] = coords
        ready.append(item)
    return ready


def summarize(metrics: list[dict]) -> list[dict]:
    out = []
    for mode in MODES:
        for ctype in ["central", "axial", "planar", "helical"]:
            group = [r for r in metrics if r["mode"] == mode and r["chirality_type"] == ctype]
            if not group:
                continue
            out.append(
                {
                    "mode": mode,
                    "chirality_type": ctype,
                    "test_n": len({r["pubchem_cid"] for r in group}),
                    "seeds": len({r["seed"] for r in group}),
                    "recall_mean": float(np.mean([r["ok"] for r in group])),
                    "mirror_conformer_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                    "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                    "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                    "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
                }
            )
    return out


def plot(summary: list[dict]) -> None:
    families = ["central", "axial", "planar", "helical"]
    x = np.arange(len(families))
    width = 0.24
    colors = {"signed": "#2563eb", "abs": "#dc2626", "distance_only": "#64748b"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=180)
    for i, mode in enumerate(MODES):
        part = [next(r for r in summary if r["mode"] == mode and r["chirality_type"] == f) for f in families]
        pos = x + (i - 1) * width
        axes[0].bar(pos, [r["recall_mean"] for r in part], width, color=colors[mode], label=mode)
        axes[1].bar(pos, [r["mirror_conformer_ratio_mean"] for r in part], width, color=colors[mode], label=mode)
    axes[0].set_xticks(x, families)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall: conformer closer than mirror")
    axes[0].set_title("Virtual-trained encoder on real PubChem molecules")
    axes[1].set_xticks(x, families)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer distance")
    axes[1].set_title("Mirror separation")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase61_virtual_trained_real_zero_shot.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_IN_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args_cli = parser.parse_args()
    global IN_CSV, OUT
    IN_CSV = args_cli.input_csv
    OUT = args_cli.out_dir
    OUT.mkdir(exist_ok=True)
    rows = precompute_real_coords(read_csv(IN_CSV))
    metrics, history = [], []
    for mode in MODES:
        for seed in SEEDS:
            model, hist = train(mode, seed)
            history.extend(hist)
            metrics.extend(eval_real(model, rows, mode, seed))
    summary = summarize(metrics)
    write_csv(OUT / "phase61_metrics.csv", metrics)
    write_csv(OUT / "phase61_history.csv", history)
    write_csv(OUT / "phase61_summary.csv", summary)
    (OUT / "phase61_summary.json").write_text(
        json.dumps(
            {
                "protocol": "virtual_only_global_signed_encoder_real_pubchem_zero_shot",
                "training": "synthetic virtual point-cloud chirality only; no real molecule training",
                "test": str(IN_CSV),
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plot(summary)
    print(json.dumps({"out": str(OUT), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
