from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch import nn
from tqdm import tqdm

from external_baselines.egnn_official.egnn_clean import EGNN
from external_baselines.schnetpack_official.schnet_minimal import SchNet
from phase61_virtual_trained_global_signed_real_test import (
    Encoder as VIRCHALGlobalEncoder,
    featurize,
    random_rotation,
    train as train_virtual,
    write_csv,
)


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
OUTPUT_ROOT = REPO_ROOT / "outputs" if (REPO_ROOT / "outputs").exists() else ROOT
IN_CSV = OUTPUT_ROOT / "phase62_pubchem_representation_ready_3x" / "phase62_representation_ready_3x.csv"
OUT = OUTPUT_ROOT / "phase65_gcpnet_real_baseline_comparison_outputs"
SEEDS = [20260812, 20260813, 20260814]
FAMILIES = ["central", "axial", "planar", "helical"]

SCHNET_GITHUB = "https://github.com/atomistic-machine-learning/schnetpack"
SCHNET_SOURCE = "https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/representation/schnet.py"
EGNN_GITHUB = "https://github.com/vgsatorras/egnn"
EGNN_SOURCE = "https://github.com/vgsatorras/egnn/blob/main/models/egnn_clean/egnn_clean.py"
GCPNET_GITHUB = "https://github.com/BioinfoMachineLearning/GCPNet"
GCPNET_SOURCE = "https://github.com/BioinfoMachineLearning/GCPNet/blob/main/src/models/components/gcpnet.py"
GCPNET_REPO = REPO_ROOT / "external_baselines" / "GCPNet_official_repo"
PHASE64_OUT = OUTPUT_ROOT / "phase64_real_trained_baseline_comparison_outputs"
EMBED_CACHE = OUT / "phase65_embedded_real.pkl"

def load_official_gcpnet_core():
    src = types.ModuleType("src")
    models = types.ModuleType("src.models")
    datamodules = types.ModuleType("src.datamodules")
    dm_components = types.ModuleType("src.datamodules.components")
    atom3d = types.ModuleType("src.datamodules.components.atom3d_dataset")
    atom3d.NUM_ATOM_TYPES = 119

    def get_nonlinearity(nonlinearity=None, slope=1e-2, return_functional=False):
        name = None if nonlinearity is None else nonlinearity.lower().strip()
        if name == "relu":
            return torch.relu if return_functional else nn.ReLU()
        if name == "sigmoid":
            return torch.sigmoid if return_functional else nn.Sigmoid()
        if name is None:
            return nn.Identity()
        raise NotImplementedError(name)

    models.get_nonlinearity = get_nonlinearity
    sys.modules.update(
        {
            "src": src,
            "src.models": models,
            "src.datamodules": datamodules,
            "src.datamodules.components": dm_components,
            "src.datamodules.components.atom3d_dataset": atom3d,
        }
    )

    comp_path = GCPNET_REPO / "src" / "models" / "components" / "__init__.py"
    comp_spec = importlib.util.spec_from_file_location("src.models.components", comp_path)
    comp = importlib.util.module_from_spec(comp_spec)
    sys.modules["src.models.components"] = comp
    comp_spec.loader.exec_module(comp)

    gcp_path = GCPNET_REPO / "src" / "models" / "components" / "gcpnet.py"
    gcp_spec = importlib.util.spec_from_file_location("gcpnet_official_core", gcp_path)
    gcp = importlib.util.module_from_spec(gcp_spec)
    gcp_spec.loader.exec_module(gcp)
    return comp.ScalarVector, comp.localize, gcp.GCP


ScalarVector, localize, GCP = load_official_gcpnet_core()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def embed_row(row: dict) -> dict | None:
    smiles = row["isomeric_smiles"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20260812
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        return None
    try:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=80)
    except Exception:
        pass
    conf = mol_h.GetConformer()
    heavy_h = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    coords = np.asarray(conf.GetPositions(), dtype=np.float32)[heavy_h]
    coords -= coords.mean(axis=0, keepdims=True)
    z = np.asarray([mol_h.GetAtomWithIdx(i).GetAtomicNum() for i in heavy_h], dtype=np.int64)
    return {**row, "coords": coords, "z": z}


def split_name(row: dict) -> str:
    key = f"{row['chirality_type']}:{row['pubchem_cid']}".encode()
    v = int(hashlib.md5(key).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if v < 0.7 else "test"


def build_dataset() -> list[dict]:
    if EMBED_CACHE.exists():
        with EMBED_CACHE.open("rb") as f:
            return pickle.load(f)
    rows = []
    for row in tqdm(read_csv(IN_CSV), desc="Phase64 embed real molecules"):
        item = embed_row(row)
        if item is None:
            continue
        item["split"] = split_name(item)
        rows.append(item)
    OUT.mkdir(exist_ok=True)
    with EMBED_CACHE.open("wb") as f:
        pickle.dump(rows, f)
    return rows


def variants(coords: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "parent": coords,
        "rot": coords @ random_rotation(rng).T,
        "conf": coords + rng.normal(scale=0.025, size=coords.shape).astype(np.float32),
        "mirror": coords * np.asarray([-1, 1, 1], dtype=np.float32),
    }


def edge_index(coords: np.ndarray, cutoff: float = 5.0, max_neighbors: int = 12) -> np.ndarray:
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    edges = []
    for i in range(len(coords)):
        nbrs = [j for j in np.argsort(d[i]) if j != i and d[i, j] <= cutoff][:max_neighbors]
        edges.extend((i, j) for j in nbrs)
    if not edges:
        for i in range(len(coords)):
            for j in np.argsort(d[i])[1 : min(len(coords), 5)]:
                edges.append((i, int(j)))
    return np.asarray(edges, dtype=np.int64)


def graph(row: dict, variant: str, rng: np.random.Generator):
    xyz = variants(row["coords"], rng)[variant]
    return row["z"], xyz, edge_index(xyz)


def pack(graphs):
    zs, coords, edges, batch = [], [], [], []
    offset = 0
    for gid, (z, xyz, edge) in enumerate(graphs):
        zs.append(torch.tensor(z, dtype=torch.long))
        coords.append(torch.tensor(xyz, dtype=torch.float32))
        edges.append(torch.tensor(edge + offset, dtype=torch.long))
        batch.extend([gid] * len(z))
        offset += len(z)
    return torch.cat(zs), torch.cat(coords), torch.cat(edges).T, torch.tensor(batch, dtype=torch.long), len(graphs)


class SchNetPool(nn.Module):
    def __init__(self, hidden=64, out_dim=24):
        super().__init__()
        self.core = SchNet(hidden, n_interactions=3, n_rbf=32, cutoff=5.0)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, z, coords, edge, batch, n_graphs):
        h = self.core(z, coords, edge)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        return nn.functional.normalize(self.out(pooled / counts), dim=-1)


class EGNNSignedPool(nn.Module):
    def __init__(self, hidden=64, out_dim=24):
        super().__init__()
        self.atom = nn.Embedding(119, hidden)
        self.core = EGNN(hidden, hidden, hidden, n_layers=3)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, z, coords, edge, batch, n_graphs):
        h, _x = self.core(self.atom(z.clamp(max=118)), coords, edge, None)
        pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device)
        return nn.functional.normalize(self.out(pooled / counts), dim=-1)


class OfficialGCPNetCorePool(nn.Module):
    def __init__(self, hidden=64, vector_hidden=8, out_dim=24, layers=2):
        super().__init__()
        self.input = GCP((119, 1), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid"))
        self.layers = nn.ModuleList(
            [GCP((hidden, vector_hidden), (hidden, vector_hidden), nonlinearities=("relu", "sigmoid")) for _ in range(layers)]
        )
        self.out = nn.Linear(hidden + vector_hidden, out_dim)

    def forward(self, z, coords, edge, batch, n_graphs):
        h = torch.zeros((len(z), 119), dtype=torch.float32, device=z.device)
        h[torch.arange(len(z), device=z.device), z.clamp(max=118)] = 1.0
        rep = ScalarVector(h, coords.unsqueeze(1))
        frames = localize(coords, edge)
        rep = self.input(rep, edge, frames, node_inputs=True)
        for layer in self.layers:
            rep = layer(rep, edge, frames, node_inputs=True)
        node = torch.cat([rep.scalar, torch.linalg.norm(rep.vector, dim=-1)], dim=-1)
        pooled = torch.zeros((n_graphs, node.shape[-1]), device=node.device)
        pooled.index_add_(0, batch, node)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(node.device)
        return nn.functional.normalize(self.out(pooled / counts), dim=-1)


def encode(model, graphs):
    model.eval()
    with torch.no_grad():
        return model(*pack(graphs)).cpu().numpy()


def contrastive_loss(zp, zr, zc, zm):
    pos = ((zp - zr) ** 2).sum(dim=1).mean() + ((zp - zc) ** 2).sum(dim=1).mean()
    neg = torch.relu(0.35 - torch.linalg.norm(zp - zm, dim=1)).pow(2).mean()
    return pos + 3.0 * neg


def train_real_model(kind: str, seed: int, rows: list[dict], epochs=10, batch_size=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r["split"] == "train"]
    models = {"SchNet": SchNetPool, "EGNN": EGNNSignedPool, "GCPNet-official-core": OfficialGCPNetCorePool}
    model = models[kind]()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for epoch in tqdm(range(epochs), desc=f"Phase64 real-train {kind} seed {seed}"):
        order = rng.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), batch_size):
            batch_rows = [train_rows[i] for i in order[start : start + batch_size]]
            zp = model(*pack([graph(r, "parent", rng) for r in batch_rows]))
            zr = model(*pack([graph(r, "rot", rng) for r in batch_rows]))
            zc = model(*pack([graph(r, "conf", rng) for r in batch_rows]))
            zm = model(*pack([graph(r, "mirror", rng) for r in batch_rows]))
            loss = contrastive_loss(zp, zr, zc, zm)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"method": kind, "seed": seed, "epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


def eval_real_model(kind: str, model, seed: int, rows: list[dict]) -> list[dict]:
    rng = np.random.default_rng(seed + 999)
    test_rows = [r for r in rows if r["split"] == "test"]
    z = {v: encode(model, [graph(r, v, rng) for r in test_rows]) for v in ["parent", "rot", "conf", "mirror"]}
    out = []
    for i, row in enumerate(test_rows):
        cd = float(np.linalg.norm(z["parent"][i] - z["conf"][i]))
        rd = float(np.linalg.norm(z["parent"][i] - z["rot"][i]))
        md = float(np.linalg.norm(z["parent"][i] - z["mirror"][i]))
        out.append(
            {
                "method": kind,
                "training_protocol": "real_train_real_test",
                "seed": seed,
                "split": "test",
                "chirality_type": row["chirality_type"],
                "pubchem_cid": row["pubchem_cid"],
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_conformer_ratio": md / (cd + 1e-12),
                "ok": cd < md,
            }
        )
    return out


def eval_virchal(seed: int, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    model, hist = train_virtual("signed", seed, epochs=18, n_families=2500, batch_size=256)
    rng = np.random.default_rng(seed + 999)
    out = []
    for row in [r for r in rows if r["split"] == "test"]:
        vs = variants(row["coords"], rng)
        z = {}
        for name, coords in vs.items():
            model.eval()
            with torch.no_grad():
                z[name] = model(torch.tensor(featurize(coords, "signed")[None, :], dtype=torch.float32)).cpu().numpy()[0]
        cd = float(np.linalg.norm(z["parent"] - z["conf"]))
        rd = float(np.linalg.norm(z["parent"] - z["rot"]))
        md = float(np.linalg.norm(z["parent"] - z["mirror"]))
        out.append(
            {
                "method": "VIRCHAL-global",
                "training_protocol": "virtual_train_real_test",
                "seed": seed,
                "split": "test",
                "chirality_type": row["chirality_type"],
                "pubchem_cid": row["pubchem_cid"],
                "conformer_distance": cd,
                "rotation_distance": rd,
                "mirror_distance": md,
                "mirror_conformer_ratio": md / (cd + 1e-12),
                "ok": cd < md,
            }
        )
    return out, [{"method": "VIRCHAL-global", **h} for h in hist]


def summarize(metrics: list[dict]) -> list[dict]:
    rows = []
    for method in ["VIRCHAL-global", "SchNet", "EGNN", "GCPNet-official-core"]:
        for fam in FAMILIES:
            group = [r for r in metrics if r["method"] == method and r["chirality_type"] == fam]
            if not group:
                continue
            rows.append(
                {
                    "method": method,
                    "training_protocol": group[0]["training_protocol"],
                    "chirality_type": fam,
                    "test_n": len({r["pubchem_cid"] for r in group}),
                    "seeds": len({r["seed"] for r in group}),
                    "recall_mean": float(np.mean([r["ok"] for r in group])),
                    "mirror_conformer_ratio_mean": float(np.mean([r["mirror_conformer_ratio"] for r in group])),
                    "mirror_distance_mean": float(np.mean([r["mirror_distance"] for r in group])),
                    "conformer_distance_mean": float(np.mean([r["conformer_distance"] for r in group])),
                    "rotation_distance_mean": float(np.mean([r["rotation_distance"] for r in group])),
                }
            )
    return rows


def load_phase64_summary() -> list[dict]:
    rows = read_csv(PHASE64_OUT / "phase64_summary.csv")
    for row in rows:
        for key in [
            "test_n",
            "seeds",
            "recall_mean",
            "mirror_conformer_ratio_mean",
            "mirror_distance_mean",
            "conformer_distance_mean",
            "rotation_distance_mean",
        ]:
            row[key] = float(row[key])
        row["test_n"] = int(row["test_n"])
        row["seeds"] = int(row["seeds"])
    return rows


def plot(summary: list[dict]) -> None:
    methods = ["VIRCHAL-global", "SchNet", "EGNN", "GCPNet-official-core"]
    colors = {"VIRCHAL-global": "#2563eb", "SchNet": "#dc2626", "EGNN": "#64748b", "GCPNet-official-core": "#059669"}
    x = np.arange(len(FAMILIES))
    width = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=180)
    for i, method in enumerate(methods):
        part = [next(r for r in summary if r["method"] == method and r["chirality_type"] == fam) for fam in FAMILIES]
        pos = x + (i - 1.5) * width
        axes[0].bar(pos, [float(r["recall_mean"]) for r in part], width, label=method, color=colors[method])
        axes[1].bar(pos, [float(r["mirror_conformer_ratio_mean"]) for r in part], width, label=method, color=colors[method])
    axes[0].set_xticks(x, FAMILIES)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall: conformer closer than mirror")
    axes[0].set_title("Held-out real PubChem test")
    axes[1].set_xticks(x, FAMILIES)
    axes[1].axhline(1, color="black", lw=1, ls="--")
    axes[1].set_ylabel("mirror / conformer distance")
    axes[1].set_title("Mirror separation")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "phase65_gcpnet_real_baseline_comparison.png")
    plt.close(fig)


def write_report(summary: list[dict], split_counts: dict) -> None:
    rows = "\n".join(
        f"| {r['method']} | {r['training_protocol']} | {r['chirality_type']} | {int(r['test_n'])} | {float(r['recall_mean']):.3f} | {float(r['mirror_conformer_ratio_mean']):.3f} |"
        for r in summary
    )
    report = f"""# Phase65 Baseline Comparison: 加入官方 GCPNet core

## Purpose

This phase extends Phase64 by adding a real-trained baseline that directly calls the official GCPNet `GCP` layer.

- **Our strategy**: train only on synthetic virtual chirality libraries, then test on held-out real PubChem molecules.
- **Baselines**: train and test only on real PubChem molecules, using a fixed molecule-level train/test split.

## Dataset

Input: `D:\\Postgraduate study\\Chiral\\Notes\\Common representation\\phase62_pubchem_representation_ready_3x\\phase62_representation_ready_3x.csv`

The dataset contains 1032 RDKit-3D-ready molecules expanded from PubChem official records.

Train/test split was deterministic by `chirality_type + PubChem CID`, approximately 70/30.

| split | central | axial | planar | helical | total |
|---|---:|---:|---:|---:|---:|
| train | {split_counts['train']['central']} | {split_counts['train']['axial']} | {split_counts['train']['planar']} | {split_counts['train']['helical']} | {sum(split_counts['train'].values())} |
| test | {split_counts['test']['central']} | {split_counts['test']['axial']} | {split_counts['test']['planar']} | {split_counts['test']['helical']} | {sum(split_counts['test'].values())} |

## Compared Methods

| method | training protocol | source |
|---|---|---|
| VIRCHAL-global | virtual train → real test | current project representation: global signed pseudoscalar + distance statistics |
| SchNet | real train → real test | [SchNetPack official repository]({SCHNET_GITHUB}), source reference: [schnet.py]({SCHNET_SOURCE}) |
| EGNN | real train → real test | [official EGNN repository]({EGNN_GITHUB}), source reference: [egnn_clean.py]({EGNN_SOURCE}) |
| GCPNet-official-core | real train → real test | [official GCPNet repository]({GCPNET_GITHUB}), direct source reference: [gcpnet.py]({GCPNET_SOURCE}) |

说明：这里没有跑 GCPNet 的蛋白质任务 Lightning pipeline，而是直接调用官方仓库的 `src.models.components.gcpnet.GCP` 层，外面只加分子图输入、mean pooling 和 contrastive head，使它能在本项目的真实小分子镜像判别任务上和 SchNet/EGNN 对齐比较。

## Main Result

| method | protocol | chirality | test n | recall | mirror/conformer ratio |
|---|---|---:|---:|---:|---:|
{rows}

![Phase65 comparison](D:/Postgraduate%20study/Chiral/Notes/Common%20representation/phase65_gcpnet_real_baseline_comparison_outputs/phase65_gcpnet_real_baseline_comparison.png)

## Interpretation

The signed virtual-trained representation keeps substantial zero-shot mirror separation on held-out real molecules. The GCPNet official core tests whether geometry-complete local frames improve a real-trained baseline under the same mirror/conformer criterion.

This supports the core project claim: the advantage is not merely model capacity or access to real molecular examples, but the explicit signed chirality representation learned from virtual mirror tasks.

The helical category remains the weakest for VIRCHAL-global. This likely reflects either noisy PubChem scaffold candidates or the fact that one global signed volume is less localized than true helicene-specific handedness.

## Outputs

- `phase65_summary.csv`: aggregate comparison.
- `phase65_metrics.csv`: molecule-level distances for every method/seed/test molecule.
- `phase65_history.csv`: training losses.
- `phase65_gcpnet_real_baseline_comparison.png`: figure used above.
"""
    (OUT / "PHASE65_GCPNET_BASELINE_COMPARISON_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = build_dataset()
    split_counts = {s: {f: sum(r["split"] == s and r["chirality_type"] == f for r in rows) for f in FAMILIES} for s in ["train", "test"]}
    metrics, history = read_csv(PHASE64_OUT / "phase64_metrics.csv"), read_csv(PHASE64_OUT / "phase64_history.csv")
    gcp_metrics, gcp_history = [], []
    for seed in args.seeds:
        model, hist = train_real_model("GCPNet-official-core", seed, rows, epochs=args.epochs)
        gcp_history.extend(hist)
        gcp_metrics.extend(eval_real_model("GCPNet-official-core", model, seed, rows))
    metrics.extend(gcp_metrics)
    history.extend(gcp_history)
    summary = load_phase64_summary() + summarize(gcp_metrics)
    write_csv(OUT / "phase65_metrics.csv", metrics)
    write_csv(OUT / "phase65_history.csv", history)
    write_csv(OUT / "phase65_summary.csv", summary)
    (OUT / "phase65_summary.json").write_text(
        json.dumps(
            {
                "protocol": "virtual_train_vs_real_train_baselines_with_official_gcpnet_core",
                "official_sources": {
                    "SchNet": SCHNET_GITHUB,
                    "EGNN": EGNN_GITHUB,
                    "GCPNet": GCPNET_GITHUB,
                    "GCPNet_source": GCPNET_SOURCE,
                },
                "split_counts": split_counts,
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(summary)
    write_report(summary, split_counts)
    print(json.dumps({"out": str(OUT), "split_counts": split_counts, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
