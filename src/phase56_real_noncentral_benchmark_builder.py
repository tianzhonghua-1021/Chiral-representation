from __future__ import annotations

import json
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase56_real_noncentral_benchmark_outputs"


SEEDS = [
    ("axial", "BINOL", "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"),
    ("axial", "2,2-dihydroxybiphenyl", "Oc1ccccc1-c1ccccc1O"),
    ("axial", "2,2-dimethoxybiphenyl", "COc1ccccc1-c1ccccc1OC"),
    ("planar", "trans-cyclooctene", "C1/C=C\\CCCCC1"),
    ("planar", "cyclooctene", "C1=CCCCCCC1"),
    ("planar", "paracyclophane-core", "C1CCc2ccc(CC1)cc2"),
    ("helical", "phenanthrene", "c1ccc2c(c1)ccc1ccccc12"),
    ("helical", "chrysene", "c1ccc2c(c1)ccc1cc3ccccc3cc21"),
    ("helical", "helicene-like", "c1ccc2c(c1)ccc1c2ccc2ccccc12"),
]


def embed(smiles, seed):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=300)
        except Exception:
            pass
    conf = mol.GetConformer()
    coords = np.asarray([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype="float32")
    coords -= coords.mean(axis=0, keepdims=True)
    return mol, coords


def bonds(mol):
    return [{"begin": b.GetBeginAtomIdx(), "end": b.GetEndAtomIdx(), "type": str(b.GetBondType())} for b in mol.GetBonds()]


def payload(mol, coords, score, label):
    return {
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
        "coords": coords.astype("float32").tolist(),
        "atoms": [{"idx": a.GetIdx(), "atomic_num": a.GetAtomicNum(), "symbol": a.GetSymbol()} for a in mol.GetAtoms()],
        "bonds": bonds(mol),
        "chirality_score": float(score),
        "handed_label": label,
    }


def heavy_indices(mol):
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]


def torsion_score(coords, ids):
    ids = list(ids)
    pts = coords[ids[:5]]
    terms = []
    for i in range(2):
        a = pts[i + 1] - pts[i]
        b = pts[i + 2] - pts[i + 1]
        c = pts[i + 3] - pts[i + 2]
        terms.append(float(np.dot(np.cross(a, b), c)))
    return float(sum(terms))


def planar_score(coords, ids):
    ids = list(ids)
    pts = coords[ids[:5]]
    normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    handle = pts[4] - pts[:4].mean(axis=0)
    return float(np.dot(normal, handle))


def axial_score(coords, ids):
    ids = list(ids)
    pts = coords[ids[:5]]
    lower = pts[1] - pts[2]
    upper = pts[3] - pts[4]
    axis = 0.5 * (pts[3] + pts[4]) - 0.5 * (pts[1] + pts[2])
    return float(np.dot(np.cross(lower, upper), axis))


def score(family, coords, ids):
    if family == "axial":
        return axial_score(coords, ids)
    if family == "planar":
        return planar_score(coords, ids)
    return torsion_score(coords, ids)


def select_score_indices(family, coords, ids):
    mirror = coords.copy()
    mirror[:, 0] *= -1
    best = None
    for combo in itertools.combinations(ids, 5):
        ps = score(family, coords, combo)
        ms = score(family, mirror, combo)
        if np.sign(ps) == np.sign(ms):
            continue
        mag = abs(ps)
        if best is None or mag > best[0]:
            best = (mag, list(combo), ps, ms)
    return best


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


def pairwise_delta(a, b):
    da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
    return float(np.max(np.abs(da - db)))


def build():
    rows, skipped = [], []
    rng = np.random.default_rng(20260812)
    for i, (family, name, smiles) in enumerate(SEEDS):
        item = embed(smiles, 20260812 + i * 17)
        if item is None:
            skipped.append({"family": family, "name": name, "reason": "embed_failed"})
            continue
        mol, parent = item
        ids = heavy_indices(mol)
        if len(ids) < 5:
            skipped.append({"family": family, "name": name, "reason": "too_few_heavy_atoms"})
            continue
        picked = select_score_indices(family, parent, ids)
        if picked is None:
            skipped.append({"family": family, "name": name, "reason": "no_reflection_sensitive_5atom_motif"})
            continue
        _mag, ids, _picked_parent_score, _picked_mirror_score = picked
        mirror = parent.copy()
        mirror[:, 0] *= -1
        rot = parent @ random_rotation(rng).T
        conf = parent + rng.normal(scale=0.035, size=parent.shape).astype("float32")
        conf -= conf.mean(axis=0, keepdims=True)
        ps, ms, cs = score(family, parent, ids), score(family, mirror, ids), score(family, conf, ids)
        if np.sign(ps) == np.sign(ms):
            skipped.append({"family": family, "name": name, "reason": "mirror_score_not_flipped", "parent_score": ps, "mirror_score": ms})
            continue
        rows.append(
            {
                "id": f"phase56_{family}_{len(rows):03d}",
                "family": family,
                "name": name,
                "source": "curated_real_scaffold",
        "score_atom_indices": ids,
                "n_atoms": mol.GetNumAtoms(),
                "heavy_atoms": len(ids),
                "distance_delta_parent_mirror": pairwise_delta(parent, mirror),
                "parent_conf_sign_same": bool(np.sign(ps) == np.sign(cs)),
                "variants": {
                    "parent": payload(mol, parent, ps, "plus" if ps > 0 else "minus"),
                    "mirror": payload(mol, mirror, ms, "plus" if ms > 0 else "minus"),
                    "rot": payload(mol, rot, score(family, rot, ids), "rot"),
                    "conf": payload(mol, conf, cs, "conf"),
                },
            }
        )
    return rows, skipped


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def plot_examples(rows):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10.5, 6.8), dpi=180)
    for i, row in enumerate(rows[:9], start=1):
        ax = fig.add_subplot(3, 3, i, projection="3d")
        for key, color in [("parent", "#2563eb"), ("mirror", "#dc2626")]:
            pts = np.asarray(row["variants"][key]["coords"], dtype="float32")
            ids = row["score_atom_indices"]
            pts = pts[ids]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=16, color=color, label=key)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=0.6)
        ax.set_title(f"{row['family']}: {row['name']}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    fig.tight_layout()
    fig.savefig(OUT / "phase56_real_noncentral_examples.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows, skipped = build()
    write_jsonl(OUT / "phase56_real_noncentral_benchmark.jsonl", rows)
    summary = {
        "protocol": "curated_real_scaffold_noncentral_benchmark",
        "note": "Real RDKit molecular graphs/conformers; mirror partners are coordinate reflections for matched distance control.",
        "accepted": len(rows),
        "skipped": skipped,
        "counts": {fam: sum(r["family"] == fam for r in rows) for fam in ["axial", "planar", "helical"]},
        "max_parent_mirror_distance_delta": max([r["distance_delta_parent_mirror"] for r in rows], default=None),
        "rows": [
            {
                "id": r["id"],
                "family": r["family"],
                "name": r["name"],
                "heavy_atoms": r["heavy_atoms"],
                "score_atom_indices": r["score_atom_indices"],
                "parent_label": r["variants"]["parent"]["handed_label"],
                "mirror_label": r["variants"]["mirror"]["handed_label"],
                "distance_delta": r["distance_delta_parent_mirror"],
            }
            for r in rows
        ],
    }
    (OUT / "phase56_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_examples(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
