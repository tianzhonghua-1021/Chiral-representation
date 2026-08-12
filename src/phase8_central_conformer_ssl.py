from __future__ import annotations

import csv
import json
import sys
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
PHASE1 = ROOT / "phase1_outputs"
OUT = ROOT / "phase8_central_conformer_ssl_outputs"
SEED = 20260809

sys.path.insert(0, str(GCP))
sys.path.insert(0, str(ROOT))
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402
from phase7_axial_zero_shot import make_axial, embed as embed_np  # noqa: E402


def load_rows_and_coords():
    coords = np.load(PHASE1 / "central_chirality_pilot.npz")["coords"].astype("float32")
    with (PHASE1 / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row"] = int(r["row"])
    return rows, coords


def family_arrays(rows, coords, split):
    by = {}
    for r in rows:
        if r["split"] == split:
            by.setdefault(r["family_id"], {})[r["variant"]] = r["row"]
    fams = sorted(f for f, v in by.items() if {"parent", "mirror", "rot_0"} <= set(v))
    parent = np.stack([coords[by[f]["parent"]] for f in fams])
    mirror = np.stack([coords[by[f]["mirror"]] for f in fams])
    rot = np.stack([coords[by[f]["rot_0"]] for f in fams])
    return fams, parent, mirror, rot


def signed_volume(x):
    centered = x - x[:, :1, :]
    return np.linalg.det(np.stack([centered[:, 1], centered[:, 2], centered[:, 3]], axis=1))


def make_conformer(parent, noise, rng):
    conf = parent + rng.normal(scale=noise, size=parent.shape).astype("float32")
    conf -= conf.mean(axis=1, keepdims=True)
    bad = np.sign(signed_volume(conf)) != np.sign(signed_volume(parent))
    conf[bad] = parent[bad]
    return conf.astype("float32")


def nce_loss(z_anchor, z_positive, temperature=0.1):
    labels = torch.arange(len(z_anchor), device=z_anchor.device)
    return nn.functional.cross_entropy(z_anchor @ z_positive.T / temperature, labels)


def ssl_loss(z_parent, z_rot, z_conf, z_mirror, margin=0.25, mirror_weight=1.0):
    positives = 0.5 * (nce_loss(z_parent, z_rot) + nce_loss(z_parent, z_conf))
    mirror_cos = (z_parent * z_mirror).sum(dim=-1)
    mirror = torch.relu(mirror_cos + margin).mean()
    return positives + mirror_weight * mirror


def evaluate(model, parent, mirror, rot, conf):
    model.eval()
    with torch.no_grad():
        zp = model(torch.tensor(parent)).cpu().numpy()
        zm = model(torch.tensor(mirror)).cpu().numpy()
        zr = model(torch.tensor(rot)).cpu().numpy()
        zc = model(torch.tensor(conf)).cpu().numpy()
    mirror = np.linalg.norm(zp - zm, axis=1)
    rot = np.linalg.norm(zp - zr, axis=1)
    conf = np.linalg.norm(zp - zc, axis=1)
    return {
        "rotation_consistency_mean_cosine": float(np.mean(np.sum(zp * zr, axis=1))),
        "mirror_distance_mean": float(mirror.mean()),
        "rotation_distance_mean": float(rot.mean()),
        "conformer_distance_mean": float(conf.mean()),
        "mirror_rotation_ratio": float(mirror.mean() / (rot.mean() + 1e-12)),
        "mirror_conformer_ratio": float(mirror.mean() / (conf.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


def axial_eval(model, noise):
    parent, mirror, rot, conf = make_axial(n=1000, noise=noise)
    zp, zm, zr, zc = embed_np(model, parent), embed_np(model, mirror), embed_np(model, rot), embed_np(model, conf)
    mirror_dist = np.linalg.norm(zp - zm, axis=1)
    rot_dist = np.linalg.norm(zp - zr, axis=1)
    conf_dist = np.linalg.norm(zp - zc, axis=1)
    return {
        "noise": noise,
        "mirror_distance_mean": float(mirror_dist.mean()),
        "rotation_distance_mean": float(rot_dist.mean()),
        "conformer_distance_mean": float(conf_dist.mean()),
        "mirror_conformer_ratio": float(mirror_dist.mean() / (conf_dist.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


def train(epochs=100, batch_size=256, max_train_families=4000, conformer_noise=0.035, seed=SEED, mirror_weight=1.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows, coords = load_rows_and_coords()
    train_fams, p_train, m_train, r_train = family_arrays(rows, coords, "train")
    test_fams, p_test, m_test, r_test = family_arrays(rows, coords, "test")
    p_train, m_train, r_train = p_train[:max_train_families], m_train[:max_train_families], r_train[:max_train_families]
    train_fams = train_fams[:max_train_families]
    c_train = make_conformer(p_train, conformer_noise, rng)
    c_test = make_conformer(p_test, conformer_noise, rng)

    model = TinyGCPNetLike(use_pseudoscalar=False, use_handed=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    tensors = [torch.tensor(x) for x in [p_train, m_train, r_train, c_train]]
    p_t, m_t, r_t, c_t = tensors
    history = []

    for epoch in tqdm(range(epochs), desc="central conformer SSL epochs"):
        order = rng.permutation(len(p_train))
        losses = []
        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}", leave=False):
            idx = torch.tensor(order[start:start + batch_size])
            loss = ssl_loss(model(p_t[idx]), model(r_t[idx]), model(c_t[idx]), model(m_t[idx]), mirror_weight=mirror_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **evaluate(model, p_test, m_test, r_test, c_test)})

    metrics = {
        "train_families": len(train_fams),
        "test_families": len(test_fams),
        "seed": seed,
        "epochs": epochs,
        "conformer_noise": conformer_noise,
        "mirror_weight": mirror_weight,
        "use_pseudoscalar": False,
        "use_handed_messages": True,
        "central_checks": evaluate(model, p_test, m_test, r_test, c_test),
        "axial_zero_shot": [axial_eval(model, n) for n in [0.035, 0.08]],
    }
    return model, history, metrics


def write_outputs(model, history, metrics, tag="central_conformer_no_pseudoscalar"):
    OUT.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "metrics": metrics}, OUT / f"checkpoint_final_{tag}.pt")
    (OUT / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (OUT / f"history_{tag}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    plt.figure(figsize=(6.6, 4.0), dpi=160)
    plt.plot([r["epoch"] for r in history], [r["loss"] for r in history], marker="o")
    plt.xlabel("epoch")
    plt.ylabel("SSL loss")
    plt.title("central conformer SSL")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_loss.png")
    plt.close()

    report = f"""# Phase 8 Central Conformer SSL

## Design

This run keeps central chirality only, but changes the SSL positives:

- old: `parent -> rotation`;
- new: `parent -> rotation` and `parent -> same-handed conformer`;
- hard negative: `parent -> mirror`.

The model is `no_pseudoscalar` with signed handed messages, because it was the strongest axial zero-shot checkpoint in Phase 7.

## Central Test

| metric | value |
|---|---:|
| mirror distance | {metrics['central_checks']['mirror_distance_mean']:.6f} |
| rotation distance | {metrics['central_checks']['rotation_distance_mean']:.3e} |
| conformer distance | {metrics['central_checks']['conformer_distance_mean']:.6f} |
| mirror/conformer ratio | {metrics['central_checks']['mirror_conformer_ratio']:.3f} |
| conformer Recall@1 | {metrics['central_checks']['conformer_retrieval_at1']:.3f} |

## Axial Zero-Shot After Central Conformer SSL

| noise | mirror distance | conformer distance | mirror/conformer ratio | conformer Recall@1 |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {r['noise']:.3f} | {r['mirror_distance_mean']:.6f} | {r['conformer_distance_mean']:.6f} | {r['mirror_conformer_ratio']:.3f} | {r['conformer_retrieval_at1']:.3f} |" for r in metrics['axial_zero_shot'])}

![loss]({tag}_loss.png)
"""
    report_path = OUT / f"PHASE8_CENTRAL_CONFORMER_SSL_REPORT_{tag}.md"
    report_path.write_text(report, encoding="utf-8")
    if tag == "central_conformer_no_pseudoscalar":
        (OUT / "PHASE8_CENTRAL_CONFORMER_SSL_REPORT.md").write_text(report, encoding="utf-8")
    print(report_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-train-families", type=int, default=4000)
    parser.add_argument("--conformer-noise", type=float, default=0.035)
    parser.add_argument("--mirror-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tag", default="central_conformer_no_pseudoscalar")
    args = parser.parse_args()
    model, history, metrics = train(
        args.epochs,
        args.batch_size,
        args.max_train_families,
        args.conformer_noise,
        args.seed,
        args.mirror_weight,
    )
    write_outputs(model, history, metrics, args.tag)


if __name__ == "__main__":
    main()
