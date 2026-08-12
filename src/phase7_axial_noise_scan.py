from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
GCP = ROOT / "gcpnet_like_phase5"
OUT = ROOT / "phase7_axial_zero_shot_outputs"
SEED = 20260809
NOISES = [0.01, 0.02, 0.035, 0.05, 0.08]
TAGS = ["pseudoscalar", "no_pseudoscalar", "no_handed"]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GCP))
from phase7_axial_zero_shot import make_axial, embed  # noqa: E402
from train_gcpnet_like_ssl import TinyGCPNetLike  # noqa: E402


def load_model(tag):
    m = json.loads((GCP / "outputs" / f"metrics_{tag}.json").read_text(encoding="utf-8"))
    model = TinyGCPNetLike(use_pseudoscalar=m["use_pseudoscalar"], use_handed=m.get("use_handed_messages", True))
    ckpt = torch.load(GCP / "outputs" / f"checkpoint_final_{tag}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def eval_noise(model, noise):
    parent, mirror, rot, conf = make_axial(n=1000, noise=noise)
    zp, zm, zr, zc = embed(model, parent), embed(model, mirror), embed(model, rot), embed(model, conf)
    mirror = np.linalg.norm(zp - zm, axis=1)
    rot = np.linalg.norm(zp - zr, axis=1)
    conf = np.linalg.norm(zp - zc, axis=1)
    return {
        "noise": noise,
        "mirror_distance_mean": float(mirror.mean()),
        "rotation_distance_mean": float(rot.mean()),
        "conformer_distance_mean": float(conf.mean()),
        "mirror_conformer_ratio": float(mirror.mean() / (conf.mean() + 1e-12)),
        "conformer_retrieval_at1": float(np.mean(np.linalg.norm(zc - zp, axis=1) < np.linalg.norm(zc - zm, axis=1))),
    }


def plot(rows):
    OUT.mkdir(exist_ok=True)
    for metric, name, ylabel in [
        ("conformer_retrieval_at1", "axial_noise_retrieval.png", "conformer Recall@1"),
        ("mirror_conformer_ratio", "axial_noise_margin.png", "mirror/conformer ratio"),
    ]:
        plt.figure(figsize=(7.2, 4.4), dpi=160)
        for tag in TAGS:
            part = [r for r in rows if r["tag"] == tag]
            plt.plot([r["noise"] for r in part], [r[metric] for r in part], marker="o", label=tag)
        plt.xlabel("conformer noise")
        plt.ylabel(ylabel)
        plt.title(metric)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / name)
        plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    models = {tag: load_model(tag) for tag in TAGS}
    rows = []
    for tag, model in tqdm(models.items(), desc="models"):
        for noise in tqdm(NOISES, desc=tag, leave=False):
            row = eval_noise(model, noise)
            row["tag"] = tag
            rows.append(row)

    (OUT / "axial_noise_scan_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (OUT / "axial_noise_scan_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)

    table = "\n".join(
        f"| {r['tag']} | {r['noise']:.3f} | {r['mirror_distance_mean']:.4f} | {r['conformer_distance_mean']:.4f} | {r['mirror_conformer_ratio']:.3f} | {r['conformer_retrieval_at1']:.3f} |"
        for r in rows
    )
    report = f"""# Phase 7 Axial Noise Scan

## Design

Frozen central-chirality GCPNet-like checkpoints are evaluated on the same axial generator while the same-handed conformer perturbation noise is increased.

## Results

| checkpoint | noise | mirror distance | conformer distance | mirror/conformer ratio | conformer Recall@1 |
|---|---:|---:|---:|---:|---:|
{table}

![axial noise retrieval](axial_noise_retrieval.png)

![axial noise margin](axial_noise_margin.png)

## Reading

- A robust zero-shot representation should keep `conformer Recall@1` high as noise increases.
- `mirror/conformer ratio > 1` means the same-handed conformer is closer than the mirror.
- `no_handed` is the negative control and should stay collapsed for mirror separation.
"""
    (OUT / "PHASE7_AXIAL_NOISE_SCAN_REPORT.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE7_AXIAL_NOISE_SCAN_REPORT.md")


if __name__ == "__main__":
    main()
