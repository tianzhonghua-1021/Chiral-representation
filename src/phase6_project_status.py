from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase6_project_status_outputs"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def yes(value):
    return "PASS" if value else "FAIL"


def main():
    OUT.mkdir(exist_ok=True)
    p1 = load("phase1_outputs/metrics.json")
    p2 = load("phase2_baseline_outputs/baseline_metrics.json")
    p3 = load("phase3_learned_encoder_outputs/learned_encoder_metrics.json")
    p4 = load("phase4_ssl_outputs/minimal_ssl_metrics.json")
    gcp_pseudo = load("gcpnet_like_phase5/outputs/metrics_pseudoscalar.json")
    gcp_no_pseudo = load("gcpnet_like_phase5/outputs/metrics_no_pseudoscalar.json")
    gcp_no_handed = load("gcpnet_like_phase5/outputs/metrics_no_handed.json")

    rows = [
        ("Family leakage", "0 required", p1["family_level_leakage"], p1["family_level_leakage"] == 0),
        ("Distance-only mirror classifier", "chance expected", p1["distance_only_mirror_classification_accuracy"], abs(p1["distance_only_mirror_classification_accuracy"] - 0.5) < 1e-9),
        ("Signed-volume oracle", "near perfect", p1["signed_volume_oracle_accuracy"], p1["signed_volume_oracle_accuracy"] > 0.95),
        ("Rotation consistency", "> 0.99", p1["rotation_consistency_mean_cosine"], p1["rotation_consistency_mean_cosine"] > 0.99),
        ("Phase 2 distance baseline", "chance expected", p2["distance_only"]["test_accuracy"], abs(p2["distance_only"]["test_accuracy"] - 0.5) < 1e-9),
        ("Phase 3 distance MLP", "chance expected", p3["distance_mlp"]["test_accuracy"], abs(p3["distance_mlp"]["test_accuracy"] - 0.5) < 1e-9),
        ("Phase 3 parity encoder", "> 0.95", p3["parity_encoder"]["test_accuracy"], p3["parity_encoder"]["test_accuracy"] > 0.95),
        ("Phase 4 SSL mirror separation", "> 1 ratio", p4["embedding_checks"]["mirror_separation_ratio"], p4["embedding_checks"]["mirror_separation_ratio"] > 1),
        ("GCP-like pseudoscalar mirror separation", "> 1 ratio", gcp_pseudo["checks"]["mirror_separation_ratio"], gcp_pseudo["checks"]["mirror_separation_ratio"] > 1),
        ("GCP-like no-handed mirror separation", "should fail", gcp_no_handed["checks"]["mirror_separation_ratio"], gcp_no_handed["checks"]["mirror_separation_ratio"] == 0),
    ]

    table = "\n".join(
        f"| {name} | {target} | {value:.6g} | {yes(ok)} |"
        if isinstance(value, float)
        else f"| {name} | {target} | {value} | {yes(ok)} |"
        for name, target, value, ok in rows
    )

    report = f"""# Phase 6 Project Status: Central Chirality Gate

## Current Position

The central-chirality MVP has reached a coherent checkpoint. The project now has controlled evidence for all core claims needed before adding axial/planar/helical generators:

1. mirror pairs have identical distance structure;
2. distance-only models stay at chance;
3. signed/oriented geometry separates enantiomers;
4. learned encoders can be rotation-stable and mirror-sensitive;
5. removing all signed handed geometry destroys mirror separation.

## Gate Table

| Check | Target | Observed | Status |
|---|---:|---:|---:|
{table}

## Main Evidence

### Distance Is Not Enough

Phase 1 and Phase 2 both show distance-only mirror classification at `0.5`. This is the expected negative control: parent and mirror structures share pairwise distances, so a distance-only representation should not identify handedness.

### Signed Geometry Is Sufficient

The signed-volume oracle reaches `{p1['signed_volume_oracle_accuracy']:.3f}` accuracy. This confirms that the synthetic central task is not impossible; it only requires reflection-sensitive information.

### Learned Encoders Can Preserve The Right Symmetry

The Phase 4 SSL encoder reaches rotation consistency `{p4['embedding_checks']['rotation_consistency_mean_cosine']:.6f}` and mirror separation ratio `{p4['embedding_checks']['mirror_separation_ratio']:.3g}`.

The GCPNet-like model with pseudoscalar/signed geometry reaches:

- final loss: `{gcp_pseudo['loss_final']:.4f}`;
- mirror distance: `{gcp_pseudo['checks']['mirror_distance_mean']:.4f}`;
- rotation distance: `{gcp_pseudo['checks']['same_rotation_distance_mean']:.3e}`;
- mirror/rotation ratio: `{gcp_pseudo['checks']['mirror_separation_ratio']:.3g}`.

### Strict Ablation Result

The strict `no_handed` ablation has mirror distance `{gcp_no_handed['checks']['mirror_distance_mean']:.1f}` and mirror/rotation ratio `{gcp_no_handed['checks']['mirror_separation_ratio']:.1f}`. This is the strongest current evidence: without signed handed geometry, parent and mirror collapse to the same representation.

![Strict ablation metrics](../gcpnet_like_phase5/outputs/plots/final_metric_bars.png)

![Pair distance histograms](../gcpnet_like_phase5/outputs/plots/pair_distance_histograms.png)

## Decision

Central chirality is stable enough to proceed to the next project stage.

Proceed with a small axial-chirality generator only. Do not implement planar/helical yet.

## Next Step

Phase 7 should be a minimal axial generator and zero-shot evaluation:

1. generate abstract axial mirror pairs;
2. verify distance equality and signed axial oracle;
3. freeze the central-trained GCPNet-like encoder;
4. evaluate mirror separation without retraining;
5. compare `pseudoscalar`, `no_pseudoscalar`, and `no_handed` checkpoints.

Stop condition for Phase 7: if axial generation cannot pass distance-equality and family-leakage checks, do not run model evaluation.

## Files To Inspect

- `gcpnet_like_phase5/outputs/ABLATION_REPORT.md`
- `gcpnet_like_phase5/outputs/plots/final_metric_bars.png`
- `gcpnet_like_phase5/outputs/plots/pair_distance_histograms.png`
- `phase4_ssl_outputs/PHASE4_MINIMAL_SSL_REPORT.md`
"""
    (OUT / "PHASE6_CENTRAL_CHIRALITY_STATUS.md").write_text(report, encoding="utf-8")
    print(OUT / "PHASE6_CENTRAL_CHIRALITY_STATUS.md")


if __name__ == "__main__":
    main()
