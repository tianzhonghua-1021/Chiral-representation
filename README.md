# Chiral Representation

This repository contains the current experimental snapshot for virtual-library-trained chirality representation and real-molecule benchmark testing.

## Current Main Result

The current strategy is:

**synthetic virtual chirality training -> real PubChem molecule testing**

The latest large real-molecule test uses 1032 PubChem-derived, RDKit-3D-ready molecules across four chirality families:

| chirality | real test-set size before split |
|---|---:|
| central | 351 |
| axial | 249 |
| planar | 285 |
| helical | 147 |

The latest baseline comparison is in:

`outputs/phase64_real_trained_baseline_comparison_outputs/PHASE64_BASELINE_COMPARISON_REPORT_ZH.md`

Key result on held-out real test molecules:

| method | training protocol | central | axial | planar | helical |
|---|---|---:|---:|---:|---:|
| VIRCHAL-global | virtual train -> real test | 0.971 | 0.798 | 0.921 | 0.571 |
| SchNet | real train -> real test | 0.000 | 0.000 | 0.000 | 0.000 |
| EGNN | real train -> real test | 0.000 | 0.000 | 0.000 | 0.000 |

## Repository Layout

- `src/`: phase scripts used to build datasets, run QC, run virtual-to-real testing, and compare baselines.
- `outputs/`: generated CSV/JSON/PNG/Markdown outputs from phase55 to phase64.
- `external_baselines/`: minimal vendored adapters for published model baselines.

## Important Reports

- `outputs/phase64_real_trained_baseline_comparison_outputs/PHASE64_BASELINE_COMPARISON_REPORT_ZH.md`
- `outputs/phase64_real_trained_baseline_comparison_outputs/phase64_real_trained_baseline_comparison.png`
- `outputs/phase63_large_real_zero_shot_outputs/phase61_summary.csv`
- `outputs/phase62_pubchem_representation_ready_3x/phase62_summary.json`

## Baseline Sources

- SchNet / SchNetPack: https://github.com/atomistic-machine-learning/schnetpack
- EGNN: https://github.com/vgsatorras/egnn
- GCPNet: https://github.com/BioinfoMachineLearning/GCPNet

GCPNet official baseline is not included in the final Phase64 numerical comparison because the current base environment is missing full GCPNet dependencies such as `biopandas`. The repository keeps the explicit note in the Phase64 report.

## Notes

The project currently emphasizes the representation strategy rather than a new model architecture:

- build synthetic virtual chirality tasks;
- learn signed chirality-sensitive representation;
- evaluate zero-shot transfer to real molecules;
- compare against real-trained geometry baselines.

