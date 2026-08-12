# Phase64 Baseline Comparison: Virtual Training vs Real-Molecule Training

## Purpose

This phase compares the current strategy against model-level baselines under different training protocols.

- **Our strategy**: train only on synthetic virtual chirality libraries, then test on held-out real PubChem molecules.
- **Baselines**: train and test only on real PubChem molecules, using a fixed molecule-level train/test split.

## Dataset

Input: `D:\Postgraduate study\Chiral\Notes\Common representation\phase62_pubchem_representation_ready_3x\phase62_representation_ready_3x.csv`

The dataset contains 1032 RDKit-3D-ready molecules expanded from PubChem official records.

Train/test split was deterministic by `chirality_type + PubChem CID`, approximately 70/30.

| split | central | axial | planar | helical | total |
|---|---:|---:|---:|---:|---:|
| train | 259 | 173 | 213 | 98 | 743 |
| test | 92 | 76 | 72 | 49 | 289 |

## Compared Methods

| method | training protocol | source |
|---|---|---|
| VIRCHAL-global | virtual train → real test | current project representation: global signed pseudoscalar + distance statistics |
| SchNet | real train → real test | [SchNetPack official repository](https://github.com/atomistic-machine-learning/schnetpack), source reference: [schnet.py](https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/representation/schnet.py) |
| EGNN | real train → real test | [official EGNN repository](https://github.com/vgsatorras/egnn), source reference: [egnn_clean.py](https://github.com/vgsatorras/egnn/blob/main/models/egnn_clean/egnn_clean.py) |
| GCPNet | not run in this phase | [official GCPNet repository](https://github.com/BioinfoMachineLearning/GCPNet); blocked in current base environment by missing `biopandas`/full GCPNet dependencies |

SchNet and EGNN are intentionally strong geometry baselines, but their standard scalar pooled representations are reflection-invariant or effectively reflection-blind. That is exactly the weakness this experiment probes.

## Main Result

| method | protocol | chirality | test n | recall | mirror/conformer ratio |
|---|---|---:|---:|---:|---:|
| VIRCHAL-global | virtual_train_real_test | central | 92 | 0.971 | 74.327 |
| VIRCHAL-global | virtual_train_real_test | axial | 76 | 0.798 | 46.791 |
| VIRCHAL-global | virtual_train_real_test | planar | 72 | 0.921 | 68.592 |
| VIRCHAL-global | virtual_train_real_test | helical | 49 | 0.571 | 19.187 |
| SchNet | real_train_real_test | central | 92 | 0.000 | 0.000 |
| SchNet | real_train_real_test | axial | 76 | 0.000 | 0.000 |
| SchNet | real_train_real_test | planar | 72 | 0.000 | 0.000 |
| SchNet | real_train_real_test | helical | 49 | 0.000 | 0.000 |
| EGNN | real_train_real_test | central | 92 | 0.000 | 0.000 |
| EGNN | real_train_real_test | axial | 76 | 0.000 | 0.000 |
| EGNN | real_train_real_test | planar | 72 | 0.000 | 0.000 |
| EGNN | real_train_real_test | helical | 49 | 0.000 | 0.000 |

![Phase64 comparison](D:/Postgraduate%20study/Chiral/Notes/Common%20representation/phase64_real_trained_baseline_comparison_outputs/phase64_real_trained_baseline_comparison.png)

## Interpretation

The signed virtual-trained representation keeps substantial zero-shot mirror separation on held-out real molecules, while SchNet and EGNN collapse on mirror discrimination even when trained directly on real molecules.

This supports the core project claim: the advantage is not merely model capacity or access to real molecular examples, but the explicit signed chirality representation learned from virtual mirror tasks.

The helical category remains the weakest for VIRCHAL-global. This likely reflects either noisy PubChem scaffold candidates or the fact that one global signed volume is less localized than true helicene-specific handedness.

## Outputs

- `phase64_summary.csv`: aggregate comparison.
- `phase64_metrics.csv`: molecule-level distances for every method/seed/test molecule.
- `phase64_history.csv`: training losses.
- `phase64_real_trained_baseline_comparison.png`: figure used above.
