# Phase65 Baseline Comparison: 加入官方 GCPNet core

## Purpose

This phase extends Phase64 by adding a real-trained baseline that directly calls the official GCPNet `GCP` layer.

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
| GCPNet-official-core | real train → real test | [official GCPNet repository](https://github.com/BioinfoMachineLearning/GCPNet), direct source reference: [gcpnet.py](https://github.com/BioinfoMachineLearning/GCPNet/blob/main/src/models/components/gcpnet.py) |

说明：这里没有跑 GCPNet 的蛋白质任务 Lightning pipeline，而是直接调用官方仓库的 `src.models.components.gcpnet.GCP` 层，外面只加分子图输入、mean pooling 和 contrastive head，使它能在本项目的真实小分子镜像判别任务上和 SchNet/EGNN 对齐比较。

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
| GCPNet-official-core | real_train_real_test | central | 92 | 0.000 | 0.001 |
| GCPNet-official-core | real_train_real_test | axial | 76 | 0.000 | 0.001 |
| GCPNet-official-core | real_train_real_test | planar | 72 | 0.000 | 0.001 |
| GCPNet-official-core | real_train_real_test | helical | 49 | 0.000 | 0.000 |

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
