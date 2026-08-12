# Chiral Representation 当前进度报告

本仓库保存当前阶段的手性 representation 实验快照。核心问题是：

**只用 virtual chirality library 训练 encoder，能否 zero-shot 迁移到真实分子的手性识别？**

当前答案：在中心手性、轴手性、平面手性上表现稳定；螺旋手性仍是主要短板。加入 SchNet、EGNN 和官方 GCPNet core 后，当前结果仍支持 VIRCHAL-global 的 representation 优势。

## 当前实验设计

| 项目 | 内容 |
|---|---|
| 我们的方法 | VIRCHAL-global |
| 训练来源 | synthetic virtual chirality library |
| 测试来源 | PubChem-derived real molecules，RDKit 3D conformer ready |
| 测试手性 | central, axial, planar, helical |
| 对照 baseline | SchNet, EGNN, GCPNet official core |
| baseline 协议 | real train -> real test |
| 指标 | parent-conformer 距离应小于 parent-mirror 距离 |

## 数据集

真实分子测试集来自 PubChem 级真实分子候选，并经过 RDKit 3D embedding 过滤。

| split | central | axial | planar | helical | total |
|---|---:|---:|---:|---:|---:|
| train | 259 | 173 | 213 | 98 | 743 |
| test | 92 | 76 | 72 | 49 | 289 |
| total | 351 | 249 | 285 | 147 | 1032 |

## 最新 Phase65 结果

Phase65 在 Phase64 的 VIRCHAL/SchNet/EGNN 结果基础上，新增了 **GCPNet-official-core** baseline。

GCPNet baseline 不是凭空实现的 GNN，而是直接调用官方仓库的 `GCP` 层：

[BioinfoMachineLearning/GCPNet](https://github.com/BioinfoMachineLearning/GCPNet)  
源码参考：[src/models/components/gcpnet.py](https://github.com/BioinfoMachineLearning/GCPNet/blob/main/src/models/components/gcpnet.py)

运行设置：

| method | training protocol | epochs | seeds |
|---|---|---:|---:|
| VIRCHAL-global | virtual train -> real test | 18 virtual epochs | 3 |
| SchNet | real train -> real test | 10 | 3 |
| EGNN | real train -> real test | 10 | 3 |
| GCPNet-official-core | real train -> real test | 10 | 3 |

## 主结果

Recall 表示：同一个真实分子中，`parent -> conformer` 是否比 `parent -> mirror` 更近。越接近 1 越好。

| method | protocol | central | axial | planar | helical |
|---|---|---:|---:|---:|---:|
| VIRCHAL-global | virtual train -> real test | 0.971 | 0.798 | 0.921 | 0.571 |
| SchNet | real train -> real test | 0.000 | 0.000 | 0.000 | 0.000 |
| EGNN | real train -> real test | 0.000 | 0.000 | 0.000 | 0.000 |
| GCPNet-official-core | real train -> real test | 0.000 | 0.000 | 0.000 | 0.000 |

Mirror/conformer ratio 表示镜像距离除以构象扰动距离。大于 1 说明模型把镜像变化看得比普通构象扰动更远。

| method | central | axial | planar | helical |
|---|---:|---:|---:|---:|
| VIRCHAL-global | 74.327 | 46.791 | 68.592 | 19.187 |
| SchNet | 0.000 | 0.000 | 0.000 | 0.000 |
| EGNN | 0.000 | 0.000 | 0.000 | 0.000 |
| GCPNet-official-core | 0.001 | 0.001 | 0.001 | 0.000 |

![Phase65 baseline comparison](outputs/phase65_gcpnet_real_baseline_comparison_outputs/phase65_gcpnet_real_baseline_comparison.png)

## 当前判断

VIRCHAL-global 的优势不是模型更大，而是训练任务和 representation 直接包含 signed chirality signal。它只在 virtual library 上训练，却能在真实分子上保持明显镜像分离。

SchNet、EGNN 和当前 GCPNet-official-core baseline 即使在真实分子 train/test 协议下，也没有学出 mirror separation。尤其是 GCPNet core：虽然官方 GCP 层具备 geometry-complete local frame 设计，但在当前小分子 mirror contrastive 设置中，mean-pooling 后的 molecule representation 仍接近 reflection-blind。

螺旋手性仍弱于其他三类，可能原因是 PubChem 候选噪声较高，以及当前 VIRCHAL-global 使用的是全局 signed volume，未对 helicene-like handedness 做局部化建模。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/` | phase 脚本，包括最新 `phase65_gcpnet_real_baseline_comparison.py` |
| `outputs/phase65_gcpnet_real_baseline_comparison_outputs/` | 最新 GCPNet baseline 汇总、图表、CSV/JSON |
| `outputs/phase64_real_trained_baseline_comparison_outputs/` | Phase64 VIRCHAL/SchNet/EGNN 对比 |
| `external_baselines/` | SchNet/EGNN 的最小官方参考 adapter |

## 关键文件

- `outputs/phase65_gcpnet_real_baseline_comparison_outputs/PHASE65_GCPNET_BASELINE_COMPARISON_REPORT.md`
- `outputs/phase65_gcpnet_real_baseline_comparison_outputs/phase65_summary.csv`
- `outputs/phase65_gcpnet_real_baseline_comparison_outputs/phase65_metrics.csv`
- `outputs/phase65_gcpnet_real_baseline_comparison_outputs/phase65_gcpnet_real_baseline_comparison.png`
- `src/phase65_gcpnet_real_baseline_comparison.py`

## 复跑说明

GCPNet baseline 使用本机 conda 环境：

```bash
conda activate gcpnet_official
python src/phase65_gcpnet_real_baseline_comparison.py --epochs 10 --seeds 20260812 20260813 20260814
```

如果重新 clone 本仓库，需要把官方 GCPNet 仓库放到：

```text
external_baselines/GCPNet_official_repo
```

当前没有把完整官方 GCPNet 仓库提交进来，因为其中包含较大的 checkpoint 文件；README 和脚本中保留了官方 GitHub 与源码引用。
