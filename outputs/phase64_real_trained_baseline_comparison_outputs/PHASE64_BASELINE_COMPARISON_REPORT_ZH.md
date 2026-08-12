# Phase64 Baseline 对比报告：Virtual 训练策略 vs 真实分子训练 baseline

## 任务目的

本阶段比较两类训练策略：

- **我的方法 VIRCHAL-global**：只使用 synthetic virtual chirality library 训练，然后在真实 PubChem 分子上 zero-shot 测试。
- **baseline 模型**：只使用真实 PubChem 分子做 train/test split，在真实 train split 上训练，在真实 test split 上测试。

这样设计的重点不是证明“同一个模型谁更强”，而是检验：**virtual 构造出的 signed chirality representation，是否比常规真实分子几何模型更能识别镜像手性差异。**

## 数据集

输入文件：

`D:\Postgraduate study\Chiral\Notes\Common representation\phase62_pubchem_representation_ready_3x\phase62_representation_ready_3x.csv`

该数据集来自 PubChem 官方 PUG-REST，并经过 RDKit 解析、3D 构象生成和 signed mirror sanity check。总数为 1032 个 representation-ready 真实分子。

本阶段采用固定 70/30 train/test split，按照 `chirality_type + PubChem CID` 做 deterministic hash split。

| split | central | axial | planar | helical | total |
|---|---:|---:|---:|---:|---:|
| train | 259 | 173 | 213 | 98 | 743 |
| test | 92 | 76 | 72 | 49 | 289 |

## 对比方法

| 方法 | 训练协议 | 来源 |
|---|---|---|
| VIRCHAL-global | virtual train → real test | 当前项目：global signed pseudoscalar + distance statistics |
| SchNet | real train → real test | SchNetPack 官方实现参考：https://github.com/atomistic-machine-learning/schnetpack |
| EGNN | real train → real test | EGNN 官方实现参考：https://github.com/vgsatorras/egnn |
| GCPNet | 本阶段未运行 | 官方仓库：https://github.com/BioinfoMachineLearning/GCPNet；当前 base 环境缺少 `biopandas` 等完整依赖 |

SchNet 和 EGNN 都是已发表的几何深度学习 baseline。这里使用项目内 vendored 的最小官方适配版本，保留其核心几何消息传递逻辑，再接一个 molecule-level pooling/head 来做同样的 mirror-vs-conformer 对比任务。

## 核心结果

指标解释：

- `recall`：parent 到 conformer 的 embedding distance 是否小于 parent 到 mirror 的 distance。越接近 1 越好。
- `mirror/conformer ratio`：mirror distance / conformer distance。大于 1 表示镜像被有效拉远。

| 方法 | 训练协议 | 手性类型 | test n | recall | mirror/conformer ratio |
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

![Phase64 baseline comparison](D:/Postgraduate%20study/Chiral/Notes/Common%20representation/phase64_real_trained_baseline_comparison_outputs/phase64_real_trained_baseline_comparison.png)

## 结论

1. **VIRCHAL-global 在真实 held-out 分子上保持有效。**  
   central、axial、planar 三类表现明确优于 baseline；helical 仍然较弱，但 mirror/conformer ratio 仍大于 1。

2. **SchNet 和 EGNN 即使使用真实分子训练，也无法区分镜像。**  
   它们的标准 scalar pooled representation 对反射镜像基本不敏感，因此 mirror embedding 与 parent embedding 塌缩到相同或近似相同位置。

3. **这支持当前项目的核心论点。**  
   优势不只是模型容量或真实数据训练，而是 virtual mirror task 学到的 signed chirality representation。

4. **下一步最值得推进的是 GCPNet official baseline。**  
   GCPNet 理论上更接近手性几何表达，但需要单独环境补齐依赖，然后在同样的 real train/test split 上跑。若 GCPNet 仍弱于 VIRCHAL，结论会更强；若 GCPNet 接近或超过 VIRCHAL，则可进一步分析 signed channel 与 geometry-complete representation 的互补性。

## 输出文件

- `phase64_summary.csv`：方法 × 手性类型的汇总指标。
- `phase64_metrics.csv`：每个测试分子、每个 seed 的距离明细。
- `phase64_history.csv`：训练 loss。
- `phase64_real_trained_baseline_comparison.png`：报告图。
- `PHASE64_BASELINE_COMPARISON_REPORT_ZH.md`：本报告。
