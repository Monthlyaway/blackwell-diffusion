# 每个候选 200 次生成时，覆盖更多提示还是重复推理？

在 SANA 公开 NVFP4 模型的三种输出头上，每个候选使用 200 次生成。选参时，把 200 次生成分到 100 个提示、每个提示重复两次，在 32 个固定子集中的 20 个选到留出 FID 最低的原始输出头。将同一预算分到 200 个不同提示时，12 个子集选到原始输出头。三个候选都在同一组独立的 400 个提示上实测过，留出 FID400 为 stock **104.7048**、static **105.1836**、moment **105.6689**。[历史实测结果](historical.json) · [原始独立确认](../../sana/public_velocity_fd_fid_v1/confirmation.json)

| 选参规则 | 选 stock | 选 static | 选 moment | 所选模型的平均留出 FID400 | 相对实测最优的平均差距 |
|---|---:|---:|---:|---:|---:|
| 200 个不同提示 | 12 | 1 | 19 | 105.2922 | +0.5874 |
| 100 个提示，各重复两次 | 20 | 2 | 10 | 105.0360 | +0.3312 |

按同一个子集逐对比较，重复生成在 11 个子集上选到更低的留出 FID，在 1 个上选到更高的 FID，另外 20 个子集选择相同。两种规则所选模型的平均留出 FID 相差 **0.2562**。表中均值按 32 次选参对三项已测 FID400 加权。子集有重叠，且独立确认的结局在设计本回顾分析时已经公开。这些计数描述这一组三臂、两轮生成的预算敏感性。[每次选择和逐臂分数](historical.json)

## 如何对齐生成预算

每次对三个候选使用完全相同的提示、初始噪声种子、类别和轮次分配。200 个提示每类 20 个，各从 A、B 两轮取 100 个，合成一组后计算普通 FID。重复规则从这 200 个中取每类 10 个，每轮各计算一次普通 FID100，然后取平均。两种规则的生成预算均为每候选 200 次、三候选合计 600 次。重复提示在两轮使用相同的种子，测量含非确定性的原生推理实现。历史搜索中 `moment` 和 `stock/static` 的物理进程不同，各臂 A、B 轮的提示和种子分配相同。[生成进程收据](historical.json) · [逐类取样及轮次分配](../../../scripts/fid_research/sana_budget_fid_register.py)

选参使用独立的 MJHQ 训练参考库，每类 250 张，共 2,500 张。两种规则共用同一个 Clean-Inception 特征矩阵。生成图使用上游 CUDA 抽取器，训练参考图使用相同权重与源码的 CPU 抽取器。程序校验了特征顺序、图像 SHA-256，以及训练参考、搜索、独立确认各集合间的 ID、规范化提示和 JPEG 内容隔离。普通样本协方差使用各自样本量减一作为分母。100 与 200 个生成样本的 FID 偏差不同，因此表中质量差值来自共同的留出评测。第一次抽样中，预计算的评分与独立中心化 SVD 的最大差值为 1.71×10⁻¹³。这次分析复用上游图片，新增生成成本为零。[训练参考协议](../../fid_protocol/real_fit2500/protocol.json) · [数值实现](../../../scripts/fid_research/sana_budget_fid_math.py)

## 中点阻尼的前瞻复核

在上游开始生成中点搜索图之前，已冻结 `stock/fd/mse` 三个候选、互不重叠的提示折和确定性平局顺序。400 个提示分成两折，每折 200 个，每类 20 个。第 0 折选参、第 1 折评估，再交换方向。评估时对另一折的 200 张匹配参考图逐轮计算普通 FID200 并取均值，两个方向分别记录。两折共享上游的两个生成进程，在提示和参考图层面没有重叠。上游中点阻尼实验仍按其原协议执行自己的完整搜索与确认。[冻结协议、时间及各提示索引](protocol.json) · [冻结评分实现](implementation.json) · [上游中点阻尼协议](../../sana/midpoint_history_image_fid_v1/protocol.json)

在仓库根目录运行以下命令。`historical` 验证历史数值，`midpoint` 在上游 `midpoint_history_image_fid_v1/selection.json` 产生后写入本目录的 `midpoint.json`。两者均在 CPU 上运行。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python -m unittest test_sana_budget_fid_math test_sana_budget_fid_study
.venv/bin/python scripts/fid_research/sana_budget_fid_study.py historical
.venv/bin/python scripts/fid_research/sana_budget_fid_study.py midpoint
```
