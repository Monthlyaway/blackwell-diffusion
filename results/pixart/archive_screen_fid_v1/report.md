# 在旧 PixArt-Σ 的 42 套量化配置中直接按图像 FID 选参

原筛选用 ImageReward 评价每套配置在同一批 32 个提示词和种子上生成的图像。本次按 SHA-256 找回全部 1,376 张原图，其中包含 BF16 对照的 32 张。使用 CPU Clean-FID InceptionV3 提取 33 套配置的特征，其余配置复用已验证的同图特征。两种选择规则使用相同的原图与候选集合，新增生成图数为零。按归档的原生打包与激活量化设置检查全部 861 对配置，每对至少有一处物理差异。[逐对核验](physical_identity.json) 此次选参方案登记时，原 ImageReward 排名和已扩展配置的历史 FID128 均已公开。

原始 SVD32 的逐图中位延迟为 1.4845 秒。按预先固定的 1.05 倍上限 1.5587 秒，有 31 套原生量化配置入选。延迟取每套配置首张预热后的 31 次原始生成，模型之间的计时会话分开。搜索面板有 9 个 MJHQ 类别，未抽到车辆。验证面板有全部 10 类。FID32 最优配置在原 ImageReward 的 42 套配置中排第 29。

| 速度约束内的选择 | 配置 | 搜索 FID32 ↓ | ImageReward32 ↑ | 秒/图 | 另 96 张 FID ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| SVD32 基线 | `svd_iter_r32` | 237.9678 | 1.0635 | 1.4845 | 188.1172 |
| 直接最小化 FID32 | `i3_reference_mixed_selected` | 232.5438 | 1.0061 | 1.4906 | 历史 96 图缺失 |
| 最大化 ImageReward32 | `i2_discrete_ff_out` | 239.0956 | 1.0701 | 1.4955 | 187.5874 |
| 全 BF16 对照 | `bf16` | 236.9952 | 1.0286 | 1.9980 | 188.7413 |

在速度约束内，FID 从低到高与 ImageReward 从高到低的 Spearman 相关为 +0.342，两份前八名重合 2/8。在全部 42 套配置中两种规则分别选择 `i3_reference_mixed_selected` 和 `i2_discrete_ff_out`。

## 保留的 96 条提示词

历史流程只给 ImageReward 晋级者及指定对照追加了生成。速度约束内有 8 套量化配置保留了这 96 张图。限定在这个集合中，两种规则先在 32 张上各自选择，再在另外 96 张上实测。`i2_discrete_probe_v1` 的 FID96 为 **187.3425**，`i2_discrete_ff_out` 为 **187.5874**。FID 选择减 ImageReward 选择为 **-0.2449**，配对八组删除的近似 95% 区间为 **[-6.5536, +6.0638]**。96 图比较受历史晋级条件影响。缺失的配置在表中留空。

按配置先比较同一批、相同 N 的 FID。FID32 与 FID96 各用匹配的真实参考图，两个绝对数值受样本量偏差影响。删除组按类别再按 ID 排序后轮流分到八组，每组 12 条。

[所有配置与两批 FID](scores.csv) · [两种选参规则与排名](selection.json) · [96 图配对检验](evaluation.json) · [原图及特征哈希](extraction.json) · [冻结协议](protocol.json)

![PixArt 原始配置的 FID 与推理延迟](fid_latency.png)

从仓库根目录执行以下命令可用随仓库提供的特征与原始 ImageReward 回执复算两批结果。

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/fid_research/pixart_archive_screen.py score
```
