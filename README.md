# Blackwell NVFP4 图像 DiT 实验

在 RTX 5090 上测试附件末尾的七个方向：误差感知低秩、量化误差回归补偿、E4M3 block scale 搜索、激活 outer scale、通道分组、二维平衡舍入、ImageReward 配置搜索。研究依据和证据边界见 `notes/research_reading.md` 与 `notes/RESEARCH_PLAN.md`。

**研究进行中：三模型均已完成 search128 确认，13组最终配置已冻结。SANA四组独立MJHQ5000评测及正式报告已完成，FLUX/PixArt仍在执行。**

2026-12-06 [论文研究地图](notes/PAPER_RESEARCH_MAP.md)已完成：清点154份PDF、定向精读34篇，按pipeline定位I1–I7并核查主图比较条件。当前完整冻结测试结束后，将结合文献发现和全部实测结果继续迭代，形成有充分证据支持的论文贡献。13组评测是阶段里程碑；完整范围与下一轮优先级见[目标延续记录](notes/GOAL_CONTINUATION.md)。另已核实[自定义控制与论文K/V保护范围的差别](notes/BASELINE_SCOPE_PAPER_ALIGNMENT.md)，将在新一轮补齐对应控制。

追加查新：[GPTAQ](notes/GPTAQ_FOLLOWUP.md)与[Qronos](notes/QRONOS_FOLLOWUP.md)是I2非对称重构目标的直接近邻。下一轮需同格式/预算控制，区分校准覆盖、目标、求解器与真实student输入；两篇的指标取舍和离线成本也已纳入地图。追加阅读不回填原库统计，当前冻结实验不变。

SANA 独立测试没有建立 I3 相对 SVD 的可靠整体优势：FID 点估计从16.00712降到15.88724，但 ImageReward 差为−0.00361，配对95%区间[−0.01061,+0.00315]；CLIP及相对BF16的LPIPS/PSNR朝较差方向变化。三种原生NVFP4配置均约加速1.35倍，Torch峰值分配显存下降约38%–39%。详细结果、成本范围和实际图片检查见[SANA独立5000解释](notes/SANA_TEST5000_RESULT.md)及[正式报告与主图](results/reports/final5000/report.md)。下表仍是用于选择的128图结果，不能替代独立测试。

| 模型 | 128图I7选择 | ImageReward | SVD对照 | 最佳新方法相对SVD的差异及未校正95%区间 |
| --- | --- | ---: | ---: | --- |
| PixArt | FF-output误差感知低秩组合 | 0.96393 | 0.94814 | +0.01579 [−0.02893,+0.06528] |
| SANA | I3输出误差scale搜索 | 1.17992 | 1.14791 | +0.03201 [+0.00135,+0.06569] |
| FLUX12B | 自定义SVD本身 | 0.98939 | 0.98939 | I3为0.98026；差异−0.00914 [−0.04693,+0.02921] |

SANA的I3相对无低秩量化1.17405没有明确优势，新增96张单独对SVD的区间也跨零；不能把完整128的探索区间当作独立发现。FLUX未选中新方法，最终仍保留I3作独立比较。确认报告：[PixArt](results/pixart/selection/confirmation_report.md)、[SANA](results/sana/selection/confirmation_report.md)、[FLUX](results/flux/selection/confirmation_report.md)。

全层离散I2的128图ImageReward为0.94969；新增96图对BF16的LPIPS由SVD的0.30624降至0.28770，显示参考保真度信号，但偏好分数差异不确定。因此在测试图生成前，将其额外纳入PixArt最终评测，与BF16、SVD、GPTQ、I7赢家一起独立检验FID和保真度；不改变I7选择规则。依据见[配对证据](results/pixart/selection/i2_fidelity128.json)和[预先声明](results/pixart/selection/additional_i2_control_policy.json)。

模型为 PixArt-Σ、SANA-1.6B、FLUX.1-schnell 12B；**下表和后续探索段落均为初始32个相同搜索提示词/种子、1024分辨率的实测**，不是最终独立测试结果。证据见[PixArt冻结32图报告](results/pixart/selection/screen32_report/report.md)和[FLUX冻结32图报告](results/flux/selection/screen32_report/report.md)。

| 实验 | ImageReward | 中位耗时（秒） | 峰值分配显存（GiB） |
| --- | ---: | ---: | ---: |
| PixArt BF16 | 1.0286 | 1.998 | 3.72 |
| PixArt 原生 SVD rank32 | 1.0635 | 1.484 | 2.98 |
| PixArt SVD + GPTQ | 1.0381 | 1.481 | 2.98 |
| PixArt I3 输出误差 scale 搜索 | 1.0660 | 约 1.49 | 约 2.98 |
| FLUX 12B BF16 | 1.0661 | 1.878 | 24.70 |
| FLUX 官方原生 NVFP4 V2 | 1.0905 | 0.754 | 9.16 |

搜索集上 SVD/官方 NVFP4 与 BF16 的 ImageReward 差异置信区间都包含零，不能据此宣称质量更好。I1 三种全网加权分解暂未超过 SVD；I2 默认回归严重退化（ImageReward −0.8917），混合校准与验证回退将其恢复到 1.0621，固定合法 FP4 码的离散优化得到 1.0573。后者多数层的验证 MSE 降低，但图像质量未明确改善。仅替换 FF 输出层在32图上得到1.0701，128图上为0.94396，未超过同样128图的SVD。I4 最佳分组版本为 1.0573，约 3.36 秒；I5 时序/相关性分组为 1.0290/1.0356，约 1.85 秒；修正后的联合分组为 1.0067。I6 二维舍入为 1.0336，约 34.1 秒，没有质量或成本优势。

FLUX 12B 的全部304个融合组已校准并通过原生数值检查。自定义 SVD、I1、I3 的 ImageReward 分别为1.0704、1.0735、1.0714，差异区间均跨零。官方 FLUX checkpoint 使用 per-output-channel scale，自定义方法使用全局 weight scale，算法收益需对比自定义 SVD 控制组。SANA 的 BF16、无低秩原生量化、SVD32、I1、I3 分别为1.3723、1.3487、1.2997、1.2739、1.3745；I3 相对无低秩版本的差异区间仍跨零。详见[SANA冻结32图报告](results/sana/selection/screen32_report/report.md)。这些均是探索32结果，未使用最终5000测试分数。

真实质量与成本必须以对应生成目录的配置、样本清单、逐样本结果为依据；原生内核或数值一致性检查本身不能替代最终生成质量。

## 运行

Python 在 `.venv/bin/python`；外网下载代理为 `http://127.0.0.1:7897`。Python 依赖通过用户提供的内网索引安装，不走该代理。所有下载固定版本且校验 SHA256；模型和数据位于 `artifacts/`，上游仓库位于 `vendor/`。

```bash
export PYTHONPATH=src:vendor/deepcompressor
.venv/bin/python scripts/campaign.py prepare-pixart
.venv/bin/python scripts/research_queue.py baseline
.venv/bin/python scripts/research_queue.py weighted
.venv/bin/python scripts/research_queue.py scales
.venv/bin/python scripts/research_queue.py online
.venv/bin/python scripts/research_queue.py ranks
```

首轮以独立的 8 个校准 prompt、8 个层验证 prompt 和 32 个搜索 prompt 在 1024 分辨率探索（该1024 checkpoint直接512采样出现结构性伪影，见 `notes/PIXART_RESOLUTION_DIAGNOSIS.md`）。所有候选用相同文本 embedding、种子、步数、分辨率和原生执行后端。后续扩展搜索集、组合候选，冻结选择后推进至官方 MJHQ 5000 协议。

```bash
.venv/bin/python scripts/score_runs.py --manifest artifacts/data/search.json \
  --limit 32 --reference results/pixart/search1024/bf16 \
  --runs results/pixart/search1024/svd_iter_r32 results/pixart/search1024/i1_error
```

`select_candidates.py` 在 search 集上实施 I7；禁止把最终 test5000 放入选择。`plot_campaign.py` 从真实计时和评分绘图，Q/DQ 与原生路径分开。PSNR/LPIPS 对比相同种子的 BF16 生成结果；FID 使用真实 MJHQ 图像。计时包含缓存 embedding 加载/传输、去噪、VAE 和 PIL，不包含文本编码、模型加载和 PNG 写盘。

## 实现与复现

- `src/blackwell_quant/calibration.py`、`scripts/calibrate_layers.py`：full39 smoothing 搜索、最多100步迭代 SVD、full-Hessian GPTQ 与 I1–I6。
- `src/blackwell_quant/native.py`：真实 Nunchaku CUDA FP4 路径；不存在 BF16 GEMM 替代的静默回退。
- `src/blackwell_quant/flux_fused.py`：按官方304个融合组安装候选，共享相同低秩预算。
- `src/blackwell_quant/runtime.py`：真实 diffusers 生成、跨步激活采集和缓存来源校验。
- `src/blackwell_quant/artifacts.py`：无损 FP4 artifact 存储，加载恢复原 float32 数值。
- `notes/evaluation.md`：数据拆分、真实指标、选择和绘图协议。

默认校准采用真实硬件的激活编码约定。高于2048输入维的加权协方差默认使用256块近似，随机 SVD、迭代与所有候选得分均记录。rank8 在当前内核中填充为实际 rank16；I4/I5/I6 的在线变换计入延迟。当前 I6 原生实现开销较大，只能视作待验证的质量候选。


校准性能优化保持数值目标不变：独立 weight block 并行，output-scale 搜索仍保留顺序坐标更新的跨组残差；真实空间 tile/原始 raster group 保持完整；同层共享与激活无关的 provisional SVD，有限大小激活只上传一次。CPU 与真实层 CUDA 对照的权重、scale、低秩因子和指标逐值一致，证据见 `results/context_selection_cuda.json` 与 `results/smoothing_provisional_reuse_real_cuda.json`。这些离线提速不能计入在线推理加速。

实际批处理探索已经完成 PixArt BF16/原生 SVD 的 batch 2、4、8：BF16 所有32张图逐像素一致，但每张约1.96秒，收益很小；原生每张约1.40–1.42秒，所有图像发生变化。batch2 的 ImageReward 为1.0472，差异尚未建立统计结论。PixArt 确认和最终评测保留 batch1，详见 `results/pixart/batching/decision.json`。批处理吞吐与独立单图延迟明确区分。

CUDA 指标评分使用关闭 matmul/cuDNN TF32 的 FP32 路径，已在现有搜索图上与 CPU 对照：LPIPS 最大差约5.96e−8，ImageReward 约6.79e−6，Inception 特征相对误差6.13e−5；原容差全部通过。默认 cuDNN TF32 未通过相同检查。实际证据见 `results/cuda_metric_validation.json`，该设置仅影响评分，不改动生成协议。
