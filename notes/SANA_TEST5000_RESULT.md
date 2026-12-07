# SANA：独立 5000 图结果

2026-12-06。SANA 四组各 5000 张图片及全部五项指标已完成，正式报告与主图已实际生成并查看。三模型任务仍在继续，本文只解释 SANA，不能替代尚未完成的 FLUX/PixArt 最终评测。

**结论：当前 I3 没有建立相对 SVD 的可靠整体质量优势。** 它的 FID 点估计最低，但搜索集上偏好分数的领先没有在独立测试上保持；CLIP 和相对 BF16 的保真度均下降。三种原生 NVFP4 配置的单图速度约为 BF16 的 1.35 倍，这是本轮较明确的系统收益。

## 完整实测

固定官方 MJHQ5000 清单、1024 分辨率、20 步、batch1、相同 prompt/seed，候选在生成测试图前已冻结。FID 参考真实 MJHQ 图像；LPIPS/PSNR 参考同 prompt/seed 的 BF16 生成图。

| 方法 | FID ↓ | ImageReward ↑ | CLIP ↑ | LPIPS ↓ | PSNR ↑ | 秒/图 | Torch peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 15.93277 | 1.09534 | 29.45521 | 0 | ∞ | 1.15003 | 5.30101 |
| SVD32 | 16.00712 | 1.08279 | 29.47837 | 0.19785 | 18.71360 | 0.84990 | 3.26724 |
| I3 output-scale | 15.88724 | 1.07918 | 29.41057 | 0.21234 | 18.35119 | 0.85188 | 3.26718 |
| Smoothed NVFP4，逻辑 r0 | 16.02942 | 1.08063 | 29.45688 | 0.20118 | 18.67256 | 0.84877 | 3.23239 |

[正式报告](../results/reports/final5000/report.md)、[逐项配对比较](../results/reports/final5000/paired_comparisons.csv)、[主图](../results/reports/final5000/quality_latency_summary.png)、[冻结计划](../results/sana/test5000/frozen_plan.json)、[独立测速](../results/sana/benchmark_frozen.json)。正式报告之后会累加其他模型，SANA 的四组证据保持独立。

## I3 的搜索收益是否保持

I3−SVD 的 ImageReward 均值差为 **−0.003610**，配对 bootstrap95% 区间 **[−0.010613,+0.003152]**；对 smoothed r0 为 −0.001447 [−0.009715,+0.006898]。这不支持偏好收益，也不是两者等效的证明。搜索 full128 中相对 SVD 的 +0.032009 并未保持到独立测试；当时 new96 和 naive 对照的区间本来就跨零，不能把 full128 的探索区间当作可复现发现。

I3−SVD 的 CLIP 差为 **−0.067807 [−0.109192,−0.028250]**。配对 BF16 的 LPIPS 差为 **+0.014492 [+0.012706,+0.016314]**，PSNR 差为 **−0.362416 [−0.410883,−0.314255]**，均朝较差方向变化。这里的 LPIPS/PSNR 说明参考保真度，不单独定义生成质量。

I3 的 FID 比 SVD 低约 0.11987，比 BF16 低约 0.04552。这是当前固定样本上的点估计；本轮没有 FID 不确定性区间或重复种子实验，不能把小差值解释成已确定的分布质量提升。FID、CLIP 和偏好分数的方向不同，正是需要同时保留这些指标的原因。

三种 NVFP4 的 ImageReward 相对 BF16 均下降：SVD −0.012550 [−0.019285,−0.005776]，I3 −0.016160 [−0.023416,−0.008834]，smoothed r0 −0.014713 [−0.022026,−0.007441]。上述均为单项、未做多重比较校正的配对区间；不能表述为所有质量指标都显著下降。

## 十类题材的描述性检查

完成整体评测后，按 MJHQ 已有十个类别查看 I3−SVD 的逐图差值，全部 5000 张均纳入，未据此重新选择配置。[类别图与数值](../results/reports/sana_test5000_categories/categories.png)、[完整 CSV](../results/reports/sana_test5000_categories/categories.csv)、[可复查记录](../results/reports/sana_test5000_categories/categories.json)。各类别的加权贡献精确还原总体差值。

ImageReward 的类别均值有三类上升、七类下降，抵消后总体为 −0.003610。LPIPS 增大、PSNR 降低的方向则覆盖全部十类，说明相对 BF16 的平均保真度下降并非只集中于一个类别。logo 类的 ImageReward 上升而 CLIP 下降，指标分歧也出现在类别内部。

这些是事后描述性均值，没有类别级显著性检验，不能据方向宣称每类都有可靠效应或特定机制。没有计算类别 FID；整体 FID 也不能分解为类别 FID 的加权均值。

## 成本与机制边界

单图独立测量采用 warmup3＋repeats10，三组 NVFP4 相对 BF16 加速约 **1.350–1.355×**，Torch peak allocated 下降约 **38.4%–39.0%**。计时包含缓存文本 embedding 读取/传输、去噪、VAE、PIL 转换，不含文本编码、模型加载或 PNG 保存；allocated 不是整卡峰值显存。三种 NVFP4 的毫秒级差异及重叠的十次测速范围不足以建立彼此的速度优劣。

`naive` 是经过 full39 smoothing 的逻辑 r0 配置。200 个量化层均使用物理 rank16 的全零支路；数学上没有低秩补偿，但内核仍有这条支路的执行成本。因此这些耗时不代表优化后的 native rank0。不同秩还对应各自的 smoothing 选择，不能把 naive/SVD 的结果解释成只开关低秩分支的一因素机制实验。

当前结果支持“局部输出误差目标不保证生成指标提升”。它没有识别误差传播、特定 timestep 或特定 channel 的因果机制，也不排除更广校准分布或其他 scale 目标有效。当前测试集继续保持只报告用途，不用它改选本轮配置。

## 图片与核验

主代理实际查看了[正式固定 first6 图](../results/reports/final5000/sana/fixed_first6.png)和正式主图。六个 prompt 在评分前已固定：可见主要语义保留，同时有构图/局部细节变化；naive 草本杯口出现附加物，SVD 太空船更接近正面，城市例 I3 顶部黑带明显，其他版本也有边缘黑带。未见这六例整体噪声或全黑/全白崩溃。六例不能代表全部 5000 张或单独决定排序。

`report_final.py` 已在真实四组结果上成功运行：核对冻结计划、评分精度和源代码指纹、全部 5000 样本指标，并对实际图片内容重新计算 SHA256 与评分记录比对。CUDA 评分采用已验证的 IEEE FP32，matmul/cuDNN TF32 均关闭。BF16 的 PSNR 为合法的无限值，不参与有限差值区间。原始指标文件 SHA256：

| 方法 | metrics.json SHA256 |
| --- | --- |
| BF16 | `e2a184c35ba0b15c65a6e20dc1099cafd10c961619d137645f6074324b202748` |
| SVD32 | `56c66237a7c2b2aeb22e5a33e0aeefbae309d1f3a5869f17ecc22fb1ec82e2de` |
| I3 | `979fc327804bbe88fec930eacb51fdc95918bd18cc4b841bf77daca58a586daf` |
| smoothed r0 | `d6ad040f40e3e0e4a86e971c9e852e7bf4c8e5025db8f3a02e0b4a2adafd1cf1` |
