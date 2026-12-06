# 校准覆盖：下一轮需要隔离的数据变量

2026-12-06。这是既有校准产物的CPU结构审计，没有新校准、没有评估损失或生成图像，也未修改runtime/冻结配置。[复现脚本](../scripts/audit_calibration_coverage.py)、[实际记录](../results/calibration_coverage_provenance.json)。

**三个代表性层的保存状态显示：部分SVD控制的训练token来自四个prompt/step组合，而PixArt I2混合版同时改变了覆盖范围和样本行数。** 这使“覆盖是否贡献收益”成为必须独立控制的问题；它不证明覆盖造成任何现有正负结果，也不使现有同部署配置间的方案比较无效。

## 已核对的路径与结果

[ActivationCapture](../src/blackwell_quant/runtime.py:206)每次调用保存少量均匀位置行到`x`，并在预算内保存少数完整调用帧到`spatial_x`。[prepare_data](../scripts/calibrate_layers.py:133)若有完整空间数据，会优先使用它，以便各方法和I6共享真实空间来源。[I2 mixed_views](../scripts/refine_residual_codes.py:32)再把原2048帧内样本与2048跨调用样本拼接。

本次实际读取三层捕获metadata、tensor形状、baseline和I2保存的训练index；捕获记录绑定的runtime SHA-256与当前源码完全相同（`ec6b8b00…c753f92`）。在单一恒定输入形状及prompt-major调用顺序下重建行来源；不读取大型activation的数值内容。20步×8prompt均记录160次调用，原始`x`每次取13行，共2080行。

| 已读层/保存状态 | 训练行数 | 不同prompt/step组合 | 解释 |
| --- | ---: | ---: | --- |
| PixArt block0 self-attention Q，SVD | 2048 | 4 | 完整帧来自全局调用0/53/106/159，即prompt槽0/2/5/7的step槽0/13/6/19，非四prompt的完整轨迹 |
| 同层，I2 mixed | 4096 | 160 | 保留原帧内样本，再加入跨调用样本；覆盖全部8prompt×20step，但原四个step仍因帧内部分而被较高加权 |
| PixArt block0 cross-attention K，SVD | 2048 | 160 | 无空间帧来源，从跨调用`x`中抽样 |
| 同层，I2 mixed | 4096 | 160 | 两部分来自同一2080行池；按调用/branch/token位置去重后仅2079个位置，重复2017行，不能称4096独立样本 |
| SANA block0 self-attention Q，SVD | 2048 | 4 | 保存8个1024-token branch帧，对应同样四个prompt/step组合 |

PixArt Q的I2 mixed按位置去重为4093个位置（重复3行）。这些位置也不是4093个独立统计观测：同prompt、同轨迹和同层token有相关性。text K跨step的输入值还可能重复，本审计没有做数值或语义去重，因此“2079位置”不能解释为2079个不同activation向量。

表中的step是0基调用序号，**不是实际scheduler timestep/sigma值**；branch0/1只是batch轴位置，本审计没有把它们直接标成conditional/unconditional。完整输出保留每prompt/step/branch计数和来源哈希。仅抽查上述三层，不能称已核对全网；未审计FLUX融合组的采样覆盖。

## 对研究控制的影响

当前SVD与原始I1/I3等共享初始采样，是有意保持初始方案比较一致；后续I2 mixed为解决局部拟合失败扩大了样本来源。这是原型迭代的真实组成，最终方案可以整体比较，但不能将全部差异只归因于“实际Xq补偿目标”。I2已有mixed/回退实验也不能独自排除这一混杂。

阶段0完成后，先按论文K/V保护范围建立控制，再固定smoothing、低秩、合法scale与总token/prompt预算：

1. 在同一新校准prompt池比较原帧内采样与有明确prompt/step/branch标签的跨调用采样，暂不同时改优化目标；图像层和文本层分别登记真实重复情况。
2. 同一覆盖下比较SVD/GPTQ与I2，进一步区分未量化X重构和实际Xq补偿。固定smoothing/低秩时，weight-only SVD作为固定锚点；GPTQ与I2在对应覆盖上再校准，不把未改变的SVD重复计算成新方法。对两种目标使用相同训练/选择token及独立prompt验证；保持高精度保护范围和原生执行路径一致。
3. 若同覆盖控制已获得类似收益，应把贡献归到校准分布或报告交互；若I2仍有稳定增量，再用独立生成结果及必要机制诊断支持目标设计。

优先利用明确标签的少量覆盖控制，不做时间权重×prompt数×rank的全网格。已有token数不能替代独立prompt数，局部MSE不能替代最终质量。此项提供了论文地图C/O两个slot在本项目里的具体可检验边界，不是提前宣告新方法有效。
