# 研究解释复核：I1–I7 的实现、迭代与证据边界

本次是 CPU 只读解释复核，仅新增本文。没有运行 GPU、修改代码/候选、重新评分、读取最终测试分数或进行大文件哈希。审阅范围为附件清洗正文末尾、研究阅读笔记、当前源代码、已有层诊断与**冻结的 PixArt screen32**。search128 正在进行，本文不是最终评估。

本次检查时 `results/pixart/selection/screen32_metadata` 与 `screen32_report` 已存在；`results/sana/selection`、`results/flux/selection` 尚不存在。它们由 `confirm_survivors.py` 在进入各模型确认时创建，见[归档代码](../scripts/confirm_survivors.py)。因此本文不从会被扩展的 SANA/FLUX live run 目录重新引用 32 图指标，也不把 README 中的跨模型数字当作本次已核验的冻结结果。根代理可在两模型归档出现后补充相应冻结链接。摘要里“全部模型均已归档”的说法在本次检查时不成立。

## 1. 研究观与当前得到的实际认识

[研究精读](research_reading.md)对用户意图的提炼准确：拆清楚模块，在成熟强基线上做小而可解释的改动，尽早看真实生成质量和实际成本，再决定迭代。当前这轮工作不只是第一次失败便放弃：I2 从连续回归走到数据混合、强正则、验证回退、合法 FP4 码搜索及模块限定；I3 从块 scale 搜索走到目标对照和外层 scale 网格；I5 已修复不精确回退并保留旧结果。这些是真正根据观察作出的迭代。

截至冻结 32 图，尚无新方法被独立测试证明推进质量—延迟前沿。最可靠的研究事实是**选定的层重建目标与图像指标可以分离**：离散 I2 在用于选参的两种验证视图上显著降低层 MSE，整网 ImageReward 却未优于 SVD；只改 FF 输出更接近有希望的信号，但差异区间仍跨零。这里应写“局部代理不保证生成指标提升”，不应写“已证明量化噪声改善生成”“已证明误差沿特定通路放大”等尚未测出的机制。

[旧 RESULT_SYNTHESIS](RESULT_SYNTHESIS.md)已经过时：I2 模块限定、FLUX 迁移、I5 精确回退及四个 phase 均已实际完成，不宜继续写成排队待做。README 较新，但其 search32 链接仍指向 live 报告，应在最终整合时改为冻结证据。

## 2. 共同执行对象与强基线

- 真正部署的计算是 `Xq @ Q.T + (X @ down.T) @ up.T`，低秩分支使用未量化输入；PyTorch 权重为 `[out,in]`。这里的 X 已包含 smoothing/排列等价变换。原生参数及 low-rank 输入仍按 BF16 打包，不能声称等同于 float32 校准代理的逐位运算。[迭代 SVD](../src/blackwell_quant/calibration.py)、[原生执行](../src/blackwell_quant/native.py)均明确这一点。
- SVD 控制不是一次截断 SVD：full39 smoothing 选择使用一次 provisional SVD，随后 rank32 分支最多 100 次交替残差量化/分解，保留完整输出误差最小的状态，出现恶化时 early stop。GPTQ 对照使用 full Hessian、damp 0.01、act-order 和 block128 更新，保持各原始 block 的静态 E4M3 scale。[校准入口](../scripts/calibrate_layers.py)、[GPTQ](../src/blackwell_quant/calibration.py)。
- 默认激活是 `outer=unit`，并按当前 Nunchaku 的实际约定先用未舍入 block scale 编 E2M1、再存 E4M3；权重是 tensor-global FP32 scale、先舍入 E4M3 scale 再编 E2M1。因此这些试验不是“标准 canonical tensor-normalized activation 上所有变体”的无条件结论。[量化参考](../src/blackwell_quant/quantizer.py)、[原生对齐证据](../results/native_alignment.json)。
- Native 路径有真实 CUDA FP4 GEMM，没有默默换成 BF16 dense GEMM。I4/I5/I6 的在线归一化、排列、解包/舍入/重打包均计入实际总延迟。搜索图的计时是探索记录，正式结论仍应使用正在安排的独占 GPU 独立 latency benchmark。
- rank8 在当前 kernel 中填充为物理 rank16。因此不能把逻辑秩 8 当作已经得到对应的原生 rank8 成本收益；r8/r16 的质量均值也没有达到 rank32。未实际做 error-aware rank8 对 rank32 的完整等质证明。
- FLUX 自定义三种配置按全部 304 个融合组导出/验证。官方 checkpoint 的 per-output-channel weight scale 与自定义 tensor-global scale 不同，算法因果比较应以自定义 SVD 为控制。[融合实现](../src/blackwell_quant/flux_fused.py)、[数值验证](../results/flux_fused_numeric_svd_r32.json)、[层结果](../results/flux_fused_layer_summary.json)。

## 3. I1：误差感知低秩

**实际实现。** 对每次迭代中的 `W-Qprevious` 做带输入维二阶矩的随机低秩分解：weight 用单位矩阵；activation 用 `X.T X/N`；error 用 `(Xq-X).T(Xq-X)/N`；combined 用二者 trace-normalized 组合，默认 error 权重 0.5。小维度用完整 Cholesky，输入维超过 2048 时用 256 通道 block-diagonal 协方差近似，随机 SVD 的 oversample=8、niter=4。不是对原始奇异向量排序，也不是 full-network 最优分解。[weighted_lowrank](../src/blackwell_quant/calibration.py)。

**实测与迭代。** PixArt 三种全网版本分别为 activation 1.01136、error 0.97766、combined 0.98171，SVD32 为 1.06351。combined 的 FF-output 提案仅在改善的 27/28 个输出层替换，得到 `i7_combined_ff=1.06163`；增加 self-attention output 后 51 层组合为 1.01814。[冻结表与区间](../results/pixart/selection/screen32_report/report.md)、[FF 组合来源](../artifacts/calibration/pixart/i7_combined_ff/composition.json)。I1 combined 同时做过 SANA、FLUX 迁移。

**解释。** 误差协方差确实能定义可实现、无额外推理分支的候选，但代理只直接保护 activation error 的方向；完整输出还含残差权重量化误差与交互项。块近似、有限样本、随机 SVD、迭代选择都会限制闭式推导的适用性。现有负结果不能判定这些因素中哪个主导，也不能把“低秩未胜出”写成“误差协方差无用”。先保留有图像信号的 FF 限定候选，比继续无界扩大协方差搜索更符合目前证据。

## 4. I2：激活误差补偿，从连续回归到合法码优化

**实际实现。** 固定 low-rank 与 smoothing 后拟合 residual R：`||Xq Wstar.T-X R.T||²/N + lambda||Wstar-R||²`。lambda 以 `mean(Xq²)` 为尺度。维度不大时 Cholesky；大维度为维护完整输出残差的 block coordinate descent，不是假装 full covariance 的对角解。连续权重随后重新量化，收益可能被抹掉。[ridge 实现](../src/blackwell_quant/calibration.py)。

**失败诊断不是只有“再量化”。** 原始 `i2_ridge` 的 IR 为 −0.89169，明显崩溃。实际四层 CPU probe 显示：block10 self-attention out 的连续训练 MSE / SVD 为 0.1515，独立 prompt 的帧内验证却为 **14.7875**；cross-attention out 分别为 0.0123 和 **26.8364**。再量化后的验证为 15.2073、27.0325。故至少这些层的泛化失效在连续解阶段就已存在，不能把图像崩溃完全归因于最后的 FP4 舍入。另一方面 block0 Q 的连续验证 0.4588，再量化变 0.8613，确实展示收益被离散编码部分侵蚀。[完整诊断](../results/audit_ridge_probe.json)。这些层支持机制，仍不足以证明全网崩溃由其中某一层单独造成。

**后续。** 混合完整帧样本和跨调用样本，搜索 ridge/blend，以两种 validation view 的最差相对 MSE 选择并保留 SVD 回退，恢复到 IR 1.06214。[混合回归](../scripts/refine_ridge_mixed.py)。两视图独立于训练 prompts，彼此共享 heldout prompts；文字不能简称“两套相互独立的验证集”。文本层混合池有重复，4096 行也不等于 4096 独立观测。

离散版固定 block/global scales、SVD 和 smoothing，对全部 15 个 signed E2M1 值作精确坐标候选，维护完整输出残差。全层网格 ridge={1,3,10,30,100}、一遍 sweep，277/280 层被替换；用于选参的 worst-view ratio 中位数 0.85548。这是选后的层误差，不是无偏泛化估计。[离散算法](../src/blackwell_quant/discrete_residual.py)、[全层汇总](../results/i2_discrete_full_layer_summary.json)、[probe 记录](I2_DISCRETE_RESULT.md)。无正则文本 KV 训练误差可极低但验证变差，证明离散约束本身不能消除过拟合。

**图像回答。** probe4 层 1.05781、全层 1.05734，均未超过 SVD 的均值。仅替换 28 个 FF-output 层为 **1.07014**，相对 SVD +0.00664，95% 配对区间 **[−0.03539,+0.04766]**；56 个文本 KV 层为 1.00791。这是对模块敏感性的有价值观察，但不能根据这两个均值宣称 FF-output 是已经验证的关键因果通路。[冻结 FF-output 指标](../results/pixart/selection/screen32_metadata/i2_discrete_ff_out/metrics.json)、[模块构造](../scripts/compose_modules.py)。

## 5. I3：真实 E4M3 block scale 与 global phase

**实际实现。** max、max/4 对 max/6 的 weight-MSE 选择、五点 weight-MSE 网格、实际 Xq 的完整 output-MSE 搜索均已做。网格 `(2/3,0.8,1,1.25,1.5)` 每点先舍入为合法 E4M3，再生成 E2M1；global scale 初始固定，溢出饱和 448、下溢可为零。output-MSE 坐标更新保留其他 block 的完整当前 residual，故保留跨 block 相关项；有限网格/一遍迭代不等于遍历全部 E4M3 的全局最优。[search_block_scales](../src/blackwell_quant/calibration.py)。

**图像。** 4/6 1.02629、weight-MSE 1.01957、output-MSE **1.06603**；后者对 SVD +0.00252，区间 [−0.06094,+0.07158]。与 I2 类似做 mixed calibration 和两视图验证选择后，实际 Xq 目标为 0.97188、reference X 目标为 1.00614，都低于原始 I3。两者的选参都用实际 Xq 测输出误差，只有训练搜索目标改变；不应把 reference-X 版误写成最终运行了 BF16 activation。[目标对照实现](../scripts/refine_scale_mixed.py)、[冻结结果](../results/pixart/selection/screen32_report/report.md)。

**有限额外迭代。** 在冻结 SVD/smoothing 上，四个全模型共享 weight-global multiplier 1.125、1.25、1.5、1.75 分别为 1.02155、1.04178、0.99348、1.03692；均未超过 SVD。它们是 weight scale 编码网格的 phase 试验，不是 I4 的 activation token-wise outer scale。[phase 实现](../scripts/refine_global_phase.py)、[冻结 phase 1.25](../results/pixart/selection/screen32_metadata/i3_global_phase_1p25/metrics.json)。

**解释边界。** 修改 scale 没有新增在线算子是可靠的结构事实；“免费提高质量”仍未成立。跨模型的原始层诊断表明 FLUX I3 251/304 组改善、中位 ratio 0.92171；这并不自动决定它在最终图像上优于 SANA/PixArt。不同模型层 MSE 的中位数不具有统一单位、相同敏感性或轨迹意义，不能组成一条可解释的跨模型质量回归曲线。

## 6. I4：激活 outer scale

**实际实现。** 实测 tensor、token、相邻 raster-token group4/16/64。tensor/group 保留真实完整图像 frame/forward-call 边界，只作用于已知 image stream；text/mixed 保留 unit baseline。token 可作用所有目标层。后续仅文本 KV 的 token 版也已跑。没有把任意抽样行伪装成空间邻居。[上下文策略](I4_CONTEXT_POLICY.md)、[outer 参考](../src/blackwell_quant/quantizer.py)、[原生行归一化/输出复原](../src/blackwell_quant/native.py)。当前是显式变换加原生 GEMM，并非声称已有融合 token-outer kernel。

**观测比原假设弱。** 九个固定真实层诊断均未出现 unit raw-scale overflow。三个文本 K 层有 4.77%–5.53% block scale 归零，token outer 可消除，但 fixed-SVD 输出 MSE 比值约 0.98976–1.00325。其余层效果也小，最明显的中间 FF-output 为 0.97497。消除 scale 零值没有转成大幅输出改善，更不能直接转成图像改善。[原始统计](../results/outer_scale_real_layer_diagnostic.json)。

全网 token、tensor、group4 的 IR 分别 1.03137、1.03496、1.05729；group4 中位 3.3646 秒，对照 SVD 1.4845 秒。仅 textKV 1.01147、1.5410 秒，降低开销但未产生质量信号。[冻结报告](../results/pixart/selection/screen32_report/report.md)。现有实现没有质量/成本优势。原假设“一个大 token 压坏其他 token 的 scale”尤其不能直接套到 unit-outer baseline；当前观察包含 E4M3 underflow、相位和 BF16 中间变换等变化，未证明大 token 竞争是主因。

## 7. I5：通道分组

**真实算法名称要写准确。** magnitude 是 RMS 排序；temporal 是按每通道最大 salience 所在 timestep 分桶，再按幅值排序；correlation 是对标准化 activation 做六次 power iteration 后，按主方向投影系数排序。后者没有显式构造 outlier 二值事件/共现矩阵，前者也不是完整时间轨迹聚类。[channel_permutation](../src/blackwell_quant/quantizer.py)。这三种是对相应方向的有限启发式尝试，不是把所有时序/相关分组方案都排除了。

随后 joint-output refinement 在 magnitude 父状态上做有界 swap，以共同量化后的完整输出 residual 为目标，固定 weight outer scale，仅使用 calibration 选择。[joint search](../src/blackwell_quant/permutation.py)、[导出与精确回退](../scripts/refine_permutation.py)。早期版本的“回退”重算父量化器，不严格等于已保存父状态；已保留原结果、修成新 `i5_joint_exact_v2`，不应继续把旧版称为精确回退。差异量级仅少数层约 14.3 ppm MSE，无法解释大幅图像退化。[复核与修复记录](REFINEMENT_REVIEW.md)。

magnitude/temporal/correlation 的 IR 为 0.97830/1.02897/1.03564，耗时约 1.85 秒；修正后的 joint 为 1.00668、1.8283 秒，未超过 SVD。相关版层误差 ratio 中位数 0.99635（153/280 改善），幅值/时序中位数约 1.02，吻合“非常有限、依赖分组法的局部信号”，并不支持排序足以带来生成提升。[层统计](../results/pixart_online_layer_summary.json)、[冻结 joint](../results/pixart/selection/screen32_metadata/i5_joint_exact_v2/metrics.json)。

## 8. I6：真实二维空间平衡舍入

**实际实现。** 已知 image-only stream 上按真实 2×2 tile、每通道在相邻合法 FP4 编码间协调，固定 scales，默认 strength=4，目标是 `sum(e²) + strength * 4 * mean(e)²`。非图像/混合序列走原生 baseline。原生路径从真实 CUDA quantizer 解出的 codes/scales 出发，只替换低精度分支编码，保留原未量化 low-rank intermediate，然后重新打包给 `gemm_w4a4_fp4`。[舍入逻辑](../src/blackwell_quant/quantizer.py)、[原生路径](../src/blackwell_quant/native.py)、[实际数值/执行证据](../results/native_layers_i6.json)。

这是对空间平均误差的单次坐标局部优化，没有实测误差频谱、不同 tile/strength 网格或得出“扩散特别敏感于低频误差”的结论。原生检查证明编码被实际消费，不证明感知质量改善。

实测 IR 1.03357、中位 **34.0861 秒**；层 MSE 中位 ratio 1.11585，只有 10/280 改善。MSE 增加本身并不违反其平均误差目标，但同时缺乏图像收益，现阶段不值得先花大量时间融合。34 秒主要包含 PyTorch CUDA 解包、坐标处理和重新打包，不能表述为 FP4 GEMM 本身速度差，也不能把未实现的融合速度推断成实测加速。[冻结结果](../results/pixart/selection/screen32_metadata/i6_spatial/metrics.json)、[实现记录](NATIVE_I6_INTEGRATION.md)。当前 I4 token/group + I6 因单位不同造成目标不一致而显式拒绝；不能列为已尝试组合。

## 9. I7：真正的图像质量搜索与 MSE 提案分开

实际图像选择器按固定 prompt/seed 的 mean ImageReward 排名，仅精确同分用 CLIPScore，再同分按 run path。PixArt screen32 中有 42 个参与选择的量化配置，BF16 另作参考；保留 top8 + 必需控制组，扩到同一固定 search128 再冻结。选择器核验来源、ID、配置和前后阶段包含关系，最终5000没有进入选择。[选择代码](../scripts/select_candidates.py)、[冻结 screen32](../results/pixart/selection/screen32.json)、[最终控制策略](../scripts/freeze_confirmed_campaign.py)。这是有限候选集上的真实任务指标搜索；没有实现 PickScore/HPSv2、连续 reward 优化或 scheduler 搜索，也无需把附件的可选例子都称作已运行。

`i7_static_mse_mix`、`i7_mixed_best`、`i7_combined_ff` 等文件夹名字虽然含 I7，其构造依据是 heldout 层 MSE，**只是进入 I7 图像搜索的候选**。例如 mixed_best 实际与全层离散 I2 只在 block2 self-attention out 有一个有效选择差异：worst-view proxy 0.91510→0.91382，32 图 reward 却下降 0.04606，描述性配对区间 [−0.08760,−0.00275]。[冻结 mixed 指标](../results/pixart/selection/screen32_metadata/i7_mixed_best/metrics.json)、[冻结 I2 指标](../results/pixart/selection/screen32_metadata/i2_discrete_mixed/metrics.json)。该均值差与区间已由这两份冻结逐样本分数按 ID 配对重算（seed=20261205，10000 次 bootstrap），未读取 live128 分数；具体层选择来自[组合来源](../artifacts/calibration/pixart/i7_mixed_best/composition.json)。原生诊断仍显示这一层实际 native MSE 的大体优势：heldout I3<I2<SVD，allcall I2<I3<SVD；并未发现一个足以直接推翻该观察的巨大 native/proxy 失配。[诊断](../results/native_objective_diagnostic.json)。所以只能说局部 MSE 排名不足以选图像配置，不能确定到底是提示词偶然性、传播敏感性还是其他原因。

search128 包含先前32条，不能称为与 screening 完全独立。新96条的报告有助观察外推，但完整128仍用于选择，所以最终独立证据只能来自冻结后的5000。32图的 bootstrap 未校正42个候选的适应性搜索和多重比较；区间跨零不是等效性证明，不跨零也不是正式方法发现。ImageReward 排名也没有同时优化 latency：最终前沿应报告获选的慢方法真实成本，并保留强基线，即使获胜者就是基线。

## 10. 根代理整合时应优先纠正的表述

1. 只以冻结32来源复述32；待 SANA/FLUX 的归档实际出现再补跨模型表。目前不能写三模型都已归档，也不要从混合32/128的 live 报告摘数字。
2. I1–I6 已有实际探索；尚需完成 I7 search128、冻结、真实5000及统一成本—质量图，不能把“脚本已备好”记作完成。
3. “验证 MSE 降低”应注明验证被用于选参、两视图共享 prompts；“没有显著差异”不要写成“等质”或“完全无效”。
4. I2 的连续拟合泛化问题有实测支持；再量化侵蚀也有实测支持，两者不能只选一个作全网唯一解释。
5. I5 correlation/temporal 的实现是主方向排序/峰值时刻分桶；没有显式检验 outlier 共现分组。I6 的空间敏感性、频谱机制仍是假设。这些未探索变体应诚实列为边界，当前无需阻止已经准备好的独立评测。
6. 暂无依据先投入 I4/I6 内核融合。先完成有信号的静态候选与强对照独立评测；只有最终质量/成本信号成立，再决定是否补更细的机制实验。
