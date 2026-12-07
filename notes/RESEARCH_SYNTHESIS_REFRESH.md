# 研究解释复核：I1–I7 的实现、迭代与证据边界

2026-12-06 更新：三模型 **search128 已完成，最终配置已冻结，独立 test5000 正在执行**。I1–I6 的实际探索和 I7 的选择阶段均已完成；13 组共 65,000 张最终图片及其评测、解释尚未全部完成，本文不是最终质量结论。本次更新只在 CPU 上核对既有搜索结果、冻结计划与 SANA 单图 benchmark，未运行 GPU、修改代码或候选、重新评分、读取部分最终测试分数或进行大文件哈希。

三模型均已有冻结的 `selection/screen32_metadata` 与 `selection/screen32_report`：[PixArt 32 图](../results/pixart/selection/screen32_report/report.md)、[SANA 32 图](../results/sana/selection/screen32_report/report.md)、[FLUX 32 图](../results/flux/selection/screen32_report/report.md)。它们保留扩展到 128 张之前的配置、逐样本分数和报告；32 图结论只引用这些归档，不从混合 32/128 的 live 目录重新摘取。确认结果及最终选择见 [PixArt](../results/pixart/selection/confirm128.json)、[SANA](../results/sana/selection/confirm128.json)、[FLUX](../results/flux/selection/confirm128.json)。下文第 3–8 节保留各方向在 **PixArt screen32 阶段**的探索证据，未注明 128 的图像分数与耗时均属于该历史阶段；第 9–11 节记录更新后的确认、成本与最终评测状态。

## 1. 研究观与当前得到的实际认识

[研究精读](research_reading.md)对用户意图的提炼准确：拆清楚模块，在成熟强基线上做小而可解释的改动，尽早看真实生成质量和实际成本，再决定迭代。当前这轮工作不只是第一次失败便放弃：I2 从连续回归走到数据混合、强正则、验证回退、合法 FP4 码搜索及模块限定；I3 从块 scale 搜索走到目标对照和外层 scale 网格；I5 已修复不精确回退并保留旧结果。这些是真正根据观察作出的迭代。

截至 search128 确认结束，尚无新方法被独立测试证明推进质量—延迟前沿。最可靠的研究事实是**选定的层重建目标与图像指标可以分离**：离散 I2 在用于选参的两种验证视图上降低层 MSE，screen32 的整网 ImageReward 均值却未优于 SVD；仅 FF 输出在 32 图上的微弱领先到 full128 变为落后。全层 I2 在 new96 上出现更接近配对 BF16 的 LPIPS/PSNR 信号，但 ImageReward 差异仍不确定。这分别涉及层代理、参考保真度和生成质量，不能相互替代。这里应写“局部代理不保证生成指标提升”，不应写“已证明量化噪声改善生成”“已证明误差沿特定通路放大”等尚未测出的机制。

[旧 RESULT_SYNTHESIS](RESULT_SYNTHESIS.md)已经过时：I2 模块限定、FLUX 迁移、I5 精确回退及四个 phase 均已实际完成，不宜继续写成排队待做。对外整合时应继续区分冻结 32 图、确认 128 图和独立 5000 图的来源，不能把任何一个阶段的排序写成另一阶段的结果。

## 2. 共同执行对象与强基线

- 真正部署的计算是 `Xq @ Q.T + (X @ down.T) @ up.T`，低秩分支使用未量化输入；PyTorch 权重为 `[out,in]`。这里的 X 已包含 smoothing/排列等价变换。原生参数及 low-rank 输入仍按 BF16 打包，不能声称等同于 float32 校准代理的逐位运算。[迭代 SVD](../src/blackwell_quant/calibration.py)、[原生执行](../src/blackwell_quant/native.py)均明确这一点。
- SVD 控制不是一次截断 SVD：full39 smoothing 选择使用一次 provisional SVD，随后 rank32 分支最多 100 次交替残差量化/分解，保留完整输出误差最小的状态，出现恶化时 early stop。GPTQ 对照使用 full Hessian、damp 0.01、act-order 和 block128 更新，保持各原始 block 的静态 E4M3 scale。[校准入口](../scripts/calibrate_layers.py)、[GPTQ](../src/blackwell_quant/calibration.py)。
- 默认激活是 `outer=unit`，并按当前 Nunchaku 的实际约定先用未舍入 block scale 编 E2M1、再存 E4M3；权重是 tensor-global FP32 scale、先舍入 E4M3 scale 再编 E2M1。因此这些试验不是“标准 canonical tensor-normalized activation 上所有变体”的无条件结论。[量化参考](../src/blackwell_quant/quantizer.py)、[原生对齐证据](../results/native_alignment.json)。
- Native 路径有真实 CUDA FP4 GEMM，没有默默换成 BF16 dense GEMM。I4/I5/I6 的在线归一化、排列、解包/舍入/重打包均计入实际总延迟。搜索图的计时是探索记录；SANA 独占 GPU 单图 latency benchmark 已完成，见第 10 节，FLUX/PixArt 的对应测量由最终队列执行，不能用搜索计时或批吞吐替代。
- rank8 在当前 kernel 中填充为物理 rank16。因此不能把逻辑秩 8 当作已经得到对应的原生 rank8 成本收益；r8/r16 的质量均值也没有达到 rank32。未实际做 error-aware rank8 对 rank32 的完整等质证明。
- FLUX 为真实 12B 模型，自定义三种配置按全部 304 个融合组导出/验证并完成 128 图确认。官方 checkpoint 的 per-output-channel weight scale 与自定义 tensor-global scale 不同，算法因果比较应以自定义 SVD 为控制。[融合实现](../src/blackwell_quant/flux_fused.py)、[数值验证](../results/flux_fused_numeric_svd_r32.json)、[层结果](../results/flux_fused_layer_summary.json)。

## 3. I1：误差感知低秩

**实际实现。** 对每次迭代中的 `W-Qprevious` 做带输入维二阶矩的随机低秩分解：weight 用单位矩阵；activation 用 `X.T X/N`；error 用 `(Xq-X).T(Xq-X)/N`；combined 用二者 trace-normalized 组合，默认 error 权重 0.5。小维度用完整 Cholesky，输入维超过 2048 时用 256 通道 block-diagonal 协方差近似，随机 SVD 的 oversample=8、niter=4。不是对原始奇异向量排序，也不是 full-network 最优分解。[weighted_lowrank](../src/blackwell_quant/calibration.py)。

**实测与迭代。** PixArt 三种全网版本分别为 activation 1.01136、error 0.97766、combined 0.98171，SVD32 为 1.06351。combined 的 FF-output 提案仅在改善的 27/28 个输出层替换，得到 `i7_combined_ff=1.06163`；增加 self-attention output 后 51 层组合为 1.01814。[冻结表与区间](../results/pixart/selection/screen32_report/report.md)、[FF 组合来源](../artifacts/calibration/pixart/i7_combined_ff/composition.json)。I1 combined 同时做过 SANA、FLUX 迁移。

**解释。** 误差协方差确实能定义可实现、无额外推理分支的候选，但代理只直接保护 activation error 的方向；完整输出还含残差权重量化误差与交互项。块近似、有限样本、随机 SVD、迭代选择都会限制闭式推导的适用性。现有负结果不能判定这些因素中哪个主导，也不能把“低秩未胜出”写成“误差协方差无用”。screen32 据此保留了 FF 限定候选；它随后以 full128 IR 0.96393 成为 PixArt I7 赢家，但对 SVD 的差异区间仍跨零。SANA I1 combined 的 full128 IR 为 1.15234，FLUX 为 0.94969，均未成为各模型赢家。完整确认结果见第 9 节。

## 4. I2：激活误差补偿，从连续回归到合法码优化

**实际实现。** 固定 low-rank 与 smoothing 后拟合 residual R：`||Xq Wstar.T-X R.T||²/N + lambda||Wstar-R||²`。lambda 以 `mean(Xq²)` 为尺度。维度不大时 Cholesky；大维度为维护完整输出残差的 block coordinate descent，不是假装 full covariance 的对角解。连续权重随后重新量化，收益可能被抹掉。[ridge 实现](../src/blackwell_quant/calibration.py)。

**失败诊断不是只有“再量化”。** 原始 `i2_ridge` 的 IR 为 −0.89169，明显崩溃。实际四层 CPU probe 显示：block10 self-attention out 的连续训练 MSE / SVD 为 0.1515，独立 prompt 的帧内验证却为 **14.7875**；cross-attention out 分别为 0.0123 和 **26.8364**。再量化后的验证为 15.2073、27.0325。故至少这些层的泛化失效在连续解阶段就已存在，不能把图像崩溃完全归因于最后的 FP4 舍入。另一方面 block0 Q 的连续验证 0.4588，再量化变 0.8613，确实展示收益被离散编码部分侵蚀。[完整诊断](../results/audit_ridge_probe.json)。这些层支持机制，仍不足以证明全网崩溃由其中某一层单独造成。

**后续。** 混合完整帧样本和跨调用样本，搜索 ridge/blend，以两种 validation view 的最差相对 MSE 选择并保留 SVD 回退，恢复到 IR 1.06214。[混合回归](../scripts/refine_ridge_mixed.py)。两视图独立于训练 prompts，彼此共享 heldout prompts；文字不能简称“两套相互独立的验证集”。文本层混合池有重复，4096 行也不等于 4096 独立观测。

离散版固定 block/global scales、SVD 和 smoothing，对全部 15 个 signed E2M1 值作精确坐标候选，维护完整输出残差。全层网格 ridge={1,3,10,30,100}、一遍 sweep，277/280 层被替换；用于选参的 worst-view ratio 中位数 0.85548。这是选后的层误差，不是无偏泛化估计。[离散算法](../src/blackwell_quant/discrete_residual.py)、[全层汇总](../results/i2_discrete_full_layer_summary.json)、[probe 记录](I2_DISCRETE_RESULT.md)。无正则文本 KV 训练误差可极低但验证变差，证明离散约束本身不能消除过拟合。

**图像回答。** probe4 层 1.05781、全层 1.05734，均未超过 SVD 的均值。仅替换 28 个 FF-output 层为 **1.07014**，相对 SVD +0.00664，95% 配对区间 **[−0.03539,+0.04766]**；56 个文本 KV 层为 1.00791。这是对模块敏感性的有价值观察，但不能根据这两个均值宣称 FF-output 是已经验证的关键因果通路。[冻结 FF-output 指标](../results/pixart/selection/screen32_metadata/i2_discrete_ff_out/metrics.json)、[模块构造](../scripts/compose_modules.py)。

**128 图后的更新。** 全层离散 I2 的 full128 IR 0.94969，SVD 0.94814，差异 +0.00155，95% 配对区间 [−0.03892,+0.04182]；FF-output-only 为 0.94396，对 SVD −0.00418，区间 [−0.04659,+0.04331]。连续 mixed ridge 为 0.94024，probe4 为 0.93618。因而不能继续把 32 图的 FF-only 排名作为确认阶段的赢家证据。

全层 I2 的 **new96 LPIPS** 为 0.2877032，SVD 为 0.3062389，差异 **−0.0185357**，95% 区间 **[−0.0312943,−0.00629934]**；PSNR 差异 +0.32809，区间 [0.03518,0.62311]。full128 LPIPS 差异也为负，但 full128 PSNR 区间跨零；new96 与 full128 的 ImageReward/CLIP 差异区间均跨零。这是相对同 prompt/seed BF16 的保真度信号，未证明对真实图像分布的 FID 或生成质量改善。[完整探索统计](../results/pixart/selection/i2_fidelity128.json)保留三个子集及指标方向。依据这一信号，在任何 test5000 图片或评分产生前[预声明额外 I2 比较](../results/pixart/selection/additional_i2_control_policy.json)，将它加入独立最终评测；**I7 的 ImageReward 排序规则与已选赢家未改变**。这些未校正的搜索集区间只说明继续独立检验的理由。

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

实际图像选择器按固定 prompt/seed 的 mean ImageReward 排名，仅精确同分用 CLIPScore，再同分按 run path。PixArt screen32 中有 42 个参与选择的量化配置，BF16 另作参考；保留 top8 + 必需控制组后，已扩到同一固定 search128 并冻结。SANA、FLUX 也已完成相同阶段的确认。选择器核验来源、ID、配置和前后阶段包含关系，最终5000没有进入选择。[选择代码](../scripts/select_candidates.py)、[冻结 PixArt screen32](../results/pixart/selection/screen32.json)、[最终控制策略](../scripts/freeze_confirmed_campaign.py)。这是有限候选集上的真实任务指标搜索；没有实现 PickScore/HPSv2、连续 reward 优化或 scheduler 搜索，也无需把附件的可选例子都称作已运行。

`i7_static_mse_mix`、`i7_mixed_best`、`i7_combined_ff` 等文件夹名字虽然含 I7，其构造依据是 heldout 层 MSE，**只是进入 I7 图像搜索的候选**。例如 mixed_best 实际与全层离散 I2 只在 block2 self-attention out 有一个有效选择差异：worst-view proxy 0.91510→0.91382，32 图 reward 却下降 0.04606，描述性配对区间 [−0.08760,−0.00275]。[冻结 mixed 指标](../results/pixart/selection/screen32_metadata/i7_mixed_best/metrics.json)、[冻结 I2 指标](../results/pixart/selection/screen32_metadata/i2_discrete_mixed/metrics.json)。该均值差与区间已由这两份冻结逐样本分数按 ID 配对重算（seed=20261205，10000 次 bootstrap），未读取 live128 分数；具体层选择来自[组合来源](../artifacts/calibration/pixart/i7_mixed_best/composition.json)。原生诊断仍显示这一层实际 native MSE 的大体优势：heldout I3<I2<SVD，allcall I2<I3<SVD；并未发现一个足以直接推翻该观察的巨大 native/proxy 失配。[诊断](../results/native_objective_diagnostic.json)。所以只能说局部 MSE 排名不足以选图像配置，不能确定到底是提示词偶然性、传播敏感性还是其他原因。

search128 包含先前32条，不能称为与 screening 完全独立。新96条的报告有助观察外推，但完整128仍用于选择，所以最终独立证据只能来自冻结后的5000。32图的 bootstrap 未校正42个候选的适应性搜索和多重比较；区间跨零不是等效性证明，不跨零也不是正式方法发现。ImageReward 排名也没有同时优化 latency：最终前沿应报告获选的慢方法真实成本，并保留强基线，即使获胜者就是基线。

**三模型完整确认。** 下表均为已完成的 search128；new96 是排除前 32 条后的描述性子集。它们仍属搜索数据，不是 test5000。星号为按既定规则冻结的 I7 赢家。数值直接摘自 [PixArt 确认报告](../results/pixart/selection/confirmation_report.md)、[SANA 确认报告](../results/sana/selection/confirmation_report.md)、[FLUX 确认报告](../results/flux/selection/confirmation_report.md)；精确数值、逐配置指纹和配对区间在各模型 `confirm128.json`。

| 模型 | 配置 | Full128 IR | New96 IR |
| --- | --- | ---: | ---: |
| PixArt | BF16 参考 | 0.96487 | 0.94364 |
| PixArt | I7 combined FF ★ | 0.96393 | 0.93136 |
| PixArt | I3 output-MSE | 0.95613 | 0.91950 |
| PixArt | 全层离散 I2 | 0.94969 | 0.91380 |
| PixArt | SVD32 + GPTQ 控制 | 0.94852 | 0.91866 |
| PixArt | SVD32 | 0.94814 | 0.90968 |
| PixArt | I2 FF-output-only | 0.94396 | 0.90190 |
| PixArt | I2 mixed ridge | 0.94024 | 0.89960 |
| PixArt | I2 probe4 | 0.93618 | 0.89563 |
| PixArt | I4 group4 | 0.93150 | 0.88958 |
| SANA | I3 output-MSE ★ | 1.17992 | 1.11507 |
| SANA | BF16 参考 | 1.17704 | 1.11195 |
| SANA | naive，smoothing＋逻辑 rank0 控制 | 1.17405 | 1.11581 |
| SANA | I1 combined | 1.15234 | 1.11183 |
| SANA | SVD32 | 1.14791 | 1.09733 |
| FLUX 12B | 自定义 SVD32 ★ | 0.98939 | 0.96238 |
| FLUX 12B | 自定义 I3 output-MSE | 0.98026 | 0.94988 |
| FLUX 12B | 官方 native v2 控制 | 0.96501 | 0.92319 |
| FLUX 12B | 自定义 I1 combined | 0.94969 | 0.90842 |
| FLUX 12B | BF16 参考 | 0.94433 | 0.90374 |

PixArt 赢家相对 SVD 的 full128 IR 差异 **+0.0157908**，95% 区间 **[−0.0289331,+0.0652826]**，new96 均值差 +0.02168。这个结果支持将 FF 组合送入最终评测，尚未建立优势。

SANA I3 相对 SVD 的 full128 差异 **+0.0320089**，区间 **[0.0013472,0.0656883]**；但 new96 差异 +0.0177381 的区间为 [−0.0160269,+0.0513599]。对更强的无低秩 naive 控制，full128 差异仅 **+0.0058788**，区间 **[−0.0311601,+0.0401254]**，new96 均值还略低于 naive。相对 BF16 的 full128 差异 +0.0028807 也跨零。因此不能仅凭 I3−SVD 的搜索集区间排除零便宣称“已改善生成”或“低秩组合优于无低秩”。[强控制统计](../results/sana/selection/strong_control128.json)保留两子集对 SVD、naive、BF16 的全部配对比较。

FLUX 赢家是自定义 SVD 本身；I3 相对它的 full128 差异 **−0.0091367**，区间 **[−0.0469327,+0.0292144]**，new96 均值差 −0.01250。官方 native v2 的 full128 IR 0.96501、自定义 I1 的 0.94969 也未超过自定义 SVD。应保留这一负结果，不能因为三模型原始层误差普遍降低便选报 I3；也不能以搜索集上高于 BF16 的均值宣称量化具有生成增益。这里的官方控制明确是完成 128 图的 `official_native_v2`，不是早期仅 8 图且无完整指标的 `official_native` 诊断。

## 10. 已测得的 SANA 独立单图成本

[冻结 benchmark](../results/sana/benchmark_frozen.json)已在独占 RTX 5090 上完成：1024 分辨率、20 步、batch1，每配置 warmup 3 次、测量 10 次。计时包含缓存文本 embedding 的磁盘读取与 CUDA 传输、去噪、VAE 和 PIL 转换；不含文本编码、模型加载及 PNG 保存。以下是这 10 次调用的中位数，不是批处理吞吐，也不是全应用从加载模型起的时间。

| SANA 配置 | 中位秒/图 | Torch peak allocated GiB | Torch peak reserved GiB |
| --- | ---: | ---: | ---: |
| BF16 | 1.150027 | 5.30101 | 7.10938 |
| SVD32 | 0.849902 | 3.26724 | 5.01172 |
| I3 output-MSE | 0.851879 | 3.26718 | 5.03516 |
| naive，smoothing＋逻辑 rank0 | 0.848770 | 3.23239 | 4.99219 |

`naive` 使用 full39 smoothing，数学上没有低秩补偿（逻辑 rank0）；当前原生实现仍将全零低秩支路补齐到物理 rank16 并执行。上述测速反映这一实现，不是已优化的原生 rank0 成本。依据见[方法配置](../scripts/calibrate_layers.py)、[原生实现](../src/blackwell_quant/native.py)与[后端说明](native_backend.md)。

三种量化配置在该测量下均约 0.85 秒/图，BF16 为 1.15 秒/图；I3 未显示超出 SVD 的额外速度收益，结构上也没有新增在线算子。毫秒级差异不能由这 10 次样本推成稳定的速度排序。Torch allocated/reserved 不是整卡显存占用，原始文件另保留 `nvidia-smi` 快照。最终质量仍未知，不能把当前延迟与搜索集质量拼成已确立的独立质量—延迟前沿。FLUX/PixArt 的独立 benchmark 和最终图表仍由运行队列继续完成。

## 11. 已冻结的最终评测与尚待完成事项

最终计划均已在测试图片产生前冻结：

| 模型 | 独立 test5000 配置 | 计划 |
| --- | --- | --- |
| SANA | BF16、SVD32、I3、naive，共 4 组 | [冻结计划](../results/sana/test5000/frozen_plan.json) |
| FLUX 12B | BF16、自定义 SVD32、官方 native v2、自定义 I3，共 4 组 | [冻结计划](../results/flux/test5000/frozen_plan.json) |
| PixArt | BF16、SVD32、I7 combined FF、SVD32 + GPTQ、全层离散 I2，共 5 组 | [冻结计划](../results/pixart/test5000/frozen_plan.json) |

每组均为相同独立 5000 条 prompt/seed、batch1，共 65,000 张。计划绑定选择结果、manifest、配置、权重及运行/评分来源；五指标为 ImageReward、CLIPScore、对真实 MJHQ 的 FID，以及对配对 BF16 的 LPIPS/PSNR。最终队列已按 SANA → FLUX → PixArt 开始真实执行，本次更新时处于 SANA 图片生成阶段。尚无可据此声明的全套最终质量结果；不能把冻结计划、生成进度或已备好的报告脚本记作评测完成。最终结果不得反过来改变本轮冻结配置。

后续解释仍须遵守这些边界：

1. 32 图只用冻结归档；128 图使用确认记录；5000 图需等待每组真实完成并通过一致性检查。三模型归档、search128 与最终冻结现已完成，剩余的是完整独立评测、成本—质量图和研究解释。
2. “验证 MSE 降低”应注明验证被用于选参、两视图共享 prompts；“区间跨零”不表示“等质”或“完全无效”；未校正的搜索集区间排除零也不是独立发现。
3. I2 的连续拟合泛化问题和再量化侵蚀都有实测支持，不能只选一个作全网唯一解释。参考保真度信号值得独立检验，但不等于生成质量提高。
4. I5 correlation/temporal 的实现是主方向排序/峰值时刻分桶；没有显式检验 outlier 共现分组。I6 的空间敏感性、频谱机制仍是假设。这些未探索变体应诚实列为边界，当前无需阻止正在执行的独立评测。
5. 暂无依据先投入 I4/I6 内核融合。先完成有信号的静态候选与强对照独立评测；只有最终质量/成本信号成立，再决定是否补更细的机制实验。
