# I1–I7 实验证据索引

2026-12-06。范围是附件末尾的**图像 DiT 原生 NVFP4** 七项，原始假设见 [chat_prose.md 的 Idea 1–7](chat_prose.md)，不是早期 VLA 七项。本文用已冻结的 screen32、已完成的 search128 和实现文件建立索引；13 组独立 test5000 尚未全部完成。更完整的推理见 [研究精读](research_reading.md)与[研究解释复核](RESEARCH_SYNTHESIS_REFRESH.md)。

研究判断的终点是**真实生成质量与实际成本**。层 MSE 是提案/选参代理；配对 BF16 的 LPIPS/PSNR 是参考保真度；FID、ImageReward、CLIP 是不同的生成评价维度。任何一项都不能直接代替另一项。下文 IR 指 ImageReward；未标明 128 的图像质量分数及探索计时来自冻结 screen32，不能与 128 数字横向作差。

## 入口与覆盖

| 模型 | 冻结 32 图：配置、逐图指标与计时 | 已完成 128 图：选择、指纹与配对区间 | 已冻结独立 5000 计划 |
| --- | --- | --- | --- |
| PixArt-Σ，20 步 | [报告](../results/pixart/selection/screen32_report/report.md)；[原始归档](../results/pixart/selection/screen32_metadata) | [confirm128.json](../results/pixart/selection/confirm128.json)；[易读表](../results/pixart/selection/confirmation_report.md) | [5 组](../results/pixart/test5000/frozen_plan.json) |
| SANA-1.6B，20 步 | [报告](../results/sana/selection/screen32_report/report.md)；[原始归档](../results/sana/selection/screen32_metadata) | [confirm128.json](../results/sana/selection/confirm128.json)；[易读表](../results/sana/selection/confirmation_report.md) | [4 组](../results/sana/test5000/frozen_plan.json) |
| FLUX.1-schnell 12B，4 步 | [报告](../results/flux/selection/screen32_report/report.md)；[原始归档](../results/flux/selection/screen32_metadata) | [confirm128.json](../results/flux/selection/confirm128.json)；[易读表](../results/flux/selection/confirmation_report.md) | [4 组](../results/flux/test5000/frozen_plan.json) |

| 方向 | PixArt 实际图像覆盖 | SANA 实际图像覆盖 | FLUX 12B 实际图像覆盖 | 本轮独立 5000 所检验的候选 |
| --- | --- | --- | --- | --- |
| I1 误差感知低秩 | 三种全网加权目标；模块组合；FF 组合进入 128 | combined，32→128 | combined，全部 304 融合组，32→128 | PixArt 的 I1 FF 组合（I7 赢家） |
| I2 残差权重补偿 | 连续/混合/离散/模块限定；部分进入 128 | 未做该方向图像实验 | 未做该方向图像实验 | PixArt 全层离散版 |
| I3 scale 搜索 | 4/6、weight/output MSE、混合目标、global phase；output 进入 128 | output，32→128 | output，全部 304 融合组，32→128 | SANA、FLUX 的 output 版 |
| I4 activation outer scale | tensor/token/group4/16/64/textKV；group4 进入 128 | 未做该方向图像实验 | 未做该方向图像实验 | 无 |
| I5 通道分组 | 幅值/时序/主方向排序；joint swap 与修正版 | 未做该方向图像实验 | 未做该方向图像实验 | 无 |
| I6 空间平衡舍入 | 真实 2×2 tile，原生 GEMM 消费修改后的编码 | 未做该方向图像实验 | 未做该方向图像实验 | 无 |
| I7 图像指标选择 | 42 个量化候选→top8＋控制→128 | 4 个量化候选＋BF16，128 | 4 个量化候选＋BF16，128 | 三模型冻结赢家和强控制，共 13 组 |

“七项均实现并实际尝试”不表示“三模型各跑过七项”。现有跨模型迁移证据集中于静态 I1/I3 和 I7；I2/I4/I5/I6 的正负结果不能直接推广到 SANA/FLUX。

## I1：量化误差感知低秩

- **假设与实现。** 高精度低秩分支应保护易受 activation 量化误差影响的方向。`weighted_lowrank` 对迭代残差使用 weight / activation / error / trace-normalized combined 二阶矩；大于 2048 的输入维使用 256 通道块协方差近似。实际是生成新低秩方向，不是重排原始奇异向量。[实现与迭代 SVD](../src/blackwell_quant/calibration.py)、[校准入口](../scripts/calibrate_layers.py)。
- **真实迭代。** PixArt 全网 activation/error/combined 的 IR 为 1.01136/0.97766/0.98171，均低于 SVD32 1.06351；于是按层代理提案限定到 FF 输出。`i7_combined_ff` 替换 27/28 个 FF-output 层，32 图 1.06163；再加 self-attention output 的 51 层组合为 1.01814。[FF 组合来源](../artifacts/calibration/pixart/i7_combined_ff/composition.json)、[更广输出组合来源](../artifacts/calibration/pixart/i7_combined_outputs/composition.json)、[构造代码](../scripts/compose_states.py)。
- **128 与迁移。** PixArt FF 组合为 0.96393，成为 I7 赢家，对 SVD 差 +0.01579，95% 描述性配对区间 [−0.02893,+0.06528]；SANA combined 为 1.15234；FLUX combined 为 0.94969，均非赢家。FLUX 层 MSE 有 205/304 组改善、中位 ratio 0.98298，不能据此解释为生成收益。[FLUX 层统计](../results/flux_fused_layer_summary.json)、[融合安装](../src/blackwell_quant/flux_fused.py)；图像来源见上表确认记录。
- **执行与待证问题。** 与同秩 SVD 使用相同原生低秩结构，没有新增在线分支；校准矩阵和实际 BF16 打包仍有数值差异。test5000 将检验 FF 组合是否改善生成与成本前沿。尚无 error-aware rank8 等质于 rank32 的证据；当前逻辑 rank8 会填充为物理 rank16。

## I2：让 residual weight 抵消 activation 误差

- **假设与实现。** 固定低秩与 smoothing，优化 `Xq W*.T ≈ X R.T`，允许 activation/weight 误差相互补偿。已跑 ridge 连续解后再量化；大维度用保留完整输出残差的 block coordinate descent。[回归实现](../src/blackwell_quant/calibration.py)。
- **失败推动的迭代。** 原始 `i2_ridge` IR −0.89169。四层 probe 中，block10 self-/cross-attention output 的连续验证 MSE/SVD 已达 14.7875/26.8364，再量化后为 15.2073/27.0325；失效在连续拟合阶段已出现。block0 Q 则从连续验证 ratio 0.4588 变为再量化 0.8613，说明离散编码也会侵蚀收益。[诊断原始数值](../results/audit_ridge_probe.json)。混合帧内/跨调用样本、ridge/blend 网格、最差验证视图与 SVD 回退，将 IR 恢复到 1.06214。[混合回归脚本](../scripts/refine_ridge_mixed.py)。
- **合法码与模块迭代。** 固定 scales/低秩，枚举 15 个 signed E2M1 编码，以完整残差作坐标优化；全层 ridge={1,3,10,30,100}、一遍 sweep，277/280 层替换，选后 worst-view ratio 中位 0.85548。两视图共享 heldout prompts，不能当两套独立验证集。[算法](../src/blackwell_quant/discrete_residual.py)、[运行入口](../scripts/refine_residual_codes.py)、[层汇总](../results/i2_discrete_full_layer_summary.json)。全层/FF-only/textKV-only 的 32 图 IR 为 1.05734/1.07014/1.00791；FF-only 的小样本领先到 128 消失（0.94396，SVD 0.94814）。[模块构造](../scripts/compose_modules.py)、[过程记录](I2_DISCRETE_RESULT.md)。
- **正信号与边界。** 全层离散版 128 IR 0.94969，对 SVD 区间跨零；new96 的 LPIPS 差 −0.01854 [−0.03129,−0.00630]、PSNR 差 +0.32809 [0.03518,0.62311]，是配对 BF16 保真度信号。由此在测试生成前加入额外最终控制。[逐子集统计](../results/pixart/selection/i2_fidelity128.json)、[预声明](../results/pixart/selection/additional_i2_control_policy.json)。导出后仍使用同一原生推理结构；test5000 需要检验保真度能否保持，以及 FID/偏好是否同时改善。尚无 SANA/FLUX 迁移证据。

## I3：搜索可表示的 E4M3 block scale

- **假设与实现。** `max/6` 不一定最小化真实输出误差。已实现 max、4/6、五点 weight-MSE、实际 Xq output-MSE；候选 multiplier 为 (2/3,0.8,1,1.25,1.5)，先舍入到合法 E4M3 再编 E2M1。output 版坐标更新保留跨 block 完整当前残差；不是全部 E4M3 组合的全局最优。[search_block_scales](../src/blackwell_quant/calibration.py)。
- **真实迭代。** PixArt 4/6、weight、output IR 为 1.02629/1.01957/1.06603；output 对 SVD 的区间跨零。混合校准与双视图选择下，actual-Xq/reference-X 训练目标分别为 0.97188/1.00614，未改善原版；reference-X 版运行时仍量化 activation。[混合目标实现](../scripts/refine_scale_mixed.py)。冻结 SVD/smoothing 后的 weight-global multiplier 1.125/1.25/1.5/1.75 均未超 SVD，最好 1.04178。[phase 实现](../scripts/refine_global_phase.py)。这些是 weight scale 相位试验，不是 I4。
- **跨模型。** full128 的 PixArt output 为 0.95613；SANA 为 1.17992（赢家），对 SVD +0.03201 [0.00135,0.06569]，但 new96 区间跨零，对 naive 的 full128 区间也跨零；FLUX 为 0.98026，对自定义 SVD −0.00914 [−0.04693,+0.02921]。FLUX 251/304 组层 MSE 改善、中位 ratio 0.92171，仍未选中 I3。[SANA 强控制](../results/sana/selection/strong_control128.json)、[FLUX 层统计](../results/flux_fused_layer_summary.json)。
- **执行与待证问题。** scales 离线导出，原生推理无新增算子；这不等于已经“免费提升质量”。test5000 保留 SANA/FLUX 的 I3，分别与 SVD、naive/官方控制及 BF16 比较。FLUX 官方 per-output-channel scale 与自定义 tensor-global 不同，算法对照必须看自定义 SVD。

## I4：activation token/group outer scale

- **假设与实现。** token 幅值差异可能损害共享 outer scale 下的 E4M3 表示。已试 tensor/token/相邻 raster group4/16/64，再试仅 textKV 的 token 版；tensor/group 保留完整图像调用边界，不将任意抽样行当邻居。[上下文策略](I4_CONTEXT_POLICY.md)、[量化参考](../src/blackwell_quant/quantizer.py)、[原生缩放与输出复原](../src/blackwell_quant/native.py)。归档名 `i4_group` 对应 group16。
- **诊断与结果。** 九个真实层均未发现 unit-outer raw-scale overflow；文本 K 的 4.77%–5.53% scale 归零可消除，但 fixed-SVD 输出 MSE ratio 约 0.98976–1.00325。[真实层诊断](../results/outer_scale_real_layer_diagnostic.json)。32 图最好 group4 IR 1.05729，仍低于 SVD；128 为 0.93150，SVD 0.94814。textKV-only 为 1.01147，未形成质量信号。
- **执行与缺口。** 已跑显式 online 归一化＋原生 GEMM＋输出复原；不是仅 Q/DQ，也不是融合 outer-scale kernel。group4 探索中位耗时 3.3646 秒，SVD 1.4845 秒；textKV-only 降至 1.5410 秒但质量未改善。此基线 `outer=unit`，不能把现象解释成“大 token 争抢 tensor-global 动态范围”。未进入最终 5000，未做 SANA/FLUX，当前无证据支持优先投入融合。

## I5：通道分组与 joint-output 交换

- **假设与实现。** 将更适合共享 16 元素 scale 的 channel 放在一起。magnitude=RMS 排序；temporal=峰值 salience 所在 timestep 分桶后按幅值排序；correlation=标准化 activation 的主方向投影排序（六次 power iteration）。后两者分别不是完整时间轨迹聚类和 outlier 事件共现建模。[排序实现](../src/blackwell_quant/quantizer.py)。
- **真实迭代。** 在 magnitude 父状态上做有限 joint-output swap，固定 weight outer scale，只用 calibration 选择。[局部搜索](../src/blackwell_quant/permutation.py)、[导出](../scripts/refine_permutation.py)。旧 `i5_joint_output` 的回退重算了父量化器；最终修正为保存状态精确回退的 `i5_joint_exact_v2`，其中 207/280 层精确保留父状态。[修复说明](REFINEMENT_REVIEW.md)、[最终 v2 核验](../results/i5_exact_v2_verification.json)。[中间版本核验](../results/i5_exact_fallback_verification.json)记录 151 次回退，保留作历史证据，不对应最终 v2 图像实验。
- **结果与成本。** magnitude/temporal/correlation IR 为 0.97830/1.02897/1.03564；修正版 joint 为 1.00668，都未超 SVD。correlation 层 MSE 中位 ratio 0.99635（153/280 改善）只支持有限局部信号。[层统计](../results/pixart_online_layer_summary.json)、[修正版图像指标](../results/pixart/selection/screen32_metadata/i5_joint_exact_v2/metrics.json)。真实原生 GEMM 外有在线排列，探索约 1.85 秒，joint 1.8283 秒；未融合、未进入 test5000、未跨模型，不能将这些负结果推广到尚未实现的 outlier 共现分组。

## I6：二维空间平衡舍入

- **假设与实现。** 局部同向舍入误差可能比独立误差更影响生成。仅已知 image-only stream 使用真实 2×2 tile，固定 scales，协调相邻合法编码以优化 `sum(e²)+4×4×mean(e)²`（strength=4、tile 含 4 元素）；text/mixed 回到原生 baseline。[舍入实现](../src/blackwell_quant/quantizer.py)。
- **执行证据。** 从 CUDA quantizer 实际 codes/scales 出发，保留原低秩 intermediate，解包、协调、重打包后由 `gemm_w4a4_fp4` 消费。[原生实现](../src/blackwell_quant/native.py)、[数值检查](../results/native_layers_i6.json)、[集成记录](NATIVE_I6_INTEGRATION.md)。因此实际图像实验并非 BF16 GEMM 模拟；它也没有 fused rounding kernel。
- **结果与缺口。** IR 1.03357；层 MSE ratio 中位 1.11585、10/280 改善；探索中位 34.0861 秒。[真实指标](../results/pixart/selection/screen32_metadata/i6_spatial/metrics.json)、[层统计](../results/pixart_online_layer_summary.json)。MSE 上升不违背均值误差目标，但当前图像和成本均未显示优势。高成本包含 PyTorch CUDA 解包/坐标舍入/重打包，不能归因于 FP4 GEMM 本身。未测误差频谱、tile/strength 网格、跨模型和独立5000；尚未验证“扩散特别敏感于低频量化误差”。I4 token/group＋I6 目标单位不一致被显式拒绝，不能算作已跑组合。

## I7：用真实生成指标选择配置

- **假设与实际选择器。** 有限配置集按固定 prompt/seed 的 mean ImageReward 排序，仅精确同分用 CLIP、再用路径；没有连续 reward 优化、PickScore/HPSv2 或 scheduler 搜索。[选择器](../scripts/select_candidates.py)、[冻结 PixArt 42 候选选择](../results/pixart/selection/screen32.json)、[最终冻结入口](../scripts/freeze_confirmed_campaign.py)。`i7_static_mse_mix` / `i7_mixed_best` / `i7_combined_ff` 的构造依据是层代理，直到实际生成并按 IR 排名才进入 I7。
- **局部代理的反例。** `i7_mixed_best` 相对全层离散 I2 只在 block2 self-attention out 有一个有效选择差异：worst-view ratio 0.91510→0.91382，32 图 IR 却低 0.04606。原生层诊断仍显示局部优势，没有找到足以解释全部差异的巨大 native/proxy 失配。[组合来源](../artifacts/calibration/pixart/i7_mixed_best/composition.json)、[I2 冻结指标](../results/pixart/selection/screen32_metadata/i2_discrete_mixed/metrics.json)、[mixed 冻结指标](../results/pixart/selection/screen32_metadata/i7_mixed_best/metrics.json)、[原生目标诊断](../results/native_objective_diagnostic.json)。这支持“局部代理不保证图像收益”，不识别具体传播机制。
- **真实选择结果。** PixArt 选择 I1 FF 组合，SANA 选择 I3，FLUX 12B 选择自定义 SVD 本身。完整 128 包含筛选用的32；new96 是描述性外推子集，full128 仍用于选择，区间未校正适应性搜索/多重比较。最终独立结论必须等待冻结后的 5000；区间跨零不等于等效性证明。
- **最终问题。** 共 13×5000 张，全部 batch1：PixArt BF16/SVD/FF组合/GPTQ/I2；SANA BF16/SVD/I3/naive；FLUX BF16/自定义SVD/官方native v2/自定义I3。应报告每个冻结配置的五指标与独立延迟/显存，接受赢家可能仍是基线，不用最终质量反向改本轮选择。

## 成本口径、复现边界与交付缺口

原生共同路径见 [native.py](../src/blackwell_quant/native.py)：低精度 residual GEMM 加未量化输入的低秩支路；真实 runtime 是已安装 Nunchaku 1.0.2+torch2.7，`vendor/nunchaku` 参考源码不能覆盖该安装。Q/DQ/float32 层代理只提供校准与诊断，量化图像指标来自实际原生运行。现有[离线成本片段](../results/offline_cost_segments.json)遗漏模型加载、采集、部分序列化及失败尝试，且共享缓存依赖队列顺序，不能当完整校准 wall-clock 或公平方法速度比。

[SANA 独立 benchmark](../results/sana/benchmark_frozen.json)已经完成，warmup3＋repeats10：BF16/SVD/I3/naive 中位秒/图为 1.15003/0.84990/0.85188/0.84877，Torch peak allocated GiB 为 5.30101/3.26724/3.26718/3.23239。它包括缓存 embedding 读取/传输、去噪、VAE、PIL，不含文本编码、加载和 PNG 保存；allocated/reserved 不等于整卡占用。其余模型成本及完整最终质量由现有冻结队列继续完成，不能把当前搜索分数和此 benchmark 拼成已证明的独立质量—延迟前沿。

SANA `naive` 开启 full39 smoothing，数学上无低秩补偿（逻辑 rank0），但当前[原生实现](../src/blackwell_quant/native.py)仍执行补零至物理 rank16 的低秩支路；该测速不是已优化的原生 rank0 成本。主图以 `Smoothed NVFP4 (logical r0)` 标注此控制。

本索引核对了所读三份主文档的本地 Markdown 链接，未发现缺失目标；但复现交付仍有两类边界：

1. `artifacts/calibration/.../composition.json` 等依据存在于当前工作区；链接可读不代表独立克隆仓库即可复现全部大文件。最终归档应保留这些来源/权重指纹与环境信息。
2. 索引初次核对时未被 Git 跟踪的四份小型证据已补入版本归档：`i2_discrete_full_layer_summary.json`、`i5_exact_fallback_verification.json`、`native_objective_diagnostic.json`、`flux_fused_numeric_svd_r32.json`。其中 I5 文件是中间版本；最终图像实验对应已跟踪的 `i5_exact_v2_verification.json`。归档只保存既有结果，没有重新运行校准或改变候选。

本轮最实质的未完成项仍是全部独立 test5000 评分、对应主图的实际查看与最终研究解释；I4/I5/I6 更广变体、I2 跨模型及机制实验是现有证据的边界，不应被写成已做或已排除。
