# 实验审查快照（2026-12-06；CPU 只读主实验）

已汇总 PixArt 280 层，`results/audit_layer_snapshot.json` 可复算，脚本 `scripts/analyze_layer_results.py`。I1/I2 当前都是完整 280 层。

| 方法 | 校准 MSE 比率中位数 | 独立激活 MSE 比率中位数 | 独立激活胜出层数 / 280 |
|---|---:|---:|---:|
| I1 activation | 0.993 | 1.056 | 58 |
| I1 error | 0.979 | 1.030 | 64 |
| I1 combined | 0.916 | 1.004 | 128 |
| I2 ridge 默认 | 0.665 | 3.944 | 57 |
| SVD + GPTQ | 0.685 | 0.940 | 189 |

均对普通 `svd_iter_r32`；不能把层均值当网络任务分数。I1 combined 对 FF 输出层最稳定，I2 则主要只在文本 cross-attention K/V 有收益。

独立 CPU 真实层诊断 `results/audit_ridge_probe.json` / `scripts/probe_ridge_generalization.py` 已完成 4 层，不修改任何模型状态。关键发现：I2 不是单纯重新量化吃掉收益，而是在连续解阶段已经严重过拟合。block10 self-attention 输出的连续 heldout MSE 达基线 14.79 倍，再量化 15.21 倍；cross-attention 输出连续 26.84 倍，再量化 27.03 倍。相反 block0 Q 的连续误差比率 0.459，再量化 0.861，确有可挽救信号；文本 K 连续 0.557，再量化 0.963。

最简单救援候选：ridge 从 0.001 加强到 0.1 / 1，blend 试 0.1 / 0.25 / 1。此轮 4 层探针显示两个失败输出层的最好稳健候选仅能恢复到基线附近（约 0–0.6% 改善），不能宣称显著收益；文本 K 的 ridge=1,blend=1 独立误差比率 0.938，比默认 0.963 改善。建议优先尝试模块选择（I2 仅文本 K/V）和混合来源拟合，或在正则化连续解上做真正输出误差的离散坐标更新，而非继续全网默认 full-ridge。后续 CPU 探针已实际试过 block16/64：不优于正则化 full，尤其 cross-attention 输出仍恶化，故降低这一分支优先级。

校准覆盖细节：`spatial_x` 有 8 个 CFG 帧 = 4 次实际调用，选择调用号 0,53,106,159，即只覆盖 4 个 prompt-step 组合；`prepare_data` 对所有可用空间层都优先选该源。`x` 虽覆盖全部 160 调用，却每次固定 linspace 13 个坐标。探针改用 `x` 后 block0 Q 在全调用 heldout 上降至 0.460，但在独立完整帧样本上暴涨到 57.98，揭示固定坐标/源分布之间可严重失配。不能简单用全调用 x 替换全部空间源；应混合两种训练来源，并用空间和全调用两种验证来源检查。若重采集，应每调用随机/分层采样位置，并保留真实帧给 I4/I6。

32 图 ImageReward 配对 bootstrap（10k 次，探索性未作多重搜索修正）：SVD−BF16 = +0.0349,95%[-0.0225,0.0945]；SVD+GPTQ−SVD = −0.0254,95%[-0.1150,0.0463]。二者均不足以宣布质量优于 BF16 或 GPTQ 质量较差。SVD−naive = +0.2023，区间[0.0814,0.3240]，已有明确恢复信号。后续 128 图应先冻结配置再看结果。

建议顺序：完成七 idea 的搜索32图 → I7 挑少数模块组合（含 I1 combined 在 FF output，I2 在文本 K/V，强 GPTQ 对照）→ 搜索128扩大确认 → 独立test5000 + 同协议 BF16/强基线 + 原生大模型/成本。I3–I6 在本快照尚无真实 PixArt 层结果；FLUX 有原生基线图，候选迁移与 BF16 配对仍需核实后推进。全部结论是任务内实测与代码审查；附件论文说法不视为已核实事实。

## 补充真实层实验：混合来源与 block16/64

完整探针总 CPU 时间约 23.7 秒，4 个真实层、固定预训练权重、原始 SVD32 分支与 smoothing，无 GPU。没有重新生成模型图像。每个配置同时报告连续解/真正完整层 NVFP4（含 tensor global scale）及两类独立激活样本。

训练源：saved_train 是既有完整帧内抽样，allcall_train 是既有跨160调用的固定坐标抽样，mixed_train 是两者拼接。下面给出以两类 validation 中较差比率最小为依据选出的诊断候选；这属于用验证集选配置，不能当新测试成绩。

| 层 | mixed_train 最优诊断候选 | 完整帧 heldout MSE / baseline | 全调用 heldout MSE / baseline |
|---|---|---:|---:|
| block0 attn1 Q | full, ridge=.001, blend=1 | 0.7303 | 0.6431 |
| block10 attn1 out | full, ridge=.1, blend=.1 | 0.9980 | 0.9960 |
| block10 attn2 out | full, ridge=1, blend=.1 | 0.9979 | 0.9971 |
| block10 attn2 K | source 无空间记录，仅原 x；full,ridge=1,blend=1 | 0.9376 | 0.9453 |

关键判断：数据覆盖可以改善确有信号的早期 Q（默认保存源 0.8613 / 0.9112 → 混合源 0.7303 / 0.6431），却没有让中间 attention 输出层出现可用的显著收益。block16/64 在相同探针网格未找到优于 full 的稳健候选。下一轮应集中在早期层、文本 K/V 与数据覆盖，而不是默认全层补偿。

## I1 的模块选择候选

完整 28 blocks：combined 在 FF 输出 `ff.net.2` 独立激活胜出 27/28 层，中位 MSE 比率0.9569；self-attention 输出胜出24/28，中位0.9760。combined 在文本K仅3/28胜出、中位1.0774，因此全网部署可能被弱模块拖累。error 在FF输出胜出25/28、中位0.9812。简单候选是仅在FF输出与self-attention输出用combined，其他沿用SVD32，随后以真实ImageReward决定是否保留。不要称这组validation胜率为模型最终质量。

## 直接离散 I2 下一步的精确定义

冻结低秩分支、smoothing、E4M3块scale和FP32外scale，以真实 `Xq` 为输入、原始 `X @ R.T` 为目标。当前输出误差 `E=Xq@Rq.T-X@R.T`。单个输出o、输入j的合法FP4候选造成实际权重增量d时，精确损失增量为 `2*d*dot(Xq[:,j],E[:,o]) + d*d*sum(Xq[:,j]**2)`。可以逐16通道块、块内顺序坐标更新，并将 `E[:,o] += Xq[:,j]*d`；各输出并行，scale固定，因此每步选择非增损失且始终是合法部署编码。候选至少包括当前编码和相邻上下编码。再加相对原始残差R的ridge项可控制过拟合。先在有信号的block0 Q、文本K/V上比较，报告连续拟合、再量化、离散优化三者，最后生成模型图。此机制不是现有GPTQ的重复命名：目标明确包含原始X与量化Xq的非对称差异。

## 研究观与七个 idea 的覆盖

用户在附件 Turn2 明确顺序：主题 → 同主题论文模块地图 → 近期优质 baseline repo → 可尝试改法 → 统一主图实测；先探索，不先做整套ablation。Turn3 解释主图是共同评判框架。Turn14 的观察是“发现某种分布，解释并利用它让scale更合理”；Turn28 是反对在信号出现之前花大量工作否定候选，不能解释为允许隐瞒负结果或拿测试集调参。Turn32 明确重新设计，末尾NVFP4图像方案才是当前范围，早期VLA方案不应继续执行。

| idea | 实际实现/证据 | 下一项缺口 |
|---|---|---|
| I1 误差感知低秩 | weight/activation/error/trace-normalized combined，迭代低秩，280层独立激活对比已完成 | weighted真实图指标；仅优质模块组合；rank8/16在同成本口径比较；迁移大模型 |
| I2 权重抵消激活误差 | full/block ridge、blend，真正再量化，280层；本审查新增4真实层泛化探针 | 稳健/模块限制版真实图；固定合法编码的离散目标优化 |
| I3 NVFP4 scale | max/6、4-over-6、weightMSE、actual-Xq outputMSE，用真E4M3候选，完整跨块输出残差 | 本快照无全模型结果；原始X版本outputMSE尚未单独暴露候选；选赢家再组合 |
| I4 外层scale | unit、tensor、token、4/16/64局部token组；真实上下文；native wrapper | 完整质量/在线成本，必须计入重缩放开销；分清默认unit与标准tensor对照 |
| I5 通道分组 | magnitude RMS排序；temporal按峰值时间排序；correlation为标准化激活首PC排序；joint-output交换实现已备好 | 原生全模型结果；现有correlation是普通相关性代理，不是异常值共现聚类；joint候选需实际跑 |
| I6 空间平衡舍入 | 真实2D token守卫、2×2局部目标、native packed GEMM已通过对齐 | 模型级质量；目前未融合实现开销大，先找质量信号后优化，不能隐藏23倍算子级开销 |
| I7 生成质量搜索 | 真ImageReward/CLIP/LPIPS/PSNR；候选选择和配对bootstrap工具；固定独立search128/test5000 | 全七idea筛选、少数组合、冻结后独立test5000；不能把层MSE选配置叫最终质量优化 |

代码已存在不等于实验覆盖完成。当前主比较模型是PixArt，SANA有真实capture/BF16准备，FLUX12B有原生执行与生成基线；候选大模型迁移仍须真实运行，不能以smoke替代。原生NVFP4实现还应持续记录是否全融合、branch rank物理padding、重排/外scale成本，以解释质量—延迟前沿。
