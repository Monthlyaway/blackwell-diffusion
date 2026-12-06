**GPTAQ 官方源码审查：双流目标已实现；固定 NVFP4 对照必须显式选择实现语义**

2026-12-06。本文补充 [GPTAQ 论文核查](GPTAQ_FOLLOWUP.md)，保留原报告当时下载失败的历史记录。仅静态读取已下载源码及本地 I2 源码；未导入或执行第三方代码、未加载模型/activation、未用 GPU、未修改实验。可机读的逐条证据、文件 SHA-256 和固定 commit 链接在 [gptaq_source.json](paper_map_followup/gptaq_source.json)。

核心判断：GPTAQ 官方代码已经在本层输入量化之后采集 X，并使用独立的未量化参考流 X̃，通过逐 block/逐子层执行让上游量化误差进入 X。不能把“量化输入拟合浮点输出”或“同时考虑上游误差”写成 I2 的新目标。当前 I2 的固定低秩分支、固定 block16 E4M3/outer scales、非均匀 E2M1 合法码坐标下降，是待实证验证的具体约束与算法差别。源码还显示 **P 补偿系数为 0.25、跨 block 更新使用已更新 W1、共享 H 可能累积 damping**；这些不能被一个泛称的“GPTAQ baseline”掩盖。

**固定版本。** 仓库 origin 为 `https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ.git`，分支 `main`，HEAD [`d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`](https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/tree/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced)，commit 时间 `2025-07-28 13:18:55 -0700`，标题 `Update README.md`；读取时 `git status --porcelain` 为空。commit 时间不是本次获取时间，也不能证明该版本就是论文实验版本。根路径为 `papers/followup_20261206/asymmetric/gptaq_repository`。三个 GPTAQ 文件的 SHA-256：

| 路径 | SHA-256 |
| --- | --- |
| `fake_quant/gptaq_utils.py` | `28a750fefc05c13d11c2d33933eb1413a6cc1fdd54cdb0c60579f55282ae50a2` |
| `vit_quant/gptaq_utils.py` | `6d115a5c58a82d42c721bf36b9c1d5d51b595cea5d1c04f12a07a79792e1ecaf` |
| `spinquant/eval_utils/gptaq_utils.py` | `69eba42b216047a6c3dd66882e4defb25a3dd952c65ba0a7a233c4853ba1efd0` |

**实际输入、hook 与传播。** 以下 X/X̃ 用列为样本的记号；代码把 `[batch, tokens, channels]` 拉平、转置。`fake_quant` 路径是主审查对象，另外两条路径用于核对实现差异。

| 核查点 | 源码事实 | 对当前实验的含义 |
| --- | --- | --- |
| input quant 前/后 | `ActQuantWrapper.forward` 先做可选 Hadamard，再 `find_params(x)`、activation quant/dequant，再调用 `self.module(x)`。[FQ-WRAP] `gptaq_fwrd` 找的是内部 `torch.nn.Linear`，hook 挂在 `.module`，所以 `inp[0]` 是 input quant **之后**的真实浮点模拟值。[FQ-FLOW] | 不应把 GPTAQ 描述成只拿未量化输入做 GPTQ。若迁移，hook 位置必须与我们 native kernel 看到的数值一致。 |
| 参考流 | `fp_inps=inps.clone()`；每个尚未量化的 block 先关闭 input quant，用 `fp_inps` 前向并推进自身，保存每个 Linear 的输入；再恢复 input quant。[FQ-FLOW] `FPInputsCache` 实际保存 `inp[0].detach().reshape(...).t()`，尽管 docstring 写 output。[FQ-CACHE] | 是独立的参考激活流，不是每层临时对同一个量化输入关闭一次量化就冒充全浮点轨迹。参考流仍包含所选旋转/浮点精度约定。 |
| 子层顺序 | 依次量化 K/V/Q、O、up/gate、down；每个子组重新运行当前 block，因此后面的组看到前面已经量化的权重。[FQ-FLOW] | 本 block 内的前序误差进入校准输入。组内共享输入需要模型结构支持。 |
| block 传播 | 全 block 量化后再前向一次，`inps,outs=outs,inps`；参考流在量化这个 block 之前已经独立推进。[FQ-FLOW] | 上游 block 的 W/A 误差会沿实际量化流传播。没有扩散 scheduler/latent 递归轨迹采集的代码证据。 |
| 采样配对 | 同一校准数据的参考列表按顺序消费：`fp_inp[0]` 与当前量化输入相减，随后删除首项。[FQ-STATS] | 对扩散迁移应记录 prompt/seed/timestep/CFG branch/token 的一致配对。当前实现默认顺序一致，没有按样本 ID 校验。 |
| 内存 | fake_quant 的 cache 仅 `detach()`，保留所在设备；ViT 的 `cache_fp_input` 显式 `.cpu()`，加统计时 `.to(self.dev)`；SpinQuant 也仅 detach。[FQ-CACHE][VIT-CACHE][VIT-STATS][SPIN-CACHE] | 不能根据论文说可 CPU offload，就称所有官方路径默认都 offload 参考缓存。 |

“参考流完全不量化”有配置边界：fake_quant 的 `disable_act_quant` 只关闭 wrapper 的 **input** quantizer，没有关闭 `out_quantizer`，也没有关闭另装的 K/RoPE quantizer。[FQ-TOGGLE][FQ-AQ] 随仓库 `run_llama.sh` 明确 `v_bits=k_bits=16`，因此该示例不触发此问题。[FQ-RUN] 如果切换低精度 V/K，就不能无条件宣称 X̃ 来自完全浮点网络。SpinQuant 的 toggle 同时关闭 wrapper input/output quantizer，但没有在这个函数中处理 K/RoPE wrapper。[SPIN-TOGGLE][SPIN-AQ] ViT toggle 也只关闭 input quantizer，但其 main 没有配置 output quantizer。[VIT-TOGGLE][VIT-MAIN] 这是静态可见的覆盖范围，不是对未运行配置的质量结论。

**H、交叉项、P 与权重缓存。** `add_batch` 同时累计

`H = (2/B) Σ X Xᵀ`，`C = dXXT = (2/B) Σ (X̃-X)Xᵀ`。

B 是累计 batch item 数（LLM 此处通常为序列数），不是拉平后的 token 总数；每条序列的全部 token 被求和。H/C 使用相同的归一化。`out` 参数未参与统计或目标计算，目标通过原始 W 与 X̃ 间接定义。交叉项不是 `ΔXΔXᵀ`。[FQ-STATS]

`H ← H + damp·I`，`damp=percdamp·mean(diag(H))`；`U=chol(H⁻¹, upper=True)`。代码然后计算

`P = 0.25 · triu(C Uᵀ, diagonal=1) U`。

fake_quant 的函数参数 `alpha=0.25` 未由 caller 覆盖；ViT/SpinQuant 在函数内硬编码 0.25。[FQ-ALG][VIT-ALG][SPIN-ALG] fake_quant 注释称与 H/C 的收集有关，但 **H/C 的共同 2/B 缩放本身并不推出额外 1/4**：若 H、C 同乘 c，而 damping 同比例，则两个 U 各带 `c^(-1/2)`，C 的 c 正好抵消。故应把 0.25 记录为实际补偿强度，不能默默视为论文无系数 P 的等价写法。当前证据不能判断其选择依据、是否经验证集选择或是否所有论文表格都用该值。

在一个 128 列的 lazy block 内，代码取 `w=W1[:,i]`，先 `q=quantize(w)`，再执行

`W1[:,i:] ← W1[:,i:] - ((w-q)/Uii) U[i,i:] + w P[i,i:]`。

右侧 P 使用本步更新前的当前连续 w；w 是 view，但右侧矩阵乘法在 in-place 赋值前求值。P 严格上三角，所以当前列更新后在实数算术下等于 q，之后不会再被后续列更新。block 结束时却使用

`W[:,i2:] ← W[:,i2:] - Err1 U[block,tail] + W1 P[block,tail]`。

此时 W1 已被逐列更新，实数算术下其各列是 Q1，而不是“进入 block 时的 W”，也不是每个列决策前 w 的另存缓存。浮点误差可使 W1 与 Q1 非逐位相同。[FQ-ALG] 因而 **不能把它未经检验地称为把逐列 P 更新完整 lazy-batch 化后的精确等价实现**；不同 blocksize 的 P 权重时机可能不同。论文算法与该版本的精确一致性、数值/质量影响未知。后续控制应明确“官方缓存语义”或“按所选公式保留 pre-update 系数的实现”，不能悄悄修正后仍称原版。

`Losses1=(w-q)²/Uii²` 只记录 GPTQ 式量化项，最终除以 2；没有计算完整 asymmetric 输出误差，也没有残差项、交叉项或全目标单调下降检查。[FQ-ALG] 不可把这个数组当成 I2 的直接全目标误差。I2 每个坐标枚举完整候选成本，并在每个 sweep 后重算 `Xq@Q.T-X@R.T` 检查完整正则目标。[I2-CORE]

**damping、共享矩阵与 dead channels。**

| 项目 | 代码行为与静态推论 | 固定 NVFP4 对照要求 |
| --- | --- | --- |
| 正则含义 | damping 在 Cholesky 前加入 H。不存在显式固定中心 `λ||Q-W0||²` 或相应完整目标验收。[FQ-ALG] | 不可把 `percdamp=.01` 与 I2 的 `ridge=.01` 标成同一种正则。分别记录、匹配各自可选预算；需要时加显式同目标版本。 |
| dead channels | `diag(H)==0` 时先将 H 对角置 1，W 对应列置 0，C 对应**列**置 0。[FQ-ALG] | 固定-grid 控制须说明 dead-column 决策；零在 E2M1 grid 中合法，但“量化输入全零”不代表参考输入也零，更不能宣称此步骤最小化全目标。 |
| 共享 H 的别名 | fake_quant 与 SpinQuant 只 hook 同组第一个 Linear，随后直接赋值 `other.H=first.H`、`other.dXXT=first.dXXT`，无 clone。[FQ-SHARE][SPIN-SHARE] | 迁移不要默默复制这项实现副作用。静态审查范围内已经确定对象共享，但没有量化实际结果影响。 |
| actorder=False 时 | `H=self.H` 后原地加入 damping；同组下一个 Linear 会再次基于已经 damp 过的 H 求均值并加 damping。若初始均值 m，无 dead 特例，第二个使用 `H0 + m·p·(2+p) I`，而非 `H0+m·p I`。[FQ-ALG][FQ-SHARE] | `run_llama.sh` 未启用 act_order，parser 默认 False，故该示例路径存在累计 damping 语义。公平控制应给每个 sibling 独立 H 副本，并如实称为消除 alias 副作用的移植版。 |
| actorder=True 时 | 高级索引 `H=H[perm][:,perm]` 创建后续 damping 使用的新张量，所以阻断上述 damping 累加；但 dead 对角置 1 发生在索引前，仍修改共享 H。后续 sibling 可能不再把原 dead 列判为 dead。[FQ-ALG] | 不应笼统宣称 act-order 完全消除共享副作用。ViT 为各模块分别采集 H/C，没有此 sibling 别名分支。[VIT-FLOW] |

这些是源码语义审查，不是已复现的模型 bug 影响或对论文数值的归因。无需在本轮冻结实验中修改它们；新对照先用小型数学 oracle 验证，再使用真实模型校准。

**scales、投影和顺序。**

| 配置 | scales 何时估计 | 与 I2 的差别 |
| --- | --- | --- |
| `groupsize=-1` | 初始化时对整层 W 调 `find_params`，每输出通道一套参数，之后不重算；这一步发生在 dead-column 置零前。[FQ-ALG] | 官方默认路径本身也可以固定 grid，不能把“GPTAQ 从不固定 scale”作为区分。它固定的是自行估计的均匀整数量化 grid，不是我们的实际 frozen E4M3 block16 张量。 |
| `static_groups=True` | 在 act-order 前对原顺序每组 W 复制 quantizer、估计一次；act-order 时按 `perm[idx]//groupsize` 选原分组 grid。[FQ-ALG] | 已提供固定 group grid 选项。迁移到 NVFP4 应保留每个原物理 block 的 frozen scale，不能对排序后的相邻 16 列重新分组。 |
| `static_groups=False, groupsize>0` | 到每个 group 起点重新 `find_params(W[:,start:end])`。注意读取全局 W，不是当前 W1；它含先前 lazy block 的更新，但不含本 lazy block 中已经施加到 W1 的更新。[FQ-ALG] | 不是一个全程固定 grid；也不是每步按最新完整连续权重估计 grid。具体 group/block 对齐影响缓存时机，必须记录。 |
| act-order | 按 dead 处理后的 H 对角降序排列 W/H/C，结束时逆置换 Q。static group 记录原 index；dynamic group 按排序后分段。[FQ-ALG] | 不要让列排序悄悄改变 NVFP4 的物理 scale 布局。I2 当前使用原连续 16 通道顺序。 |
| clipping | `mse=True` 实际默认 `norm=2.4, grid=100, maxshrink=.8`：80 个比例 p=1,0.99,…,0.21，逐输出通道最小化 `Σ|Q(W)-W|^2.4`。[FQ-QUANT] | 名为 MSE 的开关默认并非平方误差。它按权重重构选择 grid，不按 paired asymmetric 输出选择。无需让 I2 偷换已冻结 scale 来匹配这个搜索。 |
| activation scales | wrapper 每次 forward 根据当前 x 重新 `find_params`、quant/dequant 后 free；可 per-token/group。[FQ-WRAP] | “固定 W scale”不代表 A scale 也静态固定。我们的 unit outer 与真实 NVFP4 A block scale 约定须单列。 |

**native / fake 与 README 边界。** 在所审查 GPTAQ 路径里，`WeightQuantizer.quantize` 返回的是 `scale*(round/clamp(...)-zero)` 浮点值，随后写回 `layer.weight.data` 的原 dtype，底层仍调用 `torch.nn.Linear`。[FQ-QUANT][FQ-ALG][FQ-WRAP] 这是 fake quant；文件中出现 `pack_i4` 工具不足以证明这条 forward 使用 packed 4-bit GEMM。没有在本仓库找到 GPTAQ 的 E2M1/E4M3/NVFP4 native 路径。

根 README 链接外部 GPTQModel 的 `v2=True` 集成，并给出部署示例，**该外部实现不在本轮下载与审查范围内**，因此不能从本轮结论否定 GPTAQ 的全部原生部署能力。[ROOT-README] SpinQuant 分支保留 Executorch 导出工具，但随附导出脚本未传 `asym_calibrate`；且 exporter 要求 `*.int_weight`，本仓库 GPTAQ 函数仅写 `.weight.data`，不像 GPTQ 函数注册 `int_weight/scale`。[SPIN-EXPORT][SPIN-ALG][SPIN-ET-SCRIPT][SPIN-ET-WRITER][SPIN-GPTQ-BUFFERS] 仅凭这些文件不能声称 GPTAQ 导出链已验证可用，也不把未执行的推论写成运行失败。

其他可复现性偏差：fake_quant README 仍写 `--use_v2`，当前 parser 实际为 `--asym_calibrate`。[FQ-README][FQ-ARGS] ViT 随附 `run.sh` 选择 `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`、W4A4、128 图、damping 0.1、act-order，但没传 `a_clip_ratio`，parser 默认 1.0；不能把这个示例自动等同于论文 vision 中 0.9 的设置。[VIT-RUN][VIT-ARGS] 这次代码只补齐一个可见 checkpoint 示例，不倒推论文所有 EVA 结果的精确 checkpoint。没有跑实验核对论文表格、种子方差、性能或未知参数。

**固定低秩分支迁移的目标不能漏项。** 当前 `_metrics` 用同一个 x 计算参考 `x@W.T` 与低秩分支 `(x@down.T)@up.T`，因此令 `L=up@down`、`R=W-L` 后，局部残差目标 `Xq@Q.T-X_ref@R.T` 的代数抵消成立。[I2-METRICS] 若下一轮引入真正上游量化流，令 `Z` 是 student 在本层 A 量化前的输入、`Xq=quant(Z)`，低秩分支实际吃 Z，则正确残差目标（行样本记号）应为

`T_res = X_ref@W.T - Z@L.T`，优化 `||Xq@Q.T-T_res||²`。

只有 `Z=X_ref` 或低秩分支特意运行参考输入时，才化成现有 `X_ref@R.T`。固定低秩**权重**不等于它的输出在两个输入流里相同。直接把 GPTAQ 用于 R 并设 reference 为 R·X̃，可能漏掉 `(X_ref-Z)@L.T`。这是一项迁移正确性要求，不自动构成新颖性；本轮没有改动现有局部实验的正确目标。

**给主代理的目标边界与下一轮最小对照。**

1. 保留现有冻结实验结果，结束当前必须完成的评估后再开启新迭代。把 I2 的目标描述修正为“固定低秩与实际 native NVFP4 grid 上的 asymmetric residual reconstruction”，明确 GPTAQ 已覆盖 asymmetric 输入目标；本脚本 `xs→nvfp4(xs)` 只证明本层 A 量化，不证明收集了上游量化流。[I2-SCRIPT]
2. 同一 residual R、同一低秩因子/平滑、同一 X_ref/Xq、同一真实 scales/outer、同一拆分与选择预算，至少比较 RTN、同输入 GPTQ、GPTAQ-style 固定-grid 投影、I2。区别“算法控制”和“原论文结果复现”：此处是格式/分支约束匹配的 GPTAQ 移植，不是原整数 GPTAQ 的原样运行。让 GPTAQ 也获得 baseline fallback 与同样验证机会，不能只给 I2 搜 ridge。[I2-SCRIPT]
3. 在候选数量预先限额的条件下明确记录 P 系数（官方 0.25；论文式未缩放 1.0 如纳入应作为另一预定候选）、damping、是否显式 ridge、列顺序、blocksize、固定原 scale 映射、dead policy、H clone policy 和 W/P cache policy。不要让一个实现弱点变成我们的“贡献”；没有证据时不能把移植输赢归因于 FP4 格式本身。
4. 对固定 grid 的小矩阵做独立全目标 oracle/直接矩阵重建：C 符号与转置、H 归一化、P 的三角方向、逐列 vs lazy cache、act-order 原 scale 回映射、dead channels、合法码写回。最终评估看 held-out 输出误差、native 端到端生成质量与代价，不用源码 `Losses` 代替质量。I2 的训练目标单调下降也不推出新 prompt 或最终图像质量一定更好。
5. 若此同条件控制消除了 I2 优势，则据已有数据继续做有根据的 pipeline 迭代，而不是提高新颖性措辞。上游双流 capture、扩散 timestep/CFG 配对、残差误差在整个生成过程中的传播，是可能继续验证的方向；这些是否已有其它论文覆盖由研究地图和 Qronos 审查共同决定，本报告不做“尚无人研究”的结论。

以上是研究迭代建议；本子任务没有修改系统 goal，也没有宣称已达到可发表水平。

[FQ-STATS]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L28-L46
[FQ-ALG]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L48-L136
[FQ-FLOW]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L207-L288
[FQ-SHARE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L257-L275
[FQ-CACHE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/model_utils.py#L186-L219
[FQ-WRAP]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L216-L256
[FQ-QUANT]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L269-L363
[FQ-TOGGLE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L408-L421
[FQ-AQ]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L14-L60
[FQ-RUN]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/run_llama.sh#L6-L22
[FQ-ARGS]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L104-L132
[FQ-README]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/README.md#L43-L47
[VIT-ALG]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/gptaq_utils.py#L52-L140
[VIT-CACHE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/gptaq_utils.py#L155-L181
[VIT-STATS]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/gptaq_utils.py#L30-L50
[VIT-FLOW]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/gptaq_utils.py#L155-L316
[VIT-TOGGLE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/quant_utils.py#L380-L393
[VIT-MAIN]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/main.py#L11-L84
[VIT-RUN]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/run.sh#L7-L19
[VIT-ARGS]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/vit_quant/utils.py#L79-L113
[SPIN-ALG]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/gptaq_utils.py#L48-L136
[SPIN-CACHE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/gptaq_utils.py#L152-L185
[SPIN-SHARE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/gptaq_utils.py#L293-L310
[SPIN-TOGGLE]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/utils/quant_utils.py#L546-L564
[SPIN-AQ]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/main.py#L22-L87
[SPIN-EXPORT]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/main.py#L128-L164
[SPIN-ET-SCRIPT]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/scripts/32_eval_ptq_executorch.sh#L10-L27
[SPIN-ET-WRITER]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/utils/convert_to_executorch.py#L76-L87
[SPIN-GPTQ-BUFFERS]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/spinquant/eval_utils/gptq_utils.py#L125-L153
[ROOT-README]: https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/README.md#L18-L82
[I2-CORE]: /home/agiuser/ycy/blackwell-diffusion/src/blackwell_quant/discrete_residual.py:19
[I2-SCRIPT]: /home/agiuser/ycy/blackwell-diffusion/scripts/refine_residual_codes.py:160
[I2-METRICS]: /home/agiuser/ycy/blackwell-diffusion/scripts/calibrate_layers.py:309
