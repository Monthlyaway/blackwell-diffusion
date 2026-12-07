# Qronos 公开源码与本地 I2：静态核查

2026-12-06。只读取源码、配置和既有记录；未运行第三方脚本、模型、GPU、校准、生成或评分。本文补充主进程的论文阅读，不替代论文主结果审阅。机器可核对的版本、文件 SHA-256 和证据定位见 [qronos_source.json](paper_map_followup/qronos_source.json)。

**结论：I2 的“让残差权重补偿 activation 量化误差”已有直接算法前例。Qronos 确实使用浮点/量化配对输入的交叉矩，不是仅把量化输入送入普通 GPTQ。固定权重量化网格也不是 I2 独有。** 当前可确认的实现差别是：I2 在冻结低秩残差上做固定 NVFP4 码坐标下降；Qronos 用一个特殊首坐标、连续未来权重补偿和随后 GPTQ 式误差扩散。它们应成为同数据、同部署约束下的直接控制；这些工程适配尚不能判为研究新颖性。

## 1. 来源和范围

- 克隆 remote：`https://github.com/i-colbert/brevitas.git`；分支 `qronos`，commit `fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa`，author时间 `2025-06-23T22:53:40+00:00`，committer时间 `2025-06-23T22:59:22+00:00`。审计时该子仓库 `git status --short` 为空；这是浅克隆，不能由此断言完整历史。
- [作者复现 README](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/llm/README.md:1)明确把本分支用于 Qronos 论文复现，同时说明此分支不再维护，并链接 mainline Brevitas PR 1311。本文只对上述固定 commit 负责，不把它等同于今天 mainline 的实现。
- 用户收集的论文文件在同级 `qronos.pdf` / `qronos.txt`；本文未重复其主图/主表阅读。
- 本地实际文件为 [scripts/refine_residual_codes.py](../scripts/refine_residual_codes.py:1) 和 [src/blackwell_quant/discrete_residual.py](../src/blackwell_quant/discrete_residual.py:1)，未找到任务里示意命名的 `scripts/refine_discrete_i2.py`。

## 2. 配对输入是真实的，且需要区分全模型与 block 路径

Qronos 继承 GPFQ 的 context manager。[gpfq.py:277–301](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/gpfq.py:277)对同一批参数执行两次 forward：先开量化；再同时关闭权重和 activation 量化；然后恢复。它不是对已量化输入再次关闭本层量化，浮点 pass 会重新运行该 context 所覆盖的模型前缀。

[gpxq.py:216–243](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/gpxq.py:216)在 hook 中显式调用当前层 `input_quant`，因此量化 pass 包含本层 activation 量化。[gpxq.py:196–197](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/gpxq.py:196)保存 `weight_orig`；[parameter.py:41–47](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/nn/mixin/parameter.py:41)在权重量化被关闭时实际使用该原始权重，避免浮点 pass 误用已优化后的权重。

以行是 token 的 `A` 表示浮点输入、`B` 表示量化输入，核心累计为：

\[
H=B^T B/n_b,\qquad G=A^T B/n_b.
\]

[qronos.py:84–100](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:84)在量化 pass 累计 `H` 并保存输入，在浮点 pass 做 `float_input @ quant_input.T` 累计 `G`。注意父类 `gpfq.py:40` 的注释把 `G` 的方向写为相反形式；**这里以实际矩阵乘法为准**。`n_b` 是 reshape 前 batch/sequence 数，见 `qronos.py:40–49`，不是本地 I2 的 token 数 `N`。固定长度下只是共同常数；移植到不同 token/step 形状时应直接登记行权重和归一化。

实际覆盖有两种：

| 执行路径 | 浮点与量化输入包含的差异 | 不能据此声称的范围 |
| --- | --- | --- |
| `block_name=None`，对整个模型建 context | 当前层 activation 量化，加上该模型前缀量化/原始权重的差异 | 仍需确认随机态、输入对齐；源码本身不是扩散轨迹配对实现 |
| 官方示例 `gpxq_block_name: model.layers` | 同一个 block 边界缓存输入上，当前 block 内的两条前缀与本层 activation 差异 | 不是每层都重新获得全模型 BF16 teacher 轨迹 |

[block_optimization](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/llm/llm_quant/gpxq.py:44)先缓存首 block 输入；完成当前 block 后，以其量化输出更新下一个 block 的缓存（67–73、94–123 行）。在下一个 block 内，浮点和量化 pass 共享这份已量化的边界缓存，**没有第二套从最初 BF16 网络传播至此的缓存**。因此可说“包括 block 内 upstream error，并使用受先前 block 量化影响的输入分布”，不可直接说“默认复现代码校正整网任意前层相对完整 BF16 teacher 的误差”。W4 与 W4A4 示例都启用该 block 路径。

本地 [mixed_views](../scripts/refine_residual_codes.py:32)从既有捕获数据构造 `X`，161 行直接计算 `Xq=nvfp4(X, outer='unit', round_scale_first=False)`。这是同一捕获样本的本层量化对，未从逐层量化模型重采集 `Xq`；[ActivationCapture](../src/blackwell_quant/runtime.py:206)本身也只存一个输入流。这是当前 I2 的明确范围，不能写为已补偿上游部署轨迹误差。

## 3. Qronos 的实际更新与正则

以下按 act-order 重排后的通道说明，`W` 为保存的原始权重，`V` 为正在更新的权重，`Q` 为已定的量化列。默认按 `diag(H)` 降序，见 [qronos.py:138–158](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:138)。这是校准遍历顺序，代码把权重写回原通道索引，不要求新增在线通道排列。

1. **先构造完整二阶矩。** `H`、`G` 都是输入维度平方的 float32 矩阵，不是 16 通道局部近似。`num_blocks=100` 只控制随后误差扩散的计算块大小（`ceil(in_features/100)`），不等于丢弃跨块相关性。
2. **阻尼按谱尺度。** [qronos.py:176–191](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:176)用 `lambda = percdamp * power_iteration(H, 30)` 加到 `H` 对角，再 Cholesky 求逆。[magr.py:57–67](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/magr.py:57)从随机向量启动，返回 Rayleigh quotient，是谱范数估计；不能把它写成精确特征值。失败则 warning 并返回，没有本地 I2 那样按独立选择视图进行精确 baseline 回退。
3. **特殊首坐标。** [qronos.py:200–211](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:200)形成
   \[
   v_0^*=(W G_{:,0}-V_{:,>0}H_{0,>0}^T)/H_{00}.
   \]
   然后下一次 `get_quant_weights(...with_quant_history=True)` 将它投影至已有网格。这个首坐标使用未阻尼的 `H00`、`G` 和当前未来权重，不能把它描述为所有坐标都执行同一个带 ridge 的本地最小化。
4. **一次连续未来补偿。** 删除首坐标后，用 Schur 补恢复 `(H_ff+lambda I)^-1`，再由 [qronos.py:213–230](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:213)写入
   \[
   V_f=[W(G+\lambda I)_{:,f}-Q_0H_{0,f}](H_{f,f}+\lambda I)^{-1}.
   \]
   这里同时有交叉项和 `+lambda W_f`，体现未来权重向原始 `W_f` 的正则中心，而不只是单纯给逆矩阵加 jitter。
5. **随后 GPTQ 式误差扩散。** [qronos.py:234–275](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py:234)对逆矩阵取上三角 Cholesky，每次量化当前列，用 `(w-q)/L_ii` 更新尚未量化的列；既有块内更新，也有块外完整反馈。它不是在已经全部合法量化的矩阵上反复枚举离散码。

配置中 W4 `percdamp=1e-6`、W4A4 QuaRot `1e-3`；方法缺省 `1e-5`。这些数字不可直接同本地 `ridge={1,3,10,30,100}` 比大小：本地为 `ridge*mean(diag(B.T@B/N))`，Qronos 为 `percdamp*lambda_max(H)`，还要对齐矩阵归一化。公平控制须保存最终绝对正则强度与参考归一化，而不仅是超参数名称。

两个应保留的固定版本细节：`qronos.py:216` 把参数 `c` 重赋为逆矩阵首对角，238 行的 Cholesky 缩放实际用这个覆盖值；[gpxq.py:188–205](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/llm/llm_quant/gpxq.py:188)仅 block 路径传 `update_kwargs`，非 block 路径的 `gpfq.update()` 未转发 `percdamp`。本文未运行它们验证数值影响；移植若修正，需记录为修正，不能静默声称逐位复刻。官方示例走 block 路径，不受后一个 CLI 转发问题的直接影响。

此外，虽然矩阵和临时变量为 float32，`qronos.py:211,230,267–275` 每次都把更新写回原权重 dtype；官方配置是 BF16。这与本地全程 float32 的离散码搜索不同，不能仅凭文件注释宣称全优化无 BF16 截断。

## 4. 网格、GPTAQ、低秩与硬件支持

**固定网格：有，但不是固定 NVFP4 网格。** [quantize.py:380–386](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/common/generative/quantize.py:380)把 weight scale 与 asymmetric zero point 转为一次统计初始化的独立参数；[main.py:448–451](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/llm/main.py:448)先 warmup 初始化；[standalone.py:248–272](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/core/scaling/standalone.py:248)在 `init_done=True` 后直接返回已保存 scale。Qronos 更新只改权重，没有 scale 优化器。[get_quant_weights](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/gpxq.py:253)反复量化更新后的权重，不等于反复重新搜索网格。这个保证来自作者 LLM 配置链；Qronos 类本身接受外部量化器，不能外推所有任意调用。

官方示例默认 integer quantization；W4 用 per-channel asymmetric min/max，W4A4 用 per-channel symmetric MSE scale 与动态 per-token activation scale。这不是本地 block16 E4M3 scale × FP32 outer scale × 15 个 distinct signed E2M1 值。仓库确有 [Fp4e2m1Mixin](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/quant/experimental/float_base.py:81)，但仅证明通用 E2M1 格式描述，不证明 NVFP4 双层 scale、编码打包或原生 Blackwell GEMM。

**GPTAQ：本固定 checkout 未找到 GPTAQ 实现。** `src` 及仓库内 `*.py/*.md/*.yml` 的 `GPTAQ|gptaq` 搜索为零；实际 baseline 是 [GPTQ](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/gptq.py:27)，其注释来源是 IST-DASLab/gptq。它只累计 `H`，没有 `A.T@B` 配对交叉项；阻尼为 `.01*mean(diag(H))`，不是 Qronos 的谱尺度。因此不能把这里的 GPTQ 误标成 GPTAQ，也不能用这个分支补充“GPTAQ 官方源码已核验”的证据。

**低秩：仓库有，Qronos 核心没有专用低秩优化。** [common/svd_quant.py](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/common/svd_quant.py:16)有 `layer(x)+correction(x)`、两层线性低秩分支以及 SVD 残差更新；[main.py:478–490](../papers/followup_20261206/asymmetric/qronos_repository/src/brevitas_examples/llm/main.py:478)可先套 SVDQuant，再执行 Qronos。故“Qronos 仓库完全没有低秩”是错误说法；但静态存在组合入口不等于论文实验验证这种组合，更不是联合求解低秩与量化残差。

**原生 NVFP4：未找到。** 在该 checkout 的实现/配置/说明中未发现 `NVFP4`、Nunchaku 或对应 native kernel；`src` 中匹配 C++/CUDA 源文件的结果只有通用 autograd STE C++ 文件。作者 README 记录 AMD MI210/ROCm 复现实验。可以说“所审计路径没有本项目这套原生 NVFP4 实现”，不能把通用 E2M1 fake quant 描述成原生 NVFP4。

## 5. 与 I2 的逐项对照

| 要素 | Qronos 固定源码 | 本地 I2 |
| --- | --- | --- |
| 目标方向 | 使用 `A.T@B`，补偿 activation/前缀量化误差 | `||B Q.T-A R.T||²/N + lambda||Q-R||²`，当前 `B=Q_NVFP4(A)` |
| 被优化权重 | 原始或预处理后的整层权重；可外置 SVD wrapper | `R=W_smooth-up@down`，冻结已有 `smooth/down/up` |
| 求解器 | 首列校正→连续未来解→贪心 GPTQ 式扩散 | 从全合法基线出发，逐坐标枚举 15 码；当前实验一遍 sweep |
| 网格 | 作者路径先固定整数 scale/zero point | 固定每 16 通道 E4M3 scale 与 tensor outer scale |
| 跨块信息 | 完整 `H/G` 与未来权重误差反馈 | 16×16 Gram 加完整当前输出残差，保留跨块相关性 |
| 正则 | 谱尺度，特殊首列未使用 ridge；未来解中心为原始权重 | 平均对角尺度，所有离散坐标以原残差 `R` 为中心 |
| 选择 | 源码默认按给定参数直接应用 | 两个共享 heldout prompts 的视图取最差 MSE ratio，ridge 搜索与基线回退 |
| 执行 | Brevitas 量化模块路径 | 导出合法码后走已安装 Nunchaku 原生 NVFP4+固定低秩 |

本地关键推导可直接由 [discrete_residual.py:58–99](../src/blackwell_quant/discrete_residual.py:58)核对：`E=B@Q.T-A@R.T`，坐标变化 `delta` 的损失差为 `2*b*delta+a*delta²`，其中 `b=B_j.T@E/N+lambda*(q_j-r_j)`、`a=H_jj+lambda`。每次枚举全部合法值，只接受严格下降；每块结束把完整 `E` 更新，再逐 sweep 直接重算目标。因此“16 通道 Gram”不意味着忽略块间误差；但一遍坐标下降也不意味着全局离散最优。

[refine_residual_codes.py:150–206](../scripts/refine_residual_codes.py:150)同时冻结实际 scales/outer/smooth/down/up，并明确选择与回退；[native.py:155–204](../src/blackwell_quant/native.py:155)把提供的 scale/低秩状态交给原生 NVFP4 打包。这里可核实的是工程可行域和部署路径，不是新颖性或生成收益。

## 6. 下一轮公平控制所需适配

应在既有 13 组冻结测试结束后另开研究阶段，保留现阶段选择与结果完整性，不把这些新控制混入旧 test5000 的适应性选择。

1. **先做输入与部署都相同的求解器对照。** 固定同一 calibration 行 multiset、prompt/step/branch 权重、同一实际 `smooth/down/up/permutation/scales/outer/initial codes`、同样保护层与部署。用当前 I2 的 `A` 和 `B=Q_NVFP4(A)`，把 Qronos 贪心算法的量化操作替换为这些固定 E2M1 网格，并在物理通道位置取原 block scale；act-order 仅改变访问顺序，不允许重建 scale 分组。参考权重用相同残差 `R`。这应标为 **Qronos adapted to fixed NVFP4 residuals**，不能写成作者原始整数结果或新方法。
2. **正则与数值要可核对。** 主比较保存实际绝对 lambda、归一化和 dtype；按同一训练/选择预算给各算法合理参数机会。Qronos 特殊首坐标应先忠实保留，再把统一 ridge 版本作为额外算法变体。记录源码 quirks 的处理。添加手算或直接枚举的微型 CPU 数学验证、合法码往返与原生等价性检查后，才进入未来 GPU 实验；本文没有执行这些验证。
3. **目标消融与算法比较分开。** 本地坐标求解器在同网格、初始状态、绝对 lambda 下只切换 `B=A` 与实际 `B=Q(A)`，用于辨别补偿目标；Qronos/GPTAQ 与 I2 属于求解器/方法比较。普通 GPTQ 仍保留，但它不足以替代配对输入方法这个最接近的控制。GPTAQ 的算法与官方来源由另份审阅确认，不能由本 checkout 冒认。
4. **配对 upstream 输入另作明确变量。** 若之后引入参考输入 `A` 与实际上游量化的本层未量化输入 `Z`，并令 `B=Q_NVFP4(Z)`，冻结低秩矩阵 `L=up@down` 后，完整层输出的残差目标应为
   \[
   T=A W^T-ZL^T,\qquad \min_Q\|BQ^T-T\|_F^2/N+\lambda\|Q-R\|_F^2.
   \]
   仅在 `Z=A` 时简化为当前 `T=A R.T`。不能只把 `B` 换成 upstream 轨迹而仍无条件沿用 `A R.T`，否则遗漏低秩分支的输入变化。真实原生 BF16 分支还应以实际打包后的计算核对；先在相同 teacher-forced latent/prompt/timestep 上对齐，再独立区分自由运行轨迹的传播效应，防止把未配对状态误差归成层量化误差。
5. **匹配选择机会与成本。** 当前 I2 mixed 同时扩大 token/step 覆盖，并使用五个 ridge 和两个共享 prompts 的选择视图；参见 [CALIBRATION_COVERAGE_FOLLOWUP.md](CALIBRATION_COVERAGE_FOLLOWUP.md)。同一预算给 Qronos/GPTAQ 选择/回退或另报默认参数结果，记录完整采集、矩阵构造、求解、导出耗时/峰值内存；不能只比较优化内核片段。
6. **最终标准仍是独立生成结果与实际成本。** 固定协议下比较偏好/文本一致性、分布质量、配对 BF16 保真度和原生开销，接受它们不必同向；不能仅凭层 MSE 更低宣告优于已有配对方法。现有 I2 的 LPIPS/PSNR 信号与尚待完成的最终测试，可以作为下一轮问题来源，不能反过来制造本轮控制优势。

主进程可据此更新研究优先级：先把同覆盖的 Qronos/GPTAQ 适配、目标消融和低秩分支输入控制补齐，再判断是否存在可归因的剩余增量。本文没有改动主地图、GOAL、runtime、scorer、冻结配置或 GPU 队列，也没有进行 git 提交。
