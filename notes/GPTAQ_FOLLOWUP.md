**GPTAQ 文献核查：I2 的直接目标近邻（源码证据见后续报告）**

**主代理后续补充：** 本文保留文献子代理当时下载失败的记录。主代理随后经已授权代理取得官方源码，独立[源码审查已完成](GPTAQ_SOURCE_REVIEW.md)，固定HEAD `d6bd2e4`、20个源码文件及33处引用已核验。以下“源码暂缺/未知”描述原文献子任务的边界；最新代码结论以补充报告为准，不能把本文的历史获取失败理解为当前仍无源码。

2026-12-06，独立 CPU 阅读记录。结论：**“使用实际量化输入，让权重补偿 activation 误差并对齐浮点输出”已被 GPTAQ 直接研究，而且论文的输入差异覆盖本层 activation 量化与上游量化层传播。** 当前 I2 的固定低秩、固定 NVFP4 scales、15 个非均匀合法 E2M1 值上的坐标优化，与 GPTAQ 高效算法并不相同；这些差别值得验证，但不能仅凭适配到图像 DiT/native NVFP4 就判定为新贡献。原有 SVD/GPTQ 控制仍有价值，单独使用它们不足以证明该目标的新颖性。需要格式、实际固定张量、数据和选择预算匹配的 GPTAQ 控制；Qronos 的具体判断留待主代理独立核查。

**版本、阅读范围与证据等级。** Yuhang Li、Ruokai Yin、Donghyun Lee、Shiting Xiao、Priyadarshini Panda，*GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration*，ICML 2025，PMLR 267:36690-36706。[官方 landing](https://proceedings.mlr.press/v267/li25dn.html)；[官方 PDF 来源](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf)。使用既有 manifest 中 2026-12-06T14:23:27.325066+08:00 获取的正式会议 PDF，17 页、887698 bytes，SHA-256 `4ea2d8f7b006bfae1c4e19a659a2fa5b6def3e5b3eb0b9e99adbcc02e7c522cf`；文本 SHA-256 `d20f214908509900e4f210ef718c7ca97811ef0cdfe3af8eca30017aa7bc116a`。PDF 元数据 creation/modification 为 2025-05-13T16:51:26Z；这不是本轮获取时间，也不是代码版本。官方 landing 的本地副本 l.120-148 核对了题名、作者与出版信息，l.223 指向官方仓库。[元数据与来源][PM]

已读取指定 [PDF skill](/home/agiuser/.codex/skills/pdf/SKILL.md)，用 pdftoppm 渲染并通过 view_image **实际查看 PDF 第 3、4、5、6、7、8、9、13、14、15、16、17 页**：方法/公式/Algorithm 1，主表及设置，消融/效率，推导，Algorithm 2 与内存。页码是 PDF 物理页码，与页脚 1-17 一致，不是 PMLR 连续页码。截图保存在 [指定目录](/home/agiuser/ycy/blackwell-diffusion/notes/paper_map_followup/gptaq)，文件为 `page-03.png` 等；3-8 页 115 dpi，9 页 140 dpi，13-17 页 130 dpi。文本用于定位和行号引用，公式与表格均用渲染图核对。没有只读 abstract；没有运行第三方代码或任何模型。

**目标与输入来源。** 以下先沿用论文列样本记法：`W ∈ R^(m×n)`，`X, X̃ ∈ R^(n×k)`；`X̃` 来自全精度参考网络，`X` 来自正在逐层量化的网络。论文 Eq.(4) 是

`min_(Ŵ in quantization grid) ||Ŵ X - W X̃||_F²`，写为 `Ŵ = W + ΔW`。

GPTQ 的对照目标为 `||Ŵ X - W X||_F²`，两端共用 X。**GPTQ 的 X 本身也可以来自之前已量化的层，不能把 GPTQ 简化成“完全不接触量化轨迹”；差异在于目标端是否保留独立浮点路径 X̃。** Introduction l.75-83 明确说明这一点。[P02] Eq.(4) 下方明确说 `X̃-X` 可以同时来自 activation quantization 和 previous-layer weight quantization。（[P03]，l.224-244）

Algorithm 2 给出了论文所声称的采集/执行过程（第16页，l.1221-1236）：

1. 每次只把一个未量化 block 搬入 GPU；关闭 activation quantization，用参考流 `X̃` 前向，保存这个 block 各层的浮点输入，并推进参考 block 输出。
2. 若 AQ=True，开启 activation quantization；从量化流 `X` 对该 block 前向，采集当前待量化层的输入，计算 H 和交叉项。然后量化此层权重；后续层采集会受此前已量化层影响。
3. 完成该 block 后，用量化 block 推进 `X`，保留它与参考流的差别，block 移回 CPU。参考输入可放 CPU，使用时加载并及时释放；不要求同时保留两套 GPU 模型权重。[P16][P17]

这证明的是**论文算法描述**，不是已验证的代码 hook 时机。它处理同一校准样本的逐层传播，不等于已经研究扩散采样中 latent/scheduler 的递归轨迹漂移，也没有给出图像 DiT 的 prompt、timestep、CFG branch 配对策略。当前 I2 则从已有捕获行构造 `xs`，再逐视图执行 `nvfp4(x, outer='unit', round_scale_first=False)`，没有在这个脚本中重跑上游量化模型（本地代码 l.160-165）。因此当前原型只能据此声称本层 activation 量化补偿，不能声称捕获了上游量化轨迹。[I2S]

**更新、Hessian、交叉项和近似边界。** 单输出行记 `r = w(X̃-X)`，令 `H=XXᵀ`、`G=H⁻¹`。严格说平方损失的二阶导为 `2H`，论文把省去常数的 Gram 称 Hessian。指定第 q 个权重落到 `ŵ_q` 后，Eq.(9) 为

`Δw = ((ŵ_q-w_q)/G_qq) G_q,: + r Xᵀ G_−q`，

其中 `G_−q = G - G_:,q G_q,: / G_qq`，在原维度中把该行/列消为零，或等价地在删去维度后的子空间求逆，**不是直接取原 G 的子矩阵**。第一项是 GPTQ/OBS 式舍入误差传播；第二项使用浮点与量化输入的残差。Eq.(10) 的局部损失还包含交叉项：

`L_q = d²/G_qq + rrᵀ - rXᵀG_−qXrᵀ - 2d(rXᵀG_:,q)/G_qq`，`d=ŵ_q-w_q`。

它说明只用量化误差大小或 Hessian 对角不能完整表示 asymmetric 目标。附录 A.1 给出约束解和损失推导（第13-14页 Eq.(19)-(30)）。这里的“optimal”是给定局部约束下连续剩余变量的解，**不是整个离散模型的全局最优保证**。[P03][P13][P14]

高效 GPTAQ 并不逐步完整重算上述 r 并挑选最优 q，而是实施四项改变：[P04][P05]

| 环节 | 论文实际规定 | 对解释的限制 |
| --- | --- | --- |
| 列顺序 | 第4页改成所有输出行共享列顺序，默认从首列到末列；vision 与主文 weight-only 设置又使用按 H 对角排序的 act-order | 不是每一步按 Eq.(10) 全局挑选权重；排序后可再顺序处理 |
| 残差分解 | `ΔX=X̃-X`，`R_out=WΔX=Σ_q W_:,q ΔX_q,:`；Eq.(14) 每步针对当前 q 的分量求约束更新 | Eq.(14) 是逐神经元子问题；本轮没有把这种分解视为对 Eq.(4) 全局离散最优的证明 |
| 预计算 | `C=ΔX Xᵀ`，`(H+λ₁I)⁻¹=LLᵀ`，`P=((CL)⊙M_U)Lᵀ`，`M_U` 为严格上三角 mask | C 一般非对称，不能用 `ΔXΔXᵀ` 或 `X̃X̃ᵀ` 替代；L 为下三角逆 Hessian Cholesky 因子 |
| 逐列与 lazy batch | `Q_:,j=quant(W_:,j)`；`E_:,j=(W_:,j-Q_:,j)/L_jj`；当前 block 后续列更新 `W ← W - E_j Lᵀ_j,: + W_:,j P_j,:`，block 外再批量更新 | 已修改的连续 W 继续进入后面的 quant；与从一整套合法码开始、逐坐标枚举并保持完整输出残差的 I2 路径不同 |

Eq.(15) 第二项是 `W_:,q ΔX_q,: X_:,q:ᵀ H̃⁻¹_−q`，可提前把与权重无关的部分放入 P。P 严格上三角，已冻结坐标不会被这个项重新修改。附录 A.2/A.3 证明的是消元后逆阵与 Cholesky 子块的关系，以及 P 的向量化恒等式（第14-15页）；它们没有把所有量化决策证明为全局最优。Algorithm 1 中 W 的 block 缓存/更新前后取值需以源代码核实，本轮不能推断实际缓存细节。[P05][P14][P15]

**正则与 grid。** Algorithm 1 写 `H+λ₁I`；第6页规定一般 damping 为 H 对角平均值的 1%，vision 设 10%。这是对曲率求逆的稳定化；Eq.(4) 没有显式全程固定中心的 ridge 项，不能直接把论文 damping 数值当成 I2 的 ridge。I2 明确优化 `||Xq Qᵀ-X_ref R_wᵀ||²/N + λ||Q-R_w||²`，`λ=ridge·mean(diag(XqᵀXq/N))`，中心固定为原未量化残差 `R_w=W-lowrank`。[P05][P06]（[I2C]，l.19-28、58、65-97）

论文 Algorithm 1 仅调用 `quant(W_:,j)`；§5.1 说明权重 clipping 通过 MSE 搜索，默认 per-channel asymmetric；没有在所读 PDF 中交代搜索网格、scale/zero-point 何时重新估计、每个 group 是否动态更新。故能确认量化格式和量化算子的角色，**不能确认官方代码在整层所有更新中冻结同一组 scale**。推导中给定落点的剩余连续更新并不依赖等距码本，因此换成合法 E2M1 投影在代数上有自然入口；这不自动证明离散选择策略、非均匀 scale 舍入、数值稳定性或性能都能照搬。I2 的 block16 E4M3 scale 与 outer scale 是实际冻结张量，候选为 `scale·outer·{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`，共15个不同值（正负零数值合并），源码对此有显式合法性检查。（[I2C]，l.43-56、75-94、107-118）

**实验范围与设置。** 论文评估分类与语言模型，不包含 diffusion/DiT、FID、ImageReward、CLIP、LPIPS 或原生 Blackwell NVFP4 实验。以下 accuracy 均越高越好，perplexity 越低越好；它们不能与图像生成指标直接比较。[P06][P07][P08][P16]

| 实验 | 模型与量化 | 校准/关键配置 | 指标和主要 baseline |
| --- | --- | --- | --- |
| 主表 vision | DeiT-S、DeiT-B；W4A4、W2A4 | ImageNet train 128 图；权重 per-channel asymmetric，activation per-token asymmetric；activation clipping ratio 0.9；权重 MSE clipping；act-order；damping 10% | ImageNet accuracy；PTQ4ViT、APQ-ViT、PD-Quant、RepQ-ViT、GPTQ |
| 主表 LLM | LLaMA2 7B/13B/70B，LLaMA3 8B/70B；W4A4、W2A4 | WikiText2 train 128×2048 tokens；默认 per-channel W/per-token A asymmetric；QuaRot applied to RTN/GPTQ/GPTAQ；常规 damping 1% | WikiText2 PPL；OmniQuant、QLLM、DuQuant、QuaRot、QuaRot+GPTQ；W4A4 增加六任务均分与 SpinQuant 组合 |
| 主文 weight-only | LLaMA3-8B-Instruct、LLaMA2-7B/13B；3-bit W、无 A 量化 | symmetric/no zero-point，group128，act-order；C4 128 examples；该表未写使用 QuaRot，不能擅自加上；未在这段单独明确样本长度 | WikiText2/C4 PPL；PiQA、ARC-E/C、HellaSwag、Winogrande、BoolQ、OBQA、SiQA 八任务；AWQ/GPTQ |
| huge models | EVA-02、LLaMA3.1-405B；W4A4 | 声称单 A100、逐 block 校准；EVA-02 具体 checkpoint/参数量、分辨率与 huge-model 独立数据细节未充分给出 | ImageNet accuracy / WikiText2 PPL；RTN、GPTQ |
| 附录 weight-only | LLaMA2/3，W2/3/4A16 | per-channel asymmetric；QuaRot+GPTAQ；不要与上面 group128 symmetric 3-bit 表混为一套设置 | WikiText2 PPL；AWQ、OmniQuant、QuaRot、QuaRot+GPTQ |

以上是整数位宽/常规 symmetric 或 asymmetric 量化设置；没有 E2M1、E4M3 block scale、FP4 packed layout/native kernel 的证据。模型规模按文中已给型号/参数数列出，未另行推定 DeiT 或 EVA 的参数量。Main LLM 六任务是 PiQA、ARC-E、ARC-C、HellaSwag、Winogrande、BoolQ。SpinQuant 的 learned rotations 使用官方 checkpoints；GPTAQ 校准本身 finetuning-free，但 **SpinQuant+GPTAQ 整体不属于 finetuning-free pipeline**，表2也将其标为否。§5.1 默认 GPTQ 使用 W→A、GPTAQ 使用 A→W；表6另外隔离顺序，不能把主表全部差异只归因于某一项更新。（[P06]，l.463-480）（[P07]，l.553-565）（[P08]，l.605-647）

论文未充分报告 clipping 搜索候选/选择集、随机种子、多次校准方差、与所有外部 baseline 完全匹配的选择预算；本轮无源码可补全。不同语料训练 split 的校准与 PPL 评测不能解释为已做 diffusion prompt 之外的泛化验证。没有发现多种校准样本数/覆盖或 damping 强度的系统消融。

**主结果、正负证据与作者主张的范围。** 下列数值按各自表格报告，不能跨表拼接不同基线。[P06][P07][P08][P09][P16]

| 来源/比较 | GPTQ → GPTAQ | 能支持什么/不能支持什么 |
| --- | --- | --- |
| 表1，DeiT-S/B W4A4 | 71.9→72.8 / 77.7→78.4 accuracy | +0.9/+0.7 个百分点；仍低于 FP16 79.8/81.3 |
| 表1，DeiT-S/B W2A4 | 38.4→46.8 / 61.0→62.2 | 很低位宽下有改善，但 DeiT-S 距 FP16 仍很远；RepQ-ViT* 为 0.23/0.30，* 是作者实现 |
| 表1，QuaRot LLaMA3-8B/70B W4A4 | PPL 7.80→7.37 / 9.44→6.93 | 均改善；不能当作 native FP4 结果 |
| 表1，QuaRot LLaMA3-8B/70B W2A4 | PPL 102→17.9 / 444→39.1 | 强恢复信号，但仍显著高于本表 FP16 6.14/2.85；“不崩溃”不等于无损 |
| 表1，QuaRot LLaMA2-7B/13B/70B W2A4 | 32.6→11.2 / 15.5→8.57 / 6.68→5.64 | 改善幅度随模型变化；作者所谓约20%-90% PPL 降幅是特定 W2A4 比较 |
| 表2，QuaRot LLaMA3-8B/70B W4A4 | 六任务均分 67.1→69.6 / 62.4→69.1；PPL 7.80→7.36 / 9.44→6.94 | +2.5/+6.7 个百分点；表2的 PPL 与表1略有差别，原样保留 |
| 表2，SpinQuant LLaMA3-70B | 均分73.9→77.7；PPL6.14→5.00 | 可结合 learned rotation；但旋转训练成本不能省略 |
| 表3，group128 W3，LLaMA3-8B-Instruct | GPTQ 9.04/14.01/62.5 → GPTAQ 8.86/13.84/63.8（Wiki2/C4/Avg） | 两语料 PPL 与八任务均分都改善；AWQ 均分61.3 |
| 表3，group128 W3，LLaMA2-7B | 6.88/14.02/57.8 → 6.59/8.39/59.1 | C4 改善较大，不能从此推算图像质量 |
| 表4，EVA-02 W4A4 | accuracy 86.48→88.30，FP16 90.05 | 比 GPTQ +1.82pp；仍有1.75pp缺口 |
| 表4，LLaMA3.1-405B W4A4 | 表格 PPL5.82→3.48，FP16 1.44 | 正文另写4.32，存在未解决冲突；不得择优只报3.48 |
| 表7，QuaRot W2A16，LLaMA2-7B | PPL20.7→9.02，FP16 5.47 | 无本层 A 量化仍改善，支持上游 W 误差也值得补偿 |

反例/边界必须保留。表2 QuaRot LLaMA2-13B 的 Winogrande 从70.4降到70.1，LLaMA2-70B 的 ARC-E 从79.7降到79.0；SpinQuant LLaMA2-7B 的 HellaSwag 从73.1降到72.9。表3 LLaMA2-7B 的 Winogrande 67.6→65.7、BoolQ72.4→72.2、OBQA41.2→40.2；LLaMA2-13B 的 PiQA79.7→79.6、OBQA43.8→43.2。改善均分并不意味着所有任务占优。表2部分 OmniQuant/QLLM 缺 BoolQ，Avg 不能默认解释为同样六项都有测量；主要判断应优先用同设置 GPTQ/GPTAQ 成对比较。

PDF 内部还有两类数值不一致：表1 LLaMA3-8B/70B 的 FP16 PPL 为6.14/2.85，表2为6.44/3.32，文中没有在相邻段充分解释；表4的405B GPTAQ为3.48，而 §5.4 正文写4.32并说比5.82降2.3，算术也不匹配（表格差2.34，正文差1.50）。这些是已视觉核对的原文差异，不是文本抽取导致；未取得代码/日志或作者勘误，不能自行裁定哪个值正确。（[P06]，l.425-436）（[P07]，l.500-536）（[P08]，l.594-647）

**消融与成本。** 表5在 QuaRot LLaMA3-8B W4A4 上报告：RTN=9.91 PPL/65.5 Avg，只有 GPTQ 项=7.80/67.1，只有 P 项（GPTAQ′）=7.97/69.0，两项=7.36/69.6。P 项单独在 PPL 上逊于 GPTQ、在 Avg 上更好；二者组合最好，说明两种指标与两个校准项不能互相代替。这个实验并没有单独隔离“上游误差”和“本层 activation 误差”，因为 ΔX 可同时含两者。（[P08]，l.594-639）

表6是重要的公平性控制。LLaMA3-8B 的 GPTQ W→A=7.80/67.1、A→W=7.78/68.6；GPTAQ W→A=7.68/69.2、A→W=7.36/69.6。与相同 A→W 的 GPTQ 比，GPTAQ 仍改善；但主表 Avg 的+2.5pp缩为同顺序比较的+1.0pp。LLaMA2-7B 的对应四组是6.00/67.2、6.00/67.5、5.95/67.7、5.85/68.1。论文“GPTQ 的 PPL 不受顺序影响”应理解为这两模型中影响很小，8B 实际7.80与7.78并非严格相等。GPTAQ A→W 中 ARC-C44.8也低于其 W→A的45.8，不应声称顺序改变使每项单调改善。（[P09]，l.652-663、701-722）

表2离线 GPU hours 包含旋转预处理（加号左）与量化（右），按一张 A100 GPU-hours 口径报告；正文注明 SpinQuant 实际用8张A100。QuaRot+GPTQ→GPTAQ：7B/8B 为0+0.2→0+0.3；13B为0+0.4→0+0.5；70B为0.1+1.8→0.1+2.7。GPTAQ 量化部分分别增加约50%、25%、50%，不能概括为“无额外离线成本”。SpinQuant 在 LLaMA3-8B 为4.0+0.2→4.0+0.3，在70B为28+1.8→28+2.7；“类似训练方法效果而更省时间”只在具体组合成立，不能从某个7B例子推广成全模型等效。[P07]

第9页 Fig.4 是**算法局部 benchmark**：A100、PyTorch2.4.1-cu12.4，假设 C=`ΔXXᵀ` 和 L 已经算好，n=1024到16384；作者报告向量化 P 用时小于1ms、相对逐行实现快超过10⁴；较小层更新额外时间低于10%，较大层声称约30%-40%。图中最大 n 的条形目测更接近约3.1→4.4秒，精确原始值未给，不据图像读数改写论文的定量结论。这些数字不包括全部输入捕获/Gram/Cholesky/搜索，也不等于端到端校准或在线推理加速。（[P09]，l.665-695、724-731）

附录C说额外保留 P（n×n）与临时参考输入 X̃，后者规模 O(nkl)，LLaMA2-7B block 临时约12GB，可 offload CPU；仅一个模型 block 在 GPU。表9 B=128，q/k/v/o-proj 的校准矩阵内存0.13→0.16GB，up/gate0.29→0.32GB，down0.48→0.70GB。表9不是完整模型峰值显存，也没有包含上面的全部参考输入临时开销。[P16][P17]

P/H/X̃ 是离线校准量；Algorithm 1/2 没有要求推理时额外跑一个误差补偿分支。但论文没有展示本项目所需的 native NVFP4 kernel、在线 throughput/latency、部署显存或图像生成成本实测。QuaRot/SpinQuant 本身涉及的在线变换应与共同 baseline 一起计入，不能把“GPTAQ 的额外参数更新在离线”扩大成“整个部署完全零开销”。

**源码获取与核验缺口。** 官方地址由 landing l.223 再确认：[Intelligent-Computing-Lab-Yale/GPTAQ](https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ)。本轮执行只读目的的浅克隆：

`git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 clone --depth 1 https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ.git papers/followup_20261206/asymmetric/gptaq_repository`

返回 exit128，`Couldn't connect to server`。用同代理的限时 curl HEAD 再查为 curl(7)连接失败；直连 `--noproxy '*'` 为 curl(6) `Could not resolve host: github.com`。未创建成功的 repository；**HEAD=null、源文件哈希为空，不能给出源码行号或声称已静态核对官方实现**。未申请突破网络限制，未安装依赖、未下载模型，未运行第三方脚本。

| 核验问题 | 本轮能确认的论文证据 | 官方源码结论 |
| --- | --- | --- |
| 更新公式/符号/批处理 | Eq.(9)/(15)/(17)、Algorithm 1 与附录推导 | 未核实；尤其 W 的更新前后缓存、三角方向、damping、dead channels 处理 |
| X̃/X 的收集 | Algorithm 2 明确双输入流、先浮点参考、后逐层量化 | 未核实 hook 是否取量化器之后输入、sample 对齐、残差路径/attention hook 细节 |
| grid 是否真正固定 | quant 调用，per-channel/per-group 配置和 MSE clipping | scale/zero-point 更新时机、act-order 与分组交互、量化落点实现均未知 |
| native NVFP4 或模拟后端 | 论文使用常规整数设置，未展示 native NVFP4 | 不能判定仓库是否仅 fake quant、是否另有 packing/kernel/backend；不能以下载失败推断“源码不支持” |
| paper-code 对应版本 | 正式会议 PDF 已固定 hash | 未取得 HEAD，不能假定今日 main 等于论文版本 |

**与 I2 的重叠、差别和后续控制。** 在本项目行样本记法下，当前 I2 为 `min_Q ||Xq Qᵀ-X_ref R_wᵀ||²/N + λ||Q-R_w||²`。忽略正则且冻结低秩分支的抵消条件成立时，把 GPTAQ 的 `X→Xqᵀ`、`X̃→X_refᵀ`、`W→R_w`，目标直接对应。这已经排除了把“实际 Xq 补偿”本身当作尚无直接近邻的主张。[I2C][P03]

从这个 I2 目标直接求连续驻点，可得 `Q(Hq+λI)=R_w(X_refᵀXq/N+λI)`，其中 `Hq=XqᵀXq/N`。所以它也隐含使用 `D=(X_ref-Xq)ᵀXq/N` 这一误差-输入交叉统计，而非仅用 activation 噪声方差；当前代码以完整输出残差维护它的作用，无须显式存整张 D。这是本轮对已给目标的代数展开，不是新实验或新贡献证明。

| 原则/实现 | 已有重叠或当前差别 | 对贡献判断的影响 |
| --- | --- | --- |
| 浮点输出教师 + 实际量化输入 | GPTAQ Eq.(4)直接包含；上游 W 与 A 误差也在范围内 | 这是既有通用原则，不能靠本地 MSE 改善重新宣称提出 |
| 二阶矩与误差交叉项 | GPTQ 使用输入 Gram；GPTAQ 增加 `(X̃-X)Xᵀ` 和 P | 仅“加入输入二阶统计/误差补偿”不足以区分新颖性 |
| 有限合法码搜索 | 当前 I2 对固定 E2M1 网格枚举全部15值，保留完整输出残差；GPTAQ 高效算法连续更新未量化列并调用 quant | 是求解策略差别；逐坐标最小化有限集合是通用优化方法，不能自动视为新理论 |
| 格式与结构 | I2 固定 block16 E4M3/outer scale、低秩/smoothing；GPTAQ论文没有低秩混合分支或该格式 | 必须测格式相容、真实打包与 native 执行；“换格式能跑”本身不预判为论文贡献 |
| 输入覆盖 | 当前 I2 local quantization；GPTAQ 论文有逐层量化路径 | 若后来采集真实上游量化输入，这是必要完整性进展；不能称新提出累计误差补偿 |
| Qronos | 本轮没有独立核查 Qronos PDF/源码 | 让主代理对齐其精确目标、残差近似、正则/求解器与误差路径后再下结论；本报告不声称 GPTAQ 与 Qronos 完全等价或覆盖彼此 |

一个低秩目标构造问题需要单独验证，不能用当前 local 假设外推：设固定低秩矩阵 `L_r=up·down`，参考输出 `Y_ref=X_ref(R_w+L_r)ᵀ`；若 student 低秩分支实际消费上游量化模型的量化前输入 A_s，则 residual 分支应拟合

`Xq Qᵀ ≈ Y_ref - A_s L_rᵀ = X_ref R_wᵀ + (X_ref-A_s)L_rᵀ`。

只有 `A_s=X_ref` 或相应低秩贡献确实相消时才退化成现有 `X_ref R_wᵀ` 目标。更一般时应直接减去部署中 student 低秩支路实际输出，并计入固定 bias/数值路径。这是从混合结构推导出的待验证实现条件，不是 GPTAQ 的现成 DiT 结论，也不是本轮验证出的新方法有效性。

后续实验建议仅供主代理整合，**本轮未执行或修改任何 goal/冻结计划**：

1. **加入格式匹配的 GPTAQ 近邻控制。** 在相同实际 smooth/down/up、permutation、block/outer scales、初始 baseline code、保护层、native 导出路径下，实现并注明“GPTAQ adapted to fixed-grid NVFP4 residual branch”。保留原生 E2M1 可行集合；不能拿 per-channel INT4 的结果直接当同格式控制，也不能把 SVD+普通 GPTQ 当作覆盖了 GPTAQ。官方代码尚不可得时，paper-based reimplementation 必须单独标记，不能假称官方复现。
2. **拆开两个问题：目标消融与算法比较。** 同一坐标求解器/码集合/初始状态/固定实际 λ 下切换目标，分别比较未量化参考输入的 symmetric 重构、量化路径输入两端相同的 symmetric 重构、量化输入对浮点目标的 asymmetric 重构；GPTQ 与 GPTAQ 则另列为求解算法比较。damping 与以 R_w 为中心的显式 ridge 不能仅按同名百分比视为等价；所有增强过的 baseline 和原始设置分开标注。
3. **分别隔离本层 A 误差与上游传播。** 先用相同已有捕获行比较 local A 量化；另一个实验因素才引入由逐层量化 student 产生且与浮点参考配对的输入。进一步的 diffusion rollout 漂移要记录相同 prompt/seed/timestep/branch 的真实来源，并检查低秩目标条件；不能以普通 teacher 轨迹上补一层 quantizer 替代。
4. **控制数据与选择机会。** 沿用覆盖审计的要求，匹配训练逐行 multiset/重复权重、prompt/step/branch 分布、token和独立prompt预算，固定实际张量而非只固定超参名。I2 mixed 曾同时从部分4个 prompt/step 组合扩到160个并增加行数；text K 的4096行有大量位置重复，两个验证视图还共享样本。五个 ridge 候选、worst-view 选择与 baseline fallback 必须让控制享有可比机会，或明确计入额外选择预算。（[COV]，l.13-39）
5. **质量与成本共同判断。** 记录捕获双流、统计矩阵、求解、搜索/回退的离线时间与 CPU/GPU 内存；在线必须同原生路径。层 MSE、BF16 配对保真度、独立生成 FID/偏好指标分开报告。现有 I2 的 new96 LPIPS/PSNR 正信号、IR 区间跨零及 FF-only 128 回落仍应保留；本轮没有新增生成证据。（[I2E]，l.36-39）

这些控制能检验在 native NVFP4/低秩/扩散数据条件下，特定求解器或结构处理是否带来稳定、可归因、成本合算的增量。若同预算 GPTAQ 已取得相当效果，应将 I2 定位为既有 asymmetric calibration 原则的应用/实现；若仍有差异，再用机制与独立结果说明差异来源。当前证据既不支持把格式适配直接判成贡献，也不支持提前否定所有可能的新增价值。

**精确定位索引。** 下列链接跳到本地文本起始行，范围以文字列明；对应扫描页在 JSON 中逐一记录。源码链接仅指本项目 I2，不是未取得的 GPTAQ 源码。

| 引用 | PDF页/文本行或本地文件行 | 内容 |
| --- | --- | --- |
| [PM] | manifest 与 gptaq.html l.120-148、223 | 官方来源/版本/软件链接 |
| [P02] | 第2页 l.75-99 | GPTQ 输入可来自量化前层、论文贡献声明 |
| [P03] | 第3页 l.172-244 | Eq.(4)-(10)、误差来源 |
| [P04] | 第4页 l.250-330 | 顺序、完整残差代价、分解 |
| [P05] | 第5页 l.335-415 | Algorithm 1、Eq.(14)-(18) |
| [P06] | 第6页 l.423-494 | 表1、设置/数据、damping |
| [P07] | 第7页 l.500-566 | 表2、模型/任务、GPU hours |
| [P08] | 第8页 l.573-647 | 表3-5、weight-only与huge设置 |
| [P09] | 第9页 l.652-731 | 表6、Fig.4、顺序消融、局部耗时 |
| [P13] | 第13页 l.876-977 | 附录A.1约束解 |
| [P14] | 第14页 l.982-1109 | loss推导、Cholesky lemma起始 |
| [P15] | 第15页 l.1115-1216 | P融合恒等式、附录weight-only设置 |
| [P16] | 第16页 l.1221-1276 | Algorithm 2、表7、参考流内存 |
| [P17] | 第17页 l.1281-1304 | offload、表8-9 |
| [I2C] | discrete_residual.py l.19-28、43-118 | 本项目固定码、正则、残差坐标更新 |
| [I2S] | refine_residual_codes.py l.32-58、160-179、202-206 | 本项目 local Xq、采样/选择/固定状态 |
| [I2E] | IDEA_EVIDENCE_INDEX.md l.36-39 | 既有I2结果及边界，本轮未复跑 |
| [COV] | CALIBRATION_COVERAGE_FOLLOWUP.md l.13-39 | 覆盖/重复/选择预算边界 |

[PM]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/manifest.json
[P02]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:75
[P03]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:172
[P04]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:250
[P05]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:335
[P06]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:423
[P07]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:500
[P08]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:573
[P09]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:652
[P13]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:876
[P14]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:982
[P15]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:1115
[P16]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:1221
[P17]: /home/agiuser/ycy/blackwell-diffusion/papers/followup_20261206/asymmetric/gptaq.txt:1281
[I2C]: /home/agiuser/ycy/blackwell-diffusion/src/blackwell_quant/discrete_residual.py:19
[I2S]: /home/agiuser/ycy/blackwell-diffusion/scripts/refine_residual_codes.py:160
[I2E]: /home/agiuser/ycy/blackwell-diffusion/notes/IDEA_EVIDENCE_INDEX.md:36
[COV]: /home/agiuser/ycy/blackwell-diffusion/notes/CALIBRATION_COVERAGE_FOLLOWUP.md:13
