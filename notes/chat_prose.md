# 5090投稿选题研究

**Date**: December 5, 2026 at 11:21 PM
**Turns**: 32
**Source**: [ChatGPT Chat](https://chatgpt.com/c/6b13a7a7-8594-83ec-aca8-f9cc9c0ec55e)

---

## Turn 1

### 👤 Wilson

我有一张5090 ，想要投稿ICML2027 ，你能找一下2026年一整年AI顶会上以5090作为算力优势（依赖它的 blackwell 架构的这个卡不是所有组都有的）做出的优秀工作吗？我想要凸显我的算力优势，做点不是烂大街的东西，有意义的东西，适合ICML这种会议的。

### 🤖 Chatgpt

# 单张 RTX 5090 冲击 ICML 2027：研究机会分析

我检索了 2026 年 ICLR、ICML、CVPR、ACL、NeurIPS 的相关工作，发现了一条很值得关注的研究路线：

**利用 Blackwell 新增的原生低精度计算能力，研究低精度计算如何改变机器学习算法本身，而不仅仅是如何加速已有算法。**

2026 年已经有多篇顶会论文验证了这条路线的可行性，覆盖 LLM 预训练、强化学习、推理、Attention、Diffusion Model 和视频生成。尤其有一些论文直接使用 RTX 5090 验证核心贡献。

## 一、你真正拥有的算力优势

| 硬件能力 | RTX 3090 | RTX 4090 | RTX 5090 |
|---|---:|---:|---:|
| 架构 | Ampere | Ada | **Blackwell** |
| 显存 | 24 GB | 24 GB | **32 GB** |
| 显存带宽 | 936 GB/s | 1008 GB/s | **1792 GB/s** |
| 原生 FP8 Tensor Core | 不支持 | 支持 | 支持 |
| 原生 FP4 Tensor Core | 不支持 | 不支持 | **支持** |
| Tensor Core | 第三代 | 第四代 | 第五代 |

数据来自 NVIDIA 官方规格。

<card gap={2}>
相对于 RTX 4090 的硬件优势

**{d.name}**
<spacer/>
{(d.b/d.a).toFixed(2)}×

4090

{d.a} {d.u}

5090

{d.b} {d.u}

峰值 AI TOPS 采用厂商统计口径，不代表实际训练加速倍数。
</card>

最重要的不是显存增加了 8 GB，也不是普通 BF16 训练快了一些，而是 **NVFP4、MXFP4 等原生低精度矩阵计算能力**。

即使其他研究组有很多 A100、A800、H100，它们也不具备 Blackwell 的原生 FP4 Tensor Core。当然，其他 Blackwell GPU 同样具备相关能力，因此你的优势是能够低成本、高频率地进行真实硬件实验，而不是算力总量超过大实验室。

这意味着你应该优先研究 FP4 使能的新算法，而不是跟别人竞争传统 BF16 的 Scaling Law。

## 二、2026 年值得重点参考的顶会论文

我将这些论文分为两类：直接在 5090 上验证硬件相关贡献的论文，以及利用 Blackwell 低精度特性、值得迁移到 5090 上研究的论文。两者不能混为一谈。

### A 类：直接使用 RTX 5090 验证核心贡献

| 论文 | 会议 | 核心创新 | 实验结果 |
|---|---|---|---|
| [Attn-QAT](https://proceedings.mlr.press/v306/zhang26eq.html) | ICML 2026 | 解决 FP4 Attention 的反向传播稳定性问题 | 5090 上比 SageAttention3 快 1.5×  |
| [Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b87bb4f6346d727b265088235e5bc389-Abstract-Conference.html) | ICLR 2026 | 针对 FP4 数值格式重新设计 GPTQ 和微旋转算法 | 5090 上最高 6× 算子加速、4× 端到端加速  |
| [ARCQuant](https://aclanthology.org/2026.acl-long.388/) | ACL 2026 | 利用额外残差通道补偿 NVFP4 量化误差 | 在 5090、RTX PRO 6000 上验证，最高 3× 加速  |
| [Light Forcing](https://github.com/chengtao-lv/LightForcing) | ICML 2026 | 自回归视频生成的分层稀疏 Attention | 5090 单卡达到 27.4 FPS，组合优化约 3× 加速  |

其中前三篇真正利用了新型低精度硬件的特点。Light Forcing 不依赖 Blackwell，也能在 A100、H100 上运行，但它展示了如何利用单卡高性能推理开展有价值的视频生成研究。

### B 类：利用新型低精度计算进行算法创新

| 论文 | 会议 | 研究贡献 |
|---|---|---|
| [QeRL](https://github.com/NVlabs/QeRL) | ICLR 2026 | 将量化噪声转化为 RL 探索能力 |
| [Quartet II](https://proceedings.mlr.press/v306/panferov26a.html) | ICML 2026 | 改善 FP4 训练中的无偏梯度估计 |
| [TetraJet-v2](https://proceedings.mlr.press/v306/chen26cl.html) | ICML 2026 | 解决 FP4 权重震荡和异常值问题 |
| [FourTune](https://proceedings.mlr.press/v306/xue26i.html) | ICML 2026 | Diffusion Model 的 W4A4G4 后训练 |
| [ReQAT](https://proceedings.mlr.press/v306/lee26an.html) | ICML 2026 | 解决 FP4 对 LLM 推理能力的破坏 |
| [DeltaQuant](https://openaccess.thecvf.com/content/CVPR2026/html/Li_DeltaQuant_4-bit_Video_Diffusion_Models_with_Spatiotemporal_Delta_Smoothing_CVPR_2026_paper.html) | CVPR 2026 | 利用时空冗余降低视频模型的量化误差 |
| CPA | NeurIPS 2026 | 解决 FP4 RL 中高低精度策略不一致的问题 |
| ReSET | NeurIPS 2026 | 基于推理步骤的熵动态调整低精度模型的采样温度 |

这些是我目前检索到的高相关代表性论文，并非所有 2026 年顶会论文的穷尽清单。B 类论文也不意味着作者全部使用单张 5090 完成了训练。

## 三、最值得学习的五篇论文：它们是怎么把硬件优势变成 ICML 贡献的？

**1. QeRL — ICLR 2026**

原本量化只是为了降低显存占用。作者发现量化噪声能够增加 policy entropy，促进 RL exploration，进而设计了 Adaptive Quantization Noise。

7B 模型在 rollout 阶段相对 QLoRA 加速超过 1.5×，同时实现更快的 reward 增长。

**值得学习：将数值误差转化成算法收益。**

[代码仓库](https://github.com/NVlabs/QeRL) · [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a15a2ece7f0663d1ba7db91103ac61c9-Abstract-Conference.html)

**2. Attn-QAT — ICML 2026**

作者发现，FP4 forward 与高精度 Flash Attention backward 的直接组合会导致训练不稳定。因此重新设计了反向传播过程中 Attention Score 的重计算方式。

**值得学习：从低精度计算引起的数学不一致性中寻找创新。**

[论文](https://proceedings.mlr.press/v306/zhang26eq.html)

**3. Quartet II — ICML 2026**

作者提出 MS-EDEN，针对 Microscaling 格式改善无偏梯度估计，将量化误差降低至 Stochastic Rounding 的一半以下，算子相对 BF16 最高加速 4.2×。

**值得学习：将硬件相关问题抽象为数学优化问题。**

[论文](https://proceedings.mlr.press/v306/panferov26a.html)

**4. ReQAT — ICML 2026 Oral**

作者发现 FP4 对数字、运算符等低熵 token 的破坏，会沿推理链不断传播。因此针对这些关键 token 设计新的训练目标，而不是均匀地最小化量化误差。

**值得学习：研究不同计算单元对最终任务成功率的影响。**

[项目主页](https://aiha-lab.github.io/ReQAT/) · [代码](https://github.com/aiha-lab/ReQAT)

**5. FourTune — ICML 2026**

传统 LoRA 主要减少可训练参数量，而 FourTune 进一步优化权重、激活和梯度的计算精度，采用额外的数值稳定分支隔离异常值。

在 12B FLUX.1-dev 上，相对 BF16 LoRA，训练吞吐提高 2.27×，显存开销降低 2.25×。

**值得学习：重新设计生成模型的后训练范式，而不是单纯压缩模型。**

[项目主页](https://hanlab.mit.edu/projects/fourtune)

这五篇论文的共同研究范式是：

**新硬件提供新的计算原语**

Native FP4 Tensor Core

**现有算法的基本假设失效**

梯度偏差、误差传播、策略分布变化

**发现新的数学或学习机制**

分析问题并设计新的优化方法

**改善 Performance–Compute Pareto Frontier**

在相同计算预算下获得更好的模型性能

## 四、2026 年下半年出现的新机会

除了已经录用的论文，我还发现几篇最新预印本，对你制定 ICML 2027 研究计划甚至更加重要。

| 工作 | 时间 | 价值 |
|---|---|---|
| [PocketRL](https://arxiv.org/abs/2611.37942) | 11 月 27 日 | 单张 5090 实现 7B LLM RLVR |
| [TRACE](https://arxiv.org/abs/2610.07767) | 10 月 6 日 | FP4 rollout 与训练端的量化一致性 |
| [QCRL](https://arxiv.org/abs/2610.15675) | 10 月 11 日 | 通过 Offline RL 恢复低精度 VLA 的任务成功率 |
| [SANA-Robot](https://nvlabs.github.io/Sana/Robot/) | 11 月 | 4.5B WAM 实现 NVFP4 实时推理 |
| [HiFloat4 RL](https://arxiv.org/abs/2607.26515) | 7 月 29 日 | 全链路 FP4 强化学习及 rollout 误差补偿 |

### PocketRL 尤其值得你关注

<card gap={3}>
2026 年 11 月 27 日发布 · 尚未确认顶会录用
PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090

训练模型
7B

论文报告训练时间
7.3 h

持久训练显存
18 GiB
原来为 113 GiB

显存开销降低
84%

  [GitHub — dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl)
</card>

它意味着你可以在自己的 5090 上开展有一定规模的 LLM RL 算法实验，而不是只能在几百 M 的模型上验证想法。

虽然 PocketRL 本身并不依赖 Blackwell 的原生 FP4，但它可以成为你进一步研究 FP4 RL 的基础设施。

## 五、我建议你尝试的六个研究方向

结合你已有的 RL、Flow Matching、World Model 和具身 Model Infra 的研究积累，我会优先选择不需要从头训练大模型、能够高频进行实验，同时有明确算法问题的方向。

| 研究方向 | Blackwell 利用程度 | 单卡可行性 | 研究优先级 |
|---|---|---|---|
| 多精度 World Model Planning | 高 | 高 | S |
| 低精度 Test-Time Scaling | 高 | 高 | S |
| Flow Matching 的量化误差传播与修正 | 高 | 较高 | A |
| FP4 RLVR 的动态计算预算分配 | 高 | 较高 | A |
| 量化噪声驱动连续控制探索 | 中高 | 高 | A |
| FP4 Optimizer 与梯度估计 | 高 | 中 | B |

以下是我认为最值得投入的三个方向。

### Idea 1：Precision as a Planning Resource

**将数值精度作为 World Model Planning 中可动态分配的计算资源。**

假设我们使用一个 action-conditioned world model：

\[
\hat{s}_{t+1}=f_\theta(\hat{s}_t,a_t)
\]

在 MPC 中，我们需要采样大量候选 action sequence，再使用 world model 预测这些动作的未来结果。

传统方法对全部候选使用相同计算精度。但我们真正需要的并不是每条轨迹都预测得非常准确，而是最终选择正确的动作。

这两个优化目标并不等价。

<card gap={3}>
Multi-Fidelity World Model Planning
  [inline SVG illustration omitted]
概念架构。候选数量仅为实验设计示例，不是实测结果。
</card>

先尝试用 FP4 批量预测，再对重要候选使用高精度计算。

真正的算法创新可以来自以下问题：

- FP4 的轨迹预测误差是否会导致候选动作排序错误？
- 如何在不运行完整 BF16 world model 的情况下估计排序错误的概率？
- 应该提高哪些 candidate、哪些 rollout step 的计算精度？
- 随着候选数量增加，搜索收益与模型误差之间存在什么关系？
- 能否直接训练一个保持 action ranking 的低精度 world model，而不是最小化 feature reconstruction loss？

例如，构造一个 decision-aware loss：

\[
\mathcal L_{\mathrm{rank}}
=
\sum_{i,j}
\max\left(
0,\,
m-y_{ij}(J_4^j-J_4^i)
\right)
\]

其中 \(y_{ij}=\operatorname{sign}(J_{16}^j-J_{16}^i)\)，\(J\) 为轨迹代价。训练目标是让 FP4 保持高精度模型对候选动作的相对排序，而不是完全重建高精度模型的输出。

进一步可以根据估计误差区间，仅保留仍有可能成为最优解的候选进行高精度计算。

**这篇论文的主图应该是什么样的？**

<card gap={2}>
目标主图：固定 Planning Latency 下的任务成功率
  [inline SVG illustration omitted]
研究目标示意图，非真实实验数据。
</card>

实验可以从 DINO-WM 的 Push-T、Wall、PointMaze 开始，再考虑 V-JEPA 类模型或者 WAM，避免一开始就训练大型 world model。

[可参考的 DINO-WM 实验仓库及预训练权重](https://github.com/world-model-2026/dino-wm/)

这里需要优先测量 FP4 对实际 planner 的吞吐收益。小型 predictor 未必能充分利用 Tensor Core，而大型 WAM 更有可能体现你的硬件优势。

### Idea 2：Low-Precision Test-Time Scaling

**与其让模型更准确地生成一次，为什么不让低精度模型生成更多次，再选择正确结果？**

传统量化论文通常研究：

\[
\min_Q \mathbb E[\|f_Q(x)-f_{16}(x)\|^2]
\]

但对于存在 verifier、reward model 或 critic 的生成任务，我们真正需要优化的是：

\[
\max_{p,N}\ \mathbb E\left[\max_{i\leq N}R(y_i)\right]
\]

\[
\text{s.t.}\quad C(p,N)\leq B
\]

其中：

- \(p\)：生成精度。
- \(N\)：采样数量。
- \(C\)：实际计算开销。
- \(B\)：固定计算预算。

<card gap={3}>
交互实验：生成精度与采样次数的权衡
假设各次采样独立，并存在完美 verifier。

FP4 实测生成加速倍数（假设）
<spacer/>
**{speed.toFixed(1)}×**

BF16 单次生成成功率
<spacer/>
**{ph}%**

FP4 单次生成成功率
<spacer/>
**{pl}%**

BF16 采样次数
<spacer/>
**{n}**

BF16 · {n} 次采样
{high.toFixed(1)}%

FP4 · {nl} 次采样
{low.toFixed(1)}%

固定预算下，FP4 相对 BF16 的理论 Pass@N 差值：{low>=high?"+":""}{(low-high).toFixed(1)} 个百分点。
</card>

这个基础现象本身并不构成新颖论文。真正值得研究的是：

低精度生成会如何改变采样分布的多样性、正确答案的覆盖率，以及候选之间的错误相关性？能否根据当前候选的质量、verifier 的不确定性，动态分配 FP4、FP8 和 BF16 计算预算？

可以在三类任务上验证：

| 领域 | Generator | Verifier |
|---|---|---|
| LLM Reasoning | Qwen 系列模型 | 数学答案验证器 |
| Offline RL | Flow Matching Policy | Q-function |
| World Model | Action-conditioned Model | Goal cost |

如果能够找到跨领域都成立的计算精度分配机制，其通用性会很符合 ICML 的研究定位。

### Idea 3：Quantization-Aware Flow Matching

这个方向与你现有的研究背景最贴近。

Flow Matching 推理实际上在求解 ODE：

\[
\frac{dx_t}{dt}=v_\theta(x_t,t)
\]

使用 FP4 后，速度场变成：

\[
v_{\theta,4}(x_t,t)
=
v_{\theta,16}(x_t,t)+\epsilon(x_t,t)
\]

这里的量化误差不仅存在于单次网络 forward 中，还会通过 ODE 求解过程影响后续的输入状态。

我们可以研究：

- 哪些时间步的量化误差对最终生成结果影响最大？
- 数值积分误差和量化误差能否共同建模？
- 能否通过少量高精度 correction 消除多步低精度推理造成的累积误差？
- 能否训练一个对量化扰动具有更强稳定性的 velocity field？
- 对于 RL 中的 flow policy，能否只修正影响 Q-value 的速度场误差？

特别是最后一个问题。

如果低精度导致的动作误差落在 Q-function 不敏感的方向，那么它可能根本不需要修正。

一阶近似下：

\[
\Delta Q
\approx
\nabla_a Q(s,a)^\top\Delta a
\]

我们不一定需要最小化 \(\|\Delta a\|^2\)，而可以直接约束量化引起的 value degradation。

这就从普通的模型量化变成了 **Value-Aware Quantization for Generative Policies**。

你可以利用已有的 Flow Q-Learning 类 Offline RL pipeline，在 OGBench 上验证算法，再将方法扩展到较大的 diffusion policy，展示原生 FP4 的硬件收益。

需要注意的是，按 denoising timestep 动态调整量化精度已经有相关研究，所以仅提出 timestep-wise mixed precision 不够。任务价值引导的误差修正才是我认为值得验证的部分。

## 六、哪些方向现在不应该直接做？

| 方向 | 原因 |
|---|---|
| 普通的 FP4 LLM PTQ | MR-GPTQ、ARCQuant 等已经建立了很强的基线 |
| 直接将 QeRL 移植到另一种 LLM | 仅仅换模型不构成足够的算法贡献 |
| FP4 RL 的简单 KL 对齐 | NeurIPS 2026 CPA 和近期 TRACE 已研究类似问题 |
| 给 VLA 做普通 FP4 QAT | QuantVLA 和 QCRL 已经覆盖相关研究问题 |
| 单纯优化 WAM 推理速度 | SANA-Robot 已经展示 RTX 5090 上 115 ms 的 NVFP4 推理 |
| 从零预训练大型 LLM | 无法发挥你的相对算力优势 |

尤其是 SANA-Robot，其公开的端到端延迟值得参考：

<card gap={2}>
SANA-Robot 4.5B · RTX 5090

{d.n}

{d.v} ms

作者报告的每次请求端到端延迟。FP8 → NVFP4 的实际整体加速约为 1.17×。
</card>

这也说明，不能直接将 FP4 的理论算力优势当成端到端加速优势。好的研究应该利用实际 workload 的计算瓶颈。

## 七、ICML 2027 时间与实验策略

官方投稿时间已经公布。

<card gap={3}>

距离全文投稿
约 48 天

<spacer/>

2027 年 1 月 8 日
<spacer/>
投稿开放

2027 年 1 月 14 日 AOE
<spacer/>
摘要截止

2027 年 1 月 22 日 AOE
<spacer/>
**全文截止**

2027 年 5 月 3 日
<spacer/>
最终录用通知

[ICML 2027 官方日程](https://icml.cc/Conferences/2027/Dates)
</card>

你最多拥有约 1152 个理论 GPU-hours，完全可以做很多有针对性的实验。

| 时间 | 目标 |
|---|---|
| 12.05–12.10 | 配置 FP4 环境，验证真实算子吞吐和模型性能 |
| 12.11–12.20 | 并行尝试多个算法改动，寻找正向实验结果 |
| 12.21–12.31 | 集中算力攻克最有潜力的方向 |
| 01.01–01.10 | 扩展 benchmark、baseline 和主实验 |
| 01.11–01.22 | 补充消融、理论分析及论文写作 |

## 八、最终推荐

如果是我来使用这张 5090，我会围绕一个统一的研究命题展开：

**Precision as Compute: Adaptive Numerical Precision for Test-Time Decision Making**

核心不再是如何让低精度模型尽可能接近高精度模型，而是研究如何利用不同数值精度的计算成本差异，在固定计算预算下实现更好的决策。

我会先从 World Model Planning 和 Flow-based Policy Optimization 中寻找实验结果，再决定是否推广到 LLM Reasoning。这样既能利用你熟悉的 RL 和生成模型，又不会局限在已经非常拥挤的传统 LLM Quantization 赛道。

目前上述研究想法是基于文献提出的待验证假设，尚未完成全面查重和实机测试；我也没有假定所有 B200 的 FP4 kernel 都能直接运行在 5090 的 SM120 架构上。

**你的目标不应该是证明 5090 能把别人的算法跑得更快，而应该是证明原生低精度计算使一种更好的算法成为可能。** 这才是硬件优势转化为 ICML 算法贡献的关键。

<MemoryCite />

## Turn 2

### 👤 Wilson

按照下面的思路来制定研究计划：

首先你对共同研究范式 的概括是对的，你找的也全是 ICML 的文章，风格上是对的。不要尝试做一个非常宏大的主题。要这样做

1. 选定一个主题
2. 搜集所有同一个研究主题的顶会论文，近几年的，对他们的研究范式进行分析梳理，拆分模块并把每篇论文对应到模块上
3. 选择一个近期的，优质的baseline repo ，在它上面做代码迭代。
4. 你先根据之前对研究范式的模块化梳理，制定可尝试的idea，列出来，目标是绘制出论文的主图，不用考虑ablation 因为你不知道哪个idea能work。现在就是纯尝试阶段。

不要因为某一个模块已经有很多的研究你就不去做，其他人能做你也能做，你要吸取其他人的经验来帮助你。其他人能发paper你也能发，别怂别逃避，不用考虑截稿时间，跑实验的速度比你想象的要快。

### 🤖 Chatgpt

我建议选这个题目：**π₀.₅在机器人操作中，哪些动作块值得从NVFP4升到FP8？**

把实验限定在**一个模型、一个动作专家、两种原生精度**。视觉语言前缀固定。每次机器人拿到新观测时，算法决定这一次动作专家用NVFP4还是FP8。研究目标是：**在单张RTX5090相同的实测决策延迟下，提高闭环任务成功率。**

我会先在**FlashRT**上做，第一批跑**LIBERO-Long的双摩卡壶、杯子进微波炉、黑碗进抽屉**三个任务。最先试的三个方法是**按历史动作事件切精度、按同状态分支收益学习切精度、只针对真正执行的动作校准FP4**。这三条共享同一批数据，各自都能在论文主图上产生一个有意义的点。

[](sandbox:/mnt/data/)

##1.为什么选这个具体问题

FlashRT已经把起点推得很高。作者在5090上跑π₀.₅，双相机、无逐帧stateprompt，NVFP4配置从收到观测到输出动作的中位延迟是**8.75ms**。在LIBERO-10上，10个种子共5,000个episode，成功率是**93.32%**。论文报告的官方FP16参照是**92.4%**。因此，直接做“把π₀.₅量化到4bit，再恢复平均成功率”，连需要恢复的平均差距都没有建立起来。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2610.24349?utm_source=chatgpt.com))

但这两个平均数没有回答一个更有意思的问题。假设机器人正把杯子放进微波炉，再过五个控制步就会重新看图。**从此刻完全相同的机器人状态出发，仅改变这一次动作块的计算精度，有多少次会让最终结果从失败变成成功？又有多少次会反过来？**即使两种策略的总体成功率相同，这两个数量都可能很大。如果能在执行前分辨出其中一部分，就有机会超过两种固定策略。反过来，如果两种精度从同一状态出发几乎总得到相同结局，我们也能很快知道，应把精力转到动作校准或减少去噪步数上。

这正好利用了你的两项条件。**5090能在同一台机器上提供实际可部署的NVFP4和FP8路径；你熟悉的闭环机器人仿真能提供同状态、不同动作的任务结果。**前者给出多花一次计算究竟要多少毫秒，后者给出这笔计算究竟值不值。两者结合起来，才构成这里的算法问题。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com),[github.com](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2610.13516?utm_source=chatgpt.com))

##2.同一主题的论文，究竟在改哪些模块

我以**2024年至2026年12月5日**为范围，检索了机器人模仿策略、diffusionpolicy和VLA的**数值量化与闭环评估**。这里的量化指权重和激活的计算精度。动作tokenizer把连续动作编码成离散符号，解决的是另外一层问题。下面是我能核实会议身份、对这个题目有直接方法贡献或早期实验依据的主会工作。另把决定主图应如何比较的邻近论文列在后面。

这条线可以拆成五个模块：

1.**量化哪里**：主干、动作专家、某个矩阵，还是单次去噪求值。
2.**怎么判断重要性**：看激活异常值、教师动作变化、轨迹漂移，还是最终任务成败。
3.**怎么校准**：用哪些状态，优化哪个误差，把尺度或补偿施加到哪里。
4.**怎么分配计算**：位宽在部署前固定，还是每次看到新观测时重选。
5.**怎么验证收益**：离线动作误差、闭环成功率、目标算子时间，或整条策略的实际延迟。

###已核实的会议论文

|论文|对应模块|它真正做了什么|我们从中拿什么|
|---|---|---|---|
|**OpenVLA，CoRL2024**|量化位置、闭环评估|在真实机器人策略上测试低比特权重加载，比较显存、运行效率与操作表现|把真实动作执行保留为评价终点。这是早期参照，模型使用的动作表示与π₀.₅不同。([proceedings.mlr.press](https://proceedings.mlr.press/v270/kim25c.html?utm_source=chatgpt.com),[groups.csail.mit.edu](https://groups.csail.mit.edu/robotics-center/public_papers/Kim24.pdf?utm_source=chatgpt.com#page=11))|
|**SQIL，ICCV2025**|状态重要性、训练目标|对观测做局部扰动，用全精度策略输出的动作变化识别关键状态，再提高这些状态在量化蒸馏中的权重|第一条可直接借用的经验：**校准数据里的每个状态不必等权**。我们可以用闭环干预收益替换它的显著性信号。([openaccess.thecvf.com](https://openaccess.thecvf.com/content/ICCV2025/html/Park_Saliency-Aware_Quantized_Imitation_Learning_for_Efficient_Robotic_Control_ICCV_2025_paper.html?utm_source=chatgpt.com),[aiha-lab.github.io](https://aiha-lab.github.io/sqil/?utm_source=chatgpt.com))|
|**QVLA，ICLR2026**|量化位置、重要性、分配|用量化不同通道后产生的最终动作偏差估计重要性，再分配通道位宽|保留“对动作的影响”这个便宜指标，看看它能否预测“对成功的影响”。两者之间的差异本身就值得测。([openreview.net](https://openreview.net/pdf/9d9c17b8112151d67f7ecafcce5ae182a245c9d4.pdf?utm_source=chatgpt.com#page=6),[arxiv.org](https://arxiv.org/abs/2602.03782?utm_source=chatgpt.com))|
|**QuantVLA，CVPR2026**|算子选择、尺度校准|选择主干和动作专家里的量化层，匹配attentiontemperature，校准输出投影的残差尺度。π₀.₅的一项W4A8配置覆盖主干和动作专家MLP|很轻的静态尺度调整就可能取得好结果。我们也应该让一个**零额外在线开销**的方法直接竞争主图。([openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_QuantVLA_Scale-Calibrated_Post-Training_Quantization_for_Vision-Language-Action_Models_CVPR_2026_paper.html?utm_source=chatgpt.com),[quantvla.github.io](https://quantvla.github.io/?utm_source=chatgpt.com))|
|**AgileDP，CoRL2026**|去噪步校准、动作蒸馏|对机器人diffusionpolicy的不同去噪步使用动态激活尺度，并针对小幅动作相对量化误差大的现象做重加权蒸馏|微调对准阶段的动作幅度很小，普通动作MSE容易忽略它。我们可以单独保护真正会执行的小幅动作。([pier-lab.kr](https://pier-lab.kr/?utm_source=chatgpt.com),[jaywu109.github.io](https://jaywu109.github.io/papers/corl-2026/?utm_source=chatgpt.com))|
|**CHASE-VLA，ACCV2026已录用**|动作块上下文、尺度校准|用上一动作块，包括未执行的后缀，结合当前去噪步组别预测激活尺度。π₀.₅动作专家的MLP和attention投影使用W4A4，作者报告LIBERO四套平均**97.3%**|**上一块动作是免费且有用的条件信息。**可以用它在新动作生成前决定精度。其论文数字是四套平均，不能直接和FlashRT的Long单套比较。([accv2026.org](https://accv2026.org/conference-program/?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2610.02666?utm_source=chatgpt.com))|
|**ActQuant，NeurIPS2026**|权重重要性、位宽分配|按对动作预测的影响为主干权重矩阵分配位宽，再用动作相关曲率优化块尺度。会议最终标题明确写了**backboneweight-only**|用动作引导量化已有很强的做法。这里把分配单位从一个权重矩阵改成**正在发生的一次机器人决策**。([neurips.cc](https://neurips.cc/Downloads/2026?utm_source=chatgpt.com),[actquant.github.io](https://actquant.github.io/?utm_source=chatgpt.com))|
|**BitVLA，CoRL2026**|量化位置、训练|采用原生低比特主干、三值权重和视觉编码器蒸馏来训练轻量VLA|它说明可以从训练阶段解决低比特问题。本轮保留现成π₀.₅权重，集中探索冻结策略还能得到多少收益。([github.com](https://github.com/ustcwhy/BitVLA?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2506.07530?utm_source=chatgpt.com))|

从这张表里，我最想保留三个已经被验证过的设计：**SQIL的状态加权、AgileDP的动作加权、CHASE-VLA的历史动作条件**。它们分别能变成三种独立实验，不需要因为别人做过就放弃这个模块。

###最接近我们想法的工作

这部分尤其重要，因为已经有人做过动态精度，也有人用任务成功率指导量化。**“按状态动态切位宽”本身已经不足以概括这篇工作的贡献。**

|工作|最接近我们的地方|我们应该实际比较什么|
|---|---|---|
|**DyQ-VLA**|按机器人外层执行步选择激活精度，用累积量化残差补偿旋转误差。**DA-PTQ**则以轨迹运动误差指导混合位宽|在同一个FlashRT引擎里实现动作幅度、旋转变化和执行阶段规则，与学习的门控在同预算下比。明确标成受论文启发的规则。([arxiv.org](https://arxiv.org/abs/2603.07904?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2604.11572?utm_source=chatgpt.com))|
|**QbD-VLA、QCRL**|QbD-VLA已用短闭环试验的任务成功率搜索模型组件位宽。QCRL已用高低精度rollout、任务进度和offlineRL恢复量化策略，还包含π₀.₅的NVFP4W4A4|我们把监督单位细化到**同一状态下，仅改变当前动作块精度的收益差**；首轮只训练一个小门控，让这个监督信号的价值能够直接被测到。([arxiv.org](https://arxiv.org/abs/2610.38661?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2610.15675?utm_source=chatgpt.com))|
|**HoloQ-VLA、QuantWAMs、Geens等**|分别做过逐去噪步尺度校准、用rollout干预选择要保护的固定去噪步、沿flow步递增权重精度|“最后一步升精度”应该直接实现。如果一个固定表就赢了，完全值得沿这个方向继续优化。([arxiv.org](https://arxiv.org/abs/2605.28803?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2607.28405?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2611.24234?utm_source=chatgpt.com))|
|**QuantizingintheLoop、VLAQuantBench、LoopQ闭环评测**|前者在量化策略自己访问的状态上校准。后两者显示，层范围、校准方式和环境扰动都能显著改变结论；标准LIBERO上很接近的方案，在LIBERO-Plus上仍可能拉开差距|用自己策略的rollout收数据。主图里同时放标准Long与预先选好的扰动，并用同引擎的强基线。后两项是评测工作。([arxiv.org](https://arxiv.org/abs/2611.30178?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/abs/2609.25376?utm_source=chatgpt.com),[arxiv.org](https://arxiv.org/html/2611.05093v1?utm_source=chatgpt.com))|
|**WhenOneStepIsEnough、ELASTIC，均为CoRL2026**|前者发现π₀.₅等大型flow策略在若干任务上，一步Euler就能接近多步。后者已学习按状态分配去噪步数和候选数量|**单步FP4、单步FP8都要上主图。**在困难状态上，还要比较把同一笔预算用于升精度和多做一次FP4求值。([onestepflow.github.io](https://onestepflow.github.io/?utm_source=chatgpt.com),[andrewzl.github.io](https://andrewzl.github.io/elastic/index.html?utm_source=chatgpt.com))|
|**RESCUE**|在动作块边界还原相同仿真与策略状态，比较继续执行和触发恢复动作的后果，直接估计某项干预是否有用|这是**怎样构造监督标签**最值得借用的一篇。我们把干预换成NVFP4／FP8，收益用任务成败计量，代价用5090毫秒数计量。([arxiv.org](https://arxiv.org/abs/2610.13516?utm_source=chatgpt.com))|

所以我会把最值得押注的假设写成一句可以被实验推翻的话：**只用执行前已经拿到的信息，可以预测当前动作块升精度带来的有符号任务收益，而且这个预测比动作幅度、失败风险和固定去噪步表更会分配同一笔计算预算。**

##3.唯一的baselinerepo选FlashRT

**直接在[flashrt-project/FlashRT](https://github.com/flashrt-project/FlashRT)上迭代，权重用OpenPI的`pi05_libero`。**选它的原因很具体：5090原生内核、FP8强基线、独立设置前缀与动作专家精度、去噪步数、固定噪声、每步trace、LIBERO闭环入口，这几样已经在同一个仓库里。VLAQuantBench更适合借评测经验。把它选成主仓，就要先补我们最看重的同卡NVFP4部署路径。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/flash_rt/frontends/torch/pi05_rtx.py?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/rl_inference.md?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/examples/blackwell/README.md?utm_source=chatgpt.com))

|我会固定或修改的地方|第一版的选择|
|---|---|
|前缀|两条路径都设`prefix_precision="nvfp4"`。这是FlashRT的配置名，其中Gemma注意力投影仍用FP8。两边用同一个前缀。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com))|
|动作专家|用`Pi05TorchFrontendRtx`分别设`decoder_precision="nvfp4"`和`"fp8"`，两边显式用`decoder_kernel="skinny"`。现成接口支持分别创建配置，**按请求切换和逐去噪步混用**是本项目要加的代码。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/flash_rt/frontends/torch/pi05_rtx.py?utm_source=chatgpt.com))|
|动作执行|采用仓库的双相机、无stateprompt协议。该RTX实现的标准动作块含**10个未来动作，实际执行前5个就重规划**。标准配置的**10个去噪步**是生成这个动作块的内部迭代次数。这里有两个不同的“10”。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/flash_rt/frontends/torch/pi05_rtx.py?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com))|
|观测与代码入口|`examples/blackwell/eval_libero.py`接闭环评测，`flash_rt/frontends/torch/pi05_rtx.py`接精度与步数，`tools/bench_pi05_e2e.py`接延迟。离线误差分析用`infer(obs,noise=noise)`和`denoise_trace=True`，主图计时时关掉trace。([github.com](https://github.com/flashrt-project/FlashRT/blob/main/examples/blackwell/README.md?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/flash_rt/frontends/torch/pi05_rtx.py?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/rl_inference.md?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com))|

**有一个数直接影响算法怎么写。**FlashRT公布的**13.10→8.75ms**同时改了前缀和动作专家。在另一组带stateprompt的同配置测试中，锁住NVFP4前缀、只改动作专家，得到的是**11.18→10.39ms**，差**0.79ms**。我们的无stateprompt设置要重新量两个端点。这个量级意味着，先把整条FP4策略跑完，再跑一遍FP8来决定选谁，很容易花光收益。**优先用上一块动作或已经算好的共享前缀作选择，然后只跑被选中的decoder。**([github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com))

##4.我最想先做的实验：给“这一次升精度”打标签

例如在“杯子进微波炉”任务中，机器人有时刚刚对准杯柄，有时已经把杯子放好、正准备退出。我们不用手工断言哪一帧更重要，可以让仿真直接回答。

在每个选中的重规划点保存状态\(s\)，做两条配对续跑：

1.**分支4**：用NVFP4动作专家生成当前动作块，执行前5个动作。
2.**分支8**：还原同一状态，用相同输入和相同flow初始噪声，以FP8动作专家生成这一块，也执行前5个动作。
3.**从下一次重规划开始**，两个分支统一回到同一个NVFP4策略。后续噪声按重规划序号配对，一直跑到成功或超时。

这里要一起恢复仿真、控制器、动作队列和随机状态。实现时先做一次同精度对同精度的重复分支；这能发现“恢复的其实是两台不同状态的机器人”这类会直接破坏标签的问题。LIBERO有保存和恢复仿真状态的入口，FlashRT支持外部指定动作噪声。([github.com](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/rl_inference.md?utm_source=chatgpt.com))

令两条分支的终局成功标记为\(Y_4,Y_8\)。监督标签就是：

\[
y=Y_8-Y_4\in\{-1,0,+1\}.
\]

-**\(y=+1\)**：单改这一个块，FP8成功、NVFP4失败。这是多花计算有价值的样本。
-**\(y=0\)**：两条都成功或都失败。尤其是“两条都失败”，恰好能教模型区分**高失败风险**和**可被升精度挽回**。
-**\(y=-1\)**：NVFP4成功、FP8失败。保留它。我们的目标是任务成功，所以高精度没有天然的教师资格。

在未见过的episode上，用门控预测

\[
g(x)=P(y=+1\midx)-P(y=-1\midx),
\]

其中\(x\)只能包含选择精度**之前**可得的信号。首版只需一个小分类器。把状态按预测分数排序，如果最高分那组在留出数据上确实有更大的正净收益，就有理由把它放回完整闭环、按预算选择FP8。**整条任务上的最终增益仍以完整rollout为准**，因为连续几次改变动作会改变后面访问的状态。

##5.七个值得直接试的改法

前三项我会一起推进。第四到第七项复用同一套轨迹、标签和计时入口。每个方法先单独争取一个主图结果。

|尝试|具体实现|押注的机制|
|---|---|---|
|**①历史动作事件门控**|用上一块已经发出的夹爪指令、平移速度变化、旋转变化，以及上一块尚未执行的后缀，写两个简单规则：预计即将开闭夹爪时升FP8；明显减速、转入小幅对准时升FP8。在验证集调阈值控制调用比例。|几乎不增加在线计算。即使只靠一个夹爪规则就能赢同预算随机切换，也是值得追的结果。|
|**②配对收益门控**|用上面的\(y\)训练小门控。第一版只用历史动作；第二种输入加入当前已计算的视觉语言前缀摘要。比较相同FP8调用比例下，谁优先选到了\(+1\)状态、避开了\(-1\)状态。|这是我最看好的方法。对于高精度也无能为力的失败，它可以把预算留给别处。|
|**③只保护真正执行的动作前缀**|固定观测与噪声，用FP8或16位参考输出，只调动作专家的少量尺度或裁剪参数。给前5个动作较高权重，分别归一化平移与转动误差，按实际后处理规则对夹爪开闭方向加损失。部署时仍走静态NVFP4。|生成10步、执行5步给出了直接的训练目标。若校准参数能折进现有内核，这条路线有机会以几乎相同的延迟把成功率向上推。|
|**④用成败分叉点加权校准**|优先用\(y=+1\)的状态校准NVFP4，并保留普通状态。对\(y=-1\)的状态保护原低精度行为。训练的仍是③里同一组少量参数。|把SQIL的“关键状态加权”发展成“按一次干预的实际后果加权”。即使运行时门控开销过高，分支标签仍可用于改善一个静态模型。|
|**⑤固定保护某个去噪步**|保持Euler网格不变，全块以NVFP4开始，只将最后一步换FP8；同样试第一步和一个中间步。每种配置预捕获独立计算图。|直接吸收QuantWAMs和逐步升精度工作的经验。一个固定表可能比学习门控更稳、更快，它有资格成为最终方法。|
|**⑥同一预算，升精度还是多做一次FP4**|对门控命中的块比较\(K\)步FP8、\(K\)步混合精度、\(K+1\)步NVFP4。多一步时重新构造覆盖整个区间的网格。用实际延迟匹配配置。|如果失败主要来自求解步数不足，多做一次FP4可能更值；如果主要来自量化改变了细小动作，升精度可能更值。这个试验能直接区分两种算法机会。|
|**⑦让路由器在自己造成的新状态上再学一轮**|把②投入环境，在新访问到的状态上重新做同状态分支。合并两轮数据，更新门控，再在原来的独立测试集上比较。|一旦第一轮修正了某次抓取，机器人会走到之前很少看到的后续状态。重新收集的是这些状态的**干预收益**。|

我尤其看好**②和③同时做**。②问的是“什么时候值得花钱”，③问的是“能不能把原来的便宜路径直接做得更好”。如果③提升明显，下一轮就在改好的NVFP4上重新收②的标签。这样每一轮都在和当前最好的低精度策略竞争。

##6.第一批任务、主图和启动顺序

###先跑这三个任务

|LIBERO-Long默认编号|任务|FlashRT公布的NVFP4成功率|为什么选|
|---|---|---:|---|
|**8**|将两把摩卡壶都放到炉上|**70.4%**|两次抓放给出多个可干预的重规划点，总成功率也有足够观察空间。|
|**9**|将黄白杯放入微波炉并关门|**86.6%**|能在同一任务内比较抓杯、放杯、退出、关门等性质不同的决策。|
|**3**|将黑碗放进橱柜底层抽屉并关上|**96.8%**|同样含抓放和关合，但总体很强，可检查某个门控是否在已经做对的状态上乱花预算、甚至制造失败。|

编号按LIBERO默认任务顺序。表中百分比都是作者的单一精度配置结果；**70.4%只说明任务值得观察，尚不能把失败归因于量化**。这正是做同状态配对试验的理由。([github.com](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py?utm_source=chatgpt.com),[github.com](https://github.com/flashrt-project/FlashRT/blob/main/docs/pi05_prefix_nvfp4.md?utm_source=chatgpt.com))

###论文主图怎么画

**横轴**用5090、batch1、从收到双相机观测到返回可执行动作的**平均延迟，单位ms**。**纵轴**用各任务等权平均的闭环成功率。三个面板分别是标准**LIBERO-10全十任务**、**LIBERO-Plus机器人初始姿态扰动**、**LIBERO-Plus物体布局扰动**。后两者使用预先固定的对应变体，并标明是选定扰动子集。选择它们是因为它们会直接改变接近方向、抓取位置和后续动作。([openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2026/html/Fei_LIBERO-Plus_A_Progressive_Robustness_Benchmark_for_Visual-Language-Action_Models_CVPR_2026_paper.html?utm_source=chatgpt.com),[github.com](https://github.com/sylvestf/LIBERO-plus?utm_source=chatgpt.com))

图上放固定NVFP4、固定FP8、固定少步配置、固定末步升精度、同预算随机切换、动作事件门控和学习门控。动态方法先扫**0%、10%、25%、50%、100%**目标FP8比例，阈值只在验证集选择，横轴填评测时实际测出的毫秒数。静态校准法直接画在它自己的实测位置。**主图用平均值，另报p95**，因为一个只在10%请求上调用昂贵路径的方法，p50完全可能看不出它付出的代价。所有门控、同步和重复计算都计入。

**第一轮我会这么启动：**

1.用同一套无stateprompt协议跑固定NVFP4／FP8两个端点，同时各跑**1步和10步**。沿用仓库强基线，不必先复刻每篇论文。
2.在上述三个开发任务各取约**20个初始条件**，每条轨迹抽**4个已到达的重规划点**，最多240个快照。每个快照先跑两组配对噪声，共最多**960条从快照出发的续跑**。训练与留出按整条episode和初始条件划分。
3.同一批数据立刻产出三个结果：**正、负分叉各占多少；简单夹爪／运动规则能不能富集正分叉；执行前缀校准能不能在静态NVFP4下提高成功率。**接着让①②③在三个任务上竞争，再把能推进前沿的候选扩到主图的全十任务与两类扰动。

**如果现在只选一个代码改动开始，我会先给FlashRT的LIBEROrunner加“同一快照、同一噪声、只换当前动作块精度”的分支接口。**加完它，你就拥有了这条研究里最有区分度的数据：在这台机器人、这个状态、这个动作块上，多花一次FP8计算究竟改变了什么。上面的七个尝试有五个可以直接复用它。现有公开结果已经证明硬件路径可行；**分支收益是否足够大、能否在决策前预测**，则是这份计划要用你的5090真正回答的问题。

## Turn 3

### 👤 Wilson

阿威，你这个研究计划我同意了，你接下来把它写成一份给那个底下的AI Agent做coding的Ai agent的交接的一个文档，把他所有所需要知道的这个信息全部都交给他。比。尤其是就是说你希望他尝试什么，最后那个主图，你希望他怎么去画，这个主图意思不是说论文最终的那个成果，而是你做的这些实验，对吧？他们要在统一的一个评评判的一个框架下，我的意思就是这就是主图，对吧？然后它所依赖的这些东西，在什么样的仓库上面去做迭代，这些东西你跟他都跟他讲清楚，然后最后产出一份文档，我交给Aigent的，然后开一个那个目标模式，它就会一直做，直到给出所有我们需要的结果，然后我会把它交还给你。去啊去判断就是说哪些哪些idea值得继续往下做，哪些idea可以直接抛弃。总的来说就是一个做实验。

### 🤖 Chatgpt

**给 coding Agent 的独立交接文档已经写好。** 把这一个文件交给 Goal 模式即可，执行 Agent 不需要读之前的聊天。
**可以直接复制这段作为 Goal：**

> 按附件任务书，在单张 RTX 5090 上基于 FlashRT 完成 π₀.₅ 动作专家精度分配实验。实现并实际运行 I1–I7 和规定的对照，先用三个开发任务迭代，再把每个方法至少一个冻结配置放入三个正式评测面板。用统一的逐回合、逐请求记录生成比较图和逐方法证据表。持平、退化和切换开销过高都要保留。持续修复可恢复的问题并续跑，直到交回代码、原始记录、可重画的图，以及能判断每项想法去留的结果包。
文档里把你说的**“主图”定义成了所有实验共用的比较框架**。每个点代表一个方法在一个确定配置和任务清单上的闭环实测。横轴是从双相机观测就绪到返回可执行动作的**平均毫秒数**，包含门控、切换和复算；纵轴是**按任务等权的成功率**。三个面板分别展示标准 LIBERO-10、机器人初始姿态扰动和物体布局扰动。即使某个方法在开发阶段表现一般，也要把一个代表配置放进去，让我们看到它究竟慢了多少、在哪些任务上掉分。
我补定了两个执行默认值：标准 Long 在每任务有 50 个独立初态时按 **20 个收数据、10 个验证、20 个测试**划分；Plus 每类扰动优先抽取每个基础任务 **20 个不同的真实变体**。所有方法复用冻结清单，实际覆盖数随结果交回。
**跑完后，把整个结果包交还给我即可。** 其中 idea_summary.csv 会逐项列出七个想法相对最接近对照的**成功率差、配对区间、实际延迟差和分任务表现**。这样我们可以具体判断：某个门控是否真的比同预算随机切换更会选时机，静态校准是否以相同延迟提高了成功率，以及困难状态下多做一步 FP4 和升到 FP8 究竟哪个更值。
GOAL_HANDOFF_pi05_nvfp4.md文档

## Turn 4

### 👤 Wilson

OK，我们这样来梳理啊，我们一步一步，你在你教会我的这个过程当中，我们来梳理出一条这个研究的这个主线和这种研究地图，最重要的其实并不是说研究，而是说建立起来对这个领域研究地图的一个认识，就知道大家发论文，他究竟是怎么发出来的，彼此之间有什么呃区别。就是你先定一下我们这个主题，主题很明显就是嗯，diffusion model 的量化，对不对？我理解的对吗，然后你比如说你把他的这个呃研究地图给我画一下。哪些是我们这个主题里重要的论文。

### 🤖 Chatgpt

你理解得对。我们应该把这次研究放在 **Diffusion Model Quantization（扩散模型量化）** 这个领域中理解，而不是一开始就把自己局限在 VLA 量化上。
更严格地说，π₀.₅ 的动作专家使用的是 Flow Matching，因此我们的研究属于广义的 **Diffusion & Flow-based Generative Model Quantization**，即迭代式生成模型的量化。
我希望我们通过这个领域的学习，最终掌握的是：当一个研究者拿到一个已有的算法框架时，他是怎样发现问题、拆解模块、提出改进，并最终形成一篇顶会论文的。

# **1. 首先确定研究主题的边界**
**Efficient Generative Models**
高效生成模型
![Image](assets/img-001.svg)
蒸馏
量化
剪枝
缓存复用
**Diffusion Model Quantization**
我们要建立研究地图的领域
![Image](assets/img-001.svg)
**图像生成**
SD、FLUX、SANA**视频生成**
Wan、CogVideoX**动作生成**
Diffusion Policy、π₀.₅图像、视频、机器人动作是同一种研究思想的不同应用领域，并不意味着它们一定要使用三套完全不同的量化算法。
我们首先学习图像生成领域积累下来的通用量化方法，再看视频生成研究者如何利用视频特性进行创新，最后看动作生成又带来了哪些新的数学问题。

# **2. 从统一的算法框架建立研究地图**
我不想按照 PTQ、QAT 简单地把论文分成两堆。那样虽然符合传统综述的分类方式，但不利于我们学习怎样做研究。
我们应该先把所有论文放在同一个推理 Pipeline 里面。
假设有一个预训练的 Flow Matching 模型：
dxdt=vθ(xt,t,c)\frac{dx}{dt}=v_\theta(x_t,t,c)dtdx​=vθ​(xt​,t,c)其中 ccc 是条件，可以是文本、图像或者机器人观测。采用 Euler 求解器时：
xt+h=xt+h vθ(xt,t,c)x_{t+h}=x_t+h\,v_\theta(x_t,t,c)xt+h​=xt​+hvθ​(xt​,t,c)量化后：
xt+h=xt+h vθ^(xt,t,c)x_{t+h}=x_t+h\,v_{\hat\theta}(x_t,t,c)xt+h​=xt​+hvθ^​(xt​,t,c)但实际上不仅权重 θ\thetaθ 被量化，网络内部的激活值也可能被量化。
整个领域的研究问题是：**如何降低每次网络计算的成本，同时尽可能保持最终生成结果的质量？**

## **Diffusion Quantization 统一研究框架**
绿色编号对应六个可以独立开展研究的模块。
![Image](assets/img-002.svg)
这六个模块并非严格串行，例如量化参数优化会反过来更新 quantizer，精度分配也可以在推理过程中进行。
**但是，几乎每一篇 Diffusion Quantization 论文，都可以通过它主要修改了哪些模块来理解。** 这是我们后面阅读所有论文时使用的统一坐标系。

# **3. 六大研究分支及其代表论文**

### **Diffusion Model Quantization Research Map · 2023–2026**
**01**
**Calibration — 校准数据与分布**
解决用什么数据估计量化参数的问题。PTQ4DM (2023) → Q-Diffusion (2023) → TFMQ-DM (2024) → S²Q-VDiT (2025)
**02**
**Quantizer — 数值表示与异常值**
解决如何让权重和激活更适合低比特表示。PTQ4DiT (2024) → SVDQuant (2025) → DeltaQuant (2026)
03
**Precision Allocation — 精度与粒度分配**
解决哪些计算更需要高精度的问题。TDQ (2023，动态尺度) → ViDiT-Q (2025) / Q-DiT (2025) → DyQ-VLA (2026)
**04**
**Optimization — 训练与蒸馏目标**
解决怎样优化低精度模型，使它恢复能力。EfficientDM (2024) → Q-VDiT (2025) / SQIL (2025) → FourTune (2026)
05
**Sampling — 生成过程与误差传播**
不一定修改模型，而是修改使用模型的方式。PTQD (2023) → Q-Sched (2026) / Deformable Noise Scheduler (2026)
**06**
**Hardware — 算法与硬件协同设计**
将理论上的低比特优势转化成真实加速。SVDQuant + Nunchaku (2025) → DeltaQuant / FourTune / FlashRT (2026)
箭头表示研究问题的演进方向，不代表严格的论文引用或继承关系。绿色编号是与我们当前实验最直接相关的模块。部分论文横跨多个模块。下面我们逐个理解这些分支。重点不是记住方法名字，而是理解**它们各自发现了什么问题**。

## **分支一：Calibration Data**
**研究问题：Diffusion Model 应该使用什么样的校准数据？**
普通神经网络量化时，往往只需要取几百条训练数据，统计每层的激活值分布。
但是 Diffusion Model 不一样。同一个网络，在不同 denoising timestep 接收到的输入分布不同。

![Image](assets/img-002.svg)
不同去噪步的激活分布示意，并非真实模型统计。因此，用某一个时间步的数据校准整个模型，可能造成严重的分布失配。

| 论文 | 会议 | 创新点 |
| --- | --- | --- |
| PTQ4DM | CVPR 2023 | 根据去噪时间步分布构造校准集 |
| Q-Diffusion | ICCV 2023 | Timestep-aware calibration，以及针对 U-Net shortcut 的特殊量化 |
| TFMQ-DM | CVPR 2024 Highlight | 单独校准只依赖时间步的 temporal embedding 模块 |
| S²Q-VDiT | NeurIPS 2025 | 用 Hessian 相关的重要性指标选择视频校准数据 |

![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)
openaccess.thecvf.com+3你看，都是改 Calibration，但是可以从时间步、网络结构、样本重要性等不同角度切入。

## **分支二：Quantizer Design**
**研究问题：如何让数据更容易被低精度表示？**
例如，假设一个激活向量是：
x=[0.2, 0.3, −0.4, 0.1, 30.0]x=[0.2,\ 0.3,\ -0.4,\ 0.1,\ 30.0]x=[0.2, 0.3, −0.4, 0.1, 30.0]因为最后存在一个异常值，量化尺度可能被迫覆盖 30.0，导致其他小数值在低精度下丢失大量信息。
研究者可以重新调整数值分布、分组、旋转矩阵，或者将异常值单独处理。

| 论文 | 会议 | 创新点 |
| --- | --- | --- |
| PTQ4DiT | NeurIPS 2024 | 在权重和激活之间重新平衡异常通道的数值幅度 |
| SVDQuant | ICLR 2025 | 用高精度低秩分支吸收异常值，剩余部分用 4-bit 计算 |
| DeltaQuant | CVPR 2026 | 利用视频 token 的时空相似性，对差值进行 4-bit 量化 |
| SegQuant | CVPR 2026 | 根据网络结构划分量化区域，并对非对称激活设计双尺度 |

![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org+3其中 **SVDQuant → DeltaQuant** 是非常值得学习的研究演进案例。

### **SVDQuant · ICLR 2025**
W=AB+RW=AB+RW=AB+R
![Image](assets/img-002.svg)
把难量化的成分集中到高精度分支中。

### **DeltaQuant · CVPR 2026**
xi=xˉ+(xi−xˉ)x_i=\bar{x}+(x_i-\bar{x})xi​=xˉ+(xi​−xˉ)
![Image](assets/img-002.svg)
利用相邻 token 的相似性，把激活值分解为高精度中心与低精度差值。
DeltaQuant 并没有因为 SVDQuant 已经做了 W4A4 量化，就放弃这个方向。它发现视频数据存在可以进一步利用的结构，并且在权重量化部分直接继承了 SVDQuant 的低秩分解。
**这正是我们要学习的创新方式：保留已有方法中做得好的模块，在另一个模块发现新的结构。**

## **分支三：Precision Allocation**
**研究问题：哪些计算应该使用高精度，哪些应该使用低精度？**
在 Diffusion Transformer 中，我们实际上可以将精度写成一个函数：
b=f(l,t,i,c,xt)b=f(l,t,i,c,x_t)b=f(l,t,i,c,xt​)
| 变量 | 精度分配依据 |
| --- | --- |
| lll | 网络层 |
| ttt | 去噪时间步 |
| iii | Token 或 channel |
| ccc | 生成条件 |
| xtx_txt​ | 当前生成状态 |

固定 4-bit 量化，就是令这个函数恒等于 4。Mixed Precision 则允许不同计算使用不同位宽。

| 论文 | 会议 | 创新点 |
| --- | --- | --- |
| TDQ | NeurIPS 2023 | 根据 timestep 动态调整量化区间 |
| ViDiT-Q | ICLR 2025 | 分析敏感层与敏感时间步，进行混合精度分配 |
| Q-DiT | CVPR 2025 | 自动搜索量化分组粒度，并根据样本动态调整激活量化参数 |
| DyQ-VLA | 2026 预印本 | 根据机器人运动状态在执行过程中动态分配位宽 |

![Image](https://www.google.com/s2/favicons?domain=https://proceedings.nips.cc&sz=32)
proceedings.nips.cc+3这里必须区分三个非常容易混淆的概念。

- **Dynamic Scale**：始终使用 4-bit，但是动态调整 scale。
- **Dynamic Granularity**：改变多少元素共享一组量化参数。
- **Dynamic Bit-width**：动态决定使用 FP4、FP8 还是 BF16。
它们是不同的优化变量，都能够单独产生论文。
**我们目前的实验主要属于第三种。**

## **分支四：Optimization Objective**
**研究问题：量化之后，应该用什么训练目标恢复模型能力？**
最常见的思路是让低精度模型模仿高精度模型：
L=Ext,t,c[∥vq(xt,t,c)−vfp(xt,t,c)∥2]\mathcal L= \mathbb E_{x_t,t,c} \left[ \|v_q(x_t,t,c)-v_{\mathrm{fp}}(x_t,t,c)\|^2 \right]L=Ext​,t,c​[∥vq​(xt​,t,c)−vfp​(xt​,t,c)∥2]但我们还可以改变训练参数、样本权重、蒸馏目标，以及梯度的计算方式。

| 论文 | 会议 | 创新点 |
| --- | --- | --- |
| EfficientDM | ICLR 2024 | 使用量化感知 LoRA 和无原始数据蒸馏 |
| Q-VDiT | ICML 2025 | 针对视频生成改进量化与蒸馏目标 |
| SQIL | ICCV 2025 | 在量化训练中提高机器人关键决策状态的损失权重 |
| FourTune | ICML 2026 | 使用数值稳定分支实现原生 W4A4G4 高效后训练 |

![Image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc&sz=32)
proceedings.iclr.cc+3例如 SQIL 的核心研究思想，可以抽象成把普通的均匀蒸馏变成加权蒸馏：
L=Es[w(s)⏟状态重要性∥πq(s)−πfp(s)∥2]\mathcal L= \mathbb E_s\left[ \underbrace{w(s)}_{\text{状态重要性}} \|\pi_q(s)-\pi_{\mathrm{fp}}(s)\|^2 \right]L=Es​​状态重要性w(s)​​∥πq​(s)−πfp​(s)∥2​一旦我们认识到不同状态的动作误差对任务结局的影响不同，就有了重新设计 w(s)w(s)w(s) 的研究空间。
这与我们之前提出的闭环分叉收益加权校准是直接相关的。

## **分支五：Sampling Process**
**研究问题：能不能通过修改去噪过程，而不是修改网络，解决量化误差？**
我认为这是整个领域中非常有 ICML 风格的一条分支。
因为它不再把量化简单看成网络压缩问题，而是将其转化为生成过程的数学问题。
假设：
vq(xt,t)=vfp(xt,t)+ϵtv_q(x_t,t)=v_{\mathrm{fp}}(x_t,t)+\epsilon_tvq​(xt​,t)=vfp​(xt​,t)+ϵt​那么一次 Euler 更新的局部额外误差为：
Δx=hϵt\Delta x=h\epsilon_tΔx=hϵt​随着多步求解，前面的误差还会改变后面模型收到的输入。

![Image](assets/img-002.svg)
量化扰动及其轨迹传播示意。实际误差不一定随时间单调增大。如果我们不能完美消除 ϵt\epsilon_tϵt​，能不能通过改变步长、scheduler 或校正项来减少最终误差呢？

| 论文 | 会议 | 创新点 |
| --- | --- | --- |
| PTQD | NeurIPS 2023 | 分析量化噪声造成的均值、方差偏差和 SNR 变化，进行校正 |
| Q-Sched | ICML 2026 | 固定量化模型权重，优化少步生成中的 sampling scheduler |
| Deformable Noise Scheduler | ICML 2026 | 将量化误差解释成时间步偏移，通过修改 scheduler 保持扩散边缘分布 |

proceedings.nips.cc+2注意后面两篇都是 2026 年的 ICML 论文。
它们甚至没有把重点放在设计一个更好的 quantizer 上，而是在思考：**既然网络已经被量化，原来为全精度模型设计的采样方法还是最优的吗？**
这是非常典型的算法研究问题。

## **分支六：Hardware Co-design**
**研究问题：算法上节省的计算，怎样转化为真实硬件上的收益？**
一个 W4A4 模型并不必然比 BF16 模型快。如果需要频繁反量化、大量额外访存、启动多个 kernel，那么理论收益可能完全消失。

| 工作 | 贡献 |
| --- | --- |
| SVDQuant / Nunchaku，ICLR 2025 | 将低秩计算与低比特计算进行 kernel fusion |
| DeltaQuant，CVPR 2026 | 实现支持时空差值量化的高效内核 |
| FourTune，ICML 2026 | 实现原生 4-bit 反向传播与融合算子 |
| FlashRT，2026 | 提供 RTX 5090 上实际可运行的 π₀.₅ NVFP4 推理路径 |

![Image](https://www.google.com/s2/favicons?domain=https://hanlab.mit.edu&sz=32)
hanlab.mit.edu+3这一分支恰好对应你购买 RTX 5090 的价值。不过我们不需要独立发明所有 CUDA kernel，也可以在现有的高性能实现之上提出算法创新。

# **4. 整个领域的历史演进**
如果把时间线拉出来，你会发现这一领域的发展具有很强的规律性。

## **2023**
**第一阶段：把量化引入 Diffusion Model**
PTQ4DM、Q-Diffusion、TDQ、PTQD。
发现传统 CNN 量化方法不能直接用于多步去噪模型，开始研究时间步分布变化与误差传播。

## **2024**
**第二阶段：深入模型结构**
TFMQ-DM、EfficientDM、PTQ4DiT。
开始研究 temporal embedding、DiT 通道异常值、低成本量化感知微调。

## **2025**
**第三阶段：激进低比特与真实部署**
SVDQuant、ViDiT-Q、Q-DiT、Q-VDiT、SQIL。
从 W8A8、W4A8 进一步探索 W4A4，同时将量化扩展到大型图像、视频和机器人策略。

## **2026**
**第四阶段：利用生成过程、任务结构与原生低精度硬件**
DeltaQuant、FourTune、Q-Sched、DNS、QuantVLA。
不只研究怎样减少模型数值误差，也研究怎样修改训练、采样和计算分配，使低精度模型发挥更大的实际价值。
这是一种为了帮助研究而建立的历史划分，并不表示每个阶段的研究方向是互斥的。

# **5. 为什么机器人动作生成会形成一个新的研究分支？**
现在，我们可以把之前的研究计划放回这个大地图中。
图像生成、视频生成、动作生成，最重要的区别在于最终评价目标与生成结果的使用方式。

|  | 图像生成 | 视频生成 | 机器人动作生成 |
| --- | --- | --- | --- |
| 输出 | 图像 | 视频序列 | Action chunk |
| 评价 | FID、CLIP Score | VBench、时序一致性 | Task success rate |
| 特殊结构 | 空间相关性 | 时空相关性 | 动作时序、环境动力学 |
| 生成后的反馈 | 通常没有 | 部分自回归模型有 | 闭环环境反馈 |
| 精度分配依据 | 层、token、去噪步 | 额外考虑视频时空结构 | 额外考虑任务执行状态 |

对于机器人，还存在两种不同的时间维度。

### **VLA 的双时间维度**

![Image](assets/img-002.svg)
内部时间 t：Flow Matching 求解步
外部时间 τ：机器人环境中的执行过程
传统 Diffusion Quantization 主要研究内部的 ttt。
而在机器人领域，我们还能够研究外部的 τ\tauτ。
因此，我们实际上把原来的精度分配函数拓展成了：
b=f(l,t,i,c,xt,sτ)b=f(l,t,i,c,x_t,\boxed{s_\tau})b=f(l,t,i,c,xt​,sτ​​)其中 sτs_\tausτ​ 是机器人当前的环境状态。
这就是我们之前提出的研究计划在整个领域中的位置。

# **6. 我们已经提出的七个 Idea，分别属于哪里？**

| Idea | 对应研究模块 |
| --- | --- |
| I1：历史动作事件门控 | ③ Precision Allocation |
| I2：闭环配对收益门控 | ③ Precision Allocation |
| I3：执行前缀加权校准 | ④ Optimization |
| I4：成败分叉点加权校准 | ① Calibration + ④ Optimization |
| I5：固定保护某个去噪步 | ③ Precision Allocation |
| I6：升精度还是增加求解步数 | ③ Precision Allocation + ⑤ Sampling |
| I7：在新访问状态上重新学习 | ① Calibration + ④ Optimization |

所以你会发现，我们并不是凭空想出了七个 Idea。每一个都可以找到已有研究范式，并在现有的算法结构中找到对应位置。

# **7. 接下来我们应该按什么顺序读论文？**
我建议先读下面十篇。不是按照会议等级或者发表时间排序，而是按照知识依赖关系排序。

### **核心论文精读路线**
0 / 101. Q-Diffusion
ICCV 2023 · 理解扩散模型量化的基本 Pipeline

2. TDQ
NeurIPS 2023 · 理解不同时间步的激活分布

3. PTQD
NeurIPS 2023 · 理解量化误差与生成过程之间的数学关系

4. PTQ4DiT
NeurIPS 2024 · 理解 Transformer 架构的特殊量化问题

5. ViDiT-Q
ICLR 2025 · 理解混合精度分配

6. SVDQuant
ICLR 2025 · 理解 W4A4、低秩分解与硬件协同

7. DeltaQuant
CVPR 2026 · 学习怎样利用新应用的数据结构创造创新

8. Q-Sched
ICML 2026 · 理解 quantization-aware sampling

9. SQIL
ICCV 2025 · 理解任务重要性如何改变训练目标

10. QuantVLA
CVPR 2026 · 理解 Diffusion Quantization 如何落到 VLA
另外有一份 2025 年发布的综述 Diffusion Model Quantization: A Review，作者维护了一个论文、代码与 Benchmark 汇总仓库。它可以作为我们的长期文献索引。上面的研究地图是我为了帮助我们拆解创新点重新构建的分类，补充了 2026 年的代表性论文，但还不是该领域的穷尽清单。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
**下一步，我建议我们从 Q-Diffusion（ICCV 2023）开始。**
先彻底理解普通量化算法是怎么做的，scale、zero point、calibration、block reconstruction 分别是什么，以及为什么直接用在 Diffusion Model 上就不 work。
然后我们每读一篇论文，都回答四个固定问题：

1. 上一代算法的具体 Pipeline 是什么？
2. 作者发现了什么以前没有被充分处理的现象？
3. 作者修改了 Pipeline 中的哪个模块？
4. 作者设计了什么实验来证明这个修改有效？
等我们按照这种方式读完十篇论文，你建立起来的就不仅仅是对 Diffusion Quantization 的知识体系，而是一套可以迁移到其他机器学习领域的研究方法。

## Turn 5

### 👤 Wilson

ok我对量化这个领域并不是很了解，我们从 q diffusion这篇文章开始读吧

### 🤖 Chatgpt

# **Q-Diffusion：Quantizing Diffusion Models**
ICCV 2023 · UC Berkeley 等
论文原文 ｜ GitHub 代码
这是我们研究地图中非常适合入门的一篇论文。因为它没有特别复杂的数学推导，主要贡献来自对 Diffusion Model 的两个特性的观察，并在传统量化算法上做了针对性的修改。
先看一下它最有说服力的实验结果。

### **CIFAR-10 · DDIM · 100 步去噪**
FID 衡量生成图像与真实图像的特征分布差异，越低越好。FP32 原始模型
4.22
传统量化 W4A8
188.11
Q-Diffusion W4A8
4.93
理论权重压缩倍数
# **8×**
相对 FP32 的 FID 增量
# **+0.71**
来源：论文 Table 1。权重压缩倍数不等于实际推理加速倍数。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org同样都是 W4A8，为什么传统量化几乎彻底破坏了模型的生成能力，而 Q-Diffusion 却能恢复到接近原始模型的水平？这就是我们今天要搞懂的问题。

# **一、前置知识：量化到底在做什么？**

## **1.1 Weight 和 Activation 的区别**
先从一个最普通的 Linear Layer 开始：
Y=XWY=XWY=XW假设：
X∈R128×768X\in\mathbb R^{128\times768}X∈R128×768W∈R768×4096W\in\mathbb R^{768\times4096}W∈R768×4096那么：
Y∈R128×4096Y\in\mathbb R^{128\times4096}Y∈R128×4096
![Image](assets/img-002.svg)
这里：

- **Weight（权重）**：模型训练完成后保存下来的参数，推理过程中不变。
- **Activation（激活值）**：网络运行过程中产生的中间张量，每次输入不同，它就可能不同。
量化领域经常使用这样的术语：

| 表示 | 权重精度 | 激活精度 |
| --- | --- | --- |
| W16A16 | 16 bit | 16 bit |
| W4A16 | 4 bit | 16 bit |
| W8A8 | 8 bit | 8 bit |
| W4A8 | 4 bit | 8 bit |
| W4A4 | 4 bit | 4 bit |

注意，W4A4 仅仅描述了位宽，并没有告诉你具体的数值格式。INT4 和 NVFP4 都是 4-bit，但它们的数值表示规则不同。
Q-Diffusion 研究的是整数线性量化，**不是你那张 5090 支持的 NVFP4**。不过它建立的研究方法仍然适用。

## **1.2 一个浮点数是怎么变成 INT4 的？**
假设使用对称量化，并且为了方便计算，我们将 INT4 的整数范围取为 [−7,7][-7,7][−7,7]。
给定一个浮点数向量：
W=[−2.1,−0.7,0.2,1.3]W=[-2.1,-0.7,0.2,1.3]W=[−2.1,−0.7,0.2,1.3]首先计算一个缩放系数 Scale：
s=max⁡∣W∣7=2.17=0.3s=\frac{\max |W|}{7} =\frac{2.1}{7}=0.3s=7max∣W∣​=72.1​=0.3接下来执行量化：
q=clip⁡(round⁡(Ws),−7,7)q=\operatorname{clip} \left(\operatorname{round}\left(\frac{W}{s}\right),-7,7\right)q=clip(round(sW​),−7,7)于是得到：
q=[−7,−2,1,4]q=[-7,-2,1,4]q=[−7,−2,1,4]现在这四个整数就可以分别用 4 bit 保存。
当我们想知道这些整数代表的原始浮点数时，执行反量化：
W^=sq\hat W=sqW^=sq结果如下：

| 原始值 WWW | INT4 整数 qqq | 反量化 W^\hat WW^ | 误差 |
| --- | --- | --- | --- |
| -2.1 | -7 | -2.1 | 0 |
| -0.7 | -2 | -0.6 | +0.1 |
| 0.2 | 1 | 0.3 | +0.1 |
| 1.3 | 4 | 1.2 | -0.1 |

**所谓量化误差，就是原始浮点数和反量化后的数值之差。**
你可以把论文中的 Equation 5 理解成上述量化与反量化操作合并成一个函数。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **1.3 Scale 为什么这么重要？**
Scale 决定了有限的整数编码能够覆盖多大的数值范围，以及相邻可表示数值之间的距离。
下面这个交互示例可以帮助你直观理解。

### **交互实验：量化位宽与 Scale**
量化覆盖范围 ±R**±****0.9**

![Image](assets/img-002.svg)
Scale
# **0.00709**
量化 MSE
# **0.40000**

| 原始值 | 量化后 | 误差 |
| --- | --- | --- |
| -2.10 | -0.900 | 1.200 |
| -0.70 | -0.702 | -0.002 |
| 0.20 | 0.198 | -0.002 |
| 1.30 | 0.900 | -0.400 |

尝试将范围调得特别大或特别小，观察舍入误差与截断误差的变化。这就出现了量化领域最基础的 Trade-off：

- Scale 太大：能够覆盖异常值，但普通数值的舍入误差变大。
- Scale 太小：普通数值能够被精确表示，但超过范围的数值会被截断。
**因此，量化并不仅仅是做一次 round 操作。怎样选择 Scale 本身就是一个优化问题。**

## **1.4 量化以后，矩阵乘法是怎么进行的？**
你可能会问，如果计算的时候还是要反量化成浮点数，那量化怎么加速计算呢？
假设权重和激活值分别被量化成整数：
X≈sxXq,W≈swWqX\approx s_xX_q,\quad W\approx s_wW_qX≈sx​Xq​,W≈sw​Wq​那么原始矩阵乘法可以近似为：
Y=XW≈sxsw(XqWq)Y=XW\approx s_xs_w(X_qW_q)Y=XW≈sx​sw​(Xq​Wq​)关键在于，可以先执行低精度矩阵乘法，再对累加结果进行缩放，而不是先把两个矩阵全部恢复成高精度。

![Image](assets/img-002.svg)
简化的计算原理。实际分组量化需要处理各组的 Scale，具体计算路径取决于硬件和 Kernel。这就是为什么 Weight-only Quantization 和 Weight-Activation Quantization 是不同的研究方向。
前者主要降低存储和访存成本；后者在硬件支持的情况下，还可以直接降低矩阵乘法的计算成本。

## **1.5 什么是 Calibration？**
Calibration（校准）就是：**利用少量有代表性的数据，确定量化器的参数。**
例如，对于一个已经训练好的神经网络：
Y=fθ(X)Y=f_\theta(X)Y=fθ​(X)我们可以构造它的量化版本：
Y^=fθ^,ϕ(X)\hat Y=f_{\hat\theta,\phi}(X)Y^=fθ^,ϕ​(X)其中 ϕ\phiϕ 表示量化参数，例如 Scale、Clipping Range、Rounding Parameters。
然后通过最小化输出误差来优化量化参数：
ϕ∗=arg⁡min⁡ϕEX∼Dcal[∥Y−Y^∥2]\phi^*=\arg\min_\phi \mathbb E_{X\sim\mathcal D_{\rm cal}} \left[\|Y-\hat Y\|^2\right]ϕ∗=argϕmin​EX∼Dcal​​[∥Y−Y^∥2]这和普通神经网络训练的区别在于：原始模型已经训练完成，我们主要优化的是量化器，而不是重新学习整个任务。

| 方法 | 含义 | 需要做什么 |
| --- | --- | --- |
| Naive Quantization | 直接量化 | 根据数值范围计算 Scale |
| PTQ | Post-Training Quantization | 在训练完成后校准量化器 |
| QAT | Quantization-Aware Training | 在训练或微调时模拟量化，优化模型参数 |

Q-Diffusion 属于 **PTQ**。
虽然它也需要运行优化器、计算梯度，但不需要重新执行原本的 Diffusion Model 训练任务。论文所说的 training-free，主要是指不需要重新训练生成模型，而不是完全没有优化过程。

# **二、传统 PTQ 的完整 Pipeline**
在读 Q-Diffusion 的方法之前，我们先建立一个传统量化算法的框架。
**① Pretrained Model**
加载已经训练好的 FP32 模型**② Calibration Dataset**
准备少量具有代表性的输入**③ Insert Quantizers**
在 Weight 和 Activation 上插入量化器**④ Initialize Quantizers**
初始化 Scale、Clipping Range 等参数**⑤ Reconstruction**
优化量化参数，减小与原模型的输出差异**⑥ Quantized Model**
保存低精度权重及量化参数**⑦ Evaluation**
测试模型性能、显存与计算效率这七个模块构成了很多 PTQ 论文的共同基础。
**在 2023 年 Q-Diffusion 出现之前，这套框架已经在图像分类、目标检测等领域被广泛研究。** 作者并没有从零发明一套量化算法，而是研究它在 Diffusion Model 中的失效原因。

# **三、作者发现了什么问题？**
对应论文 Section 3.1 和 3.2。
作者实际上发现了三个现象。

## **3.1 现象一：量化误差会跨去噪步传播**
普通分类网络：
y=fθ(x)y=f_\theta(x)y=fθ​(x)每张图片只需要进行一次完整的网络 forward。
但是 Diffusion Model：
xt−1=Ft(xt,ϵθ(xt,t))x_{t-1}=F_t(x_t,\epsilon_\theta(x_t,t))xt−1​=Ft​(xt​,ϵθ​(xt​,t))需要反复使用同一个神经网络。

### **传统神经网络量化**

![Image](assets/img-002.svg)

### **Diffusion Model 量化**

![Image](assets/img-002.svg)
每次网络计算的误差都会改变下一次网络计算的输入。这一点你学习 Flow Matching 时应该非常容易理解。
我们用 Euler Solver 举例：
xk+1=xk+h vθ(xk,tk)x_{k+1}=x_k+h\,v_\theta(x_k,t_k)xk+1​=xk​+hvθ​(xk​,tk​)量化以后：
x^k+1=x^k+h vq(x^k,tk)\hat x_{k+1}=\hat x_k+h\,v_q(\hat x_k,t_k)x^k+1​=x^k​+hvq​(x^k​,tk​)定义累计状态误差：
ek=x^k−xke_k=\hat x_k-x_kek​=x^k​−xk​那么：
ek+1=ek+h[vq(x^k,tk)−vθ(xk,tk)]\begin{aligned} e_{k+1}=e_k+h\big[ &v_q(\hat x_k,t_k)\\ -&v_\theta(x_k,t_k) \big] \end{aligned}ek+1​=ek​+h[−​vq​(x^k​,tk​)vθ​(xk​,tk​)]​进一步拆分：
ek+1=ek+h[vq(x^k)−vθ(x^k)]⏟当前量化误差+h[vθ(x^k)−vθ(xk)]⏟历史误差引起的输出变化e_{k+1}=e_k+ h\underbrace{[v_q(\hat x_k)-v_\theta(\hat x_k)]}_{\text{当前量化误差}} + h\underbrace{[v_\theta(\hat x_k)-v_\theta(x_k)]}_{\text{历史误差引起的输出变化}}ek+1​=ek​+h当前量化误差[vq​(x^k​)−vθ​(x^k​)]​​+h历史误差引起的输出变化[vθ​(x^k​)−vθ​(xk​)]​​也就是说，即使这一次网络计算完全没有新的量化误差，之前产生的误差也可能继续影响生成过程。
论文 Figure 3 就是在实验证明这个现象：INT4 直接量化的误差在连续去噪过程中显著增大。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
这是整个 Diffusion Quantization 研究领域非常重要的出发点。

## **3.2 现象二：不同时间步的 Activation Distribution 不同**
假设有一个 100 步的 Diffusion Model。
虽然每一步使用的是同一个网络：
ϵθ(xt,t)\epsilon_\theta(x_t,t)ϵθ​(xt​,t)但是 x100x_{100}x100​ 基本上是高斯噪声，而 x1x_1x1​ 已经非常接近生成结果。
因此，网络中间层的 Activation Distribution 也会随着 timestep 变化。

### **同一个网络层，不同去噪步的激活分布**

![Image](assets/img-002.svg)
EarlyMiddleLate原理示意图，不是原论文测得的分布；实际分布不一定由宽变窄。假设我们只拿最后 10 个 timestep 的数据进行 Calibration。
那么我们得到的 Scale 可能很适合最后 10 步，但在前 90 步完全不适合。
作者在 Figure 4 和 Figure 5 中验证了这一现象。
**问题的本质是 Calibration Distribution 与 Inference Distribution 不匹配。**

## **3.3 现象三：U-Net 的 Skip Connection 存在特殊的数值分布**
这是作者发现的第二类结构性问题。
U-Net 有 Encoder 和 Decoder，在对应层之间会通过 Skip Connection 拼接特征。

### **U-Net 的特征拼接**

![Image](assets/img-002.svg)
作者观察到，来自浅层和深层的特征在拼接之后，数值范围可能存在巨大差异。部分 shortcut 层的输入激活范围甚至达到相邻层的 200 倍。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
如果两个部分共享同一个 Scale，那么数值较小的那部分可能会遭到严重破坏。

# **四、Q-Diffusion 的两个核心创新**
到这里我们就可以理解这篇论文的方法了。

## **创新一：Timestep-aware Calibration**
既然不同 timestep 的激活分布不同，那么我们就应该让 Calibration Dataset 覆盖整个去噪过程。

### **Calibration Sampling Strategy**
只采样早期

![Image](assets/img-002.svg)
只采样中期

![Image](assets/img-002.svg)
只采样后期

![Image](assets/img-002.svg)
Q-Diffusion：均匀跨时间步采样

![Image](assets/img-002.svg)
纯噪声去噪过程生成结果具体的数据采集方法非常简单：

1. 使用原始全精度模型正常生成图片。
2. 在生成过程中保存中间状态 xtx_txt​ 和对应 timestep ttt。
3. 从均匀分布于整个去噪过程的时间步中抽取样本。
4. 将这些样本组成 Calibration Dataset。
例如论文 CIFAR-10 实验：

| 参数 | 数值 |
| --- | --- |
| 去噪步数 | 100 |
| 选中的时间步数 | 20 |
| 每个选中时间步的样本数 | 256 |
| Calibration Dataset 总大小 | 5120 |

Dcal={(xt(i),t)}\mathcal D_{\rm cal}=\{(x_t^{(i)},t)\}Dcal​={(xt(i)​,t)}这些 xtx_txt​ 直接来自预训练模型自身的生成轨迹。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
所以作者甚至不需要拿到原始的图像训练数据。对于文本条件生成，还需要额外收集文本条件。

### **收集完数据之后，如何优化量化器？**
这里作者借鉴了此前的量化研究 **BRECQ（ICLR 2021）** 和 Adaptive Rounding。
不是直接优化整个模型，而是把网络分成若干 Block，例如 ResNet Block 或 Transformer Block，然后逐个进行输出重建。

![Image](assets/img-002.svg)
优化目标可以简化写成：
Li=Ez∼Di[∥Bi(z)−B^i(z)∥22]\mathcal L_i= \mathbb E_{z\sim\mathcal D_i} \left[ \|B_i(z)-\hat B_i(z)\|_2^2 \right]Li​=Ez∼Di​​[∥Bi​(z)−B^i​(z)∥22​]这里的 BiB_iBi​ 是原始 Block，B^i\hat B_iB^i​ 是量化 Block。
Adaptive Rounding 的核心思想是：**不一定每一个权重都必须舍入到距离它最近的整数。**
例如两个权重同时向下舍入，可能在矩阵乘法结果中产生同方向的误差；如果一个向上、一个向下，整体输出误差反而可能更小。
因此权重量化要考虑网络计算结果，而不仅仅考虑单个权重的误差。
Q-Diffusion 首先校准所有 Block 的权重量化器，然后校准激活量化器的 Scale。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1
注意：**Q-Diffusion 并没有为每个 timestep 设置不同的位宽或独立的 Scale。** 它主要是用覆盖不同 timestep 的数据，来校准共享量化器。这一点在我们下一篇 TDQ 中会发生变化。

## **创新二：Split Shortcut Quantization**
假设 U-Net 要拼接两个 Activation：
X=[X1,X2]X=[X_1,X_2]X=[X1​,X2​]其中：
X1=[0.1,0.2,0.3]X_1=[0.1,0.2,0.3]X1​=[0.1,0.2,0.3]X2=[−7,3.5,7]X_2=[-7,3.5,7]X2​=[−7,3.5,7]如果它们拼接后统一使用对称 INT4 量化：
s=77=1s=\frac{7}{7}=1s=77​=1那么 X1X_1X1​ 中的三个数全部会被舍入成 0。

### **交互实验：拼接前还是拼接后量化？**
浅层特征 X₁ 的 Scale
# **1.000**
深层特征 X₂ 的 Scale
# **1.000**

| 来源 | 原始值 | 反量化值 |
| --- | --- | --- |
| X₁ | 0.10 | 0.000 |
| X₁ | 0.20 | 0.000 |
| X₁ | 0.30 | 0.000 |
| X₂ | -7.00 | -7.000 |
| X₂ | 3.50 | 4.000 |
| X₂ | 7.00 | 7.000 |

为便于理解使用 INT4 对称量化示例。Q-Diffusion 的主要联合量化实验采用 W4A8。解决方法非常直接：不要让数值范围完全不同的特征共享同一个量化器。
但这里还有一个关键问题。原本的计算是：
Y=XWY=XWY=XW如果我们把 XXX 拆成两个部分，权重 WWW 也要相应拆分：
X=[X1,X2]X=[X_1,X_2]X=[X1​,X2​]W=[W1W2]W= \begin{bmatrix} W_1\\ W_2 \end{bmatrix}W=[W1​W2​​]那么：
Y=X1W1+X2W2Y=X_1W_1+X_2W_2Y=X1​W1​+X2​W2​分别量化以后：
Y^=Q(X1)Q(W1)+Q(X2)Q(W2)\hat Y= Q(X_1)Q(W_1)+Q(X_2)Q(W_2)Y^=Q(X1​)Q(W1​)+Q(X2​)Q(W2​)这就是论文 Equation 6–8 的核心内容。

![Image](assets/img-002.svg)
arxiv.org这个创新没有修改 U-Net 的数学功能，而是改变了量化参数共享的范围。
它实际上揭示了后来很多论文都在研究的一个基本问题：
**哪些数值适合共享同一组量化参数？**
后来出现的 per-channel quantization、group-wise quantization、block-wise quantization，以及 Blackwell 的 microscaling 格式，都可以从这个角度理解。

# **五、作者如何证明方法有效？**
论文主要进行了三组无条件图像生成实验。

| Benchmark | FP32 FID | 传统 W4A8 | Q-Diffusion W4A8 |
| --- | --- | --- | --- |
| CIFAR-10 | 4.22 | 188.11 | **4.93** |
| LSUN-Bedrooms | 2.98 | 24.86 | **5.32** |
| LSUN-Churches | 4.06 | 14.92 | **4.12** |

FP32Linear W4A8Q-Diffusion W4A8050100150200CIFAR-10BedroomsChurches

- CIFAR-10: FP32 4.2, Linear W4A8 188.1, Q-Diffusion W4A8 4.9
- Bedrooms: FP32 3, Linear W4A8 24.9, Q-Diffusion W4A8 5.3
- Churches: FP32 4.1, Linear W4A8 14.9, Q-Diffusion W4A8 4.1
arxiv.org这篇论文最有价值的结果是：在完全相同的目标位宽下，改变 Calibration 和 Quantizer 的设计，能够极大地改善生成质量。
除此之外，作者还做了两类消融实验：

| 消融实验 | 想证明什么 |
| --- | --- |
| Figure 10：改变 Calibration Sampling Strategy | 均匀覆盖整个去噪过程比只覆盖部分时间步更好 |
| Figure 11：是否进行 Shortcut Splitting | 分别量化拼接特征可以改善低精度生成质量 |

作者还在附录中报告了一些没有成功的尝试。例如，根据不同时间步的方差进行非均匀采样，在相同样本预算下并没有超过均匀采样。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1
这其实非常值得学习。一个看起来更加复杂、更加有数学依据的方法，不一定比最简单的 Uniform Sampling 好。最终仍然由实验决定。
另外，论文主要报告模型大小、BOPs 和生成质量，而不是现代原生低精度 GPU 上的端到端延迟。它也没有把 Softmax、Normalization 等所有计算都降到 4 bit 或 8 bit。因此我们不能把论文的理论计算量下降直接解释成实际加速倍数。

# **六、把这篇论文放回我们的研究地图**

### **Q-Diffusion 修改了哪些模块？**
01
Calibration Data
跨 timestep 均匀采样02
Quantizer Design
Split Shortcut Quantization03
Precision Allocation
没有提出新的动态位宽分配方法04
Optimization
继承已有的 Block Reconstruction 和 Adaptive Rounding05
Sampling Process
没有重新设计去噪求解器06
Hardware Execution
不是论文的核心贡献这篇论文实际上只需要重点创新两个模块，就能够形成一篇 ICCV 论文。
而它的两个创新都来自对已有模型运行过程的观察：

| 观察到的现象 | 提出的创新 |
| --- | --- |
| 激活分布随时间变化 | 跨时间步采集校准数据 |
| 不同来源的特征数值范围不一致 | 分别设置量化器 |
| 量化误差跨去噪步传播 | 说明降低各步量化误差的重要性，但没有直接修改求解器 |

最后一行特别重要。作者发现了误差传播问题，但并没有直接解决生成过程中的误差传播机制。这也给后面的 PTQD 等论文留下了研究空间。

# **七、读完这篇论文，你应该获得的研究思维**
假设你是 2023 年的研究者，已经有了 BRECQ 量化代码，你想尝试在 Diffusion Model 上做研究。
你不需要一开始就想出一个复杂的数学算法。你可以先量化模型，发现效果很差，然后做三个诊断实验：

- **沿时间维度统计**：每个 timestep 的激活分布是否不同？
- **沿网络深度统计**：哪些 Layer 的激活值异常？
- **沿生成轨迹统计**：量化误差是否随迭代传播？
每一个诊断结果，都可能对应研究地图中的一个新改法。
这就是 Q-Diffusion 最值得我们学习的地方：**先测量模型的实际行为，再利用模型特有的结构改造已有算法。**

## **下一篇：TDQ — NeurIPS 2023**
我们现在已经知道 Q-Diffusion 的做法：
s∗=arg⁡min⁡sExt,t[Lquant]s^*=\arg\min_s \mathbb E_{x_t,t} [\mathcal L_{\rm quant}]s∗=argsmin​Ext​,t​[Lquant​]它使用来自不同时间步的数据，寻找共享的量化参数。
那么，一个非常自然的研究问题就出现了：
**既然不同 timestep 的激活分布本身就不一样，为什么还要强迫所有 timestep 共享同一个 Scale？**
为什么不能让：
s=sϕ(t)s=s_\phi(t)s=sϕ​(t)在每次去噪时，根据当前 timestep 动态生成 Scale？
这恰好就是 TDQ: Temporal Dynamic Quantization for Diffusion Models 要研究的问题。
两篇论文从同一个现象出发，却选择了不同的研究模块。下一篇我们就可以重点理解这种区别。

## Turn 6

### 👤 Wilson

行，带我看下一篇 tdq

### 🤖 Chatgpt

# **TDQ：Temporal Dynamic Quantization for Diffusion Models**
**NeurIPS 2023 · POSTECH & SqueezeBits**
论文原文 ｜ GitHub
这篇论文和上一篇 Q-Diffusion 的关系非常有意思。两篇论文观察到了同一个现象，却给出了不同的解决方案。

|  | Q-Diffusion | TDQ |
| --- | --- | --- |
| 共同发现 | 激活分布随时间步变化 | 激活分布随时间步变化 |
| 修改对象 | 校准数据 | 激活量化器 |
| Scale | 每个量化器固定 | 随 timestep 改变 |
| 训练方式 | PTQ | PTQ / QAT |
| 核心创新 | 让校准数据覆盖所有时间步 | 让量化参数适应不同时间步 |

**Q-Diffusion 改变了量化器学习的数据，TDQ 改变了量化器本身的表达能力。**
先看 TDQ 的实验结果：

### **CIFAR-10 · DDIM · QAT**
FID 越低，生成质量越好。2468W8A8W4A8W8A4W4A4W3A3

- W8A8: LSQ（静态量化） 3.9, TDQ 3.8
- W4A8: LSQ（静态量化） 4.5, TDQ 4.1
- W8A4: LSQ（静态量化） 6.2, TDQ 4.6
- W4A4: LSQ（静态量化） 7.3, TDQ 4.5
- W3A3: LSQ（静态量化） 7.6, TDQ 6.5
W4A4 静态量化
# **7.30**
W4A4 TDQ
# **4.48**
原论文 Table 1。仅修改量化方案，在相同目标位宽下显著改善生成质量。
![Image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32)
proceedings.neurips.cc
# **一、作者到底发现了什么？**
上一篇论文中，我们已经学习过量化误差的两个来源：

- **Rounding Error（舍入误差）**：原始数值在量化范围内，但无法被精确表示。
- **Truncation Error（截断误差）**：原始数值超出了量化器能够表达的范围。
TDQ 发现，在 Diffusion Model 中，同一个网络层在不同去噪时间步，可能需要完全不同的量化范围。
例如，假设某一层的 Activation 在三个去噪阶段具有以下范围：

### **同一个网络层的激活范围**
去噪早期
[-7, 7]
![Image](assets/img-002.svg)
去噪中期
[-3, 3]
![Image](assets/img-002.svg)
去噪后期
[-1, 1]
![Image](assets/img-002.svg)
示意数据。原论文 Figure 2 实际测量了多个网络层随去噪过程变化的激活范围。如果采用 INT4 对称量化，整数表示范围为 [−7,7][-7,7][−7,7]，那么三个阶段各自合适的 Scale 可能分别为：
searly=1s_{\mathrm{early}}=1searly​=1smiddle=3/7≈0.429s_{\mathrm{middle}}=3/7\approx0.429smiddle​=3/7≈0.429slate=1/7≈0.143s_{\mathrm{late}}=1/7\approx0.143slate​=1/7≈0.143Q-Diffusion 虽然使用这三个阶段的数据一起校准，但最终对于同一个激活量化器，仍然只能得到一个共享的 Scale。
TDQ 作者认为，这样的设计本身就限制了量化效果。
他们进一步做了一个统计实验，计算各层激活变化与 timestep 之间的 Pearson 相关系数。

### **激活值变化的时间相关性**

# **62.1%**
**中等及以上相关性**
|r| > 0.5
# **38.8%**
**强相关性**
|r| > 0.7论文 Section 3.3。强相关层是前一组的子集。proceedings.neurips.cc这个实验很关键。它说明大量网络层的激活变化并非完全随机，而是与去噪时间存在一定规律。
**既然这个规律存在，我们就可以学习它。**

# **二、三种量化范式：TDQ 究竟改变了什么？**
在理解 TDQ 之前，我们应该区分三种量化方式。

### **1. Static Quantization**

![Image](assets/img-002.svg)
sl=constants_l=\text{constant}sl​=constant部署前确定每层的 Scale，之后不再改变。Q-Diffusion 属于这一类。

### **2. Input-dependent Dynamic Quantization**

![Image](assets/img-002.svg)
sl=g(Xl)s_l=g(X_l)sl​=g(Xl​)每次 forward 时根据实际 Activation 计算 Scale。更加灵活，但可能引入额外的统计计算和访存。

### **3. Temporal Dynamic Quantization**

![Image](assets/img-002.svg)
sl=fϕl(t)s_l=f_{\phi_l}(t)sl​=fϕl​​(t)只根据已知的 timestep 决定 Scale。不需要实时分析 Activation。
TDQ 最聪明的地方是选择了一个特殊的条件变量：**timestep 是推理前就已经知道的信息。**
因此，虽然量化参数是动态变化的，但它们可以在部署前全部计算好。

# **三、TDQ Module 的具体网络结构**
对应原论文 Figure 4、Equation 6–8。
假设 Diffusion Model 有 100 个需要量化 Activation 的位置，那么 TDQ 可以为每个位置分别配备一个小型 MLP，负责预测该位置的 Scale。
对于第 lll 个量化器：
sl(t)=fϕl(enc⁡(t))s_l(t)=f_{\phi_l}(\operatorname{enc}(t))sl​(t)=fϕl​​(enc(t))网络输入只有一个信息：当前 timestep。
网络输出只有一个标量：Scale。

### **TDQ Module Architecture**

![Image](assets/img-002.svg)
根据论文 Supplementary Table 3 绘制。proceedings.neurips.cc
## **3.1 为什么要进行 Frequency Encoding？**
你应该在 Diffusion Model 和 Transformer 中见过这种编码方式。
原始输入是一个标量 ttt，作者将其转换为不同频率的正弦、余弦特征：
e2i(t)=sin⁡(t100002i/d)e_{2i}(t)= \sin\left(\frac{t}{10000^{2i/d}}\right)e2i​(t)=sin(100002i/dt​)e2i+1(t)=cos⁡(t100002i/d)e_{2i+1}(t)= \cos\left(\frac{t}{10000^{2i/d}}\right)e2i+1​(t)=cos(100002i/dt​)其中 d=128d=128d=128。
如果直接将 ttt 输入 MLP，网络可能很难学习随时间快速变化的局部规律。引入频率编码可以帮助 MLP 拟合更复杂的 Scale 曲线。
最后一层使用 Softplus：
Softplus⁡(x)=log⁡(1+ex)\operatorname{Softplus}(x)=\log(1+e^x)Softplus(x)=log(1+ex)因为 Scale 必须是正数。

## **3.2 输出的 Scale 是什么样的？**
假设我们训练了三个不同网络层的 TDQ Module，它们可能学习到完全不同的函数。

### **不同网络层学习不同的 Scale 函数**

![Image](assets/img-002.svg)
Layer ALayer BLayer C示意曲线。原论文 Figure 9 展示了实际学习到的多层 Scale 曲线。注意黄色曲线。如果某一层的激活分布几乎不随时间变化，那么 TDQ 也可以学习一个接近常数的函数，退化成普通的静态量化器。
这意味着作者不需要手工规定哪些 Layer 应该使用动态量化。

# **四、这个 MLP 到底是怎么训练的？**
这是理解这篇论文最关键的技术细节。
**作者没有给 MLP 构造 Scale 的 Ground Truth，而是通过量化后的模型损失，直接端到端优化 MLP。**
假设原始量化公式为：
q=clip⁡(round⁡(x/s)+z,n,p)q=\operatorname{clip} \left( \operatorname{round}(x/s)+z,n,p \right)q=clip(round(x/s)+z,n,p)x^=s(q−z)\hat x=s(q-z)x^=s(q−z)其中 zzz 是 zero point，n,pn,pn,p 是整数表示的上下界。
原来 sss 是一个可学习的标量，现在替换成：
s=fϕ(t)s=f_\phi(t)s=fϕ​(t)于是量化误差变成了 MLP 参数 ϕ\phiϕ 的函数。

## **4.1 一个问题：Round 不可导，怎么办？**
量化领域有一个非常重要的技术，叫 **STE（Straight-Through Estimator，直通估计器）**。
假设：
y=round⁡(x)y=\operatorname{round}(x)y=round(x)在数学上，Round 函数几乎处处导数为零。这意味着如果直接反向传播，模型就很难通过它学习。
STE 的做法是：
Forward:y=round⁡(x)\text{Forward:}\quad y=\operatorname{round}(x)Forward:y=round(x)Backward:∂y∂x≈1\text{Backward:}\quad \frac{\partial y}{\partial x}\approx1Backward:∂x∂y​≈1也就是说，前向传播时真正模拟量化，反向传播时使用一个近似梯度。Clipping 的梯度则需要另外处理。
最简单的 PyTorch 实现是：
前向输出是 `x.round()`，反向梯度则可以沿着第一个 `x` 传递。
有了 STE，我们就可以计算：
∂L∂ϕ≈∂L∂x^∂x^∂s∂s∂ϕ\frac{\partial \mathcal L}{\partial\phi} \approx \frac{\partial \mathcal L}{\partial\hat x} \frac{\partial\hat x}{\partial s} \frac{\partial s}{\partial\phi}∂ϕ∂L​≈∂x^∂L​∂s∂x^​∂ϕ∂s​从而更新产生 Scale 的 MLP。
这也是 LSQ 等量化感知训练方法的基本思路。

## **4.2 TDQ + QAT**
如果采用 QAT，训练目标仍然是原本的 Diffusion Loss。
LQAT=Ex0,ϵ,t[∥ϵ−ϵθ,ϕq(xt,t)∥22]\mathcal L_{\mathrm{QAT}} = \mathbb E_{x_0,\epsilon,t} \left[ \|\epsilon- \epsilon_{\theta,\phi}^{q}(x_t,t)\|_2^2 \right]LQAT​=Ex0​,ϵ,t​[∥ϵ−ϵθ,ϕq​(xt​,t)∥22​]其中：

- θ\thetaθ：Diffusion Model 的模型参数。
- ϕ\phiϕ：TDQ Module 的参数。
两者都可以在训练过程中更新。

![Image](assets/img-002.svg)
绿色虚线表示反向传播。模型权重和 Scale Generator 共同优化。作者的 QAT 实验训练了 200K iterations，并不是只调整几个 Scale 就获得了前面的 W4A4 结果。

## **4.3 TDQ + PTQ**
如果采用 PTQ，就不需要重新学习 Diffusion Model 的生成任务。
我们仍然使用上一篇 Q-Diffusion 介绍过的 Block Reconstruction。
LPTQ=EXl,t[∥Bl(Xl,t)−Blq(Xl,t;ϕl)∥2]\mathcal L_{\mathrm{PTQ}} = \mathbb E_{X_l,t} \left[ \|B_l(X_l,t)-B_l^q(X_l,t;\phi_l)\|^2 \right]LPTQ​=EXl​,t​[∥Bl​(Xl​,t)−Blq​(Xl​,t;ϕl​)∥2]原始模型权重保持冻结，主要优化量化参数以及生成动态 Scale 的 MLP。
论文使用 PTQ4DM 作为主实验基线，校准集包含 5120 个样本。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32)proceedings.neurips.cc+1
所以 TDQ 本质上是一个**可以插入已有 PTQ / QAT Pipeline 的独立模块**，而不是一套全新的训练框架。

# **五、为什么推理时没有额外的 MLP 开销？**
这里是 TDQ 最值得学习的工程设计。
假设我们有 100 个 Activation Quantizer，使用 50 步 DDIM 进行推理。
我们在部署前已经知道这 50 个 timestep 分别是多少。
因此，可以提前执行：
真正进行推理的时候：
MLP 完全不需要在推理过程中运行。
这张表只需要保存：
100×50=5000100\times50=5000100×50=5000个标量。如果用 FP32 保存，只有约 20 KB。

### **训练与部署阶段的区别**
**Training**
Timestep → MLP → Scale → Quantization
**Offline Precomputation**

| Layer | t=1000 | t=800 | t=600 |
| --- | --- | --- | --- |
| Layer 1 | 0.12 | 0.10 | 0.08 |
| Layer 2 | 0.07 | 0.09 | 0.11 |
| Layer 3 | 0.03 | 0.03 | 0.03 |

示例 Lookup Table，非论文实测参数。**Inference**
Timestep → Lookup Scale → Quantization
论文所说的 zero inference overhead，指的是不需要额外运行 MLP，也不需要在线统计激活分布。实际部署仍然需要读取 Scale，具体延迟取决于 kernel 实现。
**TDQ 是动态量化，但它的动态行为可以在部署前确定。**

# **六、为什么不直接训练一张 Lookup Table？**
如果我是审稿人，我一定会问这个问题。
既然最终部署的时候用的是一张表，为什么不直接学习：
S∈RL×TS\in\mathbb R^{L\times T}S∈RL×T对于每个 Layer 和 Timestep，直接设置一个可学习的 Scale？
为什么还需要 MLP、Frequency Encoding 等设计？
作者确实做了这个实验。

### **直接学习 Scale vs. TDQ**
CIFAR-10 · DDIM · W4A4 QAT · FID ↓1 个 Scale（静态）
7.30
10 个 Scale
4.75
50 个 Scale
5.17
100 个 Scale
4.88
1000 个 Scale
5.53
TDQ MLP
4.48
原论文 Table 3。proceedings.neurips.cc这里出现了一个很有意思的现象：**不是 Scale 数量越多，效果就越好。**
直接学习 1000 个独立 Scale 时，每个 Scale 只能利用对应时间步的梯度进行更新。
而 TDQ 使用同一个 MLP 表示整条时间曲线：
s(t)=fϕ(t)s(t)=f_\phi(t)s(t)=fϕ​(t)在不同时间步计算出的梯度都会更新共享参数 ϕ\phiϕ。
这使得不同时间步之间可以共享训练信息，也便于为新的采样时间点生成 Scale。
不过，这个结论存在一个非常值得研究的例外。
作者在附录中发现，在 PTQ 的小校准集条件下，原版 TDQ MLP 容易过拟合。有时直接学习多个 Scale 反而更好。
于是他们提出了 **TDQ-thin**：使用更小的三层 MLP，隐藏维度为 16，并且移除频率编码。

| LDM · Churches · PTQ | W4A8 FID | W4A6 FID |
| --- | --- | --- |
| 单一 Scale（Q-Diffusion） | 76.36 | 158.07 |
| 20 组 Scale | 29.87 | **47.39** |
| 原版 TDQ | 44.88 | 120.53 |
| TDQ-thin | **28.74** | 55.27 |

proceedings.neurips.cc这组实验很值得我们记住。复杂的神经网络不是必然优于简单的参数表。对于数据较少的 PTQ，函数的表达能力和可学习性之间仍然存在权衡。

# **七、论文最终是怎么刷榜的？**
作者选择了两种模型、两个数据集、两种训练范式。

| 模型 | 数据集 | 分辨率 |
| --- | --- | --- |
| DDIM | CIFAR-10 | 32×32 |
| Latent Diffusion Model | LSUN-Churches | 256×256 |

主要比较不同位宽下的 FID。
例如 PTQ 实验：

### **CIFAR-10 · DDIM · PTQ**
06121824W8A8W8A7W8A6

- W8A8: PTQ4DM 6.2, TDQ 6
- W8A7: PTQ4DM 6.2, TDQ 5.8
- W8A6: PTQ4DM 22.4, TDQ 5.7
全精度模型 FID 为 5.59。原论文 Table 2。proceedings.neurips.cc当 Activation 降到 6 bit 时，传统 PTQ4DM 的生成质量显著退化，而 TDQ 仍然保持了接近全精度的表现。
除此之外，作者还有一组很重要的实验：改变去噪步数。
他们将 DDIM 的采样步数从 100 降到 50、25、10，发现 TDQ 的 FID 退化趋势比静态 LSQ 更接近全精度模型。这证明 TDQ 不只是对某一个固定的推理步数有效。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32)proceedings.neurips.cc
这里需要区分：论文的 W4A4 结果主要来自 QAT，而主文 PTQ 实验主要研究 W8A8 到更低激活位宽。不能将 QAT 的效果直接当成无须微调的 PTQ 效果。

# **八、将 TDQ 放回我们的研究地图**
01
Calibration Data
继承已有校准方法02
Quantizer Design
将静态 Scale 替换为时间条件函数03
Precision Allocation
动态分配数值范围，而不是位宽04
Optimization
继承 LSQ / Block Reconstruction05
Sampling Process
不改变采样求解器06
Hardware Execution
离线预计算，推理查表注意，TDQ 没有改变 W4A4 的位宽，也没有设计一种新的整数表示格式。
它只把一个原本固定的参数变成了一个条件函数。
这是机器学习研究中非常常见、而且非常有效的创新范式：
Static Parameter⟶Conditional Function\boxed{\text{Static Parameter} \longrightarrow \text{Conditional Function}}Static Parameter⟶Conditional Function​
# **九、我们读完两篇论文后，已经可以建立怎样的研究认识？**
现在把两篇论文抽象到同一个数学框架下。
假设第 lll 层在时间步 ttt 的量化相关损失是：
Ll(s,t)\mathcal L_l(s,t)Ll​(s,t)**Q-Diffusion：寻找一个适用于所有时间步的 Scale。**
sl∗=arg⁡min⁡slEt[Ll(sl,t)]s_l^*= \arg\min_{s_l} \mathbb E_t[\mathcal L_l(s_l,t)]sl∗​=argsl​min​Et​[Ll​(sl​,t)]**TDQ：寻找一个根据时间步输出 Scale 的函数。**
ϕl∗=arg⁡min⁡ϕlEt[Ll(fϕl(t),t)]\phi_l^*= \arg\min_{\phi_l} \mathbb E_t[ \mathcal L_l(f_{\phi_l}(t),t) ]ϕl∗​=argϕl​min​Et​[Ll​(fϕl​​(t),t)]后者增加了量化器的表达能力。
而接下来的研究者还可以继续思考：

| 条件函数 | 可以形成的研究问题 |
| --- | --- |
| s=f(t)s=f(t)s=f(t) | 时间感知量化，TDQ |
| s=f(t,c)s=f(t,c)s=f(t,c) | 生成条件感知量化 |
| s=f(t,X)s=f(t,X)s=f(t,X) | 激活分布感知量化 |
| s=f(t,Xprev)s=f(t,X_{\rm prev})s=f(t,Xprev​) | 利用历史特征预测量化参数 |
| b=f(t,X)b=f(t,X)b=f(t,X) | 动态位宽分配 |
| b=f(t,srobot)b=f(t,s_{\rm robot})b=f(t,srobot​) | 机器人任务状态感知的精度分配 |

这些并不都是尚未有人研究的 Idea，而是我们后续阅读文献时应该追踪的研究方向。
从我们的 π₀.₅ 研究出发，TDQ 还有一个直接的启示：**不一定要等到 Activation 被计算出来以后，才能决定怎样量化它。** 已知的 timestep、历史动作和之前计算的视觉特征，都可能提供足够的信息。
当然，Blackwell 的 NVFP4 本身就具有细粒度缩放机制，不能假设 2023 年整数 per-tensor 量化中的收益会原样迁移过来。这需要单独实验验证。

## **下一篇：PTQD — NeurIPS 2023**
Q-Diffusion
改进校准数据和量化分组TDQ
动态生成量化 ScalePTQD
直接修正去噪过程中的量化误差PTQ4DiT
利用 Diffusion Transformer 的结构ViDiT-Q
混合精度分配SVDQuant
低秩分解与低比特计算Q-Diffusion 和 TDQ 都在努力降低每一次网络 forward 的量化误差。
但 **PTQD** 提出了一个不同的问题：假设量化误差无法完全消除，那么能不能利用 Diffusion Model 本身的数学性质，通过修改采样过程来抵消这些误差？
这是我们第一次从 **Quantizer Design** 走向 **Sampling Process Design**。下一篇会涉及量化噪声的统计建模、相关性、偏差校正以及扩散过程的方差修正，数学上会更有意思。

## Turn 7

### 👤 Wilson

tdq不也是quantizer研究吗？啥是precisin allocation？然后我们读一下ptqd这篇文章

### 🤖 Chatgpt

对，你这个纠正是有道理的。**TDQ 应该主要归类到 Quantizer Design，而不是 Precision Allocation。** 我之前对这两个模块的划分不够严格，我们先把研究地图修正一下，再读 PTQD。

# **一、Quantizer Design 和 Precision Allocation 的区别**
假设我们要量化一个神经网络中的激活值，可以把量化器统一表示为：
X^=Q(X;b,s,z,g)\hat X=Q(X;b,s,z,g)X^=Q(X;b,s,z,g)
| 参数 | 含义 |
| --- | --- |
| bbb | Bit-width，量化位宽 |
| sss | Scale，缩放系数 |
| zzz | Zero point，零点 |
| ggg | Granularity，量化分组粒度 |

**Quantizer Design 研究的是：给定一个精度预算，怎样更好地表示数值。**
**Precision Allocation 研究的是：怎样将不同的精度预算分配给不同的计算单元。**
**Quantizer Design**

![Image](assets/img-002.svg)
位宽固定，改变 Scale、数值分布或量化方式。**Precision Allocation**

![Image](assets/img-002.svg)
根据重要性，为不同计算单元分配不同位宽。比如同一个 10 步 Flow Matching 模型：

- **TDQ**：10 步全部使用 INT4，但每一步的 Scale 不同，即 s=f(t)s=f(t)s=f(t)。
- **Mixed Precision**：前 8 步使用 FP4，最后 2 步使用 FP8，即 b=f(t)b=f(t)b=f(t)。
它们改变的是两个不同的变量。两种方法甚至可以同时使用。
严格来说，Precision Allocation 可以沿多个维度展开：

| 分配维度 | 举例 |
| --- | --- |
| Layer-wise | 敏感层 FP8，其他层 FP4 |
| Channel-wise | 重要通道使用更高位宽 |
| Token-wise | 重要 token 使用更高位宽 |
| Timestep-wise | 关键去噪步使用更高位宽 |
| State-wise | 机器人执行关键动作时使用 FP8 |

因此，我们目前读过的论文应该重新归类为：

| 研究模块 | Q-Diffusion | TDQ |
| --- | --- | --- |
| Calibration Data | 核心创新 | 继承 |
| Quantizer Design | Split Shortcut | **Temporal Dynamic Scale** |
| Precision Allocation | 非核心创新 | 非核心创新 |
| Optimization | 继承 | 继承 |
| Sampling Process | 未修改 | 未修改 |

接下来要读的 PTQD 则真正进入了一个新的模块：**Sampling Process Design**。

# **二、PTQD：Accurate Post-Training Quantization for Diffusion Models**
NeurIPS 2023 · 浙江大学 & Monash University
论文原文 ｜ GitHub
这篇论文的研究思路和前面两篇有明显区别。
假设我们已经使用 Q-Diffusion 或者 TDQ 得到了一个量化模型，但它仍然存在量化误差。
前两篇论文的思路是继续改进量化器，而 PTQD 的作者提出了另一个问题：
**既然 Diffusion Model 本身就是一个涉及噪声的生成过程，那么能不能把量化误差也当作一种噪声，利用扩散过程的数学性质消除它？**

### **ImageNet 256×256 · LDM-4 · 250 步采样**
相同模型、相同 W4A8 位宽下的生成质量比较。FP32
**5.05**
Q-Diffusion
**5.37**
PTQD
**5.11**
相对 FP32 的 FID 增量
# **+0.06**
理论 Bit Operations 压缩
# **19.96×**
原论文 Table 2。FID 越低越好，BOPs 不代表实测 GPU 加速倍数。
![Image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32)
proceedings.neurips.cc
## **2.1 先建立 Diffusion 的数学基础**
你比较熟悉 Flow Matching，但这篇论文的主要数学推导建立在 DDPM 上。
我们不需要重新学习整个 DDPM，只需要理解它的一步采样公式。
在训练过程中，将干净样本 x0x_0x0​ 与高斯噪声混合：
xt=αˉtx0+1−αˉtϵx_t=\sqrt{\bar\alpha_t}x_0+ \sqrt{1-\bar\alpha_t}\epsilonxt​=αˉt​​x0​+1−αˉt​​ϵ其中：
ϵ∼N(0,I)\epsilon\sim\mathcal N(0,I)ϵ∼N(0,I)神经网络的任务是根据 xtx_txt​ 和 ttt 预测噪声：
ϵθ(xt,t)\epsilon_\theta(x_t,t)ϵθ​(xt​,t)在反向生成过程中，DDPM 的一次更新可以写成：
xt−1=1αt(xt−βt1−αˉtϵθ(xt,t))+σtz\boxed{ x_{t-1}= \frac{1}{\sqrt{\alpha_t}} \left( x_t- \frac{\beta_t}{\sqrt{1-\bar\alpha_t}} \epsilon_\theta(x_t,t) \right) +\sigma_t z }xt−1​=αt​​1​(xt​−1−αˉt​​βt​​ϵθ​(xt​,t))+σt​z​其中：
z∼N(0,I)z\sim\mathcal N(0,I)z∼N(0,I)为了减少公式复杂度，我把它重新整理成：
xt−1=Atxt−Btϵθ(xt,t)⏟预测的均值+σtz⏟主动注入的随机噪声x_{t-1}= \underbrace{A_tx_t-B_t\epsilon_\theta(x_t,t)}_{\text{预测的均值}} + \underbrace{\sigma_tz}_{\text{主动注入的随机噪声}}xt−1​=预测的均值At​xt​−Bt​ϵθ​(xt​,t)​​+主动注入的随机噪声σt​z​​其中 At,Bt,σtA_t,B_t,\sigma_tAt​,Bt​,σt​ 都是采样器确定的系数。

![Image](assets/img-002.svg)
**特别注意：预测出来的噪声** ϵθ\epsilon_\thetaϵθ​ **和主动注入的随机噪声** σtz\sigma_tzσt​z **是两回事。**
前者用于计算去噪方向，后者是随机采样过程的一部分。理解这个区别，就能理解 PTQD 最重要的创新。

# **三、量化之后，数学公式发生了什么变化？**
假设原始的网络输出是：
ϵθ(xt,t)\epsilon_\theta(x_t,t)ϵθ​(xt​,t)而量化后的输出是：
ϵ^θ(xt,t)\hat\epsilon_\theta(x_t,t)ϵ^θ​(xt​,t)定义 Quantization Noise：
Δt=ϵ^θ(xt,t)−ϵθ(xt,t)\Delta_t=\hat\epsilon_\theta(x_t,t) -\epsilon_\theta(x_t,t)Δt​=ϵ^θ​(xt​,t)−ϵθ​(xt​,t)这里的 Quantization Noise 不是人为采样出来的随机数，而是低精度网络与原始网络在**相同输入下的输出差异**。
将其代入原来的 DDPM 公式：
x^t−1=Atxt−Bt(ϵθ+Δt)+σtz\hat x_{t-1}= A_tx_t-B_t(\epsilon_\theta+\Delta_t)+\sigma_tzx^t−1​=At​xt​−Bt​(ϵθ​+Δt​)+σt​z展开：
x^t−1=Atxt−Btϵθ+σtz−BtΔt\boxed{ \hat x_{t-1}= A_tx_t-B_t\epsilon_\theta +\sigma_tz -B_t\Delta_t }x^t−1​=At​xt​−Bt​ϵθ​+σt​z−Bt​Δt​​你可以看到，量化实际上给原本的生成过程引入了一个额外的扰动项：
−BtΔt-B_t\Delta_t−Bt​Δt​那么这个扰动项究竟有什么样的统计性质？
这就是作者真正开始做研究的地方。

# **四、核心发现：量化误差不是纯随机噪声**
这是 PTQD 最重要的 observation。
我们通常容易认为，量化误差就是一些随机的数值扰动，例如：
ϵ^=ϵ+δ,δ∼N(0,σ2)\hat\epsilon=\epsilon+\delta,\qquad \delta\sim\mathcal N(0,\sigma^2)ϵ^=ϵ+δ,δ∼N(0,σ2)但作者将全精度模型和量化模型在相同输入下的输出进行比较，发现量化误差与原始输出存在很强的线性相关性。

### **Figure 2：量化误差与原始输出的相关性**

![Image](assets/img-002.svg)
根据原论文 Figure 2 绘制的原理示意图，散点为模拟数据。t = 199
# **0.98**
R²t = 100
# **0.72**
R²t = 0
# **0.85**
R²以上 R² 为原论文在 LSUN-Churches 上报告的真实数据。proceedings.neurips.cc这意味着什么？
假设模型原本应该输出：
ϵ=[1,2,3,−2,−1]\epsilon=[1,2,3,-2,-1]ϵ=[1,2,3,−2,−1]量化后的输出可能是：
ϵ^=[1.2,2.4,3.6,−2.4,−1.2]\hat\epsilon=[1.2,2.4,3.6,-2.4,-1.2]ϵ^=[1.2,2.4,3.6,−2.4,−1.2]虽然每个元素都存在量化误差，但这些误差具有非常明显的规律：
Δ=0.2ϵ\Delta=0.2\epsilonΔ=0.2ϵ整个输出被放大了 20%。
如果误差真的具有这种结构，我们甚至不需要知道原始的全精度输出，只需要将量化模型的输出除以 1.2，就能够恢复原来的结果。
当然，真实模型中的误差没有这么完美，因此作者将量化误差拆分成两个部分。
Δt=ktϵθ+rt\boxed{\Delta_t=k_t\epsilon_\theta+r_t}Δt​=kt​ϵθ​+rt​​其中：

- ktϵθk_t\epsilon_\thetakt​ϵθ​：Correlated Noise，与原始输出线性相关的部分。
- rtr_trt​：Uncorrelated Noise，线性拟合后剩下的残差。

### **Quantization Noise Decomposition**
**Total Quantization Error**
Δt\Delta_tΔt​

![Image](assets/img-003.svg)
**Correlated**
ktϵθk_t\epsilon_\thetakt​ϵθ​
系统性的幅度偏差**Uncorrelated**
rtr_trt​
剩余残差这是论文 Equation 7。
这里的 ktk_tkt​ 是线性回归系数，不是 Pearson 相关系数。

## **4.1 为什么会出现相关性？**
作者认为，Normalization Layer 是这种相关性的来源之一。
假设原来的激活值为 YYY，量化误差为 ΔY\Delta YΔY。
经过 Normalization：
Z=Y−μσZ=\frac{Y-\mu}{\sigma}Z=σY−μ​量化后：
Z^=Y+ΔY−μ^σ^\hat Z= \frac{Y+\Delta Y-\hat\mu}{\hat\sigma}Z^=σ^Y+ΔY−μ^​​即使暂时假设两个版本的均值相同，两者的差异仍然包含：
Z^−Z=(1σ^−1σ)(Y−μ)+ΔYσ^\hat Z-Z= \left(\frac{1}{\hat\sigma} -\frac{1}{\sigma}\right)(Y-\mu) + \frac{\Delta Y}{\hat\sigma}Z^−Z=(σ^1​−σ1​)(Y−μ)+σ^ΔY​注意第一项。
即使进入 Normalization 之前的量化误差与 YYY 不相关，只要量化改变了激活值的标准差，Normalization 之后就可能产生与原始激活值相关的误差。
这给出了量化误差具有系统性结构的一个数学解释，而不仅仅是实验观察。

# **五、三个量化误差修正方法**
作者接下来分别处理不同的误差成分。

## **5.1 CNC：Correlated Noise Correction**
首先处理相关误差。
因为：
Δt=ktϵθ+rt\Delta_t=k_t\epsilon_\theta+r_tΔt​=kt​ϵθ​+rt​所以量化模型输出为：
ϵ^θ=ϵθ+Δt=(1+kt)ϵθ+rt\begin{aligned} \hat\epsilon_\theta &=\epsilon_\theta+\Delta_t\\ &=(1+k_t)\epsilon_\theta+r_t \end{aligned}ϵ^θ​​=ϵθ​+Δt​=(1+kt​)ϵθ​+rt​​直接除以 1+kt1+k_t1+kt​：
ϵCNC=ϵ^θ1+kt\boxed{ \epsilon_{\mathrm{CNC}}= \frac{\hat\epsilon_\theta}{1+k_t} }ϵCNC​=1+kt​ϵ^θ​​​展开：
ϵCNC=ϵθ+rt1+kt\epsilon_{\mathrm{CNC}} = \epsilon_\theta+ \frac{r_t}{1+k_t}ϵCNC​=ϵθ​+1+kt​rt​​相关误差被消除了。

### ktk_tkt​ **怎么获得？**
非常简单，不需要训练一个新的神经网络。
在 Calibration 阶段，对同一个输入分别运行全精度模型和量化模型，记录：
ϵi,Δi=ϵ^i−ϵi\epsilon_i,\quad \Delta_i=\hat\epsilon_i-\epsilon_iϵi​,Δi​=ϵ^i​−ϵi​然后通过线性回归估计斜率，例如带截距回归的斜率为：
kt=Cov⁡(ϵ,Δ)Var⁡(ϵ)k_t= \frac{\operatorname{Cov}(\epsilon,\Delta)} {\operatorname{Var}(\epsilon)}kt​=Var(ϵ)Cov(ϵ,Δ)​论文在实际实现中将负的 ktk_tkt​ 截断为零。
推理时，只需要读取提前计算好的 ktk_tkt​，执行一次除法。

## **5.2 BC：Bias Correction**
经过 CNC 之后，还剩下残差：
rt1+kt\frac{r_t}{1+k_t}1+kt​rt​​作者进一步观察到，这部分残差近似服从高斯分布：
rt∼N(μq,t,σq,t2)r_t\sim\mathcal N(\mu_{q,t},\sigma_{q,t}^2)rt​∼N(μq,t​,σq,t2​)
### **残差的概率分布**

![Image](assets/img-002.svg)
原始残差减去均值后原理示意。论文 Figure 3 展示了近似高斯的实际残差分布。既然存在系统性的均值偏差，直接减去均值即可：
ϵcorrected=ϵ^θ−μq,t1+kt\boxed{ \epsilon_{\mathrm{corrected}}= \frac{\hat\epsilon_\theta-\mu_{q,t}}{1+k_t} }ϵcorrected​=1+kt​ϵ^θ​−μq,t​​​这里我统一使用未缩放残差 rtr_trt​ 的均值定义 μq,t\mu_{q,t}μq,t​。实际也可以先执行 CNC，再减去缩放后的均值，两种写法等价。
作者采用 channel-wise bias correction，即每个输出通道分别统计均值。
经过这两步之后：
ϵcorrected=ϵθ+r~t\epsilon_{\mathrm{corrected}} = \epsilon_\theta+\tilde r_tϵcorrected​=ϵθ​+r~t​其中：
E[r~t]=0\mathbb E[\tilde r_t]=0E[r~t​]=0Var⁡(r~t)=σq,t2(1+kt)2\operatorname{Var}(\tilde r_t) =\frac{\sigma_{q,t}^2}{(1+k_t)^2}Var(r~t​)=(1+kt​)2σq,t2​​到这里，我们已经消除了模型输出的系统性幅度误差和均值偏差，但仍然存在方差。

## **5.3 VSC：Variance Schedule Calibration**
**这是整篇论文最有 Diffusion Model 特点的创新。**
回忆一下原来的 DDPM：
xt−1=Atxt−Btϵθ+σtzx_{t-1}=A_tx_t-B_t\epsilon_\theta+\sigma_tzxt−1​=At​xt​−Bt​ϵθ​+σt​z经过 CNC 和 BC 后：
x^t−1=Atxt−Btϵθ+σtz−Btr~t\hat x_{t-1}= A_tx_t-B_t\epsilon_\theta +\sigma_tz-B_t\tilde r_tx^t−1​=At​xt​−Bt​ϵθ​+σt​z−Bt​r~t​现在有两个噪声来源。

| 噪声来源 | 方差 |
| --- | --- |
| DDPM 主动注入的噪声 | σt2\sigma_t^2σt2​ |
| 量化带来的残差噪声 | Bt2σq,t2/(1+kt)2B_t^2\sigma_{q,t}^2/(1+k_t)^2Bt2​σq,t2​/(1+kt​)2 |

在论文采用的统计近似下，两部分噪声的总方差为：
σtotal2=σt2+Bt2σq,t2(1+kt)2\sigma_{\mathrm{total}}^2 = \sigma_t^2+ \frac{B_t^2\sigma_{q,t}^2}{(1+k_t)^2}σtotal2​=σt2​+(1+kt​)2Bt2​σq,t2​​这就破坏了原本的 variance schedule。
作者的想法是：**既然量化模型已经产生了一部分噪声，那么采样器就少主动注入一些噪声。**
令新的采样噪声方差为 σt′2\sigma_t'^2σt′2​，使得：
σt′2+Bt2σq,t2(1+kt)2=σt2\sigma_t'^2+ \frac{B_t^2\sigma_{q,t}^2}{(1+k_t)^2} =\sigma_t^2σt′2​+(1+kt​)2Bt2​σq,t2​​=σt2​因此：
σt′2=max⁡(0,σt2−Bt2σq,t2(1+kt)2)\boxed{ \sigma_t'^2= \max\left( 0,\sigma_t^2- \frac{B_t^2\sigma_{q,t}^2}{(1+k_t)^2} \right) }σt′2​=max(0,σt2​−(1+kt​)2Bt2​σq,t2​​)​再将：
Bt=βtαt1−αˉtB_t=\frac{\beta_t} {\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}Bt​=αt​​1−αˉt​​βt​​代入，就得到了论文的 Equation 12。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32)proceedings.neurips.cc+1

### **交互实验：Variance Schedule Calibration**
原始采样噪声方差**1.00**
额外量化噪声方差**0.35**
FP32 原始采样
**1.00**
直接量化
**1.35**
PTQD 修正
**1.00**
主动注入的噪声量化噪声减少主动注入的噪声后，总方差恢复到了原始采样器的设计值。
简化的标量方差模型，假设两部分噪声不相关。这里有一个重要的适用条件。
如果你使用的是 deterministic DDIM，或者我们熟悉的 deterministic Flow Matching ODE Solver，本身就没有每一步主动注入的随机噪声，即：
σt=0\sigma_t=0σt​=0那么 VSC 就没有可以减少的噪声预算。
**因此 CNC 和 BC 可以尝试迁移到 π₀.₅，但 VSC 不能直接迁移到它的确定性 Euler 求解过程。**
另外，匹配均值和方差并不意味着完全恢复了原始生成分布。量化残差只是近似高斯，而且可能依赖当前状态。

# **六、第四个创新：Step-aware Mixed Precision**
这一部分正好回答了你最开始问的 Precision Allocation 是什么。
作者发现，即使做完前面的误差修正，低比特量化在去噪后期仍然可能存在严重问题。
定义量化模型的信噪比：
SNR⁡Q(t)=∥ϵθ(xt,t)∥2∥ϵ^θ(xt,t)−ϵθ(xt,t)∥2\boxed{ \operatorname{SNR}^{Q}(t) = \frac{\|\epsilon_\theta(x_t,t)\|_2} {\|\hat\epsilon_\theta(x_t,t) -\epsilon_\theta(x_t,t)\|_2} }SNRQ(t)=∥ϵ^θ​(xt​,t)−ϵθ​(xt​,t)∥2​∥ϵθ​(xt​,t)∥2​​​分子是有效的模型输出，分母是量化误差。
注意，这里作者使用的是 L2 norm 的比值。
他们发现：

- 去噪早期，量化误差相对于有效信号较小。
- 去噪后期，量化误差相对于有效信号较大。
- W4A4 的 SNR 通常低于 W4A8。

### **Figure 4：不同精度在生成过程中的 SNR**

![Image](assets/img-002.svg)
参考 SNRW4A8W4A4根据原论文趋势重绘，横轴调整为实际去噪顺序，非原始实测曲线。那什么时候应该使用 W4A4，什么时候应该使用 W4A8 呢？
作者引入一个来自前向扩散过程的参考信噪比 SNR⁡F(t)\operatorname{SNR}^{F}(t)SNRF(t)，将其作为精度选择阈值。
算法可以写成：
bt∗=min⁡b∈B{b:SNR⁡bQ(t)>SNR⁡F(t)}\boxed{ b_t^*=\min_{b\in\mathcal B} \left\{ b: \operatorname{SNR}^{Q}_b(t)> \operatorname{SNR}^{F}(t) \right\} }bt∗​=b∈Bmin​{b:SNRbQ​(t)>SNRF(t)}​论文实际选择的候选激活位宽为：
B={4,8}\mathcal B=\{4,8\}B={4,8}如果 4 bit 已经满足要求，就使用 4 bit。如果无法满足要求，就提升到 8 bit；如果 8 bit 也无法满足，就仍然选择最高的候选位宽。
proceedings.neurips.cc这就是一个完整的 Precision Allocation 算法，它包含三个模块：

| 模块 | PTQD 的设计 |
| --- | --- |
| Allocation Unit：给谁分配 | Denoising timestep |
| Importance Metric：如何衡量重要性 | SNR |
| Allocation Rule：如何选择精度 | 满足 SNR 阈值的最低位宽 |

值得特别注意的是，**PTQD 固定权重为 4 bit，只调整 Activation 的位宽。** 这样不需要在不同去噪步之间重新加载不同位宽的模型权重。
而且整个精度分配方案也是提前计算好的，推理时查表即可。它并不根据每张图片的实时生成情况重新决定精度。

# **七、整个 PTQD 的 Pipeline**
现在我们可以把所有方法合起来。

### **Offline Calibration**
Pretrained FP32 Model
加载预训练模型BRECQ / AdaRound
继承已有的 PTQ 算法Paired Forward
在相同输入上收集高低精度模型输出Error Statistics
估计每个 timestep 的 k、μ、σ²SNR-based Precision Allocation
确定各去噪步使用 A4 还是 A8
### **Online Sampling · 每个去噪步**
**Lookup Bit-width**
选择当前时间步的激活精度**Quantized Forward**
获得量化模型的噪声预测**CNC + BC**
消除输出幅度偏差与均值偏差**VSC**
减少采样器主动注入的噪声方差**Sampler Update**
计算下一步 xₜ₋₁论文使用 1024 个生成样本收集量化误差统计量。
整个过程中不需要重新训练原始 Diffusion Model，也不需要额外训练一个神经网络来预测修正量。
作者开源的仓库甚至将这些步骤直接拆分成了独立脚本。

| 文件 | 功能 |
| --- | --- |
| `collect_diffusion_input_imagenet.py` | 采集校准输入 |
| `quantize_ldm_brecq.py` | 权重量化 |
| `quantize_ldm_brecqA.py` | 激活量化 |
| `collect_quant_error_brecq.py` | 收集量化误差 |
| `analyze_error.py` | 统计相关系数、均值和方差 |
| `main_brecq_imagenet.py` | 使用修正后的采样器生成图像 |

proceedings.neurips.cc+1从代码结构上就能够看出来，这篇论文是在已有量化 Pipeline 后面增加了新的误差分析与修正模块。

# **八、作者如何通过实验发表这篇论文？**

## **8.1 每一个创新分别有多少收益？**
原论文 Table 1，在 ImageNet 上使用 LDM-4、250 步随机采样，并采用 W4A4/W4A8 混合精度：

### **逐步加入 PTQD 的三个创新**
Q-Diffusion
**9.97**

+ CNC
**9.49**

+ CNC + VSC
**9.29**

+ CNC + VSC + BC
**6.44**
FP32
**5.05**
FID 越低越好。所有量化方法使用相同混合精度方案。proceedings.neurips.cc一个很有意思的地方是，作者最具有 Diffusion 数学特色的 VSC，单独增加的 FID 收益只有 0.20。
反而看起来最简单的 Bias Correction，在已有 CNC 和 VSC 的基础上带来了 2.85 的 FID 改善。
当然，这不意味着 BC 独立运行就一定有同样大的收益。但至少在这组实验里，**数学上最复杂的模块不一定是实验收益最大的模块。**
这也是为什么我们自己的研究计划需要把不同 idea 都实际跑一遍。

## **8.2 不同数据集上的主实验**
下面是论文混合精度配置的结果：

| Benchmark | FP32 FID | Q-Diffusion | PTQD |
| --- | --- | --- | --- |
| ImageNet，20 步 | 12.45 | 116.61 | **7.75** |
| ImageNet，250 步 | 5.05 | 9.97 | **6.44** |
| LSUN-Bedrooms，200 步 | 3.00 | 5.75 | **5.49** |
| LSUN-Churches，200 步 | 6.30 | 218.59 | **17.99** |

proceedings.neurips.cc+1你会发现 PTQD 并没有在所有 benchmark 上都恢复到全精度水平，但它在原本量化效果非常差的配置上取得了很大的改善。
这篇论文还在 RTX 3090 上测量了矩阵乘法与卷积的计算耗时，报告 W4A4 相对于 FP32 约 3.34 倍的加速。由于当时缺少高效的 W4A8 实现，混合精度计时使用了 W8A8 和 W4A4 kernel，因此不能直接把这些数字当作今天的 NVFP4 实测结果。

# **九、更新我们的研究地图**
现在我们已经读了三篇 2023 年的顶会论文。

### **Diffusion Quantization · Research Map**

| 研究模块 | Q-Diff | TDQ | PTQD |
| --- | --- | --- | --- |
| ① Calibration Data |  | — | — |
| ② Quantizer Design |  |  | — |
| ③ Precision Allocation | — | — |  |
| ④ Optimization | — | — | — |
| ⑤ Sampling Process | — | — |  |
| ⑥ Hardware Execution | — | — | — |

勾选表示论文的核心方法贡献，而不是是否使用该模块。如果我们把这三篇论文抽象成数学问题，它们分别优化了三个不同的变量。

| 论文 | 优化变量 | 研究本质 |
| --- | --- | --- |
| Q-Diffusion | Dcal,g\mathcal D_{\rm cal},gDcal​,g | 校准数据与量化分组 |
| TDQ | sl(t)s_l(t)sl​(t) | 量化器的条件表达能力 |
| PTQD | bt,kt,μt,σt′b_t,k_t,\mu_t,\sigma'_tbt​,kt​,μt​,σt′​ | 位宽分配、输出修正与采样方差 |

你现在应该能够看出 Precision Allocation 和 Quantizer Design 的本质区别了。
PTQD 根本不需要重新设计 INT4 的量化规则，它仍然可以产生一项关于量化的算法贡献。

# **十、PTQD 对我们自己的研究有什么启发？**
对于 π₀.₅ 使用的 Flow Matching：
xt+h=xt+h vθ(xt,t,c)x_{t+h}=x_t+h\,v_\theta(x_t,t,c)xt+h​=xt​+hvθ​(xt​,t,c)我们完全可以先做一个类似于 PTQD Figure 2 的诊断实验。
收集 RTX 5090 上原生 NVFP4 和 FP8 动作专家的输出差异：
Δvt=v4(xt,t,c)−v8(xt,t,c)\Delta v_t=v_4(x_t,t,c)-v_8(x_t,t,c)Δvt​=v4​(xt​,t,c)−v8​(xt​,t,c)然后检查：
Δvt≈ktv8+rt\Delta v_t\approx k_tv_8+r_tΔvt​≈kt​v8​+rt​如果存在足够强的相关性，就可以直接尝试：
vcorrected=v4−μt1+ktv_{\mathrm{corrected}} =\frac{v_4-\mu_t}{1+k_t}vcorrected​=1+kt​v4​−μt​​这里甚至还可以进一步拆分成不同动作维度。例如平移、旋转和夹爪分别使用不同的修正参数。
它和我们已经计划的七个 Idea 并不冲突，而且是一个计算开销非常小、值得加入实验的候选方法。是否有效仍取决于现代 NVFP4 的误差结构与机器人动作输出的实际统计特性。
更重要的是，PTQD 的 Precision Allocation 框架为我们的研究提供了一个很清楚的参考：

|  | PTQD | 我们的研究计划 |
| --- | --- | --- |
| 分配单位 | 去噪步 | 去噪步或 action chunk |
| 候选精度 | INT4 / INT8 激活 | NVFP4 / FP8 |
| 重要性指标 | SNR | SNR、动作误差、闭环任务收益 |
| 最终评价 | 图像生成质量 | 机器人任务成功率 |

**我们不仅可以借鉴它的精度分配思想，也可以借鉴它的误差分解思想。** 这两个模块都可以独立尝试。

## **下一篇：PTQ4DiT — NeurIPS 2024**
**Q-Diffusion**
校准数据与特征分组**TDQ**
时间条件量化器**PTQD**
误差修正与精度分配**PTQ4DiT**
通道异常值与等价数值变换**ViDiT-Q**
混合精度分配**SVDQuant**
低秩分解与 W4A4前三篇论文主要是在 U-Net 时代建立 Diffusion Quantization 的基本研究范式。
下一篇 PTQ4DiT 开始进入 Diffusion Transformer 时代，我们会学习一个现代大模型量化中极为重要的概念：**Outlier Migration（异常值迁移）**。
也就是如何在不改变神经网络数学输出的情况下，重新调整权重和激活值的分布，让它们更容易被低精度量化。这将是理解后面的 SVDQuant 和现代 FP4 量化算法的重要基础。

## Turn 8

### 👤 Wilson

这篇水平不高，全是补丁，不过他一开始的观察很有意思，而且ddpm几乎不再用了。我们看下一篇ptq4dit

### 🤖 Chatgpt

# **PTQ4DiT：Post-training Quantization for Diffusion Transformers**
**NeurIPS 2024**
论文原文 ｜ GitHub
这篇比 PTQD 更值得关注的是，它研究的不是如何在量化以后修正误差，而是**能不能在量化之前，利用神经网络的数学等价性，主动改变权重和激活值的分布，使模型本身更容易被量化。**
这种研究思想不依赖 DDPM，也适用于现代 Flow Matching、DiT、LLM 和 VLA。
不过，它的核心数学变换并不是原创，而是继承自 LLM 量化领域非常经典的一篇论文 **SmoothQuant（ICML 2023）**。我们今天需要把这两篇放在一起理解，才能看清 PTQ4DiT 究竟创新了什么。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)proceedings.mlr.press+1

## **1. 先看实验结果**

### **DiT-XL/2 · ImageNet 256×256 · W4A8**
250 步采样，FID 越低越好。FP32
**4.53**
PTQ4DM
**72.58**
Q-Diffusion
**15.31**
PTQD
**16.45**
RepQ*
**23.21**
PTQ4DiT
**7.09**
原论文 Table 1。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org我们之前读过的 Q-Diffusion 和 PTQD，迁移到 DiT 上之后，表现都不是很好。
这就提供了一个非常标准的研究切入点：**模型架构发生变化，原来的算法为什么不再有效？新架构是否具有新的、可以利用的数值特性？**

# **2. 作者最重要的 Observation：异常值在不同通道中互补**

## **2.1 什么是 Channel？**
以 Transformer 中的一个 Linear Layer 为例：
Y=XWY=XWY=XW假设：
X∈RN×Din,W∈RDin×DoutX\in\mathbb R^{N\times D_{\rm in}},\quad W\in\mathbb R^{D_{\rm in}\times D_{\rm out}}X∈RN×Din​,W∈RDin​×Dout​其中 NNN 是 token 数量，DinD_{\rm in}Din​ 是 embedding dimension。

![Image](assets/img-002.svg)
因此，对于第 jjj 个输入通道：

- X:,jX_{:,j}X:,j​：所有 token 在这个 embedding dimension 上的激活值。
- Wj,:W_{j,:}Wj,:​：这个 embedding dimension 对所有输出维度的连接权重。
作者分别统计这两个向量的最大绝对值，并将其定义为 **Salience（显著程度）**：
aj=max⁡i∣Xij∣a_j=\max_i|X_{ij}|aj​=imax​∣Xij​∣wj=max⁡k∣Wjk∣w_j=\max_k|W_{jk}|wj​=kmax​∣Wjk​∣注意这里的 Salience 并不是指某个通道对生成任务有多重要，而只是衡量这个通道的数值幅度有多大。

## **2.2 作者发现了什么？**
作者发现，在 DiT 中，Activation 和 Weight 都存在一些幅度特别大的通道。但是，这两类异常值往往不出现在相同的通道上。

### **Complementarity Property（互补性）**

![Image](assets/img-002.svg)
根据原论文 Figure 1、Figure 3 的观察绘制的示意图，数值非实测。你看第 3 个通道，Activation 很大，但 Weight 很小。第 4 个通道则刚好相反。
arxiv.org这意味着我们存在一个可以利用的自由度：能不能把 Activation 中特别大的数值缩小一些，同时把对应 Weight 放大一些，而且不改变矩阵乘法的结果？

# **3. 核心数学原理：等价变换**
这是今天最重要的知识点。以后阅读 SmoothQuant、AWQ、SVDQuant、QuaRot 等论文都会用到它。
原来的 Linear Layer 是：
Y=XWY=XWY=XW现在引入一个可逆矩阵 SSS：
Y=XS−1SWY=XS^{-1}SWY=XS−1SW定义：
X~=XS−1\tilde X=XS^{-1}X~=XS−1W~=SW\tilde W=SWW~=SW那么：
X~W~=XW\boxed{\tilde X\tilde W=XW}X~W~=XW​也就是说，在实数数学意义下，我们可以改变权重和激活值的表示形式，却完全不改变模型的输出。
PTQ4DiT 选择最简单的一类可逆矩阵：对角矩阵。
S=diag⁡(s1,s2,…,sd)S=\operatorname{diag}(s_1,s_2,\ldots,s_d)S=diag(s1​,s2​,…,sd​)这样就相当于对每一个通道进行独立缩放：
X~:,j=X:,jsj\tilde X_{:,j}=\frac{X_{:,j}}{s_j}X~:,j​=sj​X:,j​​W~j,:=sjWj,:\tilde W_{j,:}=s_jW_{j,:}W~j,:​=sj​Wj,:​
## **3.1 一个非常直观的例子**
假设某个线性层只有两个输入通道、一个输出通道：
X=[1001]X=\begin{bmatrix}100&1\end{bmatrix}X=[100​1​]W=[1100]W=\begin{bmatrix}1\\100\end{bmatrix}W=[1100​]原始输出：
Y=100×1+1×100=200Y=100\times1+1\times100=200Y=100×1+1×100=200两个张量都存在异常值 100。但是，它们恰好出现在不同通道。

### **交互实验：异常值迁移如何改善量化**

![Image](assets/img-002.svg)
**现在对 X、W 分别进行 INT4 量化：**

| 张量 | 量化前 | 反量化后 |
| --- | --- | --- |
| X | [100, 1] | [100, 0] |
| W | [1, 100] | [0, 100] |

量化后的矩阵乘法结果
# **0**
相对输出误差
# **100%**
简化的 per-tensor 对称 INT4 量化示例，用于展示数学原理。在没有改变任何模型功能、没有增加任何位宽的情况下，仅仅改变数值的表示形式，量化效果就完全不同了。
**原本两个张量都很难量化，经过等价变换之后，两个张量都变得容易量化。**
这个思想比在模型输出之后增加 Bias Correction 更具有普适性。

# **4. 创新一：CSB — Channel-wise Salience Balancing**
那么，应该怎样选择每个通道的缩放系数 sjs_jsj​？
作者希望经过变换之后，同一个通道的 Activation 和 Weight 的最大绝对值相等。
即：
ajsj=sjwj\frac{a_j}{s_j}=s_jw_jsj​aj​​=sj​wj​直接求解：
sj2=ajwjs_j^2=\frac{a_j}{w_j}sj2​=wj​aj​​得到：
sj=ajwj\boxed{s_j=\sqrt{\frac{a_j}{w_j}}}sj​=wj​aj​​​​经过变换之后，两边的最大绝对值都是：
a~j=w~j=ajwj\tilde a_j=\tilde w_j=\sqrt{a_jw_j}a~j​=w~j​=aj​wj​​也就是两者的几何平均值。
这就是论文 Equation 5–7 的核心。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

### **Channel-wise Salience Balancing**
**变换前**

![Image](assets/img-002.svg)
**变换后**

![Image](assets/img-002.svg)
Activation maximumWeight maximum示意数据。两个张量的全局最大值均由 100 降低至 10。从数学上看，它实际上求解的是这样一个优化问题：
min⁡sj>0max⁡(ajsj,sjwj)\min_{s_j>0} \max\left(\frac{a_j}{s_j},s_jw_j\right)sj​>0min​max(sj​aj​​,sj​wj​)这解释了为什么几何平均值是一个合理的选择。
但注意，**它最小化的是最大数值幅度，而不是实际量化后的网络输出误差。** 两个目标并不完全等价。这里仍然存在进一步优化的研究空间。

## **4.1 这不就是 SmoothQuant 吗？**
是的。SmoothQuant 在 2023 年就已经提出了类似的方法：
sj=ajαwj1−αs_j= \frac{a_j^\alpha}{w_j^{1-\alpha}}sj​=wj1−α​ajα​​其中 α\alphaα 是一个超参数，控制在 Activation 和 Weight 之间迁移多少量化难度。
如果设置：
α=0.5\alpha=0.5α=0.5就直接得到了 PTQ4DiT 的 CSB：
sj=ajwjs_j=\sqrt{\frac{a_j}{w_j}}sj​=wj​aj​​​
![Image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)
proceedings.mlr.press所以我们不能把 PTQ4DiT 的创新理解成首次发现了这种等价变换。

|  | SmoothQuant | PTQ4DiT |
| --- | --- | --- |
| 会议 | ICML 2023 | NeurIPS 2024 |
| 研究对象 | LLM | Diffusion Transformer |
| 等价变换 | XS−1SWXS^{-1}SWXS−1SW | 相同 |
| 缩放系数 | 可调节的 α\alphaα | 几何平均，等价于 α=0.5\alpha=0.5α=0.5 |
| 时间步相关性 | 不涉及 diffusion timestep | 特别考虑去噪时间步 |
| 部署 | 融合进前置算子 | 针对 adaLN 等结构进行融合 |

真正属于 Diffusion Model 的新问题，在第二个创新里面。

# **5. 创新二：SSC — Spearman's ρ-guided Salience Calibration**
问题来了。
在 LLM 中，我们可以统计一批 token，获得每一个通道的 Activation 最大值。
但在 Diffusion Model 中，我们使用同一个网络进行多次去噪。不同时间步的 Activation 分布不同。
这恰好就是 Q-Diffusion 和 TDQ 已经观察到的现象。
假设我们统计了四个时间步：

| Timestep | Channel 1 | Channel 2 | Channel 3 | Channel 4 |
| --- | --- | --- | --- | --- |
| t1t_1t1​ | 100 | 5 | 8 | 2 |
| t2t_2t2​ | 80 | 6 | 20 | 5 |
| t3t_3t3​ | 10 | 40 | 9 | 25 |
| t4t_4t4​ | 4 | 10 | 5 | 80 |
| Weight | 2 | 8 | 12 | 40 |

这里的数据是为了讲解而构造的。
你应该已经能想到一个问题：**我们到底应该根据哪个时间步的 Activation 分布，来确定 Weight 的缩放系数？**
因为权重变换：
W~=SW\tilde W=SWW~=SW是在部署前完成的，作者希望所有时间步使用同一套变换后的权重。
所以不能简单照搬 TDQ，为每个时间步使用不同的 S(t)S(t)S(t)，否则相应的权重也必须变化。
最简单的做法是对所有 timestep 的 Activation Salience 求平均：
aˉj=1T∑t=1Taj(t)\bar a_j=\frac1T\sum_{t=1}^T a_j(t)aˉj​=T1​t=1∑T​aj​(t)但作者提出了一个非均匀的加权方案。

## **5.1 什么是 Spearman Correlation？**
Pearson Correlation 衡量两个变量的线性相关程度。
Spearman Correlation 衡量两个变量的**排序相关程度**。
例如：

| Channel | Activation | Weight A | Weight B |
| --- | --- | --- | --- |
| 1 | 100 | 40 | 1 |
| 2 | 20 | 15 | 4 |
| 3 | 5 | 3 | 20 |
| 4 | 1 | 1 | 80 |

对于 Weight A，Activation 越大的通道，Weight 也越大，Spearman 相关系数是 +1+1+1。
对于 Weight B，Activation 越大的通道，Weight 反而越小，Spearman 相关系数是 −1-1−1。
而 PTQ4DiT 最希望利用的，恰恰是第二种情况，因为这种情况下可以更有效地重新平衡异常值。

## **5.2 如何利用 Spearman 进行校准？**
首先计算每个 timestep 的 Activation Salience 和 Weight Salience 之间的相关系数：
ρt=Spearman⁡(a(t),w)\rho_t= \operatorname{Spearman}(\mathbf a(t),\mathbf w)ρt​=Spearman(a(t),w)然后使用负相关系数做 Softmax：
ηt=exp⁡(−ρt)∑τ=1Texp⁡(−ρτ)\boxed{ \eta_t= \frac{\exp(-\rho_t)} {\sum_{\tau=1}^{T}\exp(-\rho_\tau)} }ηt​=∑τ=1T​exp(−ρτ​)exp(−ρt​)​​最后获得加权的 Activation Salience：
aˉ=∑t=1Tηta(t)\boxed{ \bar{\mathbf a} = \sum_{t=1}^T\eta_t\mathbf a(t) }aˉ=t=1∑T​ηt​a(t)​再将 aˉ\bar{\mathbf a}aˉ 代入前面 CSB 的公式。
arxiv.org
### **交互实验：SSC 如何对时间步加权**
Timestep 1
ρ = -0.947.8%
Timestep 2
ρ = -0.429.0%
Timestep 3
ρ = 0.314.4%
Timestep 4
ρ = 0.88.7%
相关性越低，校准权重越高。可以拖动滑块观察分配结果。需要特别注意，SSC 选择的是**哪些时间步的数值统计更值得用于构建共享的变换矩阵**。
它不是在分配位宽，也不是为每个时间步生成不同的权重。
所有时间步依然共享同一个 SSS。

## **5.3 我对 SSC 的评价**
这个方法的直觉是合理的，但是并没有非常强的理论保证。
相关性更低，说明两个向量的排序更倾向于互补。但不代表该时间步一定有更大的量化误差改善空间，也不代表这个时间步对最终生成结果更重要。
如果是我们来做研究，这里至少可以尝试四种不同的权重设计：

| 方案 | 加权依据 |
| --- | --- |
| Uniform | 所有 timestep 等权 |
| SSC | Activation-Weight 排序相关性 |
| Error-aware | 实际测量等价变换带来的量化误差改善 |
| Task-aware | 量化误差对最终生成质量或机器人成功率的影响 |

SSC 是一种基于统计特性的启发式策略。后两种则尝试更直接地优化实际目标。

# **6. 创新三：Re-parameterization**
前面还有一个工程问题没有解决。
原本只需要：
Y=XWY=XWY=XW现在却需要：
Y=(XS−1)(SW)Y=(XS^{-1})(SW)Y=(XS−1)(SW)Weight 可以离线完成变换，但 Activation 是每次 forward 动态产生的。
难道每次推理还要额外执行一次逐通道乘法吗？
作者利用了 DiT 的特殊网络结构。

## **6.1 什么是 adaLN？**
这是 DiT 与普通 Transformer 的一个重要区别。
普通 Transformer Block 使用 LayerNorm 对 token 进行归一化。
DiT 则需要将 timestep、class embedding 等条件输入注入网络，因此采用 Adaptive Layer Normalization：
X=LN⁡(Z)⊙(1+γ(c))+β(c)X=\operatorname{LN}(Z)\odot(1+\gamma(c))+\beta(c)X=LN(Z)⊙(1+γ(c))+β(c)其中 γ(c)\gamma(c)γ(c) 和 β(c)\beta(c)β(c) 由条件向量经过线性投影生成。

![Image](assets/img-002.svg)
现在我们希望得到的是：
X~=XS−1\tilde X=X S^{-1}X~=XS−1令 ddd 为 S−1S^{-1}S−1 的对角元素组成的向量。
那么：
X~=[LN⁡(Z)⊙(1+γ)+β]⊙d=LN⁡(Z)⊙[d⊙(1+γ)]+d⊙β\begin{aligned} \tilde X &=[\operatorname{LN}(Z)\odot(1+\gamma) +\beta]\odot d\\ &=\operatorname{LN}(Z)\odot [d\odot(1+\gamma)] +d\odot\beta \end{aligned}X~​=[LN(Z)⊙(1+γ)+β]⊙d=LN(Z)⊙[d⊙(1+γ)]+d⊙β​于是我们只需要重新定义：
γ~=d⊙(1+γ)−1\tilde\gamma=d\odot(1+\gamma)-1γ~​=d⊙(1+γ)−1β~=d⊙β\tilde\beta=d\odot\betaβ~​=d⊙β就可以把缩放操作融合进原来的 adaLN：
X~=LN⁡(Z)⊙(1+γ~)+β~\boxed{ \tilde X= \operatorname{LN}(Z)\odot(1+\tilde\gamma) +\tilde\beta }X~=LN(Z)⊙(1+γ~​)+β~​​而生成 γ,β\gamma,\betaγ,β 的线性投影，其权重和 bias 也可以提前修改。
作者还将其他位置的缩放操作融合进前置矩阵乘法的反量化过程。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
因此不需要额外插入独立的缩放算子。这是这篇论文比较有工程价值的地方。

# **7. 整个算法的实现究竟有多复杂？**
如果我们暂时不考虑 SSC 和算子融合，那么 CSB 的核心代码其实非常短。
这是用于说明原理的简化伪代码，其中 `quantize` 表示模拟量化后再反量化得到的张量，并非原生整数 GEMM 接口。
如果加上 SSC，核心变化只是 `act_max` 的计算方式。

### **PTQ4DiT 完整 Pipeline**
Pretrained DiT
加载原始模型Calibration Rollout
跨 timestep 收集 ActivationSSC
根据 Spearman 相关性加权统计CSB
计算逐通道等价变换矩阵Re-parameterization
将变换融合进 Weight 和前置算子PTQ Reconstruction
沿用 Q-Diffusion 的量化参数优化Quantized DiT
部署低精度模型作者在 ImageNet 256 分辨率实验中选取 25 个时间步，每个时间步采集 32 个样本，总共只需要 800 个校准样本。
后续量化参数优化沿用 Q-Diffusion 的实现，不需要重新训练 DiT。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

# **8. 哪个创新真正贡献了实验收益？**
这是我们学习如何做研究时最应该关注的部分。

### **Table 3 · W4A8 消融实验**
ImageNet 256×256，250 步采样，FID ↓FP32
4.53
Q-Diffusion
15.31
Baseline
22.54

+ CSB
8.17

+ CSB + SSC
7.09
CSB 带来的 FID 改善
# **14.37**
SSC 额外带来的改善
# **1.08**
arxiv.org你看，最大的实验收益来自 CSB，也就是与 SmoothQuant 高度相似的那个等价变换。
SSC 才是这篇论文更加独特的 diffusion-specific 算法贡献，但在这组实验中带来的额外收益相对有限。
而且 Table 3 中单独使用 CSB 的版本，是根据中间 timestep 的分布进行校准。它没有单独列出跨时间步均匀加权的 SmoothQuant-style baseline。因此，这张表还不能完全区分 SSC 的收益究竟来自多时间步校准，还是来自 Spearman 加权规则本身。
再看主实验：

| W4A8 · ImageNet 256 | 100 步 | 250 步 |
| --- | --- | --- |
| FP32 | 5.00 | 4.53 |
| PTQ4DM | 89.78 | 72.58 |
| Q-Diffusion | 54.95 | 15.31 |
| PTQD | 55.96 | 16.45 |
| RepQ* | 26.64 | 23.21 |
| **PTQ4DiT** | **7.75** | **7.09** |

arxiv.org尽管方法的数学创新幅度不算特别大，但实验提升是非常显著的。特别是在减少采样步数之后，它相对已有方法的优势更加明显。
论文主要验证的是 W8A8 和 W4A8 整数量化，并非我们现在关注的原生 NVFP4 W4A4。这一点不能混淆。

# **9. 更新我们的研究地图**

### **Diffusion Quantization Research Map**

| 研究模块 | Q-Diff | TDQ | PTQD | PTQ4DiT |
| --- | --- | --- | --- | --- |
| Calibration |  | — | — |  |
| Quantizer |  |  | — |  |
| Precision Allocation | — | — |  | — |
| Optimization | — | — | — | — |
| Sampling | — | — |  | — |
| Hardware | — | — | — |  |

PTQ4DiT 的 Hardware 贡献主要指部署时的等价融合，并非发明了新的低精度硬件内核。现在我们已经学习了三种完全不同的 Quantizer Design 方法：

| 论文 | 修改对象 |
| --- | --- |
| Q-Diffusion | 改变哪些数值共享一组量化参数 |
| TDQ | 改变量化 Scale 的参数化方式 |
| PTQ4DiT | 量化之前先进行等价数值变换 |

PTQ4DiT 还让我们接触到了一个新的研究子领域：**Equivalent Transformation for Quantization（量化前的等价变换）**。
这个子领域非常重要，值得我们在研究地图中单独标记出来。

# **10. 这篇论文究竟是怎么发出来的？**
按照我们目前了解到的信息，它的研究路径大致可以这样理解：

1. DiT 开始取代 U-Net，已有 Diffusion Quantization 方法在新架构上性能不佳。
2. 统计 DiT 的 Activation 与 Weight，观察到通道异常值及其互补性。
3. 借鉴 LLM 量化领域已有的等价变换方法。
4. 针对 Diffusion 特有的多时间步机制，增加时间加权校准。
5. 利用 DiT 的 adaLN 结构解决部署开销。
6. 在原来大家共同使用的 benchmark 上取得显著提升。
这不是从零发明一个算法的研究范式，而是非常典型的**跨领域方法迁移 + 目标模型特性分析 + 针对性改进**。
我认为这篇论文最值得我们学的，反而是如何利用已经成熟的 LLM 量化研究来解决 Diffusion Model 的问题。
我们以后在 VLA 上做研究，也完全可以采用同样的范式。

## **下一篇：ViDiT-Q — ICLR 2025**
已经阅读：
**Q-Diffusion**
校准数据与量化分组**TDQ**
动态 Scale**PTQD**
误差修正与采样过程**PTQ4DiT**
异常值迁移与等价变换**ViDiT-Q**
混合精度与动态量化**SVDQuant**
高精度低秩分支与 W4A4ViDiT-Q 会进一步研究真正的 **Precision Allocation**：不同网络层、不同去噪时间步、不同生成条件对低精度计算的敏感程度到底有什么区别。
而后面的 SVDQuant 会进一步推广我们今天学习的等价变换思想：如果仅仅沿着通道进行缩放，仍然不足以消除异常值，能不能通过低秩矩阵分解，把难以量化的成分直接分离出来？
这两篇都是理解现代 NVFP4 生成模型量化非常重要的前置论文。

## Turn 9

### 👤 Wilson

你根据它的 activation salience 和 weight salience 所计算出来，然后你做这个负系数的这个 soft max，然后对它进行加权，为什么要加权呢，你的这个 activation 不就是你不就是想要那个 scale 吗？就我这地方没接上你要，然后你对这个 activation 加权，然后你又带入 CSP，什么叫带入 CSP，你不是说你有一个 scale 然后你用 a 除以这个 s 然后 w 乘以那个 s 吗？

### 🤖 Chatgpt

你卡住的地方其实是我刚才没有区分清楚三个变量：**Activation 本身** XXX**、Activation Salience** aaa**，以及等价变换的 Scale** sss。
SSC 并不是对 Activation 本身进行加权，而是对**不同时间步统计出来的 Activation Salience** 进行加权。得到一个综合统计量之后，再用它计算 Scale。
整个过程可以先写成：
a(t1),a(t2),…,a(tT)⏟各时间步的激活统计→SSC 加权aˉ→CSBs\underbrace{a(t_1),a(t_2),\ldots,a(t_T)}_{\text{各时间步的激活统计}} \xrightarrow{\text{SSC 加权}} \bar a \xrightarrow{\text{CSB}} s各时间步的激活统计a(t1​),a(t2​),…,a(tT​)​​SSC 加权​aˉCSB​s最后才真正对模型进行等价变换：
X~=X/s,W~=sW\tilde X=X/s,\qquad \tilde W=sWX~=X/s,W~=sW所以 SSC 是在回答「用什么数据计算 Scale」，CSB 是在回答「如何根据这些数据计算 Scale」。

## **1. 首先，Salience 不是 Scale**
假设一个 Linear Layer：
X∈R256×768X\in\mathbb R^{256\times768}X∈R256×768W∈R768×4096W\in\mathbb R^{768\times4096}W∈R768×4096作者沿着每个输入通道取最大绝对值：
aj(t)=max⁡i∣Xij(t)∣a_j(t)=\max_i|X_{ij}^{(t)}|aj​(t)=imax​∣Xij(t)​∣wj=max⁡k∣Wjk∣w_j=\max_k|W_{jk}|wj​=kmax​∣Wjk​∣因此，Activation Salience 和 Weight Salience 都是 768 维的向量。
如果只有一个时间步，那么直接计算：
sj=ajwj\boxed{s_j=\sqrt{\frac{a_j}{w_j}}}sj​=wj​aj​​​​再进行等价变换就可以了。这就是 CSB。
**但 Diffusion Model 有多个时间步，权重** WWW **始终不变，而** X(t)X^{(t)}X(t) **一直在变。**
假设有 10 个去噪步，你现在就有 10 个不同的 Activation Salience 向量，却只有一个 Weight Salience 向量。

![Image](assets/img-002.svg)
SSC 的作用就是把 10 个向量聚合成一个向量。

## **2. 为什么不能直接为每一个时间步计算 Scale？**
当然可以计算：
sj(t)=aj(t)wjs_j(t)=\sqrt{\frac{a_j(t)}{w_j}}sj​(t)=wj​aj​(t)​​但是你的等价变换要求：
X~(t)=X(t)S(t)−1\tilde X^{(t)}=X^{(t)}S(t)^{-1}X~(t)=X(t)S(t)−1W~(t)=S(t)W\tilde W^{(t)}=S(t)WW~(t)=S(t)W**如果 Scale 随时间步变化，那么变换后的 Weight 也必须随时间步变化。**
这意味着 10 个去噪步可能需要 10 套不同的量化权重，或者在推理过程中动态处理权重。
而作者希望只保存一套量化权重，并且提前完成权重变换。因此必须找到一个所有时间步共享的 SSS。
这才是 SSC 存在的原因。

## **3. 我们直接算一遍**
为了方便，假设只有两个通道、两个去噪步。
统计出来的 Salience 如下：

|  | Channel 1 | Channel 2 |
| --- | --- | --- |
| Activation at t1t_1t1​ | 16 | 1 |
| Activation at t2t_2t2​ | 2 | 8 |
| Weight | 1 | 4 |

### **第一步：计算 Spearman 相关系数**
对于 t1t_1t1​，Activation 和 Weight 的大小排序正好相反：
ρ1=−1\rho_1=-1ρ1​=−1对于 t2t_2t2​，大小排序完全一致：
ρ2=+1\rho_2=+1ρ2​=+1作者认为 t1t_1t1​ 的异常值互补性更强，更适合进行 CSB。

### **第二步：Softmax 得到时间步权重**
η=Softmax⁡(−ρ)\eta=\operatorname{Softmax}(-\rho)η=Softmax(−ρ)=Softmax⁡([1,−1])=\operatorname{Softmax}([1,-1])=Softmax([1,−1])≈[0.88,0.12]\approx[0.88,0.12]≈[0.88,0.12]
### **第三步：对 Salience 加权**
aˉ=0.88a(t1)+0.12a(t2)=0.88[16,1]+0.12[2,8]=[14.32,1.84]\begin{aligned} \bar a&=0.88a(t_1)+0.12a(t_2)\\ &=0.88[16,1]+0.12[2,8]\\ &=[14.32,1.84] \end{aligned}aˉ​=0.88a(t1​)+0.12a(t2​)=0.88[16,1]+0.12[2,8]=[14.32,1.84]​**到这里为止，SSC 就结束了。** 还没有修改任何模型参数，也没有执行量化。

### **第四步：执行 CSB，计算 Scale**
现在我们有了一个综合的 Activation Salience：
aˉ=[14.32,1.84]\bar a=[14.32,1.84]aˉ=[14.32,1.84]以及 Weight Salience：
w=[1,4]w=[1,4]w=[1,4]于是：
s=aˉws=\sqrt{\frac{\bar a}{w}}s=waˉ​​=[14.321,1.844]=\left[\sqrt{\frac{14.32}{1}}, \sqrt{\frac{1.84}{4}}\right]=[114.32​​,41.84​​]≈[3.78,0.678]\approx[3.78,0.678]≈[3.78,0.678]
### **第五步：真正修改模型**
对所有去噪时间步，都使用这同一个 Scale：
X~(t)=X(t)[1/3.78001/0.678]\tilde X^{(t)}=X^{(t)} \begin{bmatrix} 1/3.78&0\\ 0&1/0.678 \end{bmatrix}X~(t)=X(t)[1/3.780​01/0.678​]W~=[3.78000.678]W\tilde W= \begin{bmatrix} 3.78&0\\ 0&0.678 \end{bmatrix}WW~=[3.780​00.678​]W最后才对变换后的 Activation 和 Weight 进行低比特量化。
这就是原论文 Equation 9–15 的完整逻辑。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **4. 但是，为什么一定要用 Spearman 加权？**
这个问题才真正涉及论文的创新质量。
实际上，完全可以不用 Spearman。

### **不同的 Salience 聚合策略**
时间步 1 的相关系数**-1.0**
时间步 2 的相关系数**1.0**
时间步 1时间步 288.1%
11.9%

| 聚合策略 | 综合 Salience | 最终 Scale |
| --- | --- | --- |
| Mean | [9, 4.5] | [3.00, 1.06] |
| Max | [16, 8] | [4.00, 1.41] |
| SSC | [14.33, 1.83] | [3.79, 0.68] |

固定前面的示例 Salience，改变假设的相关系数，观察最终 Scale 如何变化。作者使用 Spearman 的理由是：**优先照顾那些 Activation 与 Weight 异常值互补性更强、作者认为更容易通过 CSB 获益的时间步。**
但这其实是一个 heuristic，并没有证明这种加权一定能最小化整体量化误差。甚至可能出现照顾了某个时间步，却恶化了另一个时间步的情况。
如果让我来设计这个算法，我会很自然地考虑直接优化：
S∗=arg⁡min⁡S∑t∥QA(X(t)S−1)QW(SW)−X(t)W∥F2\boxed{ S^*=\arg\min_{S} \sum_t \left\| Q_A(X^{(t)}S^{-1})Q_W(SW) -X^{(t)}W \right\|_F^2 }S∗=argSmin​t∑​​QA​(X(t)S−1)QW​(SW)−X(t)W​F2​​也就是说，不再通过 Spearman 间接猜测怎样选择 Scale，而是直接根据量化后的矩阵乘法误差，优化这个 Scale。
这也是后来 learnable equivalent transformation 类量化方法的重要研究思路。
最后注意，**这里的** sss **是等价变换的缩放系数（smoothing scale），不是我们在 TDQ 中学习的量化步长（quantization scale）**。前者负责重新分配数值幅度，后者负责将数值映射到低比特表示空间。
PTQ4DiT 整篇论文最核心的算法，其实就是先做一次 Salience 聚合，再做一次 SmoothQuant 式的等价变换。

## Turn 10

### 👤 Wilson

OK，那我大概能理解了，首先这篇文章它新的地方就在于它很他做得很快对吧，你就是说就 dit 出来，他马上就把原来在 DDPM 和一个 unit 上的这些 trick 他都在 dit 上试了一下，然后他们不 work。第二个，它其实也是对这个 activation 和 weight 做一个做一个 weight ablation，他就是看他，你不管是说 activation 你，因为你本来那些文章他就说 activation 服从一个高斯分布，那他这个地方说是每个地方的最大值它不匹配，然后他就接下来就用一些 hack 的这种方法或者 check 的这种方法去让它匹配，然后然后你后面说的那个什么 weight 啊，你说的这个 activation 的这个加权呢，无非就是 w 只能对一个 a 去算这个东西，那你这个你有十个步骤，然后你怎么去把它加权，那你有一系列加权方法。逻辑就是说取一个 scale，然后让这个 a 和 w 啊，让它的这个呃最大值，它尽可能的一样。那您为什么要让它尽可能一样呢，我要去人为的去调整这个权重干什么呢？

### 🤖 Chatgpt

你的理解基本正确。但是有一个关键点：**作者并不是因为 Activation 和 Weight 的最大值不一样，就认为模型存在问题。他调整权重的唯一目的是降低量化误差。**
如果我们始终使用 BF16 计算，完全没有必要做这个变换。

## **1. 为什么要人为调整 Weight？**
假设我们有一个非常简单的 Linear Layer：
X=[100, 1],W=[1100]X=[100,\ 1],\qquad W= \begin{bmatrix}1\\100\end{bmatrix}X=[100, 1],W=[1100​]原始输出为：
Y=XW=100×1+1×100=200Y=XW=100\times1+1\times100=200Y=XW=100×1+1×100=200注意，两个通道对最终结果的贡献完全一样，都是 100。
但是，如果对 Activation 和 Weight 分别执行 per-tensor INT4 量化：
ΔX=ΔW=1007≈14.29\Delta_X=\Delta_W=\frac{100}{7}\approx14.29ΔX​=ΔW​=7100​≈14.29那么数值 1 因为远小于量化步长，会被舍入成 0。

### **直接量化 vs. 等价变换后量化**
**原始计算**
[1001][1100]=200\begin{bmatrix}100&1\end{bmatrix}\begin{bmatrix}1\\100\end{bmatrix}=200[100​1​][1100​]=200**直接 INT4 量化**
[1000][0100]=0\begin{bmatrix}100&\color{#dc2626}{0}\end{bmatrix}\begin{bmatrix}\color{#dc2626}{0}\\100\end{bmatrix}=0[100​0​][0100​]=0两个张量中的小数值均丢失，输出完全错误。**先做等价变换**
S=diag⁡(10,0.1)S=\operatorname{diag}(10,0.1)S=diag(10,0.1)[1010]⏟XS−1[1010]⏟SW=200\underbrace{\begin{bmatrix}10&10\end{bmatrix}}_{XS^{-1}}\underbrace{\begin{bmatrix}10\\10\end{bmatrix}}_{SW}=200XS−1[10​10​]​​SW[1010​]​​=200**再进行 INT4 量化**
[1010][1010]=200\begin{bmatrix}10&10\end{bmatrix}\begin{bmatrix}10\\10\end{bmatrix}=200[10​10​][1010​]=200两个张量的数值均可被准确表示。直接量化的输出误差
# **100%**
等价变换后的输出误差
# **0%**
所以，人为调整 Weight 并不是在修改模型学到的知识，而是在利用矩阵乘法本身具有的自由度：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)量化之前，两种表示完全等价；量化之后，两种表示的误差可能天差地别。

## **2. 为什么偏偏要让最大值相等？**
我们做一个交互实验，你可以自己调整两个通道的缩放系数。

### **寻找最适合量化的等价变换**
Channel 1 的缩放系数**1.00**
Channel 2 的缩放系数**1.00**

![Image](assets/img-002.svg)

| 张量 | 变换后 | INT4 反量化后 |
| --- | --- | --- |
| Activation | 100.00, 1.00 | 100.00, 0.00 |
| Weight | 1.00, 100.00 | 0.00, 100.00 |

量化前输出（恒定）
# **200**
量化后输出
# **0.00**
相对输出误差
# **100.00****%**
从数学上讲，对于某个通道，Activation 和 Weight 的最大值分别是 aj,wja_j,w_jaj​,wj​。
变换之后：
a~j=ajsj,w~j=sjwj\tilde a_j=\frac{a_j}{s_j},\qquad \tilde w_j=s_jw_ja~j​=sj​aj​​,w~j​=sj​wj​如果 sjs_jsj​ 太大，Weight 会产生异常值；如果 sjs_jsj​ 太小，Activation 会产生异常值。
因此作者选择求解：
min⁡sj>0max⁡(ajsj,sjwj)\min_{s_j>0}\max\left( \frac{a_j}{s_j},s_jw_j \right)sj​>0min​max(sj​aj​​,sj​wj​)
![Image](assets/img-002.svg)
Activation：a/sWeight：sw两者的最大值显然，当两者相等的时候，上述目标达到最小值。
ajsj=sjwj\frac{a_j}{s_j}=s_jw_jsj​aj​​=sj​wj​因此：
sj=ajwjs_j=\sqrt{\frac{a_j}{w_j}}sj​=wj​aj​​​这就是 CSB 的数学依据。

## **3. 但是，相等真的重要吗？**
**其实相等本身并不重要。** 重要的是降低两个张量内部的动态范围差异，以及由此产生的量化误差。
还是刚才那个例子：

| Activation | Weight | INT4 量化后输出 |
| --- | --- | --- |
| [100, 1] | [1, 100] | 0 |
| [10, 10] | [10, 10] | 200 |
| [1, 1] | [100, 100] | 200 |

第三行的 Activation 和 Weight 最大值相差 100 倍，但是量化效果仍然完美。
因为 Activation 和 Weight 有各自独立的 quantization scale。
甚至可以进一步证明，记变换后的两个张量的全局最大值为：
A′=max⁡jajsjA'=\max_j\frac{a_j}{s_j}A′=jmax​sj​aj​​W′=max⁡jsjwjW'=\max_j s_jw_jW′=jmax​sj​wj​那么必然有：
A′W′≥max⁡jajwjA'W'\geq\max_j a_jw_jA′W′≥jmax​aj​wj​而 CSB 的选择恰好能够达到这个下界：
A′W′=max⁡jajwjA'W'=\max_j a_jw_jA′W′=jmax​aj​wj​对于不发生截断的 per-tensor 均匀整数最近舍入量化，矩阵乘法的最坏情况误差上界与这个乘积有关。所以 CSB 确实有一定的数学合理性。
但它并没有证明实际的输出 MSE 最小，更没有证明最终的生成质量最好。

## **4. 我们应该怎样理解这篇论文的创新？**
你刚才概括的研究路径是对的，只需要把几个细节修正一下。

| 模块 | 作者实际做的事情 |
| --- | --- |
| Observation | 统计 Activation 和 Weight 的逐通道最大值，发现异常值互补。这不是消融实验，而是数值分布分析 |
| CSB | 借鉴 SmoothQuant 的等价变换，降低量化难度 |
| SSC | 由于多个 timestep 共享一套 Weight，设计启发式方法聚合不同时间步的统计量 |
| Re-parameterization | 将等价变换融合进已有算子，避免额外推理开销 |

如果我们站在研究者的角度看，这篇论文还有一个非常自然的局限性。
它真正希望优化的是：
min⁡SLgeneration\min_S\mathcal L_{\rm generation}Smin​Lgeneration​但是实际优化的代理目标却是：
min⁡Smax⁡(A′,W′)\min_S\max(A',W')Smin​max(A′,W′)**它用一个容易计算的数值统计指标，代替了真正关心的模型性能指标。**
而且在你那张 5090 使用的 NVFP4 中，每组 16 个元素就有独立的缩放因子，异常值造成的影响更加局部。因此，针对传统 per-tensor INT 量化设计的 smoothing 方法，在 NVFP4 下究竟还有多少收益，是值得重新测量的。
这篇论文最值得记住的不是 Spearman 加权，也不是一定要让 Activation 和 Weight 的最大值相等，而是一个更加通用的研究思想：
**同一个神经网络存在多种数学等价的参数表示，但这些表示在低精度计算下并不等价。**
后面的 SVDQuant、旋转量化、可学习等价变换，本质上都在继续探索这个自由度。

## Turn 11

### 👤 Wilson

我有点忘了，就是量化本身是什么样的，它是先呃取这个最小值，然后最大值，然后应该要把它的平均值放到这个零点，然后比如说你要做 int4量化和 int8量化，应该先要把它定入到这个，就比如说2的2的，int4量化的话，你就是要调到24次方嘛，那你 int8量化，你要调到这2的8次方，然后你再把它一个一个格子对进去，就这个这个地方有能不能再跟我讲，还是不太理解。

### 🤖 Chatgpt

你记得的基本是对的。量化最本质的操作，就是**把连续的浮点数值范围，划分成有限个可以表示的离散数值，然后把每个浮点数映射到最近的格子上。**
不过，你记忆中关于平均值和零点的部分需要区分一下。我们从头手算一次。

# **1. INT4 和 INT8 到底能表示什么？**
假设我们有一组 FP32 数值，需要将它们转换成整数存储。

| 数据类型 | 编码数量 | 无符号整数范围 | 有符号整数范围 |
| --- | --- | --- | --- |
| INT4 | 24=162^4=1624=16 | 0～15 | -8～7 |
| INT8 | 28=2562^8=25628=256 | 0～255 | -128～127 |
| INT16 | 216=655362^{16}=65536216=65536 | 0～65535 | -32768～32767 |

INT4 只有 16 种编码，因此只能表示 16 个离散数值。但这不意味着原始浮点数必须在 0～15 之间。
我们可以通过 Scale，让这些整数编码代表任意数值范围内的浮点数。

# **2. 手算一次 INT4 量化**
假设我们有一个 Activation Tensor：
X=[−2,−1.2,0,0.8,3.1,5.5]X=[-2,-1.2,0,0.8,3.1,5.5]X=[−2,−1.2,0,0.8,3.1,5.5]
## **第一步：取最大值和最小值**
xmin⁡=−2,xmax⁡=5.5x_{\min}=-2,\qquad x_{\max}=5.5xmin​=−2,xmax​=5.5整个数值范围的长度：
R=5.5−(−2)=7.5R=5.5-(-2)=7.5R=5.5−(−2)=7.5
## **第二步：计算 Scale**
INT4 有 16 个可表示数值，也就是 15 个间隔。
所以每个格子的宽度就是：
s=xmax⁡−xmin⁡2b−1\boxed{ s=\frac{x_{\max}-x_{\min}}{2^b-1} }s=2b−1xmax​−xmin​​​代入 INT4：
s=7.515=0.5s=\frac{7.5}{15}=0.5s=157.5​=0.5现在我们就得到了一把刻度间隔为 0.5 的量化标尺。

### **INT4 量化标尺**

![Image](assets/img-002.svg)
上面是实际代表的浮点数值，下面是存储在内存中的整数编码。例如，整数编码 0 代表 -2，整数编码 1 代表 -1.5，整数编码 15 代表 5.5。

## **第三步：计算 Zero Point**
Zero Point 不是原始数据的平均值，而是：
**原始浮点数 0 对应的整数编码。**
z=round⁡(−xmin⁡s)\boxed{ z=\operatorname{round}\left(-\frac{x_{\min}}{s}\right) }z=round(−sxmin​​)​在我们的例子中：
z=−−20.5=4z=-\frac{-2}{0.5}=4z=−0.5−2​=4所以，存储的整数 4 代表原始浮点数 0。
为什么需要 Zero Point？因为我们的原始数据包含负数，但是现在采用的整数编码范围是 0～15，需要进行平移。

## **第四步：把每个数放入最近的格子**
量化公式：
q=clip⁡(round⁡(xs)+z,0,15)\boxed{ q=\operatorname{clip} \left( \operatorname{round}\left(\frac{x}{s}\right)+z, 0,15 \right) }q=clip(round(sx​)+z,0,15)​例如，对原始浮点数 0.8 进行量化：
q=round⁡(0.8/0.5)+4q=\operatorname{round}(0.8/0.5)+4q=round(0.8/0.5)+4=2+4=6=2+4=6=2+4=6因此我们只需要存储整数 6，其二进制表示为 `0110`，正好是 4 bit。

## **第五步：反量化（Dequantization）**
如果我们想知道整数 6 代表什么浮点数：
x^=s(q−z)\boxed{\hat x=s(q-z)}x^=s(q−z)​x^=0.5×(6−4)=1.0\hat x=0.5\times(6-4)=1.0x^=0.5×(6−4)=1.0原本的 0.8 变成了 1.0，产生了 0.2 的量化误差。
完整结果：

| 原始浮点数 | INT4 编码 | 二进制 | 反量化值 |
| --- | --- | --- | --- |
| -2.0 | 0 | `0000` | -2.0 |
| -1.2 | 2 | `0010` | -1.0 |
| 0.0 | 4 | `0100` | 0.0 |
| 0.8 | 6 | `0110` | 1.0 |
| 3.1 | 10 | `1010` | 3.0 |
| 5.5 | 15 | `1111` | 5.5 |

这就是一次完整的 **Asymmetric Uniform Quantization（非对称均匀量化）**。

# **3. INT4 和 INT8 的区别是什么？**
完全一样的算法，只不过 INT8 的格子更多、更密集。

### **交互实验：自己进行量化**
待量化的浮点数 x
## **5.50**

![Image](assets/img-002.svg)
可表示数值数量
# **16**
Scale（格子宽度）
# **0.50000**
存储的整数编码
# **15**
1111Zero Point
# **4**
反量化后的数值
# **5.50000**
绝对量化误差
# **0.00000**
你可以切换 INT4 和 INT8，观察同一个浮点数的量化误差。

# **4. 什么是对称量化？**
刚才讲的是非对称量化，需要同时保存 Scale 和 Zero Point。
但在深度学习中，我们也经常使用 **Symmetric Quantization（对称量化）**。
它不分别考虑最大值和最小值，而是直接取最大绝对值：
M=max⁡(∣xmin⁡∣,∣xmax⁡∣)M=\max(|x_{\min}|,|x_{\max}|)M=max(∣xmin​∣,∣xmax​∣)还是刚才的数据：
M=max⁡(2,5.5)=5.5M=\max(2,5.5)=5.5M=max(2,5.5)=5.5采用常见的对称 INT4 范围 [−7,7][-7,7][−7,7]，保留一个未使用的编码。
s=5.57≈0.786s=\frac{5.5}{7}\approx0.786s=75.5​≈0.786Zero Point 直接固定为 0。

### **非对称量化 vs. 对称量化**

![Image](assets/img-002.svg)

|  | 非对称量化 | 对称量化 |
| --- | --- | --- |
| 统计量 | Min、Max | 最大绝对值 |
| Scale | (max⁡−min⁡)/(2b−1)(\max-\min)/(2^b-1)(max−min)/(2b−1) | max⁡(∣X∣)/(2b−1−1)\max(\|X\|)/(2^{b-1}-1)max(∣X∣)/(2b−1−1) |
| Zero Point | 需要计算 | 固定为 0 |
| 优点 | 充分利用数值范围 | 计算更加简单 |

如果 Weight 的数值分布近似以 0 为中心，那么对称量化通常是比较自然的选择。

# **5. 现在回过头看 PTQ4DiT**
你现在就能够理解作者为什么那么关注 Activation 的最大值了。
假设使用对称 INT4 量化：

### **交互实验：一个异常值如何破坏其他数值的量化**
最大异常值（Outlier）**10.0**
INT4 Quantization Scale
# **1.429**

| 原始值 | 整数编码 | 反量化值 |
| --- | --- | --- |
| -0.80 | -1 | -1.429 |
| -0.40 | 0 | 0.000 |
| 0.20 | 0 | 0.000 |
| 0.50 | 0 | 0.000 |
| 0.90 | 1 | 1.429 |
| 10.00 | 7 | 10.000 |

将异常值逐渐增大到 100，观察其他数值如何全部被舍入成零。只要存在一个特别大的异常值，就会把整个量化范围撑大，使得每个格子的宽度变大。
其他正常的数值虽然没有任何问题，却因为共享同一个 Scale 而丢失精度。
这就是为什么 PTQ4DiT 要在量化之前做：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)作者希望通过等价变换消除或者缓解这些异常值，从而让量化格子变得更密集。

# **6. 最后，记住两种完全不同的 Scale**
这是我们目前阅读的论文中最容易混淆的概念。

|  | Quantization Scale | Smoothing Scale |
| --- | --- | --- |
| 含义 | 量化格子的宽度 | 等价变换的缩放系数 |
| 公式示例 | s=max⁡(∣X∣)/7s=\max(\|X\|)/7s=max(∣X∣)/7 | Sj=aj/wjS_j=\sqrt{a_j/w_j}Sj​=aj​/wj​​ |
| TDQ | 研究它 | 不涉及 |
| PTQ4DiT | 使用它 | 主要研究它 |

PTQ4DiT 的执行顺序实际上是：
**原始 Activation 和 Weight**
X,WX,WX,W
**等价变换（PTQ4DiT 的贡献）**
X~=XS−1,W~=SW\tilde X=XS^{-1},\quad\tilde W=SWX~=XS−1,W~=SW
**根据变换后的数值重新计算量化 Scale**
sx, sws_x,\ s_wsx​, sw​
**执行普通的 INT4 / INT8 量化**
qx, qwq_x,\ q_wqx​, qw​
所以 PTQ4DiT 并没有发明新的整数映射规则。**它改变的是量化器接收到的数据分布，让原本的量化算法能够工作得更好。**
这也是为什么我们应该把它归入 Quantizer Design 下的 Equivalent Transformation 子领域。

## Turn 12

### 👤 Wilson

你那你之前那个量化方法，你完全就不考虑，嗯，你就说你你之前那个量化方法，你举的那个例子，呃，印印特4的那个例子，你最大就只能量化到5.5，是任何大于5.5的。他就直接就被 clip 掉，然后量化完成以后变成15，然后你再反量化回来就变成5.5。这有点奇怪吧

### 🤖 Chatgpt

对，你说得完全正确。**一旦 Scale 和 Zero Point 被确定，量化器能够表示的数值范围就固定了。** 超出范围的数值确实会被 Clip 掉。
还是之前的 INT4 量化器：
s=0.5,z=4s=0.5,\qquad z=4s=0.5,z=4它能表示的范围就是：
[−2,5.5][-2,5.5][−2,5.5]
| 原始数值 | 计算得到的整数 | Clip 后 | 反量化结果 |
| --- | --- | --- | --- |
| -10 | -16 | 0 | -2 |
| -2 | 0 | 0 | -2 |
| 3 | 10 | 10 | 3 |
| 5.5 | 15 | 15 | 5.5 |
| 10 | 24 | 15 | 5.5 |
| 100 | 204 | 15 | 5.5 |

那么，为什么允许这种事情发生？这里就涉及两种不同的量化方式。

## **1. Static Quantization：静态量化**
假设我们要量化某个网络层的 Activation。
在部署之前，拿 1000 张图片运行模型，统计这个网络层的 Activation，得到：
xmin⁡=−2,xmax⁡=5.5x_{\min}=-2,\quad x_{\max}=5.5xmin​=−2,xmax​=5.5然后计算 Scale 和 Zero Point，并固定下来。
但是在实际推理时，用户输入的是新的图片，Activation 完全有可能出现 10、20 这样的数值。
这些数值就会被截断。
**这也是为什么 Calibration Dataset 如此重要。** 如果校准数据不能代表真实推理时的数值分布，量化误差就可能非常大。

## **2. Dynamic Quantization：动态量化**
另一种做法是，每次计算出 Activation 之后，重新统计它的最大值和最小值。
例如：

| Forward | Activation 范围 | INT4 Scale |
| --- | --- | --- |
| 第一次 | [-2, 5.5] | 0.5 |
| 第二次 | [-2, 10] | 0.8 |
| 第三次 | [-2, 100] | 6.8 |

这样就不必一直使用原来的量化范围。对于普通的 Min-Max 动态量化，除零点舍入造成的边界偏移外，基本可以覆盖当前张量的数值范围。
但是它又带来了另一个问题：**为了保留一个异常值，可能牺牲其他所有数值的精度。**

## **3. 有时候，作者甚至是故意 Clip 的**
这个地方非常反直觉，但却是量化研究中一个非常基础的问题。
假设我们有一个 Activation：
X=[−1,−0.7,−0.3,0.2,0.6,0.9,10]X=[-1,-0.7,-0.3,0.2,0.6,0.9,10]X=[−1,−0.7,−0.3,0.2,0.6,0.9,10]最后的 10 是一个异常值。

### **交互实验：量化范围应该覆盖多大？**
对称 INT4 量化范围**±****10.0**

![Image](assets/img-002.svg)

| 原始数值 | 反量化结果 | 绝对误差 |
| --- | --- | --- |
| -1.00 | -1.429 | 0.429 |
| -0.70 | 0.000 | 0.700 |
| -0.30 | 0.000 | 0.300 |
| 0.20 | 0.000 | 0.200 |
| 0.60 | 0.000 | 0.600 |
| 0.90 | 1.429 | 0.529 |
| 10.00 | 10.000 | 0.000 |

普通数值的 MSE
# **0.2405**
异常值的绝对误差
# **0.000**
全部数值的 MSE
# **0.2062**
你把范围从 10 调整到 1，就会看到：

- 普通数值的表示精度大幅提高。
- 异常值 10 被直接截断成 1。
如果一个 Tensor 有 100 万个数值，其中 999999 个都在 [-1,1] 之间，只有一个数值是 10，那么主动牺牲这个异常值，有可能反而降低整个 Tensor 的量化误差。
当然，如果那个异常值对模型输出特别重要，就不能随便截断。

## **4. 所以，Scale 本身就是一个优化变量**
最原始的 Min-Max Quantization 是：
s=xmax⁡−xmin⁡2b−1s=\frac{x_{\max}-x_{\min}}{2^b-1}s=2b−1xmax​−xmin​​但更高级的量化算法并不一定使用真实的最大值和最小值，而是寻找一个最合适的量化范围。
例如：
s∗=arg⁡min⁡s>0∥X−Q(X;s)∥F2s^*=\arg\min_{s>0} \|X-Q(X;s)\|_F^2s∗=args>0min​∥X−Q(X;s)∥F2​这里的 QQQ 表示量化再反量化。
我们实际上是在平衡两种误差：

![Image](assets/img-002.svg)
Clipping Error：范围太小，数值被截断
Rounding Error：范围太大，格子太稀疏
总误差
概念示意曲线，实际最优范围取决于数值分布和误差目标。
## **5. 回到我们已经读过的论文**
现在你应该能够理解，为什么看似非常简单的量化操作，能够产生这么多篇顶会论文。

| 论文 | 怎样处理这个问题 |
| --- | --- |
| Q-Diffusion | 收集更有代表性的校准数据，优化量化参数 |
| TDQ | 不同时间步使用不同的量化范围 |
| PTQD | 量化之后修正模型输出误差 |
| PTQ4DiT | 量化之前通过等价变换缓解异常值 |

而 PTQ4DiT 最有意思的地方恰恰是：**它既不想为了异常值而扩大格子，也不想直接截断异常值，于是它在保持矩阵乘法数学等价的前提下，重新调整数据的分布。**
这比单纯选择量化范围又多了一个可以优化的自由度。

## Turn 13

### 👤 Wilson

那现在有一个问题，如果说你一开始的 tensor 它最小值是2，最大值是9.5，它们之间的跨度是7.5，那它对它进行量化的结果能不能带我做一下 int4的

### 🤖 Chatgpt

这个例子非常好，因为它恰好涉及 **Zero Point 超出整数编码范围**的问题。
假设我们的 Tensor 是：
X=[2, 2.3, 3.5, 5.8, 7.2, 9.5]X=[2,\ 2.3,\ 3.5,\ 5.8,\ 7.2,\ 9.5]X=[2, 2.3, 3.5, 5.8, 7.2, 9.5]
## **1. 首先按照之前的方法量化**
最小值和最大值：
xmin⁡=2,xmax⁡=9.5x_{\min}=2,\quad x_{\max}=9.5xmin​=2,xmax​=9.5INT4 有 16 个编码、15 个间隔，因此：
s=9.5−224−1=0.5s=\frac{9.5-2}{2^4-1}=0.5s=24−19.5−2​=0.5现在将最小值 2 对应到整数 0，最大值 9.5 对应到整数 15。

![Image](assets/img-002.svg)
量化公式：
q=round⁡(x−20.5)q=\operatorname{round}\left(\frac{x-2}{0.5}\right)q=round(0.5x−2​)反量化公式：
x^=0.5q+2\hat x=0.5q+2x^=0.5q+2实际计算结果：

| 原始数值 | INT4 编码 | 二进制 | 反量化 |
| --- | --- | --- | --- |
| 2.0 | 0 | `0000` | 2.0 |
| 2.3 | 1 | `0001` | 2.5 |
| 3.5 | 3 | `0011` | 3.5 |
| 5.8 | 8 | `1000` | 6.0 |
| 7.2 | 10 | `1010` | 7.0 |
| 9.5 | 15 | `1111` | 9.5 |

这个方案完全可以实现压缩，保存 4-bit 整数、Scale 和偏移量即可。

## **2. 但是 Zero Point 出现了一个问题**
按照之前的公式：
z=−xmin⁡s=−20.5=−4z=-\frac{x_{\min}}{s} =-\frac{2}{0.5}=-4z=−sxmin​​=−0.52​=−4也就是说，原始浮点数 0 对应的整数编码是 -4。
然而，我们的无符号 INT4 编码范围是 0～15，根本无法表示 -4。

![Image](assets/img-002.svg)
如果采用要求 Zero Point 必须位于整数编码范围内的标准 affine quantization，就需要调整量化范围。

## **3. 标准量化器通常怎么做？**
将浮点数 0 也纳入量化范围：
xmin⁡′=min⁡(xmin⁡,0)=0x'_{\min}=\min(x_{\min},0)=0xmin′​=min(xmin​,0)=0xmax⁡′=max⁡(xmax⁡,0)=9.5x'_{\max}=\max(x_{\max},0)=9.5xmax′​=max(xmax​,0)=9.5重新计算 Scale：
s=9.5−015≈0.6333s=\frac{9.5-0}{15}\approx0.6333s=159.5−0​≈0.6333Zero Point：
z=0z=0z=0现在就有两种不同的方案。

### **两种 INT4 量化方案对比**
**方案 A：仅覆盖数据范围**

![Image](assets/img-002.svg)
**方案 B：将 0 纳入范围**

![Image](assets/img-002.svg)

| 原始数值 | 方案 A 反量化 | 方案 B 反量化 |
| --- | --- | --- |
| 2.00 | 2.000 | 1.900 |
| 2.30 | 2.500 | 2.533 |
| 3.50 | 3.500 | 3.800 |
| 5.80 | 6.000 | 5.700 |
| 7.20 | 7.000 | 6.967 |
| 9.50 | 9.500 | 9.500 |

## **4. 为什么非要能表示 0？**
因为在神经网络中，0 是一个非常特殊的数值。例如 CNN 的 zero padding、ReLU 产生的零值，都希望能够被精确表示。同时，标准整数矩阵乘法的实现通常也对 Zero Point 的格式有要求。
但这并不是说所有量化算法都必须采用方案 B。方案 A 使用独立偏移量，也是合法的数值表示方式。
**你可以发现，即使位宽固定为 INT4，我们仍然有许多自由度：**

- 量化范围覆盖哪里？
- 格子的间距是多少？
- 格子的起始位置在哪里？
- 是否必须精确表示 0？
这些都是 **Quantizer Design** 所研究的问题。量化并没有唯一的标准做法。

## Turn 14

### 👤 Wilson

ok 那我们开始阅读下一篇论文吧，我看出来这个时期的量化论文都有一种：我发现了某种分布，我想要解释并利用这个分布让 scale 更合理一些）的感觉

### 🤖 Chatgpt

你的总结很准确。2023—2024 年的 Diffusion Quantization 论文，确实存在一条非常明显的研究主线：
发现数值分布特性→解释量化误差→重新设计量化参数\boxed{ \text{发现数值分布特性} \rightarrow \text{解释量化误差} \rightarrow \text{重新设计量化参数} }发现数值分布特性→解释量化误差→重新设计量化参数​这里的量化参数不仅包括 Scale，还包括哪些元素共享 Scale，以及量化之前是否进行等价变换。
下一篇论文开始出现一个值得注意的变化：**研究者发现，数值量化误差的大小，与最终生成质量的下降程度，并不完全一致。** 于是研究开始从数值分布分析走向模型功能与任务敏感性分析。

# **ViDiT-Q：Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation**
**ICLR 2025 · 清华大学等**
首次公开于 2024 年 6 月 4 日，实际上与 PTQ4DiT 几乎是同期工作，而不是在 PTQ4DiT 发表之后才开始研究。
论文 ｜ 代码
这篇论文可以拆成三个主要贡献：

| 方法 | 解决的问题 | 研究模块 |
| --- | --- | --- |
| Fine-grained Dynamic Quantization | 不同 token、不同时间步的数值分布差异 | Quantizer |
| Timestep-aware Channel Balancing | 不同时间步需要不同的异常值迁移方案 | Quantizer |
| Metric-decoupled Mixed Precision | 不同网络层对最终生成质量的影响不同 | Precision Allocation |

前两个还是你刚才总结的研究范式，第三个则是我们今天最值得关注的部分。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc&sz=32)proceedings.iclr.cc+1

# **1. Observation：DiT 存在四个维度的数值分布差异**
之前我们阅读的论文，往往只关注其中一种或者两种分布差异。ViDiT-Q 的作者则系统地分析了四个维度。
假设 DiT 某一层的 Activation：
X∈RB×N×CX\in\mathbb R^{B\times N\times C}X∈RB×N×C其中 BBB 是 batch size，NNN 是 token 数量，CCC 是 hidden dimension。
在视频生成中，NNN 还同时包含空间和时间维度的 token。

### **四种 Activation Variation**
**① Token-wise**

![Image](assets/img-002.svg)
不同 token 的整体数值幅度不同。**② Channel-wise**

![Image](assets/img-002.svg)
某些 embedding dimension 存在异常值。**③ Timestep-wise**

![Image](assets/img-002.svg)
不同去噪时间步的分布发生变化。**④ CFG-wise**

![Image](assets/img-002.svg)
有条件与无条件生成的激活分布不同。根据原论文的四类观察绘制的示意图，并非实测数据。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org其实作者并没有发现什么全新的量化误差机制。这四个问题最终都可以归结到同一个原因：
**不应该让数值分布差异很大的元素共享同一组量化参数。**
接下来我们看他怎么处理。

# **2. 创新一：Fine-grained Dynamic Quantization**

## **2.1 Per-token Quantization**
我们之前讨论量化的时候，总是假设整个 Tensor 共享一个 Scale。
但其实量化器可以有不同的粒度（Granularity）。
假设：
X=[0.10.30.20.5123510203050]X= \begin{bmatrix} 0.1&0.3&0.2&0.5\\ 1&2&3&5\\ 10&20&30&50 \end{bmatrix}X=​0.1110​0.3220​0.2330​0.5550​​这里有三个 token，每个 token 包含四个 channel。

### **交互实验：不同量化粒度**
采用对称 INT4 量化。
![Image](assets/img-002.svg)
**反量化后的 Activation**

| 0.071 | 0.286 | 0.214 | 0.500 |
| --- | --- | --- | --- |
| 0.714 | 2.143 | 2.857 | 5.000 |
| 7.143 | 21.429 | 28.571 | 50.000 |

Scale 数量
# **3**
整体量化 MSE
# **1.0307**
你切换到 Per-tensor 的时候，前两个 token 中的大部分信息都会直接消失。
而 Per-token Quantization 给每一行独立的 Scale，就能够解决这个问题。
这不是一个非常新的算法，LLM 量化中早就使用了这种技术。但 ViDiT-Q 发现它对于具有大量视觉 token 的 DiT 尤其重要。

## **2.2 为什么不直接使用 Per-channel Activation Quantization？**
这里涉及一个很有意思的硬件问题。
假设：
Y=XWY=XWY=XW其中：
X∈RN×C,W∈RC×DX\in\mathbb R^{N\times C},\quad W\in\mathbb R^{C\times D}X∈RN×C,W∈RC×D计算其中一个输出元素：
Yij=∑k=1CXikWkjY_{ij}=\sum_{k=1}^{C}X_{ik}W_{kj}Yij​=k=1∑C​Xik​Wkj​如果 Activation 采用 per-token quantization，Weight 采用 per-output-channel quantization：
Xik≈siXqikXX_{ik}\approx s_i^Xq_{ik}^XXik​≈siX​qikX​Wkj≈sjWqkjWW_{kj}\approx s_j^Wq_{kj}^WWkj​≈sjW​qkjW​那么：
Yij≈siXsjW∑k=1CqikXqkjW\boxed{ Y_{ij}\approx s_i^Xs_j^W \sum_{k=1}^{C}q_{ik}^Xq_{kj}^W }Yij​≈siX​sjW​k=1∑C​qikX​qkjW​​**两个 Scale 都可以被提到求和符号外面。**

![Image](assets/img-002.svg)
我们可以先使用整数 Tensor Core 进行矩阵乘法，再统一乘上两个 Scale。
但如果 Activation 沿输入 channel 量化，每一个 kkk 都有独立的 Scale：
Yij≈sjW∑kskXqikXqkjWY_{ij}\approx s_j^W \sum_k s_k^Xq_{ik}^Xq_{kj}^WYij​≈sjW​k∑​skX​qikX​qkjW​此时 skXs_k^XskX​ 就无法直接提到求和符号外面。
这会增加低精度矩阵乘法的实现难度。
当然，现代 Blackwell 已经原生支持沿归约维度进行 block scaling，所以硬件约束和这篇论文所处的 INT8 时代有所不同。
**这一点很值得学习：量化算法不只是要考虑误差，还必须考虑 Scale 所在的维度是否适合硬件计算。**

## **2.3 Dynamic Quantization**
对于不同 timestep 和 CFG 分支的分布变化，作者采取了一个非常简单的方案：
直接在每次 forward 时，重新计算每个 token 的 Min、Max。
si(X)=max⁡jXij−min⁡jXij2b−1s_i(X)=\frac{\max_j X_{ij}-\min_j X_{ij}}{2^b-1}si​(X)=2b−1maxj​Xij​−minj​Xij​​不用 TDQ 的 MLP，也不用预先学习每个 timestep 的 Scale。

| 方法 | Quantization Scale 的来源 |
| --- | --- |
| Q-Diffusion | 离线校准集 |
| TDQ | 根据 timestep 预测 |
| ViDiT-Q | 当前真实 Activation 的 Min、Max |

作者通过 kernel fusion 减少在线统计带来的开销。在其硬件实验中，普通 W8A8 的加速比是 1.74×，引入完整 ViDiT-Q 量化处理之后是 1.71×。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org+1
所以它的第一个贡献，本质上就是把 LLM 已有的 **Dynamic Per-token Quantization** 应用到了 DiT 上。

# **3. 创新二：Static-Dynamic Channel Balancing**
这是上一篇 PTQ4DiT 的直接延伸。
不过这里有一个论文版本区别：2024 年的早期预印本采用分时间段的 smoothing 系数，**ICLR 2025 正式版则改成了 Scaling + Rotation 的组合**。我们以下以正式版为准。
正式版全文 arXiv v3

## **3.1 PTQ4DiT 还有什么问题？**
PTQ4DiT 使用：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)其中：
sj=ajwjs_j=\sqrt{\frac{a_j}{w_j}}sj​=wj​aj​​​但是，这个 SSS 在整个去噪过程中是固定的。
如果异常值所在的 channel 随时间变化呢？

### **Time-varying Channel Outliers**
早期 timestep
![Image](assets/img-002.svg)
中期 timestep
![Image](assets/img-002.svg)
后期 timestep
![Image](assets/img-002.svg)
异常通道随 timestep 变化的示意数据。你在早期把第二个 channel 的 Activation 压小、Weight 放大。
但到了后期，第二个 channel 可能已经没有异常值了，反而是其他 channel 出现了异常值。
所以固定的 SSS 可能无法解决整个生成过程中的异常值问题。
ViDiT-Q 作者进一步分析 DiT 的 feature modulation，认为部分通道不平衡来自固定的预训练参数，另一部分来自 timestep embedding 引起的变化。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
他们因此引入了另一种等价变换。

## **3.2 Rotation：旋转量化**
这是一个非常重要的新概念。之前我们只接触过对角矩阵缩放，现在把这个变换推广到正交矩阵。
假设：
RR⊤=IRR^\top=IRR⊤=I那么：
XW=(XR)(R⊤W)\boxed{ XW=(XR)(R^\top W) }XW=(XR)(R⊤W)​这和 PTQ4DiT 的原理一样，都利用了矩阵乘法的等价性。
但两者改变数值分布的方式不同。

- Scaling：每个 channel 独立放大或缩小。
- Rotation：将不同 channel 的数值混合起来。
例如我们有一个 Activation：
X=[10,0]X=[10,0]X=[10,0]使用归一化的 Hadamard 矩阵：
R=12[111−1]R=\frac{1}{\sqrt2} \begin{bmatrix} 1&1\\ 1&-1 \end{bmatrix}R=2​1​[11​1−1​]那么：
XR=[7.071,7.071]XR=[7.071,7.071]XR=[7.071,7.071]原来 10 集中在一个 channel 上，现在它被分散到了两个 channel。

### **交互实验：旋转如何分散异常值**
旋转角度**45****°**

![Image](assets/img-002.svg)
最大绝对值
# **7.071**
L2 Norm（保持不变）
# **10.000**
使用二维正交旋转说明原理。实际方法采用 Hadamard 变换。Rotation 不保证每一个输入的最大值都会降低，但可以使许多存在集中异常值的向量变得更加均匀。
这类方法在 LLM 量化中已经有代表性研究，例如 QuaRot，NeurIPS 2024。

## **3.3 ViDiT-Q 怎么结合二者？**
作者发现，只使用 Scaling 或者只使用 Rotation 都不够理想，因此直接组合：
Y=XW=(XS−1)(SW)=(XS−1R)⏟X~(R⊤SW)⏟W~\begin{aligned} Y&=XW\\ &=(XS^{-1})(SW)\\ &=\underbrace{(XS^{-1}R)}_{\tilde X} \underbrace{(R^\top SW)}_{\tilde W} \end{aligned}Y​=XW=(XS−1)(SW)=X~(XS−1R)​​W~(R⊤SW)​​​**Original Activation & Weight**
X,WX,WX,W
**Scaling — SmoothQuant**
XS−1,SWXS^{-1},SWXS−1,SW
先缓解固定的、严重的通道不平衡**Rotation — QuaRot**
XS−1R,R⊤SWXS^{-1}R,R^\top SWXS−1R,R⊤SW
再分散剩余的、随输入变化的异常值**Dynamic Per-token Quantization**
对变换后的张量执行低比特量化注意这里的 Dynamic 并不意味着每个 timestep 都要重新求一个旋转矩阵。固定的旋转矩阵就能够处理随输入变化的数值分布。
Weight 可以提前完成全部变换，Activation 则在推理时进行相应操作。
这仍然属于我们研究地图中的 **Quantizer Design → Equivalent Transformation**。

# **4. 创新三：Metric-decoupled Mixed Precision**
这是整篇论文我认为研究价值最高的地方。
因为作者终于开始关注一个不同的问题：**量化误差小，是否真的意味着模型性能下降小？**

## **4.1 作者是怎么发现问题的？**
他们进行了逐层量化敏感性分析。
假设有一个 28 层的 DiT，可以做下面两类实验：

- 每次仅量化其中一个 Layer，观察最终生成质量下降多少。
- 将整个模型量化，再单独恢复某个 Layer 的精度，观察生成质量恢复多少。
作者发现，有些层的量化会造成非常严重的生成质量下降，即使它们本身的数值误差并不算大。
这意味着模型可能存在 **Quantization Bottleneck Layer**。

### **量化敏感性分析**

![Image](assets/img-002.svg)
机制示意：第 6、12 层即使局部量化误差较小，也可能对生成质量产生巨大影响。这一点从数学上完全可以解释。
假设网络由多个 Layer 组成：
f(x)=fL∘⋯∘f2∘f1(x)f(x)=f_L\circ\cdots\circ f_2\circ f_1(x)f(x)=fL​∘⋯∘f2​∘f1​(x)如果第 lll 层产生了量化误差 δl\delta_lδl​，那么最终输出的变化近似为：
Δy≈JLJL−1⋯Jl+1⏟后续网络的 Jacobianδl\Delta y\approx \underbrace{J_LJ_{L-1}\cdots J_{l+1}}_{\text{后续网络的 Jacobian}} \delta_lΔy≈后续网络的 JacobianJL​JL−1​⋯Jl+1​​​δl​也就是说，最终误差不仅取决于 δl\delta_lδl​ 的大小，还取决于后续网络如何处理这个扰动。
这是我补充的数学解释，不是论文提出的新推导。
所以我们真正应该衡量的并不是：
∥δl∥2\|\delta_l\|^2∥δl​∥2而是这个扰动对于最终任务的影响。

## **4.2 第二个 Observation：不同 Layer 的功能不同**
对于视频生成，生成质量实际上包含多个维度：

- 是否按照文字要求生成正确的物体？
- 每一帧的画面是否清晰？
- 不同帧之间的运动是否连贯？
作者发现，不同类型的 Layer 对这三个维度有不同的影响倾向。

### **Layer Type × Task Metric**

| Layer | 文本对齐 | 画面质量 | 时序一致性 |
| --- | --- | --- | --- |
| Cross Attention | 主要 | 次要 | 次要 |
| Spatial Attention | 次要 | 主要 | 次要 |
| FFN | 次要 | 主要 | 次要 |
| Temporal Attention | 次要 | 次要 | 主要 |

原论文 Figure 20 的定性结论简化展示，并不表示不同模块只影响单一指标。arxiv.orgCross Attention 本来就是用来建立文本和视觉 token 之间的关系的。
Temporal Attention 本来就是用来建立不同视频帧之间的联系的。
所以作者认为，评价不同模块的量化敏感性时，不应该只使用同一个 MSE 指标。

## **4.3 具体怎么分配位宽？**
假设我们的目标是 W4A8，但是允许一部分 Layer 使用 W8A8。
整个算法大致如下。
第一步，将 Layer 按照功能分组：
G1={Cross Attention}G_1=\{\text{Cross Attention}\}G1​={Cross Attention}G2={Spatial Attention, FFN}G_2=\{\text{Spatial Attention, FFN}\}G2​={Spatial Attention, FFN}G3={Temporal Attention}G_3=\{\text{Temporal Attention}\}G3​={Temporal Attention}第二步，根据各组的整体敏感性（作者使用生成结果相对 FP16 的 MSE），给不同组分配额外的位宽预算。
第三步，在每一组内部使用对应的任务指标进行排序。
例如，对于 Cross Attention：
Il=CLIPScore⁡(ffp)−CLIPScore⁡(fq,l)I_l= \operatorname{CLIPScore}(f_{\mathrm{fp}}) -\operatorname{CLIPScore}(f_{q,l})Il​=CLIPScore(ffp​)−CLIPScore(fq,l​)对于 FFN，则可以使用视频质量评估指标 VQA。
第四步，优先将组内最敏感的 Layer 提升到高精度，直到达到预算限制。
同时，将去噪过程分成四个时间段，分别进行敏感性分析，考虑 timestep 维度的精度分配。

### **Mixed Precision Allocation**

![Image](assets/img-002.svg)
W4A8W8A8概念示意，非论文实际位宽配置。精度方案在部署前确定。这一次是真正的 Precision Allocation 了。
它不仅改变了 Scale，而且改变了不同 Layer、不同 timestep 所使用的 Bit-width。
但它仍然是离线搜索出来的固定精度方案，不会根据某一次生成的实时状态重新选择精度。

# **5. 哪些创新真正 Work？**
我们直接看正式版论文的 Table 2。

### **OpenSORA · W4A8 消融实验**
VQA-Technical，衡量视频技术质量，越高越好。FP16
**51.90**
静态 Per-tensor
**0.09**
Dynamic Per-token
**10.99**

+ Scaling
**22.85**

+ Rotation（替代 Scaling）
**33.13**

+ Scaling & Rotation
**42.26**

+ MSE Mixed Precision
**38.73**

+ Metric-decoupled MP
**49.38**
arxiv.org这张图很有研究价值。
首先，仅仅将静态 Per-tensor Quantization 改成 Dynamic Per-token Quantization，就让模型从几乎无法生成有效内容变成能够生成有效内容。
然后，Scaling 与 Rotation 结合之后，又进一步提高了生成质量。
但最有意思的是：
**使用 MSE 进行 Mixed Precision 搜索，效果竟然比完全不使用 Mixed Precision 更差。**
VQA-Technical 从 42.26 降到了 38.73。而使用 Metric-decoupled Mixed Precision 后则提高到了 49.38。
再看附录中三种精度搜索方法的比较。

| 精度分配方法 | CLIPSIM ↑ | VQA-A ↑ | VQA-T ↑ | ΔFlow ↓ |
| --- | --- | --- | --- | --- |
| 不使用混合精度 | 0.181 | 60.22 | 42.26 | **0.151** |
| MSE Search | 0.179 | 53.34 | 38.73 | 0.258 |
| 多指标联合搜索 | 0.179 | 51.26 | 35.41 | 0.279 |
| Metric-decoupled | **0.199** | **60.62** | **49.38** | 0.334 |

arxiv.org当然，作者的方法并没有在所有指标上都获得改善，例如 ΔFlow 反而退化了。因此，它还没有真正解决多目标优化问题。
但至少证明了传统的 MSE-based Sensitivity 并不是一个总能 work 的指标。

# **6. 实际硬件收益**

### **NVIDIA A100 · 端到端实测**
**FP16**
显存优化1.00×
推理加速1.00×
**Naive W8A8**
显存优化1.99×
推理加速1.74×
**ViDiT-Q W8A8**
显存优化1.99×
推理加速1.71×
**ViDiT-Q W4A8 MP**
显存优化2.42×
推理加速1.38×
原论文 Figure 7，batch size 1，20 个去噪步。arxiv.org这里有一个非常值得注意的现象：W4A8 的端到端速度反而不如 W8A8。
这是因为当时的硬件和 kernel 实现中，W4A8 的主要收益是减少权重存储，而不是充分降低计算成本，同时混合精度又保留了较高精度路径。
这也是现代 Blackwell 原生 W4A4 计算值得研究的原因。

# **7. 更新我们的研究地图**

### **Diffusion Quantization Research Map**

| 模块 | Q-Diff | TDQ | PTQD | PTQ4DiT | ViDiT-Q |
| --- | --- | --- | --- | --- | --- |
| Calibration |  | — | — |  | — |
| Quantizer |  |  | — |  |  |
| Precision Allocation | — | — |  | — |  |
| Optimization | — | — | — | — | — |
| Sampling | — | — |  | — | — |
| Hardware | — | — | — |  |  |

现在 Quantizer Design 本身也值得进一步拆分。

| Quantizer 子模块 | 代表方法 |
| --- | --- |
| Grouping | Q-Diffusion 的 shortcut splitting |
| Scale Estimation | TDQ 的 timestep-conditioned scale |
| Dynamic Quantization | ViDiT-Q 的在线 Min-Max |
| Equivalent Scaling | PTQ4DiT、SmoothQuant |
| Equivalent Rotation | QuaRot、ViDiT-Q |
| Low-rank Decomposition | 下一篇 SVDQuant |

# **8. 这篇论文究竟有什么新的研究范式？**
结合你刚才的观察，我认为我们现在可以把整个领域的研究分成两个层次。
**第一层：Distribution-aware Quantization**
min⁡Q∥XW−Q(X)Q(W)∥2\min_Q\|XW-Q(X)Q(W)\|^2Qmin​∥XW−Q(X)Q(W)∥2研究数值分布，尽可能降低量化误差。**第二层：Task-aware Quantization**
min⁡QLtask(fQ)\min_Q\mathcal L_{\rm task}(f_Q)Qmin​Ltask​(fQ​)研究哪些量化误差真正影响模型完成任务的能力。Q-Diffusion、TDQ、PTQ4DiT，主要都属于第一层。
ViDiT-Q 的前两个创新也属于第一层，但第三个创新已经进入第二层。
这与我们自己的机器人研究计划高度相关。我们之前计划在同一个仿真状态下分别执行 FP4 和 FP8 的动作，就是为了直接衡量量化对任务结果的影响，而不是仅仅衡量动作 MSE。
区别在于，ViDiT-Q 研究的是网络层与去噪时间步的敏感性，我们还可以研究机器人外部环境状态的敏感性。

## **下一篇：SVDQuant — ICLR 2025**
我认为下一篇会比前面几篇更有技术含量。
到目前为止，我们学习的异常值处理方法主要是：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)或者：
XW=(XR)(R⊤W)XW=(XR)(R^\top W)XW=(XR)(R⊤W)这些方法都希望通过某种等价变换，使整个张量适合低精度量化。
但是 SVDQuant 提出了一个不同的思路：
**如果一个权重矩阵中只有少量成分很难量化，为什么非要让整个矩阵使用同一种表示方式？**
它将权重分解为：
W=AB+WresidualW=AB+W_{\rm residual}W=AB+Wresidual​高精度计算低秩部分，低精度计算剩余部分。
XW=(XA)B⏟高精度低秩计算+XWresidual⏟低精度计算XW= \underbrace{(XA)B}_{\text{高精度低秩计算}} + \underbrace{XW_{\rm residual}}_{\text{低精度计算}}XW=高精度低秩计算(XA)B​​+低精度计算XWresidual​​​这就从之前的 Scale Design 和 Equivalent Transformation，进入了 **Decomposition-based Quantization**。也是理解现代 W4A4 生成模型推理非常重要的一篇论文。

## Turn 15

### 👤 Wilson

我们看 svd quant

### 🤖 Chatgpt

# **SVDQuant：Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models**
**ICLR 2025 Spotlight · MIT、NVIDIA、CMU 等**
论文原文 ｜ 量化代码 DeepCompressor ｜ 推理引擎 Nunchaku
这篇论文非常值得精读。相比前面几篇，它真正改变了量化模型的计算结构，而且与我们手上的 RTX 5090 直接相关。
它的核心思想是：**既然 Activation 和 Weight 都有异常值，而且在 W4A4 下两者都承受不起异常值，为什么不额外增加一个很便宜的高精度计算分支，专门处理难以量化的成分？**
FLUX.1 · 12B 模型
# **3.5×**
相对 BF16 的模型显存缩减
RTX 5090 · NVFP4
# **3.1×**
相对 NF4 W4A16 的推理加速

![Image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc&sz=32)
proceedings.iclr.cc前面我们读过的论文，大多试图寻找更合理的 Scale。而 SVDQuant 开始研究一个更本质的问题：**怎样重新组织矩阵乘法，让绝大部分计算能够放心地使用 4 bit。**

# **1. 为什么 SmoothQuant 和 PTQ4DiT 不够用了？**
先回忆上一篇论文：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)这种方法能够将 Activation 的异常值迁移给 Weight，或者反过来。
但是，当我们做 W4A4 量化时，Weight 和 Activation 都只有 4 bit，都非常容易受到异常值影响。

### **从 W8A8 到 W4A4 的问题变化**
**原始模型**

![Image](assets/img-002.svg)
**向 Weight 迁移异常值后**

![Image](assets/img-002.svg)
示意数据：Activation 的异常值减少了，但 Weight 的量化难度可能进一步增加。SmoothQuant 本质上是在两个张量之间重新分配量化难度。
SVDQuant 则引入了第三个地方，让异常值对应的主要计算进入一个高精度分支。
这就是它与 PTQ4DiT 最本质的区别。

# **2. 先理解 SVDQuant 的完整计算过程**
假设我们有一个 Linear Layer：
Y=XWY=XWY=XW其中：
X∈RN×4096,W∈R4096×4096X\in\mathbb R^{N\times4096},\qquad W\in\mathbb R^{4096\times4096}X∈RN×4096,W∈R4096×4096SVDQuant 对这个 Linear Layer 做三步处理。

## **Step 1：将 Activation 异常值迁移到 Weight**
首先沿用我们已经学过的 SmoothQuant：
X^=XS−1,W^=SW\hat X=XS^{-1},\qquad \hat W=SWX^=XS−1,W^=SW满足：
XW=X^W^XW=\hat X\hat WXW=X^W^但是这一次，作者不要求 Activation 和 Weight 的 Salience 尽可能相等。
它可以更积极地将 Activation 中的异常值迁移给 Weight，因为下一步还有专门处理 Weight 异常值的算法。
具体使用：
sj=ajαwj1−αs_j=\frac{a_j^\alpha}{w_j^{1-\alpha}}sj​=wj1−α​ajα​​作者通过校准数据，逐层搜索使 SVD 分解及量化之后的输出 MSE 最小的 α\alphaα。
这比 PTQ4DiT 直接固定 α=0.5\alpha=0.5α=0.5 多了一个优化自由度。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **Step 2：将 Weight 分解成两个部分**
W^=L1L2+R\boxed{\hat W=L_1L_2+R}W^=L1​L2​+R​其中：
L1∈R4096×32L_1\in\mathbb R^{4096\times32}L1​∈R4096×32L2∈R32×4096L_2\in\mathbb R^{32\times4096}L2​∈R32×4096R∈R4096×4096R\in\mathbb R^{4096\times4096}R∈R4096×4096作者希望 L1L2L_1L_2L1​L2​ 包含 Weight 中数值幅度较大的主要成分，而 RRR 是剩余的 Residual Weight。

### **Low-rank Decomposition**

![Image](assets/img-002.svg)
矩阵尺寸与数值分布示意。低秩分支的矩阵乘积仍然是 4096×4096，但实际只保存和计算两个小矩阵。
## **Step 3：两个分支分别计算**
现在原来的矩阵乘法可以改写成：
Y=X^W^=X^(L1L2+R)=(X^L1)L2+X^R\begin{aligned} Y&=\hat X\hat W\\ &=\hat X(L_1L_2+R)\\ &=(\hat XL_1)L_2+\hat XR \end{aligned}Y​=X^W^=X^(L1​L2​+R)=(X^L1​)L2​+X^R​然后，只对第二个分支进行 4-bit 量化。
Yq=(X^L1)L2⏟BF16+Q4(X^)Q4(R)⏟W4A4\boxed{ Y_q= \underbrace{(\hat XL_1)L_2}_{\text{BF16}} + \underbrace{Q_4(\hat X)Q_4(R)}_{\text{W4A4}} }Yq​=BF16(X^L1​)L2​​​+W4A4Q4​(X^)Q4​(R)​​​这里的 Q4Q_4Q4​ 表示量化后的数值表示，公式省略了底层 Scale 和累加精度的处理。

### **SVDQuant Linear Layer**

![Image](assets/img-002.svg)
注意一个非常关键的细节：**高精度分支接收到的是尚未量化的 Activation。**
所以这部分不仅避免了 Weight Quantization Error，也避免了 Activation Quantization Error。

# **3. 为什么使用 SVD？SVD 到底做了什么？**
我们先复习一下奇异值分解（Singular Value Decomposition）。
任意实矩阵都可以分解成：
W=UΣV⊤W=U\Sigma V^\topW=UΣV⊤其中：
Σ=diag⁡(σ1,σ2,…)\Sigma=\operatorname{diag}(\sigma_1,\sigma_2,\ldots)Σ=diag(σ1​,σ2​,…)奇异值按照大小排序：
σ1≥σ2≥⋯≥0\sigma_1\geq\sigma_2\geq\cdots\geq0σ1​≥σ2​≥⋯≥0这个矩阵还可以写成一系列 Rank-1 矩阵的和：
W=∑i=1min⁡(m,n)σiuivi⊤W=\sum_{i=1}^{\min(m,n)} \sigma_i u_iv_i^\topW=i=1∑min(m,n)​σi​ui​vi⊤​每一个奇异值决定了对应 Rank-1 成分的幅度。
因此，我们可以只取前 rrr 个奇异值及对应的向量：
Wr=UrΣrVr⊤W_r=U_r\Sigma_rV_r^\topWr​=Ur​Σr​Vr⊤​然后把它写成两个低秩矩阵的乘积：
L1=UrΣr,L2=Vr⊤L_1=U_r\Sigma_r,\qquad L_2=V_r^\topL1​=Ur​Σr​,L2​=Vr⊤​剩余部分就是：
R=W−WrR=W-W_rR=W−Wr​
## **3.1 作者真正重要的 Observation**
SVD 本身当然不是创新。
真正重要的发现是：**在经过 SmoothQuant 的 Weight 中，奇异值分布会变得更加集中，少数奇异值远大于其他奇异值。**

### **Figure 5：Smoothing 前后的奇异值分布**

![Image](assets/img-002.svg)
原始 WeightSmoothing 后Residual根据论文 Figure 5 的定性观察绘制，非原始实测曲线。Residual 的奇异值按自身序号重新排列。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org也就是说，经过 Smoothing 后产生的那些大数值，很多可以由少量低秩成分表示。
这就让作者可以使用 Rank 32 的矩阵，吸收 Weight 中相当一部分的大幅度成分。

## **3.2 手算一个简单的例子**
假设经过 Smoothing 后，Weight 变成：
W^=[1001001−1]\hat W= \begin{bmatrix} 100&100\\ 1&-1 \end{bmatrix}W^=[1001​100−1​]这个矩阵的奇异值分别约为：
σ1=141.42,σ2=1.414\sigma_1=141.42,\qquad\sigma_2=1.414σ1​=141.42,σ2​=1.414它的大部分 Frobenius 能量都集中在第一个奇异值上。
取 Rank 1 分解：
L1L2=[1000][11]=[10010000]L_1L_2= \begin{bmatrix} 100\\0 \end{bmatrix} \begin{bmatrix} 1&1 \end{bmatrix} = \begin{bmatrix} 100&100\\ 0&0 \end{bmatrix}L1​L2​=[1000​][1​1​]=[1000​1000​]剩下的 Residual 为：
R=[001−1]R= \begin{bmatrix} 0&0\\ 1&-1 \end{bmatrix}R=[01​0−1​]现在用我们之前学习的对称 INT4 Min-Max Quantization：

### **直接量化与 SVD 分解后量化**
**直接 INT4**
[1001001−1]\begin{bmatrix}100&100\\1&-1\end{bmatrix}[1001​100−1​]Scale = 100 / 7 = 14.29[10010000]\begin{bmatrix}100&100\\\color{#dc2626}{0}&\color{#dc2626}{0}\end{bmatrix}[1000​1000​]**SVDQuant**
[10010000]\begin{bmatrix}100&100\\0&0\end{bmatrix}[1000​1000​]以上保留 BF16+[001−1]+\begin{bmatrix}0&0\\1&-1\end{bmatrix}+[01​0−1​]Residual Scale = 1 / 7 = 0.143[1001001−1]\begin{bmatrix}100&100\\1&-1\end{bmatrix}[1001​100−1​]直接量化的 Weight MSE
# **0.5**
SVDQuant 的 Weight MSE
# **0**
理想化的二维整数 per-tensor 量化示例。实际模型采用分组量化，且残差不一定可以被精确表示。你现在可以看到，它和之前的异常值迁移有什么区别了。
PTQ4DiT 只能通过 Scale 在两个张量之间重新分配异常值。
而 SVDQuant 可以把异常值对应的主要矩阵成分直接移出低精度计算路径。

# **4. 为什么 SVD 分解能够降低量化误差？**
这一部分对应论文的两个 Proposition。
我们实际上希望最小化：
E(X,W)=∥XW−Q(X)Q(W)∥FE(X,W)=\|XW-Q(X)Q(W)\|_FE(X,W)=∥XW−Q(X)Q(W)∥F​定义 Activation 和 Weight 的量化误差：
ΔX=Q(X)−X\Delta X=Q(X)-XΔX=Q(X)−XΔW=Q(W)−W\Delta W=Q(W)-WΔW=Q(W)−W将它们展开：
Q(X)Q(W)−XW=(X+ΔX)(W+ΔW)−XW=XΔW+ΔXW+ΔXΔW\begin{aligned} Q(X)Q(W)-XW &=(X+\Delta X)(W+\Delta W)-XW\\ &=X\Delta W+\Delta XW+\Delta X\Delta W \end{aligned}Q(X)Q(W)−XW​=(X+ΔX)(W+ΔW)−XW=XΔW+ΔXW+ΔXΔW​因此：
E≤∥X∥F∥ΔW∥F+∥ΔX∥F∥W∥F+∥ΔX∥F∥ΔW∥F\boxed{ E\leq \|X\|_F\|\Delta W\|_F+ \|\Delta X\|_F\|W\|_F+ \|\Delta X\|_F\|\Delta W\|_F }E≤∥X∥F​∥ΔW∥F​+∥ΔX∥F​∥W∥F​+∥ΔX∥F​∥ΔW∥F​​这告诉我们一个事实：量化后的 Linear Layer 输出误差，不仅取决于量化误差本身，还取决于 Activation 和 Weight 的数值幅度。
现在使用 SVDQuant：
Yq=X^L1L2+Q(X^)Q(R)Y_q=\hat XL_1L_2+Q(\hat X)Q(R)Yq​=X^L1​L2​+Q(X^)Q(R)因为高精度分支不参与 4-bit 量化，所以忽略 BF16 自身的舍入误差后：
ESVDQuant=∥X^R−Q(X^)Q(R)∥F\boxed{ E_{\rm SVDQuant} = \|\hat XR-Q(\hat X)Q(R)\|_F }ESVDQuant​=∥X^R−Q(X^)Q(R)∥F​​原来的量化问题从 E(X,W)E(X,W)E(X,W) 变成了 E(X^,R)E(\hat X,R)E(X^,R)。
而这两个张量都已经被处理过：

| 张量 | 降低量化难度的手段 |
| --- | --- |
| X^\hat XX^ | SmoothQuant 缓解异常值 |
| RRR | SVD 去除主要的大幅度成分 |

作者接下来利用一个经典数学定理：Eckart–Young–Mirsky Theorem。
截断 SVD 是 Frobenius Norm 意义下最优的低秩近似：
L1∗,L2∗=arg⁡min⁡L1,L2∥W^−L1L2∥F2L_1^*,L_2^*= \arg\min_{L_1,L_2} \|\hat W-L_1L_2\|_F^2L1∗​,L2∗​=argL1​,L2​min​∥W^−L1​L2​∥F2​其残差满足：
∥R∥F2=∑i=r+1min⁡(m,n)σi2\boxed{ \|R\|_F^2=\sum_{i=r+1}^{\min(m,n)}\sigma_i^2 }∥R∥F2​=i=r+1∑min(m,n)​σi2​​所以，如果前 32 个奇异值很大，那么去掉它们之后，Residual 的数值能量就会大幅下降。
作者进一步在一定分布条件下，把残差的数值能量与量化误差上界联系起来。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org+1
不过，这里要注意一个理论边界：**SVD 保证的是 Residual 的 Frobenius Norm 最小，并不保证 Residual 的最大绝对值、实际量化 MSE 或最终模型损失最小。**
这是一个合理的优化代理目标，而不是量化问题的严格最优解。

# **5. 这不就是 LoRA 吗？**
从网络计算结构上看，确实非常像 LoRA。
但两者解决的问题完全不同。

|  | LoRA | SVDQuant |
| --- | --- | --- |
| 原始目的 | 低成本微调 | 低精度推理 |
| 计算形式 | XW+XABXW+XABXW+XAB | Q(X)Q(R)+XABQ(X)Q(R)+XABQ(X)Q(R)+XAB |
| 低秩矩阵来源 | 梯度训练 | SVD 分解及后续校准 |
| 低秩分支作用 | 学习新的模型能力 | 保留原始模型的主要成分 |
| 是否修改原模型功能 | 是 | 量化前数学等价 |

SVDQuant 的高精度分支并不是额外学习了一项能力，而是从原始 Weight 中分离出来的已有成分。

## **5.1 为什么不直接量化，再用 LoRA 补偿误差？**
你应该很自然地能想到另一种算法。
首先对 Weight 进行量化：
Wq=Q(W)W_q=Q(W)Wq​=Q(W)然后计算量化误差：
EW=W−WqE_W=W-W_qEW​=W−Wq​接下来对误差矩阵进行低秩分解：
EW≈ABE_W\approx ABEW​≈AB推理时：
Y=XWq+XABY=XW_q+XABY=XWq​+XAB实际上已经有论文这么做了，例如 LoRC。
SVDQuant 专门比较了这两条路线。
**Quantize First**
LoRC 风格Weight WWW
Quantization误差 W−Q(W)W-Q(W)W−Q(W)
SVD 补偿误差**Decompose First**
SVDQuantWeight W^\hat WW^
SVD 分解残差 W^−L1L2\hat W-L_1L_2W^−L1​L2​
Quantization作者发现，Weight 本身的奇异值分布比较集中，但是量化误差矩阵的奇异值分布更加分散。
也就是说：

- 原始 Weight 中的大幅度成分，可以很好地用低秩矩阵表示。
- 已经产生的量化误差，不一定具有明显的低秩结构。
所以，与其在量化产生错误之后用低秩矩阵补偿，不如先分离主要成分，防止量化误差产生。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
实际实现还会迭代调整低秩分支和量化残差，并选出误差最小的结果，所以最终算法不只是执行一次 `torch.linalg.svd()` 就结束。
**我认为这才是整篇论文最有研究价值的 Observation。** 它不仅提出了一个方法，还通过数值结构分析解释了为什么两种看起来很相似的计算顺序，会产生完全不同的效果。

# **6. 为什么额外增加一个 BF16 分支，还能更快？**
我们计算一下。
一个普通 Linear Layer：
W∈R4096×4096W\in\mathbb R^{4096\times4096}W∈R4096×4096每个 token 需要的 MACs 为：
40962=16,777,2164096^2=16,777,21640962=16,777,216如果低秩分支的 Rank 为 32：
MACs⁡LR=4096×32+32×4096\operatorname{MACs}_{\rm LR} =4096\times32+32\times4096MACsLR​=4096×32+32×4096=262,144=262,144=262,144因此额外计算量比例为：
262,14416,777,216=1.5625%\frac{262,144}{16,777,216} =1.5625\%16,777,216262,144​=1.5625%
### **交互实验：低秩分支的成本**
Linear Layer Dimension4096 × 4096Low-rank Branch Rank**32**
81282564-bit 主分支BF16 低秩分支额外 MACs
# **1.56****%**
额外权重存储（相对纯 4-bit）
# **6.25****%**
原始 BF16 权重
## **32.00** **MiB**
SVDQuant 权重
## **8.50** **MiB**
仅计算矩阵乘法次数及参数存储，不包含 Scale、对齐填充、中间 Activation 与实际 Kernel 开销。虽然额外增加了两个矩阵乘法，但是它们的 FLOPs 非常少。
原来的大型矩阵乘法仍然可以使用 FP4 Tensor Core。
然而，实际情况没有这么简单。

## **6.1 Nunchaku：真正困难的是访存**
假设你直接使用 PyTorch 实现：
这里的问题是，两个分支都需要读取完整的 Activation，而且最后还需要分别产生完整的 Output，再将它们相加。
即使低秩分支的 FLOPs 只有 1.56%，它的 Activation 读写量也不会变成原来的 1.56%。
所以，低秩计算很容易成为 Memory-bound Operation。
作者设计的 Nunchaku 推理引擎，就是把两条分支的 Kernel 融合起来。

### **Nunchaku Kernel Fusion**
**未优化的实现**

![Image](assets/img-002.svg)
各分支独立读取、写入数据。**Nunchaku**
Fused Kernel 1 · 共享输入Quantize
Down Projection
Fused Kernel 2 · 共享输出4-bit GEMM
Up Projection
融合计算，减少重复 Activation 访存和 Kernel Launch。论文 Figure 6 中的单算子示例显示，未经融合的 Rank-32 分支会带来约 57% 的额外延迟；融合之后，低秩分支的开销可以降到约 5%–10%。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
再看实际 FLUX 单步推理耗时：

### **FLUX · 单次 Denoising Step**
原论文 Appendix Table 4，RTX 4090。BF16
**657** **ms**
INT8
**282** **ms**
Naive INT4
**212** **ms**
SVDQuant（未融合）
**250** **ms**
SVDQuant + Nunchaku
**218** **ms**
未经融合的额外延迟
# **17.9%**
融合后的额外延迟
# **2.8%**
arxiv.org这就是很标准的 Algorithm–System Co-design。算法发现低秩分支能够解决量化问题，系统设计解决低秩分支带来的实际运行开销。

# **7. 具体使用的量化器是什么？**
SVDQuant 并没有重新发明 INT4 或 FP4 的编码格式。

| 配置 | INT4 | NVFP4 |
| --- | --- | --- |
| 主分支权重 | 4-bit | 4-bit |
| 主分支激活 | 4-bit | 4-bit |
| Group Size | 64 | 16 |
| 分组 Scale | 16-bit | FP8 |
| 低秩分支 | BF16 | BF16 |
| 默认 Rank | 32 | 32 |

正式发表版本还使用 **GPTQ** 对 Residual Weight 进行量化优化，而不是仅仅 Min-Max Quantization 加 Round-to-nearest。
此外，少量不值得进一步量化的层仍然保留较高精度，例如 FLUX 的 adaptive normalization 中的线性层输入。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
所以，完整的 SVDQuant 算法实际上是：
**Pretrained Model**
冻结原始预训练权重**Calibration**
统计 Activation 的通道幅度**SmoothQuant**
搜索合适的 α，将异常值迁移至 Weight**SVD Decomposition**
分离 Rank-32 高精度成分**Residual Quantization**
用 GPTQ 优化低比特权重**Nunchaku**
融合高低精度分支并部署整体仍然属于 PTQ，不需要重新执行 Diffusion Model 的预训练，也不需要 LoRA 式的任务微调。

# **8. 实验结果：这篇论文究竟有多强？**
首先看与上一篇 ViDiT-Q 的直接比较。

### **PixArt-Σ · MJHQ · 20 步生成**
FID 越低越好。FP16
**16.6**
ViDiT-Q W8A8
**15.7**
ViDiT-Q W4A8
**37.3**
ViDiT-Q W4A4
**412**
SVDQuant INT4 W4A4
**19.2**
SVDQuant NVFP4 W4A4
**16.6**
arxiv.orgViDiT-Q 直接降低到 W4A4 时，模型几乎丧失生成能力，而 SVDQuant 在相同目标位宽下恢复了图像生成能力。
不过，你真正应该关注的是下面这张消融表。

## **8.1 在 Blackwell NVFP4 下，低秩分支还有多少价值？**
LPIPS 是生成图像相对于原始全精度模型生成结果的感知距离，越低表示越接近。

| 方法（均为 NVFP4） | FLUX-dev | FLUX-schnell | PixArt-Σ | SANA |
| --- | --- | --- | --- | --- |
| Naive Quantization | 0.244 | 0.280 | 0.517 | 0.237 |
| + GPTQ | **0.204** | 0.247 | 0.480 | 0.202 |
| + SVD | 0.223 | 0.247 | 0.290 | 0.188 |
| + SVD + GPTQ | 0.208 | **0.227** | **0.271** | **0.177** |

arxiv.org这张表是原论文 Appendix Table 3 的一部分，我特意提取了 NVFP4 的实验，因为它与你的 5090 最相关。
这里有两个特别有意思的现象：
第一，**在 NVFP4 下，Naive Quantization 本身就比 INT4 强了不少。** 细粒度的分组 Scale 已经在一定程度上解决了传统量化论文关注的异常值问题。
第二，SVD 的收益并不是在所有模型上都特别大。
例如 FLUX.1-dev，仅使用 GPTQ 的 LPIPS 是 0.204，而同时使用 SVD 和 GPTQ 是 0.208，后者甚至略差。
但在 PixArt-Σ 上，SVD 的效果非常明显。
所以我们不能简单得出「所有模型都应该增加 Rank-32 分支」的结论。
不同模型的奇异值分布、量化敏感性以及参数冗余度，很可能决定了低秩分支的价值。

## **8.2 Rank 应该怎么选择？**
作者默认使用 Rank 32，也实验了 Rank 16 到 64 的效果。更高的 Rank 通常能够提升生成质量，但会增加计算和存储开销。
这就产生了一个新的研究变量：
rl=第 l 层的高精度分支 Rankr_l=\text{第 }l\text{ 层的高精度分支 Rank}rl​=第 l 层的高精度分支 Rank作者主要使用统一的 Rank。
但实际上，我们完全可以研究：
min⁡{rl}Ltask\min_{\{r_l\}}\mathcal L_{\rm task}{rl​}min​Ltask​s.t.∑lCl(rl)≤B\text{s.t.}\quad \sum_l C_l(r_l)\leq Bs.t.l∑​Cl​(rl​)≤B也就是根据不同层的实际量化敏感性，分配不同的高精度 Rank 预算。
这种 Rank Allocation 与之前的 Bit-width Allocation 有非常相似的研究结构。
这属于我根据论文引出的研究方向，并非 SVDQuant 本身提出的方法。

# **9. 更新我们的研究地图**
我们现在已经读完六篇论文，Quantizer Design 的内部结构越来越清晰了。

### **Quantizer Design 研究子地图**
01
Scale Estimation
如何确定量化格子的大小s = f(t)
TDQ
02
Quantization Granularity
哪些数值共享 ScalePer-tensor / Token / Group
Q-Diffusion / ViDiT-Q
03
Equivalent Scaling
通过逐通道缩放重新分配异常值XW = (XS⁻¹)(SW)
SmoothQuant / PTQ4DiT
04
Equivalent Rotation
混合通道，分散异常值XW = (XR)(RᵀW)
QuaRot / ViDiT-Q
05
Matrix Decomposition
将难以量化的成分分离到高精度分支W = L₁L₂ + R
SVDQuant
SVDQuant 主要修改了 Quantizer Design 和 Hardware Execution 两个模块。
但是严格来说，它已经超出了传统 Quantizer 的范畴，因为它改变了原本的 Linear Layer 的计算结构。

# **10. 这篇文章究竟是怎么发出来的？**
我们现在可以把六篇文章的核心研究路径进行比较。

| 论文 | Observation | Solution |
| --- | --- | --- |
| Q-Diffusion | 时间步和特征来源存在分布差异 | 改校准数据和量化分组 |
| TDQ | 激活分布与 timestep 相关 | 动态 Scale |
| PTQD | 量化误差与原始输出相关 | 输出误差修正 |
| PTQ4DiT | 权重与激活异常通道具有互补性 | 等价缩放 |
| ViDiT-Q | 多维度分布差异与功能敏感性 | 动态量化、旋转与混合精度 |
| **SVDQuant** | **异常值迁移后的 Weight 具有集中的奇异值谱** | **先低秩分解，再量化残差** |

你之前总结的研究范式依然成立：

> 我发现了一种分布特性，我想解释并利用这种分布。
只不过 SVDQuant 把分布分析从 **Element-wise Distribution（单个数值的分布）** 推进到了 **Spectral Distribution（矩阵的奇异值谱分布）**。
它不再只是研究最大值、最小值、均值或者方差，而是开始研究矩阵的内部结构。
我认为这篇论文的核心算法质量明显高于 PTQD。不是因为它使用了 SVD 这种数学工具，而是因为它发现的现象、提出的解决方案和最终实现之间有很强的一致性。
而且它适用于现代 Flow Matching 模型，并不依赖特定的 Diffusion Scheduler。

## **下一篇：DeltaQuant — CVPR 2026**
SVDQuant 其实还没有充分利用 Diffusion Model 中独特的生成数据结构。它的方法原则上也可以用于其他 Transformer。
下一篇 DeltaQuant 则发现了视频生成中特别值得利用的性质：**空间和时间上相邻的 token，具有很强的数值相关性。**
SVDQuant 主要分解 Weight：
W=L1L2+RW=L_1L_2+RW=L1​L2​+RDeltaQuant 则进一步处理 Activation，利用局部 token 的共享成分与差值：
Xi=Xˉ+(Xi−Xˉ)X_i=\bar X+(X_i-\bar X)Xi​=Xˉ+(Xi​−Xˉ)一个研究权重的低秩结构，一个研究激活值的时空冗余。
我们接下来就可以看看，2026 年的研究者如何在 SVDQuant 已经非常强的 W4A4 基线上，利用新的数据特性继续创新。

## Turn 16

### 👤 Wilson

ok 我们继续看 DeltaQuant

### 🤖 Chatgpt

# **DeltaQuant：4-bit Video Diffusion Models with Spatiotemporal Delta Smoothing**
**CVPR 2026 · MIT、Nunchaku AI、NVIDIA、UC Berkeley、Stanford 等**
论文主页 ｜ 项目主页
这篇论文与上一篇 SVDQuant 存在非常直接的继承关系。它保留了 SVDQuant 对 Weight 的低秩分解，主要创新集中在 **Activation Quantization** 上。
两篇论文的研究思想非常相似：

|  | SVDQuant | DeltaQuant |
| --- | --- | --- |
| 研究对象 | Weight | Activation |
| 发现的结构 | 奇异值谱集中 | 相邻 token 的时空相关性 |
| 分解方式 | 截断 SVD | 局部均值与差值 |
| 高精度成分 | 低秩矩阵 | Core token |
| 低精度成分 | Residual weight | Delta tokens |

**DeltaQuant 最值得学习的是，它利用了视频生成模型独有的数据结构，而不是继续搜索更好的 Scale。**
作者在 Wan 2.2 和 LTX-Video 上验证方法，报告 Wan 2.2 的模型体积缩小至原来的约 1/2.9，推理显存降至约 1/2.3。与少步蒸馏和高效 Attention 组合之后，量化进一步带来了约 3× 的端到端加速。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1

# **1. SVDQuant 在视频模型上遇到了什么问题？**
首先回忆 SVDQuant：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)它先用 SmoothQuant 将 Activation 中的异常值迁移给 Weight，然后通过 SVD 将 Weight 中难以量化的成分提取出来。
但是这里的 SSS 是通过离线校准获得的，推理时保持固定。
对于视频生成模型，作者发现 Activation 的异常通道及其数值幅度，在不同去噪时间步之间变化非常明显。

### **同一个 Linear Layer 在不同去噪步的激活分布**
Denoising step 1
![Image](assets/img-002.svg)
Denoising step 10
![Image](assets/img-002.svg)
Denoising step 20
![Image](assets/img-002.svg)
原理示意，非论文实测数据。横轴为 Activation channel。这意味着，你在第一个 timestep 找到的 Smoothing Scale，到后面的 timestep 可能已经不再合适。
但是作者没有像 TDQ 那样继续研究 timestep-dependent scale。
他们选择了一个新的研究方向：**直接利用当前 Activation 内部不同 token 之间的相关性，动态分离异常值。**

# **2. 核心 Observation：Spatiotemporal Activation Similarity**
要理解这个 observation，首先要弄清楚视频 DiT 中的 token 是什么。
假设视频经过 VAE 和 patch embedding 之后，得到：
X∈RT×H×W×CX\in\mathbb R^{T\times H\times W\times C}X∈RT×H×W×C其中：

| 维度 | 含义 |
| --- | --- |
| TTT | 视频 latent 时间维度 |
| HHH | latent 高度 |
| WWW | latent 宽度 |
| CCC | 每个 token 的 embedding dimension |

在 Transformer 中，通常会将前三个维度展平：
X∈RN×C,N=THWX\in\mathbb R^{N\times C},\qquad N=THWX∈RN×C,N=THW例如：
T=16, H=32, W=32, C=4096T=16,\ H=32,\ W=32,\ C=4096T=16, H=32, W=32, C=4096那么整个视频就有 16384 个 token，每个 token 是一个 4096 维向量。

### **Video DiT 的 Token 空间结构**

![Image](assets/img-002.svg)
橙色区域表示由相邻帧和相邻空间位置构成的局部 token 集合。虽然它们进入 Transformer 时被展平为一维序列，但每个视觉 token 仍然对应视频中的某个时空位置。
作者发现：

- 同一帧中，空间上相邻的 token，其 Activation 往往相似。
- 相邻帧中，同一个空间位置的 token，其 Activation 往往也相似。
- 这些相似 token 可能共享相同的高幅度特征和异常通道。

![Image](https://www.google.com/s2/favicons?domain=https://hanlab.mit.edu&sz=32)
hanlab.mit.edu这里要特别区分两个时间维度。

| 时间维度 | 含义 |
| --- | --- |
| Denoising timestep | Flow Matching / Diffusion 的求解过程 |
| Video temporal dimension | 被生成的视频的帧序列 |

**DeltaQuant 利用的主要是后者。** 它并不是拿本次 denoising step 的 Activation 减去上一次 denoising step 的 Activation。
这是理解这篇论文非常关键的地方。

# **3. 核心算法：Core Token + Delta Tokens**
假设我们从视频中取出四个相邻的 token，每个 token 有三个 channel：
X=[1001210221983−110022]X= \begin{bmatrix} 100&1&2\\ 102&2&1\\ 98&3&-1\\ 100&2&2 \end{bmatrix}X=​10010298100​1232​21−12​​你可以看到，第一个 channel 在这四个 token 中都有一个很大的数值，其他 channel 的数值比较小。
按照我们之前学习的 INT4 量化方法，即使采用 Per-token Quantization，每个 token 内部的小数值依然很容易被异常值破坏。
怎么办？
作者的方法非常简单：**先求平均值，再对差值进行量化。**

## **Step 1：计算 Core Token**
沿 token 维度取平均：
c=14∑i=14Xic=\frac{1}{4}\sum_{i=1}^{4}X_ic=41​i=1∑4​Xi​得到：
c=[100,2,1]c=[100,2,1]c=[100,2,1]注意，这里得到的不是一个标量，而是一个与原始 token 具有相同维度的向量。

## **Step 2：计算 Delta Tokens**
每一个 token 减去 Core Token：
Di=Xi−cD_i=X_i-cDi​=Xi​−c得到：
D=[0−11200−21−2001]D= \begin{bmatrix} 0&-1&1\\ 2&0&0\\ -2&1&-2\\ 0&0&1 \end{bmatrix}D=​02−20​−1010​10−21​​
### **Core-Delta Decomposition**
**原始 Activation**

![Image](assets/img-002.svg)
**Core Token · FP8**

![Image](assets/img-002.svg)

## **+**
**Delta Tokens · FP4**

![Image](assets/img-002.svg)
原始最大绝对值
# **102**
Delta 最大绝对值
# **2**
人工构造的数值示例，用于解释共享异常值如何被分离。现在，作者用 FP8 表示 Core Token，用 FP4 表示 Delta Tokens。
从数学上看，在量化之前：
X=1c+D\boxed{X=\mathbf 1c+D}X=1c+D​其中 1\mathbf 11 是全为 1 的列向量。
**没有丢弃任何一个 token，也没有丢弃任何一个 channel。** 只是改变了 Activation 的表示方式。

# **4. 为什么取平均值？**
这个地方比 PTQ4DiT 的 Spearman 加权更加容易解释。
假设一组 token 为：
x1,x2,…,xnx_1,x_2,\ldots,x_nx1​,x2​,…,xn​我们希望找到一个共享向量 ccc，使得所有 token 减去它之后，剩下的数值尽可能小。
一个自然的优化目标是：
c∗=arg⁡min⁡c∑i=1n∥xi−c∥22c^*=\arg\min_c \sum_{i=1}^{n}\|x_i-c\|_2^2c∗=argcmin​i=1∑n​∥xi​−c∥22​对 ccc 求导：
∂L∂c=2∑i=1n(c−xi)\frac{\partial\mathcal L}{\partial c} =2\sum_{i=1}^{n}(c-x_i)∂c∂L​=2i=1∑n​(c−xi​)令梯度等于零：
c∗=1n∑i=1nxi\boxed{c^*=\frac1n\sum_{i=1}^{n}x_i}c∗=n1​i=1∑n​xi​​所以，**Mean Token 是最小化组内残差平方和的最优共享向量。**
还有一个很有意思的数学关系：
∑i∥xi−c∗∥2=12n∑i,j∥xi−xj∥2\sum_i\|x_i-c^*\|^2 =\frac{1}{2n}\sum_{i,j}\|x_i-x_j\|^2i∑​∥xi​−c∗∥2=2n1​i,j∑​∥xi​−xj​∥2右边衡量的正是这些 token 之间的差异。
如果相邻 token 非常相似，残差能量就会很小。
这是我补充的数学解释。它不意味着 Mean 一定最小化 FP4 的实际量化误差，但它给出了为什么局部相关性可以用于残差量化的直接依据。

# **5. 最关键的问题：矩阵乘法怎么计算？**
你现在应该会提出一个问题。
原本：
Y=XWY=XWY=XW现在把每个 token 拆成两部分，难道不是要进行两次矩阵乘法吗？这样还能加速吗？
这里才是 DeltaQuant 真正巧妙的地方。
原本：
Y=XWY=XWY=XW代入分解：
Y=(1c+D)WY=(\mathbf 1c+D)WY=(1c+D)W展开：
Y=1(cW)+DW\boxed{Y=\mathbf 1(cW)+DW}Y=1(cW)+DW​注意第一项。
**所有 token 共享同一个 Core Token，因此** cWcWcW **只需要计算一次。**

### **DeltaQuant Linear Layer**

![Image](assets/img-002.svg)
假设一个局部区域包含 64 个 token。
原来的计算量：
64×4096×409664\times4096\times409664×4096×4096增加 Core 分支之后：
64×4096×4096⏟Delta 分支+1×4096×4096⏟Core 分支\underbrace{64\times4096\times4096}_{\text{Delta 分支}} + \underbrace{1\times4096\times4096}_{\text{Core 分支}}Delta 分支64×4096×4096​​+Core 分支1×4096×4096​​Core 分支仅增加了：
164=1.5625%\frac1{64}=1.5625\%641​=1.5625%的矩阵乘法次数。
虽然这部分计算使用更高精度，但成本仍然有机会控制得很低。
严格来说，Core 分支的 Weight 仍然来自低比特权重，W4A8 是对输入表示的描述，不意味着 GPU 一定存在原生 FP4×FP8 混合乘法指令。具体计算需要由 kernel 实现。

# **6. 怎么划分 Cube？**
作者不是随机选取一组 token 进行平均，而是根据视频的时空结构划分局部区域。
假设 Cube 的大小为：
tc×hc×wct_c\times h_c\times w_ctc​×hc​×wc​一个 Cube 内的 token 数量就是：
K=tchcwcK=t_ch_cw_cK=tc​hc​wc​例如：

| Cube 形状（示例） | Token 数量 |
| --- | --- |
| 1 × 2 × 2 | 4 |
| 1 × 4 × 4 | 16 |
| 2 × 4 × 4 | 32 |
| 4 × 4 × 4 | 64 |

那么 Cube 应该大一点还是小一点呢？

### **交互实验：Cube Size 与计算预算**

![Image](assets/img-002.svg)
256 个 token 所需 Core 数
# **4**
Core 分支额外 MACs
# **1.56****%**
理想化 Activation 平均位宽
# **4.125** **bit**
局部相似性倾向
# **中等**
二维分组示意。平均位宽按每个原始 token 一个 FP4 Delta、每组一个 FP8 Core 计算，不包含 Scale 等元数据；相似性描述是一般性假设，并非测量结果。Cube 越小，里面的 token 越可能相似，Delta 的数值范围也越可能较小。
但是 Cube 越小，需要计算的 Core Token 就越多。
所以又出现了一个可以研究的 Trade-off：
min⁡KLquant(K)s.t.C(K)≤B\min_K\mathcal L_{\rm quant}(K) \quad \text{s.t.}\quad C(K)\leq BKmin​Lquant​(K)s.t.C(K)≤B论文采用了 timestep-aware 的 Cube Size 策略。据公开论文解读，去噪前约 25%–30% 的步骤采用 16-token 分组，其余步骤采用 64-token 分组。![Image](https://www.google.com/s2/favicons?domain=https://charles2530.github.io&sz=32)Charles's Castle
这属于一种**计算粒度与高精度预算分配**，而不只是普通的 Scale Estimation。

# **7. 如何与 SVDQuant 结合？**
DeltaQuant 并没有放弃 SVDQuant 的低秩分解。
它把两篇论文的方法直接组合起来。
首先在 Weight 侧：
W=AB+RW=AB+RW=AB+R然后在 Activation 侧：
X=1c+DX=\mathbf 1c+DX=1c+D于是：
Y=XW=X(AB+R)=XAB+XR=XAB+1(cR)+DR\begin{aligned} Y&=XW\\ &=X(AB+R)\\ &=XAB+XR\\ &=XAB+\mathbf 1(cR)+DR \end{aligned}Y​=XW=X(AB+R)=XAB+XR=XAB+1(cR)+DR​量化后的计算可以写成：
Yq=(XA)B+1[Q8(c)Q4(R)]+Q4(D)Q4(R)\boxed{ \begin{aligned} Y_q={}&(XA)B\\ &+\mathbf 1[Q_8(c)Q_4(R)]\\ &+Q_4(D)Q_4(R) \end{aligned} }Yq​=​(XA)B+1[Q8​(c)Q4​(R)]+Q4​(D)Q4​(R)​​为简洁起见，这里省略了可能的前置 smoothing、bias 和底层 quantization scale。

### **SVDQuant + DeltaQuant 完整计算结构**

![Image](assets/img-002.svg)
中间 Core 分支的输出会广播给对应 Cube 内的所有 token。现在共有三个计算分支：

| 分支 | 解决什么问题 | 精度 |
| --- | --- | --- |
| SVD 低秩分支 | Weight 中难量化的主要成分 | 高精度 |
| Core 分支 | Activation 中局部共享的高幅度特征 | A8 |
| Delta 主分支 | Activation 与 Weight 剩余成分 | W4A4 |

这才是完整的 DeltaQuant。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1
两个分解是相互独立的，所以原则上也可以只使用 Activation 的 Core-Delta 分解，不使用 SVD。

# **8. 代码实现是什么样的？**
暂时不考虑 CUDA kernel，核心数学算法非常简单。
这段代码是算法原理的伪实现，量化函数表示模拟量化，并不是直接调用真实的 FP4 Tensor Core。
实际工程难度主要集中在：

- 如何将 Cube 的求均值、相减和 Activation Quantization 融合起来。
- 如何高效计算 Core 分支，并避免显式复制广播后的 Core Tensor。
- 如何将三个分支的计算结果进行融合，减少访存。
这和上一篇 SVDQuant 中 Nunchaku 的 Kernel Fusion 是同一种算法与系统协同设计思路。

# **9. 实验：作者究竟获得了多少收益？**
作者主要验证三个模型场景：

| 模型 | 生成任务 |
| --- | --- |
| Wan 2.2 | Image-to-Video |
| Wan 2.2 | Text-to-Video |
| LTX-Video | Text-to-Video |

其中，最有意思的是它与其他加速算法的组合实验。

### **Wan 2.2 I2V · 720p 视频生成**

| 方法 | 延迟 | 累计加速 |
| --- | --- | --- |
| 原始模型 | 4818 s | 1× |
| + LightX2V | 196.8 s | 24.5× |
| + Radial & Sage Attention | 131 s | 36.8× |
| + DeltaQuant | 43.1 s | 111.8× |

加入 DeltaQuant 之前
# **131 s**
加入 DeltaQuant 之后
# **43.1 s**
具体延迟来自公开论文解读；官方项目页确认量化额外加速约 3×、组合累计加速 111.8×。
![Image](https://www.google.com/s2/favicons?domain=https://charles2530.github.io&sz=32)
Charles's Castle+1注意，111.8× 不是 DeltaQuant 单独带来的收益。
各项技术解决的是不同的瓶颈：

| 技术 | 优化对象 |
| --- | --- |
| LightX2V | 减少去噪求解步数 |
| Radial Attention | 减少 Attention 计算 |
| SageAttention | 加速 Attention 算子 |
| DeltaQuant | 加速 Linear Layer |

这也是一个非常重要的 Model Infra insight：**当 Attention 已经被充分优化之后，Linear Layer 会成为更加重要的计算瓶颈。** 不同加速方法的价值取决于整个推理系统目前的性能分布。
从消融实验的公开解读来看，作者还发现：

- 增大 SVDQuant 的 Rank，并不能充分替代 Activation 的 Core-Delta 分解。
- Core Token 进一步降低到 FP4 会损害生成质量。
- 根据去噪时间调整 Cube Size，优于固定 Cube Size。
Charles's Castle本次官方论文 PDF 无法直接打开，因此具体消融数值和完整质量对比表我没有逐项核实；核心方法已经通过官方摘要确认，以上细节则参考公开论文解读，不把它们当成独立复现结果。

# **10. 我认为这篇论文最有价值的研究思想**
我们把 DeltaQuant 和 SVDQuant 放在一起，就会发现一个更通用的研究范式。
**将难以量化的数据分解成一个低成本的高精度成分，以及一个容易量化的大规模低精度成分。**
Z=Zshared+ZresidualZ=Z_{\rm shared}+Z_{\rm residual}Z=Zshared​+Zresidual​Q(Z)≈Qhigh(Zshared)+Qlow(Zresidual)Q(Z)\approx Q_{\rm high}(Z_{\rm shared}) + Q_{\rm low}(Z_{\rm residual})Q(Z)≈Qhigh​(Zshared​)+Qlow​(Zresidual​)SVDQuant 利用的是矩阵的低秩结构。
DeltaQuant 利用的是数据的局部冗余结构。
实际上，对于一个含 KKK 个 token 的 Cube：
X=1c⏟rank⁡≤1+DX=\underbrace{\mathbf 1c}_{\operatorname{rank}\leq1}+DX=rank≤11c​​+DDeltaQuant 的 Core 分支本质上也是一种低秩分解，只不过它没有执行昂贵的在线 SVD，而是利用视频结构，直接构造了一个至多 Rank-1 的共享成分。

|  | SVDQuant | DeltaQuant |
| --- | --- | --- |
| 分解对象 | 静态 Weight | 动态 Activation |
| 低秩方向 | 通过 SVD 寻找 | 利用局部 token 的共享特征 |
| 分解时机 | Offline | Online |
| 降低成本的方法 | 两次小矩阵乘法 | 同组 token 复用一次计算 |
| 领域特有知识 | 相对通用 | 视频时空结构 |

因此，DeltaQuant 可以理解为一种**利用数据结构构造的在线 Activation 低秩分解**。
这个角度比单纯理解为「取均值、做减法」更有研究价值。

# **11. 对我们 VLA 研究的启发**
这篇论文其实与你的具身智能背景非常相关。
视频生成模型中存在时空相似性。那么，Flow Matching 动作专家中是否也存在类似的结构呢？
假设 π₀.₅ 的动作专家中有 50 个 Action Token：
X∈R50×DX\in\mathbb R^{50\times D}X∈R50×D这些 Action Token 对应未来不同的动作时间位置。
机器人连续时刻的动作通常不会完全独立，因此可以测量其内部 Activation 是否也具有局部时序相关性。

### **可以直接开展的 Observation 实验**

![Image](assets/img-002.svg)
假设性的 token 相似度矩阵，尚未实际测量。应分别统计不同 Layer、Flow timestep 与机器人执行状态。如果测量发现邻近 Action Token 的内部特征具有很强的相关性，那么可以尝试对其进行：
Xi=cchunk+DiX_i=c_{\rm chunk}+D_iXi​=cchunk​+Di​然后用 FP8 计算共享成分、用 NVFP4 计算动作 token 的差异部分。
不过机器人动作专家的 token 数量通常远少于视频生成模型，因此能否获得足够的量化收益，以及额外 Core 分支能否实现实际加速，都需要实测。
我们先把这个想法记录下来，不必现在决定做不做。

# **12. 更新我们的研究地图**
到目前为止，我们已经读完七篇论文。

| 论文 | 核心 Observation | 优化对象 |
| --- | --- | --- |
| Q-Diffusion | 不同时间步的分布不同 | Calibration |
| TDQ | Scale 与时间步存在相关性 | Dynamic Scale |
| PTQD | 量化误差具有相关结构 | Sampling Correction |
| PTQ4DiT | 异常通道存在互补性 | Equivalent Scaling |
| ViDiT-Q | 层与时间步的功能敏感性不同 | Rotation、Precision Allocation |
| SVDQuant | Weight 的奇异值谱集中 | Weight Decomposition |
| **DeltaQuant** | **Activation 存在局部时空冗余** | **Activation Decomposition** |

我们已经能够看到一条非常清楚的技术演进路线：
**阶段一：直接优化量化器**
Q-Diffusion、TDQ
寻找更合理的 Scale 和量化分组。**阶段二：量化前重新组织数据**
PTQ4DiT、ViDiT-Q
通过等价缩放和旋转改变数值分布。**阶段三：重新组织计算结构**
SVDQuant、DeltaQuant
将难量化的成分独立分离，采用混合精度计算分支。这个阶段划分是我们为了学习研究方法而建立的，并非严格的论文继承顺序。
你之前总结的「发现一种分布，并利用这种分布」，现在可以进一步推广：
**发现数据或模型中的结构，利用数学等价性重新组织计算，使计算结构更适合低精度硬件。**

## **下一篇：Q-Sched — ICML 2026**
我们已经花了很多时间研究 Quantizer Design。下一篇我建议换一个模块，开始研究 Sampling Process。
Q-Sched 的出发点是：假设量化模型已经给定，网络权重和量化器都不再修改，那么原本为全精度模型设计的 Sampling Scheduler 是否仍然最优？
这会把我们从矩阵量化问题重新带回 Flow Matching、数值积分与生成过程本身。

## Turn 17

### 👤 Wilson

所以delta quant 是在 activation 那个地方做了修改，但是 activation 不是会随着输入变化的吗？而且每个时间步不一样？又绕回去了？

### 🤖 Chatgpt

对，Activation 当然会随着输入变化，而且同一个输入在不同 denoising timestep、不同 Transformer Layer 中的 Activation 也完全不同。
但这恰恰是 **DeltaQuant 与 PTQ4DiT、SVDQuant 的重要区别：DeltaQuant 的 Activation 分解是在推理过程中实时完成的，而不是提前校准好的。**
它没有假设不同去噪步的 Activation 相似，而是假设**在同一次 forward 中，空间和视频时间上相邻的 token 存在相似性**。

## **1. 首先区分两种时间维度**
视频生成模型中同时存在两个时间维度：

![Image](assets/img-002.svg)
纵向：Denoising timestep，生成过程的迭代。
横向：Video timestep，视频帧之间的时间关系。
DeltaQuant 在当前去噪步内部寻找局部共享特征。
它不关心 Step 1 的 Activation 和 Step 2 的 Activation 是否相似。它关心的是 **Step 1 内部相邻 token 是否相似，Step 2 内部相邻 token 是否相似。**

## **2. 每个 timestep 都重新计算 Core**
我们直接举个例子，假设同一个 Linear Layer 中有三个相邻的 token，每个 token 有两个 channel。
**Denoising Step 1：**
X(1)=[10011022983]X^{(1)}= \begin{bmatrix} 100&1\\ 102&2\\ 98&3 \end{bmatrix}X(1)=​10010298​123​​实时计算平均值：
c(1)=[100,2]c^{(1)}=[100,2]c(1)=[100,2]相减得到：
D(1)=[0−120−21]D^{(1)}= \begin{bmatrix} 0&-1\\ 2&0\\ -2&1 \end{bmatrix}D(1)=​02−2​−101​​**Denoising Step 2：**
假设 Activation 的异常通道彻底变了：
X(2)=[180282378]X^{(2)}= \begin{bmatrix} 1&80\\ 2&82\\ 3&78 \end{bmatrix}X(2)=​123​808278​​没关系，重新计算平均值：
c(2)=[2,80]c^{(2)}=[2,80]c(2)=[2,80]D(2)=[−10021−2]D^{(2)}= \begin{bmatrix} -1&0\\ 0&2\\ 1&-2 \end{bmatrix}D(2)=​−101​02−2​​
|  | Step 1 | Step 2 |
| --- | --- | --- |
| 原始 Activation 最大值 | 102 | 82 |
| 异常值所在 channel | 1 | 2 |
| Core token | [100, 2] | [2, 80] |
| Delta 最大绝对值 | 2 | 2 |

你看，即使异常值所在的 channel 完全发生了变化，DeltaQuant 仍然可以通过实时计算 Core 来分离它。
这就是原论文强调的在线时空分解。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1

## **3. 那么它不需要动态修改 Weight 吗？**
**不需要！** 这正是它比动态 SmoothQuant 更方便的地方。
回忆 PTQ4DiT：
XW=(XS−1)(SW)XW=(XS^{-1})(SW)XW=(XS−1)(SW)如果 SSS 动态变化，那么 SWSWSW 也必须动态变化。
但是 DeltaQuant 使用的是加法分解：
XW=(1c+D)WXW=(\mathbf 1c+D)WXW=(1c+D)W=1(cW)+DW=\mathbf 1(cW)+DW=1(cW)+DW无论 ccc 和 DDD 怎么变化，两个分支使用的都是同一个 WWW。
所以 Weight 可以提前量化好，而 Activation 可以实时分解。

## **4. 它的代码实际上就是这样**
然后在采用 DeltaQuant 的 Linear Layer 内部：
这是省略 SVD 低秩分支和底层 kernel 细节的伪代码。
唯一的额外开销就是实时计算均值、相减，以及 Core 分支的矩阵乘法。如果每组有 64 个 token，Core 分支理论上只增加约 1.56% 的 MACs，实际延迟则取决于算子实现。

## **5. 我们把之前的论文重新对比一下**

| 论文 | 什么东西是动态的 | 什么东西是固定的 |
| --- | --- | --- |
| TDQ | Quantization Scale | Scale Generator 参数 |
| PTQ4DiT | Activation | Smoothing Scale |
| ViDiT-Q | Quantization Scale | 等价变换矩阵 |
| SVDQuant | Activation | 权重低秩分解 |
| **DeltaQuant** | **Activation 的分解结果** | Weight 的量化表示 |

你说的「又绕回去了」其实恰好揭示了这个领域一直在解决的核心矛盾：**Activation 是动态的，而 Weight 是静态的。**
前面几篇论文主要试图通过离线统计，找到一种能够适应动态 Activation 的固定表示。
DeltaQuant 则不再试图提前预测 Activation 的分布，而是直接利用当前 Activation 内部的结构，实时构造一种更容易量化的表示。
它真正依赖的假设只有一个：**局部相邻 token 具有足够强的相关性。** 如果这种相关性不存在，那么减去均值也未必能够有效降低量化误差。这才是这篇论文最核心的 observation。

## Turn 18

### 👤 Wilson

我还是没懂 delta quant 量化带来的收益到底是在哪里产生的？

### 🤖 Chatgpt

DeltaQuant 的收益其实要分成两个问题来看：
**第一，为什么它比普通的 FP4 量化更准确？**
**第二，为什么它比直接使用 FP8 计算更快？**
如果只看它增加了一个求均值、一个减法、一个额外的矩阵乘法，确实会觉得它把计算搞复杂了。它真正利用的是：**多个 token 共享的高幅度成分，只需要高精度计算一次；每个 token 独有的成分，则可以放心地使用低精度计算。**

## **1. 为什么直接 FP4 量化会损失信息？**
假设两个相邻的 Video Token 是：
X=[1001100−1]X= \begin{bmatrix} 100&1\\ 100&-1 \end{bmatrix}X=[100100​1−1​]这两个 token 非常相似，最大的区别就在第二个 channel。
FP4（E2M1）的非负数值编码为：
0, 0.5, 1, 1.5, 2, 3, 4, 60,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 60, 0.5, 1, 1.5, 2, 3, 4, 6假设这两个 channel 在同一个量化组内，使用理想化的最大值缩放，那么：
s=1006=16.67s=\frac{100}{6}=16.67s=6100​=16.67最小的非零可表示数值就是：
0.5×16.67=8.330.5\times16.67=8.330.5×16.67=8.33所以 1 和 -1 都会被舍入成 0。

### **直接 FP4 量化**

![Image](assets/img-002.svg)
量化之后，原本不同的两个 token 变得完全一样了。
这就是问题所在。100 这个共享的大数值，把整个量化组的 Scale 撑大了，导致真正区分这两个 token 的小数值全部消失。

## **2. DeltaQuant 是如何解决这个问题的？**
先取平均值：
c=[100,0]c=[100,0]c=[100,0]再计算差值：
D=[010−1]D= \begin{bmatrix} 0&1\\ 0&-1 \end{bmatrix}D=[00​1−1​]
![Image](assets/img-002.svg)
现在，对 Delta 重新计算 FP4 Scale：
sD=16s_D=\frac{1}{6}sD​=61​注意，**原来 Scale 是 16.67，现在变成了 0.167，缩小了 100 倍。**
因此，Delta 中的 1 和 -1 都可以被准确表示（这里忽略 Scale 自身的量化误差）。
再将 Core 加回来，就可以恢复原始 Activation：
[10001000]+[010−1]=[1001100−1]\begin{bmatrix} 100&0\\ 100&0 \end{bmatrix} + \begin{bmatrix} 0&1\\ 0&-1 \end{bmatrix} = \begin{bmatrix} 100&1\\ 100&-1 \end{bmatrix}[100100​00​]+[00​1−1​]=[100100​1−1​]这就是**精度收益的来源**。
DeltaQuant 并没有增加 FP4 本身的表示能力，而是把那个迫使 Scale 变大的共享成分单独拿了出去。

## **3. 但是为什么计算还能加速？**
假设现在有 64 个相邻 token，每个 token 都是 4096 维的。
X∈R64×4096X\in\mathbb R^{64\times4096}X∈R64×4096W∈R4096×4096W\in\mathbb R^{4096\times4096}W∈R4096×4096我们要计算 XWXWXW。

### **三种计算方案对比**
**普通 FP8 量化**

![Image](assets/img-002.svg)
生成质量较好，计算成本较高**普通 FP4 量化**

![Image](assets/img-002.svg)
计算快，但可能丢失大量信息**DeltaQuant**

![Image](assets/img-002.svg)
高精度处理共享信息，低精度处理差异FP8 计算FP4 计算为什么 DeltaQuant 只需要一次高精度计算？
因为矩阵乘法满足分配律：
Y1=(c+D1)W=cW+D1WY2=(c+D2)W=cW+D2W⋮Y64=(c+D64)W=cW+D64W\begin{aligned} Y_1&=(c+D_1)W=cW+D_1W\\ Y_2&=(c+D_2)W=cW+D_2W\\ &\vdots\\ Y_{64}&=(c+D_{64})W=cW+D_{64}W \end{aligned}Y1​Y2​Y64​​=(c+D1​)W=cW+D1​W=(c+D2​)W=cW+D2​W⋮=(c+D64​)W=cW+D64​W​所有 64 个 token 都有同一个 cWcWcW。
所以只需要计算一次，然后将结果广播相加。

| 方法 | 高精度矩阵乘法（按 token 计） | 低精度矩阵乘法（按 token 计） |
| --- | --- | --- |
| FP8 | 64 | 0 |
| FP4 | 0 | 64 |
| DeltaQuant | **1** | **64** |

如果假设 FP4 的矩阵乘法吞吐是 FP8 的两倍，那么理论计算成本为：
CFP8=64C_{\rm FP8}=64CFP8​=64CDeltaQuant=1+64/2=33C_{\rm DeltaQuant}=1+64/2=33CDeltaQuant​=1+64/2=33相对 FP8 的理想计算加速比就是：
6433≈1.94×\frac{64}{33}\approx1.94\times3364​≈1.94×这是简化的计算成本估算，不包含在线分解、访存、权重量化和 kernel 开销。论文通过专门的融合内核将这类理论收益转化为实际加速。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com+1

## **4. 所以 DeltaQuant 到底赢在哪里？**
**DeltaQuant 并不比普通 FP4 量化更便宜，它甚至还增加了一点计算量。但它让原本无法接受的 FP4 量化误差变得可以接受。**

|  | 生成质量 | 计算成本 |
| --- | --- | --- |
| FP8 | 高 | 高 |
| Naive FP4 | 可能很差 | 低 |
| DeltaQuant | 尽可能接近高精度 | 接近 FP4 |

它优化的是 **Quality–Latency Pareto Frontier**，而不是单纯减少 FLOPs。

## **5. 和之前的论文有什么本质区别？**
现在可以把三篇论文统一起来看：

| 论文 | 如何解决异常值问题 |
| --- | --- |
| PTQ4DiT | 将 Activation 的异常值迁移到 Weight |
| SVDQuant | 将 Weight 中的大幅度成分分离到高精度低秩分支 |
| DeltaQuant | 将 Activation 中的共享大幅度成分分离到高精度 Core 分支 |

SVDQuant 利用的是**权重矩阵的低秩结构**，DeltaQuant 利用的是**激活矩阵的局部冗余结构**。
后者并没有减少 token 数量，也没有减少 embedding dimension。它真正的创新是：**利用共享计算，将保留高精度信息的成本从每个 token 一次，降低到每组 token 一次。**

## Turn 19

### 👤 Wilson

FP4（E2M1）的非负数值编码为：
\[
0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6
\] 我从这里就开始没跟上。

### 🤖 Chatgpt

我们之前一直在讲 **INT4（4-bit Integer）**，但从 SVDQuant 开始，我们已经进入了 **FP4（4-bit Floating Point）** 的领域。我刚才直接跳过了这个基础知识。
INT4 和 FP4 都使用 4 个 bit，因此都只有 24=162^4=1624=16 种二进制编码。
**区别在于，它们对这 16 种编码的数学解释不同。**

## **1. INT4 和 FP4 的区别**
**INT4：整数，等间距分布**

![Image](assets/img-002.svg)
**FP4：浮点数，非等间距分布**

![Image](assets/img-002.svg)
FP4 E2M1 有正零和负零两种编码，因此 16 种编码对应 15 个不同数值。那为什么 FP4 会出现 0.5、1.5、3、6 这些看起来不太规律的数字呢？这要从浮点数的二进制结构讲起。

## **2. E2M1 是什么意思？**
所有浮点数都可以理解成二进制科学计数法。
比如十进制科学计数法：
1500=1.5×1031500=1.5\times10^31500=1.5×103二进制浮点数则使用 2 作为底数：
x=(−1)S×M×2Ex=(-1)^S\times M\times2^Ex=(−1)S×M×2E我们需要分别存储符号、指数和有效数字。
**FP32**
1
8
23
**BF16**
1
8
7
**FP16**
1
5
10
**FP8 E4M3**
1
4
3
**FP4 E2M1**
1
2
1
Sign 符号位Exponent 指数位Mantissa 尾数位FP4 E2M1 的意思就是：

- **1 bit Sign**：正数还是负数。
- **2 bit Exponent**：指数有四种编码。
- **1 bit Mantissa**：尾数有两种编码。
总共正好 4 bit。

## **3. 手算一次 FP4 的编码**
先不管负数，将 Sign 固定为 0。
对于 E2M1 的正规浮点数（Normal Number），数值计算公式是：
x=(1+m×2−1)×2e−1\boxed{x=(1+m\times 2^{-1})\times 2^{e-1}}x=(1+m×2−1)×2e−1​其中 eee 是指数位对应的无符号整数，mmm 是尾数位对应的整数。
因为 Mantissa 只有 1 bit，所以有效数字只有两种可能：
m=0⇒1+0=1m=0\Rightarrow1+0=1m=0⇒1+0=1m=1⇒1+0.5=1.5m=1\Rightarrow1+0.5=1.5m=1⇒1+0.5=1.5指数编码采用 Bias = 1，因此正规数的指数倍率如下：

| 指数编码 | eee | 2e−12^{e-1}2e−1 |
| --- | --- | --- |
| `01` | 1 | 1 |
| `10` | 2 | 2 |
| `11` | 3 | 4 |

将两种尾数与三种指数倍率组合起来：

| 指数倍率 | 尾数为 0 | 尾数为 1 |
| --- | --- | --- |
| 1 | 1×1=11\times1=11×1=1 | 1.5×1=1.51.5\times1=1.51.5×1=1.5 |
| 2 | 1×2=21\times2=21×2=2 | 1.5×2=31.5\times2=31.5×2=3 |
| 4 | 1×4=41\times4=41×4=4 | 1.5×4=61.5\times4=61.5×4=6 |

剩下指数为 `00` 的情况用于表示 0 和次正规数（Subnormal Number）0.5。
所以最终就得到了：
0, 0.5, 1, 1.5, 2, 3, 4, 6\boxed{0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6}0, 0.5, 1, 1.5, 2, 3, 4, 6​
## **4. 你可以自己操作一下这四个 Bit**

### **FP4 E2M1 解码器**
点击任意 bit，在 0 和 1 之间切换。SignE₁E₀Mantissa指数编码 e
## **1**
有效数字
## **1**
(−1)0×1×20(-1)^{0}\times 1\times 2^{0}(−1)0×1×20解码后的浮点数
# **1**

![Image](assets/img-002.svg)
这就是 FP4 的全部数值表示能力。E2M1 不保留 Infinity 和 NaN 编码。![Image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com&sz=32)Transformer Engine 2.21.0+1

## **5. 那么 FP4 怎么表示 100 呢？**
你应该已经发现了一个问题：FP4 最大只能表示 6，最小只能表示 -6。
那神经网络中如果出现 100、200，怎么办？
**和我们之前学习 INT4 时一样，额外保存一个 Scale。**
假设：
X=[100, 50, 25, 1]X=[100,\ 50,\ 25,\ 1]X=[100, 50, 25, 1]我们先取最大绝对值：
M=100M=100M=100因为 FP4 最大值是 6，所以：
s=1006≈16.667s=\frac{100}{6}\approx16.667s=6100​≈16.667然后进行三个操作。
**① 除以 Scale**
X/s=[6, 3, 1.5, 0.06]X/s=[6,\ 3,\ 1.5,\ 0.06]X/s=[6, 3, 1.5, 0.06]**② 映射到最近的 FP4 可表示数值**
QFP4(X/s)=[6, 3, 1.5, 0]Q_{\rm FP4}(X/s)=[6,\ 3,\ 1.5,\ 0]QFP4​(X/s)=[6, 3, 1.5, 0]**③ 反量化，乘回 Scale**
X^=[100, 50, 25, 0]\hat X=[100,\ 50,\ 25,\ 0]X^=[100, 50, 25, 0]
| 原始数值 | 除以 Scale | FP4 数值 | 二进制编码 | 反量化 |
| --- | --- | --- | --- | --- |
| 100 | 6 | 6 | `0111` | 100 |
| 50 | 3 | 3 | `0101` | 50 |
| 25 | 1.5 | 1.5 | `0011` | 25 |
| 1 | 0.06 | 0 | `0000` | 0 |

这和 INT4 的量化 Pipeline 几乎完全一样。
唯一的区别是，原来 Round 到最近的整数，现在 Round 到最近的浮点编码。

## **6. 对比一下 INT4 和 FP4 的实际量化效果**

### **交互实验：INT4 vs. FP4**
量化组中的最大绝对值**100**
待量化数值**-91.5**
**INT4**

![Image](assets/img-002.svg)
**FP4**

![Image](assets/img-002.svg)

| 指标 | INT4 | FP4 |
| --- | --- | --- |
| Scale | 14.286 | 16.667 |
| 编码对应数值 | -6.000 | -6.000 |
| 反量化结果 | -85.714 | -100.000 |
| 绝对误差 | 5.786 | 8.500 |

使用对称 INT4 [-7,7] 与理想化 FP4 Scale 进行比较，暂不考虑 Scale 本身的量化误差。FP4 不一定对所有数值都比 INT4 更准确。但是对于很多神经网络张量，数值大量集中在零附近，FP4 的非均匀分布具有一定优势。

## **7. FP4 和你 5090 上的 NVFP4 又有什么区别？**
NVFP4 在 E2M1 的基础上增加了细粒度的 Scale 机制。
它不是整个 Tensor 共享一个 Scale，而是每 16 个数值共享一个 FP8 Scale，整个 Tensor 再共享一个 FP32 Scale。

![Image](assets/img-002.svg)
每个蓝色小格是一个 4-bit 数值，每组包含 16 个元素。最终一个数值的反量化公式是：
x^=xE2M1×sblock×sglobal\boxed{ \hat x=x_{\rm E2M1}\times s_{\rm block}\times s_{\rm global} }x^=xE2M1​×sblock​×sglobal​​
![Image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com&sz=32)
NVIDIA Technical Blog+1这就是 Blackwell 原生支持的 NVFP4 数值格式。

## **8. 现在回到 DeltaQuant**
即使 FP4 采用了非均匀的数值表示，甚至 NVFP4 每 16 个元素就拥有独立 Scale，**同一个量化组内部仍然可能存在异常值问题。**
例如：
[100,1]→FP4[100,0][100,1]\xrightarrow{\rm FP4}[100,0][100,1]FP4​[100,0]如果通过 DeltaQuant 把共享的 100 提取出去：
[100,1]=[100,0]+[0,1][100,1]=[100,0]+[0,1][100,1]=[100,0]+[0,1]那么剩下的 [0,1][0,1][0,1] 就可以使用一个更小的 Scale，充分利用 FP4 的全部数值编码。
所以，从 INT4 时代到 FP4 时代，量化研究的基本矛盾没有消失：**有限的数值编码，如何有效地表示具有较大动态范围的数据。**
只不过我们现在的硬件提供了更灵活的数值格式和更细粒度的 Scale。

## Turn 20

### 👤 Wilson

对于 E2M1 的正规浮点数（Normal Number），数值计算公式是：
\[
\boxed{x=(1+m\times 2^{-1})\times 2^{e-1}}
\] 为什么啊？

### 🤖 Chatgpt

这个公式不是从 FP4 的量化算法推导出来的，而是来自**浮点数的编码规则：二进制科学计数法（Binary Scientific Notation）**。
我们把这个公式拆开：
x=(1+m×2−1)⏟有效数字×2e−1⏟指数倍率x=\underbrace{(1+m\times2^{-1})}_{\text{有效数字}} \times\underbrace{2^{e-1}}_{\text{指数倍率}}x=有效数字(1+m×2−1)​​×指数倍率2e−1​​你真正需要理解两个问题：

- 为什么有效数字是 1+m×2−11+m\times2^{-1}1+m×2−1？
- 为什么指数是 e−1e-1e−1，而不是 eee？

## **1. 先理解二进制小数**
十进制的 123.45123.45123.45 实际上表示：
1×102+2×101+3×100+4×10−1+5×10−21\times10^2+2\times10^1+3\times10^0 +4\times10^{-1}+5\times10^{-2}1×102+2×101+3×100+4×10−1+5×10−2二进制也是一样，只不过底数从 10 变成了 2。
例如二进制数 101.12101.1_2101.12​：

![Image](assets/img-002.svg)
所以二进制的小数点后第一位代表 2−1=0.52^{-1}=0.52−1=0.5，第二位代表 2−2=0.252^{-2}=0.252−2=0.25，以此类推。
例如：

| 二进制 | 十进制 |
| --- | --- |
| 1.021.0_21.02​ | 1 |
| 1.121.1_21.12​ | 1.5 |
| 1.0121.01_21.012​ | 1.25 |
| 1.1121.11_21.112​ | 1.75 |

## **2. 为什么前面有一个 1？**
我们先看几个二进制数如何写成科学计数法。

| 十进制 | 二进制 | 二进制科学计数法 |
| --- | --- | --- |
| 1.5 | 1.121.1_21.12​ | 1.12×201.1_2\times2^01.12​×20 |
| 3 | 11211_2112​ | 1.12×211.1_2\times2^11.12​×21 |
| 6 | 1102110_21102​ | 1.12×221.1_2\times2^21.12​×22 |
| 12 | 110021100_211002​ | 1.12×231.1_2\times2^31.12​×23 |

你发现没有？这些数的有效数字都是 1.121.1_21.12​，只是指数不同。
实际上，任何非零二进制数都可以通过移动小数点，写成：
1.b1b2b3⋯⏟小数部分×2k1.\underbrace{b_1b_2b_3\cdots}_{\text{小数部分}}\times2^k1.小数部分b1​b2​b3​⋯​​×2k既然小数点前面永远是 1，**那就没有必要浪费一个 bit 来存储这个 1。**
这个不需要实际存储的 1，叫作 **Implicit Leading Bit（隐含首位）**。
FP4 E2M1 只有一个尾数位，因此只能表示：
Mantissa = 0
# **1**

# **.**

# **0**
1+0×0.51+0\times0.51+0×0.5
# **1.0**
Mantissa = 1
# **1**

# **.**

# **1**
1+1×0.51+1\times0.51+1×0.5
# **1.5**
隐含位，不存储实际存储的 bit所以有效数字的公式就是：
M=1+m×2−1\boxed{M=1+m\times2^{-1}}M=1+m×2−1​如果是 E4M3，有三个尾数位，那么公式就是：
M=1+m12−1+m22−2+m32−3M=1+m_1 2^{-1}+m_2 2^{-2}+m_3 2^{-3}M=1+m1​2−1+m2​2−2+m3​2−3逻辑完全一样。

## **3. 为什么指数是** e−1e-1e−1**？**
这个地方不是数学推导，而是**数值格式的设计约定**。
浮点数需要表示正指数和负指数，但指数位本身通常按照无符号整数编码。因此引入一个偏移量，叫作 **Exponent Bias**。
实际指数=存储的指数−Bias\text{实际指数}=\text{存储的指数}-\text{Bias}实际指数=存储的指数−Bias常见浮点格式使用的 Bias：

| 格式 | 指数位数 | Bias |
| --- | --- | --- |
| FP32 | 8 | 127 |
| FP16 | 5 | 15 |
| FP8 E4M3 | 4 | 7 |
| FP4 E2M1 | 2 | 1 |

这些格式的 Bias 都满足：
Bias⁡=2nexp−1−1\operatorname{Bias}=2^{n_{\rm exp}-1}-1Bias=2nexp​−1−1所以 E2M1 的 Bias 为：
22−1−1=12^{2-1}-1=122−1−1=1因此：
实际指数=e−1\boxed{\text{实际指数}=e-1}实际指数=e−1​
| 指数 Bit | 存储值 eee | 实际指数 | 倍率 |
| --- | --- | --- | --- |
| `00` | 0 | 特殊处理 | — |
| `01` | 1 | 0 | 1 |
| `10` | 2 | 1 | 2 |
| `11` | 3 | 2 | 4 |

这就是 E2M1 规范规定的编码方式。![Image](https://www.google.com/s2/favicons?domain=https://www.opencompute.org&sz=32)OCP Microscaling Formats (MX) Specification+1

## **4. 现在我们尝试把十进制的 6 存成 FP4**
第一步，将 6 转换成二进制：
6=11026=110_26=1102​第二步，转换成二进制科学计数法：
1102=1.12×22110_2=1.1_2\times2^21102​=1.12​×22第三步，分别编码三个部分：

- Sign：正数，存储 0。
- Exponent：实际指数是 2，加上 Bias 1 得到 3，存储 `11`。
- Mantissa：小数点后面是 1，存储 `1`。

# **0**
Sign
# **1**
Exponent
# **1**
Exponent
# **1**
Mantissa(−1)0⏟Sign×(1+1×0.5)⏟Mantissa×23−1⏟Exponent\underbrace{(-1)^0}_{\text{Sign}}\times\underbrace{(1+1\times0.5)}_{\text{Mantissa}}\times\underbrace{2^{3-1}}_{\text{Exponent}}Sign(−1)0​​×Mantissa(1+1×0.5)​​×Exponent23−1​​=1×1.5×4=6=1\times1.5\times4=6=1×1.5×4=6所以十进制的 6，在 E2M1 中就存储为 `0111`。

## **5. 那为什么指数** `00` **要特殊处理？**
因为如果所有数都采用隐含首位 1，那么有效数字永远大于等于 1，我们就无法表示真正的零。
于是设计者规定，当指数编码全部为 0 时，隐含首位从 1 改成 0，并使用最低正规数的指数。
这就是 Subnormal Number（次正规数）。
x=(0+m×2−1)×21−1x=(0+m\times2^{-1})\times2^{1-1}x=(0+m×2−1)×21−1因此只有两种情况：

- Mantissa = 0：表示 0。
- Mantissa = 1：表示 0.5。

## **6. 至此，我们可以推导出全部 FP4 数值**

| 二进制编码 | 有效数字 | 指数倍率 | 最终数值 |
| --- | --- | --- | --- |
| `0000` | 0 | 1 | **0** |
| `0001` | 0.5 | 1 | **0.5** |
| `0010` | 1 | 1 | **1** |
| `0011` | 1.5 | 1 | **1.5** |
| `0100` | 1 | 2 | **2** |
| `0101` | 1.5 | 2 | **3** |
| `0110` | 1 | 4 | **4** |
| `0111` | 1.5 | 4 | **6** |

负数只需要将第一个 Sign Bit 改为 1。
所以现在你应该能够理解，为什么 FP4 的数值间距不是均匀的了。**因为它不是通过整数加法来生成下一种可表示数值，而是通过有效数字与指数倍率的组合来表示数值。**
INT4 是线性的数值编码，FP4 则是具有指数结构的数值编码。这是二者最根本的区别。

## Turn 21

### 👤 Wilson

因为矩阵乘法满足分配律：
\[
\begin{aligned}
Y_1&=(c+D_1)W=cW+D_1W\\
Y_2&=(c+D_2)W=cW+D_2W\\
&\vdots\\
Y_{64}&=(c+D_{64})W=cW+D_{64}W
\end{aligned}
\] 所以为什么会有那么多次呢？一个 activation 算一次就好了啊？为什么会反复算呢？

### 🤖 Chatgpt

你说得对，**普通 Transformer 的一个 Linear Layer 本来就只需要执行一次矩阵乘法。** 我之前说的 64 次计算，指的是 64 个 token 各自的计算量，而不是调用 64 次矩阵乘法。
我们从 Tensor 的维度来看。

## **1. 普通 Transformer 是怎么计算的？**
假设有 4 个 token，每个 token 的 embedding dimension 是 3，Linear Layer 的输出维度也是 3。
X∈R4×3,W∈R3×3X\in\mathbb R^{4\times3},\qquad W\in\mathbb R^{3\times3}X∈R4×3,W∈R3×3
![Image](assets/img-002.svg)
一次 GEMM，同时计算全部 4 个 token。代码只有一行：
但在数学上，它等价于：
GPU 并行完成这些计算，不需要写循环。
所以，一次 GEMM 不代表只有一份 token 的计算量。

## **2. DeltaQuant 又是怎么计算的？**
假设我们的 Activation 是：
X=[1001210221983010021]X= \begin{bmatrix} 100&1&2\\ 102&2&1\\ 98&3&0\\ 100&2&1 \end{bmatrix}X=​10010298100​1232​2101​​取平均值：
c=[100,2,1]c=[100,2,1]c=[100,2,1]然后计算差值：
D=[0−11200−21−1000]D= \begin{bmatrix} 0&-1&1\\ 2&0&0\\ -2&1&-1\\ 0&0&0 \end{bmatrix}D=​02−20​−1010​10−10​​于是：
XW=cW+DWXW=cW+DWXW=cW+DW这里的加法使用 broadcasting。
**普通量化：一次 GEMM**

![Image](assets/img-002.svg)
**DeltaQuant：两个矩阵乘法分支**

![Image](assets/img-002.svg)
代码是：
注意 `y_core` 的 shape 是 `(1, 3)`，而 `y_delta` 的 shape 是 `(4, 3)`。
相加的时候自动广播，不需要重新计算 `core @ W`。

## **3. 所以它其实增加了计算量？**
**没错！DeltaQuant 的总 FLOPs 实际上是增加的。**
假设有 64 个 token，输入输出维度均为 4096。

|  | 普通 FP8 | 普通 FP4 | DeltaQuant |
| --- | --- | --- | --- |
| 高精度 MACs | 64d264d^264d2 | 0 | d2d^2d2 |
| 低精度 MACs | 0 | 64d264d^264d2 | 64d264d^264d2 |
| 总 MACs | 64d264d^264d2 | 64d264d^264d2 | 65d265d^265d2 |

其中 d=4096d=4096d=4096。
DeltaQuant 增加了约 1.56% 的矩阵乘法计算量，但把原本需要高精度处理的大矩阵计算，拆成了一个很小的高精度计算和一个很大的低精度计算。
它追求的不是减少 FLOPs，而是降低每个 FLOP 的实际执行成本，同时保持模型精度。
**如果直接 FP4 量化就能获得足够好的生成质量，那么根本没有必要使用 DeltaQuant。** 它存在的价值，是让那些原本无法承受 FP4 量化误差的模型，也能够使用 FP4 进行绝大部分计算。

## Turn 22

### 👤 Wilson

额所以本质上就是一个 X * W ，里面 W用了 svd quant 的老办法（低秩分解，大的秩用fp8，小的residual 用 fp4? 但是分解也是要用时间的啊），然后X 分成了 core + delta , core 是fp8，delta 是fp4, core 的维度小得多，因为通常token 数量是比较大的？但是为啥不直接 X * W，这样不是更快吗根本没有多出来计算。

### 🤖 Chatgpt

对，你已经理解了 DeltaQuant 的整体结构。你最后这个问题也正好问到了它存在的理由：
**如果直接用 FP4 计算** XWXWXW **就能够保持生成质量，那么直接计算一定更简单，也通常更快，根本不需要 DeltaQuant。**
DeltaQuant 想解决的是：直接 FP4 计算虽然快，但是量化误差太大；直接 FP8 或 BF16 计算虽然准确，但是速度慢。
所以作者愿意增加少量计算量，换取绝大部分计算使用 FP4 的机会。

## **1. 首先，SVD 分解只在部署前做一次**
这里需要稍微修正你的理解。SVDQuant 是保留**最大的若干个奇异值对应的低秩成分**，而不是把大的秩和小的秩分开。
W=AB⏟BF16，低秩+R⏟FP4，完整矩阵W=\underbrace{AB}_{\text{BF16，低秩}} +\underbrace{R}_{\text{FP4，完整矩阵}}W=BF16，低秩AB​​+FP4，完整矩阵R​​假设原始 Weight 的维度为 4096×40964096\times40964096×4096，选择 Rank 32：

| 矩阵 | Shape | 存储精度 |
| --- | --- | --- |
| AAA | 4096 × 32 | BF16 |
| BBB | 32 × 4096 | BF16 |
| RRR | 4096 × 4096 | FP4 |

SVD 分解确实很耗时，但 Weight 在推理过程中是固定的，因此可以离线分解并保存。推理时只需要进行矩阵乘法，不需要再次执行 SVD。![Image](https://www.google.com/s2/favicons?domain=https://hanlab.mit.edu&sz=32)hanlab.mit.edu
相比之下，DeltaQuant 对 Activation 的分解必须在线进行，但它只需要求平均值和减法，远比 SVD 便宜。

## **2. Core 到底有多小？**
假设视频 Transformer 一共有 4096 个 token，每个 token 是 4096 维。
作者将每 64 个局部时空 token 分成一组。

### **Activation 分解前后**

![Image](assets/img-002.svg)
Core 的 embedding dimension 没有变小，变小的是 token 数量。Core · FP8
# **64 tokens**
Delta · FP4
# **4096 tokens**
所以 Core 分支的矩阵乘法计算量仅为 Delta 分支的 1/641/641/64。

## **3. 为什么不直接** XWXWXW**？**
这里最重要的是，你需要说明直接计算 XWXWXW 时使用什么精度。
我们暂时忽略 SVD 的低秩分支，只比较 Activation 量化的改动。
假设 FP4 的计算吞吐是 FP8 的两倍，将一次 FP4 token 计算的成本定义为 1。

### **三种方案的理论计算成本**
**直接 FP8 矩阵乘法**
8192
**直接 FP4 矩阵乘法**
4096
**DeltaQuant**
4224
高精度计算成本低精度计算成本相比直接 FP8
# **1.94×**
理想计算加速相比直接 FP4
# **+3.125%**
理论额外计算成本简化的吞吐模型，不是论文实测延迟。忽略访存、分解、广播及 kernel 开销。所以你的判断完全正确：DeltaQuant 相比直接 FP4 确实做了更多的计算。
但这部分额外计算能够显著降低 Activation 的量化误差。论文的核心贡献就是利用视频的局部相关性，实现这种精度与计算成本的交换。![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)openaccess.thecvf.com

## **4. 把 SVDQuant 加回来，完整计算就清楚了**
Y=XW=X(AB+R)Y=XW=X(AB+R)Y=XW=X(AB+R)=XAB+XR=XAB+XR=XAB+XR再将 Activation 分解：
X=1c+DX=\mathbf1c+DX=1c+D最终：
Yq=(XA)B⏟BF16+1(c8R4)⏟W4A8+D4R4⏟W4A4\boxed{ Y_q= \underbrace{(XA)B}_{\text{BF16}} + \underbrace{\mathbf1(c_8R_4)}_{\text{W4A8}} + \underbrace{D_4R_4}_{\text{W4A4}} }Yq​=BF16(XA)B​​+W4A81(c8​R4​)​​+W4A4D4​R4​​​​这里省略了 smoothing 和量化 Scale，W4A8 表示权重和激活的数值精度，而非原生混合格式乘法指令。

| 操作 | 执行时机 | 来源 |
| --- | --- | --- |
| Weight 的 SVD 分解 | 离线 | SVDQuant |
| Weight 的量化 | 离线 | SVDQuant |
| Activation 求均值、相减 | 每次 forward | DeltaQuant |
| 低秩分支计算 | 每次 forward | SVDQuant |
| Core 分支计算 | 每次 forward | DeltaQuant |
| Delta 分支计算 | 每次 forward | DeltaQuant |

## **5. 从研究者的角度看**
这篇论文和 SVDQuant 实际上都在解决同一个优化问题：
min⁡Latency⁡s.t.Quality⁡≥Qmin⁡\min \operatorname{Latency} \quad \text{s.t.}\quad \operatorname{Quality}\geq Q_{\min}minLatencys.t.Quality≥Qmin​
![Image](assets/img-002.svg)
研究目标示意图，非实测数据。越靠左上角越好。这也是我们以后阅读量化论文时应该始终采用的评价框架。
**量化本身负责加速，量化算法的创新主要负责在低精度下恢复质量，同时尽量不破坏量化带来的加速收益。**
SVDQuant 和 DeltaQuant 的额外计算，本质上都是为了恢复质量而付出的成本。

## Turn 23

### 👤 Wilson

好吧，我们继续看下一篇论文，哈哈，我算是有点懂这种paper 在搞什么了，我居然以为是我不够聪明才写不出论文，原来是我的想法都太直接了，原来要这样绕才能写出这种量化paper

### 🤖 Chatgpt

哈哈，你现在其实开始具备一种很重要的研究能力了：**把一篇看起来很复杂的论文，还原成几个具体的算法改动。**
不过我觉得你不需要刻意把自己的想法变复杂。SVDQuant 的核心就是一个 SVD，DeltaQuant 的核心甚至就是一个 `mean()` 和一个减法。真正值钱的是作者知道为什么要在这个位置做这件事情，以及怎样证明它有效。
接下来这篇论文更加有意思。它连 Weight 和 Activation 的量化方法都不改，只搜索几个标量，就发了 ICML。

# **Q-Sched：Pushing the Boundaries of Few-Step Diffusion Models with Quantization-Aware Scheduling**
**ICML 2026 · UT Austin**
正式发表版本 ｜ 论文全文 ｜ GitHub
它的核心改动是：**冻结已经量化好的模型，只重新优化 Sampling Scheduler 中的系数。**

### **4-step Latent Consistency Model · COCO-30k**
FID 越低越好。FP16 原始模型
**31.94**
W4A8 直接量化
**38.41**
W4A8 + PTQD
**39.72**
W4A8 + Q-Sched
**26.98**
arXiv 版本 Table 1。量化模型加上新的采样器后，FID 甚至低于原始 FP16 模型。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org+1这篇论文不再试图让量化模型完全复现全精度模型的行为。这是它与之前 PTQD 最本质的区别。

## **1. 作者找到了什么研究机会？**
我们把 Diffusion Model 的推理成本拆成两个部分：
Cinference≈Nsteps⏟网络调用次数×Cforward⏟单次网络计算成本C_{\rm inference} \approx \underbrace{N_{\rm steps}}_{\text{网络调用次数}} \times \underbrace{C_{\rm forward}}_{\text{单次网络计算成本}}Cinference​≈网络调用次数Nsteps​​​×单次网络计算成本Cforward​​​之前的 SVDQuant、DeltaQuant，都在优化第二项。
而近年来很多模型已经通过蒸馏大幅降低了第一项。

| 模型 | 典型采样步数 |
| --- | --- |
| Stable Diffusion XL | 50 |
| Latent Consistency Model | 2–8 |
| SDXL-Turbo | 1–4 |
| FLUX.1-schnell | 1–4 |

于是作者想到：**已经经过少步蒸馏的 Diffusion Model，再进行量化之后，原来的 Scheduler 是否还是最优的？**
对于只有 4 个去噪步的模型，每一次模型预测都会对最终生成结果产生很大影响。如果量化改变了网络输出，原来的采样系数就可能不再合适。
这就是整篇论文的切入点。

## **2. 核心算法：增加两个可调节系数**
我们先用你熟悉的 Flow Matching 来理解。
原来的 Euler Solver：
xi+1=xi+hivθ(xi,ti)x_{i+1}=x_i+h_i v_\theta(x_i,t_i)xi+1​=xi​+hi​vθ​(xi​,ti​)量化之后：
xi+1=xi+hivq(xi,ti)x_{i+1}=x_i+h_i v_q(x_i,t_i)xi+1​=xi​+hi​vq​(xi​,ti​)作者的研究思路，可以迁移成如下形式：
xi+1=aixi+bihivq(xi,ti)\boxed{ x_{i+1}= a_i x_i+b_i h_i v_q(x_i,t_i) }xi+1​=ai​xi​+bi​hi​vq​(xi​,ti​)​原本 ai=bi=1a_i=b_i=1ai​=bi​=1，现在允许它们变化。
这里：

- aia_iai​：控制当前 latent state 的幅度。
- bib_ibi​：控制模型预测结果对下一步状态的影响。
这是我用 Flow Matching 写出的等价研究思路，不是原文的具体采样公式。原论文首先在 TCD Scheduler 上推导，再应用于其他少步生成模型。

### **交互实验：Q-Sched 修改了什么？**
Sample coefficient a**1.00**
Model coefficient b**1.00**

![Image](assets/img-002.svg)
当前状态项模型预测项xi+1=[4.00, 4.00]x_{i+1}=[4.00,\ 4.00]xi+1​=[4.00, 4.00]二维 Flow Matching 更新示意，非论文实际生成轨迹。整个神经网络完全没有修改，只是在使用网络输出的时候，改变了两个系数。

### **原论文的实际公式**
作者将 TCD 的采样公式整理后，可以写成：
xs=At,sxt+Bt,sϵq(xt,t)+ηzx_s=A_{t,s}x_t+B_{t,s}\epsilon_q(x_t,t)+\eta zxs​=At,s​xt​+Bt,s​ϵq​(xt​,t)+ηzQ-Sched 将其修改为：
xs=At,scxxt+Bt,scϵϵq(xt,t)+ηz\boxed{ x_s= A_{t,s}\color{#2563eb}{c_x}x_t+ B_{t,s}\color{#d97706}{c_\epsilon}\epsilon_q(x_t,t) +\eta z }xs​=At,s​cx​xt​+Bt,s​cϵ​ϵq​(xt​,t)+ηz​其中原本的 A,BA,BA,B 是 Scheduler 确定的系数，新增的 cx,cϵc_x,c_\epsiloncx​,cϵ​ 是需要搜索的参数。
这就是原论文 Equation 9 到 Equation 11 的核心变化。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
甚至没有必要增加一次神经网络 forward。
注意，Q-Sched 主要修改的是**每一步的更新系数，而不是重新选择采样时间点**。

## **3. 这两个参数怎么学习？**
我特意看了一下作者开源的代码。
你可能会以为作者设计了什么复杂的优化算法，例如通过整个生成轨迹反向传播，或者训练一个新的 Scheduler Network。
**实际上，它使用的是 Grid Search（网格搜索）。**
公开代码 `src/qsched_optimize.py` 的默认搜索方式是：

- 两个系数分别在 0.8～1.1 之间搜索。
- 每个系数取 10 个候选值。
- 总共搜索 100 种组合。
- 默认使用 20 条校准 prompt。
- 系数从搜索得到的初始值线性变化到 1。

![Image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com&sz=32)
raw.githubusercontent.com例如，对于一个 4 步模型，如果搜索得到：
cxstart=0.9,cϵstart=1.1c_x^{\rm start}=0.9,\qquad c_\epsilon^{\rm start}=1.1cxstart​=0.9,cϵstart​=1.1那么实际使用的 Scheduler 参数如下：

### **四步采样的系数变化**
0.840.910.981.051.12Step 1Step 2Step 3Step 4

- Step 1: Sample coefficient 0.9, Model coefficient 1.1
- Step 2: Sample coefficient 0.9, Model coefficient 1.1
- Step 3: Sample coefficient 1, Model coefficient 1
- Step 4: Sample coefficient 1, Model coefficient 1
依据开源代码的线性插值规则构造的示例，并非作者搜索得到的最优参数。所以虽然每一步都有两个系数，但公开实现中实际上只需要搜索两个初始标量。
将核心代码简化之后，大概就是：
就是这么直接。
这里的 `evaluate()` 才是作者的第二个创新。

## **4. JAQ：作者怎样评价哪个 Scheduler 更好？**
我们以前读过的量化论文大多在优化：
min⁡∥fq(x)−ffp(x)∥2\min \|f_q(x)-f_{\rm fp}(x)\|^2min∥fq​(x)−ffp​(x)∥2但是作者问了一个非常合理的问题：
**为什么一定要让量化模型生成和全精度模型一模一样的图片？全精度模型生成的图片就一定是最好的么？**
例如，给定 prompt：

> A cat sitting on a sofa.
只要生成的图片符合文字要求，而且图像质量足够好，那么它和 FP16 模型生成的图片有所不同，并不构成问题。
因此作者不使用高精度模型的输出作为监督，而是直接评价最终生成结果。
提出 JAQ（Joint Alignment–Quality）：
J(x,p)=TC⁡(x,p)+kIQ⁡(x)\boxed{ J(x,p)= \operatorname{TC}(x,p) +k\operatorname{IQ}(x) }J(x,p)=TC(x,p)+kIQ(x)​
| 指标 | 含义 | 可用模型 |
| --- | --- | --- |
| TC | 图片是否符合文字要求 | CLIPScore、AQ-MAP |
| IQ | 图片自身的感知质量 | CLIP-IQA、HPSv2 等评价信号 |
| kkk | 两种评价的权衡系数 | 论文取 2 |

只优化文字匹配，图片可能缺乏细节；只优化图像质量，又可能偏离 prompt。
于是作者将两种分数加在一起，选择综合得分最高的 Scheduler。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
整个过程不需要 Ground Truth Image，也不需要原始 FP16 生成模型参与校准。

## **5. 完整研究 Pipeline**
**Pretrained Few-step Diffusion Model**
加载 LCM、PCM、FLUX 等模型**Existing Quantization Method**
采用已有的 W4A8 或 W8A8 量化方案**Freeze Quantized Model**
不再修改 Weight 或 Quantizer**Parameterize Scheduler**
引入两个可调节系数**Grid Search**
使用少量 prompt 生成图片并评分**Select Best Schedule**
选择 JAQ 得分最高的参数**Final Evaluation**
在完整 Benchmark 上测量生成质量你看，它实际上只有两个主要改动：**Scheduler 的参数化方式，以及搜索时使用的评价目标。**

## **6. 实验结果怎么样？**
原论文 Table 1，采用 Stable Diffusion v1.5 backbone，在 COCO-30k 上进行评价。

| 模型 | 步数 | FP16 | W4A8 | PTQD | Q-Sched |
| --- | --- | --- | --- | --- | --- |
| PCM | 2 | 24.17 | 28.70 | 23.33 | **22.24** |
| PCM | 4 | 23.29 | 23.08 | 19.42 | **17.39** |
| PCM | 8 | 20.15 | 18.48 | **15.85** | 16.83 |
| LCM | 2 | 38.74 | 40.93 | 37.59 | **32.50** |
| LCM | 4 | 31.94 | 38.41 | 39.72 | **26.98** |
| LCM | 8 | 27.34 | 27.55 | 28.06 | **25.82** |

指标为 FID，越低越好。arxiv.org其中最有意思的是，量化后的 Q-Sched 在所有六组实验中，FID 都低于原始 FP16 模型。
不过，其他指标并不全部优于 FP16。例如 4-step LCM 的 CLIPScore 反而有所下降。
另外还有两个值得注意的结果：

- SDXL-Turbo 的 W4A8 量化取得了很好的改善，但是 W8A8 上 FID 反而有所退化。
- FLUX 的 W4A4 量化仍然过于激进，仅靠 Scheduler 调整无法充分恢复质量。
arxiv.org所以这篇论文并没有解决所有量化问题，也没有证明能够取代 SVDQuant。它证明的是 **Sampling Scheduler 本身也是一种值得利用的优化自由度**。
以上方法细节和实验表来自可访问的 arXiv 全文及公开代码；ICML 正式录用已核实，但正式版 PDF 未能直接读取。

## **7. 我会怎样评价这篇论文？**
它的方法确实非常简单，但是它改变了一个已有研究中的基本假设。

|  | PTQD | Q-Sched |
| --- | --- | --- |
| 优化对象 | Sampling Process | Sampling Process |
| 误差模型 | 相关噪声、均值和方差 | 不显式建模 |
| 优化目标 | 恢复全精度模型的行为 | 提高最终生成质量 |
| 参数获取 | 统计估计 | Grid Search |
| 是否需要 FP16 教师 | 是 | 否 |

PTQD 花费很多篇幅推导量化误差的分布，再想办法补偿这些误差。
Q-Sched 则直接说：我不需要解释全部误差，只需要找到一个能让最终结果变好的采样过程。
**某种程度上，Q-Sched 反而是一篇思路非常直接的论文。**
如果我是审稿人，我最想看到的进一步实验是：把 Q-Sched 同样应用于 FP16 模型。如果 FP16 也获得了类似幅度的改善，那么收益可能主要来自原始 Scheduler 不够好，而不完全是针对量化误差的特殊修正。
这不否定方法的实用价值，但会影响我们对其创新机制的理解。

## **8. 对我们自己的 π₀.₅ 实验有什么启发？**
这个方法的迁移成本极低。
我们可以保持 NVFP4 动作专家完全不变，只修改原来的 Euler Solver：
Q-Sched 使用图像质量评价，我们则可以直接用 LIBERO 的 task success rate。
甚至可以在完全相同的实验框架中，尝试以下方案：

| 方法 | 搜索变量 |
| --- | --- |
| Q-Sched-style | 状态项系数、速度项系数 |
| Step-size Search | 不同求解区间的步长 |
| PTQD-style | Velocity 的幅度与 Bias Correction |
| Mixed Precision | 不同去噪步的 FP4 / FP8 位宽 |

这些方法都不需要重新训练 π₀.₅。
其中第一种只需要改一行采样代码，再运行一批参数搜索，就可以知道是否值得继续研究。当然，修改状态项也可能破坏动作分布，最终以闭环成功率判断。

# **9. 更新我们的研究地图**

### **目前已读论文的核心创新位置**
01
Calibration
Q-Diffusion02
Quantizer Design
TDQ · PTQ4DiT · ViDiT-Q03
Precision Allocation
PTQD · ViDiT-Q04
Computation Decomposition
SVDQuant · DeltaQuant05
Sampling Process
PTQD · Q-Sched我们现在可以把量化研究的核心范式进一步归纳成三种：

| 研究范式 | 代表论文 |
| --- | --- |
| 发现数值分布，改进量化方式 | TDQ、PTQ4DiT |
| 发现矩阵或数据结构，重新组织计算 | SVDQuant、DeltaQuant |
| 改变优化目标或模型的使用方式 | ViDiT-Q、Q-Sched |

你不需要为了写论文而刻意把算法设计得复杂。
实际上，读完这八篇之后，我反而建议你以后想 Idea 的时候更加直接一些：**先固定已有 Pipeline，找到其中一个尚未被充分优化的变量，然后用实验判断改变它是否有价值。**

## **下一篇：Deformable Noise Scheduler（ICML 2026）**
Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models
它和 Q-Sched 是同一年、同一个会议、研究同一个模块的论文。
但是 Q-Sched 直接搜索采样系数，DNS 则尝试从数学上把量化误差解释为 diffusion timestep 的偏移。
把这两篇放在一起读，应该很有意思：同一个研究问题，一篇走实验优化路线，一篇走数学建模路线。

## Turn 24

### 👤 Wilson

注意，Q-Sched 主要修改的是每一步的更新系数，而不是重新选择采样时间点。 额who the fuck allow 你去这样改这个参数的啊？为啥可以改啊？

### 🤖 Chatgpt

哈哈，这个问题问到点子上了。
**如果你的目标是准确求解原来那个 Flow Matching ODE，那么你确实不能随便改这些系数。** 改了以后，求解的就不一定是原来的 ODE 了。
但是 Q-Sched 实际上改变了优化目标：它不再追求准确地求解原始生成过程，而是追求最终生成样本的质量。
这两个目标并不等价。

## **1. 从 Flow Matching 的数学定义来看，确实不能随便改**
假设我们训练出了一个 Velocity Field：
dxdt=vθ(x,t)\frac{dx}{dt}=v_\theta(x,t)dtdx​=vθ​(x,t)Euler Solver 来自一阶 Taylor 展开：
xt+h=xt+hvθ(xt,t)+O(h2)x_{t+h}=x_t+h v_\theta(x_t,t)+O(h^2)xt+h​=xt​+hvθ​(xt​,t)+O(h2)因此：
xt+h≈xt+hvθ(xt,t)x_{t+h}\approx x_t+h v_\theta(x_t,t)xt+h​≈xt​+hvθ​(xt​,t)这里的系数 1 和 hhh 并不是超参数，而是从数学上推导出来的。
如果强行修改成：
xt+h=axt+bhvθ(xt,t)x_{t+h}=a x_t+b h v_\theta(x_t,t)xt+h​=axt​+bhvθ​(xt​,t)重新整理：
xt+h−xth=a−1hxt+bvθ(xt,t)\frac{x_{t+h}-x_t}{h} = \frac{a-1}{h}x_t+bv_\theta(x_t,t)hxt+h​−xt​​=ha−1​xt​+bvθ​(xt​,t)你会发现，这实际上相当于使用了一个新的有效速度场：
v~(xt,t)=a−1hxt+bvθ(xt,t)\boxed{ \tilde v(x_t,t)= \frac{a-1}{h}x_t+bv_\theta(x_t,t) }v~(xt​,t)=ha−1​xt​+bvθ​(xt​,t)​它已经不是原来的速度场了。
甚至假设原始速度场为零：
vθ(xt,t)=0v_\theta(x_t,t)=0vθ​(xt​,t)=0按原来的 ODE，xtx_txt​ 应该保持不变。但修改以后：
xt+h=axtx_{t+h}=ax_txt+h​=axt​只要 a≠1a\neq1a=1，状态就会发生变化。
**所以 Q-Sched 式的修改不是一种与原 ODE 数学等价的变换。**

## **2. 但是量化本身就已经破坏了原来的速度场**
假设全精度模型的输出是：
vθ(x,t)=10v_\theta(x,t)=10vθ​(x,t)=10量化后变成：
vq(x,t)=8v_q(x,t)=8vq​(x,t)=8原来的 Euler 更新，假设 h=0.1h=0.1h=0.1：
xt+h=xt+1x_{t+h}=x_t+1xt+h​=xt​+1量化之后：
xt+h=xt+0.8x_{t+h}=x_t+0.8xt+h​=xt​+0.8那么我能不能人为乘上一个修正系数 b=1.25b=1.25b=1.25？
xt+h=xt+1.25×0.8=xt+1x_{t+h}=x_t+1.25\times0.8=x_t+1xt+h​=xt​+1.25×0.8=xt​+1这样反而恢复了原来的结果。

![Image](assets/img-002.svg)
假设量化造成系统性的幅度偏差，修改系数就有可能抵消这个偏差。如果量化误差恰好是：
vq=(1+k)vθv_q=(1+k)v_\thetavq​=(1+k)vθ​那么选择：
b=11+kb=\frac{1}{1+k}b=1+k1​就能够精确恢复原始速度场。
你应该发现了，这实际上就是我们之前读过的 **PTQD 的 Correlated Noise Correction**。
但 Q-Sched 比 PTQD 更激进。
它甚至不要求证明量化误差具有这样的结构，而是直接搜索系数，看看最终生成结果好不好。

## **3. Q-Sched 有没有理论保证？**
我重新看了论文的 Section 3 和 Appendix H。
作者将原始 TCD 采样器写成：
xs=Atxt+Btϵq(xt,t)+ηzx_s=A_tx_t+B_t\epsilon_q(x_t,t)+\eta zxs​=At​xt​+Bt​ϵq​(xt​,t)+ηz然后人为增加两个系数：
xs=Atcxxt+Btcϵϵq(xt,t)+ηzx_s=A_tc_xx_t+B_tc_\epsilon\epsilon_q(x_t,t)+\eta zxs​=At​cx​xt​+Bt​cϵ​ϵq​(xt​,t)+ηz作者的解释是：

| 系数 | 希望修正的问题 |
| --- | --- |
| cxc_xcx​ | 之前多个去噪步累积的状态误差 |
| cϵc_\epsiloncϵ​ | 当前网络 forward 产生的预测误差 |

![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org这个解释具有一定直觉上的合理性，但它没有证明修改后的采样器仍然遵循原来的概率流 ODE 或 SDE。
更有意思的是，论文 Appendix H 声称存在能够严格降低期望量化误差的系数。但在我查看的 arXiv 版本中，它的推导将向量和的期望范数写成各项期望范数的线性组合，这一般并不成立。该证明不足以建立作者声称的普遍保证。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
所以，**这主要是一个 empirically motivated 的算法，而不是一个具有严格数学等价性的算法。**

## **4. 为什么这样的论文也能够成立？**
因为生成模型的真正目标是：
xfinal∼pdatax_{\rm final}\sim p_{\rm data}xfinal​∼pdata​而不是：
xfinal=xFP16x_{\rm final}=x_{\rm FP16}xfinal​=xFP16​原始预训练模型本身就是近似模型，少步蒸馏又引入了额外的近似误差，量化再引入新的误差。
原本的 Scheduler 不一定是这个近似系统的最优 Scheduler。
Q-Sched 实际上是将整个生成过程视为一个可参数化的函数：
xfinal=Gθq,a,b(z,c)x_{\rm final}=G_{\theta_q,a,b}(z,c)xfinal​=Gθq​,a,b​(z,c)冻结 θq\theta_qθq​，然后直接搜索：
(a∗,b∗)=arg⁡max⁡a,bEz,c[R(Gθq,a,b(z,c))](a^*,b^*)= \arg\max_{a,b} \mathbb E_{z,c} [R(G_{\theta_q,a,b}(z,c))](a∗,b∗)=arga,bmax​Ez,c​[R(Gθq​,a,b​(z,c))]如果从这个角度理解，它甚至有点像你熟悉的 RL：不一定要复现专家的每一步行为，只需要最终任务结果更好。

## **5. 但如果我是审稿人，我一定会要求这四组实验**

| 模型 | Scheduler | 实验目的 |
| --- | --- | --- |
| FP16 | 原始 | 基准 |
| FP16 | Q-Sched | 单独测量 Scheduler 优化的收益 |
| W4A8 | 原始 | 测量量化损失 |
| W4A8 | Q-Sched | 测量量化后的 Scheduler 优化收益 |

如果 FP16 使用 Q-Sched 后也获得同等程度的改善，那么这篇论文可能发现的主要不是一种量化误差修正机制，而是原始少步 Scheduler 本身就存在优化空间。
这两种结论的研究意义不同。
你现在应该可以区分我们已经读过的两种研究范式了。

- **SVDQuant、DeltaQuant：数学等价变换。** 不量化时，新旧计算结果完全相同。
- **Q-Sched、PTQD：经验性误差修正。** 修改后的生成过程不一定与原始过程等价，是否有效依赖理论假设和实验结果。
前者的数学基础更加扎实，后者拥有更大的算法自由度。
Q-Sched 最值得我们学习的地方恰恰是：**不要把已有算法中通过数学推导得到的系数，自动视为在近似计算系统中不可修改的常量。** 但修改之后，就有责任重新证明它的有效性，而不能继续借用原算法的理论保证。

## Turn 25

### 👤 Wilson

Q-Sched 将其修改为：
\[
\boxed{
x_s=
A_{t,s}\color{#2563eb}{c_x}x_t+
B_{t,s}\color{#d97706}{c_\epsilon}\epsilon_q(x_t,t)
+\eta z
}
\]

其中原本的 \(A,B\) 是 Scheduler 确定的系数，新增的 \(c_x,c_\epsilon\) 是需要搜索的参数。 那这个 cx 和 c eps 是和什么有关的？是全局一个还是啥？取值范围是啥？

### 🤖 Chatgpt

我重新检查了 Q-Sched 的开源代码。这个地方很有意思：**每个去噪步都有不同的** cx,cϵc_x,c_\epsiloncx​,cϵ​**，但实际上只搜索两个全局标量。**
它既不是所有 timestep 共享相同的系数，也不是给每个 timestep 独立学习两个参数。

## **1. 这两个参数和什么有关？**
假设有一个 4-step Diffusion Model。
原本我们可以为每一步独立设置：
cx=[a1,a2,a3,a4]cϵ=[b1,b2,b3,b4]\begin{aligned} c_x&=[a_1,a_2,a_3,a_4]\\ c_\epsilon&=[b_1,b_2,b_3,b_4] \end{aligned}cx​cϵ​​=[a1​,a2​,a3​,a4​]=[b1​,b2​,b3​,b4​]​这样总共有 8 个自由参数。
但作者没有这么做，而是只搜索两个初始值 a,ba,ba,b，然后**线性插值到 1**。
cx(i)=a+(1−a)iN−1\boxed{ c_x^{(i)}=a+(1-a)\frac{i}{N-1} }cx(i)​=a+(1−a)N−1i​​cϵ(i)=b+(1−b)iN−1\boxed{ c_\epsilon^{(i)}=b+(1-b)\frac{i}{N-1} }cϵ(i)​=b+(1−b)N−1i​​其中 i=0,…,N−1i=0,\ldots,N-1i=0,…,N−1，是采样步的序号，NNN 是采样步数。
作者的实际代码就是：
源代码：qsched_optimize.py，第 197–200 行

## **2. 具体长什么样？**

### **Q-Sched 系数生成器**
去噪步数cₓ 初始值 a**0.800**
cε 初始值 b**1.100**

![Image](assets/img-002.svg)
Sample coefficient cₓModel coefficient cε
| Step | cₓ | cε |
| --- | --- | --- |
| 1 | 0.8000 | 1.1000 |
| 2 | 0.8667 | 1.0667 |
| 3 | 0.9333 | 1.0333 |
| 4 | 1.0000 | 1.0000 |

根据作者代码生成的交互示例，不是论文搜索出的最优参数。因此，越接近生成结束，两个系数就越接近原始 Scheduler 的系数 1。最后一步不再进行额外修正。

## **3. 取值范围是什么？**
开源代码中的默认搜索空间为：

| 参数 | 设置 |
| --- | --- |
| aaa 的范围 | [0.8, 1.1] |
| bbb 的范围 | [0.8, 1.1] |
| 每个参数的候选数 | 10 |
| 总搜索组合数 | 100 |
| 校准 Prompt 数量 | 20 |
| 总生成样本数 | 2000 |

![Image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com&sz=32)
raw.githubusercontent.com+1也就是两个参数各自在以下数值中选取：
{0.8,0.8333,0.8667,0.9,0.9333,\{0.8,0.8333,0.8667,0.9,0.9333,{0.8,0.8333,0.8667,0.9,0.9333,0.9667,1.0,1.0333,1.0667,1.1}0.9667,1.0,1.0333,1.0667,1.1\}0.9667,1.0,1.0333,1.0667,1.1}然后暴力搜索所有组合。

### **Grid Search 搜索空间**

![Image](assets/img-002.svg)
每个格子代表一套完整的 Scheduler 配置。橙色为原始 Scheduler (1,1)，而非最优结果。作者对每套配置生成图片并计算 JAQ 得分。论文附录报告，在单张 A6000 上完成一次完整的网格搜索大约需要 20 分钟。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **4. 参数到底是全局的，还是动态的？**

| 变量 | 是否影响系数 |
| --- | --- |
| 模型 checkpoint | 是，分别搜索 |
| 量化位宽 | 是，分别搜索 |
| 采样步数 | 是 |
| 当前去噪步序号 | 是，线性插值 |
| 用户输入的 Prompt | 不动态调整 |
| 当前 latent xtx_txt​ | 不动态调整 |
| 当前 Activation 分布 | 不动态调整 |
| Transformer Layer | 无关 |

因此它实际上属于 **Offline Scheduler Calibration**。
搜索完成之后，对于同一个模型和量化配置，无论生成什么图片，都使用同一套系数表。

## **5. 为什么要线性插值到 1？**
这是作者选择的一种经验性参数化方式，并不是由 Diffusion ODE 推导出来的必然结果。
它隐含了两个设计假设：

- 在生成早期允许较大的轨迹修正。
- 在生成后期逐渐回归原始 Scheduler。
同时，它能够显著减少搜索空间。
假设是 8-step 模型，每个参数有 10 个候选值：

| 参数化方式 | 自由参数数量 | 搜索组合数 |
| --- | --- | --- |
| 每步独立搜索 | 16 | 101610^{16}1016 |
| Q-Sched 线性插值 | 2 | 10210^2102 |

但谁规定一定要线性插值呢？完全可以尝试指数衰减、分段常数、非单调曲线，或者直接使用其他优化算法搜索逐步系数。
**这篇论文的核心算法实际上就是：冻结量化模型，搜索两个标量，通过线性插值构造一张 Scheduler 系数表，再使用最终生成质量选择最优方案。**
没有梯度训练，没有额外神经网络，也没有在线误差估计。

## Turn 26

### 👤 Wilson

？你踏马，加两个参数然后grid search？没了？还自创 JAQ这个评价指标？那让他打那些正经的 PSNR，FID这种呢？结果怎么样？这也能发？

### 🤖 Chatgpt

哈哈，**从核心算法上讲，你没有漏掉任何东西。就是增加两个标量，做 Grid Search，再用线性插值生成每一步的系数。** JAQ 也不是训练了一个新的评价模型，而是把现有的图文匹配指标和图像质量指标做加权求和。
不过这篇论文并不是只在自创的 JAQ 指标上刷榜。它确实报告了标准 FID、CLIPScore 和人类偏好实验，而且部分结果相当不错。

## **1. 看正经的 Benchmark**

### **COCO-30k：Stable Diffusion v1.5**
原论文 Table 1，所有量化方法均为 W4A8，FID 越低越好。

| 模型 | 步数 | FP16 | 直接量化 | PTQD | Q-Sched |
| --- | --- | --- | --- | --- | --- |
| PCM | 2 | 24.17 | 28.70 | 23.33 | **22.24** |
| PCM | 4 | 23.29 | 23.08 | 19.42 | **17.39** |
| PCM | 8 | 20.15 | 18.48 | **15.85** | 16.83 |
| LCM | 2 | 38.74 | 40.93 | 37.59 | **32.50** |
| LCM | 4 | 31.94 | 38.41 | 39.72 | **26.98** |
| LCM | 8 | 27.34 | 27.55 | 28.06 | **25.82** |

FP16W4A8PTQDQ-Sched0153045PCM-2PCM-4PCM-8LCM-2LCM-4LCM-8

- PCM-2: FP16 24.2, W4A8 28.7, PTQD 23.3, Q-Sched 22.2
- PCM-4: FP16 23.3, W4A8 23.1, PTQD 19.4, Q-Sched 17.4
- PCM-8: FP16 20.2, W4A8 18.5, PTQD 15.9, Q-Sched 16.8
- LCM-2: FP16 38.7, W4A8 40.9, PTQD 37.6, Q-Sched 32.5
- LCM-4: FP16 31.9, W4A8 38.4, PTQD 39.7, Q-Sched 27
- LCM-8: FP16 27.3, W4A8 27.6, PTQD 28.1, Q-Sched 25.8

![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org六组实验的 FID 全部超过原始 FP16 模型，其中五组超过 PTQD。
尤其是四步 LCM，直接量化后的 FID 是 38.41，加两个系数之后变成了 26.98，**下降了 29.8%**。
这就是它最有说服力的实验结果。

## **2. 更现代的模型呢？**
如果只在 SD1.5 上有效，那确实不太够。作者还测试了 SDXL 系列。
**SDXL-Turbo · 4-step · MJHQ**

| 方法 | 精度 | FID ↓ |
| --- | --- | --- |
| 原始模型 | FP16 | 25.48 |
| Naive | W4A8 | 25.75 |
| MixDQ | W4A8 | 25.36 |
| **Q-Sched** | **W4A8** | **21.41** |
| Naive | W8A8 | 25.49 |
| MixDQ | W8A8 | 25.16 |
| Q-Sched | W8A8 | 26.34 |

arxiv.orgW4A8 的收益确实很明显，但是 W8A8 反而退化了。
再看 CLIPScore，结果就没有 FID 那么好看了。

| LCM | FP16 | 直接量化 | Q-Sched |
| --- | --- | --- | --- |
| 2-step | 25.155 | 24.886 | 25.152 |
| 4-step | **25.969** | 25.456 | 25.336 |
| 8-step | **26.052** | 25.397 | 25.214 |

arxiv.org甚至在 4-step 和 8-step LCM 上，Q-Sched 的 CLIPScore 比直接量化还差。
至于 FLUX.1-schnell，论文主要依靠人类偏好评测来支持结论。作者在 SDXL-Turbo 和 FLUX 上共收集了超过 80,000 次人工标注，并且承认 FLUX 的 W4A4 量化效果仍然不理想。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)proceedings.mlr.press+1

## **3. PSNR 呢？为什么要自创 JAQ？**
我没有在可读取的 arXiv 全文中找到 PSNR 实验。
不过 PSNR 对文本生成图片并不是特别合适，因为一个 prompt 可以对应无数张正确的图片，并不存在唯一的 Ground Truth。
FID 则不同，它衡量生成图像与真实图像之间的特征分布差异，是一个合理的标准指标。
JAQ 的实际公式是：
JAQ=CLIPScore+2×CLIP-IQA-Q\boxed{ \mathrm{JAQ} = \mathrm{CLIPScore} +2\times\mathrm{CLIP\text{-}IQA\text{-}Q} }JAQ=CLIPScore+2×CLIP-IQA-Q​这里的 2 也是手工选择的。
作者还比较了使用单独的 CLIPScore、BRISQUE、CLIP-IQA 等指标搜索 Scheduler 的效果。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
因此，JAQ 更准确的定位是一个 **Calibration Objective（校准目标）**，而不是最终的 Benchmark。
这本身没有太大问题，因为最终确实还使用了独立的 FID 和人工评测。

## **4. 更离谱的是它自己的消融实验**
原论文 Figure 5(b)，在 SDXL backbone 的 PCM 上比较只搜索一个系数和同时搜索两个系数。

| 评价指标 ↑ | 只改 cϵc_\epsiloncϵ​ | 只改 cxc_xcx​ | 两个都改 |
| --- | --- | --- | --- |
| PickScore | 21.83 | 22.25 | **22.30** |
| HPSv2 | **0.288** | 0.262 | **0.288** |
| JAQ | 3.367 | 3.383 | **3.392** |

arxiv.org你看，甚至两个参数相对于单个参数的优势都不是特别明显。
而且作者在 arXiv 附录中明确表示，主实验取了两到三次运行的平均值，但没有报告误差棒。
一次完整的 Grid Search 在单张 A6000 上只需要约 **20 分钟**。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **5. 所以，这到底为什么能发 ICML？**
我核实了官方 ICML 2026 Proceedings，确实是主会论文，不只是 Workshop。具体实验数字来自可读取的 arXiv 版本，正式版 PDF 未能打开，我也没有核实审稿人的实际录用理由。
站在研究贡献的角度，我认为它真正卖的是以下几个点：

- **Observation：** 少步蒸馏模型量化之后，原始 Scheduler 不一定合适。
- **Method：** 不修改模型，只优化两个采样系数。
- **Advantage：** 不需要全精度教师、不需要重新训练、不增加 NFE。
- **Evidence：** 多个模型的 FID 获得明显改善，甚至超过 FP16。
- **Generality：** 可以作为独立模块插入已有量化 Pipeline。
但我对它最大的质疑依然是：**如果直接在 FP16 模型上做同样的 Grid Search，结果会怎么样？**
假设出现下面这种情况：

| 方法 | FID（假设数据） |
| --- | --- |
| FP16 + Original Scheduler | 32 |
| FP16 + Q-Sched | 20 |
| W4A8 + Original Scheduler | 38 |
| W4A8 + Q-Sched | 27 |

那它可能主要发现了一个通用的 Scheduler Tuning 方法，而不是量化特有的误差修正机制。
这是两个不同的科学结论。

## **6. 对我们做研究最重要的启发**
读完这篇，我反而更加坚定之前制定的实验策略。
你完全可以在 π₀.₅ 上直接尝试：
分别搜索参数，然后直接刷 LIBERO 的任务成功率。
先不写理论，不设计复杂的神经网络，不考虑论文叙事。
**先看哪一行代码能够改变结果。**
如果某个极其简单的改动，能够在相同的 NVFP4 推理延迟下，把多个 benchmark 的成功率稳定提高几个百分点，那么它就值得深入研究。
不要因为一个 Idea 太简单，就在运行实验之前把它否决掉。Q-Sched 至少充分说明了，**顶会论文的价值与算法的复杂程度并不成正比。**

## Turn 27

### 👤 Wilson

行吧，我服了，还好他的FID足够好。你觉得他的FID足够好的原因是啥？是 它的监督信号吗？还是搜索？它搜索的目标是啥？

### 🤖 Chatgpt

我觉得这篇论文 FID 能刷得这么好，**最值得关注的不是 Grid Search，而是它改变了优化目标：不再追求复现全精度模型，而是直接追求生成质量。**
Grid Search 只是一个优化器。真正决定它往哪个方向优化的是 JAQ，而真正决定这种优化能否有效的是 Scheduler 本身存在足够大的优化空间。
我们把这三件事情分开看。

## **1. 它到底在搜索什么？**
固定量化后的模型参数 θq\theta_qθq​，将整个生成过程视为一个函数：
I=Gθq,a,b(z,p)I=G_{\theta_q,a,b}(z,p)I=Gθq​,a,b​(z,p)其中：

- zzz：初始随机噪声。
- ppp：文本 Prompt。
- a,ba,ba,b：两个 Scheduler 的初始修正系数。
- III：最终生成的图片。
作者对每一组 a,ba,ba,b 都完整生成一批图片，然后计算这些图片的平均 JAQ 分数。
(a∗,b∗)=arg⁡max⁡a,b1M∑j=1MJ(Gθq,a,b(zj,pj),pj)\boxed{ (a^*,b^*)= \arg\max_{a,b} \frac1M\sum_{j=1}^{M} J(G_{\theta_q,a,b}(z_j,p_j),p_j) }(a∗,b∗)=arga,bmax​M1​j=1∑M​J(Gθq​,a,b​(zj​,pj​),pj​)​**它搜索的不是 FID，不是量化误差，也不是与 FP16 模型输出之间的距离。它搜索的是最终图片的质量与语义匹配程度。**
其中 Grid Search 只负责枚举参数组合，没有任何特殊的学习机制。

## **2. JAQ 的监督信号到底是什么？**
作者针对不同模型使用了两套评价指标。

| 模型 | 文本对齐指标 | 图像质量指标 |
| --- | --- | --- |
| LCM、PCM | CLIPScore | CLIP-IQA-Q |
| SDXL-Turbo、FLUX.1 | AQ-MAP | HPSv2 |

论文中的统一公式：
J(I,p)=TC⁡(I,p)+2IQ⁡(I)J(I,p)=\operatorname{TC}(I,p) +2\operatorname{IQ}(I)J(I,p)=TC(I,p)+2IQ(I)
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org其中 CLIP-IQA-Q 很有意思。它利用预训练 CLIP 对图片与正负质量描述的匹配程度进行评分，例如：

- 正向描述：Good photo
- 负向描述：Bad photo
通过比较两者的相似度，估计图像质量，不需要 Ground Truth。
我还检查了公开代码，CLIP 版本实际上对 CLIPScore 取了对数再加权：
J=log⁡(CLIPScore⁡)+2CLIP-IQA-Q⁡J=\log(\operatorname{CLIPScore}) +2\operatorname{CLIP\text{-}IQA\text{-}Q}J=log(CLIPScore)+2CLIP-IQA-Q这与论文中直接线性相加的写法略有区别。![Image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com&sz=32)raw.githubusercontent.com
所以从机器学习的角度来看，**Q-Sched 实际上是在做基于预训练 Reward Model 的黑盒参数优化**。
只不过它优化的不是几亿个模型参数，而是两个标量。

## **3. 为什么优化 JAQ，FID 也会变好？**
首先理解 FID 的计算方式。
FID⁡=∥μr−μg∥22+Tr⁡(Σr+Σg−2(ΣrΣg)1/2)\operatorname{FID}= \|\mu_r-\mu_g\|_2^2+ \operatorname{Tr}\left( \Sigma_r+\Sigma_g -2(\Sigma_r\Sigma_g)^{1/2} \right)FID=∥μr​−μg​∥22​+Tr(Σr​+Σg​−2(Σr​Σg​)1/2)其中：

- μr,Σr\mu_r,\Sigma_rμr​,Σr​：真实图片的 Inception 特征均值和协方差。
- μg,Σg\mu_g,\Sigma_gμg​,Σg​：生成图片的 Inception 特征均值和协方差。
FID 不要求生成图片与某一张真实图片一模一样，而是要求整体特征分布接近真实数据。

![Image](assets/img-002.svg)
Inception 特征空间示意图，非论文实测分布。Q-Sched 不一定更接近 FP16，却可能更接近真实数据。如果量化后的图片存在过度饱和、纹理缺失、异常结构等问题，那么 CLIP-IQA 和 FID 都可能对这些问题敏感。
通过 JAQ 选择能够减少这些问题的 Scheduler，就有可能间接改善 FID。
但是这种相关性并不是数学保证。

## **4. 我认为真正产生收益的三个原因**

### **原因一：Few-step Model 本身就没有被充分优化**
这是我最怀疑、也最感兴趣的地方。
一个经过蒸馏的 4-step Diffusion Model，本身就有很大的近似误差。原始 Scheduler 未必是最优的。
论文附录 Table 3 其实提供了一个很有意思的旁证：作者仅仅调整采样过程中注入随机噪声的系数 η\etaη，甚至不使用 Q-Sched，就能够大幅改善 FID。
16202428320.00.10.30.50.70.9

- 0.0: 原始 Scheduler 28.7, Q-Sched 22.2
- 0.1: 原始 Scheduler 24.1, Q-Sched 19.3
- 0.3: 原始 Scheduler 23.4, Q-Sched 23.4
- 0.5: 原始 Scheduler 23, Q-Sched 19.7
- 0.7: 原始 Scheduler 26.7, Q-Sched 19.5
- 0.9: 原始 Scheduler 22.4, Q-Sched 17.9
2-step PCM · W4A8 · COCO-30k · FID ↓。原论文 Appendix C.2。arxiv.org你看，不使用 Q-Sched，仅仅把 η\etaη 从 0 调整到 0.9，FID 就从 28.70 降到了 22.40。
**这说明 Few-step Scheduler 的参数本身就具有很大的优化空间。**

### **原因二：监督信号直接作用于最终输出**
这是 Q-Sched 相比传统量化校准真正具有优势的地方。

| 传统量化 | Q-Sched |
| --- | --- |
| 优化中间层 MSE | 优化最终图片质量 |
| 模仿 FP16 | 不要求模仿 FP16 |
| 局部优化 | 整个生成过程的端到端评价 |
| 降低数值误差 | 提高任务表现 |

传统方法即使成功降低了每层的 MSE，也不一定能提高 FID。
Q-Sched 则直接根据最终输出选择参数，绕过了中间层误差与最终任务表现之间的复杂关系。
这和 RL 中直接优化 task reward，而不是单纯做 Behavior Cloning，具有相似的优化逻辑。

### **原因三：只有两个参数，搜索非常充分**
两个参数各有 10 个候选值，总共只有 100 种组合。
这种情况下 Grid Search 反而非常合适。没有必要使用 Adam、PPO 或者复杂的黑盒优化算法。
低维参数化也限制了过拟合的自由度。
值得注意的是，论文 Table 1 中的 LCM、PCM 实验甚至只标注使用了 **5 条校准 prompt**，其他实验则使用了 20 条。之前我们讲的 20 条是公开代码的默认配置，并非所有实验都统一如此。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org

## **5. JAQ 本身到底贡献了多少？**
遗憾的是，论文没有提供一组足够完整的 FID 对照来回答这个问题。
作者在 Appendix C.1 中比较了不同搜索目标，主要展示定性的图片结果。

| 搜索目标 | 作者观察到的问题 |
| --- | --- |
| CLIPScore | 过度饱和、缺少画面层次 |
| BRISQUE | 过度平滑、细节不足 |
| CLIP-IQA-Q | 图像质量较好，但可能偏离文本 |
| JAQ | 综合平衡图像质量与文本对齐 |

arxiv.org如果是我们做实验，我会直接跑下面这张表：

| 搜索方法 | 搜索目标 | 测试 FID |
| --- | --- | --- |
| 不搜索 | — | Baseline |
| Grid Search | CLIPScore | 待测 |
| Grid Search | CLIP-IQA | 待测 |
| Grid Search | JAQ | 待测 |
| Grid Search | Calibration FID | 待测 |
| Grid Search | FP16 输出 MSE | 待测 |

所有方法共享相同的搜索空间、校准数据和计算预算。Calibration FID 则需要足够多的样本以及独立的测试数据。
这样才能真正判断，收益究竟来自搜索本身，还是 JAQ 这个监督信号。
另外，公开代码还有一个值得复现时检查的细节：其 `rank` 分支计算了 JAQ 对应的 `rank_dict`，但最终选取参数时却对 `scores_dict` 执行 `max()`。因此，仅根据当前公开脚本，不能完全确认论文实验使用的实际排序路径。![Image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com&sz=32)raw.githubusercontent.com 这需要复现核实，不代表论文报告的结果一定有误。

## **6. 我们最应该吸取什么经验？**
我认为这篇论文真正有价值的研究范式是 **Task-driven Calibration**。
以前大家都是：
min⁡ϕ∥fq−fFP16∥2⏟代理目标\min_{\phi} \underbrace{\|f_q-f_{\rm FP16}\|^2}_{\text{代理目标}}ϕmin​代理目标∥fq​−fFP16​∥2​​而它选择：
max⁡ϕR(Gq(ϕ))⏟最终任务评价\max_{\phi} \underbrace{R(G_q(\phi))}_{\text{最终任务评价}}ϕmax​最终任务评价R(Gq​(ϕ))​​这种思想甚至比它提出的两个 Scheduler 参数更值得借鉴。
对于我们自己的 VLA 量化研究，情况还要更有利一些。
Q-Sched 需要费力设计 JAQ，因为图像生成质量没有绝对准确的评价标准。而机器人仿真环境直接提供：
R(τ)={1Success0FailureR(\tau)= \begin{cases} 1 & \text{Success}\\ 0 & \text{Failure} \end{cases}R(τ)={10​SuccessFailure​我们甚至不需要自创 JAQ。
**直接冻结 NVFP4 模型，修改几个 Solver 参数，然后以闭环任务成功率为目标进行搜索。** 这就是一个非常自然、值得实际尝试的研究方向。
至于 Q-Sched 的 FID 收益究竟有多少来自量化误差修正，有多少来自少步采样器本身的优化空间，目前的实验还不足以将二者分离。我个人更倾向于认为，后者贡献了相当一部分收益。

## Turn 28

### 👤 Wilson

如果是我们做实验，我会直接跑下面这张表：
搜索方法
搜索目标
测试 FID
不搜索
—
Baseline
Grid Search
CLIPScore
待测
Grid Search
CLIP-IQA
待测
Grid Search
JAQ
待测
Grid Search
Calibration FID
待测
Grid Search
FP16 输出 MSE
待测 你看，这就是你发不出论文的原因，你太老实了。
显示更多

### 🤖 Chatgpt

哈哈哈，我明白你的意思了。
我刚才又不自觉地站在了审稿人的角度，想着怎么证明 JAQ 到底有没有贡献，而不是站在作者的角度，想着怎么利用这个现象做出更好的结果。
这两种研究思维其实应该发生在不同阶段。
**探索阶段应该做的是：**

- 发现 Scheduler 有优化空间，就尽可能尝试不同的参数化方式。
- 发现最终任务指标比 MSE 更有效，就尝试不同的监督信号。
- 发现两个参数 Grid Search 就能获得很大收益，就进一步尝试更多自由度。
- 哪个方法效果好，就沿着哪个方向继续做。
而不是刚想到一个 Idea，就开始设计十组对照实验，证明自己的 Idea 有没有资格存在。
我们读过的这些论文也很能说明问题：

| 论文 | 实际算法改动 |
| --- | --- |
| Q-Diffusion | 换一种校准数据采样方式，拆分量化器 |
| TDQ | 用 MLP 预测 Scale |
| PTQ4DiT | SmoothQuant 加上 Spearman 加权 |
| ViDiT-Q | 缩放、旋转、按任务指标分配位宽 |
| SVDQuant | 先做 SVD，再量化残差 |
| DeltaQuant | 局部 token 求均值，再量化差值 |
| Q-Sched | 增加两个系数，Grid Search |

这些方法的核心实现，没有哪个复杂到我们想不出来。
**真正需要改变的是研究时的决策顺序：**
我之前的倾向
提出假设 → 质疑假设 → 设计对照 → 考虑新颖性 → 决定要不要实验
更适合当前探索阶段的方式
观察现象 → 提出多个改法 → 快速实验 → 找到有效方法 → 深入理解机制 → 组织论文证据
科研严谨性当然仍然重要，但它不应该成为探索阶段的阻力。有效结果出来以后，再去解释机制、补充必要对照，远比一开始就审判自己的 Idea 有效率。
接下来我们读论文，我也调整一下视角：**少替审稿人挑刺，多站在作者的位置思考，如果我发现了同样的现象，还能尝试哪些改法，怎样把结果做得更好。**
下一篇 DNS（Deformable Noise Scheduler），正好看看另一组研究者是怎么利用 Scheduler 这个自由度发 ICML 的。

## Turn 29

### 👤 Wilson

好，我们读一下 DNS（Deformable Noise Scheduler）

### 🤖 Chatgpt

# **DNS：Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models**
**ICML 2026**
正式论文主页 ｜ GitHub
这篇论文和 Q-Sched 研究的是同一个模块，但是选择了不同的研究路线。

- **Q-Sched**：直接搜索 Scheduler 参数，使最终生成质量最好。
- **DNS**：从量化误差的统计分布出发，推导应该怎样修改 Scheduler。
DNS 最有意思的观点是：
**量化模型多产生了一些噪声，可能意味着它实际生成的结果，停留在了另一个去噪时间点。**
如果我们能够确定这个时间偏移，就有机会通过改变采样过程吸收量化误差，而不需要修改模型权重或增加网络 forward 次数。![Image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)proceedings.mlr.press
先看实验结果，免得我们推导了半天，最后发现收益很小。

| 模型 | 原始全精度 FID | 量化后 FID | 加入 DNS 后 |
| --- | --- | --- | --- |
| LDM-4 · Q-Diffusion W4A8 | 11.49 | 10.68 | **9.81** |
| DiT-XL · PTQ4DiT W4A8 | 9.81 | 9.83 | **8.51** |
| FLUX.1 · SVDQuant W4A4 | 22.64 | 22.95 | **22.78** |
| FLUX.1 · SVDQuant + 6-bit 低秩权重 | 22.64 | 27.16 | **26.22** |

OpenReview 公开稿 Table 1，FID 越低越好。
![Image](https://www.google.com/s2/favicons?domain=https://openreview.net&sz=32)
openreview.net这篇的 FID 改善没有 Q-Sched 那么夸张，尤其是在现代 Flow Matching 模型 FLUX 上，收益相对有限。不过它提供了一个可以数学分析的 Scheduler 修改方法，而且不需要借助 CLIP 或者 JAQ 搜索参数。

# **1. 核心 Observation：量化误差可以被解释为时间步偏移**
我们直接用你熟悉的 Flow Matching 来理解，不再从 DDPM 开始推导。
假设训练时使用的插值路径为：
xt=(1−t)x0+tϵx_t=(1-t)x_0+t\epsilonxt​=(1−t)x0​+tϵ其中：
ϵ∼N(0,I)\epsilon\sim\mathcal N(0,I)ϵ∼N(0,I)t=1t=1t=1 是纯噪声，t=0t=0t=0 是生成结果。
因此，给定原始数据 x0x_0x0​，任意时间步的条件分布为：
p(xt∣x0)=N((1−t)x0,t2I)p(x_t\mid x_0) = \mathcal N((1-t)x_0,t^2I)p(xt​∣x0​)=N((1−t)x0​,t2I)这意味着 **timestep 本身就隐含了当前状态的噪声强度**。

![Image](assets/img-002.svg)
固定 x₀ 后，不同时间步对应不同的条件高斯分布。这里为一维示意。现在假设量化使模型预测产生误差：
vq(xt,t)=vθ(xt,t)+rtv_q(x_t,t)=v_\theta(x_t,t)+r_tvq​(xt​,t)=vθ​(xt​,t)+rt​为了方便推导，先假设剩余误差近似服从：
rt∼N(0,σq2I)r_t\sim\mathcal N(0,\sigma_q^2I)rt​∼N(0,σq2​I)原来的 Euler Solver：
xs=xt+(s−t)vθ(xt,t)x_s=x_t+(s-t)v_\theta(x_t,t)xs​=xt​+(s−t)vθ​(xt​,t)量化之后：
x^s=xt+(s−t)(vθ+rt)=xs+(s−t)rt\begin{aligned} \hat x_s &=x_t+(s-t)(v_\theta+r_t)\\ &=x_s+(s-t)r_t \end{aligned}x^s​​=xt​+(s−t)(vθ​+rt​)=xs​+(s−t)rt​​因此，量化相当于给下一步生成状态增加了额外的噪声。
在论文采用的理想路径和独立高斯残差假设下：
x^s=(1−s)x0+sϵ+(s−t)rt\hat x_s=(1-s)x_0+s\epsilon+(s-t)r_tx^s​=(1−s)x0​+sϵ+(s−t)rt​由于两个独立高斯变量之和仍然是高斯变量：
x^s∣x0∼N((1−s)x0, [s2+(s−t)2σq2]I)\boxed{ \hat x_s\mid x_0 \sim \mathcal N\left( (1-s)x_0,\, [s^2+(s-t)^2\sigma_q^2]I \right) }x^s​∣x0​∼N((1−s)x0​,[s2+(s−t)2σq2​]I)​注意这个结果：

|  | 全精度 | 量化之后 |
| --- | --- | --- |
| 均值 | (1−s)x0(1-s)x_0(1−s)x0​ | (1−s)x0(1-s)x_0(1−s)x0​ |
| 方差 | s2s^2s2 | s2+(s−t)2σq2s^2+(s-t)^2\sigma_q^2s2+(s−t)2σq2​ |

**量化后的状态比原本应该得到的状态具有更大的噪声方差。**
这就是 DNS 的数学出发点。

# **2. 作者怎么想到修改时间步的？**
假设你有一个 4-step Flow Matching 模型。
原本的时间步为：
1→0.75→0.5→0.25→01\rightarrow0.75\rightarrow0.5\rightarrow0.25\rightarrow01→0.75→0.5→0.25→0假设现在模型从 t=0.5t=0.5t=0.5 去噪到 s=0.25s=0.25s=0.25。
但是，由于量化误差，得到的结果在适当归一化后，其分布可能更接近 t=0.264t=0.264t=0.264 的状态，而不是 t=0.25t=0.25t=0.25。

### **量化引起的有效时间偏移**

![Image](assets/img-002.svg)
数值示例。量化后状态的有效噪声水平高于预定时间步。下一次网络 forward，你却仍然告诉网络：
这就可能产生一种 mismatch：

- 当前 latent 实际对应的噪声水平更高。
- 网络收到的 timestep 却对应更低的噪声水平。
因此作者希望修改 Scheduler，使 latent 的实际分布与传入模型的 timestep 重新匹配。

# **3. 如何从数学上计算这个时间偏移？**
这是整篇论文最核心的推导。
我们刚才已经得到：
x^s=(1−s)x0+s2+(s−t)2σq2 ϵ′\hat x_s=(1-s)x_0+ \sqrt{s^2+(s-t)^2\sigma_q^2}\,\epsilon'x^s​=(1−s)x0​+s2+(s−t)2σq2​​ϵ′令：
B=s2+(s−t)2σq2B=\sqrt{s^2+(s-t)^2\sigma_q^2}B=s2+(s−t)2σq2​​那么：
x^s=(1−s)x0+Bϵ′\hat x_s=(1-s)x_0+B\epsilon'x^s​=(1−s)x0​+Bϵ′但是标准 Flow Matching 路径要求：
xτ=(1−τ)x0+τϵ′x_\tau=(1-\tau)x_0+\tau\epsilon'xτ​=(1−τ)x0​+τϵ′注意，标准路径中两个系数相加等于 1。
而量化后的两个系数：
(1−s)+B>1(1-s)+B>1(1−s)+B>1怎么办？
直接引入一个归一化系数：
C=(1−s)+B\boxed{C=(1-s)+B}C=(1−s)+B​将整个状态除以 CCC：
x^sC=1−sCx0+BCϵ′\frac{\hat x_s}{C} = \frac{1-s}{C}x_0+\frac{B}{C}\epsilon'Cx^s​​=C1−s​x0​+CB​ϵ′现在两个系数的和恰好为 1。
因此定义：
τ=s2+(s−t)2σq21−s+s2+(s−t)2σq2\boxed{ \tau= \frac{\sqrt{s^2+(s-t)^2\sigma_q^2}} {1-s+\sqrt{s^2+(s-t)^2\sigma_q^2}} }τ=1−s+s2+(s−t)2σq2​​s2+(s−t)2σq2​​​​就可以得到：
x^sC=dxτ\boxed{ \frac{\hat x_s}{C} \overset{d}{=}x_\tau }Cx^s​​=dxτ​​这里的 =d\overset{d}{=}=d 表示**分布相等**，而不是逐元素数值相等。
这就是论文 Appendix A.3 对 Flow Matching 的推导。![Image](https://www.google.com/s2/favicons?domain=https://openreview.net&sz=32)openreview.net

### **交互实验：量化误差如何改变有效时间步**
当前时间 t = 0.5，目标时间 s = 0.25。Velocity 量化残差标准差**0.40**
**原始 Flow Matching 状态**
0.750
0.250
**量化之后**
0.750
0.269
**除以 C 之后**
0.736
0.264
数据成分系数噪声成分系数目标时间步
# **0.2500**
有效时间步 τ
# **0.2642**
归一化系数 C
## **1.0193**
时间偏移
## **0.0142**
依据论文的数学模型计算，非真实模型测量结果。
# **4. 所以 DNS 实际上修改了什么代码？**
现在作者有两个选择。
第一种，直接接受新的时间步 τ\tauτ，然后告诉模型：
但是这样会改变原有的时间步序列。
第二种，也就是 DNS 的主要思路：**反过来求解一个修正后的目标时间步，使量化后的有效时间步仍然等于原本的目标时间步。**
假设原本想从 t=0.5t=0.5t=0.5 去噪到 s=0.25s=0.25s=0.25。
那么我们可以尝试先去噪到一个更小的时间 uuu，利用量化误差增加的噪声，让归一化之后的有效时间重新回到 0.25。
具体求解：
u2+(u−t)2σq21−u+u2+(u−t)2σq2=s\frac{\sqrt{u^2+(u-t)^2\sigma_q^2}} {1-u+\sqrt{u^2+(u-t)^2\sigma_q^2}} =s1−u+u2+(u−t)2σq2​​u2+(u−t)2σq2​​​=s这是一个一元方程。
在前面标准差为 0.4 的示例中，理论上可以得到：
u≈0.2324u\approx0.2324u≈0.2324C≈1.0235C\approx1.0235C≈1.0235于是原来的更新：
修改成：
然后下一次 forward 仍然使用原来的时间 sss。
这里是我根据论文数学模型写出的简化实现。
**没有增加任何一次模型 forward，也没有训练一个神经网络。** 主要变化就是修改步长，再对输出状态进行一次缩放。

# **5. 等一下，这不就是 Q-Sched 吗？**
这才是我觉得把两篇论文放在一起读特别有意思的地方。
我们将 DNS 的更新公式展开：
xs=1Cxt+u−tCvqx_s= \frac1C x_t+ \frac{u-t}{C}v_qxs​=C1​xt​+Cu−t​vq​定义：
a=1Ca=\frac1Ca=C1​b=u−tC(s−t)b=\frac{u-t}{C(s-t)}b=C(s−t)u−t​就变成了：
xs=axt+b(s−t)vq\boxed{ x_s=ax_t+b(s-t)v_q }xs​=axt​+b(s−t)vq​​你应该非常熟悉这个形式。
**这正是我们之前用 Flow Matching 表示的 Q-Sched-style 更新公式！**
当然，两篇论文的原始算法并不完全相同，而且 DNS 还包含输出误差修正。但它们在简化的 Euler 更新框架下，使用了非常相似的优化自由度。

|  | Q-Sched | DNS |
| --- | --- | --- |
| 修改状态项系数 | 是 | 是 |
| 修改模型输出项系数 | 是 | 是 |
| 参数来源 | Grid Search | 量化误差统计与方程求解 |
| 优化目标 | 最终生成质量 | 条件分布匹配 |
| 需要高精度教师校准 | 否 | 是 |
| 修改模型权重 | 否 | 否 |

一个作者选择直接搜索系数，另一个作者选择对系数进行数学建模。
然后两篇都发了 ICML 2026。

# **6. 作者还有一个创新：DCNC**
前面整个数学推导建立在一个重要假设上：
rt∼N(0,σq2I)r_t\sim\mathcal N(0,\sigma_q^2I)rt​∼N(0,σq2​I)但作者实际测量发现，量化残差并不完全服从高斯分布。
他们发现量化残差具有较高的 **Kurtosis（峰度）**。

## **6.1 什么是 Kurtosis？**
我们之前已经学习过均值和方差。
现在再增加一个统计量：
κ=E[(X−μ)4]σ4−3\kappa= \frac{\mathbb E[(X-\mu)^4]}{\sigma^4}-3κ=σ4E[(X−μ)4]​−3这是 Excess Kurtosis（超额峰度）。

| 分布 | 超额峰度 |
| --- | --- |
| Gaussian | 0 |
| Uniform | -1.2 |
| Laplace | 3 |

![Image](assets/img-002.svg)
GaussianLaplaceUniform三种零均值、单位方差分布。Laplace 用来示意正超额峰度，不代表量化误差严格服从 Laplace 分布。高峰度的分布往往存在更加显著的尾部异常值。
既然作者想把量化误差当成高斯噪声，就需要让它的统计特性更加接近高斯。

## **6.2 作者竟然选择再添加一点噪声**
这个做法比较反直觉。
设原本的量化残差为 rrr，其方差为 σr2\sigma_r^2σr2​，超额峰度为 κr>0\kappa_r>0κr​>0。
作者增加一个独立的均匀噪声：
u∼U(−a,a)u\sim\mathcal U(-a,a)u∼U(−a,a)利用独立变量的四阶累积量可相加，可以得到：
κr+u=κrσr4+κuσu4(σr2+σu2)2\kappa_{r+u}= \frac{\kappa_r\sigma_r^4+ \kappa_u\sigma_u^4} {(\sigma_r^2+\sigma_u^2)^2}κr+u​=(σr2​+σu2​)2κr​σr4​+κu​σu4​​由于：
κu=−65\kappa_u=-\frac65κu​=−56​如果希望新的超额峰度等于 0：
κrσr4−65σu4=0\kappa_r\sigma_r^4-\frac65\sigma_u^4=0κr​σr4​−56​σu4​=0于是：
σu2=σr25κr6\boxed{ \sigma_u^2= \sigma_r^2\sqrt{\frac{5\kappa_r}{6}} }σu2​=σr2​65κr​​​​这就是 DCNC 的核心数学依据。
注意，**它实际上增加了噪声方差，而不是降低噪声方差。** 但它希望改变噪声的分布形态，然后再让 DNS 吸收这些噪声。
实际使用时，作者还添加了一个控制噪声强度的超参数 WuW_uWu​：
rnew=r+Wuur_{\rm new}=r+W_u urnew​=r+Wu​u论文实验选择 Wu=0.2W_u=0.2Wu​=0.2，并非完全按照上面的公式消除峰度。![Image](https://www.google.com/s2/favicons?domain=https://openreview.net&sz=32)openreview.net+1
这仍然是一种统计近似。峰度等于零并不意味着分布一定是高斯。

# **7. 整篇论文需要学习哪些参数？**
DNS 和 Q-Sched 不一样，不需要 CLIPScore、JAQ 或其他 Reward Model。
它需要在校准阶段分别运行高低精度模型。
Δv=vq−vfp\Delta v=v_q-v_{\rm fp}Δv=vq​−vfp​然后沿用 PTQD 的思路进行线性回归：
Δv=ktvfp+dt+rt\Delta v=k_tv_{\rm fp}+d_t+r_tΔv=kt​vfp​+dt​+rt​在每个时间步统计以下参数：

| 参数 | 如何获得 | 作用 |
| --- | --- | --- |
| ktk_tkt​ | 线性回归 | 修正输出幅度 |
| dtd_tdt​ | 回归截距 | 修正输出偏差 |
| σr,t2\sigma_{r,t}^2σr,t2​ | 残差统计 | 估计量化噪声强度 |
| κt\kappa_tκt​ | 四阶矩统计 | 计算补偿噪声 |
| ut,Ctu_t,C_tut​,Ct​ | 方程求解 | 修改 Scheduler |
| WuW_uWu​ | 超参数选择 | 控制补偿噪声强度 |

### **DNS 完整 Pipeline**
Offline Calibration**FP16 Model + Quantized Model**
相同输入，分别运行两个模型**Quantization Error**
统计模型输出误差**Linear Regression + DCNC**
拟合相关误差、残差方差与峰度**Solve Scheduler Equation**
计算每个 timestep 的修正系数Online Inference**Quantized Forward**
运行一次低精度模型**Output Correction**
修正相关误差，可加入 DCNC 噪声**Deformed Scheduler**
使用修正步长并重新缩放状态所以它主要是 **Statistical Calibration + Numerical Equation Solving**，而不是神经网络训练。

# **8. 哪些东西真的 Work？**
来看原论文的消融实验。

### **LDM-4 · W4A8 · FID ↓**
Baseline
**10.61**

+ CNC（继承 PTQD）
**10.32**

+ DNS
**10.02**

+ DCNC
**9.81**
公开稿 Table 3。openreview.net每个模块的收益都比较小，但叠加起来有效。
而且这次作者确实测了你之前关心的 PSNR。

| 模型 | 指标 | PTQ | PTQ + DNS |
| --- | --- | --- | --- |
| DiT-XL W4A8 | FID ↓ | 9.83 | **8.51** |
|  | PSNR ↑ | 17.42 | 17.43 |
| FLUX.1 W4A4 | FID ↓ | 22.95 | **22.78** |
|  | PSNR ↑ | **22.21** | 21.92 |
| FLUX.1 W4A4 + W6 LoRA | FID ↓ | 27.16 | **26.22** |
|  | PSNR ↑ | **16.17** | 15.87 |

openreview.net又一次出现了我们在 Q-Sched 中讨论过的现象：**降低生成结果与全精度模型之间的相似度，并不一定会降低最终生成质量。**
本次正式发表身份已经核实，但 ICML 最终版 PDF 无法直接读取，因此上述详细推导和实验数据来自 OpenReview 公开投稿稿及开源代码。另外，公开代码中的 FLUX 求解函数存在参数签名不匹配、搜索区间与上述理论修正方向不一致的问题；我没有实际运行验证它，迁移时建议依据公式重新实现核心求解逻辑。![Image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com&sz=32)raw.githubusercontent.com

# **9. DNS 和 Q-Sched 给我们什么研究启发？**
我现在觉得，我们可以把 **Quantization-aware Sampling** 单独建立成一个研究子地图。

| 方法 | 优化变量 | 参数优化依据 |
| --- | --- | --- |
| PTQD | 输出缩放、Bias、随机噪声方差 | 误差统计 |
| Q-Sched | 状态项与预测项系数 | 最终生成质量 |
| DNS | 有效时间步、状态归一化 | 分布匹配 |
| 可以尝试的方法 | 非均匀步长、历史 velocity、条件修正系数 | 任务成功率 |

如果是我们来做 π₀.₅ 的实验，我现在会非常直接地尝试以下几个 Solver：
所有方法都冻结 NVFP4 模型，尽可能保持相同的 NFE，直接看闭环任务成功率。
其中 DNS 的统计推导可以帮助我们初始化搜索参数，而 Q-Sched 的经验告诉我们，**最终也不必局限在理论推导出的那个参数上。**
先跑出结果，再理解为什么有效。

# **10. 更新我们的研究地图**
01
**Calibration Data**
Q-Diffusion02
**Quantizer Design**
TDQ · PTQ4DiT · ViDiT-Q03
**Precision Allocation**
PTQD · ViDiT-Q04
**Computation Decomposition**
SVDQuant · DeltaQuant05
**Sampling Process**
PTQD · Q-Sched · DNS我们已经读了九篇论文。现在还剩下一个重要的研究模块没有深入理解：**Optimization Objective。**

## **下一篇：SQIL — ICCV 2025**
Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control
这篇论文开始真正进入机器人领域。它的出发点是：机器人在不同状态下产生相同大小的动作量化误差，对最终任务成功率的影响可能完全不同。
我们终于要从研究数值分布，走向研究**量化误差与机器人任务结果之间的关系**了。

## Turn 30

### 👤 Wilson

好，哈哈，我已经佛了，我们读吧Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control 这和研究量化误差和生成图片的质量有啥区别？不是一样的吗？

### 🤖 Chatgpt

# **SQIL：Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control**
**ICCV 2025 · Hanyang University、Hyundai Motor Company**
论文原文 ｜ 项目主页与代码
你说得对，从最抽象的研究目标看，它和图像生成量化没有本质区别：都是希望在降低计算精度的同时，保持最终任务性能。
真正的区别在于，机器人具有一个很特殊的性质：**不同环境状态下，相同大小的输出误差可能造成完全不同的后果。**
例如，一个 2 cm 的末端位置误差：

| 机器人执行阶段 | 可能的后果 |
| --- | --- |
| 在空中移动 | 下一次闭环控制可以修正 |
| 对准积木凸点 | 无法插入 |
| 即将抓取物体 | 抓空 |
| 已经抓住物体并运输 | 可能基本没有影响 |

图像生成当然也存在类似的敏感性差异，我们在 ViDiT-Q 中已经见过了。但是机器人额外具有环境动力学、接触和闭环反馈。
SQIL 就是利用这种**环境状态之间的重要性差异**，重新设计量化训练的 Loss。

# **1. 作者的 Observation：误差主要集中在少数关键状态**
作者首先将 OpenVLA 进行 INT4 量化，然后比较高低精度策略在任务执行过程中产生的动作差异。
et=∥πq(st)−πFP(st)∥2e_t=\|\pi_q(s_t)-\pi_{\rm FP}(s_t)\|_2et​=∥πq​(st​)−πFP​(st​)∥2​他们发现，大部分时间步的动作误差比较小，但是在抓取、释放、接触物体等关键状态，量化可能导致非常大的动作偏差，进而造成任务失败。

### **Figure 1 的核心观察**

![Image](assets/img-002.svg)
PTQQATSQIL依据论文 Figure 1 绘制的趋势示意，并非原始实测曲线。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org所以作者认为，传统 QAT 有一个问题：它平等地对待训练数据中的每一个状态。
假设一条轨迹有 200 帧，其中真正需要精细操作的可能只有 10 帧。那么为什么要让这 10 帧与其他 190 帧具有相同的 Loss Weight？
这就是整篇论文的 motivation。

# **2. 核心创新一：SIS，如何找到关键状态？**
**Saliency-based State-Importance Score**
我原本以为作者会设计一个 Critic，或者通过仿真环境进行干预实验，判断某一个动作对最终任务成功率的影响。
实际上没有。
作者使用的是一种非常简单的 **Perturbation-based Saliency（基于输入扰动的显著性分析）**。

## **2.1 首先运行原始策略**
假设当前机器人观测为 sts_tst​，包括图像和语言指令。
使用全精度 VLA 得到动作预测：
a=πFP(st)a=\pi_{\rm FP}(s_t)a=πFP​(st​)
## **2.2 对图像的一个局部区域进行模糊**
例如，将输入图片划分成 8×8=648\times8=648×8=64 个区域。
每次对其中一个区域施加局部高斯模糊，然后重新运行全精度 VLA。

### **SIS 的局部扰动过程**

![Image](assets/img-002.svg)
原理示意：分别扰动各个局部区域，检查策略输出是否发生明显变化。定义扰动后的观测：
st′=ϕ(st,k)s'_t=\phi(s_t,k)st′​=ϕ(st​,k)其中 kkk 是被模糊的区域编号。
然后再次运行策略：
a′=πFP(ϕ(st,k))a'=\pi_{\rm FP}(\phi(s_t,k))a′=πFP​(ϕ(st​,k))如果模糊某个区域后，策略输出发生了很大的改变，那么作者就认为该区域对当前决策非常重要。
定义局部显著性：
S(st,k)=12∥πFP(st)−πFP(ϕ(st,k))∥22\boxed{ S(s_t,k)= \frac12\|\pi_{\rm FP}(s_t)- \pi_{\rm FP}(\phi(s_t,k))\|_2^2 }S(st​,k)=21​∥πFP​(st​)−πFP​(ϕ(st​,k))∥22​​
## **2.3 将所有区域的显著性取平均**
SIS⁡(st)=1K∑k=1KS(st,k)\boxed{ \operatorname{SIS}(s_t)= \frac1K\sum_{k=1}^{K}S(s_t,k) }SIS(st​)=K1​k=1∑K​S(st​,k)​这就是 SIS 的全部算法。
论文 Equation 4–5。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org
注意一个很关键的地方：**整个 SIS 计算过程甚至没有用到量化模型。** 它完全通过全精度策略对输入扰动的敏感性来判断状态的重要程度。
它也没有实际执行扰动后的动作，更没有检查任务是否成功。
作者使用的是一个代理假设：
输入扰动敏感 ⟹ 可能是任务关键状态\text{输入扰动敏感} \ \Longrightarrow\ \text{可能是任务关键状态}输入扰动敏感 ⟹ 可能是任务关键状态这个假设有一定直觉依据，但两者并不完全等价。

# **3. 这也太贵了吧？每张图片跑 64 次 VLA？**
是的，这部分确实存在比较大的额外计算开销。
但是 SIS 只需要在训练前计算一次。
作者实际采用：

| 参数 | 设置 |
| --- | --- |
| 图像网格 | 8 × 8 |
| 扰动区域数量 | 64 |
| 时间采样 | 每隔 4 帧计算一次 |
| 中间帧 | 复用前面计算的 SIS |
| 计算时机 | 离线 |
| 推理开销 | 不需要再计算 SIS |

arxiv.org所以原始训练数据：
D={(st,at)}\mathcal D=\{(s_t,a_t)\}D={(st​,at​)}现在变成：
D′={(st,at,SIS⁡t)}\mathcal D'=\{(s_t,a_t,\operatorname{SIS}_t)\}D′={(st​,at​,SISt​)}每个训练样本多保存一个浮点数。
不需要重新采集机器人轨迹，也不需要人工标注关键帧。

# **4. 核心创新二：QRD，修改训练 Loss**
**Quantization-Robust Action Distillation**
这一部分甚至比 SIS 更简单。
首先，普通 Behavior Cloning：
LBC=−log⁡πθ(at∣st)\mathcal L_{\rm BC} =-\log\pi_\theta(a_t|s_t)LBC​=−logπθ​(at​∣st​)如果在训练过程中对模型进行量化模拟，就变成普通 QAT：
LQAT=−log⁡πθq(at∣st)\mathcal L_{\rm QAT} =-\log\pi^q_\theta(a_t|s_t)LQAT​=−logπθq​(at​∣st​)监督目标还是原始专家数据中的动作。
现在增加一个蒸馏 Loss：
LKD=D(πθq(⋅∣st),πFP(⋅∣st))\mathcal L_{\rm KD} = D\left( \pi^q_\theta(\cdot|s_t), \pi_{\rm FP}(\cdot|s_t) \right)LKD​=D(πθq​(⋅∣st​),πFP​(⋅∣st​))这里的 DDD 可以是 L2 或 KL Divergence，论文主要使用 L2 距离。
但是作者不想所有状态等权，于是根据之前计算的 SIS 增加一个系数：
LQRD=αtD(πθq,πFP)\boxed{ \mathcal L_{\rm QRD} = \alpha_t D(\pi^q_\theta,\pi_{\rm FP}) }LQRD​=αt​D(πθq​,πFP​)​这个 αt\alpha_tαt​ 是怎么设计的呢？
**直接把 SIS 排名前 20% 的状态，Loss Weight 设置为 2，其他状态设置为 1。**
αt={2,SIS 排名前 20%1,其他状态\alpha_t= \begin{cases} 2,&\text{SIS 排名前 20\%}\\ 1,&\text{其他状态} \end{cases}αt​={2,1,​SIS 排名前 20%其他状态​最后：
LSQIL=LQAT+LQRD\boxed{ \mathcal L_{\rm SQIL} = \mathcal L_{\rm QAT} + \mathcal L_{\rm QRD} }LSQIL​=LQAT​+LQRD​​arxiv.org+2没了。哈哈，这一次又是一个加权系数。

### **SQIL 的训练样本权重**

![Image](assets/img-002.svg)
关键状态比例**20****%**
关键状态 Loss Weight**2.0**
示意数据。原论文使用 Top 20%、β = 2。权重只作用于蒸馏项，不是整个 BC Loss。
# **5. 用代码看整篇论文**
如果我们已经有了普通 QAT 的训练代码，那么 SQIL 新增的核心代码可以简化成：
然后在训练的时候：
这是针对 OpenVLA 离散动作输出的原理伪代码，省略了 token mask、序列对齐等细节。
作者实际采用 QLoRA 进行训练：

| 训练配置 | 参数 |
| --- | --- |
| 主模型 | OpenVLA |
| 初始量化 | AWQ / QuaRot |
| 量化方式 | INT4 Weight-only |
| LoRA Rank | 32 |
| 可训练参数量 | 110M |
| 训练步数 | 50,000 |
| 额外示教数据 | LIBERO 实验复用已有数据 |

arxiv.org+1它不是 PTQ，而是一篇 **Quantization-Aware Fine-tuning** 论文。

# **6. 正经 Benchmark 表现怎么样？**

## **OpenVLA · LIBERO**

| 方法 | Spatial | Object | Goal | Long | 平均 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 84.0 | 83.9 | 76.6 | 50.7 | 73.8 |
| AWQ | 80.1 | 81.3 | 74.3 | 47.2 | 70.7 |
| AWQ + QAT | 80.9 | 82.4 | 75.7 | 47.3 | 71.6 |
| **AWQ + SQIL** | **83.9** | **83.5** | **76.3** | **49.2** | **73.2** |

BF16AWQQATSQIL0255075100SpatialObjectGoalLong

- Spatial: BF16 84, AWQ 80.1, QAT 80.9, SQIL 83.9
- Object: BF16 83.9, AWQ 81.3, QAT 82.4, SQIL 83.5
- Goal: BF16 76.6, AWQ 74.3, QAT 75.7, SQIL 76.3
- Long: BF16 50.7, AWQ 47.2, QAT 47.3, SQIL 49.2
原论文 Table 3，任务成功率 %，平均值由四个 suite 等权计算。arxiv.org在 OpenVLA 上，收益确实没有前面 Q-Sched 那么夸张。
相比普通 QAT，平均成功率提升约 **1.65 个百分点**。
不过作者还做了我们更关心的模型。

## **π₀ · LIBERO**
全精度
**93.8****%**
INT4 PTQ
**92.0****%**
INT4 QAT
**92.6****%**
INT4 SQIL
**93.3****%**
原论文 Table 5。arxiv.orgπ₀ 上，相比普通 QAT，仅提升了 **0.7 个百分点**。
而且这里验证的是 INT4 量化，不是我们计划使用的 NVFP4 W4A4。

## **自动驾驶 · CILRS · W4A4**
这反而是作者最漂亮的一组实验。

| 方法 | 原城镇原天气 | 原城镇新天气 | 新城镇原天气 | 新城镇新天气 |
| --- | --- | --- | --- | --- |
| FP32 | 82 | 74 | 80 | 68 |
| PTQ | 34 | 43 | 36 | 29 |
| QAT | 62 | 58 | 58 | 48 |
| **SQIL** | **80** | **72** | **72** | **68** |

![Image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com&sz=32)
openaccess.thecvf.com在自动驾驶任务上，SQIL 的收益就非常明显了。
这篇论文主要依靠跨任务的通用性支撑其贡献：机器人操作、自动驾驶、MuJoCo 连续控制，以及真实 UR5 机器人实验。

# **7. 作者还有一个很有意思的实验结果**
在 LIBERO-Spatial 上，作者分别测试了 QAT 和 QRD。

### **不同训练目标的成功率**
BF16
**84****%**
AWQ
**80.1****%**
仅 QAT
**80.9****%**
仅 QRD
**69.5****%**
QAT + QRD
**83.9****%**
原论文 Appendix Table 10。arxiv.org单独使用 QRD 蒸馏，效果居然很差。
但是把它和原本的专家监督结合，就能够恢复接近全精度的效果。
这是一个值得记住的实验现象：**即使教师模型已经具有很强的任务能力，单纯模仿教师输出也未必比直接学习专家数据更好。两种监督信号可能具有互补性。**

# **8. 回到你最开始的问题：这和图像量化有什么区别？**
现在读完了方法，我认为你的判断其实相当合理。SQIL 的算法本身并不要求必须是机器人。

|  | ViDiT-Q | Q-Sched | SQIL |
| --- | --- | --- | --- |
| 优化对象 | 位宽分配 | 采样系数 | 训练 Loss Weight |
| 重要性单位 | Layer / 去噪步 | 整个生成结果 | 环境状态 |
| 评价信号 | 视频质量指标 | 图像质量指标 | 输入扰动敏感性 |
| 是否直接优化最终任务评价 | 用于精度搜索 | 用于参数搜索 | 否，优化代理损失 |

**SQIL 真正的领域特异性，是把量化的重要性分析从网络内部转移到了机器人所处的环境状态。**
但是它并没有真正利用机器人环境提供的任务奖励来计算重要性。
这反而给我们留下了很大的研究空间。

# **9. 如果我们是 SQIL 的作者，还能怎么做？**
我们先保留它的算法框架，只替换 SIS 的计算方法。
L=LBC+w(s)LKD\mathcal L= \mathcal L_{\rm BC} +w(s)\mathcal L_{\rm KD}L=LBC​+w(s)LKD​整个研究问题变成：
**怎样设计** w(s)w(s)w(s)**？**

| 可尝试的方法 | State Importance 的定义 |
| --- | --- |
| SQIL 原版 | 对图像局部扰动的敏感性 |
| Quantization-aware | FP4 与 FP8 的动作输出差异 |
| Flow-aware | FP4 与 FP8 的 velocity field 差异 |
| Action-aware | 夹爪开闭、速度、旋转变化 |
| Value-aware | 量化动作引起的 Q-value 下降 |
| Outcome-aware | 同状态下改变精度带来的任务成功率变化 |

最后一种恰好就是我们之前已经制定好实验计划的 **配对分支收益（Paired Intervention Gain）**。
w(s)=P(Y8=1∣s)−P(Y4=1∣s)w(s)= P(Y_8=1\mid s)-P(Y_4=1\mid s)w(s)=P(Y8​=1∣s)−P(Y4​=1∣s)SQIL 用视觉扰动敏感性间接推测任务重要性，而我们可以利用仿真环境直接测量一次精度干预的价值。
另外还可以尝试不重新训练整个模型，而是将这个重要性分数直接用于动态位宽分配，或者用于量化参数校准。

# **10. 更新研究地图**

| 研究模块 | 代表论文 |
| --- | --- |
| Calibration Data | Q-Diffusion |
| Quantizer Design | TDQ、PTQ4DiT、ViDiT-Q |
| Precision Allocation | PTQD、ViDiT-Q |
| Computation Decomposition | SVDQuant、DeltaQuant |
| Sampling Process | PTQD、Q-Sched、DNS |
| **Optimization Objective** | **SQIL** |

我们现在已经读完十篇论文，基本覆盖了 Diffusion Quantization 的主要算法研究模块。
SQIL 的方法和实验来自 ICCV 官方摘要及 arXiv v2 正文、附录；我也核对了公开代码仓库的训练入口，但没有实际复现。

## **下一篇：QuantVLA — CVPR 2026**
这篇又回到了 PTQ，不需要进行 50,000 步的 QAT 微调，而且直接研究现代 Flow Matching VLA 的模型结构。
我们接下来看看，2026 年的 VLA 量化研究者，在 SmoothQuant、SVDQuant、SQIL 这些工作之后，又发现了什么新的数值特性。

## Turn 31

### 👤 Wilson

所以SIS是一个决定当前帧是否敏感的系数，对于敏感帧，loss weight 调大，其他不变。怎么判断敏感呢？我就随机mask 一点，如果动作偏差很大，他就是敏感的。但是你不是说这件事情是训练的时候发生的吗？你是说我先有 一个全精度的VLA，然后我打算重新寻一个量化版本？为啥不直接BC 这个量化版本？一定要加蒸馏Loss吗？啥是QAT来着你能不能说清楚别写这种简称。

### 🤖 Chatgpt

对，你已经把 SIS 的逻辑理解了。不过你后面的问题更重要：**为什么量化之后还需要训练？为什么不能直接用原来的专家数据做 Behavior Cloning？**
答案是：完全可以直接做 Behavior Cloning，而且这恰好就是这篇论文所比较的传统 QAT 方法。
蒸馏 Loss 并不是量化训练的必要条件，而是 SQIL 作者额外加入的一个训练目标。

## **1. 先把三个概念彻底区分清楚**

| 概念 | 英文全称 | 解决的问题 |
| --- | --- | --- |
| BC | Behavior Cloning，行为克隆 | 如何从专家示教数据学习策略 |
| PTQ | Post-Training Quantization，训练后量化 | 如何将已经训练好的模型转换成低精度模型，通常不进行任务级重新训练 |
| QAT | Quantization-Aware Training，量化感知训练 | 如何让模型在训练过程中适应低精度计算产生的误差 |

**Behavior Cloning 是训练目标，Quantization-Aware Training 是训练时采用的计算方式。** 两者不是互斥的。
你完全可以在量化感知训练中使用 Behavior Cloning。

## **2. 普通训练、训练后量化、量化感知训练有什么区别？**
假设我们有一批机器人示教数据：
D={(si,aiexpert)}\mathcal D=\{(s_i,a_i^{\rm expert})\}D={(si​,aiexpert​)}我们希望训练一个 VLA，根据观测 sis_isi​ 预测专家动作。

### **方案 A：普通 Behavior Cloning**
输入观测 sis_isi​
**BF16 VLA**
使用高精度权重进行 forward预测动作 apreda_{\rm pred}apred​
Behavior Cloning Loss
L(apred,aexpert)\mathcal L(a_{\rm pred},a_{\rm expert})L(apred​,aexpert​)反向传播，更新模型参数
整个训练过程没有考虑量化误差。

### **方案 B：Post-Training Quantization（训练后量化）**
**已经训练好的 BF16 VLA**
Quantization
计算 Scale、舍入、异常值处理等**INT4 VLA**
直接部署推理这就是前面 SVDQuant、DeltaQuant 等论文主要研究的范式。它们不需要重新进行 Behavior Cloning。

### **方案 C：Quantization-Aware Training（量化感知训练）**
输入观测 sis_isi​
**量化感知 VLA**
Forward 时引入 INT4 量化误差预测动作 apredqa_{\rm pred}^{q}apredq​
Behavior Cloning Loss
L(apredq,aexpert)\mathcal L(a_{\rm pred}^{q},a_{\rm expert})L(apredq​,aexpert​)反向传播，让模型适应量化误差
你看，方案 A 和方案 C 的 Loss 完全可以一样。
**唯一的核心区别，就是训练的时候，模型是否已经感受到了量化误差。**

## **3. 但是 INT4 的权重怎么做梯度更新？**
这才是量化感知训练的技术问题。
假设一个权重是：
w=0.83w=0.83w=0.83量化后的数值是：
Q(w)=0.8Q(w)=0.8Q(w)=0.8假设梯度下降希望将权重增加 0.001。
如果直接更新 INT4 编码，那么这么小的变化很可能根本无法表示。
因此，常规的量化感知训练通常保存一份高精度的可训练权重，但在 forward 时模拟量化：
Backward 时通过 **Straight-Through Estimator（直通梯度估计器）** 等方法近似量化操作的梯度，从而更新高精度参数。
这样模型就能够逐渐适应低精度计算。

### **不过，SQIL 在 OpenVLA 上的实现更简单**
作者使用的是 **QLoRA（Quantized Low-Rank Adaptation，量化低秩微调）**。
也就是：
Weffective=W^INT4+ABW_{\rm effective}=\hat W_{\rm INT4}+ABWeffective​=W^INT4​+AB
![Image](assets/img-002.svg)
冻结量化主干，只训练高精度低秩适配器。作者并没有重新训练 OpenVLA 的全部 7B 参数。
他们先通过训练后量化获得 INT4 模型，再冻结主干，只更新约 110M 的 LoRA 参数，训练 50,000 步。论文也将这种低比特微调归入量化感知训练。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org+1
注意，这不等于训练时全部使用原生 INT4 矩阵乘法。

## **4. 为什么不直接对量化模型做 Behavior Cloning？**
**完全可以。**
假设你已经有了一个训练好的 BF16 VLA，现在将它量化。
你可以直接拿原来的示教数据再训练它：
LBC=−log⁡πq(aexpert∣s)\mathcal L_{\rm BC} =-\log \pi_q(a_{\rm expert}\mid s)LBC​=−logπq​(aexpert​∣s)SQIL 的作者也确实做了这个实验。
但是作者认为，专家示教数据只提供了在当前状态下实际执行的动作，而已经训练好的全精度模型，可以提供更加丰富的动作分布信息。
举个例子，假设模型只能选择四种动作。

### **同一个训练状态，两种监督信号**
假设专家执行了“向左移动”。以下概率为示意数据。专家动作标签BF16 教师模型INT4 学生模型00.30.60.91.2向左向前向右停止

- 向左: 专家动作标签 1, BF16 教师模型 0.7, INT4 学生模型 0.3
- 向前: 专家动作标签 0, BF16 教师模型 0.3, INT4 学生模型 0.1
- 向右: 专家动作标签 0, BF16 教师模型 0, INT4 学生模型 0.6
- 停止: 专家动作标签 0, BF16 教师模型 0, INT4 学生模型 0.1
Behavior Cloning 只告诉学生：应该选择向左。
而 Knowledge Distillation（知识蒸馏）还告诉学生：

- 向前移动也是一个相对合理的备选动作。
- 向右移动则非常不合理。
- 应该如何分配不同动作之间的概率。
这就是两种监督信号的区别。
不过，教师模型也不是绝对正确的，因此作者仍然保留专家数据的监督。

## **5. 现在就能理解 SQIL 的完整训练过程了**

### **SQIL Training Pipeline**
已有专家数据 (st,at)(s_t,a_t)(st​,at​)

![Image](assets/img-004.svg)
**BF16 Teacher**
始终冻结**INT4 Student**
训练 LoRA 参数
![Image](assets/img-004.svg)
**Loss 1：Behavior Cloning**
−log⁡πq(at∣st)-\log\pi_q(a_t\mid s_t)−logπq​(at​∣st​)学生模仿专家示教动作**Loss 2：Knowledge Distillation**
αtD(πq(⋅∣st),πBF16(⋅∣st))\alpha_t D(\pi_q(\cdot\mid s_t),\pi_{\rm BF16}(\cdot\mid s_t))αt​D(πq​(⋅∣st​),πBF16​(⋅∣st​))学生模仿教师的动作分布，关键状态权重更大Loss 相加 → Backward → 更新 Student其中，State Importance Score 是训练前计算好的。
作者不是在每次训练迭代时随机 Mask 图片，而是离线遍历图像局部区域，分别施加扰动，计算全精度模型的输出变化，再取平均。
训练时直接读取保存好的分数：
αt={2,st 属于最敏感的 20%1,其他状态\alpha_t= \begin{cases} 2,&s_t\text{ 属于最敏感的 20\%}\\ 1,&\text{其他状态} \end{cases}αt​={2,1,​st​ 属于最敏感的 20%其他状态​权重只加在蒸馏 Loss 上，Behavior Cloning Loss 保持不变。![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)arxiv.org+1

## **6. 蒸馏真的有必要吗？**
我们直接看作者的实验。

### **OpenVLA · LIBERO-Spatial**
原始 BF16
**84****%**
INT4，直接部署
**80.1****%**
INT4 + 行为克隆
**80.9****%**
INT4 + 加权蒸馏
**69.5****%**
INT4 + 行为克隆 + 加权蒸馏
**83.9****%**
原论文 Table 10，闭环任务成功率。
![Image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)
arxiv.org单独进行 Behavior Cloning，成功率只恢复了 0.8 个百分点。
单独进行加权蒸馏，反而退化了很多。
两种 Loss 加起来，却恢复了接近全精度模型的成功率。
所以作者的实验说明，**在他们的训练设置下，两种监督信号具有互补性**，而不是证明所有量化训练都必须使用蒸馏。

## **7. 你刚才其实提出了一个更直接的 Idea**
既然已经知道哪些状态更加重要，为什么不直接给 Behavior Cloning Loss 加权呢？
L=−αtlog⁡πq(atexpert∣st)\boxed{ \mathcal L= -\alpha_t\log\pi_q(a_t^{\rm expert}\mid s_t) }L=−αt​logπq​(atexpert​∣st​)​甚至连 BF16 教师的在线训练 forward 都可以省掉，只需要提前计算好 State Importance Score。

| 方法 | 专家监督权重 | 教师蒸馏权重 |
| --- | --- | --- |
| 普通量化感知训练 | 1 | 0 |
| **你提出的方法** | αt\alpha_tαt​ | 0 |
| SQIL | 1 | αt\alpha_tαt​ |
| 另一种自然的尝试 | αt\alpha_tαt​ | αt\alpha_tαt​ |

原论文的主要对照并没有单独报告第二种方法的结果。
它完全值得尝试，而且实现成本比 SQIL 更低。
**这篇论文从研究地图上看，本质上既没有发明新的 Quantizer，也没有改变 VLA 的计算结构。它只是利用状态敏感性，重新设计了量化感知训练的 Loss。**

## Turn 32

### 👤 Wilson

ok那我们已经阅读了这么多文章，也懂了这里面的弯弯绕绕，其实不复杂对吧。那你觉得我我想要投稿icml2027，能够有哪些可尝试的idea。重新设计，别用以前的那套方案魔改了。

### 🤖 Chatgpt

我想重新选一个方向。这一次先把之前 π₀.₅ 的动态精度门控、机器人闭环分支、动作敏感性分析全部放到一边。
读完这些论文以后，我反而认为，你可以直接在**图像生成模型的原生 NVFP4 量化**上做研究，不必为了发挥自己的具身智能背景而强行选择 VLA。
原因很简单：图像生成领域有成熟的量化仓库、标准评测指标、现成模型，而且与你的 5090 的硬件特性直接相关。非常适合快速尝试大量算法改动。

# **一、重新确定研究主题**
**Native NVFP4 Post-Training Quantization for Diffusion Transformers**
即面向 Blackwell 原生 FP4 计算的 Diffusion Transformer 训练后量化。
我希望我们首先研究一个具体问题：

> 在不重新训练生成模型的情况下，怎样充分利用 NVFP4 的数值表示能力，以更低的高精度计算成本，获得更好的生成质量？
这次不预先决定最终论文采用什么算法。我们先建立统一的实验底座，然后从不同模块尝试新的方法。
尤其不要再从「这个 Idea 有没有足够的新颖性」出发决定要不要做。**先跑出有效结果，再决定哪些现象和算法值得深入研究。**

## **1. 首先选定 Baseline 仓库**
我选择 **DeepCompressor** 作为唯一的算法研究主仓库，使用 Nunchaku 作为最终的原生 NVFP4 推理后端。
理由是它已经实现了我们读过的很多核心技术：SmoothQuant、SVDQuant、GPTQ、分组量化、校准数据采集以及图像生成评测。Nunchaku 也已经支持 RTX 5090 的 SM120 原生 NVFP4 计算。![Image](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)GitHub+2
更重要的是，我发现了下面这张非常有价值的实验表。

### **DeepCompressor 官方 Benchmark**

| 模型 | BF16/FP16 FID | 直接 NVFP4 | NVFP4 + GPTQ | NVFP4 + SVDQuant + GPTQ |
| --- | --- | --- | --- | --- |
| PixArt-Σ | 16.6 | 31.8 | 27.2 | **16.6** |
| SANA-1.6B | 20.6 | 19.7 | 19.7 | 20.2 |
| FLUX.1-schnell | 19.2 | 17.6 | — | 18.9 |

MJHQ-30K 中的 5000 个样本，FID 越低越好。数据来自官方仓库。
![Image](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)
GitHub
### **PixArt-Σ：不同 NVFP4 算法的生成质量**
FP16
**16.6**
Naive NVFP4
**31.8**

+ GPTQ
**27.2**

+ SVDQuant
**17.3**

+ SVDQuant + GPTQ
**16.6**
**我会首先选择 PixArt-Σ 做开发实验。** 因为它对量化更加敏感，模型本身也比较小，能够快速观察不同方法产生的效果。
后续再使用 SANA 和 FLUX 验证通用性，其中 FLUX 负责验证真实的 5090 原生推理收益。

# **二、这次我们从什么 Observation 出发？**
我们之前读的很多论文，都建立在传统 INT4 量化的假设上。
但是 Blackwell 的 NVFP4 是一种完全不同的数值表示：
x^=qFP4⏟E2M1×sblock⏟FP8×sglobal⏟FP32\hat x= \underbrace{q_{\rm FP4}}_{\text{E2M1}} \times \underbrace{s_{\rm block}}_{\text{FP8}} \times \underbrace{s_{\rm global}}_{\text{FP32}}x^=E2M1qFP4​​​×FP8sblock​​​×FP32sglobal​​​每 16 个元素共享一个 FP8 Scale，整个 Tensor 再共享一个 FP32 Scale。![Image](https://www.google.com/s2/favicons?domain=https://nvidia.github.io&sz=32)Transformer Engine 3.0.0.dev0

### **NVFP4 新增的研究自由度**

![Image](assets/img-002.svg)
我们完全可以围绕这些新自由度提出方法。
而且还有一个更重要的问题，SVDQuant 的低秩分解是否真的选择了**最值得保留的高精度成分**？
这就是我下面提出的一批全新 Idea。

# **三、七个可以直接尝试的 Idea**

## **Idea 1：Quantization-Error-Aware SVD**
研究模块：矩阵分解 · 第一优先级
这是目前我最看好的 Idea。
SVDQuant 的分解依据是 Weight 的奇异值：
W=AB+RW=AB+RW=AB+R它希望：
min⁡A,B∥W−AB∥F2\min_{A,B}\|W-AB\|_F^2A,Bmin​∥W−AB∥F2​但我想问一个非常直接的问题：
**Weight 中幅度最大的方向，就一定是最容易受到 Activation 量化误差影响的方向吗？**
不一定。
假设 Activation 的量化误差为：
ΔX=Q4(X)−X\Delta X=Q_4(X)-XΔX=Q4​(X)−X暂时忽略 Weight 自身的量化误差，那么 SVDQuant 的计算结果是：
Yq=XAB+(X+ΔX)RY_q=XAB+(X+\Delta X)RYq​=XAB+(X+ΔX)R与原始模型相比：
Yq−Y=ΔXRY_q-Y=\Delta XRYq​−Y=ΔXR因此，我们真正想优化的可能不是：
min⁡∥R∥F2\min\|R\|_F^2min∥R∥F2​而是：
min⁡rank⁡(L)≤r∥ΔX(W−L)∥F2\boxed{ \min_{\operatorname{rank}(L)\leq r} \|\Delta X(W-L)\|_F^2 }rank(L)≤rmin​∥ΔX(W−L)∥F2​​其中 L=ABL=ABL=AB。
这就变成了一个带权重的低秩分解问题。
定义量化误差的二阶矩矩阵：
Hq=ΔX⊤ΔX+λIH_q=\Delta X^\top\Delta X+\lambda IHq​=ΔX⊤ΔX+λI那么可以通过一次加权 SVD 得到候选解：
L∗=Hq−1/2[Hq1/2W]r\boxed{ L^*=H_q^{-1/2} [H_q^{1/2}W]_r }L∗=Hq−1/2​[Hq1/2​W]r​​其中 [M]r[M]_r[M]r​ 表示矩阵 MMM 的 Rank-rrr 截断奇异值分解。

### **普通 SVD vs. Quantization-Error-Aware SVD**

![Image](assets/img-002.svg)
概念示意：最需要高精度保护的方向未必是 Weight 能量最大的方向。实际加权 SVD 可能产生新的基方向，而非简单重排原始奇异向量。我们直接尝试四种分解方法：

| 方法 | 分解依据 |
| --- | --- |
| 原始 SVDQuant | Weight 能量 |
| Activation-aware SVD | X⊤XX^\top XX⊤X |
| Error-aware SVD | ΔX⊤ΔX\Delta X^\top\Delta XΔX⊤ΔX |
| Combined SVD | 两种二阶矩的加权组合 |

**最漂亮的地方是：推理结构完全不变。**
还是原来的 Rank-32 BF16 分支，还是原来的 NVFP4 主分支，甚至不需要重新设计 CUDA Kernel。
如果我们的 Rank-8 能达到原始 Rank-32 的效果，这就已经是一个很有意思的实验结果。
这个推导目前只针对 Activation 误差构造代理目标；实际 Weight 量化误差也需要通过实验考虑。

## **Idea 2：让 Weight 主动抵消 Activation 的量化误差**
研究模块：量化参数优化 · 第一优先级
传统量化通常分别处理 XXX 和 WWW。
但为什么一定要分别优化它们呢？
假设：
Xq=X+ΔXX_q=X+\Delta XXq​=X+ΔXWq=W+ΔWW_q=W+\Delta WWq​=W+ΔW那么：
XqWq−XW=XΔW+ΔXW+ΔXΔWX_qW_q-XW = X\Delta W+\Delta XW+\Delta X\Delta WXq​Wq​−XW=XΔW+ΔXW+ΔXΔW这三项完全有可能相互抵消。
所以我想尝试：**故意修改低精度 Weight，使它抵消 Activation 的系统性量化误差。**
例如：
X=10,W=2X=10,\qquad W=2X=10,W=2原始输出：
Y=20Y=20Y=20假设 Activation 被量化成 8，那么最合理的 Weight 不一定是原本的 2，而可能是：
W′=2.5W'=2.5W′=2.5因为：
8×2.5=208\times2.5=208×2.5=20对矩阵也是一样。
我们固定校准数据中的量化 Activation XqX_qXq​，直接求解：
W∗=arg⁡min⁡W′∥XqW′−XW∥F2+λ∥W′−W∥F2\boxed{ W^*=\arg\min_{W'} \|X_qW'-XW\|_F^2+ \lambda\|W'-W\|_F^2 }W∗=argW′min​∥Xq​W′−XW∥F2​+λ∥W′−W∥F2​​这是一个标准的岭回归问题。
其闭式解为：
W∗=(Xq⊤Xq+λI)−1(Xq⊤XW+λW)W^*= (X_q^\top X_q+\lambda I)^{-1} (X_q^\top XW+\lambda W)W∗=(Xq⊤​Xq​+λI)−1(Xq⊤​XW+λW)然后再对 W∗W^*W∗ 进行 NVFP4 量化。
对于 SVDQuant，也可以冻结低秩分支，只优化 Residual Weight。
我们甚至不用训练模型，不用蒸馏，不用 Backpropagation。
先跑一次最小二乘，再量化，看看 FID 怎么样。如果最终离散量化抹掉了收益，再直接在 FP4 编码空间优化上述输出误差。
类似的非对称重建思想在量化领域已有研究基础，但我们可以专门针对 NVFP4 的 Activation 误差与 Diffusion Transformer 进行尝试。

## **Idea 3：直接搜索真正的 NVFP4 Scale**
研究模块：Quantizer Design · 第一优先级
我们以前学习过：
s=max⁡∣X∣6s=\frac{\max|X|}{6}s=6max∣X∣​但凭什么一定要除以 6？
假设一个量化组里面有：
X=[10,20,30,40]X=[10,20,30,40]X=[10,20,30,40]如果让最大值映射到 FP4 的 6：
s=406s=\frac{40}{6}s=640​归一化后的结果：
[1.5,3,4.5,6][1.5,3,4.5,6][1.5,3,4.5,6]其中 4.5 无法被 FP4 精确表示。
但是如果让最大值映射到 4：
s=404=10s=\frac{40}{4}=10s=440​=10那么：
[1,2,3,4][1,2,3,4][1,2,3,4]全部可以精确表示。
这不是我随便举出来的技巧。NVIDIA 在 2026 年的 Model Optimizer 中已经提出了 Four-over-Six Scale Search，用于 NVFP4 量化。![Image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com&sz=32)NVIDIA Technical Blog

### **同一种 FP4 编码，不同 Scale**

| 原值 | FP4 编码值 | 反量化值 |
| --- | --- | --- |
| 10 | 1.5 | 10.00 |
| 20 | 3 | 20.00 |
| 30 | 4 | 26.67 |
| 40 | 6 | 40.00 |

Scale
# **6.6667**
MSE
# **2.7778**
理想化 Scale 示例，实际 NVFP4 还需要考虑 FP8 Block Scale 的舍入。但是我们还可以做得更加直接。
不只是最小化 Weight 本身的 MSE，而是搜索实际可表示的 FP8 Block Scale，使最终 Linear Layer 的输出误差最小：
sb∗=arg⁡min⁡sb∈E4M3∥XqWq(sb)−XW∥2s_b^*= \arg\min_{s_b\in\mathrm{E4M3}} \|X_qW_q(s_b)-XW\|^2sb∗​=argsb​∈E4M3min​∥Xq​Wq​(sb​)−XW∥2实际实验不需要遍历所有组合，可以逐个 16 元素 Block 进行坐标搜索。
尝试：

- Max Scaling。
- Four-over-Six。
- Weight MSE Scale Search。
- Layer Output MSE Scale Search。
- 使用实际量化 Activation 的 Output MSE Search。
所有 Weight Scale 都在部署前搜索完成，因此不会增加推理计算。

## **Idea 4：打破 Global Scale 的限制**
研究模块：原生 NVFP4 数值格式
这是最具有 Blackwell 硬件特色的一个方向。
虽然 NVFP4 每 16 个元素就有一个独立的 Scale，但是这些 Scale 本身又受同一个 Global Scale 影响。
x^i,j=g si,b qi,j\hat x_{i,j}=g\,s_{i,b}\,q_{i,j}x^i,j​=gsi,b​qi,j​其中 ggg 是整个 Tensor 共享的 FP32 Scale。
那么，如果某一个视觉 Token 的数值特别大，是否会导致其他 Token 的 FP8 Block Scale 表示精度下降？
我们先统计这种现象到底有多严重。
如果存在，就尝试：
x^i,j=gi si,b qi,j\boxed{ \hat x_{i,j}=g_i\,s_{i,b}\,q_{i,j} }x^i,j​=gi​si,b​qi,j​​也就是每个 Token 拥有独立的外层 Scale。
**标准 NVFP4：共享外层 Scale**

![Image](assets/img-002.svg)
**Idea：Token-wise Outer Scale**

![Image](assets/img-002.svg)
因为 Token 对应矩阵的一行，所以这个额外 Scale 可以移到矩阵乘法之后：
Y=diag⁡(g1,…,gN)(X~W~)gWY=\operatorname{diag}(g_1,\ldots,g_N) (\tilde X\tilde W)g_WY=diag(g1​,…,gN​)(X~W~)gW​中间仍然可以使用原生 NVFP4 GEMM。
我们可以尝试每 1、4、16、64 个 Token 共享一个外层 Scale，或者按局部视觉区域进行划分。
类似的 Per-token NVFP4 外层缩放已经出现在 LLM 系统中，但针对视觉 Token 的分组方式和生成质量影响值得研究。![Image](https://www.google.com/s2/favicons?domain=https://www.lmsys.org&sz=32)lmsys.org+1
这个 Idea 首先用模拟量化验证质量，成功后再做融合 Kernel。不能提前假设 Nunchaku 已支持这种外层 Scale。

## **Idea 5：重新排列 Channel，让每 16 个元素更适合一起量化**
研究模块：Quantization Grouping
NVFP4 规定每 16 个元素共享一个 Scale。
但它没有规定，模型原本相邻的 16 个 Channel 一定要放在一起。
假设一个激活向量是：
X=[100,1,2,3,90,2,1,3]X=[100,1,2,3,90,2,1,3]X=[100,1,2,3,90,2,1,3]为了方便，用每 4 个元素一组来举例。
**原始 Channel 排列**

![Image](assets/img-002.svg)
**重新排列 Channel**

![Image](assets/img-002.svg)
示意：将异常值集中在少数组中，使其他组保留较好的表示精度。引入一个 Permutation Matrix：
XW=(XP)(P⊤W)XW=(XP)(P^\top W)XW=(XP)(P⊤W)数学上仍然完全等价。
2026 年 EMNLP 的 OCGQuant 已经研究过 LLM 的 NVFP4 Channel Grouping。![Image](https://www.google.com/s2/favicons?domain=https://aclanthology.org&sz=32)aclanthology.org
我们可以吸取它的经验，但专门研究 Diffusion Model 的特点：
**同一组 Channel 在不同 Denoising Timestep 是否会同时出现异常值？**
可以分别尝试根据：

| 方法 | Channel 分组依据 |
| --- | --- |
| Magnitude | 长期平均数值幅度 |
| Correlation | 通道异常值出现的相关性 |
| Temporal | 不同去噪步的异常值变化规律 |
| Joint Error | Weight 与 Activation 共同量化后的输出误差 |

这就是一个组合优化问题。
第一版甚至只需要编写排序、聚类和局部交换搜索，不必训练神经网络。最终需要计入在线重排成本，能够融合进原有量化算子的版本最有价值。

## **Idea 6：Spatially Balanced Rounding**
研究模块：舍入算法 · 探索性较强
之前所有量化论文都默认：每个数值独立舍入到距离它最近的编码。
但是我们真的需要每一个数值的误差都最小吗？
假设相邻的四个 Token，在某个 Channel 上的 Activation 都是 0.6。
假设可表示的相邻数值是 0.5 和 1。
独立最近舍入：
[0.6,0.6,0.6,0.6]→[0.5,0.5,0.5,0.5][0.6,0.6,0.6,0.6] \rightarrow [0.5,0.5,0.5,0.5][0.6,0.6,0.6,0.6]→[0.5,0.5,0.5,0.5]原始均值是 0.6，量化后的均值变成 0.5。
但我们也可以进行协调舍入：
[0.5,0.5,1,0.5][0.5,0.5,1,0.5][0.5,0.5,1,0.5]均值变成 0.625，更接近原始均值。

| 方法 | Element-wise MSE ↓ | 均值误差 ↓ |
| --- | --- | --- |
| 最近舍入 | **0.0100** | 0.100 |
| 协调舍入 | 0.0475 | **0.025** |

单个元素的误差变大了，但是共享特征的误差变小了。
我想研究的是：**Diffusion Model 对空间上具有相关性的量化误差，是否比对独立的局部误差更加敏感？**

![Image](assets/img-002.svg)
**空间相关误差**
相邻位置产生同方向偏差。
![Image](assets/img-002.svg)
**空间平衡误差**
相邻位置的正负误差部分抵消。假设性误差结构示意，尚未在真实模型上验证。具体可以尝试：
Lround=∥X^−X∥F2+λ∥AvgPool⁡(X^−X)∥F2\mathcal L_{\rm round} = \|\hat X-X\|_F^2+ \lambda \|\operatorname{AvgPool}(\hat X-X)\|_F^2Lround​=∥X^−X∥F2​+λ∥AvgPool(X^−X)∥F2​在每个局部视觉区域内，为部分元素选择向上舍入，而不是全部选择最近舍入。
也可以借鉴信号处理中的 Noise Shaping（噪声整形），尝试改变量化误差的空间频谱。
这一方向可能特别适合图像、视频生成模型。它改变的不是 Scale，也不是位宽，而是**量化误差的空间结构**。如果现象成立，算法将具有比较好的研究价值。

## **Idea 7：直接用生成质量搜索量化配置**
研究模块：优化目标
我们已经从 Q-Sched 学到了经验。
为什么所有的量化参数都要根据 MSE 来选择？
假设我们有以下几个可控参数：
ϕ=[αsmooth,rSVD,λerror,γscale,…]\phi= [ \alpha_{\rm smooth}, r_{\rm SVD}, \lambda_{\rm error}, \gamma_{\rm scale}, \ldots ]ϕ=[αsmooth​,rSVD​,λerror​,γscale​,…]我们完全可以固定模型结构，然后直接搜索：
ϕ∗=arg⁡max⁡ϕEp,z[R(GQϕ(p,z))]\boxed{ \phi^*= \arg\max_\phi \mathbb E_{p,z} [R(G_{Q_\phi}(p,z))] }ϕ∗=argϕmax​Ep,z​[R(GQϕ​​(p,z))]​其中 RRR 是已有的图像质量评价模型。
我不是说要再发明一个 JAQ。直接尝试 ImageReward、PickScore、HPSv2，以及它们的组合就行。
第一版按模块类型共享参数，例如 Attention 和 Feedforward 分别使用不同的 Smoothing 系数与 Scale Search 策略。用几十条校准 Prompt 搜索，最后在独立的 MJHQ 评测集上计算 FID。
这次搜索的是**量化器配置，而不是 Scheduler**。
它还有一个重要作用：前六个 Idea 都可以通过这种方式组合起来。如果某两个模块各自效果一般，但结合之后表现很好，也应该把这个结果找出来。

# **四、我们应该画怎样的主图？**
我这次希望所有实验都使用同一个比较框架。

### **目标主图：Native NVFP4 Quality–Latency Frontier**

![Image](assets/img-002.svg)
目标图示意，不是实验结果。我们希望所有新的方法都能推进现有 SVDQuant 的质量—延迟前沿。正式比较采用三个模型。

| 模型 | 去噪步数 | 主要用途 |
| --- | --- | --- |
| PixArt-Σ | 20 | 快速开发、寻找算法收益 |
| SANA-1.6B | 20 | 验证不同模型架构 |
| FLUX.1-schnell | 4 | 验证现代少步模型与原生硬件收益 |

统一报告：

| 指标 | 研究目的 |
| --- | --- |
| **FID ↓** | 最终图像生成质量 |
| CLIPScore ↑ | 图文一致性 |
| ImageReward ↑ | 感知质量与偏好 |
| LPIPS ↓ | 相对全精度模型的感知差异 |
| PSNR ↑ | 相对全精度模型的数值差异 |
| Latency ↓ | 5090 实际推理速度 |
| VRAM ↓ | 实际峰值显存 |

不自创新的最终 Benchmark。
FID 等指标采用相同的评测数据、分辨率、采样配置和固定种子。探索阶段先用小样本筛选，最终候选再使用官方仓库的 5000 样本协议。

# **五、我希望 Coding Agent 实际尝试的内容**

| 编号 | Idea | 修改位置 | 初步实验成本 | 优先级 |
| --- | --- | --- | --- | --- |
| I1 | 量化误差感知的 SVD | 低秩分解 | 低 | **S** |
| I2 | Weight 抵消 Activation 误差 | 权重校准 | 低 | **S** |
| I3 | 输出误差导向的 FP4 Scale 搜索 | 量化器 | 低 | **S** |
| I4 | Token-wise Global Scale | 数值格式 | 中 | A |
| I5 | 时序相关的 Channel Grouping | 等价变换 | 中 | A |
| I6 | 空间平衡舍入 | 量化编码 | 中高 | A |
| I7 | 任务质量导向的参数搜索 | 优化目标 | 低至中 | **S** |

我不会要求它先证明哪个 Idea 有理论创新，也不会要求它做完整的消融实验。
我希望它先在已有 Baseline 上，把这七个模块分别实现并实际跑出结果。
其中 I1、I2、I3 可以共享同一批 Calibration Activation，而且基本不需要修改推理引擎。因此我会最先启动这三个。


---

*Exported from [Voyager](https://github.com/voyager-crew/voyager)*  
*Generated on December 5, 2026 at 11:21 PM*