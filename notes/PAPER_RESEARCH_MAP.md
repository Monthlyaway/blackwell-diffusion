# 图像 DiT 原生 NVFP4：论文研究地图与下一轮证据标准

2026-12-06 · 文献与既有结果的研究快照。本文只使用 CPU 阅读；没有启动 GPU 任务、控制服务、修改冻结配置或读取 FLUX/PixArt 正在生成的 final5000 部分结果。当前 **13 × 5000 冻结测试须全部完成并报告后，才进入新一轮实验**。

**目前最值得推进的是受合法 FP4 表示约束的离线补偿，以及对少数模块的有针对性优化。** PixArt I2 有待独立检验的参考保真度信号，I1 的 FF 输出组合有较弱的生成偏好信号；SANA I3 的 search128 领先没有保持到独立5000。还不能宣称新方法已改善三模型的质量—成本前沿。现有约1.35× SANA原生加速属于共同系统收益，不能全部归给 I3。

这符合 [chat.md 干净正文](chat_prose.md) 所强调的研究方式：先理解共同 pipeline，把论文和想法放到具体模块，在近期强基线上试验；先形成统一比较框架，再围绕有效结果补机制与消融。它不要求惊天创新或所有指标 SOTA。叙事应说明“哪个条件下、改哪里、为什么值得、证据支持到哪”；“包装”应是准确组织证据，不能是制造或隐去事实。早期聊天中的 VLA 任务不属于本篇图像生成比较范围。

## 1. 全库清单与阅读边界

本地 [library.json](../papers/library.json) 有130个工作条目，126个已有PDF。逐文件重新抽取了全部 **154份PDF首页**：132份正文文件、22份补充材料。目录已有哈希对应152份不同文件；DeltaQuant正文与补充各有一对完全重复，另有 FourTune、PTQ4DiT、Q-Sched、SVDQuant、ViDiT-Q 五个工作的不同正文版本。版本和supplement不重复计算独立贡献。

| 边界 | 工作数 / PDF文件数 | 纳入比较的方式 |
| --- | ---: | --- |
| **纳入** | 27 / 34 | 直接修改图像DiT生成pipeline：线性量化、低秩、attention、校准、预算、采样/cache。27中1篇缺PDF；这不表示都能同格式横比 |
| **邻近可迁移** | 58 / 74 | UNet、视频扩散及少数相关LLM量化原语；借用目标、参数化、内核分析，保留任务/结构差别。58中1篇缺PDF |
| **排除出本课题比较** | 45 / 46 | VLA/机器人策略、图/分子、超分辨率及不对应当前模块的语言训练等。45中2篇缺PDF；不判断其研究价值 |

完整逐工作理由见 [筛选清单](PAPER_MAP_INVENTORY.md)，逐文件版本、页数、哈希、实际首页摘录见 [documents.csv](paper_map/documents.csv)，机器可读分类见 [works.csv](paper_map/works.csv)。不把“diffusion”或“FP4”关键词相同当作同一任务。

本轮定向精读 **34篇工作，实际渲染查看82张不同主PDF页＋1张补充页**；26篇有PDF的纳入工作均覆盖主结果。不是声称154份全文逐页读完。所有页码均为从1开始的**物理PDF页码**；CVPR印刷页另记在详细台账。已查看截图归档在 `notes/paper_map/{dit,native,trajectory}/`。

| 证据入口 | 内容 |
| --- | --- |
| [主图总索引](paper_map/EVIDENCE_INDEX.md) / [CSV](paper_map/evidence_index.csv) | 每篇PDF、实际查看页码、图表号、阅读范围、截图和附录位置 |
| [DiT与预算证据](PAPER_MAP_DIT_EVIDENCE.md) / [JSON](paper_map/dit_evidence.json) | 21篇，含DiRotQ/KroQuant/PermuQuant及历史DiT、attention、训练/缓存工作 |
| [原生FP4证据](PAPER_MAP_NATIVE.md) / [JSON](paper_map_native_evidence.json) | SVDQuant、FourTune、MR-GPTQ、ARCQuant、OCGQuant、SageAttention3 |
| [轨迹与目标证据](paper_map/trajectory_evidence.md) / [JSON](paper_map/trajectory_evidence.json) | 11篇，含DNS/Q-Sched、短轨迹重构、频率/梯度目标及4篇交叉复核 |
| [本项目只读数值快照](paper_map/local_evidence_snapshot.json) | 已完成SANA final5000、三模型search128与I2保真度，带来源哈希 |

**原快照的查新缺口与后续补充。** Exact Channel Decoupling、Optimizing Quantized…Cross-Timestep Error Correction 原快照没有本地PDF，不引用其未核实结果；LoRaQ当时也不在库中。2026-12-06主代理随后补读了[LoRaQ固定版本与主表](LORAQ_FOLLOWUP.md)，另由独立CPU子代理完成[JDUS公开源码核查](JDUS_SOURCE_REVIEW.md)。这两份追加材料不回写原154PDF/34篇阅读统计；JDUS仍未读到论文PDF或主表。会议标签/网址沿用本地目录与PDF，本轮没有重新联网核验录用。录用本身也不能证明某个数值增益是发表的因果门槛。

## 2. 先看真实 pipeline，再安放论文

当前对象是 PixArt-Σ、SANA-1.6B、FLUX.1-schnell，搜索/测试配置为1024²、batch1，步数20/20/4，RTX5090。PixArt/SANA用Diffusers线性包装；FLUX用Nunchaku融合路径。不同模型的attention结构不完全相同，不能把softmax性质机械移到SANA线性attention。

```mermaid
flowchart TB
  subgraph OFF[离线：产生可部署状态]
    C[校准prompt / seed / timestep / 完整调用边界<br/>C：采样与统计]
    T[等价smoothing / rotation / channel permutation<br/>T：变换；I5]
    R[高精度低秩方向与预算<br/>R/B：I1]
    Q[残差weight合法codes与block scales<br/>Q/O：I2、I3]
    P[按实际kernel打包并核对数值]
    C --> T --> R --> Q --> P
    Q -. 交替更新 .-> R
  end
  subgraph ON[在线：每次生成]
    X[prompt embedding缓存 + 初始噪声]
    N[DiT norm / modulation]
    A[activation量化<br/>Q：I4 outer scale；I6空间舍入]
    L[NVFP4主GEMM + BF16低秩支路<br/>H：融合与真实内核]
    B[attention / MLP / residual blocks]
    S[模型预测 → CFG / scheduler更新<br/>S：多步循环]
    V[VAE → 图像]
    X --> N --> A --> L --> B --> S --> V
    S --> N
  end
  P --> L
  V --> E[选择集：生成质量 / 参考保真度 / 成本<br/>I7：有限候选选择]
  E -. 仅下一次选择阶段 .-> C
  E --> F[冻结候选与协议 → 独立测试只报告]
```

图中“linear”代表attention投影和MLP中重复出现的子模块，attention本身不是一条全模型串行替代路径。模型预测通过实际求解器参与下一步；层误差会受到下游网络、CFG、求解器与轨迹分布影响。因此，减少某一层的即时误差与改善最终生成指标是两个需要分别验证的命题。

当前共同量化路径可写为：

`Yq = Xq @ Q.T + (X @ down.T) @ up.T + bias`

这里 `X` 已处于相应smoothing/等价变换的坐标中，`Xq` 是实际activation量化结果，`Q` 是合法残差权重，低秩支路使用**未量化X**。实现入口：[calibration.py](../src/blackwell_quant/calibration.py)、[quantizer.py](../src/blackwell_quant/quantizer.py)、[native.py](../src/blackwell_quant/native.py)、[FLUX融合安装](../src/blackwell_quant/flux_fused.py)。必须保留以下实现事实：

- 主格式是E2M1 codes、16元block、E4M3 block scale。自定义weight用tensor-global FP32 outer；默认activation是outer=`unit`，按未舍入scale产生codes，再存E4M3 scale，并非所有NVFP4论文的canonical tensor-normalized activation实现。
- SVD强控制包含full39 smoothing搜索与最多100次交替残差量化/低秩分解；不能以一次截断SVD或RTN替代。GPTQ控制是full Hessian、damp=.01、act-order、block128、原分组静态scale。
- 主代理接收报告后另核实了量化范围差别：SVDQuant附录D保留非FLUX的cross-attention K/V为16位；本项目PixArt/SANA自定义控制分别量化了56/40个K/V投影。当前同范围内部比较仍有效，但不能称为逐项复现论文配置。原文页面、实际运行metadata与哈希见[基线范围对齐记录](BASELINE_SCOPE_PAPER_ALIGNMENT.md)。
- 逻辑rank8会填充到物理rank16；逻辑r0也保留全零物理rank16支路。SANA `naive` 是smoothed r0，不能据其时间宣称优化后的rank0成本。不同rank还可能改变smoothing选择。
- FLUX自定义304个融合组与官方checkpoint有scale约定等差异，I1/I3的算法收益应首先对比**同路径自定义SVD**，官方v2是系统控制。
- I4/I5/I6当前都有真实在线额外操作；I6修改后的codes确由原生FP4 GEMM消费，但不是已融合kernel。静态导出方法无新增在线算子，也不等于已有质量收益。

### 领域主要改动的 slot

Slot可重叠；它描述可修改变量，不是把每篇论文强制归到唯一学派。

| Slot / 可修改变量 | 主要论文与尝试 | 我们的位置与尚未做的部分 |
| --- | --- | --- |
| **C 校准分布**：prompt、timestep、token/调用边界、权重 | PTQ4DiT的时间显著性；Temporal Feature Matters；Gradient-Aligned/Beyond Uniformity的样本权重；CacheQuant的缓存态校准；追加GPTAQ/Qronos浮点与量化双输入 | I2已从窄样本拟合转向混合校准，但目前只构造本层Xq；未验证真实student传播或特定时间权重的收益 |
| **T 等价变换/分组**：smoothing、旋转、排序 | DiTAS、ViDiT-Q、VETA-DiT；DiRotQ的PCA分解；KroQuant的Kronecker变换；PermuQuant/OCG的不同排序 | full39 smoothing已有；I5三种排序+joint交换。未做可学习旋转、OCG companion规则 |
| **Q 可表示数值**：code、scale、granularity、舍入 | MR-GPTQ；Q-DiT动态activation；SegQuant；Sage3 attention的两级scale；RobuQ/TerDiT训练后极低位宽 | I2 codes、I3合法E4M3 scale、I4 outer、I6空间协调。NVFP4固定block16限制改组宽度 |
| **R 误差补偿结构**：低秩、残差通道、保护子空间 | SVDQuant；DiRotQ；KroQuant+LoRaQ；ARCQuant；FourTune stabilizer | I1改低秩目标，I2让离线weight吸收activation误差；未增在线残差通道/训练LoRA |
| **O 优化目标**：weight/layer/block/rollout/task | GPTQ/BRECQ；追加GPTAQ/Qronos非对称重构与离散求解；AccuQuant短rollout；Sampling-Aware方向监督；频率/梯度metaweight；DilateQuant/FourTune QAT | I1–I3主要仍是局部重构；I2通用目标已有直接近邻；I6是明确的tile误差目标；I7是候选选择，未做reward训练 |
| **B 资源预算**：位宽、保留层/通道、rank、训练量 | MixDQ/ViDiT-Q指标解耦；Q-DiT/Qua²SeDiMo搜索；DiRotQ高精度比例 | I1的FF模块限制属于预算/作用位置选择；还没有同物理rank的完整质量—成本曲线 |
| **S 采样轨迹**：预测校正、scheduler、步数/cache | DNS、Q-Sched、TCEC；TR-DQ attention sharing；CacheQuant、Q&C | 当前冻结步数/solver未改；这是一条新的路线，不能写成已实现I7 |
| **H 系统执行**：pack、fusion、kernel、memory/offload | Nunchaku/SVDQuant、QuTLASS/MR-GPTQ、SageAttention1–3、OCG/ARC融合 | 已有真实NVFP4路径和独立测速。attention优化与linear算法应先分别控制，再测组合 |

## 3. I1–I7：真实迭代、最近重叠与待证问题

详细原始记录见 [I1–I7证据索引](IDEA_EVIDENCE_INDEX.md)。七项在项目内实现并尝试过，不等于三模型各试过全部七项：I2/I4/I5/I6的图像证据目前限于PixArt。

| 项目 | 实际做到什么 | 与最近工作重叠 / 不同 | 当前证据与尚需核实 |
| --- | --- | --- | --- |
| **I1 误差感知低秩** | activation/error/trace-normalized combined二阶矩；大维>2048用256块近似；全网失败后限制FF输出27/28层 | SVDQuant已有低秩与交替分解；DiRotQ保护PCA子空间；LoRaQ优化权重空间低秩补偿及低秩内部旋转，KroQuant再加结构变换。我们改加权低秩目标，不是PCA旋转或重排奇异向量 | PixArt FF组合成为I7选择赢家但区间跨零；SANA/FLUX全网combined未赢。须同smoothing、同物理rank比较；[LoRaQ补读](LORAQ_FOLLOWUP.md)已核实其r32高精度/r128低比特预算及activation条件 |
| **I2 离线权重补偿** | 连续ridge崩溃→混合校准/正则/回退→固定scale/低秩枚举15个合法E2M1值；277/280层替换 | **追加GPTAQ/Qronos已直接研究量化输入对浮点输出的离线非对称重构，无新增在线branch**；当前差别是固定NVFP4/低秩结构下的全合法码坐标求解与正则，尚非已证贡献。ARC则为在线残差扩维 | new96 LPIPS/PSNR有正信号，IR无明确优势。两个validation views共享heldout prompts；下一轮需格式/预算匹配GPTAQ/Qronos控制，以及独立最终结果；本层Xq不能称完整student轨迹 |
| **I3 合法scale搜索** | E4M3候选乘子2/3、.8、1、1.25、1.5；按完整输出残差坐标更新；weight/output目标与global phase均试过 | MR-GPTQ已有FP4 scale/grid MSE优化；我们固定低秩，用实际Xq的输出目标。有限网格/遍数不等于全局最优 | SANA最终5000不支持整体优势；FLUX251/304组局部MSE改善仍未赢。不能把“首次搜scale”作为新颖性 |
| **I4 outer scale** | tensor/token/group4/16/64、textKV限定；保留调用边界与输出复原 | Q-DiT动态量化、Sage3两级scale相关；后者对象是attention P，不证明linear outer=unit存在同样问题 | 九层probe未见overflow，textK去零但MSE变化小；group4探索约3.3646s，SVD1.4845s。先证实可观损失来源，再考虑融合 |
| **I5 通道分组** | RMS、峰值时间分桶、主方向排序；joint-output交换与精确保留父状态v2，207/280层回退 | PermuQuant与RMS/二阶矩排序高度重叠；OCG用一个outlier配15个小RMS companions，机制不同；GPTQ act-order排回后不改变实际分组 | 当前IR均未超SVD，未融合约1.85s。不是完整时序聚类或outlier事件共现；负结果不能排除未实现OCG规则 |
| **I6 空间舍入** | image-only真2×2 tile；目标Σe²+strength·4·mean(e)²，strength4；解包/协调/重打包由原生GEMM消费 | Beyond Uniformity学Haar子带/样本权重，是离线校准，不验证固定tile均值惩罚；BinaryAttention也不对应此机制 | 层MSE中位ratio1.11585，IR1.03357，探索34.0861s；未测频谱因果。暂不写fused kernel或扩宽网格 |
| **I7 终任务选配置** | PixArt42候选screen32→top8＋controls→128；IR排序，CLIP仅精确同分时break tie | Q-DiT真实FID/FVD搜索、Q-Sched生成指标调scheduler、MixDQ/ViDiT指标解耦均已有。搜索对象/原生约束可不同，选择原则本身不新 | full128包含screen32，new96也属于选择阶段；自适应选择区间未校正。最终5000只检验冻结选择，不反向改赢家 |

I4/I5/I6的秒数是旧探索成本，用于判断继续投入的优先级；不是与独立测速完全一致的主图成本。即使优化融合可能减轻开销，也应先有质量信号，避免把高成本工程当作算法有效性的替代。

## 4. 从实际主图/主表学什么比较策略

以下精确数字均对应具体版本与页码，不能跨论文直接排FID高低。详细附录逐篇记录模型、位宽、步数、硬件、数据、分辨率、baseline、离线与在线成本；没找到的条件明确留缺，不拿另一篇或框架默认值补齐。

| 论文与实际PDF位置 | 主结果怎样支撑叙事 | 必须一起保留的限制 |
| --- | --- | --- |
| [SVDQuant](../papers/pdf/svdquant_absorbing_outliers_by_low_rank_component_for_4_bit_diffusion_models_iclr2025.pdf#page=8)，p8表1、p25表3；p9图8 | PixArt20步/MJHQ5k：INT4 FID19.2→NVFP4 16.6；NVFP4低秩RTN→GPTQ的LPIPS .290→.271、PSNR18.0→18.5，IR却.945→.940。可讲低位可用性/保真度/实测系统收益 | NVFP4 g16与INT4 g64同时改变；桌面5090单步484→162ms，不是完整生成同倍率。笔记本10.1×含避免offload。FLUX-schnell BF16 IR在表1为.938、图7/表3为.968，不能挑选有利值消除矛盾 |
| [DiRotQ](../papers/pdf/dirotq_rotation_aware_quantization_for_4_bit_diffusion_transformers_neurips2026.pdf#page=7)，p7表1、p20配置、p23图7 | PixArt-Σ/SANA-1.6B/FLUX.1-dev，20/20/25步、1024²、NVFP4；FLUX变体不同于本项目schnell。PixArt SVD→DiRotQ：FID16.8→16.0、IR.933→.946、LPIPS.264→.224；SANA FID15.9→16.0，IR1.09持平，LPIPS.162→.092 | 目标10%、实际约8–12%高精度通道且64对齐，crossKV/PixArt down-proj等有例外，非我们r32预算。PRO6000 391→192ms为单步；不能讲全部指标超过SVD |
| [PermuQuant](../papers/pdf/permuquant_lowering_per_group_quantization_error_by_reordering_channels_for_diffusion_models_neurips2026.pdf#page=7)，p7表1、p9图6 | W3A3低位主表：FLUX ConvRot→H版 FID68.6→64.7、IR.709→.759；OmniQuant IR.798仍更高。SANA低位较SVD恢复明显 | 速度是5090 **W4A4 NVFP4**：257.5→排序259.0→H版276.2ms。主表W3A3质量与该速度不能拼同一点；约6×整图收益含BF16 offload |
| [KroQuant](../papers/pdf/kroquant_kronecker_structured_block_transforms_for_efficient_post_training_quantization_of_diffusion_neurips2026.pdf#page=6)，p6表1、p9表3、p14优化 | MXFP4 g32：PixArt LoRaQ→Kro FID17.5→16.9、IR.952→.989；FLUX FID19.9→19.8但IR.921→.880、LPIPS.331→.336 | SVD r32高精度分支 vs LoRaQ r128低精度分支同时改预算；隔离变换应对LoRaQ。MI350变换+量化kernel不是端到端。每层transform100步、LoRaQ500+旋转500，校准数小时 |
| [MR-GPTQ](../papers/pdf/bridging_the_gap_between_promise_and_performance_for_microscaling_fp4_quantization_2509_23202.pdf#page=9)，p9表1、p21表10 | Llama8B模拟NVFP4平均分Smooth/GPTQ/MR=75.70/75.72/75.84；MXFP4的改善更大。可以讲特定格式/场景优势 | 五seed约.3分波动，小排序不确定；真实NVFP4 Qwen8B恢复率RTN98.9%、MR97.4%，不普遍占优。LLM分数不能充当图像任务收益 |
| [Q-DiT](../papers/pdf/q_dit_accurate_post_training_quantization_for_diffusion_transformers_cvpr2025.pdf#page=8)，p6表2、p8表4–6 | DiT256²/100步/W4A8：FID RTN225.50→分组13.77→动态activation6.64→生成指标搜索6.40。主收益位置可以由消融拆清 | 搜索仅再改善.24；进化搜索耗时未完整列出，500图search噪声/数据独立性尚需核查。347MB是模型大小，非峰值显存 |
| [ViDiT-Q](../papers/pdf/vidit_q_efficient_and_accurate_quantization_of_diffusion_transformers_for_image_and_video_generation_iclr2025.pdf#page=9)，p9图6；[MixDQ](../papers/pdf/mixdq_memory_efficient_few_step_text_to_image_diffusion_models_with_metric_decoupled_mixed_precision_eccv2024.pdf#page=10)，p10表1 | ViDiT PixArt W4A8 IR.887<FP.901；MixDQ SDXL-Turbo W8A8 FID17.03<FP17.15而IR.8415<.8631。作者仍在主表呈现反向指标 | ViDiT视频混精度不等于图像也混精度；MixDQ 4×/8× BOPs不等于图7约1.45×实测。低位更小也不保证更快 |
| [DNS](../papers/pdf/absorbing_quantization_error_by_deformable_noise_scheduler_for_diffusion_models_icml2026.pdf#page=8)，p8表1、p31表17；[Q-Sched](../papers/pdf/q_sched_pushing_the_boundaries_of_few_step_diffusion_models_with_quantization_aware_scheduling_icml2026.pdf#page=7)，p6–7 | DNS FLUX-dev256²/20步：SVD→DNS FID22.95→22.78、IR.877→.890、PSNR22.21→21.92。Q-Sched可只改少量schedule系数，不新增network forward | DNS追分布而非逐图保真；统计CPU214s不含FP/quant采样45min。Q-Sched W4A8对FP人评42.7% vs57.3%，W8A8才54.3%；缺FP同预算schedule搜索，不能把超FP全部归量化补偿 |
| [AccuQuant](../papers/pdf/accuquant_simulating_multiple_denoising_steps_for_quantizing_diffusion_models_neurips2025.pdf#page=9)，p8–9、p27表11；[TCEC](../papers/pdf/error_propagation_mechanisms_and_compensation_strategies_for_quantized_diffusion_models_icml2026.pdf#page=7)，p7表1 | AccuQuant同4.34h/5120校准样本，ImageNet W4A8 EfficientDM*→本法FID12.43→9.39；TCEC PixArt INT W4A4 SVD→校正FID19.2→18.1、IR.878→.903、LPIPS.323→.285 | AccuQuant group长度1/2/5/10/50/100的FID6.96/6.82/5.79/6.18/14.52/50.11，长轨迹不是越长越好；Jacobian近似/两步截断需验证。CPU INT8速度不能作NVFP4证据 |
| [DiTAS](../papers/pdf/ditas_quantizing_diffusion_transformers_via_enhanced_activation_smoothing_2409_07756v2.pdf#page=6)，p6表2；[TerDiT](../papers/pdf/terdit_ternary_diffusion_models_with_transformers_2405_14854v2.pdf#page=7)，p7表II | DiTAS 100步 W4A8 FID7.75→6.86，而W8A8 4.73→5.83；贡献可限于更低位宽。TerDiT4.2B checkpoint16→1.1GB，内存显著下降 | DiTAS样例图CFG4而表CFG1.5；TerDiT256²实际83→97秒更慢。节省存储可以成立，但不能宣传实测加速 |

另外三类容易混淆的结果：

1. **组合加速的分母。** [Q&C p8表1](../papers/pdf/q_c_when_quantization_meets_cache_in_efficient_generation_iclr2026.pdf#page=8) 的12.7×对250步FP；50步FP已5×，同50步比值是2.54×。SageAttention2/3报告的attention kernel TOPS也不是整图加速。模型、位宽、步数、batch、offload和统计边界必须一一对应。
2. **训练与重构成本。** FourTune是W4A4G4后训练，含冻结SVD stabilizer与trainable LoRA；RobuQ/DilateQuant/BinaryAttention/TerDiT含大量训练。可以贡献训练效率或极低位可用性，但不能当零训练PTQ同成本控制。OCG/ARC则分别有GPTQ/残差通道准备及在线开销，详见原生附录。
3. **源文冲突不等于故意欺骗。** Q-Sched附录p16表11以ms标.193/.172而正文是193/172；FourTune图1与正文显存不同；SegQuant速度图W4A4与主表W4A8不同。应标明待核实，不能任选有利值。明确的限定、未报告的条件、无法排除的比较偏差应分开陈述；现有证据不足以推断作者意图。

这些论文常把主叙事放在“低比特不崩溃”“接近全精度且更省”“特定目标/场景改善”，把机制、成本细目和补充指标放正文/附录。合理借鉴是让每一项结论有对应证据，并保留反例；不是先选好故事再删掉不合方向的结果。

## 5. 本项目已知结果：什么已经成立，什么还没有

### 已完成的 SANA final5000

来源：[独立结果说明](SANA_TEST5000_RESULT.md)、[冻结测速](../results/sana/benchmark_frozen.json)、[本轮快照](paper_map/local_evidence_snapshot.json)。官方MJHQ5000，1024²/20步/batch1，相同prompt/seed；FID参考真实图像，LPIPS/PSNR参考配对BF16。

| 方法 | FID↓ | IR↑ | CLIP↑ | LPIPS↓ | PSNR↑ | 秒/图 | peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 15.93277 | 1.09534 | 29.45521 | 0 | ∞ | 1.15003 | 5.30101 |
| SVD32 | 16.00712 | 1.08279 | 29.47837 | .19785 | 18.71360 | .84990 | 3.26724 |
| I3 output-scale | 15.88724 | 1.07918 | 29.41057 | .21234 | 18.35119 | .85188 | 3.26718 |
| Smoothed NVFP4，逻辑r0 | 16.02942 | 1.08063 | 29.45688 | .20118 | 18.67256 | .84877 | 3.23239 |

I3−SVD：IR **−.003610**，配对95%区间[−.010613,+.003152]；CLIP **−.067807** [−.109192,−.028250]；LPIPS **+.014492** [.012706,.016314]；PSNR **−.362416** [−.410883,−.314255]。FID低.11987只是无区间/重复seed的点估计，不足以反转其余证据。区间跨零也不是等效性证明。

当前支持约 **1.35×原生加速、allocated降低38–39%**，不支持I3相对SVD的整体质量改进。测速warmup3＋repeats10，包含缓存embedding读取/传输、去噪、VAE/PIL，不含text encoder、模型加载、PNG保存；allocated不是整卡占用。三种NVFP4之间毫秒级差异不足以稳定排序。所有质量结论来自已完成四组；本任务没有打开累加其他模型的实时总报告来调参。

### 三模型 search128 与 PixArt I2 信号

| 已归档选择证据 | 数值 | 能指导什么，不能证明什么 |
| --- | --- | --- |
| [PixArt I7：I1 FF组合](../results/pixart/selection/confirm128.json) | IR .96393 vs SVD .94814；Δ+.01579，CI[−.02893,+.06528] | 可优先检验模块限定；不能宣称已稳定提高偏好 |
| [PixArt全层I2](../results/pixart/selection/i2_fidelity128.json) | full128 IR .94969，Δ+.00155，CI[−.03892,+.04182]；new96 LPIPS .287703 vs .306239，Δ−.018536，CI[−.031294,−.006299]；PSNRΔ+.32809，CI[.03518,.62311] | 是较具体的配对保真度候选；不等于美学、语义或分布质量改善 |
| [SANA I3](../results/sana/selection/confirm128.json) | IR1.17992 vs SVD1.14791；Δ+.032009，CI[.001347,.065688] | new96/naive对照本来跨零；最终5000已未保持，不能继续引用搜索领先当主结论 |
| [FLUX](../results/flux/selection/confirm128.json) | 自定义SVD赢家IR .98939；I3 .98026，Δ−.009137，CI[−.046933,+.029214]；I1 .94969 | 局部MSE改善没有转为选中结果；基线胜出也是有效信息，最终结论仍待完整冻结测试 |

这些区间是选择阶段描述统计，未校正42候选等适应性比较；full128包含screen32，new96不是另一个最终测试。当前13组是 PixArt五组（BF16/SVD/FF组合/GPTQ/I2）、SANA四组（BF16/SVD/I3/r0）、FLUX四组（BF16/自定义SVD/官方v2/自定义I3），不在此时增删。

## 6. 怎样形成一项有边界、值得写论文的贡献

不预设“必须提高几个点才能录用”。先选择可检验的贡献类型，再要求证据与主张匹配。

| 可能的贡献 | 足够支撑有边界主张的证据组合 | 目前不足的情况 |
| --- | --- | --- |
| **同成本更高参考保真度** | I2类方法在独立数据/seed上保持LPIPS/PSNR改善，强GPTQ与SVD同格式同rank；生成质量满足事先规定的退化界限；实际kernel/延迟一致；明确适用模型 | 只有层MSE或search96；看到IR不显著就说等质；只证明更像BF16却宣称更好看 |
| **同成本更好最终任务质量** | 预先指定主指标（如IR），独立配对估计与有实际意义的幅度；FID/CLIP/保真度完整报告；至少独立复验，并有支持该机制的最小消融 | 从多个指标里事后挑唯一变好的FID；靠一个seed/若干精挑样例；无最接近强控制 |
| **较少资源、质量损失受控** | 按实际rank/保留通道/位宽算预算；预定义非劣界限并检验，报告完整质量—实测延迟/内存前沿；离线成本和摊销次数单列 | “无显著差异”当近似等质；以BOPs或checkpoint大小代替速度；忽略offload或训练成本 |
| **特定低位/模块的稳健性** | 清楚界定崩溃条件，展示方法在同预算同训练下避免失效；保留高位无收益/其他模型例外；解释和消融支持作用位置 | 把DiRotQ更大高精度预算或QAT训练提升全部归一个新目标；一处成功外推所有DiT |

论文证据应至少形成一条闭合链：**观察到的问题 → 对应可修改变量 → 相对最近工作的具体区别 → 原生实现与强控制 → 独立任务结果 → 成本/适用范围/失败边界**。不必在早期为全部失败想法补昂贵消融；对胜出的一两个候选，再用最少干预区分解释。例如固定表示预算只改目标、固定目标只改模块、量化激活误差开关的离线诊断。相关性和局部MSE改善不能独自识别轨迹传播的因果机制。

建议最终主图按模型分面，固定数据/分辨率/步数，每个点是一项冻结配置的**同配置质量＋独立实测成本**。保留BF16、同系统SVD、GPTQ/官方控制，标注预算与是否offload。IR—latency作为生成偏好面板；FID、CLIP、LPIPS/PSNR用并列面板，不能合成随意加权的总分。时间显示重复测量波动；配对指标显示区间；FID使用适当重采样/重复seed时说明估计目标和样本量偏差。主表另列离线校准时间、峰值内存、训练/搜索样本与候选数。固定样例和失败样例用于解释，不代替统计结果。

## 7. 下一轮路线：有限、按证据排序、先回答一个问题

**阶段0必须先结束。** 完成现有13组全部生成、评分、独立成本测量与主图查看，保留所有预定控制，报告未胜出和退化结果。完成之前，只做当前这样的文献与静态代码分析，不启动以下实验。后续路线依据完整结果再决定优先级，不能读取部分测试结果不断调整候选。

在进入算法候选比较之前，先用新的选择数据补齐与论文K/V保护范围一致的PixArt/SANA控制，测清该范围差别的真实质量/成本；同一算法对比使用相同保护预算。当前冻结测试不修改，也不预断保留K/V会改善结果。

下表是下一轮研究建议，不是已经执行的新配置。先选一个主方向；每个方向给一个小候选集，不做所有维度笛卡尔积。

| 优先级 / 核心问题 | 有信息量的最小实验 | 进入下一步或停止的依据 |
| --- | --- | --- |
| **1：I2受约束补偿能否稳定改善，并向最终任务目标靠近？** | 先用PixArt完整冻结结果判断保真信号是否保持。固定实际smoothing/r32/scales/native产物，先补格式匹配GPTAQ/Qronos直接近邻，与SVD、GPTQ、原I2同数据/预算比较；再依据诊断选择至多两种覆盖/短rollout改动，先分开改校准分布、目标与求解器 | 原I2若独立失效，先解释局部—最终差异再扩模型；若保持，则检验相对直接近邻的具体增量，再跨模型复验。新目标必须在独立确认中改善预定主指标且不破坏护栏；不能只追训练MSE或把已有非对称重构原则重新命名 |
| **2：I1的作用模块是否比全网替换更可靠？** | 若FF组合最终有信号，以“相同物理rank、相同smoothing、只改低秩目标”为第一对照；至多FF/全网两个范围。之后才考虑r16/r32成本点，避免把逻辑r8当另一物理成本点；依据已补读LoRaQ区分rank/支路精度/优化目标，并与DiRotQ预算对齐 | 若优势只来自更多高精度资源或在独立数据上消失，不写普适误差子空间故事；可限定某模型/FF模块，但需稳定复验与可解释适用条件 |
| **3：少量采样参数能否改善量化后的最终目标？** | 先在新校准集诊断预测偏差/方差和时间变化，再选一种低维方案（预测仿射校正或Q-Sched式少参数系数），至多4个预定义候选；保持步数不变，给BF16与SVD相同搜索预算；不直接叠加DNS随机噪声 | 若FP同样受益，应称通用采样调优或研究交互，不能全归NVFP4补偿。接受保真度与偏好分离，但需预先规定主张/护栏；离线生成搜索成本必须计入 |
| **暂缓泛搜：I3/I4/I5/I6** | I3先比较weight-MSE/MR式scale目标与实际Xq目标为何排序不同，不再扩大无目标网格。I4先统计真实E4M3饱和/归零与输出影响；I5仅在固定低秩/scale下对照PermuQuant或OCG规则；I6先检验量化误差频谱与最终差异是否相关 | 只有诊断显示可观且可修正的损失、并出现独立生成信号，才投资在线融合/更大搜索。现有负结果是减少盲试的依据，不是证明整个slot不可能 |

短rollout不是保证奏效的答案：AccuQuant已经显示长度增加可严重变差；FLUX四步蒸馏与20步扩散的求解器/误差机制也不同。优先顺序来自当前证据与可控成本，并非借论文正结果替本项目做结论。若优先方向均失败，应保留负结果并提出下一条有诊断支持的假设；不以“七项已跑完”代替研究结束。

### 新的选择、确认、报告边界

当前final5000完成后可以用于**旧轮报告和形成下一轮假设**；一旦看过，就不能再冒充下一轮未见测试。新的轮次建议明确登记四层：

1. **校准集 C**：学习codes/scales/低秩或scheduler系数。记录prompt、初始噪声、timestep、完整调用及状态指纹；按prompt划分，不把同prompt的不同token视为独立数据。
2. **选择集 S**：排除既有calibration/search/final prompts及近重复，使用新的seed；固定有限候选清单、一个主终点、其他指标护栏与成本上限。可用128–256规模做方向筛查，但最终规模依据旧轮方差和预定可接受幅度估算，不能看显著性决定何时停。
3. **确认集 Cnf**：另一组独立prompt/seed；至多确认一个赢家与必要控制。预定义通过标准、实际有意义的最小增益/允许损失，并控制多重比较；失败后返回开发，不能在同Cnf上改到通过。
4. **报告集 R**：候选、代码、指标版本与计时协议冻结后一次性评估；尽可能加入第二数据集/独立seed复验。已用过的确认/报告数据保留原名与历史，不反复改名“新test”。所有完整结果公开留档。

若本地没有足够未使用prompt，应先建立可追踪的新数据来源，不能只换随机种子就声称prompt级独立。复用旧prompt的新seed可作为单独的seed稳健性测试，结论范围必须写清。

进入论文整理的条件是：找到至少一项有明确比较对象、独立复验和实测成本支持的有边界贡献，并完成必要查新与最小消融。当前尚未达到“新算法已可投稿”的证据状态，也不能承诺录用。**用户已扩展当前goal：13组完成后继续research迭代，直到有令人满意、可发论文的证据；13组完成不能自动宣布整个goal完成。** 本文只交接研究判断，不代主代理更改goal状态；原约定见 [GOAL_CONTINUATION.md](GOAL_CONTINUATION.md)。

## 8. 原地图完成后的直接近邻补充

以下材料单列版本、来源及阅读范围，不把新增阅读计入前述原库统计。

| 补充材料 | 在地图中的位置与已核实边界 | 对后续研究的实际影响 |
| --- | --- | --- |
| [LoRaQ，arXiv:2604.18117v1](LORAQ_FOLLOWUP.md)；7张PDF页实际查看，含表1–5及配置 | R/O/B：权重空间低秩误差优化、低比特高rank、低秩内部旋转。主表低秩输入FP16，另有两分支A8；MX g32不是NVFP4 g16。表内也有PSNR/FID/IR取舍。无实测端到端效率 | I1需同rank/精度/smoothing对照；I2应隔离实际Xq目标与数据覆盖。名义bits×rank不能当真实等成本，单次SVD不能当总校准成本 |
| [JDUS公开源码](JDUS_SOURCE_REVIEW.md)，HEAD `eb9a6d4`；独立CPU子代理审查、主代理核对核心变换/采样路径 | C/T/Q/O：跨调用token拼接、正则协方差广义特征分解、percentile平衡/Hadamard、group128均匀INT GPTQ与A Q/DQ；在线稠密float64变换再浮点linear。**PDF和主结果仍缺** | 借鉴有标签的时间/CFG覆盖诊断，与实际Xq补偿分开控制；不复制满矩阵在线变换到nativeNVFP4。源码位宽标签、理论等价性不提供质量/加速证据 |

这两项继续强化“先隔离一个变量”的路线：保护范围、校准覆盖、重构目标、低秩表示与原生执行各自都可能改变结果，不能一次全改后将收益归入某个idea。新增查新没有改变正在执行的13组冻结配置；后续由完整结果决定实验优先级。

另完成[LoRaQ链接源码的四分支核查](LORAQ_SOURCE_REVIEW.md)：TensorCast有通用虚拟量化与部分Triton代码，但未发现论文低秩/学习旋转方法的完整模型实现或端到端测量；LoRaQ专属README为空。后续如需比较，按论文重实现、固定实际native格式与预算，不能把通用库的格式支持视为论文方法已完成部署。

[既有校准覆盖审计](CALIBRATION_COVERAGE_FOLLOWUP.md)给C/O两个slot补了具体证据：三个代表层中，部分图像SVD训练token只来自四个prompt/step组合，I2 mixed同时增加跨调用覆盖和token行数；文本层混合存在重复位置。后续以同覆盖、同预算的SVD/GPTQ/I2区分数据与目标的贡献；这些结构事实本身不证明生成结果的因果机制。

### I2直接目标近邻：GPTAQ与Qronos（14:34追加）

[GPTAQ补读](GPTAQ_FOLLOWUP.md)与[Qronos补读](QRONOS_FOLLOWUP.md)固定正式会议PDF，分别查看12页和10页。它们位于C/O/Q：浮点目标与量化输入的非对称重构、离线离散求解；不新增在线补偿branch。**“让weight抵消activation误差”本身已有直接研究，普通GPTQ不足以代表最近控制。** 当前I2是该方向在固定NVFP4低秩残差结构上的具体实现，是否还有可发表增量需实测，不先验肯定或否定。

两篇也具体示范了如何组织有限改动的论文：GPTAQ隔离更新项和W/A执行顺序，Qronos固定变换及grid比较舍入、强调困难低位收益，同时提供算法/内存解释和离线成本。它们均非所有metrics胜出。GPTAQ表6 Llama3-8B同A→W顺序下GPTQ/GPTAQ均分68.6/69.6，比主表不同顺序的67.1/69.6差距小；Qronos表3 HIP W4 8B的PPL6.3→6.2却平均准确率72.4→71.0，表4 SmoothRot 1B W4A4KV4两指标都退步。Qronos 13.8×是相对自身低效实现的离线微基准，整模型校准相对GPTQ仍慢8.7%–19.7%。不能把这些数值转换成图像生成增益或原生推理加速。

新增控制要求：固定**实际张量**、校准逐行multiset、选择/回退机会；目标消融与算法比较分开；damping与显式ridge的中心/强度不能仅按同名百分比对齐。区分本层A量化、block内传播及扩散跨步漂移；Qronos主表明确每block重置双路输入。若引入真实student输入，残差目标应减去student低秩支路的实际输出，不能继续默认它与教师低秩项相消。源码证据另行补充，论文未报告之处保持未知。上述调整只约束下一轮，不改变正在执行的13组冻结测试。

[Qronos固定源码核查](QRONOS_SOURCE_REVIEW.md)已完成：实际input quant、双路H/G、固定grid与block边界缓存均可定位，29项源码证据已复核。仓库可先套通用SVDQuant wrapper再做Qronos；不能把“低秩组合”本身当未有前例。源码未发现native NVFP4路径；谱尺度正则和BF16中间写回也需与本地实现区分。

[GPTAQ固定源码核查](GPTAQ_SOURCE_REVIEW.md)也已完成：独立参考/量化流可跨模型block传播，所采输入包含本层activation量化；默认整层及static-group模式可固定grid。代码额外使用P系数.25，lazy block外使用更新后的W1；部分路径共享H会累积damping。这些具体语义与潜在副作用应在适配时显式记录并验证，不能把移植基线做弱后归功于I2。源码20个文件hash、33处引用已核验；原文献子任务下载失败的历史保留，主代理已成功补齐。本文没有把静态代码推论写成已观测的质量影响。
