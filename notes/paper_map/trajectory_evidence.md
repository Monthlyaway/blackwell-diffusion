# 轨迹、校准目标与 DiT 量化：PDF 精读证据

2026-12-06。CPU-only文献精读；不读运行中test5000部分结果，不运行GPU，不改运行时/配置/评测代码。仅本JSON及配套MD为仓库改动。

本记录使用 [pdf skill](/home/agiuser/.codex/skills/pdf/SKILL.md)，读取现有真实 PDF 的正文/实验与补充，并用 `pdftoppm → tools.view_image` 实际查看下列页面。JSON 是逐篇结构化证据；已查看的 PNG 已归档到 [trajectory/](trajectory/)。会议标签与官方入口沿用本地目录，本轮未重新联网核验录用。未把仅渲染但未查看的页面列为已查看。

PDF页从1开始；ICML/ICLR/NeurIPS主PDF页脚与PDF序号一致；CVPR印刷页另列；ECCV主文页脚1–17。

## 核心判断

- 十一篇均未提供可直接替代我们图像DiT Blackwell原生NVFP4的同格式同内核对照；要把算法思想、低位质量模拟、真实INT系统、原生NVFP4四层证据分开。
- I7真实生成指标选择和反对单层MSE的动机已有Q-DiT、Q-Sched、MixDQ、ViDiT-Q先例；创新需落在原生NVFP4合法表示/固定系统成本下可复验的具体改进。
- 轨迹校正不是统一方案：DNS保边缘分布、Q-Sched优化偏好质量、AccuQuant拟合多步FP、SA-PTQ/QLoRA做mixed-order方向、TCEC近似累积误差；目标之间可能冲突，不能一概叫降低MSE。
- 频率/梯度/样本metaweight主要在U-Net和INT设置验证；没有证明I6低频均值误差惩罚正确，也没有证明I1协方差目标或I3 output-scale生成收益。
- 已有SANA最终证据（仅读取已完成报告）：I3−SVD IR−0.003610，95%CI[−0.010613,+0.003152]；CLIP−0.067807、LPIPS+0.014492、PSNR−0.362416；FID−0.11987为无区间点估计。此结果不支持I3整体提升，不能由论文中FID改善替代。
- 离线校准成本不可省略，在线成本口径不可混：AccuQuant CPU INT8、Q-DiT单kernel、MixDQ部件相加、ViDiT-Q A100视频、DNS LDM大批量、Q-Sched引用第三方各不等于本研究独立单图端到端benchmark。

## 实际查看覆盖

| 论文 | 已查看PDF页（从1开始） | 图表位置 |
| --- | --- | --- |
| Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models | 8, 31 | PDF8/印刷8，表1 |
| Q-Sched: Pushing the Boundaries of Few-Step Diffusion Models with Quantization-Aware Scheduling | 6, 7 | PDF6/印刷6，表1 |
| Sampling-Aware Quantization for Diffusion Models | 7, 8 | PDF7/印刷35837，表1 |
| AccuQuant: Simulating Multiple Denoising Steps for Quantizing Diffusion Models | 8, 9, 27 | PDF8/印刷8，表2 |
| Gradient-Aligned Calibration for Post-Training Quantization of Diffusion Models | 7, 8 | PDF7/印刷7，表1–2 |
| Beyond Uniformity: Sample and Frequency Meta Weighting for Post-Training Quantization of Diffusion Models | 8, 9, 10 | PDF9/印刷9，表2 |
| Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion Models | 7, 8 | PDF7/印刷7，表1 |
| PTQ4DiT: Post-training Quantization for Diffusion Transformers | 8, 9 | PDF8/印刷8，表1 |
| Q-DiT: Accurate Post-Training Quantization for Diffusion Transformers | 6, 8 | PDF6/印刷28311，表2 |
| ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation | 8, 9, 10, 27 | PDF9/印刷9，图6内表 |
| MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization | 10, 12, 14 | PDF10/印刷10，表1 |

共11篇、27张主PDF页，另Q-DiT补充第1页。所有论文至少一张主结果页确实查看。

## 1. Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models

来源：[ICML2026 官方入口](https://proceedings.mlr.press/v306/yang26aa.html)；[本地PDF](../../papers/pdf/absorbing_quantization_error_by_deformable_noise_scheduler_for_diffusion_models_icml2026.pdf)；SHA256 `7fc5bad8fc4b0bd9fcbafc343237d00c1aa88d054235a33e61555c04d349d3fb`。

**实际查看：** PDF8/印刷8 [PNG](trajectory/absorbing_quantization_p8.png)；PDF31/印刷31 [PNG](trajectory/absorbing_quantization_p31.png)。

**方法与范围。** 先把输出量化误差分为相关项与残余项；DCNC 注入按方差/峰度校准的均匀噪声，使残余更近似零均值高斯；DNS 将量化造成的边缘分布方差变化解释成 timestep shift，离线重设 scheduler 标量。目标是分布，不是逐像素复制 FP。

**实验条件。**

- LDM-4、DiT-XL：ImageNet 256×256，20 步，CFG 分别 3.0/1.5；主结果各 30000 图。
- FLUX.1（图1注明 dev）：256×256，20 步，CFG3.5；MJHQ-30K 取10000图；不是我们的 schnell4步/1024设置。
- 3000 COCO2014 captions 校准；A100-40G。LDM/DiT W4A8，FLUX SVDQuant W4A4+W16A16 或 W6A16 低秩支路；没有 Blackwell NVFP4 格式/内核证据。

**精确结果。**

- PDF8/印刷8，表1；DiT-XL PTQ4DiT W4A8 → +DNS：FID 9.83→8.51（−1.32，−13.43%）；sFID17.52→16.64；IS70.79→72.65；IR−0.508→−0.484；PSNR17.42→17.43。FP16 FID9.81、IR−0.349；DNS 的较低FID不表示偏好达到FP。
- PDF8/印刷8，表1；FLUX W4A4+W16 LoRA，SVDQuant → +DNS：FID22.95→22.78（−0.17）；IR0.877→0.890（+0.013）；CLIP29.21→29.21；PSNR22.21→21.92（−0.29）。BF16 FID22.64、IR0.900。
- PDF8/印刷8，表1；FLUX W4A4+W6 LoRA，SVDQuant → +DNS：FID27.16→26.22（−0.94）；IR0.693→0.709；PSNR16.17→15.87。不可把此较弱低秩控制上的收益当作W16支路收益。
- PDF8/印刷8，表1；LDM Q-Diffusion → +DNS：FID10.68→9.81；IR−0.014→0.015；PSNR22.84→23.10。PTQD FID10.32、PSNR23.13，体现FID/配对保真度排序不同。

**在线/离线成本。**

- PDF30–31/表17：LDM-4+Q-Diffusion，256×256，20 DDIM步，A100-40G；3000校准图含FP16+quantized forward共45min；仅CPU统计214s，不能将214s当总校准时间。
- 30000图量化推理5.1h，DNS额外5.67s；额外buffer320KB，校准参数<1KB，表17峰值1.5GB。无额外网络forward但有逐元素校正和随机噪声；“零开销”应改成该测量下极小。

**比较边界与不能排除的偏差。**

- 统计等价的论证依赖校准后近似高斯、相关分解与方差估计；它不证明原生NVFP4误差满足该模型。
- FLUX主结果FID/IR改善同时PSNR下降，不能把保真度恶化自动解释为质量恶化，也不能单凭CLIP未变证明不存在语义漂移。
- 表1主结果是点估计；本文所核查页未给这些差值的配对区间或跨seed显著性。

**与 I1–I7 的关系。**

- 最接近I7的目标重定向，也可与I1/I2/I3静态量化叠加；但当前I7没有scheduler搜索，不能声称已实现DNS。
- SANA I3独立5000的FID小幅下降同时IR/CLIP/保真度下降，和“指标可分离”相容；DNS不能为I3的生成收益提供证据。

**源文冲突/标注问题。**

- PDF7图6的LDM标签FP FID11.39、Q-Diffusion10.61与PDF8表1的11.49、10.68不一致；本记录采用表1并保留冲突。
- 论文将W6低秩描述为可全整数执行；本阅读没有验证其完整算子或真整数部署，不能沿用到原生NVFP4。

正文文字核查页：4, 5, 6, 7, 8, 30, 31；上述只有“实际查看”列出的页面代表视觉核验。

## 2. Q-Sched: Pushing the Boundaries of Few-Step Diffusion Models with Quantization-Aware Scheduling

来源：[ICML2026 官方入口](https://proceedings.mlr.press/v306/frumkin26a.html)；[本地PDF](../../papers/pdf/q_sched_pushing_the_boundaries_of_few_step_diffusion_models_with_quantization_aware_scheduling_icml2026.pdf)；SHA256 `1f1259244112fef13cdc6e42d16b6454fc0ade072c84232d7ae09d55355ea0f3`。

**实际查看：** PDF6/印刷6 [PNG](trajectory/q-sched_p6.png)；PDF7/印刷7 [PNG](trajectory/q-sched_p7.png)。

**方法与范围。** 保持网络权重固定，搜索scheduler中样本项与预测项的预条件系数；用四个端点线性插值到各步。JAQ=文本一致性TC+2×图像质量IQ，使用无FP图像参考的生成指标搜索。

**实验条件。**

- SD1.5 PCM/LCM：2/4/8 NFE，COCO30K；主表1为W4A8。
- SDXL-Turbo与FLUX.1-schnell，4步；MJHQ5000质量指标，人类研究另取MJHQ1000 prompts、每对4名评价者（4000判断）。
- 20条sDCI长caption用于校准搜索；BitsandBytes量化backbone；RTX A6000，warmup3/repeats10。当前所查页未明确全部图像分辨率，不从默认配置推断。

**精确结果。**

- PDF6/印刷6，表1；4步PCM：W4A8原schedule → Q-Sched：FID23.08→17.39（−5.69）；CLIP25.557→25.715；latency172→172ms；FP16 FID23.29/193ms。2步PCM FID28.70→22.24，8步PCM18.48→16.83；8步PTQD FID15.85优于Q-Sched16.83，不能写全设置最好。
- PDF6/印刷6，表1–2；LCM及大型2步PCM：4步LCM FID38.41→26.98（−11.43），FP31.94；2步SDXL PCM原TCD W4A8 FID22.70→18.89，FP16 18.65，PTQD161.96。
- PDF7/印刷7，表3和图5；FLUX.1-schnell，W4A8 Q-Sched vs W4A8/FP16/SVDQuant：CLIP25.17→25.27（FP25.61，SVDQ25.52）；PickScore18.42→18.46（FP18.43，SVDQ18.40）；JAQ1.675→1.673（FP1.676，SVDQ1.669），并非所有代理都升。图5 W4A8 Q-Sched对FP人类偏好42.7% vs57.3%；W8A8 Q-Sched54.3% vs45.7%。

**在线/离线成本。**

- PDF13附录D：一台A6000上完整grid search约20min，主实验平均2–3次但不报告误差条；不能把20 prompts理解成20次forward。
- 主表1给真实A6000毫秒延迟，Q-Sched系数可合入已有schedule，未加network forward。
- PDF16表12/13是转引SVDQuant/MixDQ的RTX4090/4080延迟，不能冒充该论文同环境实测或直接与表1横比。

**比较边界与不能排除的偏差。**

- Q-Sched W4A8与SVDQuant W4A4+FP16 rank64的比较并非同activation位宽/同quantizer；图4按估算backbone存储画横轴，不是整卡峰值。
- JAQ直接被优化；其改善必须靠未参与搜索的其他指标/人评支撑。人评W4A8仍多选FP，不能表述等质或胜过FP。
- 缺少对FP采用同等scheduler搜索的控制，较FP FID更低不唯一归因于量化补偿。
- INT/BNB/Ampere证据与NVFP4/E2M1+E4M3 block16不同；scheduler思想可迁移不等于性能可迁移。

**与 I1–I7 的关系。**

- I7按IR挑有限静态候选早已有“用生成指标搜索”先例，不能作为新颖性核心；本文是低维scheduler参数优化，和我们搜索量化配置不同。
- 与SANA独立5000的指标冲突一致地提醒：reward或FID任何单目标都有选择偏差；必须保持冻结测试与多指标。

**源文冲突/标注问题。**

- PDF16表11标题写milliseconds，却列SDv1.5 0.193/0.172，与表1 193/172ms相差1000倍，疑似秒/毫秒标签错误，不能静默改数。
- 表9/10 FLUX.1-schnell FP16 DiT memory4.76GB与12B参数常见BF16大小不符；应核对checkpoint/计算口径后才能用于我们的12B前沿。

正文文字核查页：4, 5, 6, 7, 8, 13, 14, 15, 16, 22；上述只有“实际查看”列出的页面代表视觉核验。

## 3. Sampling-Aware Quantization for Diffusion Models

来源：[CVPR2026 官方入口](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_Sampling-Aware_Quantization_for_Diffusion_Models_CVPR_2026_paper.html)；[本地PDF](../../papers/pdf/sampling_aware_quantization_for_diffusion_models_cvpr2026.pdf)；SHA256 `f1c0641891957827ecfe294afa64e5b45b1e8720966a43758babcaa977961ecc`。

**实际查看：** PDF7/印刷35837 [PNG](trajectory/sampling-aware_p7.png)；PDF8/印刷35838 [PNG](trajectory/sampling-aware_p8.png)。

**方法与范围。** 分析高阶ODE采样中量化误差的传播，提出Mixed-Order Trajectory Alignment：以全精度高阶中间点预测监督量化低阶方向。W8A8用AdaRound/BRECQ式SA-PTQ；较低位宽用SA-QLoRA，训练LoRA权重和量化scale/zero point，并加余弦方向约束。

**实验条件。**

- LDM-4 ImageNet256，DPM-Solver-2，20步，CFG1.5，50000图；LSUN Bedroom/Church256，无条件50步。
- SD1.4 COCO512，PLMS50步CFG7.5，30000图。权重/activation为均匀量化位宽W8A8/W4A8/W4A4，不是NVFP4。
- 已下载主PDF仅10页；正文指向附录的QLoRA rank、训练成本和细节在此PDF未提供。硬件与完整校准规模未在所查正文定位，明确留缺。

**精确结果。**

- PDF7/印刷35837，表1；LDM-4 W4A8 EfficientDM → SA-QLoRA：FID9.91→8.55（−1.36）；sFID8.76→8.51；IS132.70→140.56。FP32 FID9.45但IS174.33，高FID优势不代表全面超FP。
- PDF7/印刷35837，表1；W4A4 EfficientDM → SA-QLoRA：FID17.28→13.73（−3.55）；sFID13.78→12.45；IS225.20→242.03。precision60.33%→58.90%下降，recall52.82%→55.38%上升。
- PDF8/印刷35838，表3–4；SD1.4 W4A8及方法消融：COCO EfficientDM FID13.31→13.27（−0.04），sFID19.92→20.26（变差），CLIP0.3002→0.3017。ImageNet W8A8 BRECQ FID14.26→10.16；W4A8 QLoRA9.91→+cos9.50→+MOTA8.55。

**在线/离线成本。**

- PDF7表1只给模型理论大小与BOPs：FP1742.72MB/102.20T，W4A8 219.12MB/4.38T，W4A4同219.12MB/2.19T；不是实测端到端延迟或内存峰值。
- SA-QLoRA需要优化低秩与scale，不能列为与I3单纯离线scale搜索等成本；未给总wall-clock不能填零。

**比较边界与不能排除的偏差。**

- 对象全部U-Net/LDM/SD1.4，不是图像DiT；高阶ODE设定不能直接外推4步蒸馏FLUX。
- 表1同模型/位宽的比较支持mixed-order方向有效，但QLoRA/训练预算与纯PTQ不同；所得收益不能单独归因于轨迹约束。
- W4A8 COCO FID差0.04无区间，且sFID变差；“全面最优”与表内数值不一致。

**与 I1–I7 的关系。**

- 为I1/I2/I3改造“层MSE”目标提供轨迹相关先例，但现有I1–I3没有mixed-order监督，不能当作已验证实现。
- I7需要防止单一局部MSE把不同求解器/方向偏差合并；方法本身不支持I6的低频误差假设。

正文文字核查页：4, 5, 6, 7, 8；上述只有“实际查看”列出的页面代表视觉核验。

## 4. AccuQuant: Simulating Multiple Denoising Steps for Quantizing Diffusion Models

来源：[NeurIPS2025 官方入口](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9f8265edac41c4f8b4445b0d0cb83b80-Abstract-Conference.html)；[本地PDF](../../papers/pdf/accuquant_simulating_multiple_denoising_steps_for_quantizing_diffusion_models_neurips2025.pdf)；SHA256 `d26b4606efc936c176e9a54654f33fc2e923b1cd50bd26521a049b0d1e4a1e71`。

**实际查看：** PDF8/印刷8 [PNG](trajectory/accuquant_p8.png)；PDF9/印刷9 [PNG](trajectory/accuquant_p9.png)；PDF27/印刷27 [PNG](trajectory/accuquant_p27.png)。

**方法与范围。** 按若干连续去噪步组成group，直接最小化FP/量化多步末端差异。用忽略高变动Jacobian项的梯度近似，将回传的跨步依赖改为scheduler标量，校准内存复杂度相对group长度从O(n)降到O(1)，不是全模型空间O(1)。

**实验条件。**

- DDIM/CIFAR10 32×32 100步；LDM-8 LSUNChurch256 500步；LDM-4 Bedroom256 200步；ImageNet25620步；均50000图。
- SD1.4/COCO512，PNDM50步，5000图；A10080GB。每group256校准样本；CIFAR/无条件20组、ImageNet10组、SD25组；calibration50/20/10epochs。
- AdaRound uniform weights；activation groupwise跨步参数。真实CPU部署测试特意改为W8A8，不等于文中更低位宽质量结果的硬件实现。

**精确结果。**

- PDF8/印刷8，表2；ImageNet LDM-4 W4A8 TFMQ-DM → AccuQuant：FID9.80→9.39；sFID7.19→7.41（变差）；IS358.38→356.48（变差）；FID2FP321.25→0.65；LPIPS0.1702→0.1585；PSNR23.6309→24.4338。FP FID11.13但IS368.19。
- PDF8/印刷8，表3；SD1.4 W4A8 vs Q-Diffusion和更高平均activation位宽PCR：Q-Diffusion FID27.87/FID2FP3220.42/CLIP26.15 → Ours22.73/10.99/26.85。PCR W4A8.4 FID22.04优于Ours22.73，但FID2FP3214.25和CLIP26.48更差。
- PDF9/印刷9，表4；CIFAR W6A6连续group长度：group1/2/5/10/50/100的FID=6.96/6.82/5.79/6.18/14.52/50.11；FID2FP32=5.62/4.48/3.30/4.30/14.19/57.96。并非越长越好。
- PDF27/印刷27，表11；ImageNet W4A8同资源EfficientDM* → AccuQuant：同4.34h/5120校准样本，FID12.43→9.39，FID2FP3214.55→0.65；EfficientDM-full6.50h/32000样本 FID9.92、sFID7.40，Ours sFID7.41。

**在线/离线成本。**

- PDF27表9：CIFAR W6A6 batch8校准Q-Diffusion5.97h/519.39Wh，AccuQuant5.56h/561.56Wh；时间下降但能耗上升42.17Wh（8.12%），不能只说更省。
- 表10：Intel Xeon Gold6226R、ONNX Runtime、CIFAR100步、batch64，FP32 94.589s/1726MB，Q-Diffusion W8A8 31.322s/1541.7MB，AccuQuant31.380s/1541.7MB；3.01×是CPU batch推理，不是图像DiT GPU 4bit。

**比较边界与不能排除的偏差。**

- FID2FP32为两个生成集合的分布距离，不是逐图LPIPS/PSNR；其优化不能代替真实数据FID或偏好。
- TFMQ-DM无条件比较改成所有层同位宽，移除了原实现某些32bit层；基线修改公平性及他文引用结果都要保留。
- 全部主要对象是U-Net；没有原生NVFP4/Blackwell端到端证据。忽略Jacobian是近似，不能把“累积误差”当精确识别的机制。

**与 I1–I7 的关系。**

- 最直接挑战I2/I3的单层即时重构目标；提示可提出短rollout校准研究，但本轮未运行，不能冒充I1–I7机制验证。
- 其保真度目标与I2 new96保真度正信号可对照；仍必须等待独立PixArt结果，禁止读取运行中的部分test5000。

正文文字核查页：5, 6, 7, 8, 9, 10, 23, 26, 27；上述只有“实际查看”列出的页面代表视觉核验。

## 5. Gradient-Aligned Calibration for Post-Training Quantization of Diffusion Models

来源：[ICLR2026 官方入口](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dd3065a00d9b93e3d4d17faa907100bb-Abstract-Conference.html)；[本地PDF](../../papers/pdf/gradient_aligned_calibration_for_post_training_quantization_of_diffusion_models_iclr2026.pdf)；SHA256 `da32a7b8284aadd6b407ec8b5e8c8863617675107f97ddfaa0d58171600880bd`。

**实际查看：** PDF7/印刷7 [PNG](trajectory/gradient-aligned_p7.png)；PDF8/印刷8 [PNG](trajectory/gradient-aligned_p8.png)。

**方法与范围。** 用双层优化学习校准样本权重，验证目标含跨timestep梯度内积对齐与重构MSE，减轻不同timestep梯度冲突；以更便宜的sample-weight梯度代理替代高阶项。

**实验条件。**

- DDPM/CIFAR10 32×32 DDIM100步；LDM-4 Bedroom256 DDIM200步；ImageNet256 DDIM20步并补5/10步。每评估50000图。
- AdaRound weight、EMA activation、TFMQ-DM temporal-feature策略；W4A32/W4A8。验证集为合成数据5%，分5个连续timestep组；每block20000优化迭代，sample-weight更新1500步。
- 当前正文/所查附录未给可靠可对应GPU型号；GPU-hour不能无条件跨论文比较。

**精确结果。**

- PDF7/印刷7，表1–2；TFMQ-DM → gradient-aligned，W4A8：CIFAR FID4.78→4.32（−0.46）；Bedroom3.68→3.26（−0.42），sFID7.65→7.40；ImageNet FID10.29→9.96（−0.33），sFID7.35→7.55（变差），precision92.53→92.75而recall30.98→30.71。
- PDF8/印刷8，表4；ImageNet W4A32少步数TFMQ-DM → Ours：20步FID10.50→10.17/sFID7.98→7.40；10步9.01→8.73/12.75→11.26；5步19.10→18.22/38.69→35.05。
- PDF8/印刷8，表3；验证比例2/5/10/20%：FID4.55/4.32/4.59/4.75；更大验证集不保证更好，且本文未给多次重复不确定性。

**在线/离线成本。**

- PDF9：Bedroom W4A8离线校准TFMQ-DM2.32GPU-h，Q-Diffusion5.29GPU-h，Ours约3.5GPU-h；相对TFMQ增加1.18h（50.86%），不是免费校准。
- 作者称推理结构/量化格式同TFMQ-DM，复杂度仅在校准；本阅读未见实际端到端latency对照，故不把“identical latency”当实测。

**比较边界与不能排除的偏差。**

- baseline数字直接采用TFMQ-DM论文，不全是同机同脚本复现；U-Net、uniform INT与图像DiT NVFP4不同。
- 梯度对齐是校准代理改善的证据，不证明最终生成偏好提升；ImageNet W4A8的sFID和recall下降必须报告。
- 没有证明我们的error/combined协方差目标导致梯度冲突，也不证明对齐代理会消除当前I3负结果。

**与 I1–I7 的关系。**

- 可作为I1/I2/I3校准样本/timestep加权先例；不等同于我们的误差二阶矩低秩或离散码坐标搜索。
- I7应增加独立验证边界；不能用同一数据上的样本metaweight优化结果充当独立测试。

正文文字核查页：5, 6, 7, 8, 9；上述只有“实际查看”列出的页面代表视觉核验。

## 6. Beyond Uniformity: Sample and Frequency Meta Weighting for Post-Training Quantization of Diffusion Models

来源：[ICLR2026 官方入口](https://proceedings.iclr.cc/paper_files/paper/2026/hash/58e5f95c8c4789af382ab48b4cbc6d9d-Abstract-Conference.html)；[本地PDF](../../papers/pdf/beyond_uniformity_sample_and_frequency_meta_weighting_for_post_training_quantization_of_diffusion_mo_iclr2026.pdf)；SHA256 `456d2683881d1dbb567eada81de8e3dc4eff4495b718a163b06c08f05c02810a`。

**实际查看：** PDF8/印刷8 [PNG](trajectory/beyond_uniformity_p8.png)；PDF9/印刷9 [PNG](trajectory/beyond_uniformity_p9.png)；PDF10/印刷10 [PNG](trajectory/beyond_uniformity_p10.png)。

**方法与范围。** 对校准样本权重ω和每timestep四个Haar DWT子带权重λ做双层meta优化，块重构同时含MSE和频率损失，验证用全模型预测误差与正则；这是离线权重校准，不是在线空间平衡舍入。

**实验条件。**

- DDPM CIFAR32/100步；LDM-4 Bedroom256/FFHQ256 200步；ImageNet25620步CFG3.0；50000图；单A100。
- AdaRound/BRECQ式block重构，EMA activation，TFMQ temporal feature策略；W4A32/W8A8/W4A8。每block20000迭代；频率/样本更新Nf100/Ns200，训练样本来自FP。

**精确结果。**

- PDF9/印刷9，表2；Bedroom W4A8 TFMQ-DM → Ours：FID3.68→3.28（−0.40），sFID7.65→7.05（−0.60）；FP2.98/7.09，所以sFID略低不表示FID追平FP。
- PDF9/印刷9，表2；FFHQ W4A8 TFMQ-DM → Ours：FID9.97→9.34（−0.63），sFID9.14→9.74（+0.60，变差）；W4A32 FID9.89→9.20但sFID9.06→9.69同样变差。
- PDF8–9/印刷8–9，表1–2；并非每设置优于强基线：CIFAR W8A8 Ours FID4.15、TCAQ4.09；ImageNet W8A8 Ours10.75、TCAQ10.58；W4A8 Ours10.01、TCAQ9.97。
- PDF9/印刷9，表3；PDF10图3；Bedroom W4A8消融与频率权重：baseline FID3.68；sample-only3.47；frequency-only3.38；joint without regularizer3.41；full3.28。图3低频权重约0.2503→0.2496随去噪下降，高频略升；这是图上近似读数且范围很小，非精确表格数。

**在线/离线成本。**

- 正文未报告完整校准wall-clock/实测在线latency；只能记离线20000+meta迭代，不能说免费。推理复用已有量化模型，频域loss本身不在线执行。
- 附录替代“估计最终x0”的频率loss作者称约3×计算成本；这不是主方法完整运行时。

**比较边界与不能排除的偏差。**

- Haar子带的layer-output误差与I6对原生activation编码2×2 tile均值误差不同，且权重随timestep变化；不能推导“低频永远最重要”。
- 图3权重变化仅约千分量级、采用截断y轴；不能把视觉斜率当强机制效应。
- 主基线多为他文引用，只有部分APQ官方复现；没有DiT/NVFP4或新生成偏好指标。无多seed区间不能判定0.04等小差可靠。

**与 I1–I7 的关系。**

- I6相关文献最强边界：论文支持探索频域校准，不支持当前I6均值惩罚已正确；我们的I6无频谱测量，现有负结果也未排除该离线方法。
- I1/I3可借鉴样本与频率权重，但必须保留离线成本；不能重新利用已完成SANA测试调本轮配置。

正文文字核查页：4, 5, 7, 8, 9, 10, 18；上述只有“实际查看”列出的页面代表视觉核验。

## 7. Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion Models

来源：[ICML2026 官方入口](https://proceedings.mlr.press/v306/liu26fv.html)；[本地PDF](../../papers/pdf/error_propagation_mechanisms_and_compensation_strategies_for_quantized_diffusion_models_icml2026.pdf)；SHA256 `be9588f472c1c392953344724d8256c4bc3bef440258062d68d9dc349bf2396e`。

**实际查看：** PDF7/印刷7 [PNG](trajectory/error_propagation_mechanisms_p7.png)；PDF8/印刷8 [PNG](trajectory/error_propagation_mechanisms_p8.png)。

**方法与范围。** TCEC以一阶Taylor递推δ(t−1)=A(t)δ(t)+B(t)ε(t)为出发点，忽略Jacobian并截断为当前和前一已执行步的局部误差；按timestep/channel离线ridge拟合K，在线用K×预测重构误差并校正scheduler输出。

**实验条件。**

- SDXL50步DDIM、SDXL-Turbo4步，512²；PixArt-Σ1024²，DPM++，所查设置页未明确具体步数。COCO1024校准，MJHQ和sDCI各5000评估。
- W4A4采用symmetric group64、rank32；W8A8 per-token activation/per-channel weight/rank16；nonlinear/norm不量化，adaptive-norm linear输入16bit。不是NVFP4 block16/E4M3格式。
- 硬件成本表3由附录H注明A80040G；另有video100步OpenSora以及Flux-dev30步成本，须与图像质量表分开。

**精确结果。**

- PDF7/印刷7，表1；PixArt-Σ W4A4 SVDQuant → +TCEC，MJHQ：FID19.2→18.1（−1.1）；IR0.878→0.903（+0.025）；LPIPS0.323→0.285；PSNR17.6→18.3。FP16 FID16.6/IR0.944，仍有质量差距。sDCI对应FID25.9→25.3、IR0.918→0.934、LPIPS0.352→0.304、PSNR16.5→16.9。
- PDF7/印刷7，表1；SDXL-Turbo W8A8和PixArt-Σ W8A8的指标冲突：Turbo MJHQ SVDQuant→TCEC FID24.3→24.5变差，IR0.845→0.849，LPIPS0.100→0.083；PixArt sDCI FID24.2→23.4但IR0.969→0.952下降，LPIPS0.129→0.118。
- PDF8/印刷8，表3；真实在线开销：Flux-dev30步 quant9.947s→+TCEC9.996s（+0.049s，+0.493%），FP16 26.14s；OpenSora26.211→26.316s。不是同一PixArt质量设置的独立benchmark。

**在线/离线成本。**

- 在线需逐元素运算及缓存前一步预测，不是纯离线/零算子；测得开销<0.5%只限所给A800设置。
- 校准需要FP与quantized两路预测；1024 prompts和闭式K拟合不能替代完整wall-clock，本阅读未见总校准时长。
- 论文还转述laptop4090节省3.5×memory及相对NF4约3×速度，需保留不同硬件/基线口径，未纳入我们的实测前沿。

**比较边界与不能排除的偏差。**

- 忽略Jacobian、两步局部截断、error与输出线性相关均是建模近似，不是无需条件的误差传播定律。
- 同SVDQuant quantizer前后对照较好地隔离输出校正；但不同位宽、组大小、rank和模型与我们不同。
- 附录以FID改善与PSNR改善相加成“Avg”并给≥0.5阈值，单位不可相加，不能当统计显著性。
- 主表有“保真度改善但偏好下降”实例，不能声称所有指标更优。

**与 I1–I7 的关系。**

- 是I1/I2/I3的原生量化误差之后可叠加的trajectory校正方向，当前七项未实现。
- 支持追踪真实轨迹差异的研究必要性，但不识别我们SANA I3失败的因果机制；新实验须等待冻结流程结束后另立计划。

**源文冲突/标注问题。**

- 表3将Flux-dev写成Img2Vid，和通常图像模型命名冲突，保留原表描述不据此扩展任务。
- 文本抽取把PixArt-Σ解析成PixArt-P；实际渲染已确认Σ。

正文文字核查页：4, 5, 6, 7, 8, 16；上述只有“实际查看”列出的页面代表视觉核验。

## 8. PTQ4DiT: Post-training Quantization for Diffusion Transformers

来源：[NeurIPS2024 官方入口](https://proceedings.neurips.cc/paper_files/paper/2024/hash/72d32f4fe0b7af03732bd227bf1c4a5f-Abstract-Conference.html)；[本地PDF](../../papers/pdf/ptq4dit_post_training_quantization_for_diffusion_transformers_neurips2024.pdf)；SHA256 `89ef0fab0d4a0e2b1012162d8da24b99dd98e0e9747477f2bb6559cc7b7dc66c`。

**实际查看：** PDF8/印刷8 [PNG](trajectory/ptq4dit_p8.png)；PDF9/印刷9 [PNG](trajectory/ptq4dit_p9.png)。

**方法与范围。** Channel-wise Salience Balancing在weight/activation之间分配通道极值；Spearman相关指导跨timestep的salience汇总，强调互补通道。缩放尽量吸收进前面的adaLN或dequant，离线融合。

**实验条件。**

- DiT-XL/2、ImageNet256/512；DDPM250/100/50步；256用10000图，512用5000图。
- uniform quantizer：weights channel-wise、activation tensor-wise，W8A8/W4A8；256校准25 timesteps×32，512为10×32；RTX A6000。
- 本地I1–I7为20步现代文生图或4步FLUX并用NVFP4，不能与此class-conditional长步数表直接横比。

**精确结果。**

- PDF8/印刷8，表1；ImageNet256，250步，W4A8 Q-Diffusion → PTQ4DiT：FID15.31→7.09（−8.22），sFID26.04→23.23，IS134.71→201.91；FP32 FID4.53、IS278.50，仍非等质。W8A8 RepQ* FID4.51优于Ours4.63，Ours sFID17.72优于18.01。
- PDF8/印刷8，表2；ImageNet512，250步，W4A8 Q-Diffusion → PTQ4DiT：FID58.81→17.55（−41.26），sFID56.75→46.92（−9.83），FP FID8.39。50步Ours FID19.71但sFID52.27，高于Q-Diffusion50.27。
- PDF9/印刷9，表3；256 W4A8同框架消融：Baseline FID22.54→+CSB8.17→+SSC7.09；sFID27.31→24.96→23.23。主要收益先来自channel balance（−14.37），SSC再−1.08。

**在线/离线成本。**

- 表1模型大小FP32 2575.42MB，W8A8 645.72MB，W4A8 323.79MB；是模型size，不是峰值显存。
- 图6圆大小是Gflops，正文离线融合说明避免额外缩放；所查主文没有可直接比较的完整calibration时长或真实图像端到端latency，不把FLOPs写成实测加速。

**比较边界与不能排除的偏差。**

- 方法靠tensor-wise activation均匀量化的痛点驱动，NVFP4已每16元素block scale，最优策略未必相同。
- 各基线按作者重新适配DiT，包括RepQ*，不是原方法开箱即用条件；不同采样器/样本规模导致后续Q-DiT表值不能混用。
- 只给点估计；减小FID但sFID变差的行限制“全面最优”结论。

**与 I1–I7 的关系。**

- 与I5的时间salience相关，但SSC是跨timestep校准加权+缩放，不是按通道时间轨迹置换；我们的temporal排序不等同论文。
- 与I1/I3共享“输出目标/动态统计重要”的动机，无error-aware低秩或合法E4M3搜索的直接证据。

正文文字核查页：5, 6, 7, 8, 9；上述只有“实际查看”列出的页面代表视觉核验。

## 9. Q-DiT: Accurate Post-Training Quantization for Diffusion Transformers

来源：[CVPR2025 官方入口](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Q-DiT_Accurate_Post-Training_Quantization_for_Diffusion_Transformers_CVPR_2025_paper.html)；[本地PDF](../../papers/pdf/q_dit_accurate_post_training_quantization_for_diffusion_transformers_cvpr2025.pdf)；SHA256 `4b987ae1edda9b82e19155989146d71ff6d5e9faaebf9beb73605163624ada17`。

**实际查看：** PDF6/印刷28311 [PNG](trajectory/q-dit_p6.png)；PDF8/印刷28313 [PNG](trajectory/q-dit_p8.png)。

**方法与范围。** input-channel group量化+sample-wise在线activation min/max；用真实生成FID/FVD指导进化搜索，按BitOps预算为每层选择group size，而不是用层MSE分配精度。

**实验条件。**

- DiT-XL/2 ImageNet256100步和51250步，DDIM，CFG1.5或无CFG；10000图；FP16基线。
- weights/activation asymmetric uniform；GPTQ weight；同层W/A group size相同，搜索{32,64,128,192,288}，默认128；search FID500图/FVD100视频。
- 视频STDiT3/OpenSora30步flow CFG7、每prompt5段2s；主文没有清晰image端到端GPU测量，补充有RTX4090单kernel。

**精确结果。**

- PDF6/印刷28311，表2；ImageNet256 CFG1.5/100步，W4A8 PTQ4DiT/G4W+P4A → Q-DiT：FID7.75/7.66→6.40；sFID22.01/20.76→18.60；IS190.38/193.76→211.72；FP16 FID5.31。Ours size347MB vs PTQ4DiT339MB/FP1349MB，细粒度scale有额外存储。
- PDF6/印刷28311，表2；ImageNet512 CFG1.5/50步，W4A8 PTQ4DiT → Q-DiT：FID11.69→7.82，sFID22.86→19.60，FP16 FID6.27。
- PDF8/印刷28313，表4–6；ImageNet256，W4A8增量消融：RTN FID225.50→group12813.77→dynamic6.64→evolution allocation6.40；最终search相对固定group只改善0.24。ILP6.71、Hessian7.38；W16A8 TFMQ-DM7.74→dynamic5.34（FP5.31）。
- Supplement1 PDF1/无印刷页码，表7（已渲染查看）；LayerNorm+quant microbenchmark RTX4090：无quant5.84μs、static6.62μs、dynamic6.98μs，INT8 GEMM26.01μs；dynamic−static0.36μs约GEMM1.38%，dynamic−noquant1.14μs约4.38%。不能把1.3%写成量化全部开销。

**在线/离线成本。**

- 补充单kernel证明动态minmax可融合且增量小，不是本方法W4A8端到端系统测量。主文BitOps预算与模型size是代理。
- 作者在PDF8明确evolution search expensive/time-consuming，未给完整时长；500图×许多候选的生成成本不能忽略，也不能与我们的42候选32/128等同。

**比较边界与不能排除的偏差。**

- 最接近I7的直接先例：用最终生成指标驱动量化搜索；该想法不新。
- group size选择受uniform INT内核约束，NVFP4物理block16固定，不可照搬{32…288}为原生block宽度。
- FID500存在噪声/搜索过拟合，主文未清晰说明与最终10000的seed/prompt独立性；0.24点无区间不能视为可靠优势。
- 主文PTQ4DiT数字与原文差异受DDIM/DDPM、FP16/FP32、采样规模影响，不能跨文直接排序。

**与 I1–I7 的关系。**

- I4的动态token/group outer scale与其activation minmax有关但不同：NVFP4有两级scale，且我们在线outer额外归一化代价已测；该单kernel结果不能抵消我们group4实际约2.27×延迟。
- I5层granularity搜索不是通道重排；I7生成指标选择最直接需引用Q-DiT。

正文文字核查页：4, 5, 6, 7, 8；上述只有“实际查看”列出的页面代表视觉核验。

## 10. ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation

来源：[ICLR2025 官方入口](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a4a1ee071ce0fe63b83bce507c9dc4d7-Abstract-Conference.html)；[本地PDF](../../papers/pdf/vidit_q_efficient_and_accurate_quantization_of_diffusion_transformers_for_image_and_video_generation_iclr2025.pdf)；SHA256 `9d8d51bff0369853588bb39be6d8832342e188e8cf2e6e63b7e90d85127ce978`。

**实际查看：** PDF8/印刷8 [PNG](trajectory/vidit-q_p8.png)；PDF9/印刷9 [PNG](trajectory/vidit-q_p9.png)；PDF10/印刷10 [PNG](trajectory/vidit-q_p10.png)；PDF27/印刷27 [PNG](trajectory/vidit-q_p27.png)。

**方法与范围。** weights per-output-channel与activation per-token动态量化；先静态channel scaling再在线Hadamard rotation抑制随时间变化的不平衡；按cross-attn/FFN+spatial/temporal层类采用不同生成度量分配混合精度。

**实验条件。**

- 图像PixArt-α：20步DPM-solver CFG4.5，COCO前1024 prompts，W4A8不混精度；已查正文未明确图像分辨率。
- 视频OpenSORA100步DDIM CFG4.0，W4A8使用mixed precision；硬件profiling另为batch1、20步、A100/CUDA12.1/Nsight、Torch memory API。
- 真实INT CUDA GEMM和融合量化/rotation，有系统实现，但不是Blackwell NVFP4。

**精确结果。**

- PDF9/印刷9，图6内表；PixArt-α W4A8 ViDiT-Q vs FP/Q-DiT/PTQ4DiT：ViDiT FID74.33/CLIP0.257/IR0.887；FP73.34/0.258/0.901；Q-DiT475.8/0.127/−2.277；PTQ4DiT171.9/0.177/−2.064。W8A8 ViDiT IR0.917高于FP，但FID75.61更差。
- PDF10/印刷10，表2；OpenSORA W4A8消融：static tensor VQAesthetic0.178/VQAtechnical0.086→dynamic token32.217/10.994→static-dynamic60.216/42.257；加MSE-based MP53.335/38.729恶化；metric-decoupled60.616/49.383改善。ΔFlow0.151→0.334反而变差，不能所有维度更好。
- PDF10/印刷10，图7；实际系统与FP16：W8A8 memory缩1.99×、latency加速1.71×；W4A8 mixed缩2.42×、加速1.38×。naive W8A8表内1.74×；不是4bit一定更快。
- PDF27/印刷27，表5；标为PixArt-Sigma的低位混精度补充：W4A4-MP FID74.56/CLIP0.257/IR0.861，W2A8-MP75.32/0.256/0.843；不能当全层W4A4。FP73.34/0.258/0.901。

**在线/离线成本。**

- 在线dynamic minmax/rotation由自写kernel和前层融合降低开销；不像我们的I4/I5/I6未融合PyTorch路径。
- W4A8 compute-bound下主要省内存，不比INT8快；具体A10020步profile不能转为本研究SANA原生NVFP420步速度。
- 未报告完整离线敏感性分析和位宽选择wall-clock，不能写成校准免费。

**比较边界与不能排除的偏差。**

- 图像只1024 COCO，FID点估计大且没有区间；video质量指标不能替代image FID/IR。
- video W4A8含混精度，图像W4A8不含；补充W4A4明确MP，高精度保留的开销/平均bit必须核对。
- cross-attn影响content、FFN影响visual是该模型实验现象，不能不经验证搬到SANA/FLUX不同注意力架构。

**与 I1–I7 的关系。**

- I4动态scale、I5channel balance及I7按生成维度分配都已有先例；I5当前排序不等同Hadamard rotation。
- 最有力的可复核联系是局部MSE-based MP使生成下降的消融；它支持“层MSE不足”，但不证明我们的单层I2差异的具体机制。

**源文冲突/标注问题。**

- PDF27表5标题PixArt-Sigma但前三行数值完全重复PDF9 PixArt-α表；缺checkpoint澄清，不能把它当独立Sigma迁移结果。
- PDF10表2 metric-decoupled CLIPSIM0.199/ΔFlow0.334，与PDF8图5对应W4A8的0.1809/0.153不一致，可能评估集/配置不同但文中此处不清楚，禁止混为同一run。
- PDF9正文naive速度1.73×，PDF10图7表1.74×；本记录以已查看图表1.74为准。

正文文字核查页：5, 6, 7, 8, 9, 10, 27；上述只有“实际查看”列出的页面代表视觉核验。

## 11. MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization

来源：[ECCV2024 官方入口](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2212_ECCV_2024_paper.php)；[本地PDF](../../papers/pdf/mixdq_memory_efficient_few_step_text_to_image_diffusion_models_with_metric_decoupled_mixed_precision_eccv2024.pdf)；SHA256 `a5bed51c1acaeb9ba7f9fe349f726a2d8ddbdbed92c3e754bf65e80a017246f3`。

**实际查看：** PDF10/印刷10 [PNG](trajectory/mixdq_p10.png)；PDF12/印刷12 [PNG](trajectory/mixdq_p12.png)；PDF14/印刷14 [PNG](trajectory/mixdq_p14.png)。

**方法与范围。** BOS-aware文本embedding处理保护极端token；把内容敏感和视觉质量敏感层分开，以SQNR/SSIM得到逐层敏感性；整数规划在平均bit预算下选2/4/8bit，1%最敏感activation层保留高精度。

**实验条件。**

- SDXL-Turbo1步和LCM-LoRA4步，COCO2014 40504 prompts，512×512；calibration1024随机prompts、敏感性均值32 prompts。
- asymmetric minmax，activation tensor-wise、weight output-channel-wise；shortcut splitting对全部baseline启用；nonlinear/norm不量化。average bit按层参数数加权，W4A8不是每层全部4/8。
- RTX4080/CUDA12.1/batch1；stable-fast，Cutlass quantized层和自写quantize kernel。

**精确结果。**

- PDF10/印刷10，表1；SDXL-Turbo1步 W4A8 MixDQ vs Q-Diffusion/FP：Q-Diffusion FID118.93/CLIP0.1662/IR−1.6353→MixDQ17.68/0.2698/0.7822；FP17.15/0.2722/0.8631。MixDQ IR相对FP下降0.0809，不能把“negligible FID”写成全面无损。
- PDF10/印刷10，表1；LCM-LoRA4步W4A8：MixDQ FID33.48/CLIP0.2403/IR−0.6732；FP25.56/0.2570/0.2122。虽优于Q-Diffusion57.73/0.2280/−1.1863，但仍大幅弱于FP。
- PDF14/印刷14，表2；SDXL-Turbo W8A8消融：naive FID103.96→+BOS31.65→+MP without metric-decouple37.35→full17.03；CLIP0.1478→0.2652→0.2624→0.2703。单一SQNR代理加入MP反而变差。
- PDF12/印刷12，图7；硬件开销：峰值memory缩小W8A8 1.87×、W4A16/W4A8 3.03×；图7表格W8A8/W4A8 latency均1.45×；同页正文W8A8为1.52×，存在冲突。

**在线/离线成本。**

- PDF9：量化模型分别测quantized层、quantize操作和未量化层，再相加得overall latency；不是完整闭环pipeline wall-clock，不能与我们embedding读取/去噪/VAE/PIL秒每图等口径。
- 整数规划求解seconds只指已得敏感性后的allocation；先逐层×3位宽×32prompts评估很贵，全文未提供完整offline total。
- 表1 Storage Opt/Compute Opt为理论参数压缩/BOP节省；图7才是硬件profile，二者不可替代。

**比较边界与不能排除的偏差。**

- 模型均U-Net少步扩散，非图像DiT；INT混精度与固定原生NVFP4格式不同。
- 保留1%敏感activation层高精度意味着标注W8A8/W4A8是混合设置；baseline全层统一bit，必须报告此资源条件。
- FID17.03比FP17.15低0.12但IR0.8415低于0.8631；无重复seed区间不能宣称全面surpass FP。

**与 I1–I7 的关系。**

- I7/模块组合的metric-sensitive分配早有先例，不能把“生成指标优于层MSE”独立列为创新。
- BOS/textKV相关现象可对照I4 textKV，但我们九层诊断未见outer overflow，仅scale归零；不能把该论文的BOS极值机制强加给本轮I4。
- 它支持按语义/视觉目标区分误差的研究，但不证明I6平衡局部舍入有效。

**源文冲突/标注问题。**

- 图7表1.45×与正文1.52×不一致，本记录同时保留而不选更大值。

正文文字核查页：6, 7, 8, 9, 10, 11, 12, 13, 14；上述只有“实际查看”列出的页面代表视觉核验。

## I1–I7 汇总映射

- **I1**：DNS/SA-QLoRA/AccuQuant提示可考虑trajectory-aware目标，但未证明error-aware低秩在相同native秩/成本下有效；现有PixArt FF组合探索区间跨零。
- **I2**：AccuQuant和TCEC最接近误差补偿，但其更新空间与本轮离散E2M1 residual codes不同；本轮只见小样本保真度线索，无跨模型证据。
- **I3**：Gradient/Beyond/SA说明局部输出目标可改造；SANA5000已明确约束当前output-scale版本，论文不覆盖该失败机制。
- **I4**：Q-DiT/ViDiT动态granularity相关，但当前native outer=unit且无overflow；INT minmax收益不直接转为NVFP4outer收益。
- **I5**：PTQ4DiT salience、Q-DiT group size、ViDiT scaling+rotation都非当前排序/交换；现有负结果不能排除未实现的共现分组。
- **I6**：Beyond Uniformity是离线Haar频域校准且权重随时间变化；本轮在线tile均值舍入没有频谱证据，不能称复现或证伪该论文。
- **I7**：Q-DiT/Q-Sched直接以生成指标优化；MixDQ/ViDiT消融支持代理可能反向。需要冻结候选、独立测试、完整成本和跨指标报告。

本轮研究判断只使用已完成的 SANA 独立5000说明及 I1–I7 索引；没有打开或汇总仍在生成/评分的其他 test5000 部分结果。本文不建议在当前冻结实验中加入任何新配置。
