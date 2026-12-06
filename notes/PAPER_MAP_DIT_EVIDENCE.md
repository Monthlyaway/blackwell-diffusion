# 图像 DiT、预算和执行主图证据

本台账的页码均为 **PDF物理页，从1计数**。CVPR印刷页另在PDF底部；例如Q-DiT PDF6=28311、SegQuant PDF7=43723。实际逐页渲染查看，不以文本抽取代替看图。已看页的PNG已归档到 [dit/](paper_map/dit/)，逐图路径见 [证据总索引](paper_map/evidence_index.csv)。字段中的“未明”表示本次核查范围内未锁定，不能补猜；交叉精读的补充条件见 [轨迹附录](paper_map/trajectory_evidence.md)。不同论文的绝对FID不可直接横比。完整机器表见 [dit_evidence.json](paper_map/dit_evidence.json)。

## DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers

[PDF](../papers/pdf/dirotq_rotation_aware_quantization_for_4_bit_diffusion_transformers_neurips2026.pdf) · 实际查看 p7,8,9,20,23 · 表1–2；图4–5、7

**设置与对照。** PixArt-Σ/FLUX.1-dev/SANA-1.6B；20/25/20步；1024²；MJHQ和sDCI各随机5K；COCO128校准；A100校准，4090 INT、RTX PRO6000 NVFP4部署；INT组64/FP16 scale，NVFP4组16/E4M3。 对照：FP16/BF16、PTQ4DiT W4A8、Q-DiT W4A8、ViDiT-Q W4A4、SVDQuant INT/NVFP4；除PTQ4DiT和ViDiT-Q外采用GPTQ（p7表1表注；Q-DiT使用GPTQ）。

**主结果/指标方向。** MJHQ PixArt NVFP4：SVD→DiRotQ FID16.8→16.0、IR .933→.946、LPIPS .264→.224、PSNR18.6→19.6；SANA NVFP4 FID15.9→16.0变差、IR1.09→1.09、LPIPS .162→.092；FLUX sDCI FID24.8→25.0变差。图5 NVFP4两judge总体胜率44.6 vs43.3、19.0 vs17.1，平局12.0%/63.9%，不是压倒性优势。

**成本。** p23图7为FLUX单步：BF16 391ms→192ms，24.3→12.1GB，batch1；不是含文本/VAE整图。p8 INT batch2 4977→543ms，9.2×主要避免CPU offload；Blackwell大显存无offload。PCA/GPTQ离线时间未完整列出。

**叙事边界/与本研究关系。** p20目标高精度比例10%，实际8–12%，64对齐；cross-attn KV保留；FLUX adaptive-normalization输入与PixArt down-projection输入保留高精度（W4A16）。不能把它与我们所有280层/固定r32当等预算。主表保留质量与相似度分列；CLIP等放附录。FID无重复/区间不能把0.1差值当确定优势。

## KroQuant: Kronecker-Structured Block Transforms for Efficient Post-Training Quantization of Diffusion Transformers

[PDF](../papers/pdf/kroquant_kronecker_structured_block_transforms_for_efficient_post_training_quantization_of_diffusion_neurips2026.pdf) · 实际查看 p6,8,9,14 · 表1、3；图3

**设置与对照。** PixArt-Σ/SANA/FLUX.1-schnell；MJHQ/sDCI各5K、COCO128校准；MXFP4 E2M1/E8M0组32；本次核查正文未明确生成步数/分辨率，不借用其他论文补齐。H100/H200校准、MI350 kernel。 对照：Smoothing+SVDQuant r32 FP16；Smoothing+LoRaQ r128 MXFP4；KroQuant+相同LoRaQ。

**主结果/指标方向。** PixArt MJHQ LoRaQ→Kro：FID17.5→16.9、IR .952→.989、LPIPS .381→.347、PSNR16.4→16.5。FLUX MJHQ：FID19.9→19.8，但IR .921→.880、LPIPS .331→.336；并未全赢。

**成本。** p9表3 MI350 m4096,d4096：Scale25.52μs、K1 23.88、K2 27.80、FWHT68.04；仅变换+输出量化kernel，非整DiT GEMM/整图。p14每层transform Adam100步；LoRaQ500步加低秩旋转500步；单模型数小时，实用4 GPU并行。

**叙事边界/与本研究关系。** 需以LoRaQ作为控制才隔离变换；与SVD比较同时改变低秩rank/format/训练。主表承认FLUX质量混合；同为FP4并不等于NVFP4。作者较高对比度现象未给机制。LoRaQ原论文不在当前库，查新缺口。

## PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models

[PDF](../papers/pdf/permuquant_lowering_per_group_quantization_error_by_reordering_channels_for_diffusion_models_neurips2026.pdf) · 实际查看 p7,9,17 · 表1–2；图6

**设置与对照。** Z-Image-Turbo8步、FLUX-dev50步、SANA-1.5-1.6B20步；主表W3A3对称group，FLUX g64其余g32；MJHQ随机1K+GenEval；COCO校准；分辨率/完整校准时间在核查页未明。速度另测5090 NVFP4。 对照：BF16、RTN、SmoothQuant、OmniQuant、SVDQuant r32、ConvRot；PermuQuant与Hadamard后排序H版。

**主结果/指标方向。** FLUX W3A3：ConvRot FID68.6/IR .709/GenEval .77→H版64.7/.759/.77；OmniQuant IR .798反而更高。SANA SVD FID89.7/IR .513→H版68.0/.919，仍差于BF16 58.1/1.075。Z-Image单排序FID134.9，H版80.4，增益不能全归排序。

**成本。** p9图6 NVFP4→排序→H版单步257.5→259.0→276.2ms；BF16 449.2ms。整图BF16 81.4s→13.2s含文本/DiT/VAE且避免CPU offload；并非算法比NVFP4快6×。p17排序融入norm读取，H后排序融入输出；校准α六点及接受阈值。

**叙事边界/与本研究关系。** 主质量W3A3与成本W4A4来自不同配置，不能画成同一点；主图清楚标注，属于限定而非造假。我们I5 RMS排序已有直接重叠；joint统计/接受阈值、H后排序及融合尚不同。

## ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation

[PDF](../papers/pdf/vidit_q_efficient_and_accurate_quantization_of_diffusion_transformers_for_image_and_video_generation_iclr2025.pdf) · 实际查看 p8,9 · 表1；图5–6；正文5.3

**设置与对照。** PixArt-α：20步DPM-solver、CFG4.5、COCO前1024 prompts，图像W4A8不混精度；视频OpenSORA W4A8混精度。A100 CUDA12.1、batch1/20步成本；图像分辨率本次页未明。 对照：FP16、Q-Diffusion、Q-DiT、PTQ4DiT、SmoothQuant、QuaRot。

**主结果/指标方向。** p9图6 PixArt FP16 FID73.34/CLIP .258/IR .901；W8A8 75.61/.259/.917；W4A8 74.33/.257/.887。p8图5视频W6A6 VQA美学64.45>FP16 63.40，但ΔFlow .625劣于W8A8 .089。

**成本。** 正文实测W8A8整体1.71×，W4A8仅1.38×；W4A8显存2.42×减少。动态量化/旋转融合降低开销，低位宽不自动更快。

**叙事边界/与本研究关系。** 同表保留退化维度；图像W4A8无混精度、视频有，不能全称统一W4。TR-DQ引用的ViDiT-Q图像数值与本正式版不同，必须按版本分开。

## VETA-DiT: Variance-Equalized and Temporally Adaptive Quantization for Efficient 4-bit Diffusion Transformers

[PDF](../papers/pdf/veta_dit_variance_equalized_and_temporally_adaptive_quantization_for_efficient_4_bit_diffusion_trans_neurips2025.pdf) · 实际查看 p8 · 表1；图5

**设置与对照。** DiT-XL/2 ImageNet256²，50/100步CFG1/1.5；PixArt-Σ COCO；W4A8/W4A4；自定义A100 kernel见文本p26，图像样本/分辨率应按其各任务补充，不从其他论文代入。 对照：FP16、PTQ4DiT、Q-DiT、ViDiT-Q。

**主结果/指标方向。** DiT100步CFG1.5：W4A4 ViDiT FID40.87→7.22，FP16 4.56；W4A8 Q-DiT FID5.34→5.29，但IS154.13→152.53。PixArt W4A4 FID107.98(Q-DiT)→65.22，FP59.74；IR .88略低FP .89。

**成本。** K-L旋转/时间适配；p8主表没有原生NVFP4/本机整图耗时。成本不可从INT位宽推算。

**叙事边界/与本研究关系。** 核心故事是特定W4A4避免严重退化，非所有指标超FP16。不同论文ViDiT结果差异巨大，不把跨文数据拼成排名。

## Q-DiT: Accurate Post-Training Quantization for Diffusion Transformers

[PDF](../papers/pdf/q_dit_accurate_post_training_quantization_for_diffusion_transformers_cvpr2025.pdf) · 实际查看 p6,8 · 表2、4–6；图5

**设置与对照。** DiT-XL/2 ImageNet256²(100步)/512²(50步)，W6A8/W4A8，CFG按表分组；p5文字每设置10K图；GPU具体型号本次页未明。 对照：FP16、PTQ4DM、RepQ-ViT、TFMQ-DM、PTQ4DiT、G4W+P4A强控制；搜索对比固定g128、ILP、Hessian。

**主结果/指标方向。** 256²/100步/CFG1.5：W4A8 G4W+P4A FID7.66→6.40，FP16 5.31；W6A8 FID5.32、IS243.95低于FP245.85。表4固定g128+动态activation FID6.64→搜索6.40，远小于RTN225.50→分组13.77。

**成本。** 主表347MB vs FP1349MB为模型size，不是整卡峰值；evolutionary组大小搜索被作者明确列为耗时限制。

**叙事边界/与本研究关系。** 改组大小/INT激活与NVFP4固定组16不等价；故事应区分大头收益来自分组/动态量化，搜索只补末端增益。

## MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization

[PDF](../papers/pdf/mixdq_memory_efficient_few_step_text_to_image_diffusion_models_with_metric_decoupled_mixed_precision_eccv2024.pdf) · 实际查看 p10,12 · 表1；图7–8

**设置与对照。** SDXL-Turbo1步、LCM-LoRA4步；COCO2014全部40,504 prompts、512²；混合W3.66/4/5/8及A8/16；RTX4080/CUDA12.1。 对照：FP16、naive PTQ、Q-Diffusion；MixDQ按参数量平均位宽。

**主结果/指标方向。** SDXL-Turbo FP FID17.15/IR .8631；MixDQ W8A8 17.03/.8415；W4A8 17.68/.7822。LCM W4A8 FID33.48/IR−.6732，较FP25.56/.2122退化，主表未隐藏。

**成本。** 表1 Compute Opt.为BOPs(4×/8×)；图7实际latency1.45×、W4A8 memory3.03×。同页正文又写1.52×，不强行消除该版本差异；非NVFP4。

**叙事边界/与本研究关系。** 指标解耦的预算搜索可借I7，但保留FID改善而IR下降；不能把BOPs当实际速度。

## Qua$^2$SeDiMo: Quantifiable Quantization Sensitivity of Diffusion Models

[PDF](../papers/pdf/qua_2_sedimo_quantifiable_quantization_sensitivity_of_diffusion_models_2412_14628v1.pdf) · 实际查看 p7 · 图5；表3–4

**设置与对照。** PixArt-α512²/Σ1024²；COCO2014 10K图，20步CFG4.5(文本p13)；混合权重位宽/UAQ或K-Means，A16/8/6；模拟量化。 对照：FP16、Q-Diffusion及OAQ、TFMQ-DM、ViDiT-Q；强对照是带online activation版本。

**主结果/指标方向。** Σ W3.9A16 FID30.34 vs FP36.94，CLIP .3154持平；W3.9A8 FID35.61 vs Q-Diff OAQ36.89；W3.9A6 FID74.29仍比FP差一倍。

**成本。** 学习图预测器/采样配置并用FID与bits搜索；文本p13明确simulated quantization，模型大小需计K-Means码本。未有同配置NVFP4延迟。

**叙事边界/与本研究关系。** I7已有任务指标选候选，不能声称首次用终任务搜索量化；区别在搜索空间/参数/样本与native约束。

## RobuQ: Pushing DiTs to W1.58A2 via Robust Activation Quantization

[PDF](../papers/pdf/robuq_pushing_dits_to_w1_58a2_via_robust_activation_quantization_icml2026.pdf) · 实际查看 p7,8 · 表1–3

**设置与对照。** DiT-XL/2 ImageNet/FFHQ256²，10K主评估；表1采样50/150步（p6通用描述250步，表内设置优先）；W1.58A2/3/4；RTX A6000 48GB单卡QAT、batch8、350K训练迭代。 对照：FP32、BitNetv2、BinaryDM改三值、公平同训练配置的低秩+Hadamard baseline。

**主结果/指标方向。** CFG1.5/50步W1.58A2 baseline FID120.49→30.30，FP6.62；CFG4/50步W1.58A3 baseline10.83反好于RobuQ12.71，但后者IS/precision提高。

**成本。** 表2 AMP收集1000步78.5h+训练126h；表3 17.3×属于理论FLOPs，非同倍率实测。embedding/final layer FP、activation-activation乘法8bit。

**叙事边界/与本研究关系。** 核心是超低比特可用性/QAT适配，不等于低成本PTQ；论证须保留训练成本、例外高精度层及指标分歧。

## SegQuant: A Semantics-Aware and Generalizable Quantization Framework for Diffusion Models

[PDF](../papers/pdf/segquant_a_semantics_aware_and_generalizable_quantization_framework_for_diffusion_models_cvpr2026.pdf) · 实际查看 p7,8 · 表2–4；图8–10

**设置与对照。** SD3.5 Medium2B/FLUX-dev12B/SDXL；COCO/MJHQ/DCI各随机5K，50步；INT W8A8/W4A8主表，SDXL另FP8；Ada24/48GB，图10 RTX4090；分辨率本次页未明。 对照：FP16/BF16、PTQD、PTQ4DiT、TAC、Smooth+GPTQ、SVDQuant；Amax/GPTQ两个版本。

**主结果/指标方向。** SD3.5 W4A8 SVD→SegG FID27.95→27.30、IR .725→.762，但PSNR11.76→11.69/SSIM .523→.521；W8A8 A版IR .924比G版 .859高，G版FID23.94比A24.33低。

**成本。** p8图10 SD3.5单step317.18ms FP→INT4 209.78→Seg4 212.87；峰值显存18.63→16.12GiB，仅1.156×；backbone size单列。DualScale正/负分支用batched GEMM+epilogue，非无代价。

**叙事边界/与本研究关系。** 图10标签W4A4但主表W4A8，不能拼同一点；DualScale将activation拆成正/负分支并分别缩放，使用标准整数batched GEMM与融合epilogue；不是自定义双极性codebook。其NVFP4单次GEMM实现与成本尚无直接证据。

## PTQ4DiT: Post-training Quantization for Diffusion Transformers

[PDF](../papers/pdf/ptq4dit_post_training_quantization_for_diffusion_transformers_neurips2024.pdf) · 实际查看 p8 · 表1–2

**设置与对照。** DiT-XL/2 ImageNet256²/512²；50/100/250采样步；W8A8/W4A8；p7文本说明256用10K、512用5K；本页未列硬件成本。 对照：FP32、PTQ4DM、Q-Diffusion、PTQD、RepQ*。

**主结果/指标方向。** 256²/250步W4A8 FID7.09 vs Q-Diff15.31/FP4.53；sFID23.23比PTQD22.29差。W8A8 FID4.63不及RepQ4.51，precision .8299较好。512²/50步FID19.71仍远于FP11.28。

**成本。** 主表Size323.79MB vs2575.42MB是参数体积，不是实测8×加速；CSB/SSC与离线重参数化，校准重建不能称零准备成本。

**叙事边界/与本研究关系。** 支持W4A8层面缓解失效；与我们full39 smoothing/迭代SVD并非同一个基线。

## DiTAS: Quantizing Diffusion Transformers via Enhanced Activation Smoothing

[PDF](../papers/pdf/ditas_quantizing_diffusion_transformers_via_enhanced_activation_smoothing_2409_07756v2.pdf) · 实际查看 p6 · 表2；图7–8

**设置与对照。** DiT、ImageNet256²10K/512²5K；表2 CFG1.5、50/100步；W8A8/W4A8；A100；12生成样本计算TAS。 对照：FP32、PTQ4DM、Q-Diffusion、PTQD、RepQ*、PTQ4DiT。

**主结果/指标方向。** 100步W4A8 PTQ4DiT FID7.75→6.86/IS190.38→218.04；W8A8却4.73→5.83/277.27→252.33变差。

**成本。** 主表size相同；时间聚合smoothing、网格与交替低秩；未从本主表取得原生端到端速度。

**叙事边界/与本研究关系。** 主要优势限定在更低权重位宽；图7–8样本CFG4.0而表2 CFG1.5，图与表不是同一设置。

## DilateQuant: Accurate and Efficient Quantization-Aware Training for Diffusion Models via Weight Dilation

[PDF](../papers/pdf/dilatequant_accurate_and_efficient_diffusion_quantization_via_weight_dilation_2409_14307v3.pdf) · 实际查看 p7 · 表2–5

**设置与对照。** 已按PDF首页完整标题核对；UNet/DiT；DiT ImageNet256²、50步/10K图；DiT校准5120；W6A6/W4A4；部署另RTX3090。 对照：PTQ4DiT、EfficientDM、QuEST等；作者将部分QAT设置改为统一设置，明确排除SVDQuant因额外branch和custom kernel。

**主结果/指标方向。** DiT W4A4 PTQ4DiT FID256.80→56.83；表4未给DiT全精度参考，不能据此判断已接近全精度。StableDiffusion W4A4 FID44.82 vs FP21.96；6bit24.69更接近。

**成本。** DiT量化过程14.50h→4.63h，峰值15564→15686MB反而略增；表4是离线时间不是推理延迟。5K训练迭代。

**叙事边界/与本研究关系。** 不能把与弱PTQ基线大差距转述为胜过SVDQuant；其排除理由与我们的native研究不同，后续须自行加入强控制。

## CacheQuant: Comprehensively Accelerated Diffusion Models

[PDF](../papers/pdf/cachequant_comprehensively_accelerated_diffusion_models_cvpr2025.pdf) · 实际查看 p7,8 · 表1–5；图6–8

**设置与对照。** DiT-XL/2 ImageNet256²50步；另UNet/DDPM多数据；DiT主表W8A8+cache频率N2/3；具体GPU型号与样本量本页未明。 对照：FP32、Δ-DiT/DeepCache、EDA-DM、PLMS/蒸馏。

**主结果/指标方向。** DiT no cache FID6.02；Δ-DiT N2 9.06→CacheQuant7.86；N3 13.75→12.42。比cache更好但仍劣FP。

**成本。** DiT N2表报2.72×、N3 3.08×；UNet图8跨GPU/CPU/ARM另测。表中BOPs与Speed不同列；W4A8部分行带重建，不能全称training-free。

**叙事边界/与本研究关系。** 同时改变量化与复用，需同缓存频率控制；无法直接评判固定20/4步、无cache的NVFP4改动。

## Q&C: When Quantization Meets Cache in Efficient Generation

[PDF](../papers/pdf/q_c_when_quantization_meets_cache_in_efficient_generation_iclr2026.pdf) · 实际查看 p8 · 表1–2

**设置与对照。** DiT-XL/2 ImageNet256²/512²，50/100/250步；W8A8/W4A8；PTQ4DiT+DeepCache/Learn-to-cache；正文p7写A100（原文RTX A100），样本量本页未明。 对照：DDPM、PTQ4DiT、FORA、Learn-to-cache、简单PTQ+cache baseline。

**主结果/指标方向。** 256²/50步简单组合FID13.67→TAP+VC5.43；PTQ4DiT5.45、FP5.22，主效果是恢复叠加加速损失。

**成本。** 表1 speed以250步FP为1：50步FP已有5×，PTQ为10×，Q&C12.7×；同50步应换算12.7/5=2.54×。校准轨迹/方差补偿有离线成本。

**叙事边界/与本研究关系。** 不能把12.7×解释成对相同步数FP的量化加速；正文主表给出不同步数是合理预算选择，但我们的固定步数比较要重定分母。

## SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization

[PDF](../papers/pdf/sageattention2_efficient_attention_with_thorough_outlier_smoothing_and_per_thread_int4_quantization_icml2025.pdf) · 实际查看 p7 · 表2；图5

**设置与对照。** Flux/SD3.5图像，另视频/LLM；QK INT4（另INT8 variant）、PV FP8；图5 RTX4090 head128/不同序列长度；该页未明确图像样本、步数/分辨率。 对照：Full-precision attention、HadmAttn、SmoothAttn、SageAttention、FlashAttention。

**主结果/指标方向。** Flux FP FID10.960/sFID16.648/CLIP26.180/IR1.009；Sage2-4b10.577/17.497/26.141/.998：FID更好而其余变差。8b10.927/16.723/26.175/1.009更接近。

**成本。** 图5数百TOPS是attention kernel吞吐，非整图速度；保留4bit/8bit速度-质量选择。

**叙事边界/与本研究关系。** 不把局部QK低位宽称全DiT W4A4；注意力替换可能独立于本项目线性层路径。

## SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration

[PDF](../papers/pdf/sageattention_accurate_8_bit_attention_for_plug_and_play_inference_acceleration_iclr2025.pdf) · 实际查看 p5 · 表1–3

**设置与对照。** Unidiffuser/UltraPixel图像，CogVideo/LLM等；QK INT8，PV FP16方案；主表页未给每任务采样步/分辨率/样本数，需查其任务附录后复现。 对照：Full precision、不同per-token/block/tensor INT8、有/无K均值平滑、FlashAttn3量化。

**主结果/指标方向。** Unidiffuser FP FID163.33；per-token无平滑221.18→平滑166.52；UltraPixel179.78→179.79近似。表3少数极差layer说明平均cosine不足。

**成本。** p5称K均值平滑额外开销<0.2%，指attention；不能替代全部生成成本。

**叙事边界/与本研究关系。** 一处等价平移也可解决明确outlier问题，但它依赖softmax不变性，SANA线性attention不可机械套用。

## TR-DQ: Time-Rotation Diffusion Quantization

[PDF](../papers/pdf/tr_dq_time_rotation_diffusion_quantization_2503_06564v1.pdf) · 实际查看 p6,8 · 表1–2、4–5；图5–6

**设置与对照。** PixArt-α COCO/20步CFG4.5，OpenSORA20步另列；A80080GB、A100、CUDA12.1；W8A8/W4A8；本页未列分辨率/图像数。 对照：FP16、Q-Diffusion、Q-DiT、PTQ4DiT、ViDiT-Q；TR-DQ及attention-sharing版。

**主结果/指标方向。** PixArt W4A8 ViDiT-Q FID76.65/IR .837→TR75.53/.851→TR+AS75.76/.847；FP73.34/.901。加速分支略损质量。

**成本。** A800 W4A8 ViDiT1.36×→TR1.38×→TR+AS1.41×；W8A8 TR1.69×→AS1.89×。收益含attention复用，非量化器独有。

**叙事边界/与本研究关系。** p6把ViDiT W4A8称混精度，与ViDiT正式版p8图像无混精度说明冲突；可能版本/移植设置不同，不能消除差异后跨表排名。

## BinaryAttention: One-Bit QK-Attention for Vision and Diffusion Transformers

[PDF](../papers/pdf/binaryattention_one_bit_qk_attention_for_vision_and_diffusion_transformers_cvpr2026.pdf) · 实际查看 p7,8 · 表4；图5

**设置与对照。** DiT/SiT S/XL，ImageNet256²50K图、250采样步；QK1bit/PV较高精度；A100 kernel；S/XL分别额外训练200K/400K迭代。 对照：FlashAttention2、SageAttention；pretrained初始化；表中Steps列是训练迭代400K/7000K等，不是采样步。

**主结果/指标方向。** DiT-XL CFG1.5 FP FID2.27→2.19但sFID4.60→5.01；CFG1.25 FID3.22→4.26。模型/CFG决定优势，不能说所有设置更好。

**成本。** XL OPs118.6G→115.0G，QK kernel>2×并非整个生成2×；大量QAT训练不免费。

**叙事边界/与本研究关系。** 训练后的极低比特注意力贡献，属于独立H/O slot；不能给I6空间舍入作验证。

## Temporal Feature Matters: A Framework for Diffusion Model Quantization

[PDF](../papers/pdf/temporal_feature_matters_a_framework_for_diffusion_model_quantization_2407_19547v4.pdf) · 实际查看 p18 · 附录表IV–V；图I–II

**设置与对照。** 扩展版Temporal Feature Matters含FLUX.1-schnell COCO T1/T4，W8A8/W4A8；本页FLUX分辨率/样本数未明；手机/Jetson速度属于另一个SD50步模型。 对照：Full precision、Q-Diffusion、TM/CM/DS时间特征维护方案。

**主结果/指标方向。** FLUX T4 W4A8 Q-Diff FID25.82→DS22.87，FP22.51；CLIP31.17→32.45仍低FP33.31。

**成本。** 表V SD50步/batch1 Jetson32bit138.74s→8bit48.68s；不是FLUX速度。

**叙事边界/与本研究关系。** 与TFMQ同方法家族扩展，不能重复计为独立发现；其IEEE模板页眉August2021不代表论文实际年份。

## TerDiT: Ternary Diffusion Models with Transformers

[PDF](../papers/pdf/terdit_ternary_diffusion_models_with_transformers_2405_14854v2.pdf) · 实际查看 p5,7 · 表I–II

**设置与对照。** TerDiT600M/4.2B，ImageNet256²/512²、250采样步CFG1.5；三值weight以2bit打包；A10080GB；QAT训练规模主表给448/604M images。 对照：DiT-XL/2 675M、Large-DiT4.2B及多种生成架构；规模、训练预算并不一致。

**主结果/指标方向。** 256²TerDiT4.2B FID2.42 vs Large-DiT2.10；600M4.34 vs DiT-XL2.27；512²4.2B2.81 vs Large2.52。

**成本。** 256²Large4.2B checkpoint16GB→1.1GB，allocated17027→1919MB，但83s→97s更慢；600M20s vs DiT-XL15s。

**叙事边界/与本研究关系。** 论文明确承认当前部署更慢；存储/内存贡献可以成立，却不能宣传实际加速。

