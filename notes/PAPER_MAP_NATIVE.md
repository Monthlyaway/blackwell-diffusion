# 原生 FP4 相关论文证据地图

更新：2026-12-06。范围：SVDQuant、FourTune、OCGQuant、ARCQuant、Bridging the Gap、SageAttention3。本轮仅 CPU 阅读本地论文与 `IDEA_EVIDENCE_INDEX.md`，未运行 GPU、未读正在进行的测试结果、未修改实验代码。所有页码是 **PDF 从 1 开始的物理页码**。已使用 Poppler 渲染并实际 `view_image` 查看下列证据页；并非只读摘要。结构化摘录见 [JSON](paper_map_native_evidence.json)。

阅读等级：以下六篇均完成方法、主实验、相关成本/消融的**定向精读**；不声明已逐页深读全部证明、参考文献、生成样例与补充任务。缺失条件以“未明确报告/本轮未找到”保留，不以仓库默认值补齐。I1–I7 仅指 [既有索引](IDEA_EVIDENCE_INDEX.md) 的图像 DiT 原生 NVFP4 七项。

## 1. SVDQuant

实际标题 **SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models**，首页是复数 *Components*，目录是单数 *Component*。来源为本地 ICLR 2025 28 页版本：[PDF](../papers/pdf/svdquant_absorbing_outliers_by_low_rank_component_for_4_bit_diffusion_models_iclr2025.pdf)。已看图页：[p1](paper_map/native/svdquant_p01.png)、[p8 表1](paper_map/native/svdquant_p08.png)、[p9 图7–8](paper_map/native/svdquant_p09.png)、[p25 表3](paper_map/native/svdquant_p25.png)。另文本精读 p4–7、p18–19、p27。

**方法与条件。** p5–6：先 smoothing 将 activation outlier 转移到权重，再做高精度低秩分解 `W_hat=L1L2+R`；输出为高精度 `X_hat L1L2` 加低比特 `Q(X_hat)Q(R)`。SVD 首先最小化残差 Frobenius norm，随后迭代分解 `W-Q(R)`，选误差最小结果。p19：W4A4 rank32；INT4 group64、FP16 scale；NVFP4 group16、FP8 scale；残差权重用 GPTQ。W8A8 rank16、activation per-token/weight per-channel。FLUX 的 adaptive-normalization linear 输入保留 16 bit；其他模型 cross-attention K/V 保留 16 bit，不能写成所有线性层毫无例外 W4A4。

模型：FLUX.1-dev/schnell 12B，分别 50/4 步；PixArt-Σ 600M 20 步；SANA-1.6B 20 步；SDXL 2.6B 30 步、Turbo 4 步。p7/p18–19：校准来自 COCO Captions，评价 MJHQ-30K、sDCI 各随机 5,000 prompts。正文写作“COCO Captions 2024”，引用是 Chen 2015；不静默改成确定年份。已查实验段未找到校准 prompt 总数、统一生成分辨率、各模型校准总 wall-clock。

**主表数字。** p8 表1，下表固定顺序为 `FID↓ / IR↑ / LPIPS↓ / PSNR↑`；LPIPS、PSNR 对各方法自己的全精度参考。

| 模型/步数 | 配置 | MJHQ 5k | sDCI 5k |
| --- | --- | --- | --- |
| FLUX-dev / 50 | BF16 | 20.3 / .953 / – / – | 24.8 / 1.02 / – / – |
| 同上 | NF4 W4A16 | 20.6 / .910 / .272 / 19.5 | 24.9 / .986 / .292 / 18.2 |
| 同上 | SVD NVFP4 | 20.4 / .937 / .208 / 21.4 | 24.7 / 1.01 / .218 / 20.2 |
| FLUX-schnell / 4 | BF16 | 19.2 / .938 / – / – | 20.8 / .932 / – / – |
| 同上 | SVD NVFP4 | 19.0 / .968 / .227 / 19.0 | 20.5 / .979 / .226 / 18.1 |
| PixArt-Σ / 20 | FP16 | 16.6 / .944 / – / – | 24.8 / .966 / – / – |
| 同上 | ViDiT-Q INT W4A8 | 37.3 / .573 / .611 / 12.0 | 40.6 / .600 / .629 / 11.2 |
| 同上 | SVD INT W4A4 | 19.2 / .878 / .323 / 17.6 | 25.9 / .918 / .352 / 16.5 |
| 同上 | SVD NVFP4 | 16.6 / .940 / .271 / 18.5 | 22.9 / .971 / .298 / 17.2 |
| SANA-1.6B / 20 | BF16 | 20.6 / .952 / – / – | 29.9 / .847 / – / – |
| 同上 | NVFP4 RTN | 19.7 / .932 / .237 / 17.3 | 29.0 / .829 / .265 / 15.6 |
| 同上 | SVD NVFP4 | 20.0 / .955 / .177 / 19.0 | 29.3 / .846 / .196 / 17.3 |

**强控制与反例。** p25 表3 的 NVFP4：FLUX-dev 无低秩+GPTQ 为 IR .936/LPIPS .204/PSNR21.5，低秩+GPTQ 为 .937/.208/21.4；不能称低秩在每个指标均胜。PixArt 低秩 RTN .945/.290/18.0，低秩 GPTQ .940/.271/18.5；SANA 对应 .957/.188/18.7 与 .955/.177/19.0。这直接显示保真度提升不必提高 IR。表1 的 FLUX-schnell BF16 IR=.938，但图7和表3写 .968；正文 p8“dev IR 超 BF16”也不吻合表1 .937<.953。引用时按具体表定位，不能混成同一基线。

**真实成本与公平边界。** p9 图8：FLUX model size 22.2→6.1 GiB（低秩约 .3 GiB）；DiT inference memory 24.4→6.9 GiB。单步桌面4090 BF16/NF4/INT4=657/660/218 ms；笔记本4090=4382/1320/433 ms；桌面5090 BF16/NF4/NVFP4=484/496/162 ms。笔记本 10.1× 单步加速包含去掉 CPU offload；首页 25 步 E2E 111.7→12.9 s（8.7×）还包含 text encoder/VAE，与主表 dev 50 步和单步测量不同。p27 表4 caption 写 desktop、正文写 laptop，应以数值对应并标注矛盾。p6–7 融合 quantize/down 与 GEMM/up，把低秩额外访存降低至约5–10% latency；不能用“低 rank FLOPs 很少”代替融合实现。ViDiT-Q 的 FP16 checkpoint 有差别，作者明确相似度对其各自参考。NVFP4 vs INT4 同时改变格式和 group size。

**I1–I7。** I1 的直接结构基线，I1 新增的是 activation/error 二阶矩加权低秩目标，不是首次发明低秩保护。I2 与 GPTQ 残差优化存在近邻，但 I2 使用真实 `Xq` 对 reference `XR` 的 activation-error 补偿目标有区别，须在相同 rank/smoothing/native packing 下比较。I3 的输出 MSE 选 scale/smoothing 不是从零开始的新思想；本篇搜索的是 smoothing α，未给出本项目 E4M3 五点坐标 scale 搜索。I4–I6 无直接对应证明。I7 的重要先验是 LPIPS/PSNR 与 IR 排名可分离；论文报告多指标不等于实现独立验证集上的配置选择。

## 2. FourTune

实际标题 **FourTune: Towards Fully 4-Bit Efficient Post-Training for Diffusion Models**；本地 ICML2026 13页版本：[PDF](../papers/pdf/fourtune_towards_fully_4_bit_efficient_post_training_for_diffusion_models_icml2026.pdf)。已看 [p1 图1](paper_map/native/fourtune_p01.png)、[p6 表1–3](paper_map/native/fourtune_p06.png)、[p8 表4–5/图8–9](paper_map/native/fourtune_p08.png)；文本精读 p3–7、p12–13。

**方法与条件。** p4–5：冻结 NVFP4 backbone + 冻结高精度 SVD stabilizer + 可训练 LoRA，前后向 backbone GEMM 均 W4A4G4；不是零训练 PTQ。16×16 weight block quantization 支持转置后的低比特 backward；LoRA/MLP 融合减少访存。Customization：FLUX-dev12B、Qwen-Image20B，LoRA r64，与基线相同超参；identity/style/subject 三类，每类5 concepts、每concept5训练 prompt-image pairs（p12）。RL：FLUX-dev，SRPO/HPDv2/HPSv2.1 reward。Distillation：π-Flow、FLUX-dev→4 NFE student、data-free，测试 HPSv2 prompts 与 COCO-10k。硬件实验平台8×RTX5090/8×PRO6000，速度报告包含单卡测试。图1明确 customization batch1、1024²；不能把该条件自动外推到所有表。论文未完整列出三任务的优化总步数、全部学习率、稳定器 rank、预处理/校准总时长。

**主表。** p6 表1 FLUX identity（similarity/image quality/diversity/prompt following）：BF16 LoRA `.771/33.49/.577/.941`；FP8 LoRA `.783/30.70/.532/.912`；NF4 QLoRA `.780/32.27/.530/.929`；FourTune `.783/34.77/.570/.913`。Qwen identity BF16 `.601/24.54/.742/.998`，FourTune `.612/24.40/.695/.995`，不是全指标一致改善。

| p6 表2，4步蒸馏 | HPSv2：Teacher-FID / CLIP / HPSv2.1 | COCO-10k：Teacher-FID / CLIP / HPSv2.1 |
| --- | --- | --- |
| BF16 LoRA | 15.50 / .288 / .316 | 5.90 / .269 / .311 |
| NF4 QLoRA | 15.51 / .287 / .310 | 6.30 / .269 / .307 |
| SparseLoRA | 202.51 / .261 / .245 | 75.45 / .264 / .238 |
| FourTune W4A4G4 | 15.50 / .283 / .317 | 6.70 / .266 / .310 |

p6 表3 RL（Aes/PickScore/IR/SGP-HPS）：base `6.0135/.2300/1.1189/.0015`；BF16 full finetune `6.3447/.2316/1.0209/.0029`；BF16 LoRA `6.1832/.2307/1.0735/.0020`；FourTune `6.3119/.2308/1.0152/.0027`。SRPO优于某个 reward 并不保证 IR 增加。p8 表5，FLUX-dev/MJHQ5k：1×16 group vs16×16 block 的 LPIPS `.203→.227`、PSNR `21.5→20.4`，存在可见数值代价。

**成本。** 图9 单RTX5090 DiT training step：BF16 1541.0 ms；4-bit无融合1233.8；加LoRA融合676.7；加MLP融合612.4，最终2.52×。图1 E2E step BF16/NF4/FourTune=1.95/2.40/.86s，2.27×/2.79×。p7 PRO6000 .66s，分别2.18×/2.85×。图1内存26.95→12.00GB（2.25×），p7正文则29.35→14.51GB（2.02×）；当前 PDF 未解释差异，必须并列标注，不能任选较大倍数。图8 stabilizer 消融显示无稳定器训练约300步后梯度爆炸，支持训练稳定性而非 I1 零训练生成质量。

**I1–I7。** I1 与其低秩 stabilizer 重叠结构，但 FourTune不做 error-aware低秩方向优化；I2–I3不是该文主机制；16×16 block不是 I4 的 token/group outer scale，更不是 I6 2×2空间协调舍入。I7 与RL后的真实图像评价相关，却是连续训练任务/不同reward，而本项目是冻结有限候选按IR选配置。可借用融合成本分析，不应把训练质量当PTQ控制。

## 3. OCGQuant

实际标题 **OCGQuant: Outlier-Companion Grouping for NVFP4 Quantization**，本地18页arXiv稿：[PDF](../papers/pdf/ocgquant_outlier_companion_grouping_for_nvfp4_quantization_2609_00066.pdf)。已看 [p6 表1–2/图4](paper_map/native/ocgquant_p06.png)、[p7 图5/表3](paper_map/native/ocgquant_p07.png)、[p16 表8–10](paper_map/native/ocgquant_p16.png)；文本精读 p3–8、p15–17。仅LLM，无扩散模型/分辨率/denoising步数结果。

**方法。** p4–5：通道 RMS 排序，每个outlier配15个当前最小RMS companions，`r_outlier² - Σ r_reference_companion² > 0` 才继续；其余通道保持原相对顺序。固定共同 permutation 同时用于X和W；权重在重排空间用GPTQ。它不是“把相近幅值聚到一起”的magnitude排序，也不是outlier事件共现/时间轨迹聚类。上线融合 RMSNorm+reorder+NVFP4 quantize，连续组 fast path，避免单独materialize重排tensor。

**条件。** p5：RTX5090真实NVFP4；WikiText2 train随机128×2048校准；WikiText2 test PPL，LM-Eval六项zero-shot，Llama3.2-3B-Instruct另有5-shot MMLU/8-shot CoT GSM8K。模型Llama3.2-3B、3.1-8B、Qwen3-1.7B/8B/32B。量化group16原生；p8其他group8/32/64为pseudo-quantization。

| p6 表1 WikiText2 PPL↓ | Llama3.2-3B | Llama3.1-8B | Qwen3-1.7B | Qwen3-8B | Qwen3-32B |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 7.81 | 6.24 | 16.67 | 9.72 | 7.60 |
| NVFP4 RTN | 8.62 | 6.95 | 19.25 | 10.07 | 8.01 |
| GPTQ | 10.48 | 6.79 | 18.46 | 10.10 | 7.86 |
| MR-GPTQ | 8.50 | 6.86 | 18.70 | 10.27 | 7.96 |
| ARCQuant | 8.54 | 6.87 | 17.45 | 10.35 | 7.90 |
| OCGQuant | 8.37 | 6.75 | 16.71 | 9.90 | 7.82 |

p6 表2 六任务均值（Llama3B/8B/Qwen1.7B/8B）：FP16 `68.75/75.42/62.29/73.53`；RTN `66.16/72.65/56.82/71.73`；OCGQuant `67.12/73.54/58.63/72.56`。图4 MMLU RTN/ARC/OCG=`56.66/56.83/56.96`，GSM8K=`71.65/71.87/73.69`。p7 表3：Llama3B RTN8.62、单OCG8.63、单GPTQ10.48、组合8.37；Qwen1.7B 19.25/17.18/18.46/16.71，提示组合协同和模型依赖，不能把全部收益归于排列。

**离线与在线成本。** p16 表8 Llama8B RMS43.52s+companion .55s+reorder1.97s+GPTQ248.55s=294.59s；Qwen8B45.04+.89+4.52+250.44=300.89s。作者称“additional offline cost”，不是已包含下载/加载/序列化的完整端到端校准耗时。表9 Llama8B seq2048 batch1 FP16/RTN/ARC/OCG=11973/20752/18457/20159 tokens/s；batch16=11556/26838/22784/26439。表10 decode峰值batch1=15.33/6.02/6.86/6.02GB；batch16=19.83/10.52/11.36/10.52。全部HF Transformers替换linear，自定义kernel，全部FlashInfer attention；RTN补齐同边界RMSNorm+quantize融合；prefill与已有2048 KV后生成128 tokens的decode分开测；warmup5、repeat5均值。OCG相对fused RTN吞吐损失约1.5–2.9%，相对FP16 1.68–2.29×。

**I1–I7。** I5高度近邻：共同NVFP4组组成自由度，但具体配对/停止准则不同。现有I5负结果不能排除OCG。它也未证明diffusion时序分布下RMS稳定，不能直接导出I5新方向有效。I2有GPTQ权重补偿部分重叠，但不是显式学习吸收activation误差的本项目目标。I3固定scale编码而非五点scale搜索；I4/I6无直接证据；I7仅最终任务报告，不是生成指标选择器。

## 4. ARCQuant

实际标题 **ARCQuant: Boosting NVFP4 Quantization with Augmented Residual Channels for LLMs**，本地15页arXiv稿：[PDF](../papers/pdf/arcquant_boosting_nvfp4_quantization_with_augmented_residual_channels_for_llms_2601_07475.pdf)。已看 [p6 表1](paper_map/native/arcquant_p06.png)、[p7 表2–3](paper_map/native/arcquant_p07.png)、[p8 图6–8/表4](paper_map/native/arcquant_p08.png)、[p12 表5](paper_map/native/arcquant_p12.png)；文本精读p3–9、p12–13。LLM方法，无图像步数/分辨率。

**机制。** p4–5：按activation绝对最大值重排，阈值 `τ=2^-3 M` 确定需要补偿的S个outlier channels。在线量化X，计算这些channel的残差 `Ro=Xo-Q(Xo)`，再量化残差；权重复制对应量化outlier列，拼接成K+S归约维度，使一次标准NVFP4 GEMM同时计算 `Q(X)Q(W)^T + Q(Ro)Q(Wo)^T`。没有额外BF16 residual GEMM，不等于无成本：多了S列和在线残差。融合RMSNorm、reorder、主量化、residual量化；weights为RTN，不是GPTQ（p9局限明确）。

**条件。** 校准WikiText2随机128×2048，seed0；硬件RTX5090、RTXPRO6000。主模型Llama3.1-8B、Qwen2.5-7B/32B及Coder/Math7B。p6表1混有原配置INT/mixed baselines；FlatQuant、Atom未转为NVFP4，不能把它解释为同格式算法消融。p7表2才是同NVFP4的RTN/Smooth/QuaRot/ARC比较。

| p6–7，零样本均值↑ / WikiText2 PPL↓ / MMLU5-shot↑ | Llama3.1-8B | Qwen2.5-7B | Qwen2.5-32B |
| --- | --- | --- | --- |
| FP16 | 72.56 / 6.24 / 65.15 | 70.97 / 6.85 / 74.16 | 74.82 / 5.02 / 83.26 |
| W4A8 RTN（MXFP4/MXFP8） | 70.59 / 7.07 / 61.08 | 69.15 / 7.44 / 71.88 | 75.00 / 5.41 / 82.57 |
| NVFP4 RTN（表2） | 70.45 / 6.95 / 61.64 | 69.43 / 7.29 / 72.06 | 未列 |
| ARCQuant | 70.90 / 6.87 / 62.61 | 70.28 / 7.28 / 72.84 | 74.80 / 5.38 / 82.61 |

零样本均值来自ARC-C/HellaSwag/LAMBADA/PIQA/Wino五项，与OCG六项均值不同，不能横比。p7 表3 Coder7B pass@1：FP16 HumanEval/HE+/MBPP/MBPP+=84.1/79.9/80.4/67.2，ARC=86.0/79.3/79.9/68.3，有正负变化。

**成本。** p12表5 PRO6000：Llama8B calibration79.84s、quant9.15s、model4.75GB；Qwen7B89.66s/9.38s/4.24GB；Qwen32B176.44s/43.89s/19.57GB，未把model memory当runtime峰值。p8图6 seq2048：RTX5090 batch4 Qwen7B速度FP16/NVFP4/ARC=1/3.39/3.23×，memory18.0/6.5/6.7GB；Llama8B=1/3.79/3.48×，18.4/7.3/7.9GB。PRO6000图实际标Qwen14B batch16、32B batch8，不是正文泛称7B。图8 Qwen7B总latency100→104.9%，说明约4.9% compensation开销。表4 vLLM Qwen7B/5090/batch8/generation128：seq1024 total/decode FP16=10756/1195、FP8=16699/1855、ARC=21077/2342 tok/s；seq2048=10203/600、16857/992、21237/1249。表4无同runtime uncompensated NVFP4列，不可用它单独量化compensation开销。

**I1–I7。** I2最相近的是“补偿activation量化误差”的目的，但ARC是逐token在线残差通道扩展，I2是离线权重编码补偿且不加在线分支；I1是高精度低秩子空间而ARC不是低秩。I5重排只为集中要补偿的outlier，与共享scale最优分组目标不同。与I3/I4/I6无直接机制重叠；I7必须另测生成任务。理论NVFP8级误差界仅对选中补偿通道及假设成立，不能写成整模型等价8bit。

## 5. Bridging the Gap / MR-GPTQ / QuTLASS

实际标题 **Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization**，本地35页ICLR2026版本：[PDF](../papers/pdf/bridging_the_gap_between_promise_and_performance_for_microscaling_fp4_quantization_2509_23202.pdf)。已看 [p9表1](paper_map/native/bridging_p09.png)、[p10图5–7](paper_map/native/bridging_p10.png)、[p21表10](paper_map/native/bridging_p21.png)、[p26图11–12](paper_map/native/bridging_p26.png)、[p32表12](paper_map/native/bridging_p32.png)。文本精读p4–10、p21、p26–27，未逐条复核全部理论证明和全部模型附表。

**机制。** p4–6的分布分析假设原始Laplace/旋转后Gaussian，小group/absmax可保护最大值；E4M3 scale比E2M1细使NVFP4 outlier得到较高相对精度。Hadamard可能破坏这种优势，不是无条件“rotation不好”。p7 MR-GPTQ：交替优化tensor/block scales的MSE grids；static activation order先固定原组scales、重排GPTQ处理顺序、最后排回，避免线上重排；micro-Hadamard在线融合quantize/scales。QuTLASS支持SM100/SM120、k16/32/64/128及CUTLASS/FlashInfer，实际cost含旋转/量化/scale计算。

**条件。** p8主表是PyTorch**模拟量化**，Llama3.1-8B-Instruct全linear W4A4；NVFP4 g16、MXFP4 g32；INT4 g32/FP16 scales匹配NVFP4平均位宽。GPTQ/SpinQuant用FineWeb1024 calibration sequences，已查段落未明确sequence length与PTQ总耗时。p9、21才是vLLM真实NVFP4/MXFP4，多模型Llama1/3/8/70B、Qwen3-8/14/32B。QAT另用Tülu3 92,995 samples（10%）与frozen teacher balanced generalized JSD，不应混入PTQ公平成本。

| p9表1，MMLU-CoT / GSM8K / HellaSwag / WinoGrande / Avg / recovery% | 数值 |
| --- | --- |
| FP16 | 72.76 / 85.06 / 80.01 / 77.90 / 78.93 / 100 |
| NVFP4 RTN | 68.26 / 78.39 / 78.15 / 74.11 / 74.73 / 94.67 |
| NVFP4 RTN+HT | 67.41 / 78.01 / 77.31 / 73.48 / 74.05 / 93.82 |
| NVFP4 SmoothQuant | 68.90 / 79.50 / 79.50 / 74.70 / 75.70 / 95.90 |
| NVFP4 GPTQ | 68.85 / 82.60 / 78.26 / 74.51 / 75.72 / 95.92 |
| NVFP4 MR-GPTQ | 69.12 / 80.80 / 78.17 / 75.24 / 75.84 / 96.08 |
| MXFP4 RTN | 62.21 / 67.85 / 73.99 / 73.24 / 69.32 / 87.83 |
| MXFP4 MR-GPTQ | 67.19 / 75.70 / 76.91 / 74.80 / 73.65 / 93.31 |

p8作者估计NVFP4五seed约0.3 average points，top within2std加粗，因此75.70/75.72/75.84不是明确显著排序。p21真实kernel：NVFP4 RTN/GPTQ/MR恢复率 Llama8B=94.8/95.7/95.8%，Qwen3-8B=98.9/98.1/97.4%，Qwen3-32B=99.8/99.5/98.3%；MR不普遍胜RTN。MXFP4 Llama8B=88.1/89.7/93.3%，Qwen8B=93.7/94.1/95.2%。

p32表12 Llama8B多seed：NVFP Had16+MinMax+ActOrder standard95.88±.332、Platinum93.77±1.680；Had16+MSE+ActOrder96.33±.163、96.57±.746；Ident+MSE+DefOrder96.38±.441、94.01±1.053。同一standard近似分数在另一任务集可不同；不能把Platinum当生成质量证据。p27 MXFP4†改写scale exponent grid，需额外硬件/格式解释，不是现行E8M0原生MXFP4。

**成本公平。** p10图5 B200 layer57344×8192的actual相对torch BF16最高约3.6×；p26 RTX5090 Qwen32B layer51200×5120约6×。p10图6 B200/vLLM/Llama70B prompt/decode32/128最高2.2×，p26 RTX5090“近4×”是Qwen8B/Transformers **prefill**，seq32/64/128、batch1–64；不应套到70B decode。p26图12 B200小batch时MR低精度收益很有限，weight-only NVFP4在该区间反而更低latency。模型/框架/batch不同不能从“kernel接近理想峰值”推出图像E2E同倍数。

**I1–I7。** I3强先例：原生FP4 scale/grid MSE优化已存在；项目区别是固定低秩/实际Xq的输出MSE与合法E4M3候选五点坐标更新，需证明相较MR式weight-MSE和GPTQ的额外生成收益。I2同属误差补偿但目标与Xq用法不同。I5需区分GPTQ**处理顺序**（最后排回）与实际NVFP4**分组改变**；static act-order不等于I5。I4不能仅由“NVFP4需要two-level scale”推得token/group outer有效。I1/I6无直接覆盖。I7与task/seed差异相关，但本文无图像指标配置选择。

## 6. SageAttention3

实际标题 **SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-bit Training**，本地31页arXiv稿：[PDF](../papers/pdf/sageattention3_microscaling_fp4_attention_for_inference_and_an_exploration_of_8_bit_training_2505_11594.pdf)。已看 [p6表1](paper_map/native/sageattention3_p06.png)、[p7图4–7/表2](paper_map/native/sageattention3_p07.png)、[p9表4–5](paper_map/native/sageattention3_p09.png)、[p22表16–18](paper_map/native/sageattention3_p22.png)；文本精读p3–9、p19、22。主张范围是attention内 `QK^T`、`PV`，不是整个DiT权重W4A4。

**机制与条件。** p4 NVFP4 E2M1/g16/E4M3而非MXFP4/g32/E8M0；沿用Q/K smoothing。Softmax block的非归一化P在[0,1]，直接scale约[0,.167]；对每行先用FP32 `sP1=rowmax(P)/(448×6)`放大，再NVFP4量化，用sP1恢复输出。这是attention特定分布下online outer scale的直接先例。p5融合online softmax与quantize max/shuffle，并做layout permutation；layout permutation不是I5按统计重组channel。推理GPU5090，训练SageBwd GPU4090；后者为6/7 GEMM INT8，关键`dOV^T`保留FP16，不能称全部FP4训练。

p19：图像在COCO annotations、视频open-sora prompts；已查段落未明确图像prompt数、Flux具体variant、扩散步数、视频帧数及各任务resolution，因此以下结果不能与MJHQ5k直接作差。

| p6表1，CogVideoX真实QKV局部注意力输出 | CosSim↑ | relative L1↓ | RMSE↓ |
| --- | ---: | ---: | ---: |
| MXFP4 | 98.37% | .294 | .994 |
| NVFP4 | 99.52% | .077 | .201 |
| direct P scale | 93.32% | .193 | 1.103 |
| two-level P scale | 99.52% | .077 | .201 |

| p7表2，图像 | FID↓ | sFID↓ | CLIP↑ | IR↑ |
| --- | ---: | ---: | ---: | ---: |
| Flux 16-bit attention | 162.812 | 146.980 | 31.409 | .91 |
| Flux Sage2 8-bit | 163.107 | 146.213 | 31.436 | .90 |
| Flux Sage3 4-bit | 162.121 | 142.839 | 31.450 | .94 |
| SD3.5 16-bit | 166.421 | 146.379 | 31.93 | .93 |
| SD3.5 Sage3 | 166.102 | 145.587 | 32.01 | .92 |

同表 HunyuanVideo 16bit→Sage3：CLIPSIM .1838→.1866，CLIP-T .9993→.9993，VQA-a68.998→70.552，VQA-t78.891→75.440，FScore1.4793→1.232；表列FScore↑，并非全部维度保持/改善。不能仅转述“no measurable loss”。

**速度与训练成本。** p7图4 head_dim128/noncausal/seq8k，Sage3=1038 TOPS，FlashAttention2=214，Sage2约548；4.85×是attention kernel，不是全模型。p9表4：RTX5090 CogVideoX2B original/Sage1/Sage2/Sage3=64/55/46/27s，Hunyuan=489/257/240/164s；全模型约2.37×/2.98×。FlashAttention3在该论文版本仅Hopper可用，不能假装有同5090实测FA3对照。p22表17是理论硬件peak（Sage3 1676 TOPS等），须与1038实测分开。

推理方案无离线训练/校准拟合步骤，但online smoothing/scales不是零cost。SageBwd额外实验p19 fine-tune700steps，lr3e-5、100warmup，batch32(GSM8K)/128(其余)；p9组合SageBwd→Sage3另用1000steps。训练单步Llama1B/8k 2.1→1.9s，16k6.0→5.2s。预训练400M在FineWeb-Edu虽收敛但较慢（p9），不能泛称低比特训练无代价。

**I1–I7。** I4强机制近邻，但对象是attention softmax P的小scale分布，I4对象是linear activation/其outer=unit基线；不能用P的scale失真解释未经测量的一般activation动态范围竞争。I5只共享“排列”词，不同目标；I6没有空间平衡舍入；I1–I3无直接覆盖；I7需真实图像多指标/独立选择验证，注意attention改动可与linear NVFP4组合但文中未验证本项目组合。

## 跨论文对照与尚待证明

| 本项目方向 | 这六篇已建立的近邻 | 本项目应保留的具体区别 | 仍需证据（本轮不运行） |
| --- | --- | --- | --- |
| I1 | SVDQuant/FourTune高精度低秩 | 量化误差/activation二阶矩加权方向 | 同rank、同native路径跨模型生成收益；不是仅层MSE |
| I2 | GPTQ、ARC在线activation residual | 固定低秩/scales的离线合法weight code补偿Xq误差 | 同GPTQ强控制的FID/IR与校准总成本；ARC需另计扩维 |
| I3 | MR-GPTQ tensor/block grid MSE | 实际Xq output MSE、合法E4M3坐标搜索 | 搜索目标与生成指标一致性、独立集收益 |
| I4 | Sage3 softmax P two-level scale | linear activation token/group outer | 测清E4M3下溢/分布机制，融合后端到端成本 |
| I5 | OCG/ARC重排；MR静态GPTQ顺序 | 当前RMS/时序/主方向及joint swap具体准则 | OCG companion在DiT时序是否有效；不能以当前负结果排除 |
| I6 | 本组六篇无直接空间协调舍入证据 | image-only真实2×2 tile相关误差目标 | 频谱/传播机制、原生融合成本、真实生成收益 |
| I7 | 多指标报告、RL、跨seed/task差异 | 冻结候选按IR选、独立生成集验证 | 搜索适应性、指标冲突及质量-延迟前沿 |

同位宽不保证同算法/同成本：native与Q/DQ模拟、group大小、scale格式、保留高精度层、额外rank/通道、KV与attention后端、CPU offload、batch/sequence、训练与校准都须对齐。本轮未读取/判断仓库正在进行的最终测试，亦不根据论文改动任何候选。
