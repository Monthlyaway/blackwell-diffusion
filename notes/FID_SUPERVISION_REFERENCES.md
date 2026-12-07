# FID 监督与原生 NVFP4 扩散量化

2026-12-06。此笔记核对用户补充的八篇论文，并列出可在本项目中检验的对照。各论文的质量数值沿用作者的参考集、分辨率和采样条件。本项目使用 MJHQ 数据集原图作参考。该数据集由 Midjourney 生成、经筛选、覆盖十个类别，因而在这里优化的是**MJHQ 参考图分布** 的近似程度，不能从该 FID 单独推断人类偏好或自然照片保真度。[MJHQ-30K 数据卡](https://huggingface.co/datasets/playgroundai/MJHQ-30K)

## 八篇论文各自优化什么

| 工作与正式发表 | 模型与精度 | 训练或搜索中实际使用的信号 | 可迁移的实验设计与一手出处 |
| --- | --- | --- | --- |
| Q-DiT，CVPR 2025 | ImageNet DiT-XL/2 的 W4A8、W6A8 等，另有视频 STDiT3 | 式 4–6 直接最小化真实样本与量化生成样本的 FID，视频用 FVD。限制 BitOps。每个图像候选用 500 图估计 FID，ImageNet 结果用 10K 图评测。 | 对逐层组宽做交叉、突变和选择，组宽集合为 32、64、128、192、288。表 4 在 W4A8、100 步配置中，已有分组和动态激活的 FID 为 6.64，增加搜索后为 6.40。原生 NVFP4 固定 16 元素块，适合复用其等预算搜索对照，搜索变量需换成合法数值状态。[CVPR 论文 §§5–6 与表 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Q-DiT_Accurate_Post-Training_Quantization_for_Diffusion_Transformers_CVPR_2025_paper.pdf) |
| FourTune，ICML 2026 | FLUX.1-dev、Qwen-Image 等，冻结原生 NVFP4 主干，W4A4G4 前向/反向配合高精度低秩分支 | 模型承担定制、偏好强化学习、蒸馏三种任务。偏好分支在 FLUX.1-dev 上沿用 SRPO，在 HPDv2 上以 HPSv2.1 作训练 reward。ImageReward 属于该实验的评测指标。 | 数值稳定分支冻结，单独训练 LoRA。评价 FID 驱动的低秩修正时，应匹配可训练参数、部署的物理 rank 和在线 kernel 数量。论文的训练吞吐倍率不能计入本项目的单图推理加速。[ICML 论文 §3、§4 与表 3](https://proceedings.mlr.press/v306/xue26i.html) |
| Q-Sched，ICML 2026 | 少步 FLUX.1-schnell、SDXL-Turbo 等，实验包含 W4A8、W8A8 | JAQ 将文本图像匹配分数与纯图像质量分数加权，固定权重后搜索 scheduler 更新系数。论文比较 grid search、OnePlusOne、NGOpt。 | 可将 scheduler 单独列为强控制。同样步数、生成次数和搜索范围下，比较任务分数与 FID 选择。BF16 同预算搜索可估计其中可泛化到未量化模型的收益。[ICML 论文算法 1、式 5 与表 5](https://proceedings.mlr.press/v306/frumkin26a.html) |
| AccuQuant，NeurIPS 2025 | 多种扩散模型，含 W4A8 | 从同一窗口起点出发，浮点与量化模型各自走多个去噪步，最小化输出差异。以近似梯度减少对窗口中间激活的保留，并优化量化参数。文中 FID2FP32 使用浮点生成分布作参考。 | 对同一候选与 prompt/seed 同时比较层输出误差、一步预测误差、双轨短窗口终点误差与相对 MJHQ 参考集的特征分布偏移，从而检验误差经时间传播的解释力。[NeurIPS 论文 §3–4](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9f8265edac41c4f8b4445b0d0cb83b80-Abstract-Conference.html) |
| EfficientDM，ICLR 2024 | 低比特扩散模型，含 W4A8 | 式 7 用浮点模型从噪声得到的同一状态输入 teacher/student，优化两者单步去噪输出的 MSE。量化感知 LoRA、随层尺度调整的优化与时间感知激活尺度支撑蒸馏。 | 固定 student 的权重参数化和校准覆盖，在同一 teacher 状态比较一步 MSE 目标，并与自由运行的轨迹目标比较。两者的输入分布与监督位置都应留痕。[ICLR 论文 §4 与式 7](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4494939e203ae3bce9c32512c21a352d-Abstract-Conference.html) |
| Representation Fréchet Loss for Visual Generation，NeurIPS 2026 poster | 视觉生成器后训练，研究一步或多步到一步以及文本条件生成 | 在固定表征内直接反传 FD。大特征队列或一、二阶统计的 EMA 提供总体矩，小 batch 当前特征提供梯度。Inception 空间对应 FID。其他表征构成其他 FD。 | 可分别检验“用较大总体估计分布目标”和“反传更新权重”。在单卡上先用前者配合离散候选比较即可实测。论文报告不同表征的排序会分离，可用配对 CLIP、ImageReward 和图像检查呈现取舍。[会议记录](https://neurips.cc/virtual/2026/poster/154990) · [论文 §3.2、§4.1 与附录](https://arxiv.org/html/2604.28190) |
| Optimizing Visual Generative Models via Distribution-wise Rewards，ICML 2026 | SiT、EDM2 等生成器 | 将生成参考库中同类子集替换为新样本，相对真实集计算替换后整库的负 FID，每个替换子集共享 reward。论文用策略梯度更新，另有用 RL 优化模型合并系数的实验。 | 同一组提示词/种子在基线与候选之间成对替换，可固定类别组成，低成本筛查方向。其目标对应“旧库＋新子集”的混合分布，需要用全候选独立生成检验排序。论文检查过库大小与替换数，5,000/50 只是作者设置中的选择。[ICML 论文图 2 与 §4–5](https://proceedings.mlr.press/v306/li26hw.html) |
| Directly Fine-Tuning Diffusion Models on Differentiable Rewards（DRaFT），ICLR 2024 | Stable Diffusion 1.4 | 原版用可微图像 reward 对整个采样链求导。DRaFT-K 截断至最后 K 步，DRaFT-LV 降低 K=1 时的梯度方差。使用 LoRA 和梯度检查点。 | 若推进可微分布损失，可在相同 LoRA 预算比较 K=1 与较长窗口，并验证适配器更新后的原生前向。DRaFT 的示例 reward 为偏好/美学等单图信号。[会议记录](https://iclr.cc/virtual/2024/poster/19564) · [论文 §3](https://arxiv.org/html/2309.17400v2) |

## 在本仓库如何区分方法增益

当前冻结 MJHQ5000 的 FLUX.1-schnell 自定义 SVD 与 I3 分别为 18.5167 和 19.0353，原生延迟分别为 0.7455 和 0.7465 秒。SANA 的同类比较分别为 16.0071 和 15.8872、0.8499 和 0.8519 秒。两组的 FID 移动方向相反。这个现象支持逐模型检验“层内输出误差的改善能否传到生成特征”，不能单靠局部误差给不同模型指定同一候选。[冻结评测与计时](../results/reports/final5000/report.md)

以下为可执行的实验提案。样本规模是预算示例，需以实际独立清单、运行时间和精度核查记录为准。

1. **用相同候选隔离监督信号。** 先从已有原生 SVD、I3 及同 rank 的混合权重配置中选小规模固定集合，按模型固定权重作用范围、激活策略、步数、scheduler 和物理 rank。对旧 search 图片按完全重叠的 prompt/seed 交集提取 clean-fid 2048 维 Inception 特征。分别按层 MSE、ImageReward 和对参考图的 FID 排序，共用同一组生成调用，报告候选数、每种选择规则的胜者以及在另一批 prompt 上的排序变化。多个候选只有前 32 张时，先作排序可行性分析。后续所有方法用同例数并在预先固定的新增提示词上复验。[本地特征实现](../src/blackwell_quant/evaluation.py)
2. **在基线生成库上检验部分替换。** 从未用池建立按十类别分层的非测试集合。基线生成一份特征库，例如 2,560 张，另存同集合的 MJHQ 参考图特征。对每个原生候选，只在同一批 128 个位置替换基线特征，得到混合库 FID 相对基线的改变量。保存编号、被替换位置、全库一阶和与外积和，按替换后的总样本数计算均值与无偏协方差。依次做原位基线替换（应为零）、打乱替换顺序（应不变）、全库替换与原 FID 函数对照（应数值相符）。固定评价预算比较仅用这 128 张的 FID、替换库得分与层 MSE，要点是它们能否预测独立完整候选 FID 的方向。替换比例、初始生成库、所用表征都随结果公开，混合库分数单列。
3. **建立可追踪的误差链。** 在诊断集的同一 prompt/seed 上保留权重量化块的 E2M1 码、E4M3 scale、激活幅度分位数，以及有标签时步的输出残差范数与方向。记录走 teacher 状态时的单步残差和分别走自由轨迹后的 latent 差，再记录最终 Inception 特征相对基线的差异。以 prompt 为重采样单位，分别估计同一步或层内的条件关系和跨配置排序。类别分层，聚合相关性附样本量。固定图像类别与噪声并复现所选扰动后，才能判断它改变 FID 的均值项、协方差项或两者。每张图贡献的是一个特征向量，FID 由整组定义。
4. **保持部署路径和比较预算一致。** 若误差集中于少数模块且相应特征变化可预测，候选可仅切换这些模块的合法 E4M3 scale/E2M1 码或匹配 rank 的低秩状态，沿用原生线性内核。上一条诊断若指向少步去噪的系统性偏差，则比较固定权重下的低维 scheduler 修正，同样给 BF16 和原生 SVD 搜索预算。把候选生成图数、搜索 GPU 时间与部署时每张图的延迟分开报告。若尝试 FD-loss/DRaFT-K 式梯度，先核对连续图像预处理与当前 clean-resize/PNG 评分路径的特征差、低秩参数的有限差分、原生前向与用于反传的前向差。部署结果仍在实际原生 CUDA 输出上测量。
5. **给 FID 差留独立检验。** 历史冻结的 SANA/FLUX 结果可形成新假设。新实验的候选、排序规则、报告集与 seed 应在读取新报告集前固定。本地库存审计已排除历史清单后得到 24,545 条词面去重 MJHQ 提示词。可从中安排互斥的校准、选择、确认及报告样本。正式结果用双方完整生成的同协议 clean-FID，附同提示词和种子的配对不确定性或独立重复、偏好和保真度、专门计时的中位单图延迟。小样本全维协方差秩最多为样本数减一，要保留候选排序的不确定性。任何降维、收缩或部分替换的筛选分数应同时给定义与配置。[数据审计](NEXT_ROUND_DATA_READINESS.md) · [冻结评估协议](evaluation.md)

已有工作已经涵盖使用真实集 FID 搜量化配置、使用特征总体矩反传、用替换子集提供负 FID 奖励，以及用去噪轨迹做校准。本项目能进一步检验的是在 **固定原生 NVFP4 计算成本** 下，哪种可部署的量化改动经过何种轨迹误差改变最终生成分布，以及这种预测在另一批图上是否成立。

2026-12-07 核查外部对照时，FourTune 项目页的 Code 链接为页内锚点 `#`，页面没有给出可直接用于本协议的发布权重。Black Forest Labs 发布了单独的 FLUX.1-dev-NVFP4 变体，Hub 元数据列出 `flux1-dev-nvfp4.safetensors`，版本 `588e35a2695d26d86f6e2e3b5048859c7d81651e`。本机经现有凭据请求该文件返回 HTTP 401 / GatedRepo。当前实际可用的 dev 原生对照为 MIT Han Lab 的 Nunchaku NVFP4 rank32；图表中分别注明发布者和实现。[FourTune 项目](https://hanlab.mit.edu/projects/fourtune) · [BFL NVFP4 权重](https://huggingface.co/black-forest-labs/FLUX.1-dev-NVFP4) · [Nunchaku 权重](https://huggingface.co/mit-han-lab/nunchaku-flux.1-dev)

2026-12-08 再查 FourTune 通用偏好模型。项目页的 Code 仍指向 `#`，Hugging Face 论文条目关联模型数为 0，Hub 按 FourTune 检索模型也返回空列表。本次公开核查未取得作者训练的 FLUX.1-dev 通用偏好权重或适配器，因而没有该方法在本机 Nunchaku SM120 上的 MJHQ FID 和推理延迟。论文表 1 是主体、身份和风格定制，表 3 是通用 SRPO 偏好评测；表 2 的 15.50 和 6.70 分别是四步 π-Flow 学生对教师生成图的 HPSv2 和 COCO-10k Teacher-FID。现有 50 步 MJHQ dev 对照使用另行发布的 Nunchaku SVDQuant rank32 权重。[作者项目页](https://hanlab.mit.edu/projects/fourtune) · [Hub 论文条目](https://huggingface.co/papers/2607.05711) · [ICML 论文表 1–3](https://proceedings.mlr.press/v306/xue26i.html) · [本机使用的 Nunchaku 版本](https://huggingface.co/nunchaku-tech/nunchaku-flux.1-dev/tree/1a3d3f78b545e33a0897da2101150292ebbd158a)
