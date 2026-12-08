# Blackwell NVFP4 图像 DiT 实验

## 直接用 FID 选参

四个模型的 FID–Latency 主图按模型、采样步数和图像数量分面。图上各点都使用普通生成流程与实测单图时钟。五项初版原生权重搜索中，四项选中了新权重，两项在留出集保持改善方向，两项反转。各项非零差值的配对 95% 区间均跨零。[主图与全部实测](results/reports/direct_fid/README.md) · [逐项拟合与留出对照](results/reports/direct_fid_transfer_audit_v1/README.md)

FLUX.1-dev 的 50 步确认中，按 256 张训练图对 2,500 张真实图的 FID 选出的前馈增益为 1.0625。另取 256 条提示并换回匹配的真实参考后，它的 FID 为 133.0264，原版单位增益为 131.9816，两者均为 8.466 秒/图。两批生成图改用同一套 2,500 张参考，拟合与确认的增益差仍方向相反。schnell 的 FID 路由迁到 dev 后，读取 dev 文本的路由为 131.6752。去掉填充词元重训，跨模型的路由选择更一致，但两端历史 256 图的 FID 均上升。[dev 交叉参考实验](results/flux_dev/pooled_reference_transfer_v1/README.md) · [冻结路由迁移](results/flux_dev/schnell_policy_transfer_v1/README.md) · [填充词元对照](results/flux/content_expected_fid_v1/README.md)

FLUX.1-schnell 的 Nunchaku Lite 合并原生 Q/K/V 投影后，四步 GEMM 从 1,672 次减到 1,064 次，单图中位时长从 1.0935 降到 1.0562 秒。训练 FID128 从 176.6102 升到 179.0055，按 FID 选型规则保留原版。[同提示生成图与三组计时](results/flux/lite_fused_qkv_fid_v1/README.md)

SANA-1.6B 用 FID80 选出的半幅融合偏置，在统一 MJHQ5000 上取得 **FID5000 15.9794、0.5576 秒/图**。同后端零偏置为 **16.0513、0.5591 秒/图**，第三方原发行版为 **15.9903、0.5609 秒/图**。半幅减零偏置的配对差为 **−0.0719 [−0.1778, +0.0340]**，半幅减原发行版为 **−0.0108 [−0.0800, +0.0583]**。重编译两臂同场延迟比为 0.9972，原发行版单独计时。单张 RTX 5090、1024×1024、20 步、batch 1，各臂 160/200 个逻辑投影使用原生 NVFP4。当前区间仍包含零。[三臂终评与特征](results/sana/exact_bias_final5000_v1/README.md) · [FID–Latency 主图](results/reports/direct_fid/fid_latency_main.png)

在 FLUX.1-dev 上，逐条替换实际生成图并重算完整 FID，用替换前后的分数差训练文本条件预测器，决定是否给前馈增益乘 1.0625。128 条提示的四折交叉拟合相对最佳静态端点降低了 0.4680 FID（2,500 张固定参考图）。将这个规则冻结并迁移到 FLUX.1-schnell，独立于拟合的 256 条提示得到 **135.6145 FID**。在 schnell 上重新拟合的动态规则为 **135.2871**，固定高增益为 **134.6823**。同一提示的 pooled CLIP 向量在两个模型上逐值相同，但两模型的单图替换 FID 标签秩相关只有 0.135。这组对比按提示选用已有原生端点的实图，每条提示一张。动态部署的延迟另行测量。[dev 训练与选择](results/flux_dev/prompt_gain_fid_v1/README.md) · [schnell 图像 FID、配对区间与复算](results/flux/prompt_gain_transfer_v1/README.md)

在 FLUX.1-schnell 上，以离散路由实际选出的整组 PNG 的期望 FID 为训练损失，冻结后的路由在历史 256 图开发面板取得 **134.1641**，旧 T5 路由为 **134.5696**，固定高增益为 **134.6823**。新路由减固定高增益的配对 95% 区间为 **[−2.3031, +1.2666]**。把第二次同种子原生渲染也纳入训练，另一组 128 图的 FID 降低 0.1880，256 图的 FID 升高 0.3977。直接在折外图像上选择硬阈值也出现相反方向；将阈值选择放进内层交叉验证后，平均 FID 相对零阈值升高 0.9382。独立 2,000 条提示的主规则已在比较前冻结。上列路由成绩复用实际端点 PNG，普通部署的质量和延迟按各自收据报告。[直接 FID 训练](results/flux/policy_expected_fid_exploratory_v1/README.md) · [重复生成对照](results/flux/repeat_expected_fid_v1/README.md) · [硬阈值嵌套验证](results/flux/hard_threshold_fid_v1/README.md)

同一训练目标换用 T5 条件后，两种 FLUX 的选择不同。schnell 选出按提示切换增益的规则，在 256 条留出提示上得到 **FID256 134.5696**，固定高增益为 **134.6823**，官方 Nunchaku 为 **135.7229**。动态减固定高增益的配对差为 **−0.1127 [−1.9547, +1.7293]**。此次按冻结规则从真实生成的端点 PNG 选图，该面板此前用于静态端点和 CLIP 规则评测。dev 的 T5 规则在四折训练比较中选回固定高增益，schnell 的单卡普通端到端中位延迟现已实测为动态 0.7898、单位增益 0.7874、固定高增益 0.7857 秒/图，动态时钟包含安装权重。独立 2,000 图协议要求对动态分支重新逐图执行原生推理。[原始交错计时](results/flux/context_gain_confirm2000_v1/native_timing.json) · [FID2000 协议](results/flux/context_gain_confirm2000_v1/intent.json) · [逐提示路由、配对比较与可复算特征](results/reports/flux_context_gain_fid_v1/README.md)

SANA-1.6B 把图像 FID 的导数经 Inception、解码器和求解器传到末步速度及实际 BF16 输出权重。逐通道速度、常量速度偏移、物理输出头分别将训练 FID120 降低 **0.7726、0.0193、1.3206**。冻结后，在与训练互斥的同一组 400 条提示上各自运行完整 20 步，相对同场发行版的 ΔFID400 分别为 **+0.4116、+0.0753、+0.3360**；三组的配对近似 95% 区间均覆盖零。三次独立发行版生成在固定提示、种子及同一真实参考特征下达到 **104.8679、105.4670、105.0864**。增加训练背景和独立真实参考后，输出头图像特征导数与配对 FID120 导数的余弦为 **0.3580**。两套目标在同一批训练图中选出不同物理权重。[速度及 BF16 对照](results/sana/mjhq_channel_gradient_v1/holdout_report.md) · [两折选型及延迟图](results/sana/mjhq_channel_crossfit_v1/fid_latency400.png) · [加性偏移](results/sana/terminal_offset_fid_v1/README.md) · [物理输出头](results/sana/physical_head_fid_v1/README.md) · [三次发行版复测](results/sana/repeated_stock400_v1/README.md) · [扩大训练分布](results/sana/anchored_physical_head_v1/README.md)

FLUX.1-schnell 的原始 Nunchaku 与公开 Lite 转换版在相同四步、种子、BF16 文本嵌入、MJHQ256 上的质量和延迟分别为 **135.7229、0.7852 秒/图**与 **134.8692、1.0967 秒/图**。Lite 减原始版的配对 ΔFID 为 **−0.8537 [−4.2737, +2.5663]**。运行环境各自匹配公开权重和原生内核，中位耗时比为 1.3966。[公开基线对照与特征](results/flux/nunchaku_lite_public_v1/README.md)

PixArt-Σ 在统一 MJHQ 终评上完成了三套部署，各生成 5,000 张图。用独立 FID200 从五套权重中选出的半幅文本 K/V 更新取得 **FID5000 16.9658、1.5377 秒/图**。原生 SVD32 为 **16.9883、1.5283 秒/图**，文本 K/V 保留 BF16 的混合精度对照为 **16.8969、1.5307 秒/图**。半幅减 SVD32 的配对差为 **−0.0226**，十个分层删组的近似 95% 区间为 **[−0.2434, +0.1982]**。开发集上观察到的差值在终评中缩小，现有数据不足以判定半幅修正稳定优于 SVD32。[终评、特征与独立复算](results/pixart/masked_kv_final5000_v1/README.md) · [FID–Latency 主图](results/reports/direct_fid/fid_latency_main.png)

在两批共 1,200 条互不重叠的留出提示词上，PixArt-Σ 的半幅 K/V 更新取得 **FID1200 49.6651**，相同原生内核的 SVD32 为 **49.8284**。这组权重由另 200 条提示词的图像 FID 选出。合并两批已发表的图像后，配对差为 **−0.1633 [−0.8660, +0.5394]**。半幅模型在两次同场测量中为 1.5261、1.5162 秒/图，SVD32 分别为 1.5328、1.5244 秒/图。[合并结果、两组独立计时和复算命令](results/pixart/masked_kv_pooled_holdout1200_v1/README.md) · [四模型 FID–Latency 主图](results/reports/direct_fid/fid_latency_main.png)

SANA 公开 NVFP4 权重的 20 个自注意力输出偏置可以在原生融合内核中恢复。在强度 0、0.5 和 1 之间，图像 FID80 选中 0.5。独立于搜索的 400 条提示词上，半幅和同后端零偏置分别得到 **FID400 102.8588 和 103.4805**，中位延迟均为 **0.5601 秒/图**。配对 ΔFID400 为 **−0.6217 [−2.2287, +0.9853]**。这三套物理部署随后完成了上文的统一 FID5000 评测。参考图来自 MJHQ-30K 收录的 Midjourney 图像。主图对每个模型标注评测图数，T1 和 T2 表示独立计时会话。[主图与数据](results/reports/direct_fid/README.md) · [偏置消融与部署](results/sana/exact_bias_fid_v1/results.md) · [FID5000 协议](results/sana/exact_bias_final5000_v1/protocol.json)

同种子重复生成揭示了小样本 FID 搜索的一个误差来源。SANA 原发行版前十层的偏置折叠在首次 FID80 上比原模型低 **3.7865**，相同 80 条提示词再生成一次后高 **3.4635**。保持生成图完全相同、改用 2500 张独立 MJHQ 参考图，两次的差仍分别为 **−2.6244 和 +0.7748**。新的静态输出头实验分别用局部速度分布的 Fréchet 距离和逐点 MSE 拟合相同数量的参数，再用两次独立进程的实测图像 FID400 均值选参。两个模型选择都冻结后才打开额外 400 条提示词的结果。[同种子重复](results/sana/public_bias_fid_v1/repeat80/report.md) · [参考集实验](results/sana/public_bias_fid_v1/repeat80/training_references/report.md) · [速度分布与物理权重](results/sana/public_velocity_fd_v1/report.md) · [图像 FID 对照](results/sana/public_velocity_fd_fid_v1/README.md)

在旧版 PixArt-Σ 的 42 套量化配置中，用相同 32 条提示词的生成图按 FID 重选。原 ImageReward 第 29 名的配置取得最低 **FID32 232.5438**，ImageReward 赢家为 239.0956，SVD32 为 237.9678。冻结 FID32 赢家后，在另外 96 条提示词上补齐生成。三者的 **FID96 分别为 191.9045、187.5874、188.1172**，同场交错计时分别为 1.5545、1.5539、1.5529 秒/图。直接 FID 选择减 ImageReward 选择的配对差为 **+4.3171 [−2.6221, +11.2563]**，减 SVD32 为 **+3.7872 [−0.6879, +8.2624]**。32 图筛选收益在留出集上发生反转，两个区间都包含零。[42 套原始筛选](results/pixart/archive_screen_fid_v1/report.md) · [留出 96 图的 FID–Latency 图](results/pixart/archive_screen_fid_v1/followup96/fid_latency.png) · [配对结果与时间](results/pixart/archive_screen_fid_v1/followup96/result.json)

公开的第三方 SANA-1.6B SVDQ NVFP4 检查点在 Nunchaku 融合内核上取得 **FID400 103.0305、0.5536 秒/图**。相同提示词上的自定义 FID 选择、原生 SVD32、BF16 分别为 103.9220、104.1008、103.9571，同场单图中位延迟分别为 0.9079、0.9113、1.1708 秒。自定义 FID 选择减公开模型为 **+0.8914 [−1.2659, +3.0488]**。公开模型采用 160/200 个原生 NVFP4 逻辑投影并保留 BF16 文本 K/V，自定义 FID 选择使用 200/200 个。该比较涵盖执行后端、量化权重和投影覆盖差异。[五臂 FID–Latency](results/sana/public_nvfp4_baseline_v1/fid_latency.png) · [原始计时和配对差值](results/sana/public_nvfp4_baseline_v1/confirmation.json) · [四模型主图](results/reports/direct_fid/fid_latency_main.png)

在同一公开 SANA 内核上直接用真实图像 FID80 选择静态偏置。只修正前十层的权重使 FID80 从 187.6461 降至 183.8597。独立 FID400 为 **103.3741**，原始公开权重为 **103.0305**，配对差 **+0.3436 [−1.4454, +2.1326]**。两者延迟分别为 0.5578、0.5598 秒/图。依照在确认前固定的规则，这项修正止于 400 图，公开权重进入统一 5000 图评测。[四点搜索、独立确认与可加载权重](results/sana/public_bias_fid_v1/results.md)

PixArt 完整轨迹 FID 选择的 56 个 K/V 上投影，以及 SANA 图像 FID 选择的 20 个 K 上投影，已随仓库分发。两个适配器分别为 4.13 MB 和 2.87 MB。用实验的原生 SVD32 基线安装后，已逐字节核对 PixArt 的 280 个层文件和 SANA 的 200 个层文件。[适配器与 CPU 安装命令](adapters/README.md)

**同五组 SANA 权重，两种选参目标。** 在读取独立 FID400 前，局部投影 MSE 选出半幅 K/V，实际生成图的 FID128 选出只改 K。两者共享 250 条文本的拟合开销，FID 选参额外生成 640 张图。独立 400 条提示词上，FID 选择减局部选择为 **+0.0923 [−1.2878,+1.4725]**。两组候选均在 200/200 个目标投影上保留原生 NVFP4。下表五种配置共用同一轮交错延迟测量。[选参成本与稳定性](results/sana/local_vs_image_fid_v1/report.md) · [五种部署的 FID、延迟和配对区间](results/sana/joint_objectives_scope400_v1/confirmation.json) · [只改 K 的可加载权重](artifacts/calibration/sana/fid_masked_kv_parent) · [独立加载与出图核验](results/sana/fid_kv_deployment_check_v1/completion.json)

| SANA 部署 | FID400 | 中位秒/图 | 相对 BF16 加速 |
| --- | ---: | ---: | ---: |
| 全 BF16 | 103.9571 | 1.1770 | 1.000× |
| SVD32，文本 K/V 保留 BF16 | 103.9736 | 0.9224 | 1.276× |
| 原生 SVD32 | 104.1008 | 0.8879 | 1.326× |
| 局部 MSE 选择，半幅 K/V | 103.8296 | 0.9055 | 1.300× |
| 生成图 FID 选择，只改 K | 103.9220 | 0.9049 | 1.301× |

把有效文本长度作为唯一部署输入，在两份已渲染的权重之间切换，生成图 FID128 选出阈值 23。搜索 FID 为 **166.5016**，两个静态端点为 167.0943、167.2233。冻结后，用 400 条提示词对应的实际部署图像组合计算 FID，切换策略为 **103.9080**，未通过优于两个端点的门槛。此项复用已有图像，新增生成成本为零。另一项优化以只改 K 的已验证权重为起点，直接对四组连续层的 K 增益做对称扰动，用实际 FID100 差分求梯度，FID160 选步长，另留 400 条新提示词复验。[阈值选择](results/sana/token_policy_fid_v1/selection.json) · [开发面板结果](results/sana/token_policy_fid_v1/development400.json) · [四维优化协议](results/sana/depth_fid_v1/design.json) · [优化器](scripts/fid_research/sana_depth_search.py)

**SANA-1.6B 的文本 K/V 实验。** 原校准在两组各 8 条文本中总计漏掉了 197 个有效正向 token。重新按掩码取样，在 250 条提示词上拟合 40 个原生 rank32 上投影。60 条留出文本上，等权拟合使负分支 K 的投影 MSE 降低 97.10%，正分支 K 的投影 MSE 升高 5.19%。空负提示只有一个有效 token，softmax 权重恒为 1。用另外 8 条真实 BF16 去噪轨迹重放，替换 K 在 22,400 个负分支查询上的最大输出差精确为零。[掩码审计](results/sana/text_kv_mask_diagnostic_v1/coverage.json) · [权重与逐层拟合结果](results/sana/masked_kv_fid_transfer_v1/calibration_receipt.json)

只拟合每条正向提示词内部的 K 差值后，在这 8 条轨迹的 19,200 个正分支查询上，固定教师 V 的注意力输出 MSE 从原量化权重的 6.249×10⁻⁵ 降至 4.602×10⁻⁵，等权拟合为 4.889×10⁻⁵。两种方向都交给生成图的 FID128 选参，保留零更新。第一次搜索实际生成五组 K/V 配置，用终点特征的有限差分提出至多一个新查询；第二次固定第一轮选出的 V，用实测 FID 比较原赢家与两种中心化 K 幅度。两个赢家都在读取同一组独立 FID400 前冻结。之后按普通部署的 FID、配对区间和同轮延迟报告。[真实查询重放](results/sana/masked_attention_replay_v1/report.md) · [五点搜索及自适应查询](scripts/fid_research/sana_masked_kv_fid.py) · [中心化 K 的搜索协议](results/sana/centered_key_fid_v1/fid_protocol.json)

在单张 RTX 5090 上用实际生成图的 clean Inception 特征与 MJHQ-30K 参考计算 FID。每个实验固定训练和留出提示词、种子与部署配置。MJHQ 的参考图由 Midjourney 生成。各面板的图像数量与推理步数标在图中。[FID–Latency 主图与数据](results/reports/direct_fid/README.md) · [实验记录](notes/DIRECT_FID_PROGRAM.md)

四模型统一终评使用同一份 5000 条提示词、种子与参考图。通过独立验证的候选与标准原生量化配置一起报告。搜索保留原权重时，该配置只生成一次。5,000 张参考 JPEG 已从固定版本的数据包解出并逐张核对，四模型共用同一顺序。当前主图标出了每个模型已实测的样本数。[参考图校验](results/fid_protocol/unified_native_final5000/reference_inputs.json) · [统一终评清单与推理设置](results/fid_protocol/unified_native_final5000/protocol.json) · [单卡运行入口](scripts/fid_research/run_direct_stages.sh)

**PixArt-Σ 独立 FID400。** 用 40 条原生轨迹与 2500 张独立 MJHQ 参考图的 FID 对 K/V 增益求梯度，再用另外 100 张实际生成图的匹配 FID 选择步长。完整 20 步梯度选出 K=0.75、V=0.503151，在 400 条留出提示词上得到 **100.9434 FID**，是八套已测权重的最低点估计。原生 SVD32 为 **102.2788**，配对差 **−1.3353 [−3.1728,+0.5021]**。同组提示词上，半幅 K/V 为 101.5835，实测端点搜索为 101.6883，物理 FID 有限差分为 101.9650。九臂交错计时中，完整梯度权重、SVD32 和全 BF16 分别为 **1.5273、1.5244、2.0213 秒/图**，完整梯度权重达到 BF16 的 **1.323×** 速度。完整梯度与半幅权重已按各自规则晋级 5000 图终评。[八策略同场对照](results/pixart/joint_ordinary400_v1/README.md) · [FID 梯度与优化实现](results/pixart/trajectory_gain_fid_v1/README.md) · [晋级回执](results/pixart/trajectory_gain_final5000_v1/selection.json) · [可加载权重](artifacts/calibration/pixart/fid_kv_full)

从磁盘加载上述 280 层权重后，在 RTX 5090 上逐一核对了 56 个 K/V 投影的打包指纹，并用固定归约逐像素复现一张搜索图。另开同场普通部署测速，导出模型为 **1.5150 秒/图**，全 BF16 为 **2.0273 秒/图**，速度为 **1.338×**。在同一组六个训练候选上，固定 2500 张参考图选择的另一套权重得到独立 FID400 **101.9070**，比匹配参考选出的完整梯度权重高 **0.9636 [−0.2573,+2.1844]**。[正常加载与同轮 BF16 测速](results/pixart/full_export_ordinary_check_v1/completion.json) · [参考集选参的独立对照](results/pixart/search_reference_choice_v1/confirm/completion.json)

以完整 20 步 FID 梯度选出的静态 PixArt 权重为起点，保持平均 K 增益为 0.75，只在前 4 步与后 16 步之间重新分配增益。静态权重的匹配 FID100 为 **171.3853**；先升后降为 **173.5281**，先降后升为 **172.1266**。两项均高于静态，搜索保留原权重。队列实测整个拟合阶段用时 **391.981 秒**，包括生成 201 张图、读写、特征提取及评分。[逐项分解与配对区间](results/pixart/time_contrast_fid_v1/README.md)

三组增益搜索都用真实生成图的 FID128 选参。SANA 的训练 ΔFID 为 −1.972，独立 FID256 的 ΔFID 为 +0.400；schnell 分别为 −4.274 和 +0.409。dev 保留单位增益。每次查询生成 128 张图，三个模型分别测了 5、9、9 种配置。在已有生成图上另测了 OAS 协方差收缩。每次以 128 条提示词选参，再到独立的 2,499 条提示词上计算实际 FID。在 SANA 和 schnell 两个历史模型上，收缩都减小了 ΔFID 的预测误差，但选中配置比该折最优配置多出的 FID 分别从 0.151 升到 0.169、从 0.161 升到 0.181。[逐次查询、实际生成时间与独立差值](results/reports/direct_fid_query_cost/README.md) · [OAS 分布距离的选参与复算](results/reports/oas_fid_selection/README.md)

FLUX.1-dev 在 50 步、1024 分辨率下，以实测 FID128 做了两轮增益搜索。官方 Nunchaku NVFP4 的单位增益保留原位，独立 FID256 为 **131.9816**，单图中位延迟 **8.4799 秒**。另一次搜索用相同的生成图与 2500 张参考图比较，选出前馈增益 1.0625，与单位增益的训练差为 −0.0319。已冻结另外 128 条训练提示词和独立的确认规则。[九次真实 FID 查询](results/reports/direct_fid/flux_dev_fid_queries.png) · [独立质量](results/flux_dev/direct_fid_gains_v1/confirmation.json) · [测速](results/flux_dev/direct_fid_gains_v1/latency.json)

在同提示词、同种子的两组 64 条历史搜索图上，检验了能否用便宜的 schnell FID 帮 dev 选增益。每臂 32 张 dev 加 64 张 schnell 与 38 张 dev 的生成时间相近。以前者的跨模型校正分数选参，到同组完整 dev FID64 上平均比最优配置高 **0.7817**，直接用 38 张 dev 选参高 **0.6637**。两组四个增益差的跨模型相关系数介于 −0.129 与 +0.259 之间。这次回顾检验关闭了用 schnell 校正 dev 小样本 FID 的路线。[两折误差、命中率与成本](results/flux_dev/cross_model_fid_v1/README.md)

dev 的官方打包 NVFP4 权重与同源 BF16 教师逐组对齐后，八个非单位配置的权重重建误差与实际 FID128 的 Spearman 相关为 **0.119**。第二个双流块的文本前馈下投影贡献了估计总权重平方误差的 99.874%。在四条真实提示词的首步 BF16 前向中，该层造成极端原始权重误差的 492 个输入通道只占各条提示词激活能量的 7.6×10⁻¹⁵ 至 1.4×10⁻⁸。八步 dev 能否筛选五十步 FID 最优的增益另有独立登记的同模型实验。[九点 FID 与 19 个文本矩阵的全量复核](results/flux_dev/packed_weight_audit_v1/REPORT.zh.md) · [实际文本激活与量化误差](results/flux_dev/text_ff_inputs_v1/README.md) · [八步筛选协议](results/flux_dev/step8_fid_fidelity_v1/README.md)

这两项观测形成了两个可直接在原生 dev 上执行的 FID 实验。第一项沿每个 V 输出行各自的权重误差方向调整现有 rank32 上投影，由 FID128 在原权重、正向、反向三者中选参。第二项只改第二个双流块的 492 个活动平滑因子。两条拟合提示词选出下限 2⁻⁷，另两条上的首步局部平方误差降低 94.94%。完整五十步推理将用 FID128 比较原权重、下限 2⁻¹³ 和 2⁻⁷，两个实验的非单位胜者都需要独立 FID256 和同轮单图延迟。[逐行 V 权重](results/flux_dev/v_row_gain_fid_v1/calibration/REPORT.zh.md) · [注意力输出的首步重放](results/flux_dev/v_row_gain_fid_v1/attention_probe/README.md) · [逐行 V 的 FID 搜索](results/flux_dev/v_row_gain_fid_v1/README.md) · [平滑下限的留出误差](results/flux_dev/text_ff_smooth_floor_v1/README.md) · [平滑下限的 FID 搜索](results/flux_dev/text_ff_floor_fid_v1/README.md)

PixArt 的九种原生 K/V 配置各生成 100 张图。匹配 100 张参考时，原始 SVD32 为 **171.639**，半幅中心为 **172.161**，完整轨迹梯度小步为 **171.385**，物理差分小步为 **170.844**，此前由 FID40 选出的 K=0.5、V=0.375 为 **170.178**。端点相对原始 SVD32 的配对 ΔFID 为 −1.461，近似 95% 区间 [−4.886,+1.963]。在 140 张生成图和 2500 张参考图上，端点与中心分别为 **157.631、159.590**。随后固定 V=0.375，K 从 0.5 降至 0.375 的 FID140 为 **157.696**，升至 0.625 为 **159.402**。两个方向都高于原值 **157.631**；按实测 FID 保留 K=0.5。这次花费 280 张新图、500 秒。[九个实际权重点、分数与区间](results/pixart/trajectory_query_map_v1/README.md) · [合并 FID140](results/pixart/trajectory_pooled_fid_v1/selection.json) · [坐标搜索与实际接受决策](results/pixart/pooled_coordinate_fid_v1/fit.json)

同样的 40 条提示词更换扩散种子后，V=0.375 相对 V=0.5 的 FID40 仍低 **1.4975**。两组种子的生成特征合并后，端点相对中心的 ΔFID80 为 **−2.8066 [−7.2080,+1.5949]**。逐提示词的有符号 FID 贡献在两种子之间的类别内相关系数为 **−0.040**，按类别置换的单侧 p=0.5768。[双种子与合并 FID](results/pixart/trajectory_seed_fid_v1/README.md) · [逐提示词跨种子结果](results/pixart/trajectory_seed_fid_v1/attribution.json)

对 8 个文本 V 投影施加分块修正后，两个方向的 FID40 分别为 **237.243、240.127**，均高于统一 V=0.375 的 **234.796**，该试验保留原权重。[分块试验完整记录](results/pixart/gradient_group_fid_v1/README.md)

SANA 的只改 K 与半幅 K/V 在每臂 40 张图时，FID 差值方差的生成行主效应在搜索、开发面板分别占 **80.8% 和 80.0%**。扩展搜索参考池将差值标准差从 3.47 降到 2.84。按这一观测，用同提示词基线拟合候选特征的分块条件矩，再以 Fréchet 距离选权重。在两模型各 128 次历史抽样中，它每次都选回 SVD32。独立 2,499 图的平均 FID 遗憾值在 schnell 为 0.000，在 SANA 为 0.178，SANA 的普通 FID128 为 0.151。该监督方法止于离线对照。另对两组 SANA 图像交换空间频段，分别得到 105.3488、105.3300 FID400；原生端点为 103.8295、103.9217。混合图的 FID 反映了频段之间的交互。[采样方差](results/sana/fid_moment_cross_v1/report.md) · [条件矩监督的留出结果](results/reports/paired_block_transfer128/report.md) · [频段实验](results/sana/spatial_fid_v1/report.md) · [配对 BF16 特征与真实图 FID](results/reports/bf16_feature_geometry400/findings.md)

用历史生成图检验了小样本 FID 对配对参考图的偏差校正。每次从三个原生配置中按 128 图选一个，再在另一折 2499 张图上计算所选配置比最优配置高多少 FID。校正使 schnell 的平均差距从 **0.1611 降至 0.1269**，SANA 则从 **0.1509 升至 0.1894**。按双模型都应改善的约定，该校正止于历史验证。[各折取舍和误差](results/reports/pairing_adjusted_fid/README.md)

PixArt 的连续搜索以实际 FID 决定下一次试探。固定 K=0.5，V 从 0.5 降至 0.375 的 FID40 为 239.6874 → 234.7959。继续至 0.25，FID 回升至 238.2479；补测中点 0.3125 为 242.8178。按冻结的接受规则保留 0.375，新增两组共 80 张图，用时 145.8 秒。[实际线搜索结果](results/pixart/trajectory_physical_line_v1/fit.json)

PixArt-Σ 在 40 条真实生成轨迹上直接优化 FID。完整 20 步直通梯度与实际四个物理端点的 FID 方向余弦为 **−0.652**，把同一 FID 梯度乘以实测图像特征变化则为 **0.997**。中心 FID40 为 239.69，只把 V 增益从 0.5 降到 0.375 得到 234.80。该差值用于拟合，独立评测单列。[实测方向图](results/reports/direct_fid/pixart_fid40_directions.png) · [FID–Latency 主图](results/reports/direct_fid/fid_latency_main.png) · [完整研究记录](notes/DIRECT_FID_PROGRAM.md)


PixArt-Σ 在相同 200 条提示词的完整 1024 图像上，以普通 FID 选择 56 个原生文本 K/V 投影的静态修正幅度。SVD32、仅改 K、仅改 V、完整 K+V、半幅 K+V 的 FID200 分别为 **145.093、145.545、144.657、145.898、142.962**。搜索选出半幅。相同种子和权重的两次普通生成在 200/200 条提示词上都出现像素差异，按原实验的五臂随机化结构重排时，得到至少 2.131 FID 改善的单侧比例为 0.101。独立 800 条新提示词上，半幅、原始、BF16 保护 K/V 的 FID 为 **67.229、67.346、67.936**，同轮中位延迟分别为 **1.526、1.533、1.521 秒/图**。半幅相对原始的配对差为 −0.117 [−1.047,+0.814]，符合登记的 5000 图准入条件。[独立 FID800](results/pixart/masked_kv_fid_v1/confirmation.json) · [5000 图晋级决策](results/pixart/masked_kv_final5000_v1/selection.json) · [搜索结果](results/pixart/masked_kv_fid_v1/selection.json) · [重跑对照](notes/PIXART_FID200_REPEAT.md) · [可直接加载的 280 层原生权重](artifacts/calibration/pixart/fid_kv_grid) · [权重导出程序](scripts/fid_research/export_pixart_kv.py)

PixArt-Σ 同一组 400 张独立提示词上的普通部署对照中，全部 280 个目标投影使用原生 NVFP4 的 SVD32 为 **103.678 FID、1.535 秒/图**。保留 56 个文本 K/V 投影为 BF16 的自定义 SVD32 为 **102.539、1.529 秒/图**，全 BF16 为 **103.628、2.035 秒/图**。保护文本 K/V 相对全部量化的配对 ΔFID 为 −1.139，近似 95% 区间 [−2.861,+0.583]。在原生末步权重上直接训练 FID 和 KID 的两组结果为 104.519 和 104.150。复核旧 K/V 激活档案发现，16 条校准与留出文本的正提示有效 token 均未被采到。新增试验按注意力掩码恢复有效文本，以实际生成图的 FID 选择原生 K/V 权重。[精度范围与速度对照](results/pixart/fid_kid_scope_baselines400_v1/comparison.json) · [逐块 token 诊断](results/pixart/text_kv_mask_diagnostic_v1/diagnostic.json) · [独立 800 图协议](results/pixart/masked_kv_fid_v1/protocol.json) · [部署主图](results/reports/direct_fid/fid_latency_main.png)

本轮在单张 RTX 5090 上，让生成图像与真实 MJHQ 图像之间的分布距离直接决定原生量化参数的更新。SANA-1.6B 在相同五组原生参数、每组 128 张图上选参，配对 KID 和直接 FID 选择了相反方向的注意力增益。确认 FID256 分别为 **131.906** 和 **133.457**，SVD32 为 **133.057**。三组中位延迟分别为 0.8556、0.8543 和 0.8551 秒。KID 选择相对 SVD32 的配对差为 −1.151，近似 95% 区间 [−4.145, +1.843]。[SANA 三臂确认与延迟](results/sana/radius_supervisor_v1/confirmation.json) · [部署 FID–Latency 主图](results/reports/direct_fid/fid_latency_main.png) · [全部实验与配对区间](results/reports/direct_fid/README.md)

PixArt-Σ 把 FID400 的梯度反传到现有 NVFP4 层的 rank32 上投影，实际训练 FID 从 **104.730 降到 103.812**。冻结后，另外 160 个提示词的原始与候选 FID 为 **157.5642、157.5647**。把真实参考固定为另一批 400 张，两组都用 160 条生成轨迹，训练子样本的平均 ΔFID 为 −0.959，复筛为 −0.036。依照训练梯度在不同提示词上的离散程度，对 32 个激活方向的更新分别收缩，复筛 FID160 降到 **157.0886**，相对原始的近似 95% 配对区间为 [−1.1539,+0.2029]。独立 800 图上，原始 SVD32、同前缀更新、普通部署更新的 FID 为 **68.2407、68.4082、68.5784**，后两者均高于原始。原始与普通部署的单图中位延迟为 1.5166 和 1.5264 秒，这组权重止于 800 图。[独立 FID 与配对区间](results/pixart/shrunk_up_confirm800_v1/fid.json) · [独立测速](results/pixart/shrunk_up_confirm800_v1/latency.json)。原生 E4M3 scale 的更新在同一复筛得到 157.6183。[训练与复筛](results/pixart/fullpanel_up_fid400_v1/selection.json) · [共同真实参考实验](results/pixart/fullpanel_up_fid400_v1/panel_transfer.json) · [研究记录与代码](notes/DIRECT_FID_PROGRAM.md)

FLUX.1-schnell 首轮的四个非单位增益均使到同提示词 BF16 图像的平均特征平方距离增加，三个使真实图 FID128 降低。四步单流注意力中，首步占局部误差的 38.85%；跨组的输入能量比与误差比 Spearman 为 0.980。激活归档与 FID 提示词来自不同人群。根据实测，新增一项原生末步优化：固定前三步，按实际第四步 PNG 的 FID128 做两轮坐标搜索。非单位赢家用新的 400 条提示词，与全程静态赢家、SVD32 和官方 Nunchaku 普通四步推理比较。该项尚待生成。[四步诊断](results/flux/phase_local_error_v1/README.md) · [优化与确认协议](results/flux/terminal_gain_fid_v1/protocol.json) · [末步回放](scripts/fid_research/flux_terminal_native.py) · [搜索实现](scripts/fid_research/flux_terminal_fit.py)

FLUX.1-schnell 在相同的 640 张查询图像上，普通 FID、配对 KID、用 1499 对基线/真实图特征校正方差项的 FID 分别选出了降低注意力增益、保留原始 SVD32、提高前馈增益。冻结后在同一组 256 个新提示词上，三者的 FID 分别为 137.189、135.131、134.682，官方 Nunchaku NVFP4 为 135.723，各组约 0.79 秒/图。校正选择相对 SVD32 的 ΔFID256 为 −0.449，近似配对 95% 区间 [−2.648, +1.750]。已冻结独立 2000 图评测和后续 5000 图晋级规则。[独立 FID 与计时](results/flux/supervisor_comparison256/confirmation.json) · [方法与历史审计](notes/FLUX_RADIUS_FID_SUPERVISOR.md) · [FID–Latency 主图](results/reports/direct_fid/fid_latency.png)

PixArt-Σ 的末步偏置实验中，80 个留出提示词上，原始 SVD32、只在末步更新、全部 20 步更新的 FID 分别为 197.293、199.032、196.221，两组配对差的区间均覆盖零。随后比较了对同一个原生 rank32 上投影反传 FID 和配对 KID，两者均未通过各自的 40 图复筛规则。扩大样本的实验直接优化 400 张完整生成图的 FID，冻结后复筛另外 160 张。[末步与跨模型实验记录](notes/DIRECT_FID_PROGRAM.md) · [400/160 图的冻结协议](results/pixart/fullpanel_up_fid400_v1/design.json)

当前实验以生成图像的 **FID 直接驱动原生 NVFP4 参数搜索**。SANA-1.6B 第一轮五组 128 图搜索的 FID 从 173.5474 降到 171.5751。冻结参数后，独立 256 图 FID 从 133.0573 升到 133.4572，未复现收益。原生基线及候选单图中位延迟分别为 0.8551 和 0.8543 秒。SANA 的原生重复运行差异已在单步干预中定位到低秩下投影；固定累加次序后，两组配置均在 16/16 次完整生成中逐像素复现。PixArt-Σ 的新实验从实测 FF 输出偏移出发，FLUX.1-dev 的 BF16 和官方原生 NVFP4 已分别在本卡完成四图 50 步生成。[当前 FID–Latency 主图](results/reports/direct_fid/fid_latency.png)按模型和样本数分面；研究依据、预留面板、代码和复现命令见[终点 FID 监督实验](notes/DIRECT_FID_PROGRAM.md)。

PixArt-Σ 已用生成图像 FID 的梯度更新原生 FF 偏置。10 条实际轨迹的末步重放均复现原始图像。20 条另外生成的步长选择样本上，选中的 0.2 更新使千图混合库 FID 从 58.01164 降到 57.97896。梯度方向与层均值误差校正方向余弦为 0.0038。两种更新冻结后的独立 FID400 分别为 106.0306（梯度）和 104.9165（标量），原始 SVD32 为 104.5792；单图中位延迟分别为 1.5303、1.5338 和 1.5216 秒。两种更新的筛选收益均未复现。[梯度与冻结参数](results/pixart/terminal_gradient_cpu_scorer/selection.json) · [确认协议和后续独立面板](results/pixart/registered_panels_v1/protocol.json)


上一轮已完成 SANA 和 FLUX.1-schnell 共八组 MJHQ5000 评测，独立延迟与 FID 见[结果和主图](results/reports/final5000/report.md)。当时的 PixArt 冻结测试保留 BF16 3688 张断点。以下记录上一轮以 ImageReward 搜索、以 FID 独立评测的研究。

2026-12-06 [论文研究地图](notes/PAPER_RESEARCH_MAP.md)已完成：清点154份PDF、定向精读34篇，按pipeline定位I1–I7并核查主图比较条件。当前完整冻结测试结束后，将结合文献发现和全部实测结果继续迭代，形成有充分证据支持的论文贡献。13组评测是阶段里程碑；完整范围与下一轮优先级见[目标延续记录](notes/GOAL_CONTINUATION.md)。另已核实[自定义控制与论文K/V保护范围的差别](notes/BASELINE_SCOPE_PAPER_ALIGNMENT.md)，将在新一轮补齐对应控制。

追加查新：[GPTAQ](notes/GPTAQ_FOLLOWUP.md)与[Qronos](notes/QRONOS_FOLLOWUP.md)是I2非对称重构目标的直接近邻。下一轮需同格式/预算控制，区分校准覆盖、目标、求解器与真实student输入；两篇的指标取舍和离线成本也已纳入地图。追加阅读不回填原库统计，当前冻结实验不变。

SANA 独立测试没有建立 I3 相对 SVD 的可靠整体优势：FID 点估计从16.00712降到15.88724，但 ImageReward 差为−0.00361，配对95%区间[−0.01061,+0.00315]；CLIP及相对BF16的LPIPS/PSNR朝较差方向变化。三种原生NVFP4配置均约加速1.35倍，Torch峰值分配显存下降约38%–39%。详细结果、成本范围和实际图片检查见[SANA独立5000解释](notes/SANA_TEST5000_RESULT.md)及[正式报告与主图](results/reports/final5000/report.md)。下表仍是用于选择的128图结果，不能替代独立测试。

| 模型 | 128图I7选择 | ImageReward | SVD对照 | 最佳新方法相对SVD的差异及未校正95%区间 |
| --- | --- | ---: | ---: | --- |
| PixArt | FF-output误差感知低秩组合 | 0.96393 | 0.94814 | +0.01579 [−0.02893,+0.06528] |
| SANA | I3输出误差scale搜索 | 1.17992 | 1.14791 | +0.03201 [+0.00135,+0.06569] |
| FLUX12B | 自定义SVD本身 | 0.98939 | 0.98939 | I3为0.98026；差异−0.00914 [−0.04693,+0.02921] |

SANA的I3相对无低秩量化1.17405没有明确优势，新增96张单独对SVD的区间也跨零；不能把完整128的探索区间当作独立发现。FLUX未选中新方法，最终仍保留I3作独立比较。确认报告：[PixArt](results/pixart/selection/confirmation_report.md)、[SANA](results/sana/selection/confirmation_report.md)、[FLUX](results/flux/selection/confirmation_report.md)。

全层离散I2的128图ImageReward为0.94969；新增96图对BF16的LPIPS由SVD的0.30624降至0.28770，显示参考保真度信号，但偏好分数差异不确定。因此在测试图生成前，将其额外纳入PixArt最终评测，与BF16、SVD、GPTQ、I7赢家一起独立检验FID和保真度；不改变I7选择规则。依据见[配对证据](results/pixart/selection/i2_fidelity128.json)和[预先声明](results/pixart/selection/additional_i2_control_policy.json)。

模型为 PixArt-Σ、SANA-1.6B、FLUX.1-schnell 12B；**下表和后续探索段落均为初始32个相同搜索提示词/种子、1024分辨率的实测**，不是最终独立测试结果。证据见[PixArt冻结32图报告](results/pixart/selection/screen32_report/report.md)和[FLUX冻结32图报告](results/flux/selection/screen32_report/report.md)。

| 实验 | ImageReward | 中位耗时（秒） | 峰值分配显存（GiB） |
| --- | ---: | ---: | ---: |
| PixArt BF16 | 1.0286 | 1.998 | 3.72 |
| PixArt 原生 SVD rank32 | 1.0635 | 1.484 | 2.98 |
| PixArt SVD + GPTQ | 1.0381 | 1.481 | 2.98 |
| PixArt I3 输出误差 scale 搜索 | 1.0660 | 约 1.49 | 约 2.98 |
| FLUX 12B BF16 | 1.0661 | 1.878 | 24.70 |
| FLUX 官方原生 NVFP4 V2 | 1.0905 | 0.754 | 9.16 |

搜索集上 SVD/官方 NVFP4 与 BF16 的 ImageReward 差异置信区间都包含零，不能据此宣称质量更好。I1 三种全网加权分解暂未超过 SVD；I2 默认回归严重退化（ImageReward −0.8917），混合校准与验证回退将其恢复到 1.0621，固定合法 FP4 码的离散优化得到 1.0573。后者多数层的验证 MSE 降低，但图像质量未明确改善。仅替换 FF 输出层在32图上得到1.0701，128图上为0.94396，未超过同样128图的SVD。I4 最佳分组版本为 1.0573，约 3.36 秒；I5 时序/相关性分组为 1.0290/1.0356，约 1.85 秒；修正后的联合分组为 1.0067。I6 二维舍入为 1.0336，约 34.1 秒，没有质量或成本优势。

FLUX 12B 的全部304个融合组已校准并通过原生数值检查。自定义 SVD、I1、I3 的 ImageReward 分别为1.0704、1.0735、1.0714，差异区间均跨零。官方 FLUX checkpoint 使用 per-output-channel scale，自定义方法使用全局 weight scale，算法收益需对比自定义 SVD 控制组。SANA 的 BF16、无低秩原生量化、SVD32、I1、I3 分别为1.3723、1.3487、1.2997、1.2739、1.3745；I3 相对无低秩版本的差异区间仍跨零。详见[SANA冻结32图报告](results/sana/selection/screen32_report/report.md)。这些均是探索32结果，未使用最终5000测试分数。

真实质量与成本必须以对应生成目录的配置、样本清单、逐样本结果为依据；原生内核或数值一致性检查本身不能替代最终生成质量。

## 运行

直接 FID 实验使用以下入口。已有运行可从 `artifacts/logs/direct_research.log` 查看进度。队列依次读取各阶段的完成回执，在当前机器上只需一个队列进程。[各阶段命令](scripts/fid_research/direct_stages.bash)

```bash
bash scripts/fid_research/run_direct_stages.sh
```

使用本机已缓存的第一个搜索提示词和导出的完整轨迹 FID 权重生成一张 1024 像素的 PixArt 图像，可在 GPU 空闲时运行以下命令。[权重校验](artifacts/calibration/pixart/fid_kv_full/export.json) · [同一提示词的普通部署输出](results/pixart/full_export_ordinary_check_v1/ordinary.png)

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:vendor/deepcompressor \
  .venv/bin/python scripts/run_experiments.py generate --model pixart \
  --manifest results/pixart/trajectory_gain_fid_v1/search.json --limit 1 \
  --backend native --state-dir artifacts/calibration/pixart/fid_kv_full \
  --resolution 1024 --steps 20 --output artifacts/replays/pixart_full_fid
```

复用已测图像和特征重新生成主图、CSV 和配对统计可单独运行以下命令。

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  .venv/bin/python scripts/fid_research/plot_fid_latency.py
```

仓库附有 PixArt、SANA 各 400 张和两个 FLUX 模型各 256 张的独立开发评测数据。仅用 Python 3.11 和 NumPy 即可按原提示词顺序从 2048 维 Inception 特征复算 19 个部署点的 FID，并从每组十次原始计时复算中位数和范围。[逐点原始数据索引](results/reports/direct_fid/development_sources.csv)

```bash
OPENBLAS_NUM_THREADS=2 python3 scripts/fid_research/verify_deployment_table.py
```

Python 在 `.venv/bin/python`；外网下载代理为 `http://127.0.0.1:7897`。Python 依赖通过用户提供的内网索引安装，不走该代理。所有下载固定版本且校验 SHA256；模型和数据位于 `artifacts/`，上游仓库位于 `vendor/`。

```bash
export PYTHONPATH=src:vendor/deepcompressor
.venv/bin/python scripts/campaign.py prepare-pixart
.venv/bin/python scripts/research_queue.py baseline
.venv/bin/python scripts/research_queue.py weighted
.venv/bin/python scripts/research_queue.py scales
.venv/bin/python scripts/research_queue.py online
.venv/bin/python scripts/research_queue.py ranks
```

首轮以独立的 8 个校准 prompt、8 个层验证 prompt 和 32 个搜索 prompt 在 1024 分辨率探索（该1024 checkpoint直接512采样出现结构性伪影，见 `notes/PIXART_RESOLUTION_DIAGNOSIS.md`）。所有候选用相同文本 embedding、种子、步数、分辨率和原生执行后端。后续扩展搜索集、组合候选，冻结选择后推进至官方 MJHQ 5000 协议。

```bash
.venv/bin/python scripts/score_runs.py --manifest artifacts/data/search.json \
  --limit 32 --reference results/pixart/search1024/bf16 \
  --runs results/pixart/search1024/svd_iter_r32 results/pixart/search1024/i1_error
```

`select_candidates.py` 在 search 集上实施 I7；禁止把最终 test5000 放入选择。`plot_campaign.py` 从真实计时和评分绘图，Q/DQ 与原生路径分开。PSNR/LPIPS 对比相同种子的 BF16 生成结果；FID 使用真实 MJHQ 图像。计时包含缓存 embedding 加载/传输、去噪、VAE 和 PIL，不包含文本编码、模型加载和 PNG 写盘。

## 实现与复现

- `src/blackwell_quant/calibration.py`、`scripts/calibrate_layers.py`：full39 smoothing 搜索、最多100步迭代 SVD、full-Hessian GPTQ 与 I1–I6。
- `src/blackwell_quant/native.py`：真实 Nunchaku CUDA FP4 路径；不存在 BF16 GEMM 替代的静默回退。
- `src/blackwell_quant/flux_fused.py`：按官方304个融合组安装候选，共享相同低秩预算。
- `src/blackwell_quant/runtime.py`：真实 diffusers 生成、跨步激活采集和缓存来源校验。
- `src/blackwell_quant/artifacts.py`：无损 FP4 artifact 存储，加载恢复原 float32 数值。
- `notes/evaluation.md`：数据拆分、真实指标、选择和绘图协议。

默认校准采用真实硬件的激活编码约定。高于2048输入维的加权协方差默认使用256块近似，随机 SVD、迭代与所有候选得分均记录。rank8 在当前内核中填充为实际 rank16；I4/I5/I6 的在线变换计入延迟。当前 I6 原生实现开销较大，只能视作待验证的质量候选。


校准性能优化保持数值目标不变：独立 weight block 并行，output-scale 搜索仍保留顺序坐标更新的跨组残差；真实空间 tile/原始 raster group 保持完整；同层共享与激活无关的 provisional SVD，有限大小激活只上传一次。CPU 与真实层 CUDA 对照的权重、scale、低秩因子和指标逐值一致，证据见 `results/context_selection_cuda.json` 与 `results/smoothing_provisional_reuse_real_cuda.json`。这些离线提速不能计入在线推理加速。

实际批处理探索已经完成 PixArt BF16/原生 SVD 的 batch 2、4、8：BF16 所有32张图逐像素一致，但每张约1.96秒，收益很小；原生每张约1.40–1.42秒，所有图像发生变化。batch2 的 ImageReward 为1.0472，差异尚未建立统计结论。PixArt 确认和最终评测保留 batch1，详见 `results/pixart/batching/decision.json`。批处理吞吐与独立单图延迟明确区分。

CUDA 指标评分使用关闭 matmul/cuDNN TF32 的 FP32 路径，已在现有搜索图上与 CPU 对照：LPIPS 最大差约5.96e−8，ImageReward 约6.79e−6，Inception 特征相对误差6.13e−5；原容差全部通过。默认 cuDNN TF32 未通过相同检查。实际证据见 `results/cuda_metric_validation.json`，该设置仅影响评分，不改动生成协议。
