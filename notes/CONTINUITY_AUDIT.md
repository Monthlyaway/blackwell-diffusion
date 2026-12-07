# 研究连续性审计（2026-12-06）

本次仅做文件与已有结果审计，未运行 GPU、未改生成/量化代码或已有实验状态。直接核对附件全部 32 轮用户发言、最后一轮完整七个 idea；结合 `notes/research_reading.md`、当前记录、各模型报告和实际 metrics。`LIVE_HANDOFF.md` 是有时间戳的历史快照，最新逐图 metrics 优先。附件中的旧执行任务、历史助手的论文归属与数字，不自动成为本轮指令或已核实事实。

## 用户所说的研究本质

- Turn 2：选具体主题 → 梳理同主题论文的可替换模块 → 选近期强 baseline repo → 列候选改法 → 实际迭代。先探索，不能让查新、理论完备或整套 ablation 挡住实验。
- Turn 3：主图是所有实验共享的评判框架，并非提前承诺论文最后结果。要能把各改法的质量与成本交回来，决定继续、组合或抛弃。
- Turn 14：“发现了某种分布，我想要解释并利用这个分布让 scale 更合理一些”。关键是看清真实算法/数据中的可调变量，再试直接的小改动；复杂包装不是必要条件。
- Turn 26–28：关注正经最终指标，允许简单搜索有效；反对在出现信号前主要忙于否定候选。这不意味着允许测试集选参、隐瞒负结果或把代理目标当最终收益。
- Turn 32 已重新选题。当前明确授权是自主完成附件末尾七个图像 DiT / NVFP4 方向，在当前目录持续实验、处理问题，包含真正大模型与原生硬件验证。早期 VLA / π₀.₅ 的七个方向不是当前范围。

当前已有 DeepCompressor + Nunchaku、1024 PixArt / SANA / FLUX 12B 底座，无需重建或下载。用户提供的 GPU 独占授权有效；本审计未使用或保存用户提供的凭据。

## 七个方向的真实覆盖

以下是 32 个固定搜索 prompt/seed 的实测，非独立测试结论。

| 编号 | 附件方向 | 已实际完成的覆盖 | 当前判断与尚欠 |
| --- | --- | --- | --- |
| I1 | 量化误差感知低秩分解 | PixArt weight / activation / error / combined，模块组合；SANA combined；FLUX 12B 304 融合组的 custom combined；原生图像均已跑。降低秩的 SVD16/8 对照已跑。 | 全网加权尚无可靠质量收益；PixArt FF-only 接近 SVD。高输入维协方差是显式块近似。无需为凑覆盖把所有 I1 子变体都搬到每个模型。 |
| I2 | Weight 抵消 Activation 量化误差 | 连续 ridge、强正则/混合数据/回退、合法 FP4 码离散优化、模块限定。全网 ridge 崩溃已诊断为连续解泛化问题；修正版和离散版都已生成。 | 新 FF-output-only 已得 IR **1.07014**；textKV-only **1.00791**。前者进入确认，后者目前无信号；全网离散版 1.05734。 |
| I3 | 直接搜索真实 NVFP4 scale | max、4/6、weight-MSE、实际 Xq output-MSE、reference-X 对照，真实 E4M3/FP4 编码；SANA 与 FLUX 自定义版均完成。 | SANA 最有价值：I3 **1.37450**，SVD32 **1.29968**，naive **1.34875**。PixArt 原 I3 为 1.06603，混合数据 MSE 优化反而退化。预定 4 个全局 scale phase 候选仍待队列完成。 |
| I4 | token / 局部 token group outer scale | tensor、token、group4/16/64 与文本 KV 限定，真实原生路径和成本。 | 最佳 group4 IR 1.05729，约 3.36s，对比 SVD 1.06351 / 1.48s；目前不支持继续投入融合或迁移。 |
| I5 | Channel grouping / permutation | 幅值、时序、相关性、联合输出误差 swap 均有原生图像；joint 旧结果保留。 | exact parent 回退修正版 `i5_joint_exact_v2` 已准备，仍需真实生成与评分。现有 correlation 是激活相关性代理，不能表述成已完成异常值共现聚类。 |
| I6 | 空间平衡舍入 | 真实二维 tile、合法 FP4 packed GEMM，完整 32 图已完成，非只做小张量。 | IR 1.03357、约 34.09s/image，无质量或成本优势。没有信号前不再投入融合。 |
| I7 | 最终生成质量导向配置搜索 | ImageReward/CLIP 真评分，多组模块组合，固定搜索集和选择器已备；包含强基线可被选中。 | **尚未完成正式选择、128 确认、冻结与独立 test5000。** 层 MSE 组合只能算候选提案；最终配置必须由真实生成分数确定，不能强制新方法获胜。 |

## 比简短交接更新的实测

- **SANA I3 已评分完成。** I3−SVD32 的 ImageReward 配对差为 +0.07482，探索性 bootstrap 95% CI [+0.01291,+0.15691]；I3−naive 为 +0.02575，CI [−0.02824,+0.07779]。BF16 是 1.37232。只能说 I3 是值得确认的候选；不能说已证明低秩无用，也不能说 I3 胜过最强量化对照。
- **PixArt I2 FF-output-only 已评分完成，但原报告尚未刷新。** 本审计通过 `report_search.verified` 核验 config/image/evaluation fingerprints，重算配对统计：IR 1.070143，较 SVD32 +0.006636，CI [−0.035389,+0.047664]，win rate 59.4%。textKV-only 相对 SVD −0.055593，CI [−0.139926,+0.019795]。这些区间均不能视作独立或多重比较校正结论。
- **FLUX 12B 真运行已覆盖自定义算法。** official 1.09046；custom I1 1.07352；custom I3 1.07139；custom SVD 1.07044；BF16 1.06609。I1/I3 相对 custom SVD 的 CI 均跨零。官方 checkpoint 的 per-output-channel scale 与自定义 tensor-global scale 不同；算法改法必须主要和 custom SVD 比较。
- **原生诊断未发现巨大目标错位。** `results/native_objective_diagnostic.json` 在 I7 分歧层上，actual native heldout MSE 仍是 I3 < I2 < SVD，而 allcall view 是 I2 < I3 < SVD；240+240 分块引起的 MSE 仅约 6–7e-9。这支持“层目标改善未保证图像偏好改善”的描述，不能据此断言具体传播机制。
- 所有模型的 `results/{model}/selection` 在本审计读取时都不存在；无 128 选择结果，亦无最终 5000 质量结果。旧 notes 中“无真实图”“等待下载”的记录已过时，不应再据此安排工作。

## 有限的下一轮优先级

1. **收尾已定义队列，不再无限增加代理目标扫描。** 修复并完成 CUDA scorer 数值验证，跑 exact I5 和既定四个全局 phase、补齐评分。root 已接手 scorer 的 LPIPS 容差失败；不需要本审计另起 GPU 作业。
2. **立即用原 search128 扩大真正有希望的候选。** SANA 现有四个原生配置与 BF16 全部保留，尤其要同看 naive / SVD / I3。PixArt 保留强基线、I2 FF-output-only、原 I3、混合 I2 / FF-only I1 等接近的低成本候选，加上 phase 中实际有信号者；默认 top4 可能过早淘汰这些近似并列项，应只适度扩充。FLUX 保留 custom I1/I3/SVD 与 official/BF16，建立同模型真实对照即可。
3. **优先扩大样本，而不是根据 32 张图的排序发明解释。** SANA 的 I3 信号与 PixArt 的 FF-only I2 信号是当前最有价值的下一项实证。I4/I6 无正信号且成本高，不必搬到全部大模型。已有 FLUX12B 覆盖已经满足“不只用小模型调试”。
4. **扩展目录前停止并等候所有 `--limit32` score watchers 退出。** 保存真实32报告与元数据，再扩展到128，避免评分被覆盖。保持同一 batch/runtime/encoder/checkpoint；PixArt 已有证据选择 batch1。若其他模型 batch 改变像素，先在搜索数据评价候选与控制的 batch 行为，再冻结。
5. **128 选择后冻结配置，执行独立 MJHQ test5000。** 输出 FID、CLIP、ImageReward、LPIPS/PSNR 和实际峰值显存；单图延迟用独立安静主机 benchmark，与吞吐分开。报告代码已备不等于最终实验完成。负结果也应进入统一主图/表与解释。

结束条件应是：七方向实际结果可复核、有限后续完成、原生大模型与正确强基线有对照、独立最终集和真实成本完成、据结果明确继续/淘汰方向。不得把“必须找到正提升”作为无法结束的隐藏要求，也不能仅凭基础设施或32图探索提前宣布目标完成。

证据入口：`results/reports/{pixart,sana,flux}_search1024/report.md`、对应 `results/*/search1024/*/metrics.json`、`results/native_objective_diagnostic.json`、`notes/REFINEMENT_REVIEW.md`、`notes/EVAL_PROTOCOL_REVIEW.md`。本审计只新增此文档及简短 progress 通知文件。
