请作为独立 CPU 源码审查子代理补齐 GPTAQ 的实现证据。之前 CLI 文献子代理已正常完成 notes/GPTAQ_FOLLOWUP.md 与 notes/paper_map_followup/gptaq.json，因其网络环境下载失败。主代理现已成功克隆官方仓库到 papers/followup_20261206/asymmetric/gptaq_repository。不要重做论文阅读或下载，不修改原文献报告的历史失败记录。

只静态读取已下载代码，固定 remote/branch/HEAD、相关文件hash、行号与固定commit链接。核查：实际 X/Xtilde 双流采集、是否在input quant前后、blockwise上游传播、H/P/交叉项与权重cache更新、damping/正则语义、scales何时固定/重算、act-order/group、dead channels、native/fake量化路径。paper报告在 GPTAQ_FOLLOWUP.md。重点发现可能影响我们固定NVFP4残差分支控制的细节；不要先验判定所有I2差别就是新贡献。当前本地I2源码 src/blackwell_quant/discrete_residual.py 和 scripts/refine_residual_codes.py 可读。主代理读Qronos，另一子代理读Qronos源码，不要重复他们的任务。

只写 notes/GPTAQ_SOURCE_REVIEW.md 与 notes/paper_map_followup/gptaq_source.json。可核对README/config与源码不一致，注明证据范围。不运行第三方代码，不安装依赖，不加载真实权重或activation，不用GPU，不修改runtime/scorer/冻结配置/任何图片结果，不控制systemd，不创建用户chat，不提交git，不更新goal。唯一GPU队列正在FLUX5000生成。

请尽快完成有重点的审查，用明确引用给出主要可迁移原则与必须修正的目标边界，未知保持未知；完成通过子代理最终答复回报主代理。
