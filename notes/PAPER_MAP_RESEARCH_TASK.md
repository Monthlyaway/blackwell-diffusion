# 用户新请求：论文研究地图、比较策略与后续研究标准

2026-12-06 13:12 CST。本任务直接来自当前用户消息，须完整完成并回报主代理 `/root`。主代理仍在执行冻结的 13 × 5000 三模型原生 NVFP4 测试；并行文献研究不可启动 GPU 任务、不可动系统服务、冻结配置、运行时、评测代码、现有测试选择，也不可打断该实验。当前服务 nvfp4-frozen-campaign-20261206.service active。

用户要求：
1. 参考 chat.md 关于做研究和发 paper 的本质：理解 pipeline，在一个或几个模块有针对性地尝试，实验结果与清晰叙事相互支持；不是要求惊天创新，也不是所有指标都 SOTA。
2. 清点当前 papers 下所有论文（当前 154 PDFs，含重复版本和补充材料），选出与当前图像 diffusion Transformer 原生 NVFP4 研究有关的论文。给出纳入、邻近可迁移、排除三层边界；不是把所有 VLA/LLM/图超分文献机械塞入同一比较。
3. 先梳理真实 pipeline / 可修改变量，再将相关论文划入对应 slot，给出一目了然的研究地图，展示领域主要在哪些位置做尝试。把我们真实 I1–I7 实现/迭代也放入图中，分清与最近相关工作的重叠、不同与仍需核实之处。
4. 深读有关论文实验主图和主结果。实际渲染查看关键 PDF 页，记录页码、图/表号、比较 baseline、模型/位宽/步数/硬件/数据/分辨率、质量和成本口径。追踪指标升降、作者把哪些结果放主表/正文、是否近似保真换效率、特定低比特优势、额外训练/重构/预处理成本和有利比较条件，辨别合理限定与无法排除的比较偏差。不要把“包装”解释成制造/隐瞒事实，也不要把录用等同于具体指标的因果门槛。
5. 归纳可行动的方法论与衡量标准：什么研究结果足以支撑一种有边界的论文贡献、什么目前还不足，如何选择下一轮有信息量且可能提升最终任务指标的实验，而不是盲试全部点子或追求全指标 SOTA。结合已完成 SANA final5000、三模型 search128、PixArt I2/I7 信号，提出有限、按证据排序的研究路线，不能使用正在生成的部分测试结果调参。当前冻结测试必须先全部完成再进入新一轮，并为后续迭代保留新的选择/确认/报告边界。
6. 写单独可读的中文主文档 notes/PAPER_RESEARCH_MAP.md（可附 papers/ 或 notes/ 下的 CSV/JSON 证据表、静态地图 SVG/PNG 或 Mermaid）。覆盖清单、主图证据台账、pipeline map、I1–I7定位、比较模式、论文故事的证据标准、下一轮建议，务必用真实论文页码/文件链接和实际数据支撑。主文档可适当精简，详细证据放附录。完成后通过 collaboration 向主代理报告关键发现，并明确提醒：用户已扩展当前 goal，全部原目标实验测试后继续 research 迭代，直到有令人满意的、可发论文的证据；不能在13组完成时自动宣布整个goal完成。不要代主代理改变 goal 状态。

入口与证据：
- 用户附件 /home/agiuser/.codex/attachments/e4542561-ec91-4e5b-9d8e-7a6bc73e834d/chat.md；干净正文 notes/chat_prose.md；研究观 notes/research_reading.md。
- 当前研究覆盖 notes/IDEA_EVIDENCE_INDEX.md、notes/RESEARCH_SYNTHESIS_REFRESH.md、notes/SANA_TEST5000_RESULT.md。
- 实际论文库 papers/library.json、papers/INDEX.md、papers/records、papers/text、papers/pdf；标题/目录信息须用真实PDF核实，注意重复版本和supplement。
- 用户要求看主图，因此应用 /home/agiuser/.codex/skills/pdf/SKILL.md，抽取文本辅助检索，必须实际查看主结果页。现有工具已安装，优先复用，不改实验环境依赖。
- 最多可再委派两个 CPU 阅读子任务以加速不同论文群的精读；自己负责总体综合和引用核验。不要创建新的用户 chat。不要问用户问题。
- 只提交自己新增/修改的研究地图文件，git 用临时 -c user.name=Codex -c user.email=codex@local。既有未提交文件保持不动。

执行补充：本任务可由独立的临时子 agent 进程执行。若没有 collaboration 返回通道，直接完成文档并把最终交接写到 notes/PAPER_MAP_AGENT_FINAL.md，主代理会持续检查。不要调用 create_goal/update_goal 或创建用户拥有的新 chat。仅做本论文研究任务；不要运行/重启/终止任何现有实验。每完成一个论文群，更新 notes/PAPER_MAP_AGENT_PROGRESS.md，写明已覆盖论文、已实际查看的关键页面和剩余工作。主代理已将追加目标写入并提交 notes/GOAL_CONTINUATION.md。
