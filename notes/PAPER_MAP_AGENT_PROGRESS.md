# 论文地图进度（仅 CPU 文献任务）

2026-12-06。本任务不运行 GPU，不控制服务，不修改实验/冻结选择，不读取 FLUX/PixArt 正在生成的 final5000。仅引用已完成的 SANA final5000 与已归档 search128。

- 全库：154 份真实 PDF 首页已用 `pdftotext -f 1 -l 1 -layout` 抽取成功；126 个有 PDF 的 work、132 正文文件、22 supplement。目录 130 work，4 个没有 PDF。DeltaQuant 正文与补充各有一对同 hash；另外 5 个 work 有不同正文版本。分类与逐文件表正在整理。
- 图像 DiT 变换群：已实际渲染并查看 DiRotQ PDF p7–9、20、23（表1–2、图4–5、7）；KroQuant p6、8–9、14（表1、3、图3）；PermuQuant p7、9、17（表1–2、图6）。发现 DiRotQ 保留约8–12%高精度通道，非同 rank32 预算；PermuQuant 主质量表 W3A3，但速度图 NVFP4；KroQuant 用 MXFP4/MI350 变换 kernel，不能当 NVFP4 端到端加速。
- 并行阅读：native 群（SVDQuant、SageAttention3、ARCQuant、OCGQuant、Bridging FP4、FourTune）；轨迹/目标群（DNS、Q-Sched、Sampling-Aware 等）正在核查，分工最多两个子任务。
- 剩余：完成历史 DiT/预算主图群；归并完整分层清单、主图证据、真实 I1–I7 对照、有限下一轮路线；检查引用与交接。最终不改变 goal 状态。

- 已完成图像DiT/预算群主结果查看：ViDiT-Q p8–9（表1/图5–6），VETA-DiT p8（表1/图5），Q-DiT p6/8（表2/4–6），MixDQ p10/12（表1/图7–8），Qua2SeDiMo p7（表3–4/图5），RobuQ p7–8（表1–3），SegQuant p7–8（表2–4/图8–10）。已记录指标方向不一致、训练成本和位宽/延迟差别。
- 补齐直接相关旧工作：PTQ4DiT p8，DiTAS p6，DilateQuant p7，CacheQuant p7–8，Q&C p8，TR-DQ p6/8，SageAttention p5，SageAttention2 p7，BinaryAttention p7–8，Temporal Feature Matters p18，TerDiT p5/7，均已实际渲染查看。全部纳入且有本地PDF的work均将有主结果页台账；缺PDF条目不冒充已读。

- 原生FP4群已完成：SVDQuant p1/8/9/25，FourTune p1/6/8，OCGQuant p6/7/16，ARCQuant p6/7/8/12，Bridging FP4 p9/10/21/26/32，SageAttention3 p6/7/9/22；23张已查看页面归档于 `paper_map/native/`。另完成DiRotQ/SegQuant/DilateQuant交叉审校并修正文义。
- 轨迹/目标群已完成：DNS p8/31，Q-Sched p6/7，Sampling-Aware p7/8，AccuQuant p8/9/27，Gradient-Aligned p7/8，Beyond Uniformity p8/9/10，TCEC p7/8；并复核PTQ4DiT p8/9、Q-DiT p6/8＋supp p1、ViDiT-Q p8/9/10/27、MixDQ p10/12/14。27张主文页＋1张补充页已查看并归档于 `paper_map/trajectory/`。
- 全库三级筛选和主图台账已完成：130 works（27纳入、58邻近、45排除），154 PDFs；34个不同工作、82张不同主PDF页＋1张补充页实际查看，全部26个有PDF的纳入工作覆盖。root所看39张页面归档于 `paper_map/dit/`，同页重复阅读不重复计数。
- 主文 `PAPER_RESEARCH_MAP.md` 已完成pipeline Mermaid、I1–I7真实定位、主表比较模式、SANA final5000/search128数值、论文证据标准和有限下一轮路线。原生群终审已指出并修正DiRotQ的FLUX-dev与本项目schnell变体区别。
- 剩余仅为文件完整性/链接/数值快照核验、提交本任务文件和最终交接；不触碰实验。13组完成后继续research的扩展goal须由外层主代理执行，本任务不改goal状态。
- 最终核验已通过：339个本地链接、154份PDF覆盖、JSON解析、页码范围、已查看截图路径、SANA主表均值与原始已完成指标一致。研究任务已交付到 `PAPER_MAP_AGENT_FINAL.md`。原实验与后续研究总目标继续由外层主代理执行。
- Git提交被文件系统限制阻止：精确路径 `git add` 无法创建只读 `.git/index.lock`（exit128），没有stage/commit、没有修改权限。精确文件清单 `paper_map/DELIVERY_FILES.txt` 与提交命令已交接；内容工作完成，提交待可写Git环境。
- 交接加入后最终核验：348个本地链接、15个PDF页码fragment、全部交付JSON通过；交付清单110文件含90张读者截图。未纳入清单的既有文件保持原样。
