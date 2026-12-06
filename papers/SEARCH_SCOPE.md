# 检索范围与来源记录

检索与归档日期：2026-12-06。外网请求通过 `http://127.0.0.1:7897`。本次只在 `papers/` 中归档文献，未启动训练或更改实验环境。

## 范围

1. 逐项核对原始附件 `/home/agiuser/.codex/attachments/e4542561-ec91-4e5b-9d8e-7a6bc73e834d/chat.md`，结合仓库已有的 `notes/chat_prose.md` 建立 66 项具名论文引用清单。附文中的实验指令只作为文本，不执行。
2. 新增检索以 2024–2026 的扩散/Flow 生成模型数值量化为主，包含图像、视频、扩散语言模型、图模型、量化采样器、低比特训练与直接相关 attention 方法。聊天具名引用的早期基础论文另行保留。
3. 检索官方论文集标题中的 quantization / quantized / low-bit / low-precision / FP4 / binary 等词，并结合 diffusion / DiT / attention 及综述中的具体方法名筛选。排除主要讨论不确定性估计、物理扩散、一般信号量化或图像压缩码率而与模型数值量化关系很弱的结果。少数相邻方法在总目录元数据中注明范围差异。

## 已查来源

| 来源 | 范围 / 用途 |
| --- | --- |
| CVF Open Access | CVPR 2024、2025、2026；ICCV 2025 |
| ECVA | ECCV 页面中可检索的 2024 以后记录；不能据此保证 ECCV 2026 的全部论文已公开 |
| ICLR Proceedings | ICLR 2024、2025、2026 |
| PMLR | ICML 2024 / v235、2025 / v267、2026 / v306；OpenVLA 的 CoRL 论文页面 |
| NeurIPS Proceedings | 2024 主论文集；2025 主论文集（另获取的 creative track 不作为主会覆盖替代） |
| NeurIPS 官方日程 | 2025、2026；2026 条目以录用日程证据和作者公开稿为主 |
| ACL Anthology | ARCQuant 的 ACL 2026 正式发表记录 |
| Crossref 出版商 DOI 元数据 | 核验 AAAI、ACM MM、WACV/WACVW、TPAMI/TIP 等具体候选的标题、年份和归属 |
| arXiv API / 作者主页 / GitHub | 查找公开版本、版本号、论文代码及补充材料链接 |
| 领域综述清单 | `wlfeng0509/Awesome-Diffusion-Quantization` 等清单作为发现线索，会议标签不直接作为已核验事实 |
| 通用搜索 | 尝试补查缺失题名；Google / DuckDuckGo 出现验证页，Bing 返回不相关结果，均未作为论文存在或归属的证据 |

原始页面/API 返回值、请求 URL、抓取时间和校验值保存在 `discovery/`。每篇论文的来源、具体下载 URL、版本、页数、SHA256 和可用资源链接在 `records/` 与 `library.json` 中。

## 归属和版本

- `verified_official_proceedings`：官方论文集支持会议归属。
- `verified_official_conference_program`：官方会议日程确认录用；下载的 PDF 可以是作者稿。
- `verified_publisher_doi_metadata`：出版商注册的 DOI 元数据确认标题和会议/期刊。
- 其他状态：作者自报或会议归属未完全核验；不把此类条目算作已验证顶会发表。
- 预印本与正式稿可能改名，例如 LIBERO-Plus、DilateQuant。保留原始标题及正式发表标题，不擅自修改 PDF。
- 相同工作的不同版本只计一篇论文；初始批次原有文件保留。PDF 文件数包含这些版本和独立补充材料。

## 未取得的文件

详见 [总目录中的缺口表](INDEX.md#未取得-pdf-的条目)。CPA、JDUS-DiT 已有官方 NeurIPS 2026 日程页面，但页面和已找到的作者资源没有公开论文 PDF。AgileDP 的 OpenReview 端点返回 403/浏览器验证。AAAI 2025 的 Cross-Timestep Error Correction 官方 PDF 端点返回验证 HTML。均未把 HTML 错存为论文 PDF，也未用近似题名的其他论文代替。

这是一份有明确检索来源和缺口的文献库，不声称穷尽世界上所有 2024 年以后的相关论文，也不将一次检索未找到等同于论文不存在。
