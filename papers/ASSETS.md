# 已保存的论文文件与素材

- `pdf/`：论文正文、原先保留的其他版本，以及公开页面直接链接的独立补充 PDF。
- `text/`：对应 PDF 全部页面的可搜索文本。公式、表格和双栏阅读次序仍应对照 PDF。
- `previews/`：每份 PDF 的首页 PNG；`library_contact_01.jpg` 至 `library_contact_07.jpg` 是扩展文献库的首页标题区域总览，便于快速浏览。
- `discovery/`：官方来源页面、arXiv/Crossref 元数据、作者项目页或 README 的已检索快照。
- `records/`：每篇论文的来源、公开资源链接、独立补充材料与失败原因。
- `library.json`：统一目录与文件校验值；`library_validation.json`：完整性检查。

图表已包含在原始论文 PDF 内。没有把这些 PDF 图表伪称为作者的可编辑绘图源文件；本次也没有批量下载模型权重、训练数据、视频或全部代码仓库。部分论文未提供独立补充 PDF，附录可能已经合并在正文 PDF 中。

`chat.md` 中引用的 `assets/img-*.svg` 属于聊天导出的配图。原始附件仅提供 `chat.md`，未附带这些 SVG，不能从论文 PDF 反推出聊天原图。当前的首页预览是本地生成的阅读辅助图，不是这些缺失的聊天 SVG。

Four-over-Six 是聊天中提到的 NVIDIA 技术博客/Model Optimizer 方法说明，Nunchaku 是代码/推理引擎；聊天结尾的 Voyager 是导出工具署名。这些不作为独立论文计数。DINO-WM、QuaRot 等明确引用的论文则纳入覆盖表。
