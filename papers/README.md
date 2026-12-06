# 对标论文与 PDF 阅读工具

**完整文献库入口：[INDEX.md](INDEX.md)**，包含扩展检索的论文、补充材料与下载缺口。另见 [chat.md 逐项覆盖表](CHAT_COVERAGE.md) 和 [素材说明](ASSETS.md)。

下文保留最初 6 篇论文及 DeltaQuant 独立补充材料的阅读笔记；这里的 `manifest.json` / `sources.json` 是初始批次清单，扩展后的总目录为 [library.json](library.json)。arXiv 文件固定到本次阅读的版本；CVF 文件来自官方会议页面。下载经 `http://127.0.0.1:7897` 代理完成。

## 论文索引

| 论文 | 本地 PDF | 版本 / 页数 | 优先阅读位置 |
| --- | --- | --- | --- |
| SVDQuant | [PDF](pdf/svdquant_2411.05007v4.pdf) · [文本](text/svdquant_2411.05007v4.txt) | arXiv 2411.05007v4 / 28页 | 图1概览；表1质量与保真度；图8部署成本；图10、18消融 |
| Q-Sched | [PDF](pdf/q_sched_2509.01624v1.pdf) · [文本](text/q_sched_2509.01624v1.txt) | arXiv 2509.01624v1 / 23页 | 图2(a)人评 ELO 与模型大小；表1、2；人评协议与失败案例 |
| ViDiT-Q | [PDF](pdf/vidit_q_2406.02540v3.pdf) · [文本](text/vidit_q_2406.02540v3.txt) | arXiv 2406.02540v3 / 31页 | 图5、6质量；图7显存与延迟；附录视频指标与雷达图 |
| PTQ4DiT | [PDF](pdf/ptq4dit_2405.16005v3.pdf) · [文本](text/ptq4dit_2405.16005v3.txt) | arXiv 2405.16005v3 / 18页 | 图1问题与结果；表1、2不同位宽、步数与分辨率；图5样例 |
| FourTune | [PDF](pdf/fourtune_2607.05711v1.pdf) · [文本](text/fourtune_2607.05711v1.txt) | arXiv 2607.05711v1 / 13页 | 图1训练成本与视觉结果；表2蒸馏；表3强化学习 |
| DeltaQuant | [PDF](pdf/deltaquant_cvpr2026.pdf) · [文本](text/deltaquant_cvpr2026.txt) | CVPR 2026 官方主文 / 11页 | 图1部署案例；表1质量与保真度；图8效率；图9(b) rank 与 LPIPS-延迟权衡 |
| DeltaQuant 补充材料 | [PDF](pdf/deltaquant_cvpr2026_supplement.pdf) · [文本](text/deltaquant_cvpr2026_supplement.txt) | CVPR 2026 官方补充材料 / 6页 | 校准细节；首帧质量；kernel 开销分解；视频样例 |

- [来源清单](sources.json)：原始 URL、版本与文件名。
- [下载清单](manifest.json)：下载时间、最终 URL、字节数、SHA256、页数、解析告警。
- [验证记录](validation.json)：校验值与不同解析器的读取检查。
- [首页预览总览](previews/contact_sheet.png)：每份 PDF 另有单独的首页 PNG。
- [Python 依赖锁定清单](pdf-tools.lock.txt)：本服务器 PDF 工具环境的实际版本。

## 阅读时需要区分的内容

- SVDQuant v4 含更新后的 NVFP4 / SANA 等结果，不应把这些全部归到最初发布版本。
- FID / ImageReward 与相对浮点输出的 LPIPS / PSNR 回答不同问题；后者改善不能直接等同于生成质量改善。
- Q-Sched 图2(a)横轴是模型大小，不是实测延迟或峰值显存。
- FourTune 研究低比特训练，其训练吞吐、训练显存与 Teacher-FID 不应当作推理延迟、推理显存或对真实数据的 FID。
- DeltaQuant 的累计 111.8 倍加速包含少步蒸馏与 attention 优化；其在这些方法上的额外加速约为 3 倍。
- 方法并非在每个模型、每项指标上都优于所有基线。引用结论时应核对对应表格、位宽、数据与评测协议。

DeltaQuant 官方主文触发 Poppler 的两条 PDF 语法告警，详见 `manifest.json`。保留下载原件；已检查文本提取与页面渲染，并用其他解析器交叉读取。不要为了消除告警覆盖原件或丢失来源校验值。

## 本服务器的工具

官方 PDF skill 已安装在：

```text
/home/agiuser/.codex/skills/pdf/SKILL.md
```

来源：[openai/skills 的 PDF skill](https://github.com/openai/skills/tree/main/skills/.curated/pdf)。该 skill 建议用 Poppler 渲染页面，用 pdfplumber / pypdf 提取文本，并结合视觉检查阅读图表。

系统已有 `pdfinfo`、`pdftotext`、`pdftoppm`。补充安装的 Python 库是 PyMuPDF、pdfplumber、pypdf、reportlab 及其依赖，位于独立环境：

```text
/home/agiuser/.local/share/codex-pdf-tools/
```

常用入口位于 `~/.local/bin`：

- `codex-pdf`：PyMuPDF 命令行，可提取文本、查看结构、提取嵌入图片等。
- `codex-pdf-python`：直接调用上述环境的 Python，可导入所有 PDF 库。

工具环境独立于仓库的训练 `.venv`。Python 依赖通过内网 PyPI 镜像直接安装，论文和 skill 通过外网代理下载。

## 常用命令

以下命令从仓库根目录执行。

```bash
# 直接搜索已经提取的全部论文文本。
rg -n 'FID|ImageReward|Vision Reward|Table 1' papers/text/

# 页数、页面尺寸和元数据。
pdfinfo papers/pdf/svdquant_2411.05007v4.pdf

# 保留布局，读取 DeltaQuant 的第7页（表1）。
pdftotext -layout -f 7 -l 7 papers/pdf/deltaquant_cvpr2026.pdf -

# 渲染表格页；图片输出到 /tmp/deltaquant-table1.png。
pdftoppm -f 7 -l 7 -singlefile -r 150 -png \
  papers/pdf/deltaquant_cvpr2026.pdf /tmp/deltaquant-table1

# 用另一套解析器提取指定页。
codex-pdf gettext papers/pdf/svdquant_2411.05007v4.pdf \
  -pages 1-3 -mode layout -output /tmp/svdquant-first3.txt

# Python 接口；PyMuPDF 的页码从0开始。
codex-pdf-python - <<'PY'
import pymupdf
with pymupdf.open('papers/pdf/deltaquant_cvpr2026.pdf') as doc:
    print(doc[6].get_text(sort=True))
PY
```

对于图表、双栏阅读顺序、脚注、上下标，应查看渲染页面，不能只根据提取文本判断。表格可用 `pdfplumber` 辅助提取，但需要对照原图检查表头和数值对应关系。

若在其他服务器复建 Python 环境：

```bash
uv venv --python python3 ~/.local/share/codex-pdf-tools
uv pip install --python ~/.local/share/codex-pdf-tools/bin/python \
  -r papers/pdf-tools.lock.txt
```

Poppler 的 Ubuntu / Debian 软件包为 `poppler-utils`。本服务器已具备，无需重复安装。
