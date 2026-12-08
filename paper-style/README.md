# ICML paper style guide and scorer

本目录给正在写英文 ICML 论文的作者使用。逐句模板描述一段话要完成的论证任务；评分器在实际编译后的 PDF 上检查论证、结构、用词、图表、引用与附录。本分支默认使用 v3。正文 6 图、5 表；图 2、6 和表 1、4 通栏，其他正文图表单栏。每件图表的具体任务在逐句写作模板的开头。参考范围为 ICML 2020–2024 年的模型压缩与推理论文。

逐个核对 30 篇参考论文的 180 张正文图和 155 张正文表，每篇平均 6.00 图、5.17 表，通栏占比分别为 58/180（32.2%）和 53/155（34.2%）。其中按引用数排前十的论文平均 6.30 图、4.80 表，通栏占比分别为 20/63（31.7%）和 10/48（20.8%）。模板按全部 30 篇的对象占比取整，规定 2 张通栏图、2 张通栏表；各编号应展示的内容是本模板的写作偏好。

| 需要什么 | 入口 |
|---|---|
| 在网页里查看指标、目标区间、权重、缺测处理 | [完整打分标准](SCORING.md) |
| 给自己的论文安排每一节、每一段、每一句和图表 | [逐句写作模板](WRITING_TEMPLATE.md) |
| 查看一份实际编译且实测过的填稿例子 | [PDF](example/main.pdf) · [可编辑 LaTeX](example/main.tex) · [模板得分记录](example-score.json) |
| 由工具读取模板或核查冻结参数 | [当前 v3 图表与评分偏好](scoring/v3_profile.json) · [冻结逐句依据](template/template.json) · [v1 参数](scoring/frozen.json) · [v2 图面参数](scoring/figure-style/profile.json) |

## 评分

在仓库根目录执行。使用 Python 3.11+ ，将最后一行的 PDF 路径替换成当前稿件的实际路径。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r paper-style/requirements.txt
.venv/bin/python paper-style/score_paper.py --verify
.venv/bin/python paper-style/score_paper.py build/main.pdf --out /tmp/paper-score/r01
```

有 LaTeX 源时可加 `--tex path/to/main.tex`，独立附录可加 `--supplement path/to/appendix.pdf`。如果只有网页阅读能力，先按完整标准与逐句模板逐项审阅，数值评分由可运行 Python 的环境在编译后生成。

## 这个模板实际得到的分数

示例论文实测 **95.62/100**（默认 v3），有效覆盖 **98.9%**。正文 6 图、5 表的数量与 11 个编号的栏宽逐一通过，6 张图均取得图面分。用途项逐件保留可复核的图面或表内证据。完整数字、原页与规则指纹见[模板得分记录](example-score.json)。

```sh
.venv/bin/python paper-style/score_paper.py paper-style/example/main.pdf --tex paper-style/example/main.tex --out /tmp/paper-score/example
```

## 用反馈修订当前论文

1. 为当前论文建立一份可重复编译的基线。把每项核心结论对应到本仓库的实验记录、配置、原始表格或参考文献。示例中 SplitScale 的数值只适用于示例里的合成任务。
2. 从每轮 `summary.json` 读默认 `v3_score` 和覆盖率。从 `profile.md` 按图表编号查数量、栏宽和用途证据，从 `paper.md` 找偏离最大的具体页或段落，从 `figures.md` 找图号和可观测指标。打开 PDF 核查该处，然后用本稿的真实材料补足主张、对照、条件、证据或限制。对已经紧凑清楚的图，优先保留它承载的比较关系。
3. 重新编译并将报告写入新的轮次目录。用相同冻结规则比较改动前后分数、覆盖率和原页。若某项留空，检查图框、文本是否转曲以及附录是否可读。相关轮次均保留可测证据，便于挑选论证、可读性和综合分都更好的版本。
4. 以[模板得分记录](example-score.json)为可复现的参照。若研究设计与模板的偏好冲突，在稿件中保留真实的研究设计，并在修订记录中写明偏离理由。

规则指纹与示例结果可在不同工作目录复核。改写示例时从 `example/` 另存副本，保留原样例用于回归比较。
