# 实验暂停归档 — 2026-12-06

用户要求停止当前 GPU 进程、归档实验，并将全部仓库改动分批 commit。唯一实验服务 `nvfp4-frozen-campaign-20261206.service` 已于 **2026-12-06 23:05:01 CST** 停止，主进程及其生成子进程退出，`nvidia-smi` 计算进程列表为空。总研究 goal 已设为 **paused**，没有完成声明。未经用户恢复指令，不启动实验或按旧交接中的命令重建队列。

## 停止位置

| 模型 | 冻结组数 | 已生成图片 | 完整五指标评分 |
| --- | ---: | ---: | ---: |
| SANA | 4 | 20,000 | 4 组，各 5000 |
| FLUX | 4 | 20,000 | 4 组，各 5000 |
| PixArt | 5 | BF16 3671，其余 0 | 0 组 |

累计 **43,671 张**冻结测试图片，8/13 组完整完成。停止后核对了每组 PNG 文件名与 `samples.jsonl`：无缺记录图片、无缺图片记录，PixArt BF16 的 3671 条记录均为唯一文件名。此处是断点元数据检查，没有重新运行评分或逐张解码全部图片。

PixArt BF16 最后已记录样本为 `ba706f06403c1de9ae9215eefa8fad27a54579aa`，seed `576601840`。PixArt 五组独立测速已完成，保存于 `results/pixart/benchmark_frozen.json`；BF16 生成尚余 1329 张，后续四个量化组及五组完整评分仍待执行。

## 已有结论与未完成研究

[完整阶段报告](../../../results/reports/final5000/report.md)含 SANA 与 FLUX 八组。当前 FLUX I3 相对自定义 SVD 和官方 native 控制的 ImageReward、LPIPS、PSNR 退化，不能据局部层 MSE 改善宣布生成质量成功。详细解释见 [FLUX 结果分析](../../FLUX_TEST5000_RESULT.md)。PixArt 当前没有足以支持最终方法比较的完整测试结果。

[论文研究地图](../../PAPER_RESEARCH_MAP.md)、[目标续接约定](../../GOAL_CONTINUATION.md)以及固定 NVFP4 网格、文本 K/V 保护范围的代码准备均保留。后两项只完成已记录的 CPU 验证，真实 CUDA 控制仍未执行。阶段 0 完整结束后的研究迭代尚未开始；已观察的 test5000 不能重新视为未见测试集。

## 归档内容与存储位置

- `state.json`：13 组逐组状态、断点、元数据 SHA256 与归档起始 commit。
- `experiment_records.tar.gz`、`experiment_records_index.json`：327 个原始实验日志、数据清单和指纹记录，以及每个文件的 SHA256；tar 内路径相对仓库根目录。
- `local_assets.jsonl.gz`、`local_assets_summary.json`：`artifacts/` 与 `results/` 共 87,468 个本地文件的路径、字节数、mtime 和链接目标，逻辑总大小 537,731,582,304 字节。未对这些大文件重新做全量内容哈希；此清单是原地保留索引，不是独立备份。
- `service.txt`、`stop_journal.txt`、`gpu.txt`：停止后服务和 GPU 状态。transient unit 已被 systemd 回收，因此停止后的完整启动属性不可再读；原参数保存在实验日志快照和历史恢复文档中。
- `python_packages.txt`、`vendor_repositories.json`：94 项已安装 Python 包版本，以及两个干净的运行依赖源码仓库版本。
- `git_status_before.txt`：开始归档时工作区状态；本次实际提交清单另见 `commits.md`。

模型权重、校准张量、embedding、原始生成图片继续保留在原路径，沿用既有 `.gitignore`，不把约 500 GiB 原始实验资产塞入 Git。提交包含源代码、研究记录、全部未提交报告/指标/运行元数据、完整论文库和此次归档。

论文库中的四个嵌套仓库已转换为普通源码快照，remote、固定 HEAD、tree 与 852 个上游跟踪文件的逐文件哈希见 [源码来源](../../../papers/SOURCE_REPOSITORIES.md)。原 `.git` 完整保存在 `artifacts/archive/20261206-paused/nested-git/`。运行时 `vendor/` 两个仓库未移动。

## 用户恢复研究后

先读取 `state.json` 和当前交接。复用原冻结配置、图像、评分与独立 benchmark，继续 PixArt BF16 剩余样本，然后依次执行 `svd_iter_r32`、`i7_combined_ff`、`svd_iter_r32+gptq`、`i2_discrete_mixed`，最后统一评分和报告。既有单图恢复逻辑会验证图片及记录，并跳过有效样本；本次没有改变恢复代码或冻结实验。

恢复后仍按原目标完成阶段 0，再根据完整结果及论文地图开展后续研究。本归档不触发自动续跑。
