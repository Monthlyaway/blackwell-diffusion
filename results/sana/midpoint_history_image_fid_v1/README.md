# 用生成图像 FID 选择 SANA 中点历史项的阻尼

在同一条 20 步 DPM-Solver++ 轨迹上，权重量化会同时改变当前步和前一步的预测。中点公式用两者之差计算二阶修正。此前在 8 条校准轨迹上为每个二阶步骤拟合了两套系数，分别最小化原生 NVFP4 更新量相对 BF16 的 32 维高斯 Fréchet 距离和配对 MSE。两套系数在后半段都降低了历史项权重。这里用完整生成图的 Clean-FID 选择部署，并检验同一套系数在 BF16 上的效应。[机制实验](../midpoint_history_fd_v1/design.json) · [冻结系数](../midpoint_history_fd_v1/fit.json)

| 搜索臂 | 推理部署 |
| --- | --- |
| stock | 发行版 NVFP4，使用原始 Diffusers 调度器，所有中点系数为 1 |
| fd | 同一发行版，第 2 至 19 步使用 Fréchet 拟合系数 |
| mse | 同一发行版，第 2 至 19 步使用配对 MSE 拟合系数 |

三臂共用原始时间网格、首末一阶更新、输出头、VAE 和文本缓存。使用 1024×1024、CFG 4.5、batch 1，在同一张 RTX 5090 上串行生成。每张质量图的执行回执核对实际去噪器的 20 次调用、两条 CFG 分支的时间步、调度器的 20 次调用、首末一阶更新及 18 次二阶更新的系数。发行版有 160/200 个原生 NVFP4 目标投影，BF16 使用原模型的全部投影。[物理部署与校验](../../../scripts/fid_research/sana_midpoint_image_deploy.py) · [评测协议](protocol.json)

## 搜索与独立确认

在原有 400 条搜索提示词及对应种子上，用两个新进程各交错生成三臂，得到 2,400 张新图。两次分别与同样的 400 张 MJHQ 真实 JPEG 计算普通图像 FID。按两次 FID 的算术均值取最小值，精确并列依次取 stock、fd、mse，同时冻结排名最高的非 stock 方案。发行版既有搜索结果已公开。本实验的发行版控制在每次进程内与候选一同重新生成。[搜索清单](../../fid_protocol/search400.json)

确认集沿用 CFG 实验预先划分的 400 条提示词，搜索、确认及机制拟合与诊断轨迹之间已核对提示词和样本标识的隔离。两组 MJHQ 队列还核对真实 JPEG 内容与类别平衡。对同一批确认种子生成四组共 1,600 张新图，分别运行发行版 NVFP4 与全 BF16，每种精度均测 stock 和已冻结的非 stock 方案。即使全局搜索赢家为 stock，仍执行全部四臂。报告 NVFP4 全局赢家减 stock 的差值、两个精度下非 stock 减 stock 的差值及其精度交互项。交互项等于 NVFP4 差值减 BF16 差值。负值表示相同修改在 NVFP4 上更有利。每个对比用 10 个按类别均衡的配对删组给出近似 t(9) 灵敏度区间。[独立确认清单](../public_cfg_image_fid_v1/confirm400.json)

评分使用标准 Clean Inception 2048 维特征、无偏样本协方差、GPU batch 8，评分时关闭 TF32。质量计分与计时分别执行。四臂在一个交错计时会话中各预热 3 次，再同步测 10 次。计时包含已缓存文本嵌入的加载和传输、20 步去噪、VAE、PIL 转换，移除质量观测钩子，在保存 PNG 前结束。报告各臂的秒/图中位数、各精度下候选与 stock 的延迟比、以及相同调度下 BF16 相对 NVFP4 的耗时比。[生成、选择与核验代码](../../../scripts/fid_research/sana_midpoint_image_fid.py)

## 运行

从仓库根目录按顺序执行。每次启动均核对本地模型、评测器、队列和注册实现的指纹。可选的 smoke 使用机制实验的一条校准提示词验证两种精度及三种调度。图像按每条提示词保存原图、哈希和共用同一进程的逐臂观测，未完的提示词在恢复时重生成全部臂。

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
driver=scripts/fid_research/sana_midpoint_image_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
.venv/bin/python "$driver" smoke
.venv/bin/python "$driver" search-a
.venv/bin/python "$driver" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" select
.venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_sana_midpoint_image_fid test_sana_midpoint_image_deploy
```

`search-a/completion.json` 与 `search-b/completion.json` 分别给出当次三臂 FID。`selection.json` 记录两次得分、均值、配对区间和冻结选择。`confirmation.json` 和 `confirm/latency.json` 保存独立四臂计分、交互项、各臂计时、图像及特征来源。完成后可在 CPU 上重新对照特征与图像哈希、执行轨迹、分数、选择与计时。
