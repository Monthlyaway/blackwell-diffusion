# SANA 末步速度混合的图像 FID 搜索

在公开 Nunchaku SANA-1.6B 原生 NVFP4 上，以两轮实测图像 Clean-FID400 的均值选择末步速度混合权重。每轮使用相同的 400 条 MJHQ 开发提示词、种子与匹配参考图，原生生成进程各自独立。[搜索协议](protocol.json) · [代码与环境哈希](implementation.json) · [提示词与种子](../../fid_protocol/search400.json)

原生重复前向在末两步都有波动。对之前 8 条 QDiff 训练轨迹，向第 19 步引导速度插值时，使终步速度与同输入 BF16 教师的逐点 MSE 最小的权重为 0.29987，使两次原生速度半均方差最小的权重为 0.48630。MJHQ 实验直接按最终生成图的 FID 选择权重。[原生轨迹上的误差与重复方差](../terminal_velocity_blend_v1/local_fit.json)

设 $v_{19}, v_{20}$ 为各自在原始第 19、20 步输入和时刻上已经完成 CFG 的 FP32 速度。前 19 次求解器更新均取原始结果，最后一次按 $v_{20}+a(v_{19}-v_{20})$ 更新。候选依次为 0、−0.5、0.25、0.5、1。所有候选共用同一套权重、CFG 4.5、DPM-Solver++ 的 20 个时刻和 1024 像素原生管线。0 对应发行版的标准求解器。非零部署保留倒数第二个速度，在最后一步执行混合；每图均调用去噪器 20 次。[普通推理调度器](../../../src/blackwell_quant/research/sana_terminal_blend.py)

每条搜索提示运行一次完整的原管线，取得最终 RGB。程序保留两次实际引导速度、末步输入与更新前的求解器状态，分别执行五次末步更新和完整 BF16 DC-AE 解码。系数 0 必须复现本次完整生成的末态张量以及 RGB 字节。每个候选的 PNG、生成输入及末态摘要、两分支的 20 次时刻、每步求解器阶数均绑定至同一行。硬件冒烟测试还用同一条原生速度序列逐步驱动五个部署调度器，将每个部署末态与其回放末态逐字比较。[前缀捕获与末步回放](../../../scripts/fid_research/sana_blend_image_replay.py)

一轮包含 400 次完整原生生成、2,000 次附加末步解码和 2,000 张用于评分的候选图像。两轮合计 800 条原生轨迹和 4,000 张评分图。每轮独立从 PNG 和 400 张真实参考图提取 2048 维 Clean Inception 特征，TF32 关闭，特征批大小为 8。对每个候选先分轮计算 FID，再取算术均值。精确同分按公布的顺序选择，同时封存最佳非零权重。程序保存进程启动标识和提示顺序；中断重试使用新的独立尝试目录，核验用选中的完整进程回执。[选参与复核](../../../scripts/fid_research/sana_blend_image_search.py)

独立的 400 条确认提示上，每条在原生和 BF16 两种精度下分别生成普通求解器和选中非零求解器的图像。此阶段单独交错测量实际 batch-one 端到端延迟。搜索阶段的前缀复用速度只计入搜索成本。[留出队列及计时协议](holdout_protocol.json)

在仓库根目录运行以下命令。两个搜索命令各启动一个进程。CPU 测试使用安装的 SANA 管线、原版 Diffusers 调度器、小型去噪器与解码器，逐候选对照普通部署 RGB；实机冒烟需单独运行。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
driver=scripts/fid_research/sana_blend_image_search.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_sana_blend_image_search
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
.venv/bin/python "$driver" smoke
.venv/bin/python "$driver" search-a
.venv/bin/python "$driver" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" select
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

## Independent ordinary deployment

The held-out comparison generates four fresh 1024×1024 images per prompt. It crosses the released NVFP4 and BF16 transformers with the original solver and the frozen best nonzero coefficient. This covers the nonzero policy even when the overall search winner is stock. All four deployments use constant CFG 4.5, the original 20 timesteps and the same 400 category-balanced MJHQ references. This cohort is disjoint from the 400 search prompts and the 16 QDiff mechanism prompts. Earlier CFG and midpoint studies also evaluated this cohort. [Holdout registration](holdout_protocol.json)

During quality generation, the observers check both classifier-free branches, all 20 solver conversions and the actual guided velocity passed to each conversion. Each set of four saved images is bound to one generating process by its RGB hashes. The ten synchronized timing calls per deployment follow three warmups and use the ordinary pipeline with the observers removed. All four FIDs, their ten paired delete-group results and the native-minus-BF16 interaction are recalculated for the deployment report. [Holdout driver](../../../scripts/fid_research/sana_blend_image_holdout.py) · [Observed deployment](../../../scripts/fid_research/sana_blend_image_deploy.py) · [FID–latency panel](../../../scripts/fid_research/plot_sana_terminal_blend.py)

```bash
driver=scripts/fid_research/sana_blend_image_holdout.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
.venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```
