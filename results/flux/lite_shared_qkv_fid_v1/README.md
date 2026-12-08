# FLUX.1-schnell Lite 的 Q/K/V 输入共享实验

公开 Lite NVFP4 权重在 76 组 Q/K/V 中各有三份逐字节相同的 BF16 `proj_down` 和 `smooth_factor`。其中 19 组处理双流图像，19 组处理双流文本，38 组处理单流联合序列。公开实现对同一输入分别执行三次融合的激活量化和低秩 DOWN。全量权重归档、张量布局和每组共享参数的摘要见[输入审计](input_audit.json)。

共享实现为每组三个投影只执行一次原生 FP4 量化和 DOWN，再用同一份激活编码、局部比例和 FP32 秩缓冲执行三个原生 GEMM。每个投影保留自己的打包权重、UP、偏置和缩放。两个管线持有相同的权重对象、各自独立的调度器和注意力处理器，临时张量限于一次 Q/K/V 调用。候选只改变已安装 Lite 注意力处理器的投影函数。理论上四步可省下 608 次融合输入调用。实际调用数、速度及原子累加舍入造成的图像差异由硬件实验测量。

第一条训练提示的 GPU smoke 记录同种子原始、原始重复和共享部署。它核对实际输入对象、两套图的真实算子数和三个消费者的缓冲身份，并在图像、文本及联合路径各取一次同输入的原生 FP4 编码/比例逐位比较、低秩结果差和同权重输出重复测量。CPU 已逐个核验两个软件栈生成的 128 个初始噪声/位置 ID，首 13 条也与公开计时协议的摘要一致。主环境四项计分测试、隔离环境六项图与续跑测试通过。隔离环境测试为真实算子注册了 CPU 测试实现，硬件图像和时间见完成后的结果文件。

128 条 MJHQ 训练提示上两臂按提示交错普通生成，每臂前 13 张同时用于端到端时钟，3 次预热后记录 10 次。训练的实际 clean Inception FID128 严格下降且中位时间比不超过 1.05 才选择共享。对 256 条与训练不重合的确认提示，复核公开 Lite 的原始 PNG 和特征，只生成共享臂。该确认集曾用于其他 FLUX 比较。报告两种 FID256 以及 8 个配对删组对差值的近似 95% 区间。单种子配对仍包含原生运行间不确定性。

在仓库根目录按顺序运行。主环境使用相同 clean CUDA Inception 评分配置。候选未通过时，两条留出命令会保存停止决定，新增留出图数为零。

```sh
lite=artifacts/software/nunchaku_lite_public_v1/env/bin/python
driver=scripts/fid_research/flux_lite_qkv_driver.py
scorer=scripts/fid_research/flux_lite_qkv_score.py
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
"$lite" "$driver" smoke
"$lite" "$driver" train
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python "$scorer" train
"$lite" "$driver" holdout
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python "$scorer" holdout
```

协议和实现分别见[预登记](protocol.json)和[代码及输入绑定](implementation.json)。结果路径依次为 `smoke.json`、`latency.json`、`train/render.json`、`selection.json`、`holdout/render.json`（通过训练时）和 `confirmation.json`。完整 PNG 与逐图续跑记录写入 `artifacts/calibration/flux_lite_shared_qkv_fid_v1`。

## 5090 实测

在相同权重和 128 条提示上，共生成 256 张训练图。分别量化 Q/K/V 时 FID128 为 **176.610198**，共享输入后为 **178.713042**，配对差 **+2.102844 [−4.854220, +9.059908]**。单图耗时中位数分别为 **1.101580** 和 **1.082590 秒**。硬件 smoke 观测到每图融合激活量化和 DOWN 从 **1,672** 次减少至 **1,064** 次，原生 GEMM 仍为 **1,672** 次。候选满足延迟界限，FID128 未下降，按预登记规则保留原始计算，新增留出图数为零。[训练像素评分及配对区间](selection.json) · [物理算子计数与误差](smoke.json) · [时钟](latency.json)
