# SANA 原生末步前馈输出投影的图像 FID 优化

公开 SANA-1.6B NVFP4 第 19 号 transformer block 的 GLUMBConv 输出使用融合的 GLU 输入量化与 rank-32 DOWN，然后在原生 FP4 GEMM 中应用 UP。本实验只调整最后一次去噪调用中的 UP。打包矩阵为 BF16 的 2304×32，其中 2240 行参与实际输出。原生 `point_conv` 不启用偏置，发布文件内对应的 2304 个偏置值均为零。用于生成的 BF16 图像输出头保持原始权重。[物理布局与来源](geometry.json)

在 8 条历史 BF16 校准轨迹上保留每步 13 个 GLU 后 token，共 2,080 行。CPU 重放测得原生低秩分支和 FP4 主分支的输出 RMS 分别为 **19.73**、**5.78**，输入 FP4 量化相对 L2 误差为 **5.24%**。在现有 32 维 DOWN 坐标上，以局部教师残差为目标求秩一最小二乘更新。首方向解释该坐标内可拟合残差能量的 **39.9%**。舍入至原生 BF16 布局后，18,825 个有效 UP 参数改变。拟合输入上的输出改变量 RMS 为 **0.04748**，原始输出自身舍入的 RMS 为 **0.03341**。

| 历史 CPU 局部教师输出 MSE | 发布 UP | 正向校准端点 | 变化 |
| --- | ---: | ---: | ---: |
| 拟合 8 条轨迹 | 0.0532063 | 0.0502907 | −5.48% |
| 留出 8 条轨迹 | 0.0505107 | 0.0479514 | −5.07% |

这些数值衡量教师激活上的局部近似。实际轨迹会受到上游量化、原生原子累加和调度器的影响，图像 FID 单独决定是否使用该方向。[CPU 重放与按步结果](geometry.json)

## FID 训练及确认

在 MJHQ 训练面板上，对每条提示从固定种子运行完整 20 步发布管线。在末步从原生实现读取最终 FF GEMM 的真实 FP4 编码、FP8 局部尺度、FP32 rank 缓冲、残差和门值。GPU smoke 分别在发布权重和实际装载的正向权重上，将同一次运行的真实 GEMM 输出、门控结果、CFG 速度、调度器隐变量和最后 RGB 像素同重放逐位核验。门控是否融合舍入由实际中间值判定。同一训练提示的所有候选共用完全相同的原生前缀和 rank 累加结果。

取发布 UP 为零点、经 CPU 校准并舍入后的权重为 +1，沿该物理方向对 −1、0、+1 分别实际渲染 120 张 PNG，计算与对应 JPEG 的标准 CUDA clean Inception FID。三个实测点确定一条局部二次曲线。若曲线极小点在开区间内，且舍入后是新的物理权重，则只额外渲染并计分这一个点。所有候选中实际 FID120 最低者胜出。零点优先处理平局。

非零胜者进入与训练不重叠的 400 条提示确认。每条提示由两臂分别普通生成，完整执行 20 步。候选部署驻留两份 20 块原生模块，最后一次调用切换到已加载所选 UP 的模块，每一步实际执行的去噪层数及原生 GEMM 次数与发布模型相同。此实现增加显存占用。确认面板曾用于其他 SANA 实验。报告配对 FID400、10 组平衡删组区间，以及相同提示上的交错端到端时钟。每臂预热 3 次后计时 10 次；计时图像直接用于对应质量样本。FID400 降低且中位延迟比 ≤1.05 方获得后续终评资格。[预登记](protocol.json)

## 120 图选参

对同一组 120 条原生轨迹重放三种末步 UP，原权重的 FID 为 **175.62504**，教师残差给出的正向更新为 **175.64498**，反向更新为 **175.58693**。三点拟合没有给出可评测的区间内极小值，实际测得的最小值选中了反向更新。与原权重的训练差为 **−0.03811**。这份打包张量已冻结用于另 400 条提示的完整部署确认。[三点 FID](stencil.json) · [图像来源与冻结选择](selection.json) · [实际 UP 权重](selected_up.safetensors)

## 400 图普通部署确认

在另 400 条提示上，两臂共生成 800 张完整的 20 步图像。原版 FID400 为 **105.20819**，冻结的反向 UP 为 **105.37705**。候选减原版为 **+0.16887**，十个类别平衡组的配对删除区间为 **[−0.82062, +1.15835]**。两臂分别预热三次并计时十次，中位耗时为 **0.55341、0.55293 秒/图**。该会话同时驻留原生模块的原版和修改副本，未测量峰值显存。候选通过延迟条件，FID 点估计超过原版，按预登记规则关闭共同 5,000 图晋级。[普通生成与图像 FID](confirmation.json) · [原始时钟](confirm400/latency.json) · [终评规则](../ff_up_final5000_v1/design.md)

## 复现

从仓库根目录执行。GPU 阶段使用项目主环境及离线权重。缓存位于 `artifacts/calibration/sana_ff_up_fid_v1`。训练阶段为节约完整去噪调用，需暂存约 2 GB 末步张量及各臂 PNG。发布 C++ 调试接口按整个末步复制中间值到主存，磁盘仅保存最终 FF 重放所用字段。

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_ff_up_geometry.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest test_sana_ff_up_geometry test_sana_ff_up_fid
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_ff_up_fid.py register
.venv/bin/python scripts/fid_research/sana_ff_up_fid.py smoke
.venv/bin/python scripts/fid_research/sana_ff_up_fid.py train
.venv/bin/python scripts/fid_research/sana_ff_up_fid.py confirm
```

八项 CPU 回归测试通过。硬件 smoke 完成后写入 `smoke.json`，直接 FID120 有限差分与所选权重分别见 `stencil.json`、`selection.json` 和 `selected_up.safetensors`。确认结果或训练零更新决定写入 `confirmation.json`。
