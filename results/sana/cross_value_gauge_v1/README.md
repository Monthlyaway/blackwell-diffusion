# SANA 交叉注意力 V/O 通道缩放

**官方 INT4 检查点的 V 通道放大，在其后继 O 投影中得到了倒数补偿。** 20 个块中，每个块的有效 O 列范数比与 V 增益的 Spearman 相关均在 −0.9999 至 −0.9919 之间。把官方 V 增益直接移植到第三方 NVFP4，在本次测试的两种重打包方式下均提高了留出激活的输出误差。该实验测量局部投影误差，图像 FID 与时延需要端到端测量。[原始结果](measurements.json) · [替换实验](replacement.json)

## 投影与物理表示

对第 j 个通道，用官方原始 BF16 V 权重相对于 BF16 教师对应行的最小二乘斜率估计正增益 dⱼ。固定每个注意力头的注意力矩阵 A 时，V 权重与偏置同乘 d 得到 A(V diag(d)) = (A V) diag(d)。Nunchaku 的 fused K/V 输出在通道维先放 20 个 K 头，再放 20 个 V 头。每头 112 个连续通道，注意力输出直接展平 20 × 112 后进入 O。单头单通道的数值夹具对照了独立的分头实现。真实 BF16 Q/K 重放中，官方 V 的实际注意力输出与教师注意力输出乘以 d 的相对残差为训练 0.460%、留出 0.468%。残差包含 V 权重和 bias 的逐字误差、矩阵乘法及注意力输出的 BF16 舍入。[上游 SANA 注意力](../../../vendor/nunchaku/src/SanaModel.cpp) · [测试](../../../scripts/fid_research/test_sana_cross_value_gauge.py)

以列向量记输入，令 M 为解包并应用组尺度的主支路，C 为行外尺度，S 为运行时平滑向量，U 与 D 为 rank-32 两因子。忽略动态输入量化与算术舍入时，有效权重为

\[
W_{\mathrm{eff}} = \operatorname{diag}(C) M\operatorname{diag}(1/S)+UD.
\]

原生核先让低秩下投影读取原输入，再在主支路上做 BF16 除法与动态量化。低秩支路在预量化的输入上工作。上游 DeepCompressor 支持将输出投影的平滑折叠进 V。按融合方式导出时，它将运行时 S 写成单位量，未融合时则对 rank-down 做相应的反向变换。这些源代码解释了实现允许的两种表示，各检查点采用的实际缩放由物理参数和实测结果判定。[量化核](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh) · [DeepCompressor 平滑](../../../vendor/deepcompressor/deepcompressor/app/diffusion/quant/smooth.py) · [导出器](../../../vendor/deepcompressor/deepcompressor/backend/nunchaku/convert.py)

官方 20 个 O 的有效 44,800 个运行时平滑参数全为 1。其主支路使用有符号四比特二补码及每 64 元素一组的 BF16 尺度。公开 NVFP4 的 M 使用 E2M1 码和每 16 元素一组的 E4M3 微尺度，另有逐行 BF16 外尺度。两者的 O bias 均与教师完全相同，40 个 K 权重或偏置张量也与教师相同。公开 NVFP4 第 5 个块（从 0 编号）的 O 平滑全为 1。余下 19 块中，官方 d 与公开 NVFP4 的 1/S 的通道排序相关为 0.9623 至 0.9994。两种发布方法往往强调相似的通道，实际乘数大小随块及通道而变。[参数比较](measurements.json)

官方 O 的有效矩阵相对于教师的逐块 Frobenius 相对误差中位数为 46.46%。换回教师 V 坐标、比较 W_eff diag(d) 后，中位数为 14.20%，20/20 块都降低。各块的通道中位数 dⱼ‖W_eff[:,j]‖/‖W_teacher[:,j]‖ 在 1.0053 至 1.0094 之间。只保留主支路时，补偿后的中位权重误差为 45.68%。这些统计同时支持倒数补偿和保留 rank-32 支路的必要性。[逐块权重分解](measurements.json)

## 真实激活重放

在每个块中，训练和留出各使用 8 个互不重叠的原始 1024 px BF16 教师提示。每个提示的 20 个去噪步骤都取一条负向 CFG token 和一条正向 token，按固定位置轮换，每块每折 320 个真实 token。主指标对保存的真实 O 输入使用理想 V 增益，并模拟其 BF16 舍入。另一路用缓存 caption、真实查询输入及实际 BF16 V 权重和 bias，在固定教师 Q/K 下重算注意力再评价 O。CPU 教师注意力相对已存 GPU O 输入的重放误差为训练 0.278%、留出 0.112%。表内为汇总全部块和 token 后的相对 L2 百分数。[预登记](protocol.json) · [样本与源码绑定](execution.json)

| O 投影及 V 设置 | 训练总误差 | 留出总误差 | 留出权重项 | 留出输入量化项 | 留出算术项 | 留出固定注意力重放 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 公开 NVFP4 原始 | 3.795 | 3.423 | 1.820 | 2.894 | 0.239 | 3.423 |
| 官方 INT4 原始 | 4.039 | 3.595 | 1.805 | 3.089 | 0.342 | 3.593 |
| NVFP4 仅 V 和 S 乘 d | 132.709 | 134.676 | 134.694 | 2.911 | 0.586 | 134.679 |
| 上行再将 rank-down 各列除以 d | 3.806 | 3.435 | 1.820 | 2.910 | 0.238 | 3.457 |
| NVFP4 重新量化主权重，单位 V 增益 | 3.928 | 3.755 | 2.359 | 2.905 | 0.241 | 3.755 |
| NVFP4 重新量化主权重，叠加官方 V 增益 | 4.104 | 3.911 | 2.559 | 2.947 | 0.236 | 4.005 |

分解使用连续三段有符号输出差。权重项为有效线性投影相对 BF16 教师的误差，输入量化项加入 V 乘法和 S 除法舍入以及四比特激活编码，算术项加入分组累加与低秩支路的输出舍入。各项含相关性的交叉项，不能把表中百分数直接相加。官方 INT4 重放按 64 列一组计算精确整数点积，模拟 BF16 的部分和转换、尺度乘法及逐组 FMA。NVFP4 重放使用原组 16 的 E2M1 动态输入码、E4M3 尺度、BF16 行尺度/bias 结点和 rank-32 加法。GPU 近似倒数、张量核内部累加顺序与低秩并行规约未作逐指令重现。[实现与算术边界](../../../scripts/fid_research/sana_cross_value_gauge.py)

仅调 V 和 S 会破坏低秩项。连同 rank-down 反向补偿后，留出输出相对原公开 NVFP4 的差异为 0.962%，总误差为 3.435%。另外，单位增益重新量化在 20/20 块降低了未加权的权重 Frobenius 误差，但 19/20 块提高了留出真实激活上的输出误差。这说明直接拿权重误差筛选这个投影会选择错误方向。[逐块矩阵与输出](measurements.json)

## 替换原有平滑的后续对照

初次实验发现官方 d 与公开 1/S 高度相关，叠加二者可能重复放大同一批通道。观察到这一结果后，另行登记了固定的四项对照，复用了同一批训练和留出样本。所有方法均将运行时 S 设为 1，重打包时沿用公开逐行外尺度和 rank-up。该组实验属于探索性数据复用。[补充登记](replacement_protocol.json)

| 输入归一化和主权重 | 训练总误差 | 留出总误差 | 留出固定注意力重放 |
| --- | ---: | ---: | ---: |
| 取消平滑，单位 V 增益，重打包 | 4.428 | 4.276 | 4.276 |
| 将公开 1/S 折入 V 和 rank-down，保留主权重 | 3.795 | 3.423 | 3.446 |
| 将公开 1/S 折入 V 和 rank-down，重打包主权重 | 3.928 | 3.755 | 3.778 |
| 以官方 d 替换公开 1/S，重打包主权重 | 4.082 | 3.917 | 3.916 |

单纯折叠公开原有的 1/S，留出输出相对原公开检查点只移动 0.111%。用官方 d 完整替换原归一化后，留出总误差上升到 3.917%，20/20 块都未优于原公开 NVFP4。叠加与替换两条路线都未达到登记的晋级条件，本次结果不支持为它们分配图像 FID 或延迟测量预算。[补充结果](replacement.json)

## 复现

权重和尺度反解检查使用上游 DeepCompressor 的实际打包器。另一个 CPU 检查调用 Nunchaku 单文件主机装载函数，比对官方全部 956 个张量的字节，并验证原目录装载函数选中的公开文件。对两种格式所有 20 个块额外选取 2,920 个标量，直接从 tile 内的位置读取码及微尺度，与解出的逻辑矩阵逐项比对。五项测试覆盖整数布局、独立分头 softmax、E2M1 舍入、低秩缩放恒等式和 BF16 逐组累加。[装载检查](loader_checks.json) · [回归测试](../../../scripts/fid_research/test_sana_cross_value_gauge.py)

```bash
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/sana_cross_value_gauge_plan.py
.venv/bin/python scripts/fid_research/sana_cross_value_gauge.py --verify
.venv/bin/python scripts/fid_research/sana_cross_value_gauge_replace.py verify
.venv/bin/python scripts/fid_research/sana_cross_value_gauge_loader.py
.venv/bin/python -m unittest -v test_sana_cross_value_gauge
```
