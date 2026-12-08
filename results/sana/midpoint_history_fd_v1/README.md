# SANA-1.6B 原生 NVFP4 的 DPM-Solver++ 历史项校准

公开 Nunchaku 检查点在相同提示、种子和输入上的重复前向会产生不同的引导速度。20 步中点求解器会把前后两步的预测差加入当前更新。在 8 条留出的原生轨迹上，按更新分布 Fréchet 距离拟合历史项系数，将单步更新相对同输入 BF16 教师的平均 FD/通道从 **0.00555710 降至 0.00117418**。按配对 MSE 拟合得到 **0.00122187**。这里的 FD 在 32 维潜变量更新上测量，独立闭环生成的图像 FID 和推理延迟仍待测量。[两次图像生成的特征波动](../head_repeat_feature_effect_v1/README.md) · [原始捕获登记](../public_velocity_v1/capture.json)

## 同输入单步比较

同一原生部署在每个输入上产生两次实际前向。表中每次实现分别对两个完整高斯分布或配对误差评分，随后取算术平均。每步在 8 个提示、每个 1,024 个位置上汇总 32 通道总体均值与完整协方差。所有 20 步等权，两个天然一阶端点也计入。训练与此处留出各 8 个不同 QDiff 提示。原生检查点的 160 个融合 NVFP4 逻辑投影及每步一次去噪调用的结构均沿用原协议。[预先固定的计算方式](design.json) · [冻结的每步系数及 65 点搜索曲线](fit.json)

| 冻结系数 | 实现一 FD/通道 | 实现二 FD/通道 | 平均 FD/通道 | 实现一 MSE | 实现二 MSE | 平均 MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始中点 | 0.00516530 | 0.00594890 | 0.00555710 | 0.128933 | 0.128430 | 0.128681 |
| FD 拟合 | 0.00118384 | 0.00116452 | 0.00117418 | 0.077301 | 0.076750 | 0.077026 |
| MSE 拟合 | 0.00123019 | 0.00121355 | 0.00122187 | 0.073879 | 0.073370 | 0.073625 |

相比原始中点，FD 系数降低 FD **78.87%**、MSE **40.14%**；MSE 系数分别降低 **78.01%**、**42.78%**。FD 相对 MSE 拟合进一步降低 FD **3.90%**，配对 MSE 上升 **4.62%**。FD 改善主要来自协方差分量，原始值 0.005374，FD 拟合后为 0.000997。均值分量从 0.000184 变为 0.000177。

## 实际求解器与配对目标

在原始 FP32 噪声上复跑本机 Diffusers 调度器，用第一次原生预测推进全部 20 步。每次原生、重复和 BF16 教师计算都复用相同的当前输入 $x_i$ 与上一输入 $x_{i-1}$，同时各自保留自己的上一速度预测。对每个来源构造流预测的 $m_i=x_i-\sigma_i v_i$。设目标步为 $t=i+1$，$\alpha=1-\sigma$，$\lambda=\log\alpha-\log\sigma$，$h=\lambda_t-\lambda_i$，$r=(\lambda_i-\lambda_{i-1})/h$，$b=\alpha_t(\exp(-h)-1)$。一阶下一状态和二阶历史修正分别为

$$
F_i=(\sigma_t/\sigma_i)x_i-bm_i,\qquad H_i=-\tfrac12 b (m_i-m_{i-1})/r.
$$

测试更新为 $F_i+k_i H_i$。原始中点用 $k_i=1$，一阶用 $k_i=0$。第 1 次没有历史，第 20 次由零终态噪声规则使用一阶，对两者固定 $k=1$、$H=0$。目标始终为教师同输入的完整原始中点。对每个位置，从下一状态减 $x_i$ 后除以带符号的 $\Delta\sigma_i$。因而下面的幅度、MSE 与 FD 按该步噪声间隔归一化。每步在 $1,63/64,\ldots,0$ 上分别最小化两次原生实现的平均损失，平分优先靠近原始中点。所有候选共享权重、CFG 4.5 和 20 个时间点。

16 条轨迹的全部 320 次重建输入在舍入为 BF16 后与保存的原生 GPU 输入逐字相同。三个预测来源的每次一阶、原始中点均与 CPU Diffusers 更新逐字相同，末态也与早先独立重放的哈希一致。拟合采用 FP64 仿射矩，其与实际 FP32 加法之间的最大归一化坐标差为 $1.25\times 10^{-5}$。留出评分直接使用每个冻结系数的 FP32 下一状态。[原生与教师历史重放](../../../scripts/fid_research/sana_midpoint_replay.py) · [分布拟合与密集数值核验](../../../scripts/fid_research/test_sana_midpoint_moments.py)

## 历史项何时放大波动

下表给出留出轨迹上两次原生增量的半均方差 $E[(U_1-U_2)^2]/2$。去除历史项，得到同一步的一阶重复半均方差。最后一列为使用 FD 系数后相对原始中点的更新位移 RMS，先对每次实现计算再取均值。

| 步 | FD 系数 | MSE 系数 | 原始中点半均方差 | 一阶半均方差 | FD 系数位移 RMS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.00949 | 0.00949 | 0.00000 |
| 2 | 1 | 0.828125 | 0.01012 | 0.00841 | 0.00000 |
| 3 | 1 | 0.953125 | 0.01578 | 0.00868 | 0.00000 |
| 4 | 0.90625 | 0.75 | 0.01851 | 0.00911 | 0.02468 |
| 5 | 0.9375 | 0.703125 | 0.02350 | 0.01097 | 0.01285 |
| 6 | 0.78125 | 0.59375 | 0.02984 | 0.01334 | 0.04311 |
| 7 | 0.875 | 0.484375 | 0.03456 | 0.01506 | 0.02190 |
| 8 | 0.796875 | 0.4375 | 0.04325 | 0.01828 | 0.03350 |
| 9 | 0.71875 | 0.359375 | 0.05060 | 0.02137 | 0.04894 |
| 10 | 0.6875 | 0.21875 | 0.06482 | 0.02675 | 0.05237 |
| 11 | 0.625 | 0.109375 | 0.07323 | 0.02883 | 0.06608 |
| 12 | 0.40625 | 0 | 0.08362 | 0.03310 | 0.10355 |
| 13 | 0.171875 | 0 | 0.09816 | 0.03819 | 0.15121 |
| 14 | 0 | 0 | 0.11393 | 0.04293 | 0.19497 |
| 15 | 0 | 0 | 0.13738 | 0.05044 | 0.20597 |
| 16 | 0 | 0 | 0.16617 | 0.05875 | 0.22511 |
| 17 | 0 | 0 | 0.20647 | 0.06915 | 0.25715 |
| 18 | 0 | 0 | 0.27337 | 0.08200 | 0.31570 |
| 19 | 0 | 0 | 0.42151 | 0.09730 | 0.44767 |
| 20 | 1 | 1 | 0.09273 | 0.09273 | 0.00000 |

第 19 步原始中点的重复半均方差为 0.42151，一阶为 0.09730，比值 4.33。两种拟合在第 14–19 步都选一阶。第 5 步 FD 系数使留出 FD/通道从 0.00147 上升到 0.00163，跨步总改善有明显的步序差异。

每次删除一个留出提示并重算完整协方差，FD 拟合相对原始中点的 FD 下降范围为 **76.88%–79.17%**，相对 MSE 拟合下降 **0.66%–5.68%**。改为逐提示分别计算分布距离时，FD 拟合在 8/8 个提示上优于中点，在 4/8 个提示上优于 MSE 拟合。每次删除一个拟合提示后重训，FD 系数的最大绝对变化为 0.171875，MSE 系数为 0.15625。空间位置共享同一提示与轨迹，有效留出单位为八个提示。两次原生前向共用量化实现和输入，重复半均方差也受调用相关性影响。[逐步、逐提示、删除敏感性与重放记录](result.json)

历史缩放会改变 BF16 求解器本身。按同一留出教师历史项的平方范数计算，若仅对教师施加 FD 系数，其相对完整教师中点的平均归一化更新 MSE 约为 0.00907。这里测量冻结原生路径上的一步反事实。闭环采样应用后，潜变量、后续速度和历史都会改变，两种精度在最终图像上的 FID 响应需分别评估。

## 与已有方法的关系

Q-Sched 已在冻结量化网络的条件下，用生成图像评分搜索采样器的预条件系数。Sampling-Aware Quantization 已研究高阶求解器中的量化误差传播，并用全精度高阶方向监督低比特模型。本实验具体测量 SANA 原生 NVFP4 重复前向的波动如何进入 DPM-Solver++ 的历史差分项。每个内部时间步只拟合该项的一个系数，训练信号来自同一状态下 32 维更新增量的 Fréchet 距离。部署选择和量化特有的收益还需要完整采样的图像 FID，以及相同调度下的 BF16 对照。[Q-Sched](https://proceedings.mlr.press/v306/frumkin26a.html) · [Sampling-Aware Quantization](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_Sampling-Aware_Quantization_for_Diffusion_Models_CVPR_2026_paper.html)

从已经加载的 SANA 管线应用一套冻结系数时，可以直接替换采样器。原始 sigma 网格、20 次去噪器调用和 CFG 4.5 沿用本次拟合配置。调度器配置支持保存与重新加载。[部署代码](../../../src/blackwell_quant/research/sana_midpoint.py) · [逐步运算与序列化测试](../../../scripts/fid_research/test_sana_midpoint_scheduler.py)

```python
import json
from pathlib import Path
from blackwell_quant.research.sana_midpoint import SanaDampedMidpointScheduler

fit = json.loads(Path("results/sana/midpoint_history_fd_v1/fit.json").read_text())
pipe.scheduler = SanaDampedMidpointScheduler.from_scheduler(pipe.scheduler, fit["schedules"]["fd"])
```

## CPU 复算

从仓库根目录运行。两份归档分别保留 8 个提示 × 20 步 × 两次实现的逐通道一阶、二阶矩和配对误差矩。第一条命令直接用已发布的矩核对全部搜索系数与留出分量。后两条分析命令从原始本地轨迹重新构造全部 FP32 更新。[拟合矩](fit_moments.npz) · [留出矩](heldout_moments.npz) · [实验驱动](../../../scripts/fid_research/sana_midpoint_history_fd.py)

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/verify_sana_midpoint_moments.py
.venv/bin/python -m unittest test_sana_midpoint_moments test_sana_midpoint_replay
.venv/bin/python scripts/fid_research/sana_midpoint_history_fd.py fit
.venv/bin/python scripts/fid_research/sana_midpoint_history_fd.py evaluate
```
