# 从解码图像 FD 反传到 SANA 最后一步的 32 个通道

32 个通道各自沿图像 FD 梯度更新，在八条拟合提示上优于共享系数；换到另外八条提示后，共享系数在两次原生速度观测上都更好。每个分数使用 8 张 QDiff 末步替换图和相同的 400 张 MJHQ 原生锚点图，对 2,500 张独立 MJHQ 训练参考图计算完整 2,048 维经验高斯 Fréchet 距离。独立普通部署的 MJHQ FID 与此处的混合提示锚点 FD 有不同的样本构成。[实验协议](protocol.json) · [共享系数实验](../terminal_velocity_blend_v1/README.md)

| 最后一步更新 | 拟合图像 FD | 留出图像 FD，首次速度 | 留出图像 FD，重复速度 |
| --- | ---: | ---: | ---: |
| 原发行版 | 89.542593 | 89.808469 | 89.825121 |
| 共享系数 −0.5 | 89.532562 | **89.781390** | **89.804444** |
| 逐通道 FD 梯度，半径 0.25 | 89.526576 | — | — |
| 逐通道 FD 梯度，半径 0.5 | **89.520159** | 89.811271 | 89.833632 |

固定原生前 19 步，在末步第 c 个通道计算 `v20[c] + a[c] × (v19[c] − v20[c])`。在零更新处对完整经验图像 FD 求特征导数，经过 clean Inception、实际 BF16 DC-AE 和末步 DPM 更新回传。RGB 字节舍入采用直通估计，缩放用可微近似导数，各前向重建的原始 RGB 与特征均逐字相同。梯度收据中沿用的 `cpu_gpu_feature_*` 字段在本实验比较两条 CPU 路径，一侧从保存的 PNG 提取特征，另一侧从可微解码图像提取特征。训练 FD 的 32 个通道导数有 18 个正、14 个负。在逐通道绝对值上限内，沿每个通道导数的反方向更新，再用实际解码并保存的 PNG 比较两个半径。半径 0.5 的线性预测 ΔFD 为 −0.045659，实际为 −0.022435；留出相对原发行版为 +0.002802、+0.008512。两次留出共享最初的前缀，各自使用同输入重复观测得到的最后两步速度。[拟合与物理候选](fit.json) · [逐行留出结果](result.json)

## 对照教师误差与原生重复误差

在相同八个训练提示、同一批末步状态上，分别求同状态 BF16 教师速度 MSE、两次原生速度差的半均方和图像 FD 对 32 个系数的导数。教师和重复误差梯度的 32 个通道均为负，两个梯度的余弦为 **0.9997**。图像 FD 梯度分别与二者的余弦为 **−0.2717、−0.2683**。各通道图像 FD 梯度绝对值和局部教师 MSE 的 Spearman 相关为 **0.0480**。仅根据局部误差大小挑选通道，很难重现本次端点目标给出的更新方向。[逐提示局部梯度与统计](gradient_agreement.json)

在固定同一组 FD 特征导数的条件下，枚举 35 种不重复的四对四提示二分。两半图像梯度同号的通道比例平均为 **45.18%**，平均余弦为 **−0.1323**；共享系数方向在八条单提示贡献中有七条同号。对每个提示先减去 32 通道均值，不同提示之间通道差异向量的平均内积为 **−2.49×10⁻⁶**。用正部截断估计可重复的通道分量，收缩权重为零，对应已测的共享系数。每条贡献都使用同一完整面板的 FD 特征导数，35 种分法共享这些数据。[八条完整梯度](gradient.json) · [带共享、收缩和逐通道候选的 MJHQ120 直接优化协议](../mjhq_channel_gradient_v1/optimizer_protocol.json)

## 核验及复现

独立程序从 PNG 重提 32 个拟合端点和 48 个留出端点的特征，其中本实验新增 32 张图，其余为经过指纹核验的原始与共享系数对照。重算全部 FD 的最大绝对差为 5.55×10⁻¹³。拟合八条 CPU 解码器输入梯度各用 92–103 秒，合计 772.8 秒。卷积反向使用实际 BF16 操作数的 FP32 伴随计算并将结果转回 BF16。在单线程 128 像素数值检查中，改用行连续 BF16 矩阵输入使整个解码器输入梯度用时从 26.93 降至 2.19 秒，输出梯度逐位相等。这里的时间用于离线拟合和数值检查。[独立复算](verification.json) · [128 像素反向数值检查](backward_layout.json) · [拟合特征](fit_features.npz) · [留出特征](heldout_features.npz)

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
.venv/bin/python scripts/fid_research/sana_terminal_channel_fid.py run
.venv/bin/python scripts/fid_research/sana_channel_gradient_agreement.py
.venv/bin/python scripts/fid_research/verify_sana_terminal_channel_fid.py all --exact-cotangent
```
