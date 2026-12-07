# 从解码后的图像分布学习 SANA 的末步加性偏移

在 8 条 QDiff 末步拟合图上，直接从图像 FD 反传得到的 32 通道加性偏移使实测 FD 下降 0.000902，一阶预测下降 0.000803。换到另外 8 条提示后，首次和重复原生速度的实测差分别为 **-0.000860 和 +0.000124**。每项为 8 张新解码的 1024² PNG 加 400 张固定锚点图，对真实 2500 张的分布距离。[完整实测分数](pilot_image_fd.json)

| 同一批锚点上的后缀图像 FD ↓ | 原始终态 | 加性偏移 | 偏移减原始 |
| --- | ---: | ---: | ---: |
| 拟合 8，首次速度 | 89.542593 | 89.541691 | -0.000902 |
| 开发留出 8，首次速度 | 89.808469 | 89.807609 | -0.000860 |
| 开发留出 8，重复速度 | 89.825121 | 89.825244 | +0.000124 |

四条对四条的合计梯度余弦为 **0.1173**，通道符号一致率为 **53.125%**，刚超过预先设定的正内积条件。8 条提示的 DC-AE 输入梯度与教师速度位移点乘，合计 +0.001565，实际换用教师末步的 FD 增加 0.016645。与同输入的第二次原生速度点乘，合计 −0.012895，实际换用该速度后 FD 增加 0.001151。采样轨迹中的教师误差不能直接决定真实图像分布的优化方向。[逐提示反向记录](gradients) · [权重与特征诊断](../hidden_rank_fid_v1/README.md)

每条提示的原有末步通道乘积梯度均逐项复现，最大差为零。独立样本 Gram 实现从提交的图片特征重算六个分数和三个配对差，最大绝对差为 7.96e-13。测量覆盖 24 张实际生成的后缀 PNG，未测量完整部署延迟。[独立验证](verification.json)

同一开发面板上，已研究的相邻速度标量混合在首次和重复速度上分别降低 0.027079 和 0.020676。相对于此前结果及 stock 两次原生终步的波动，这次加性偏移的效应很小，未建立相对已有方法的优势。[同面板原始比较](../terminal_velocity_blend_v1/README.md)

## 物理干预和监督

沿用公开 SANA NVFP4 的 20 次普通去噪器调用。在第 20 次标准调度器更新完成后，按 `z' = z − σ₂₀ b` 改动 FP32 终态，再执行常规 BF16 转换、DC-AE、1024² RGB 和 clean Inception。向量 `b` 有 32 个可训练分量，在全部空间位置和提示间共享。其导数是终态特征梯度在各通道空间上的和乘以 `−σ₂₀`。此前方法的导数还要逐空间乘以 `v19−v20`。此次从原始 BF16 前向与像素重新计算两种导数，另将完整空间梯度和实测 BF16 教师、原生重复的终步速度位移做内积。[逐提示梯度](gradients)

用 8 个已记录拟合提示估计一步信赖半径。对每个提示和通道，先取相同输入下的原生速度、第二次原生速度、教师速度的空间平均，分别记为 x、r、y。取 `sqrt(max(0, mean((y−x)(y−r))))`，得到允许的速度偏移 RMS **0.00678929**；对应 σ₂₀ = 0.136240，终态潜变量 RMS **0.00092497**。交叉乘积是本次有限样本的尺度估计，同输入的两次 GPU 调用也可能受共同误差影响。沿合计图像 FD 梯度的反方向走一次固定 L2 步长，保留每个通道的相对幅度。[拟合参数](pilot.json)

拟合后缀图来自 QDiff 提示。每次将 8 张实际 PNG 的特征和 400 张同一批普通原生 MJHQ 图像特征合并，对固定 2500 张独立真实 MJHQ 图像计算 2048 维经验高斯 FD。开发留出的 8 条提示在以前的末步研究中出现过，两组原生重复速度使用相同前缀。RGB 截断/取整及缩放的反向采用直通近似。所有最终分数用真正解码的字节图像重算。该协议与普通 MJHQ FID120、FID400、FID5000 的生成提示分布不同。[拟合与反向协议](protocol.json) · [后缀渲染协议](pilot_render_protocol.json)

## 复现和普通 MJHQ 阶段

CPU 复现使用三线程 BF16 解码和卷积反向。第一次尝试在计算原始潜变量哈希时误对开启梯度的 PyTorch 张量直接调用 NumPy，尚未产生任何梯度或新图像；已修正为先 detach。前后协议都保留，优化目标、数据、半径和正向计算相同。[初次协议](protocol_before_detach_fix.json) · [源码差异](cpu_hash_fix.diff) · [修正后的协议](protocol.json)

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
P=.venv/bin/python
$P scripts/fid_research/sana_offset_gradients.py
$P scripts/fid_research/sana_offset_render.py render
$P scripts/fid_research/sana_offset_verify.py
$P -m unittest test_sana_hidden_rank_offset
```

普通 MJHQ 阶段已在以上梯度全部算完前登记。若四条对四条的方向内积为正，沿用已认证的 120 条 MJHQ stock 捕获，以原始 120 张生成图和匹配的 120 张真实图重新计算标准 FID 的导数，重新学习 32 维方向，保留同一信赖半径。每次提议只需重新解码已保存终态，无须重新运行去噪器。用真正的新候选 PNG 验证；若 FID120 低于 stock，才在独立提示的标准 400 张匹配面板上重新生成两臂，并分别同步计时。该面板此前用于其他 SANA 对照，进入 FID5000 的条件还包括 FID400 下降和中位耗时增加不超过 5%。[普通图像评测协议](mjhq_protocol.json)

在上游 stock 120 张及其特征齐备，且正内积条件满足后，使用 RTX 5090 的环境运行。确认程序会重算训练 FID，再决定是否需要 800 张完整生成图和实机时延测量。

```bash
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
P=.venv/bin/python
$P scripts/fid_research/sana_offset_mjhq.py fit
$P scripts/fid_research/sana_offset_confirm.py
```

### 直接优化 120 张 MJHQ 图像

以公开原生生成的 stock PNG 对匹配 JPEG 得到 FID120 **174.406693**。32 维常量速度偏移的梯度预测下降 0.038337，使用相同前缀实际重新解码的 FID120 为 **174.387371**，下降 0.019322。按原协议选中此偏移，独立 400 提示端到端验证使用新的完整原生生成。另一个末步通道方法在同样的 stock 图像上训练，梯度作用于不同的物理参数。[提议](mjhq_proposal.json) · [候选图像和 FID](mjhq_selection.json) · [同设备 VJP 验证](../mjhq_channel_gradient_v1/adjoint_check/reference.json)


### 400 条独立提示的普通部署

每条提示交错运行发行版和已冻结的加性偏移，两臂共重新生成 800 张 1024×1024 PNG。相同 400 张真实 JPEG 上，发行版的 FID400 为 **105.467053**，偏移为 **105.542336**。偏移减发行版为 **+0.075283**，十组类别平衡配对删除给出的近似 95% 区间为 **[-0.901612, +1.052179]**。单张 RTX 5090、batch 1，两臂分别预热 3 次、同步计时 10 次；从缓存文本嵌入到输出 PIL 图像的中位用时为 **0.513749、0.508085 秒/图**。训练 FID120 下降 0.019322，独立 FID400 点估计上升，按登记规则不晋级 5,000 张。该 400 条提示此前用于其他 SANA 方法。

独立 CPU 程序逐张核对生成记录与 PNG 哈希，从留存的 2048 维特征重算完整 FID、十次配对删除、区间和两组原始计时中位数。[逐项结果](confirmation.json) · [图像特征](confirm400/features.npz) · [原始耗时](confirm400/latency.json) · [复核代码](../../../scripts/fid_research/verify_sana_offset_confirm.py)
