# SANA 原生量化模型的末步输出头 FID 优化

研究对象为公开的 Nunchaku SANA-1.6B 原生 NVFP4 检查点。160 个量化投影沿用发布权重。实验只允许替换去噪器第 20 次调用的 BF16 输出头权重，保持 head bias 和 1–19 步的计算一致。推理时新权重可直接驻留显存，每个采样步仍调用一次相同形状的物理矩阵乘法。

此前对 8 条 QDiff 教师轨迹拟合的行空间外秩一头，在另 8 条轨迹上的教师 MSE 上升 11.87%。本实验直接从生成图与配对真实图的 FID 求输出头的权重梯度，并在发布权重的 32 维行空间内限制更新。已有终态通道增益和加性偏移实验干预的是调度器输入。见[旧秩一头诊断](../hidden_rank_fid_v1/diagnostics.json)和[新实验预登记](protocol.json)。

## 从所评分图像求物理头梯度

每条 MJHQ 训练提示生成一张新的 1024×1024 PNG，使用预定随机种子、单图 batch、20 步和 CFG 4.5。保存最后输出头的两支 BF16 输入 $H_u,H_c$（各 1024×2240）、BF16 输出、FP32 速度、调度器历史和最终隐变量。在序列化的轨迹上重算发布头、CFG、求解器和解码图像，逐项核对。第一张同时检查另一个物理头的 shadow GEMM 和一次探测反传。

训练损失是本轮 120 张 PNG 与配对 JPEG 的 clean Inception FID120。特征梯度从本轮正式 CUDA 特征计算。RGB 端使用同图的 CPU clean Inception 可微近似，分别核对官方 CUDA/CPU 特征和 CPU 两条前向路径，然后反传至实际 BF16 DC-AE 及末步求解器。像素离散化、插值量化和 BF16 头使用直通近似。保存每张图对完整 32×2240 发布头的梯度，按引导速度索引与 BF16 隐状态在 FP64 中相乘。正式候选计分重用训练前缀，写出实际 BF16 头、求解器与解码器生成的 PNG。

## 唯一候选与独立确认

令 $B$ 为 $W^T$ 的 QR 正交基，$X=(H_u+4.5(H_c-H_u))B$，$C=X^TX/(120\cdot1024)$，$G$ 为完整 FID 权重梯度。对 $GB C^{-1/2}$ 取第一对奇异向量 $u,v$ 后，选择

$$\Delta W=-\sqrt{32}\,R\,u v^T C^{-1/2}B^T.$$

该更新在给定引导速度 RMS 的秩一更新中最大化预测的一阶 FID 降幅。$R=0.1262194894$，单位是末步引导速度逐坐标 RMS。它来自预先指定的 8 条 QDiff 拟合轨迹全空间的 $\sqrt{E[(teacher-stock)(teacher-repeat)]}$。样本很少，录得的半径也可能超出一阶近似的有效范围。最终从 FP64 对 $W+\Delta W$ 一次舍入至 BF16。舍入后物理权重的差可以高于秩一。

每个训练类别预先拆成 6+6 张。渲染候选像素前封存两半及全体的梯度谱、余弦、行空间内的梯度能量占比、一步预测变化和舍入误差。两半共享全体特征求得的 FID 梯度，只刻画训练信号的一致性。候选实际 FID120 严格下降才进入 400 条不重叠提示的验证。验证时两臂交错，各提示各生成一张完整 20 步的原生 PNG，计算配对的 10 组平衡删组区间。延迟同机同步，两臂各预热 3 次，计时 10 次。候选实际 FID400 降低且中位延迟比不高于 1.05 时取得 FID5000 后续评测资格。

## 复现

从仓库根目录运行。原生模型、配对 JPEG、文本嵌入和既存校准特征的入口与哈希记录在协议中。大缓存默认写入 `artifacts/calibration/sana_physical_head_fid_v1`。断点续跑会核对已写入的张量、图像及来源。

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest test_sana_physical_head
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_physical_head_capture.py register
.venv/bin/python scripts/fid_research/sana_physical_head_capture.py smoke
.venv/bin/python scripts/fid_research/sana_physical_head_capture.py capture
.venv/bin/python scripts/fid_research/sana_physical_head_optimize.py fit
.venv/bin/python scripts/fid_research/sana_physical_head_confirm.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/verify_sana_physical_head_fid.py confirmation
```

五项 CPU 测试涵盖权重梯度对照独立自动微分、stride、约束秩一更新、奇异协方差和部署调用次序。正式测量由第三至第六条 Python 命令依次生成。训练基线见 `capture.json`，方向诊断见 `proposal.json`，训练端点见 `selection.json`，留出结果或停止决策见 `confirmation.json`。

## 120 条拟合提示的实测结果

| 末步输出头 | 生成图 FID120 | 相对发行版 |
| --- | ---: | ---: |
| 本批重新运行的发行版 | 175.400285 | 0 |
| 直接按图像 FID 拟合的权重 | 174.079715 | −1.320570 |

本轮 120 张原始 PNG 的 FID 在重新评分后复现至 1e−10。物理舍入后的线性预测是 −1.881418，实测下降约为预测的 70%。引导速度变化的实测 RMS 为 0.127495，预设值为 0.126219。BF16 权重有 64,744 个元素变化，偏置全部相同。完整梯度有 17.51% 的平方范数落在发行版输出头的行空间内。训练集按类别对半分时，两个白化权重梯度的余弦仅为 −0.0311。各半的梯度使用了全体样本的同一个 FID 特征导数，独立 400 条的完整生成才能检验迁移。[拟合结果](selection.json) · [物理权重](candidate_head.safetensors) · [梯度谱与量化后的一阶预测](proposal.json)


### 普通 20 步部署的 FID400

在与训练互斥的 400 条提示上，每条提示为两个端点分别执行完整原生推理。发行版 FID400 为 **105.086424**，仅在末步使用拟合权重得到 **105.422464**。拟合头减发行版为 **+0.336040**，配对分层删组的近似 95% 区间为 **[-1.250270, +1.922349]**。同步交错计时的中位数分别为 **0.501715 和 0.497393 秒/图**。训练下降 1.320570，留出点估计上升，未通过原协议的终评门槛。400 条提示曾用于其他 SANA 方法。[独立确认](confirmation.json) · [特征](confirm400/features.npz) · [耗时](confirm400/latency.json) · [三次发行版复测](../repeated_stock400_v1/README.md)
