# 用两次独立 FID60 梯度选择 SANA 末步更新

全体 120 条提示的直接 FID 梯度选中了 32 通道各自取 ±0.5，在同一训练集上比统一 +0.5 低 0.46687。与此同时，按各提示估计的通道差异强度在扣除离散度后为负。为检查方向是否跨提示稳定，将十个类别各自的 12 条提示按固定哈希分为六条对六条。每半只使用自身的 60 张生成图与 60 张匹配 JPEG 计算 FID，并从头反传 60 张图的集合梯度。计算每条确认图的系数时，这条提示的图像和参考均未进入梯度。此前已经观察过完整 120 条的训练结果。协议和实现均早于独立 400 提示的首张生成图。[事前协议](protocol.json) · [实现绑定](implementation.json)

两半的 32 维梯度和的余弦为 **−0.15333**。两个折各自的收缩均将通道方向收回到统一增益。将两个留出半组各自的实际图像特征合并，再对全部真实图计算标准 FID120。

| 从对半数据学习的配置 | 折外 FID120 | 第一半留出 FID60 | 第二半留出 FID60 |
| --- | ---: | ---: | ---: |
| 原始配置 | 174.40669 | 216.09411 | 198.66966 |
| 统一 ±0.25，两折均选择正值 | 174.14995 | 215.64341 | 198.47260 |
| 统一 ±0.5，两折均选择正值 | **174.10097** | 215.10418 | 198.91862 |
| 逐通道 ±0.25 | 174.29004 | 215.86645 | 198.81531 |
| 逐通道 ±0.5 | 174.18277 | 215.31948 | 199.37180 |

选择依据是 120 张折外图像的合并 FID，两个 FID60 供分别检查。全样本重拟合后的系数为 32 通道全部 +0.5，即最后一次速度更新使用当前和前一步预测的均值。全样本训练最低值的选择是 19 个 +0.5、13 个 −0.5。二者给出不同物理配置，预登记的后续对照将另行生成 400 张普通原生图，并在同一进程对三个静态配置交错计时。[逐折梯度](directions.json) · [全部得分和 PNG 收据](selection.json) · [特征归档](features.npz) · [CPU 复核](verification.json)

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python scripts/fid_research/sana_mjhq_channel_crossfit.py fit
.venv/bin/python scripts/fid_research/sana_mjhq_channel_crossfit.py select
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_mjhq_channel_crossfit.py verify
```

### 普通 400 张的轨迹复核

噪声预测器收到的时间步为浮点数，调度器的时间步为整数。两组数值逐项相等，序列化后的 SHA-256 不同。父实验对 1,600 张普通生成图逐张核对了解码像素与观测收据。两折确认阶段沿用这份审计，生成、计时、评估和重放均经同一入口。复核需要已完成的父实验与本轮特征归档。[父实验的轨迹审计](../mjhq_channel_gradient_v1/trace_representation.json) · [确认协议](confirm_protocol.json)

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_mjhq_observed_steps.py crossfit verify
```

400 条独立提示上的普通原生推理中，发行版、全样本逐通道拟合与两折选中的统一增益分别得到 **104.86787、105.27942、105.86722 FID**。两折候选相对发行版的配对差为 +0.99935，近似 95% 区间为 [−0.45994,+2.45864]。三个配置在同一计时轮的中位秒数分别为 0.55868、0.56091、0.55902。[确认报告](confirm_report.md) · [FID 与速度图](fid_latency400.png) · [矢量图](fid_latency400.pdf)
