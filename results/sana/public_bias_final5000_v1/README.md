# 公开 SANA-1.6B 原生 NVFP4 的统一 MJHQ5000 终评

第三方发布者 `trashlaji` 的 SVDQ 检查点使用 Nunchaku 原生 NVFP4 内核，在单张 RTX 5090 上得到 **FID5000 15.9903**，单图中位延迟 **0.5609 秒**。5,000 条 MJHQ 提示及种子与 PixArt-Σ 的终评相同。每条提示生成一张 1024×1024 图，20 步，CFG 4.5，batch 1。参考是 MJHQ-30K 收录的 5,000 张 Midjourney 图像。[提示、种子及参考图清单](../../fid_protocol/final5000.json) · [协议](protocol.json)

| 部署 | 原生 NVFP4 逻辑投影 | FID5000 ↓ | 单图中位数（秒） | 十次计时范围（秒） |
| --- | ---: | ---: | ---: | ---: |
| 第三方 SVDQ 检查点，Nunchaku 融合内核 | 160/200 | 15.9903 | 0.5609 | 0.5569–0.5741 |

40 个文本 K/V 投影使用 BF16。计时从缓存文本嵌入开始，包含完整的去噪、DC-AE 解码及 PIL 转换。先预热三次，再同步测量十次。加载权重、文本编码和 PNG 写盘在计时范围以外。[权重与覆盖率](../public_nvfp4_baseline_v1/weights.md) · [十次原始计时](latency.json)

在完整 2,048 维 clean Inception 空间，均值距离项为 0.900649，协方差距离项为 15.089605。公开特征及原始延迟的独立 QR/SVD 复算得到 FID 15.99025378。对同一权重进行的开发搜索曾选中前十层的偏置修正，该配置的独立 ΔFID400 为 +0.3436，所以本次只有发行版进入终评。重编译内核的零偏置和 FID 选出的半幅偏置在后续实验中复用这批发行版图像。[数值结果](confirmation.json) · [原生候选晋级决定](decision.json) · [重编译偏置终评协议](../exact_bias_final5000_v1/protocol.json)

从仓库根目录可以用 CPU 和 NumPy 复算本表。源表列出特征、清单、结果及计时的 SHA-256。

```bash
OPENBLAS_NUM_THREADS=3 .venv/bin/python scripts/fid_research/verify_deployment_table.py \
  --index results/sana/public_bias_final5000_v1/deployment_sources.csv
```

[部署源表](deployment_sources.csv) · [生成图特征](ordinary/features/stock.npz) · [参考图特征](ordinary/features/reference.npz) · [FID–Latency 主图](../../reports/direct_fid/fid_latency_main.png)
