# PixArt-Σ 在统一 MJHQ 5000 图上的原生 NVFP4 终评

每种部署在同一张 RTX 5090 上用相同的 5,000 条提示词与种子完整生成图像，共 15,000 张。分辨率为 1024×1024，20 步，CFG 4.5，batch 1。参考为 MJHQ-30K 收录的 Midjourney 图像。搜索和终评使用独立提示词。质量按同一批参考图的 2,048 维 clean Inception 特征计算，各臂均使用标准样本协方差。[固定协议](protocol.json) · [提示词、种子与参考图清单](../../fid_protocol/final5000.json)

| 部署 | 原生 NVFP4 投影数 | FID5000 ↓ | 单图中位延迟（秒） | 十次计时范围（秒） |
| --- | ---: | ---: | ---: | ---: |
| FID200 选中的半幅文本 K/V 更新 | 280/280 | 16.9658 | 1.5377 | 1.4966–1.5443 |
| 原生 SVD32 | 280/280 | 16.9883 | 1.5283 | 1.5111–1.5514 |
| SVD32，文本 K/V 保留 BF16 | 224/280 | 16.8969 | 1.5307 | 1.5101–1.5461 |

计时使用缓存文本嵌入，包含单图去噪、VAE 解码和 PIL 转换。三臂交错执行，各预热三次、同步测量十次。加载模型、切换权重、文本编码和 PNG 写盘均在计时范围外。BF16 文本 K/V 对照仅保留 56 个 BF16 投影。[单次调用耗时](latency.json)

| 配对比较 | ΔFID5000 | 近似 95% 区间 |
| --- | ---: | ---: |
| 半幅 K/V 减 SVD32 | -0.0226 | [-0.2434, +0.1982] |
| 半幅 K/V 减 BF16 文本 K/V | +0.0689 | [-0.1654, +0.3032] |
| SVD32 减 BF16 文本 K/V | +0.0915 | [-0.1304, +0.3133] |

主要比较中，Inception 特征均值距离项贡献 +0.0255，协方差距离项贡献 -0.0481。每次从生成图与参考图两侧同步删去 500 条提示，每个 MJHQ 类别删去 50 条。十组差值用于估计标准误和 t(9) 区间。区间反映固定种子下对提示分组的敏感性，跨种子和原生非确定性需要重复运行估计。[绝对 FID、分量和十组删组结果](confirmation.json) · [完成回执](completion.json)

半幅方案把掩码校准得到的 56 个文本 K/V 上投影修正量乘以 0.5，保留 SVD32 的其余部署。用 200 条开发提示的图像 FID 在五个配置中选参，半幅为 142.9620，SVD32 为 145.0930。冻结权重后通过 FID800 和延迟晋级门槛。另用两批共 1,200 条留出提示封存了本次配对差的两个预测。[五臂搜索](../masked_kv_fid_v1/selection.json) · [晋级决定](selection.json) · [开发集与预测](../masked_kv_forecast5000_v1/README.md) · [预测与终评对照](../masked_kv_forecast5000_v1/outcome.json)

源表逐行绑定提示顺序、生成/参考特征、质量与原始计时回执的 SHA-256。在仓库根目录运行下列命令，可直接对公开特征做独立 QR/SVD 复算，并核验三个点的原始计时。生成程序及原生适配器见下方链接。

```bash
OPENBLAS_NUM_THREADS=3 .venv/bin/python scripts/fid_research/verify_deployment_table.py \
  --index results/pixart/masked_kv_final5000_v1/deployment_sources.csv
```

[部署源表](deployment_sources.csv) · [FID5000 生成与删组计算](../../../scripts/fid_research/pixart_kv_final5000.py) · [4.13 MB 适配器及权重重建](../../../adapters/README.md) · [四模型 FID–Latency 主图](../../reports/direct_fid/fid_latency_main.png)
