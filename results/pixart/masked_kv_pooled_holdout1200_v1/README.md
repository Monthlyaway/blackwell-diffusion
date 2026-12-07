# PixArt-Σ 在两批留出图上的 FID1200

原生 SVD32、由 FID200 选出的半幅 K/V 权重、保留 BF16 文本 K/V 的 SVD32 曾在两批互不重叠的 MJHQ 提示词上生成完整图像。本次合并这两批已经发表的特征，重新计算 1,200 张生成图对 1,200 张匹配参考图的 2048 维 clean FID。三个模型均以单张 RTX 5090、1024 分辨率、20 步、CFG 4.5 和 batch 1 运行。两次运行使用相同的模型文件、原生配置、K/V 物理权重和 Inception 设置。合并分析是在看到两批各自的结果后决定的，没有据此选参。统一 FID5000 另外评估冻结的权重。[原 200 图搜索](../masked_kv_fid_v1/selection.json) · [800 图确认](../masked_kv_fid_v1/confirmation.json) · [400 图确认](../joint_ordinary400_v1/README.md)

| 部署 | FID800 | FID400 | 合并 FID1200 | 800 图研究计时，秒/图 | 400 图研究联合计时，秒/图 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生 SVD32 | 67.3460 | 102.2788 | 49.8284 | 1.5328 | 1.5244 |
| 原生 SVD32，半幅 K/V 更新 | 67.2292 | 101.5835 | 49.6651 | 1.5261 | 1.5162 |
| SVD32，文本 K/V 采用 BF16 | 67.9357 | 102.1876 | 50.0210 | 1.5213 | 1.5246 |

与原始 SVD32 配对，半幅 K/V 的 ΔFID1200 为 **−0.1633 [−0.8660, +0.5394]**，其中均值项 −0.0290、协方差项 −0.1343。半幅 K/V 减 BF16 文本 K/V 为 −0.3559 [−0.7098, −0.0020]。BF16 文本 K/V 减原始 SVD32 为 +0.1926 [−0.6661, +1.0513]。区间在每个源面板及类别内同时删去十分之一的匹配行，用十组配对差计算近似 t(9) 区间。后两项属于次要比较，区间未做多重比较调整。每条提示词在每个模型上只有一次部署运行，区间反映提示词抽样波动。[所有分数、删除值和源文件摘要](result.json)

核对了 3,600 张原始生成 PNG、1,200 张参考 JPEG、对应种子、有序行收据及 Inception 特征摘要。两批提示词与 250 条 K/V 拟合文本、60 条诊断文本和 200 条 FID 搜索文本在 ID、规范化文本、文件名和参考 JPEG 内容上互斥。原生模型的 280 个目标投影执行 NVFP4。半幅模型只改变 56 个上投影，混合精度对照将 56 个文本 K/V 投影保留为 BF16。每组速度取原会话 3 次预热和 10 次交错同步计时的中位数，避免跨会话合并时钟。[800 图计时](../masked_kv_fid_v1/latency.json) · [400 图研究联合计时](../joint_ordinary400_v1/latency.json)

用仓库分发的八个特征库复算。已有本地生成 PNG、参考 JPEG 和行收据时，加上 `--audit-images` 可重做逐字节原图核验。

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor \
.venv/bin/python scripts/fid_research/pixart_kv_pooled_holdout.py
```
