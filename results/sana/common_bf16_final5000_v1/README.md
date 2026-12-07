# SANA-1.6B 全 BF16 的统一 MJHQ5000 端点

在同一批 5000 个提示词和种子上评估冻结的 BF16 扩散 Transformer，1024 × 1024、batch one、20 步，CFG 4.5，使用 SanaPipeline 的默认 complex-human instruction、BF16 变体与 flow-shift 3 DPM-Solver++ 调度。训练和方法选择使用独立数据。清单、模型与采样器哈希、编码器、评分实现和计时行列在[登记协议](protocol.json)。

先等待已登记的上游研究 [frozen_supervisor_final5000_v1](../frozen_supervisor_final5000_v1/protocol.json) 完成。若其中已有 BF16 图像和计时，逐项核验后继承。若上游未晋级，使用同一部署只生成 BF16 的 5000 张 RGB PNG。已完成行用运行签名和 PNG 哈希恢复。

单张 RTX 5090 缓存文本嵌入后开始计时，包含读取和传输、去噪、VAE、PIL。使用 search400 的前 13 行，前三行预热，后十行分别同步计时。质量评估使用同一批真实 JPEG、clean Inception 池化层的 2048 维特征、CUDA batch 8，关闭评分 TF32。

在仓库根目录按顺序运行。GPU 阶段需要父研究的完成凭据，注册与最终核验可在 CPU 上完成。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/common_bf16_baselines.py sana register
.venv/bin/python scripts/fid_research/common_bf16_baselines.py sana run
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/common_bf16_baselines.py sana verify
```

完成后，`completion.json` 包含普通 FID、十次延迟、评分和计时文件与哈希、实际参考矩阵哈希及原始权重凭据。CPU 核验成功才写入 `verified.sha256`。PixArt 的统一参考归档完成后，`canonical.json` 同时记录统一和原参考矩阵的 FID。归档若稍后才完成，可以再次执行 `verify` 生成该对照。
