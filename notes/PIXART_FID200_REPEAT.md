# PixArt 的 FID200 搜索能分辨多大的变化

在 200 条搜索提示词中的 159 条完成生成、各组均尚无 Inception 特征和 FID 分数时，登记了两个 CPU 诊断。它们都使用 K/V 搜索的原始 200 条提示词、种子和参考 JPEG。搜索中共有五组 1024 像素、20 步、280/280 目标投影原生 NVFP4 的候选。各提示词中的运行顺序在类别内按拉丁方轮换。[登记](../results/pixart/masked_kv_fid200_noise/design.json) · [搜索结果](../results/pixart/masked_kv_fid_v1/selection.json)

| 量 | FID200 |
| --- | ---: |
| 当前零更新 | 145.0930 |
| 以前独立运行的同权零更新 | 144.9075 |
| 搜索中选出的 K/V 各半步 | 142.9620 |
| 从原始五组中选最小值，相对零更新的改善 | 2.1310 |
| 按原运行顺序设计重派标签后，选择五组最小值的平均改善 | 0.9672 |
| 标签重派改善的 95% 分位数 | 2.4890 |

1,023 次重派将每个提示词实际生成的五个输出固定在其物理运行时隙中，重新按原设计分配参数标签，完整重算每组的普通 FID200。在假设候选标签对各时隙输出均无影响时，改善至少 2.1310 的单侧加一尾部比例为 0.1006。这个比较以实际五组输出为条件。若其中包含真实的权重效应，重派也会重分配这些效应。表中 0.9672 因此不能直接从观测到的 2.1310 中扣除。独立的普通 FID800 用于检验冻结权重的效果。[复算程序](../scripts/fid_research/pixart_kv_search_noise.py) · [每次重派的分数](../results/pixart/masked_kv_fid200_noise/noise.json)

两个零更新的特征中位 L2 距离为 7.731，当前零更新至各半步赢家为 7.874。逐提示词随机交换两个实际零更新，并在其互补组重算普通 FID200，差值的 RMS 为 1.100，反射对称后的中央 95% 为 [−2.185,+2.185]。两次零更新是在不同运行上下文完成的。使用相同锁定的 clean Inception 版本和相同参考 JPEG，两次参考特征的最大逐元素差为 0.000829。换用旧参考特征，旧零更新的 FID200 只改变 −0.000011。表中全部评分共用本次参考特征。随后以 PIL 解码两次零更新的 200 对 RGB 图，0 对逐像素相同，逐图像素 RMSE 中位数为 21.82/255。[特征与同权交换](../results/pixart/masked_kv_fid200_noise/noise.json) · [RGB 复核](../results/pixart/masked_kv_fid200_noise/pixels.json)

Nunchaku 的融合量化与低秩下投影按 128 输入通道分 CUDA 块，各块以 PTX `red.relaxed.gpu.global.add.f32` 将分块和累加到同一 FP32 低秩缓冲区。这里的加法顺序可能随 GPU 块调度改变。PixArt 的自定义 SVD32 和 SANA 的自定义 SVD32 都通过同一 SVDQW4A4Linear.quantize 入口执行。SANA 已完成因果干预。首个 Q 投影的输入和 FP4 码、E4M3 scale 逐位相同，但 65,536 个低秩 FP32 值中有 41,862 个变化；单独重放低秩值后，整个首步引导预测逐位复现。SANA 固定下投影累加顺序后，两种权重各自 16/16 个提示词完整生成逐像素复现，同轮基线延迟增加约 6.5%。对 PixArt 可以据此设计同样的首步验证；现有 PixArt 重跑证明了图像分歧，尚无对应的逐层因果验证。[归约指令](../vendor/nunchaku/src/kernels/zgemm/gemm_utils.cuh#L350) · [下投影累加](../vendor/nunchaku/src/kernels/zgemm/lora.cuh#L323) · [网格与缓冲区](../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh#L486) · [SANA 单步干预](../results/sana/native_repeat_probe.json) · [SANA 全轨迹与测速](../results/sana/deterministic_down_pilot16/quality.json)

从项目根目录运行 CPU 复算。

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor \
.venv/bin/python scripts/fid_research/pixart_kv_search_noise.py
```
