# 历史 MJHQ5000 的配对 FID 不确定性

对已完成的 SANA-1.6B 与 FLUX.1-schnell 评测，从原 5000 行清单上的 I3、SVD32 生成图和对应真实参考图重新提取 clean-fid 2048 维 Inception 特征。Δ 定义为 I3 减 SVD32，负值表示 I3 的 FID 更低。

| 模型 | CPU I3 | CPU SVD32 | ΔFID | 删组标准误 | 近似 95% 区间 | 原 GPU ΔFID |
|---|---:|---:|---:|---:|---:|---:|
| sana | 15.887250 | 16.007100 | -0.119850 | 0.060275 | [-0.246007, +0.006307] | -0.119873 |
| flux | 19.035307 | 18.516720 | +0.518587 | 0.087663 | [+0.335107, +0.702067] | +0.518613 |

## 数值与输入核对

| 模型 | CPU−原 GPU，I3 | CPU−原 GPU，SVD32 | CPU−原 GPU，ΔFID | 各删组 ΔFID 范围 |
|---|---:|---:|---:|---:|
| sana | +0.00000692 | -0.00001584 | +0.00002276 | [-0.1436, -0.0908] |
| flux | -0.00000226 | +0.00002392 | -0.00002618 | [+0.4776, +0.5616] |

原 GPU 评分使用 CUDA IEEE FP32。CPU 复算沿用同一冻结清单、原图、Inception 权重、clean-fid clean 模式和每批 8 张的特征提取。对均值、无偏协方差与半正定对称矩阵的特征值使用 float64。逐一将 20,000 张生成图的 SHA256 对照原评分记录，将 5000 张当前参考图的 SHA256 与固定版本压缩包中的对应 JPEG 字节对照。原评分 JSON 未保存逐张真实图哈希；复核所用参考图的依据是该固定数据源。

以 PCG64 种子 20261206 将 5000 行随机分成 20 个等大组，每次从候选、对照和真实参考同时删去同一组 250 行，在其余 4750 行上重新计算两个完整 FID 后取差。以 20 个删组差值 d_g 的离均差平方和乘以 19/20 再开方作为标准误。区间以完整 5000 行的差值为中心，乘数使用自由度 19 的双侧 t 分位数。该近似反映当前提示词和固定种子配对在样本组成变化下的敏感度。维度为 2048，FID 的有限样本偏差、多个方法比较和更换生成种子的变异没有纳入区间。历史 5000 组已用于形成新研究假设。

## 运行记录

总墙钟 29.39 分钟。共享真实参考特征抽取与哈希核验耗时 4.47 分钟。仅使用三个 CPU 核，CUDA 不可见。

| 模型 | I3 特征及哈希（分钟） | SVD32 特征及哈希（分钟） | 全样本及删组 FID（分钟） |
|---|---:|---:|---:|
| sana | 6.04 | 5.95 | 0.66 |
| flux | 5.73 | 5.81 | 0.66 |

完整结果包含 CPU 与 CUDA 数值、模型和输入哈希、所有删组差值以及特征缓存路径。单模型 JSON 还保留删去的行号。 [汇总](../results/reports/historical5000_fid_sensitivity/summary.json) · [SANA 删组](../results/reports/historical5000_fid_sensitivity/sana_paired.json) · [FLUX 删组](../results/reports/historical5000_fid_sensitivity/flux_paired.json) · [源码](../scripts/fid_research/full_fid_sensitivity.py)

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  PYTHONPATH=src:scripts taskset -c 0-2 .venv/bin/python scripts/fid_research/full_fid_sensitivity.py
```
