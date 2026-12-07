# OAS 收缩距离监督量化选参

在 2,048 维 Inception 特征上，100 张图的经验协方差秩最多为 99。OAS 分别收缩生成图和真实图的协方差，保持均值项和全部特征维度。两个选参指标都取各自分数最低的配置，留出集统一以普通 FID 判定。

## 两个模型的历史回放

每个模型有三个原生量化配置。每折抽取 128 张图做选择，在另一折的 2,499 张图上计算所选配置相对当折最优配置的普通 FID 差值（regret，越小越好）。两折各重复 64 次，重复抽样有重叠。预测误差指相对基线的 FID 差值预测与留出集实测差值之间的平均绝对误差。

| 模型 | 普通 FID regret | OAS regret | 普通 FID 预测误差 | OAS 预测误差 | 选择不同 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SANA-1.6B | 0.1509 | 0.1686 | 1.5724 | 1.0079 | 62/128 |
| FLUX.1-schnell | 0.1611 | 0.1806 | 1.5910 | 1.1973 | 65/128 |

| 模型 | 原生配置 | 普通 FID 选中次数 | OAS 选中次数 |
| --- | --- | ---: | ---: |
| SANA-1.6B | `naive` | 51 | 46 |
| SANA-1.6B | `i3_output_mse` | 54 | 43 |
| SANA-1.6B | `svd_iter_r32` | 23 | 39 |
| FLUX.1-schnell | `custom_svd_iter_r32` | 39 | 47 |
| FLUX.1-schnell | `custom_i3_output_mse` | 22 | 36 |
| FLUX.1-schnell | `official_native_v2` | 67 | 45 |

SANA-1.6B 的生成图和真实图平均收缩系数分别为 0.5251、0.5010（真实图每次抽样计一次）。

FLUX.1-schnell 的生成图和真实图平均收缩系数分别为 0.5046、0.5010（真实图每次抽样计一次）。

OAS 在两个模型上都减小了差值预测误差，但按它选中的配置在留出集上平均 regret 都有所增加。两个模型均须严格降低 regret 的预注册条件已失败。

## PixArt-Σ 的前瞻比较

训练时仅比较以下两个打包权重。每项使用相同 100 条提示词和匹配的 100 张真实图。两种监督各自在列内排序。

| 配置 | K 增益 | V 增益 | 普通 FID100 | OAS-FD100 | 选中此配置的监督 |
| --- | ---: | ---: | ---: | ---: | --- |
| `secant_0` | 0.290189 | 0.250000 | 170.8438 | 59.0851 | OAS-FD |
| `poll` | 0.500000 | 0.375000 | 170.1780 | 59.1707 | 普通 FID |

以 `secant_0` 减 `poll`，两种指标共用的均值项差为 -0.0626。普通 FID 的协方差项差为 +0.7283，收缩后变为 -0.0230，改变了训练集排序。

| 配置 | 独立普通 FID400 |
| --- | ---: |
| `secant_0` | 101.9650 |
| `poll` | 101.6883 |

OAS 所选减普通 FID 所选的 ΔFID400 为 **+0.2767**，十个类别平衡删组的近似 95% t 区间为 [-1.1973, +1.7507]。物理配置不同且普通 FID400 严格降低的前瞻条件未满足。注册规则以差值符号判定。每项得分、配对删组和源文件哈希见 [outcome.json](outcome.json)。

历史门槛已关闭 OAS 监督的追加生成。历史回放、选参和前瞻判读本身新增图像均为 0。400 图来自已注册的两项独立评测。

[注册设计](design.json) · [冻结的 PixArt 选择](pixart_choice.json) · [SANA 逐次选择](sana.json) · [FLUX 逐次选择](flux.json)

在仓库根目录重建报告。两项回执完成后将最后一个参数改为 `outcome` 可要求立即验收。

```bash
env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor .venv/bin/python scripts/fid_research/oas_fid_outcome.py report
```
