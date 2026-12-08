# 两次原生重复生成的图像 FID 能否改善 FLUX.1-schnell 路由？

原生 NVFP4 SVD32 在相同 128 条提示、种子与前馈增益下重复生成时，两次逐提示 FID 替换成本的秩相关为 0.170。本次让每个训练更新同时看到两次生成。对同一个随机路由，分别用两次运行的实际 PNG 计算“选高增益减选单位增益”的完整 FID 差，再把两个差值平均。与单次生成训练保持相同的 T5 输入、初始参数、近端正则、抽样种子和 40 次 Adam 更新。训练用 128 条提示、2,500 张真实参考、每个增益各两套 128 张原生生成图。[重复测量](../repeat_signal_fid_v1/README.md) · [冻结的实验设计](protocol.json)

| 历史开发面板，生成与匹配参考各 N 张 | 双次生成训练 | 单次生成训练 | 原 T5 路由 | 固定增益 1.0625 | 固定增益 1 | 双次减单次，配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| N=128，预定主比较 | 173.86777 | 174.05576 | 173.75427 | 173.92103 | 177.92695 | −0.18799 [−0.85552, +0.47953] |
| N=256，次比较 | 134.56178 | 134.16409 | 134.56960 | 134.68229 | 135.13127 | +0.39769 [−0.34352, +1.13891] |

两组开发提示互斥，也都与本次训练提示互斥。这两组已经用于整个项目的其他开发评测。双次训练相对单次分别改变了 5/128、16/256 条提示的决策，按冻结决策逐条选择已有的原生 PNG 计算 2048 维 clean Inception FID。八组配对删除区间反映提示与参考的抽样敏感性。本次新增的图像生成和计时次数均为零。[实际图像分数与决策](development.json)

训练阶段，用共同的 128 套随机路由估计，两次生成的平均期望 FID 从 169.86950 降到 169.35974，配对差 −0.50977，Monte Carlo 标准误 0.04701。把阈值固定为零并评估四折留出路由时，双次训练在两套生成上的 FID 分别为 170.06580、171.76199，单次训练分别为 169.83060、170.89656。另用 256 套新的共同随机数对两个已训练随机策略做补充比较。双次减单次在两次渲染上的期望 FID 差分别为 +0.35502、−0.11500，平均 +0.12001，Monte Carlo 标准误 0.01774。该误差只涵盖固定训练图上的随机路由抽样。现有证据未显示平均两次原生 FID 更新能稳定改善部署路由。[训练数据](fit.json) · [随机策略对照](stochastic_comparison.json)

从仓库根目录复算。

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python -m unittest test_flux_repeat_expected_fid
.venv/bin/python scripts/fid_research/flux_repeat_expected_fid_fit.py fit
.venv/bin/python scripts/fid_research/flux_repeat_expected_fid_score.py
.venv/bin/python scripts/fid_research/flux_repeat_expected_fid_compare.py
```
