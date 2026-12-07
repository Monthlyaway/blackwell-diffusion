# FLUX.1-schnell 的逐提示增益迁移

256 条留出提示中，使用 FLUX.1-dev 学到的文本规则选择 schnell 的前馈增益，得到 **FID256 135.6145**。在 schnell 上重新拟合的文本规则为 **135.2871**，固定单位增益为 **135.1313**，固定高增益为 **134.6823**。这批提示与 128 条训练提示按 ID、规范化文本和参考 JPEG 字节去重。各静态配置的分数此前已发布，本次新增的是从实测图像重建的两项动态策略与配对比较。[注册协议](protocol.json) · [留出结果](outcome.json)

| 产生图像的配置或冻结规则 | 使用高增益的提示数 | FID256 ↓ |
| --- | ---: | ---: |
| 自定义 SVD32，单位增益 | 0 | 135.131269 |
| 自定义 SVD32，固定前馈增益 1.0625 | 256 | **134.682295** |
| 自定义 SVD32，schnell 本地文本规则 | 131 | 135.287062 |
| 自定义 SVD32，dev 文本规则原样迁移 | 117 | 135.614538 |
| 官方 Nunchaku NVFP4 外部对照 | — | 135.722933 |

每条 MJHQ 提示在两套自定义权重下各有一张实际生成的 1024×1024 PNG，使用同种子、4 步、CFG 0、batch 1 及相同的参考 JPEG。两个自定义端点都使用原生 NVFP4 残差与 rank32 支路。高增益将 152 个前馈低秩上投影乘 1.0625，152 个注意力组保持单位增益。对每条提示按照生成前已有的 768 维 CLIP 条件，从这两张图中取一张，再计算普通的 2,048 维图像 FID。另核对了 256 张官方原生检查点的生成图。本实验复用了这些归档图像，动态分派和权重切换的端到端延迟尚待实测。[逐图特征与 PNG 来源](holdout_sources.json) · [包含 CLIP 的留出特征矩阵](holdout_features.npz) · [逐提示决策](routes.json)

## 配对质量差

| 前项减后项 | ΔFID256 | 近似 95% 区间 |
| --- | ---: | ---: |
| schnell 文本规则减单位增益 | +0.1558 | [−1.6808, +1.9923] |
| schnell 文本规则减固定高增益 | +0.6048 | [−1.4649, +2.6745] |
| dev 文本规则减单位增益 | +0.4833 | [−1.1708, +2.1374] |
| dev 文本规则减固定高增益 | +0.9322 | [−2.1154, +3.9799] |
| dev 文本规则减 schnell 文本规则 | +0.3275 | [−1.9595, +2.6144] |

每次从生成和真实图像中一起删去同一组 32 行，使用八个固定随机组及 t(7) 区间。两项动态策略的点估计都高于固定高增益，差值区间均跨零。官方 checkpoint 与自定义两个端点各有独立的物理权重，因此比较提示词是否有助于选增益时，以两个自定义端点为对照。[全部七个配对区间与删组数据](outcome.json)

## 两种模型学到了什么

训练使用相同 128 条提示和固定 2,500 张 MJHQ 参考图。对每条训练提示，分别从全单位增益、全高增益两批图出发，测量只替换这一张后的完整 FID 变化，按相同方向求平均作为目标。每折用其余 96 条提示重新计算标签并拟合岭回归，将四折各自选出的实际图像合并计算训练选择 FID。schnell 上单位、高增益、四折动态选择分别为 **170.349849、170.706772、170.882935**，动态预测在 63/128 条提示上提高增益。因此本地实验整体选择单位增益，表中同时保留已登记的本地动态候选。dev 在其自身拟合中选中动态规则，并将全部 128 条 dev 图像上拟合的系数原样用于本次 schnell 留出。[训练选择、逐行替换与系数](selection.json) · [dev 训练实验](../../flux_dev/prompt_gain_fid_v1/README.md)

两模型的 T5 文本协议分别为 256 和 512 token，但归档中的 pooled CLIP 条件在共享的 128 条拟合提示及 256 条留出提示上均逐值相同。在这 128 条拟合提示上，两模型对应的完整 FID 单图替换标签有 68/128 个同号，Spearman 相关为 0.135。两套拟合规则在 256 条留出提示中的 96 条上作出了不同决策。dev 使用官方原生权重、50 步和 CFG 3.5，schnell 使用自定义 SVD32、4 步和 CFG 0，这一比较同时包含这些生成条件的变化。[真实文本张量核对与两种决策](routes.json) · [训练矩阵](train_features.npz)

## 原始测量校验

第一次留出重放在校验静态高增益端点时终止。当时尚未计算动态留出 FID。高增益的另一 CUDA 特征提取会话使用相同 JPEG，在匹配参考特征矩阵的单分量上最大相差 0.000286；用其自己的参考复现该端点 FID256 134.682305，使用统一的原始参考则得到 134.682295。修订将每个端点分别与其自身评分收据核验，再用统一的参考核验此前公布的所有静态对照和本次动态结果。重新拟合的模型系数、训练读数及两种规则的 256 行路由与修订前逐项相同。[初次绑定](protocol_initial.json) · [初次训练选择](selection_initial.json) · [初次留出路由](routes_initial.json) · [校验代码差异](holdout_source_repair.diff)

从仓库根目录可复算。前两条命令只读取随仓库提供的矩阵、协议和收据，独立重建 1,024 次单图替换、全部模型系数、七项留出 FID 和七个近似区间。原始生成档案齐全时，后两条命令还核验物理配置、提示与种子、PNG 和 JPEG 字节以及 Inception 提取来源。[独立验算](verification.json)

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
unset MKL_NUM_THREADS
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
.venv/bin/python scripts/fid_research/flux_schnell_prompt_verify.py train
.venv/bin/python scripts/fid_research/flux_schnell_prompt_verify.py holdout
.venv/bin/python scripts/fid_research/flux_schnell_prompt_transfer.py fit
.venv/bin/python scripts/fid_research/flux_schnell_prompt_transfer.py holdout
```
