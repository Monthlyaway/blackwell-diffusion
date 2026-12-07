# 混合增益配置中的逐图 FID 贡献

FLUX 的原训练目标考察一张图分别在全单位和全高增益集合中的替换收益。实际条件推理会生成两档增益混合的集合。为检验集合组成对监督的影响，本实验从全单位开始，按均匀随机顺序逐条替换为增益 1.0625 的真实生成图，每替换一张都重新计算完整 2,048 维 FID。每条随机顺序也反向走一遍，使用 16 对顺序的均值，估计每条提示的 Shapley 贡献。每条路径在全部提示上的贡献之和精确等于两个静态端点的 FID 差。[事前协议](protocol.json)

两种目标的配对图像、参考图、文本特征、四折划分、岭正则和部署阈值均相同。分别在四折的 96 条训练行上重算贡献，预测其余 32 条。将 128 个折外决策拼成一个实际 PNG 集合，对 2,500 张独立参考图计算 FID。在全部 128 条上另行重拟合部署参数。dev 使用 pooled CLIP，schnell 使用原生输入层的 T5 投影。[全部路径贡献与冻结参数](selection.json)

| 模型 | 新旧逐提示标签的秩相关 | 标签变号 | 折外决策改变 | 原目标的折外 FID | 混合路径的折外 FID |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 0.99931 | 1/128 | 2/128 | 164.55825 | 164.70984 |
| schnell | 0.99963 | 0/128 | 0/128 | 169.68552 | 169.68552 |

若把端点替换的标签按每张图的质量权重求和，schnell 的原估计为 +0.28959，实际高增益减单位端点为 +0.35692；混合路径恰好给出 +0.35692。该改动修正了整体归因，两模型的逐提示排序却几乎相同。把 16 对路径分为两个独立的 8 对子样本，得到的标签秩相关在 dev 和 schnell 上分别为 0.99969、0.99975。

在此前使用过的 256 条 schnell 提示及其匹配 JPEG 上，重拟合后的混合路径规则和原规则仅有一条路由不同。实测图像 FID 分别为 **134.54613、134.56960**，配对差为 **−0.02347 [−0.17284, +0.12590]**。固定高增益为 134.68229，单位增益为 135.13127，官方为 135.72293。两种目标对这批提示给出的微小差异不足以区分效果。本次复用普通原生推理 PNG；变更拟合参数后的策略未单独测速。[逐提示决策和完整配对区间](schnell_holdout.json)

在新的独立 dev128 面板上，混合路径目标将一条提示改为高增益。其冻结规则在 67 条提示上选高增益，匹配参考 FID 为 **168.71179**。同批原端点监督为 168.69449，两者差 +0.01730，配对 95% 区间 [−0.03898, +0.07357]。固定高增益为 168.19076。各规则使用同一批 256 张原生 PNG；这些指标共享图像和参考。[逐条决定与配对区间](dev_holdout.json)

从项目根目录可在 CPU 重算。独立程序以 QR 压缩的交叉因子做直接 SVD，逐项核对每个模型的一对完整随机路径、折外图像 FID 和 schnell 留出图像 FID。[独立复算](verification.json)

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
.venv/bin/python scripts/fid_research/flux_gain_permutation_fid.py train
.venv/bin/python scripts/fid_research/flux_gain_permutation_fid.py schnell
.venv/bin/python scripts/fid_research/verify_flux_gain_permutation.py
```

dev 的新 128 图留出与原 CLIP 研究共享，在其首次出图前已冻结这里的规则。用 `flux_gain_permutation_fid.py dev` 计算该面板的 FID；相同图像上的多种规则之间共享取样噪声。
