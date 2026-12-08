# 用真实图像 FID 学习 FLUX 的 T5 条件增益

在 FLUX.1-schnell 的 256 张配对图像上，训练时选定的 T5 路由得到 **FID 134.56960**。它在 135 条提示上使用 FF 增益 1.0625，在其余 121 条使用 1。相对始终使用 1.0625，FID 差为 **−0.11270**，八组配对删除的近似 95% 区间为 **[−1.95474, 1.72935]**。该确认面板此前已用于研究静态端点和 CLIP 路由，区间不足以确立相对静态增益的优势。[图像分数与区间](outcome_schnell.json)

| schnell，1024²，4 步，匹配的 256 张真实 JPEG | 生成图像 FID ↓ | T5 路由减去该方法 | 近似 95% 区间 |
| --- | ---: | ---: | ---: |
| 官方 Nunchaku 原生 NVFP4 权重 | 135.72293 | −1.15333 | [−5.98891, 3.68224] |
| 自定义 SVD rank 32，FF 增益 1 | 135.13127 | −0.56167 | [−2.10304, 0.97970] |
| 自定义 SVD rank 32，FF 增益 1.0625 | 134.68229 | −0.11270 | [−1.95474, 1.72935] |
| 旧 CLIP 自适应，131/256 次选 1.0625 | 135.28706 | −0.71746 | [−2.34075, 0.90582] |
| T5 自适应，135/256 次选 1.0625 | **134.56960** | | |

每条提示贡献一张已运行原生推理的 PNG，使用该端点对应的完整 Inception 特征。按相同提示分组同时删除候选、对照和参考图像，使用七个自由度的 t 系数。重新核验了 768 张原生 PNG 和 256 张真实 JPEG 的文件哈希。FID 是在归档特征上对新选定的 256 张图像重算的。条件切换的端到端延迟仍待实测，此表的数值不能提供新的 FID–Latency 部署点。[每张图像的来源](../../flux/prompt_gain_transfer_v1/holdout_sources.json) · [每条提示的选择](routes_schnell.json)

## 原生文本输入

在相同 128 条训练提示和 256 条确认提示上，两模型的 pooled CLIP 条件 384/384 逐元素一致。dev 使用缓存的 512 个 BF16 T5 向量，schnell 使用 256 个，每个向量都是 4096 维。我们对所有位置求均值，保留管线实际传入的 padding。再将均值乘以各自原生权重中的 BF16 `context_embedder.weight`，加上 `bias`，以 FP64 得到 3072 维的舍入前平均投影。schnell 的自定义权重替换限于 304 个 Nunchaku 量化投影，未触及这个文本输入层。

| 两模型在相同提示上的比较 | 训练 128 平均余弦 | 确认 256 平均余弦 | 训练相对 L2 | 确认相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| pooled CLIP | 1.0000 | 1.0000 | 0 | 0 |
| T5 全序列均值 | 0.9589 | 0.9613 | 0.3069 | 0.2980 |
| 模型各自的 T5 投影均值 | 0.9742 | 0.9800 | 0.2752 | 0.2483 |

相对 L2 均以该提示的 dev 范数为分母。原生投影矩阵和偏置的全局余弦分别为 0.999768 和 0.999942，相对 L2 为 0.02682 和 0.01918。首条训练提示另以 CPU 的实际 BF16 逐 token 线性层前向求均值，与舍入前估计的相对 L2 在 dev 和 schnell 上分别为 0.0000722 和 0.0001320。这一校验覆盖文本输入层。两模型还存在步数、guidance、权重及端点的差异，这些数值无法单独归因于序列长度。[条件、权重和训练结果](selection.json) · [确认集逐行 BF16 张量哈希](routes_schnell.json)

## 监督与冻结选择

每个模型用相同的 128 个提示、两个量化增益端点对应的真实生成 PNG 和固定的 2500 张 MJHQ 参考图像。以全单位端点和全候选端点为起点，每次替换一张图片，取两个方向下候选减单位的 FID 变化平均，再乘以样本数作为有符号训练标签。每折只用其余 96 张图像产生训练标签和拟合岭回归。四折样本外选择拼成 128 张图像，按集合 FID 在单位、1.0625、自适应三者中选择，再在 128 条提示上重拟合。沿用原 CLIP 实验的折叠、正则强度和零阈值。两模型同时于北京时间 12 月 8 日 03:19:21 冻结。下表使用 2500 张真实参考，与上表的匹配 256 张真实参考不同。[预注册协议](protocol.json) · [冻结选择](selection.json)

| 128 次样本外选择，对真实 2500 的图像 FID ↓ | 增益 1 | 增益 1.0625 | CLIP 自适应（选择 1.0625 次数） | T5 自适应（次数） | 本次冻结策略 |
| --- | ---: | ---: | ---: | ---: | --- |
| dev，官方原生权重，50 步 | 165.05823 | 165.02628 | 164.55825（58） | 166.10729（59） | 静态 1.0625 |
| schnell，自定义权重，4 步 | 170.34985 | 170.70677 | 170.88294（63） | 169.68552（60） | T5 自适应 |

两模型相同提示的实际端点替换成本之间的 Spearman 仅 0.135。平均端点图像特征平方欧氏距离在 dev、schnell 上分别为 85.22、105.14，与对应有符号成本的 Spearman 分别为 −0.065、0.011。T5 样本外预测与完整 128 张图像上的实际替换成本的 Spearman 分别为 −0.177、−0.012，CLIP 为 0.007、0.027。完整集合标签使用了这些行，因而另以各自排除的 32 张图像构建验证折标签，T5 相关分别为 −0.150、0.017，CLIP 为 −0.033、0.033。schnell 路由的集合 FID 虽有下降，逐提示成本排序仍弱。[训练核验和逐折标签](verify_train.json)

冻结的线性头可折叠进原输入坐标。若头为 `v,c`，文本投影为 `W,b`，则对平均 T5 使用 `W.T @ v` 和 `c + b @ v`。模型参数文件存储了两个版本。两个训练集和 schnell 确认集的每条提示路由均一致，成本最大误差为 2.58e−14。图像 FID 的两种独立计算在确认集上最大相差 4.44e−12，八个配对差与区间用独立实现复算，最大误差 4.63e−11。[选择与折叠参数](selection.json) · [确认核验](verify_schnell.json)

## CPU 复现

在仓库根目录运行。可移植重放只读取仓库中的紧凑矩阵、原实验的 Inception 特征和来源收据。训练重放使用独立 SVD 实现，对每个模型重做 1024 次实际单图替换并重拟合四折头。schnell 确认重放从 4096 维 T5 均值和冻结的折叠参数重新决定 256 条路由。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
P=.venv/bin/python
$P scripts/fid_research/flux_context_portable.py verify dev train
$P scripts/fid_research/flux_context_portable.py verify schnell train
$P scripts/fid_research/flux_context_portable.py verify schnell holdout
$P -m unittest flux_context_test
```

本机含完整原生检查点、提示缓存和实际图片时，可从物理输入重新拟合和计分。

```bash
$P scripts/fid_research/flux_context_gain.py fit
$P scripts/fid_research/flux_context_evaluate.py evaluate-schnell
$P scripts/fid_research/flux_context_verify.py train
$P scripts/fid_research/flux_context_verify.py schnell
```

独立 dev 面板包含 128 条提示，每条都有两个实际生成的 50 步原生端点。训练预选的固定高增益 FID 为 **168.19076**，单位增益为 168.98916。作为事前指定的诊断，T5 动态规则在 50 条提示上提高增益，得到 168.81354，相对固定高增益的差为 +0.62278，配对 95% 区间 [−3.06959, +4.31515]。同一批图上的 pooled CLIP 规则为 168.69449。动态策略按已冻结的文本决策逐行取图。dev 动态端到端耗时尚待实测。[留出结果](outcome_dev.json) · [复算](verify_dev.json) · [特征与文本归档](portable_dev_holdout.json)

```bash
$P scripts/fid_research/flux_context_evaluate.py evaluate-dev
$P scripts/fid_research/flux_context_verify.py dev
$P scripts/fid_research/flux_context_portable.py export dev holdout
```
