# 用 PixArt 的 1,200 张留出图预测 5,000 图 FID 差

**终评实测。** 半幅 K/V 减 SVD32 的 FID5000 差为 **−0.022569**，两项预先冻结的预测都给出了相同方向，绝对误差分别为 **0.140760** 和 **0.148364**。与保留 BF16 文本 K/V 的两项比较均发生方向反转。三对差值共用三组图像，代表同一轮终评。[三项预测逐一核验](outcome.json) · [绝对 FID 与单图延迟](../masked_kv_final5000_v1/README.md)

FID200 选出的原生半幅 K/V 权重，在两批普通部署的合并留出图上比 SVD32 低 0.163329 FID。直接沿用这个差值时，预测 FID5000 差为 **−0.163329**。若假定两套量化部署的有限样本 FID 差随 \(1/n\) 线性变化，预测为 **−0.170933**。两种方法在这个主要比较上只相差 0.007604。预测在北京时间 2026 年 12 月 7 日 22:40:59 封存，当时终评图像生成已开始，终评特征和评分尚未发布。[冻结预测与 32 份开发面板实测值](forecast.json) · [计算协议](protocol.json)

| 量化部署差，左侧减右侧 | 32 个半面板的平均 ΔFID600 | 原样沿用 ΔFID1200 | 按 1/n 外推的 ΔFID5000 |
| --- | ---: | ---: | ---: |
| 半幅 K/V − SVD32，主要比较 | −0.153323 | −0.163329 | −0.170933 |
| 半幅 K/V − BF16 文本 K/V | −0.394234 | −0.355910 | −0.326783 |
| SVD32 − BF16 文本 K/V | −0.240911 | −0.192581 | −0.155850 |

三套部署共用同一原生 SVD32 底座，分辨率 1024、20 步、CFG 4.5、batch 1。半幅方案只更新 56 个原生文本 K/V 上投影，BF16 文本 K/V 对照保留 224 个原生量化投影。输入来自已公布的普通部署 800 和 400 图两轮验证。脚本重新核对 8 个特征库的来源、哈希、清单顺序和原图摘要，逐组复算原始 FID。1,200 个开发提示与登记的 5,000 个终评提示在 ID、规范化文本、文件名、种子上无交叉。三组物理部署和终评选择在预测前就已固定。[1,200 图来源及原图审核](../masked_kv_pooled_holdout1200_v1/README.md) · [冻结权重和终评部署](../masked_kv_final5000_v1/selection.json)

对每个预设拆分，在两个原始会话的每个 MJHQ 类别内按带拆分编号的 ID 哈希排序，各取一半并保留其互补部分。每个半面板有 400 张来自原 800 图会话，200 张来自原 400 图会话，每类 60 张。每张生成图与同一索引的真实参考 JPEG 始终一起抽取。分别计算三个臂在每个半面板上的标准 2048 维 clean 图像 FID，再对 16 对互补半面板的 32 个差值等权求均值 \(\bar\delta_{600}\)。在 \((1/600,\bar\delta_{600})\)、\((1/1200,\delta_{1200})\) 两点上拟合直线并代入 \(1/5000\)，可得

\[
\widehat\delta_{5000}=\delta_{1200}+0.76(\delta_{1200}-\bar\delta_{600}).
\]

32 个半面板复用同一批图。扩样能否改善预测，要等随机种子与提示均独立的新 5,000 图揭晓。两个预测器在三个比较上方向一致，其中一个比较由另两个线性决定。这里检验当前三套权重的分数传递，不能用多组同号结果推断更广泛的选参性能。

运行 `verify` 可从两批公开特征复算冻结预测，支持数值舍入容差。运行 `compare` 后，若完整终评回执已发布，脚本将实测 FID5000、差值方向、每项预测的绝对误差、配对近似区间写入本目录的 `outcome.json`。它核对三种部署的权重、真实特征摘要、最终质量和计时回执，并将每个公布对比与绝对 FID 独立作差。[预测和终评核验程序](../../../scripts/fid_research/pixart_kv_forecast5000.py) · [数值与前瞻隔离测试](../../../scripts/fid_research/test_pixart_kv_forecast5000.py)

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/pixart_kv_forecast5000.py verify
.venv/bin/python scripts/fid_research/pixart_kv_forecast5000.py compare
.venv/bin/python -m unittest -v test_pixart_kv_forecast5000
```
