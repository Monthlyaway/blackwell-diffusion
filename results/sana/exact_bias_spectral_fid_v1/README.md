# SANA 半幅偏置的 FID 改善来自哪些图像特征方向？

半幅偏置相对同后端零偏置的图像 FID，在 80 条搜索提示上降低 0.6156，在另 400 条提示上降低 0.6217。两批图的总差接近，贡献最大的方向却发生了变化。在搜索图中，按独立参考图像方差排序的第 33–128 个主成分贡献 −0.6537。确认图上，同一子空间只贡献 −0.0435。前 32 个主成分从 +0.2849 变为 −0.2571。每个比较都使用同一组提示、种子、原生 NVFP4 投影和重编译内核。[原生部署与开发图像 FID](../exact_bias_fid_v1/results.md) · [全部分量](forecast.json)

| 独立 MJHQ 参考主成分 | 参考方差占比 | ΔFID80 | ΔFID400 | 两批同号 |
| --- | ---: | ---: | ---: | --- |
| 1–32 | 37.11% | +0.2849 | −0.2571 | 否 |
| 33–128 | 27.76% | −0.6537 | −0.0435 | 是 |
| 129–512 | 27.75% | −0.4769 | −0.2058 | 是 |
| 513–2048 | 7.38% | +0.2302 | −0.1153 | 否 |

在 2,500 张额外 MJHQ 图上拟合 PCA，四组方向固定用于分解每个物理部署的完整 2,048 维 FID。每个部署先在所有特征上求最优高斯耦合，再沿各组基向量累计均值差和协方差位移的平方。交叉项使用中心化数据矩阵乘积的极分解，数值零奇异值取零交叉相关。这样得到的四项相加复现样本协方差定义下的普通 FID，也保留了不同主成分间相关性对最优耦合的影响。四个数据集的 ID、文件名和规范化提示词分别去重并核验互斥。[数值实现](../../../scripts/fid_research/fid_procrustes_bands.py) · [公开的训练参考特征](../../fid_protocol/real_fit2500/features.npz)

对将要生成的重编译部署，普通 FID400 给出 **ΔFID5000 预测 −0.6217**。仅累加两批同号的 FID400 分量，预测为 **−0.2493**。两个规则均选半幅，零变化预测按登记的平局规则选零偏置。前两个标量的准确性可以用终评区分，本例中它们产生相同的部署决策。半幅已由 FID80 选出，两小面板的总 FID 在这次分析前已经公开。预测与分组在两种重编译终评开始前封存；普通推理发布的最终分数仍按全部 2,048 个维度计算。[冻结协议](protocol.json) · [生成、特征和计时协议](../exact_bias_final5000_v1/protocol.json)

从仓库根目录复算开发数据，并在两组终评核验后运行最后一条命令。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python -m unittest test_fid_procrustes_bands test_sana_bias_spectral_fid
.venv/bin/python scripts/fid_research/sana_bias_spectral_fid.py fit
.venv/bin/python scripts/fid_research/sana_bias_spectral_fid.py compare
```
