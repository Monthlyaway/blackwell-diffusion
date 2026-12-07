# 三模型 MJHQ 搜索集上的 Clean-FID

本次重新对历史 1024 分辨率搜索输出提取 Clean-FID 的 2048 维特征。20 个方法均覆盖完全相同的 128 个 prompt、seed 和真实 MJHQ 参考图。此表用于研究有限样本 FID 监督的行为。只有 32 张或清单不同的输出另记于 JSON，不参与排序。

| 模型 | 配置 | FID₁₂₈ ↓ | 均值项 | 协方差项 | 半集 A FID₆₄ | 半集 B FID₆₄ |
|---|---|---:|---:|---:|---:|---:|
| sana | `bf16` | 171.650 | 2.764 | 168.885 | 211.421 | 202.635 |
| sana | `i1_combined` | 171.726 | 2.816 | 168.911 | 207.298 | 205.697 |
| sana | `svd_iter_r32` | 172.239 | 2.836 | 169.403 | 210.970 | 203.283 |
| sana | `i3_output_mse` | 172.795 | 2.870 | 169.925 | 211.679 | 204.058 |
| sana | `naive` | 175.881 | 3.146 | 172.735 | 211.866 | 209.813 |
| pixart | `i2_discrete_probe_v1` | 172.849 | 3.061 | 169.788 | 211.725 | 204.736 |
| pixart | `i7_combined_ff` | 172.880 | 3.093 | 169.786 | 208.820 | 206.200 |
| pixart | `i3_output_mse` | 172.942 | 3.116 | 169.826 | 209.362 | 206.697 |
| pixart | `svd_iter_r32` | 172.965 | 3.008 | 169.956 | 212.666 | 203.759 |
| pixart | `i2_discrete_ff_out` | 173.321 | 2.926 | 170.395 | 210.838 | 205.613 |
| pixart | `i2_mixed_selected` | 173.342 | 2.960 | 170.381 | 210.108 | 206.908 |
| pixart | `i4_group4` | 173.347 | 2.777 | 170.570 | 211.308 | 206.539 |
| pixart | `i2_discrete_mixed` | 173.512 | 2.898 | 170.614 | 211.720 | 204.309 |
| pixart | `bf16` | 173.993 | 3.190 | 170.804 | 214.386 | 204.110 |
| pixart | `svd_iter_r32+gptq` | 174.743 | 3.408 | 171.334 | 212.170 | 206.228 |
| flux | `custom_svd_iter_r32` | 176.536 | 3.181 | 173.355 | 207.955 | 216.872 |
| flux | `bf16` | 177.414 | 3.426 | 173.988 | 211.462 | 214.705 |
| flux | `official_native_v2` | 178.286 | 3.345 | 174.941 | 213.871 | 217.335 |
| flux | `custom_i3_output_mse` | 179.087 | 3.239 | 175.848 | 213.446 | 217.014 |
| flux | `custom_i1_combined` | 179.570 | 3.372 | 176.199 | 214.242 | 218.157 |

两个半集由固定的 PCG64 seed 20261206 对共同的 128 行做一次无放回置乱，再各取 64 行。模型内两半的 FID 排名 Spearman 相关分别为 SANA +0.30、PixArt −0.697、FLUX-schnell +0.90。SANA 的 I3 相对 SVD32，两半分别高 0.710 和 0.775，完整搜索集高 0.556，而先前独立 MJHQ5000 的点估计低 0.120。PixArt 的 I7 相对 SVD32 在 A 半低 3.846、B 半高 2.441。上表可用于筛选，两个搜索半集的方向和差值不能替代独立大样本验证。[已有 MJHQ5000 结果](../results/reports/final5000/report.md)

对 SANA I3−SVD32 使用 8 个等大小删组，在真实参考、候选和控制上同时删去相同 16 个 prompt。删组标准误为 1.609，基于 7 自由度 t 的探索性 95% 区间为 [−3.248, +4.361]。区间依赖有限样本近似，仅描述给定种子下 prompt 变化带来的敏感度。FID 的有限样本偏差与多候选选择偏差仍然存在。 [删组明细](../results/reports/sana_search128_i3_fid_sensitivity.json)

计算时将生成图与真实参考的特征分别去均值，除以各自的 √(N−1)，得到矩阵 A 和 B。FID 的协方差项为 ‖A‖²_F + ‖B‖²_F − 2‖ABᵀ‖_*。128 行时以 float64 直接对 128×128 矩阵求奇异值，无需对秩亏的 2048 维协方差做对角正则。小矩阵的全秩、秩亏例上与 clean-fid 的 sqrtm 结果最大绝对差为 2.6×10⁻⁷。全组超 98% 的 FID₁₂₈ 来自协方差项，这一比例受样本规模影响，不能推断 FID₅₀₀₀ 的组成。 [完整数值及逐组缓存哈希](../results/reports/search128_fid.json)

按仓库根目录运行以下命令可重建结果。特征缓存的 `ids` 与 `features` 按清单行序一一对应，`provenance` 包含各图内容哈希和提取器版本。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python scripts/search_fid_features.py
.venv/bin/python scripts/paired_fid_sensitivity.py \
  --candidate artifacts/fid_features/search128/sana/i3_output_mse.npz \
  --control artifacts/fid_features/search128/sana/svd_iter_r32.npz \
  --real artifacts/fid_features/search128/real.npz \
  --output results/reports/sana_search128_i3_fid_sensitivity.json
```
