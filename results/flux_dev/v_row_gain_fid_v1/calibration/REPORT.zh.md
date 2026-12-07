# FLUX.1-dev 原生 V 行校准

对官方 dev 检查点中 76 个融合 QKV 组的 233,472 个 V 输出行分别拟合一个 rank32 上投影增益。逐元素核对对应的 717,225,984 个 dev BF16 教师权重。每行对原始输入坐标的重建平方误差求出连续最优增益偏移，截断至 ±1/32，再按部署精度导出两个对称候选。下表使用导出后的实际 BF16 上因子计算。

| 候选 | 全部 V 权重误差平方和 | 相对单位变化 | 改变的 BF16 上因子元素数 |
|---|---:|---:|---:|
| 官方单位 | 25889.873142 | 0 | 0 |
| alpha = +1 | 25886.650513 | −0.012447% | 4,907,549 |
| alpha = −1 | 25900.416870 | +0.040725% | 4,907,741 |

校准方向的 10%、50%、90% 分位分别为 −0.008520、+0.000362、+0.009817。共有 215 行触及负界、353 行触及正界，零能量行数为 0。每组校验了按单位增益重包产生与原始检查点相同的 packed BF16 字节，并从两个实际导出文件逐组复核 Q/K 行、V 行、键集合及哈希。候选只替换 76 个原生模块的 packed `proj_up`，使用原推理算子。

监督信号是各向同性输入假设下的局部权重误差。实际生成的 FID128 和独立 FID256 是后续选优和确认的依据，本次 CPU 校准未生成图像。物理状态和逐行充分统计分别见 [completion.json](completion.json)、[diagnostics.json](diagnostics.json)、[row_statistics.safetensors](row_statistics.safetensors)。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=src:scripts:vendor/deepcompressor
nice -n 12 .venv/bin/python scripts/fid_research/flux_dev_v_row_calibration.py build
nice -n 12 .venv/bin/python scripts/fid_research/flux_dev_v_row_calibration.py verify
nice -n 12 .venv/bin/python scripts/fid_research/test_flux_dev_v_row_calibration.py
```
