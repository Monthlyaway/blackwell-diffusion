# SANA 末步隐状态、图像位移与真实图 FID

对同一个原生隐状态应用两套已训练的 BF16 权重差，按实际 CFG 4.5 合并无条件和有条件两支。下表给出 120 条训练提示上，速度变化 RMS 与实际 Inception 位移长度的 Spearman 相关。两臂采用完整的同前缀解码 PNG，对应真实 JPEG 和相同的 FID120 导数。速度 RMS 使用实际 BF16 权重值进行 FP64 线性重算，未包含候选 GEMM 输出舍入。

| 冻结输出头 | 速度变化 RMS 中位数 | 特征位移 L2 中位数 | 两者跨提示秩相关 | 位移与 FID 导数的余弦中位数 | 特征位移一阶 ΔFID120 | 实测 ΔFID120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 配对 FID120 训练 | 0.12186 | 1.29421 | 0.04256 | −0.05496 | −2.65570 | −1.32057 |
| FD520 训练 | 0.12292 | 1.17409 | 0.05977 | −0.05003 | −1.91677 | −0.75726 |

两个头在这些提示上都有很弱的激活扰动幅度与特征位移长度的单调关联。将真实解码后的特征位移与发行版 FID 的导数点乘并逐图求和，仍高估了完整经验 FID 的降幅。这里的余项来自 FID 在特征端的非线性，位移本身已包含 BF16 舍入、求解器、解码器和 Inception。[原始值](train.json) · [逐条记录](train_rows.npz) · [新 400 提示上的分析设计](design.md)

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/sana_head_activation_transfer.py train
# 下行读取经验证的新 400 条同前缀渲染
.venv/bin/python scripts/fid_research/sana_head_activation_transfer.py fresh
```
