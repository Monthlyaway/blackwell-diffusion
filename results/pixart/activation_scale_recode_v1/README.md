# 用实际存储的 E4M3 尺度分配 PixArt 激活的 E2M1 码

Nunchaku 的 SM120 编码器先计算每 16 个平滑激活的最大绝对值除以 6，使用该值的近似倒数分配 E2M1 码，再将尺度舍入到 E4M3 交给 FP4 GEMM。上游代码本身就提出了舍入顺序的问题。我们将尺度字节固定，只在分配四比特码时使用实际可表示的尺度。DeepCompressor 的参考量化器已有这个舍入选项。[原生 CUDA 编码](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh) · [参考量化实现](../../../src/blackwell_quant/quantizer.py)

取 PixArt-Σ 的 224 个图像 token 投影、八条训练和另八条留出 BF16 去噪轨迹。每条轨迹选第 1、7、14、20 步，每步在两支 CFG 各取两个 token。每个面板包含 2,838,528 个量化块、45,416,448 个输入元素和同样多的输出元素。正提示有效文本 token 由另一套掩码校准采集，因此这里排除了 56 个文本 K/V 投影。输出对照采用相同 BF16 输入和教师层，在 CPU 上重放压缩权重、低秩支路、偏置和 BF16 中间舍入。原生近似倒数、张量核累加顺序和闭环生成的差异需在 5090 上测量。[采样与判据](design.json) · [逐层训练测量](train.json) · [逐层留出测量](heldout.json)

| 同输入误差 | 训练变化 | 留出变化 |
| --- | ---: | ---: |
| 平滑激活的量化 MSE | −5.020% | −4.997% |
| 通过物理残差权重后的激活误差 MSE | −4.974% | −5.179% |
| 含低秩和偏置的投影相对 BF16 教师 MSE | −2.939% | −3.017% |
| 降低投影 MSE 的层数 | 224 / 224 | 224 / 224 |
| 降低总输出误差的提示词数 | 8 / 8 | 8 / 8 |

留出集上 2,548,323 个 E2M1 值改变，占 5.61%。逐元素检查确认在存储尺度下重编码的绝对误差均未增大，观察到的 762 个零尺度块保持原样。以输出元素等权汇总，BF16 教师输出 MSE 从 0.01434069 降至 0.01390807。设原输出误差为 e，更新量为 d，则误差平方和的变化为 2⟨e,d⟩+‖d‖²。留出面板的两项分别为 −261,404.99 和 +241,756.87，净变化 −19,648.12。逐提示计算该恒等式时，两次 BF16 输出先分别提升到 FP64 再作差。[训练汇总](train_summary.json) · [留出汇总](heldout_summary.json)

训练面板的八类投影均通过“该类总输出误差下降”的规则。其中 28 个交叉注意力 Q 投影占训练总误差降幅的 55.37%，留出面板为 54.89%。绝对误差按各层实际输出单位相加，各层的下游放大系数不同。基于这一观测，可以把只改 28 个 Q 与改全部 224 个图像投影作为两套原生配置，将原配置也交给完整生成图的 FID 选择。[冻结的局部选择](selection.json)

数值复核包含穷举有符号 E2M1 码、零尺度与中点、手工解码两个物理权重行并独立计算该层的输出误差。初次程序在训练汇总前因 FP32 差值的误差分解精度退出，首次设计保存在本目录。改用 FP64 计算差值后重新冻结，两个面板从原始轨迹各重放两次，逐字节结果一致。[首次设计](initial_design.json) · [测量程序](../../../scripts/fid_research/pixart_activation_scale_recode.py) · [独立数值测试](../../../scripts/fid_research/test_pixart_activation_scale_recode.py)

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/pixart_activation_scale_recode.py
.venv/bin/python -m unittest test_pixart_activation_scale_recode
```
