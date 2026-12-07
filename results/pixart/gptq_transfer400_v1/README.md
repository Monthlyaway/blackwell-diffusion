# PixArt-Σ FID 修正在 GPTQ 残差上的迁移

完整轨迹 FID 梯度在 SVD32 上拟合了 28 个文本交叉注意力块的 56 个 K/V 上投影，并用实际 FID100 选定了更新幅度。本实验固定该更新，测量它在既有 SVD32 + GPTQ 残差上的 FID400 效果。SVD32 上的两组普通推理对照已经发布，原权重为 102.2788，加入修正后为 100.9434；登记本实验时这两个开发集分数已知。[原确认结果](../joint_ordinary400_v1/README.md) · [冻结协议](protocol.json)

四套检查点均有 280 个原生目标投影。CPU 绑定检查了各自的独立完整文件指纹及每组 56 个 K/V 上投影的打包指纹。普通推理进程分别从磁盘加载四套完整变换器，复核 GPU 端 280 个残差张量和 56 个 K/V 上投影。质量评估使用之前的 400 条提示词和种子，两套 GPTQ 配置各自新生成 400 张图像；四个模型在同一会话分别做三次预热与十次计时。[完整权重与残差差异](weights.json) · [权重绑定](state_binding.json) · [生成与评测实现](../../../scripts/fid_research/pixart_gptq_transfer400.py)

主要比较是 GPTQ 上加入 FID 修正前后的差值。次要比较包括两套既有策略的直接差异、同一修正在两种残差上的效果差。所有差值都使用相同的十个类别平衡删除组。正式运行完成后，此目录将生成 `report.md`、`fid_latency.png` 与 `completion.json`。

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python scripts/fid_research/pixart_gptq_transfer400.py bind
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python scripts/fid_research/pixart_gptq_transfer400.py run
```
