# 可复现的原生 NVFP4 推理能否用于 PixArt 的 FID 搜索？

单张 RTX 5090 上，混合归约在两个独立进程中对 8 个相同的提示词与种子生成了 **8/8 张逐像素相同的图像**。原发行版与同布局普通编译对照各为 0/8。三臂同场中位延迟分别为混合归约 **1.5292**、原版 **1.5159**、普通编译对照 **1.5214 秒/图**。实测的一步包含 252 次融合格点归约、28 次固定顺序归约和 280 次原生 FP4 GEMM。混合方案延迟比为 1.0088，已通过本次预定门槛，将在登记的图像 FID200 搜索和 FID400 配对确认中评估。[硬件回执](completion.json) · [两进程原始记录 A](a.json) · [记录 B 与计时](b.json) · [FID 评测协议](../rank32_lattice_direct_fid_v1/README.md)

在 280 个原生投影的真实 BF16 激活重放中，单一格点在 67,092,480 个分块值中引起了 90 次截断。全部发生在交叉注意力的输出投影，某个提示在第 25 块的相对输出误差达到 54.06%。其余九类投影均无截断。由此确定一个结构规则：全部 28 个交叉注意力输出沿固定 K 顺序计算 BF16 rank32 下投影，另外 252 个投影沿用原生融合量化与下投影，只在 FP32 原子加法前做最近偶数舍入和限幅。全部 280 个主支路维持原生 NVFP4。训练时只看 8 个提示来拟合 8,960 个精确二次幂增益。用于发现交叉注意力异常的另 8 个提示也作为工程诊断数据。[完整误差分解](../rank32_atomic_lattice_full_v1/report.md) · [上游核与构建](../../../scripts/fid_research/build_pixart_lattice_down.py)

GPU 实验比较原发行版、同布局普通融合核和混合实现。第一个进程对 17 个层进行硬件校验。它每次只保留一个真实的 128 列输入分块，在原发行版上读取该分块经 BF16 MMA 得到的 FP32 部分和，再应用冻结的 2⁻¹² 格点、量化上限和 int64 求和。新核实际输出须与这一硬件参考逐位一致，输入 FP4 编码和 E4M3 尺度须与原发行版逐字节一致。混合模型还须在一个完整去噪器调用里实际执行 252 次新的融合运算、28 次原量化及固定顺序下投影、280 次原生 FP4 GEMM。

两个独立进程使用相同的八个提示和种子各生成一次完整 1024 像素图像。第二次反转每条提示内三种部署的执行顺序。比较实际解码的 RGB 字节。单图延迟在独立计时块内交错预热三次、同步测量十次，换权重和 PNG 写盘在计时外。分配后续图像 FID 搜索的条件为混合部署的 8/8 图像跨进程完全一致，且其中位延迟不超过同场发行版的 1.05 倍。[冻结配置](protocol.json) · [研究驱动](../../../scripts/fid_research/pixart_lattice_smoke.py)

```bash
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
driver=scripts/fid_research/pixart_lattice_smoke.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```
