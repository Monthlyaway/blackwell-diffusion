# PixArt-Σ 原生低秩归约与图像 FID 选参

同一套 PixArt SVD32 权重在相同种子下重复生成，200 对输出全部有像素差异。本实验在原发行版与混合归约两种算术上，用同一组真实图像 FID200 比较相同的五组物理权重。每组权重都保留 280 个目标投影的原生 NVFP4 主支路。五组分别使用原 K/V 上投影、只更新 K、只更新 V、两者全幅更新、两者半幅更新。归约内核改变之前的 K/V 更新在同一原始物理坐标中构造，混合后端再折叠已冻结的二次幂增益。[重复出图实验](../../../notes/PIXART_FID200_REPEAT.md) · [物理权重](weights.json) · [内核与计时验证](../rank32_lattice_smoke_v1/README.md)

初次发行版搜索的 1,000 张 PNG、200 张 MJHQ 参考图及其六个图像特征库已复核。按上述顺序，FID200 为 145.0930、145.5450、144.6574、145.8975 和 142.9620。混合后端在硬件验证通过后，使用相同的 200 条提示词、种子和参考特征，从实际生成图的 FID200 选择权重。[历史搜索复核](donor.json) · [搜索与独立确认协议](protocol.json)

随后在新的 400 条提示词上，分别以两种归约部署原权重、原发行版选中的权重、混合算术选中的权重。主要比较是混合算术选出的混合部署与原始发行版 SVD32 的 FID400 差，同时报告在相同算术下只换权重、在相同权重下只换归约以及两者的交互。每臂在同一 RTX 5090 上交错预热三次、同步计时十次。若两个后端选中同一组权重，同后端的重复角色共用该部署的图像。新面板按十类均衡取样，完整排除记录和可生成的候选清单已冻结。[400 条提示词](confirm400.json) · [输入排除与参考图核验](panel_audit.json)

```bash
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
driver=scripts/fid_research/pixart_lattice_direct_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
.venv/bin/python "$driver" search
.venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```
