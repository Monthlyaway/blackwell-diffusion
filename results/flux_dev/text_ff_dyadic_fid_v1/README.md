# 用图像 FID 选择 FLUX.1-dev 两层文本 FF 的 NVFP4 动态范围

在官方 Nunchaku NVFP4 rank-32 检查点的两个文本前馈收缩投影中，同时把活动 BF16 平滑因子和权重外尺度乘以同一系数。在理想的线性算术中，激活除以该系数、投影再乘回，输出相同。E2M1 激活、E4M3 尺度的上下界及 BF16 舍入使实际输出随系数变化。在两条训练提示的首个扩散步，两层均选中原七档网格的下边界 1/8。另外两条提示上，量化投影对同输入 BF16 教师的局部输出 MSE 降低 79.41%，激活误差经主权重投影后的 MSE 却增加 26.97%。这些局部观测来自四条此前检查过饱和现象的提示。[机制、采样范围和限制](../text_ff_dyadic_range_v1/README.md)

本实验在三个固定的部署中以完整 50 步生成图的 FID128 选参。两个目标投影为 `transformer_blocks.{0,1}.ff_context.net.2`，运算使用原生融合 NVFP4。每个设置的四个物理字段已经过 CPU 读取实际检查点和已安装 Nunchaku 加载路径的验证。[协议](protocol.json) · [原生参数及实现指纹](implementation.json)

| 部署 | 两层活动 `smooth_factor` 倍率 | 两层 `wtscale` 倍率 | 拟合图像 |
| --- | ---: | ---: | --- |
| unit，官方对照 | 1 | 1 | 128 张已认证普通生成图 |
| m1 | 1/2 | 1/2 | 128 张新图 |
| m3，局部误差选择 | 1/8 | 1/8 | 128 张新图 |

四条诊断提示位于 128 张拟合清单的前四行。这些提示用于提出搜索臂，因而均属开发数据。256 条确认提示与拟合面板完全分离。原始官方模型在两个面板上的结果此前均已公布。协议固定了原始 FID128 对照的 PNG、实际 Inception 特征、推理条件与哈希，两个候选在另一次运行中按类别平衡的顺序交错生成。三臂使用相同的 MJHQ 提示、种子和参考 JPEG，分辨率 1024、指导强度 3.5、文本长度 512、batch 1。按标准 2048 维 clean 图像 FID128 最低值选择，同分先 unit、再 m1、再 m3。评分使用单张 5090、batch 8、关闭 TF32。[拟合与确认程序](../../../scripts/fid_research/flux_dev_dyadic_fid.py)

若 unit 胜出，记录选择并关闭。若 m1 或 m3 胜出，在确认集上用新的普通原生部署交错生成 256 张官方图和 256 张冻结赢家图，另外用已经测得的原始官方 FID256 和有序特征估计对照的重复变化。主要结果为赢家减同场官方的 ΔFID256，在相同生成和真实样本上同时删除 8 个类别平衡组之一，每组 32 行，报告固定种子下的配对 t(7) 近似区间。单图延迟用独立的 3 次预热和 10 次同步计时每臂测量，包括提示嵌入读取及传输、50 次去噪、VAE 和 PIL。权重在计时前激活。仅当赢家的 FID256 低于新生成官方对照、时间比不高于 1.05 时晋级；晋级结果保存 `adapter/dyadic_<arm>.safetensors`，包含可覆盖到原始 safetensors 的四个官方键，基础检查点及逐字段指纹写入完成凭据。

## 运行与复核

从仓库根目录运行。CPU 注册与核验读取本地真实模型、历史原图、特征及嵌入。生成过程对每次带种子的调用写尝试回执，核对已经完成的 PNG 后可续跑。确认阶段会先重读拟合分数和冻结选择。

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset MKL_NUM_THREADS
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
driver=scripts/fid_research/flux_dev_dyadic_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" fit
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_flux_dev_dyadic_fid test_flux_dev_dyadic_states
```

已验证实际加载器将一元素 CPU BF16 `wtscale` 保存在普通属性中，原生 GEMM 将其作为 FP32 标量读取。切换和恢复同时管理它与打包的活动平滑参数，确认真实对象身份、字节及其余模型状态。推理步内沿用原始 GELU、量化、低秩和 FP4 GEMM 路径。发布结果时，搜索须读取 `selection.json`，确认须读取 `completion.json` 及其关联回执。[状态安装及导出](../../../scripts/fid_research/flux_dev_dyadic_states.py) · [真实加载、失败回滚及导出测试](../../../scripts/fid_research/test_flux_dev_dyadic_states.py)
