# 原生 NVFP4 上的 CFG 调度是否有额外的图像 FID 收益？

逐步校准 CFG 在固定原生轨迹上降低了速度场的 32 维 Fréchet 距离。改变 CFG 同样会移动 BF16 教师的输出，因此这个实际图像实验将两种精度对调度的响应配对比较。三种候选调度在图像搜索前已冻结：恒定 4.5、按步最小化配对速度 MSE、按步最小化完整 32 维速度 FD。后两种各有 20 个固定系数。模型权重和去噪步数相同。[速度场分析](../public_cfg_distribution_v1/report.md) · [图像协议](protocol.json)

## 两次搜索的实际 FID

原生公开权重使用 160 个 NVFP4 逻辑投影和 BF16 文本 K/V。两次搜索在相同的 400 条 MJHQ 提示词、JPEG 和种子上进行。每次继承相应速度头实验的 400 张原生 stock 图，并在另一个进程里交错生成 MSE 和 FD 调度的各 400 张图。每种候选每次单独计算标准 CleanFID400，按两次 FID 的算术均值同时冻结全局赢家和非恒定调度赢家。精确并列时依次取恒定、MSE、FD。两次新搜索在 200 个提示词上改变 MSE 与 FD 的局部顺序。MSE 与 FD 在每次新搜索中同场比较；与历史 stock 的差值同时包含跨进程波动和观察器差异。每个继承 stock 特征都绑定到原始检查点、运行、JPEG、PNG、种子、20 次 stock 头调用及其像素摘要。

## 独立 2×2 确认

确认集每类 40 条，共 400 条。登记时排除了 23 份输入清单中的历史样本，另排除了已落盘的全部 18,768 个 MJHQ 参考文件名及其规范化提示词。排除范围包括两个 5000 清单、2500 张训练参考图、SANA 速度研究和早期公开确认集等。还按 JPEG 压缩字节的 CRC 与长度剔除重复候选。400 份选中参考的 SHA-256 均不同，10 个删除组各含每类 4 个样本。快照记录登记时的素材清单，重放无需访问历史生成图或终评结果。这个新面板只能保证与已核验输入及历史本地 JPEG 隔离。[固定确认集](confirm400.json) · [排除记录](panel_audit.json)

无论全局赢家是谁，在同一个新的四组实验内交错生成 1,600 张普通图像。原生 SVDQ 和原版 BF16 各运行恒定调度与已选出的非恒定调度。主要效应为

```text
(FID_native,selected − FID_native,4.5) − (FID_BF16,selected − FID_BF16,4.5)
```

负值表示原生配置相对自身恒定调度的 FID 改善更大。报告也保留两个精度内的 FID 差、每个调度的精度差、四组绝对 FID 和配对的十组删除敏感性。近似 t(9) 区间反映提示词删除波动，两个搜索会话共享提示词和种子。

两个管线均使用原有的两分支 CFG，仍由原始 SanaPipeline 在 FP32 中执行减、乘、加，再调用未改动的 DPM 求解器。两种精度的恒定与非恒定调度经过相同的 Python 标量分派。观测每张图的 20 次真实去噪器调用和乘法系数，质量记录绑定解码像素。专用计时前卸载质量观察器，保留实际部署的调度分派；每臂交错预热 3 次、同步计时 10 次。CPU 测试在已安装的完整 20 步 SanaPipeline 循环和生产 scheduler 配置下核对了恒定标量逐步结果的逐位一致性，并比较了三种执行的张量算子序列。实际 GPU FID 和延迟由完成后的确认凭据给出。

## 执行顺序

从仓库根目录执行。GPU 搜索和确认阶段分别使用新进程。前置条件为 `results/sana/public_velocity_fid_v1/search-a/completion.json` 和 `search-b/completion.json` 均已生成。可中断后重试，完整行按图片与运行摘要复用，每行采用同一生成会话的全部配对臂。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
driver=scripts/fid_research/sana_cfg_image_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" select
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

`selection.json` 绑定搜索来源、两次原始得分、均值和两个赢家的时间表。`confirmation.json` 保存四个绝对 FID、五个配对差异、十次删除和延迟。`completion.json` 绑定完整确认和计时文件。参考 JPEG 放在可从固定源档再生的 `references/` 中。
