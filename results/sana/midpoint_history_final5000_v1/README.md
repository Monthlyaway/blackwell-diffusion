# SANA 中点阻尼的条件 FID5000 终评

这项终评为发布版 Nunchaku NVFP4 SANA-1.6B 保留一个候选名额。登记时两轮中点阻尼图像搜索均尚未启动。每张图使用 1024×1024、20 次去噪器调用、CFG 4.5 和 batch 1。发行版有 160/200 个原生 NVFP4 逻辑投影，原始调度与中点阻尼共用同一个驻留去噪器。[开发实验](../midpoint_history_image_fid_v1/README.md) · [固定终评协议](protocol.json)

## 晋级条件

候选由两轮 400 提示图像 FID 的算术平均决定。每轮使用相同的提示词和种子，分别在独立进程中交错运行 stock、FD 系数和 MSE 系数。精确平局依次优先 stock、FD、MSE。以下三项同时满足时进入终评。

1. 全局赢家为 FD 或 MSE 系数组。
2. 赢家在独立 400 条提示上的原生 FID400 低于 stock。
3. 同场计时的赢家与 stock 单图中位延迟比不超过 1.05。

开发阶段还会记录最佳非 stock 调度与浮点精度的交互作用。全局赢家为 stock 时，门控直接封存零张新终评图与零次计时。这个决定文件会绑定开发选择、两次搜索和独立确认的校验和。[开发注册](../midpoint_history_image_fid_v1/protocol.json) · [门控与生成代码](../../../scripts/fid_research/sana_midpoint_final5000.py)

## 图像和计时来源

晋级后，唯一的原生候选从头生成 5,000 张完整轨迹图。stock 的 5,000 张图与真实参考特征取自已核验的公开检查点终评。两个会话共用完全相同的有序提示、种子、缓存嵌入、分辨率、求解器网格和参考 JPEG。驱动复核原版 wheel、VAE、发布权重、协议和特征收据，在生成阶段核对每张图的 20 步实际调用与像素指纹。质量阶段的两个生成会话独立，差值包含进程间生成波动。[5000 条统一提示与种子](../../fid_protocol/final5000.json) · [stock 来源协议](../public_bias_final5000_v1/protocol.json)

两臂使用相同的 2,048 维 CleanFID 特征。结果包含标准经验 FID 及均值和协方差距离分项。主要差值是赢家减 stock。从每个类别同步删除 50 个相同提示、生成图和参考图，得到十组配对删除值，使用删除组标准误与 t(9) 计算近似 95% 区间。[特征空间复算](../../../scripts/fid_research/pixart_kv_final5000.py)

单图延迟来自新的一次双臂交错计时。使用终评前 13 个提示，两臂各预热 3 次、同步计时 10 次。计时区间包含缓存文本嵌入加载与传输、去噪、VAE 和 PIL 转换。两种调度都移除质量阶段的观察钩子，模型加载、调度器切换与 PNG 保存位于计时区间之外。[部署与计时观察策略](../../../scripts/fid_research/sana_midpoint_image_deploy.py)

## 运行与回执

从仓库根目录运行。CPU 登记时只检查已有协议、代码和输入清单。初始登记后补充了终评启动时对实际安装的模型、VAE、编码器、wheel 和生成路径的再次复核。两份登记的晋级与评测口径相同，均在第一张中点图像搜索前完成。[初始登记](initial_protocol.json) · [当前登记](protocol.json)

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
driver=scripts/fid_research/sana_midpoint_final5000.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest test_sana_midpoint_final5000
```

开发目录发布 `verified.sha256` 后运行 `gate`。未晋级会同时产生 `decision.json` 和状态为 `closed` 的 `completion.json`。晋级后等到 stock 终评的 `verified.sha256`，再运行 `run`。一行图像的收据写入磁盘后即可断点恢复。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
# 已晋级且 stock FID5000 已验证时
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" run
# 已测量或已关闭时
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

晋级时 `confirmation.json` 记录两臂 FID5000、十项删除比较、原始 stock 来源和同场延迟。`ordinary/features/` 保存新候选与参考库，`latency.json` 保存计时顺序及原始秒数。CPU 核验成功后产生 `verified.sha256`。
