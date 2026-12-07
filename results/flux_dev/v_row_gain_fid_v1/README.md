# FLUX.1-dev · 原生 NVFP4 的 V 行校正与图像 FID 选优

对同一组 128 个 MJHQ 提示词、种子和对应真实 JPEG，分别用官方权重与两组校正权重从头生成图像。选取三组中实测 Clean-FID 最小者，平局顺序为官方、正向、反向。正向权重由局部权重重建误差推出。训练选择依据是 128 张完整图像的 FID。若官方胜出，独立确认关闭并记录零生成成本。

校正文件只涉及 304 个原生融合投影中 76 个 QKV 投影的既有 rank32 BF16 上因子，在逻辑 V 输出行上使用正向或反向增益。校准收据逐张量约束原始及两个导出态的 packed 字节。每个物理状态固定使用完整的 50 步 FLUX.1-dev 调度、3.5 引导、512 个文本 token、1024 × 1024 分辨率、batch 1。图像生成时保留原 TF32 配置，Clean Inception 特征使用 TF32 关闭、batch 8。

训练与确认复用了此前研究的提示词组和种子，两组官方基线的历史成绩均已知。这次在每个实际比较中重新渲染官方与相应候选。单位配置的训练 FID 另与历史 170.150246 比较，便于判断重复波动。两种新候选的图像得分在协议锁定时均未知。

若训练选出非单位候选，在独立的 256 个配对提示词上重新生成候选和官方基线。延迟使用原训练组前 13 个计时提示词，在同一进程内交错进行每臂 3 次预热和 10 次同步单张测量。固定静态权重在开始计时前就位。记录 FID256、配对 ΔFID 和近似 95% 区间。两组图像与真实 JPEG 按固定 PCG64 排列同步删除八组，每组 32 个样本。该区间衡量本组样本的敏感性。确认 FID 严格降低且运行时间中位数不超过原值 1.05 倍，才记录可进入后续独立终评。

从仓库根目录可调用：

```sh
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_v_row_fid.py prepare
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_v_row_fid.py bind
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_v_row_fid.py run
CUDA_VISIBLE_DEVICES='' PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_v_row_fid.py verify
```

`prepare` 固化原始模型、编码器、真实图、样本、历史基线与优化协议。`bind` 在校准导出后核验实际权重并写入 `implementation.json`。`run` 使用同一原生推理管线先训练后确认，也可采用 `fit` 和 `confirm` 分段串行执行。`verify` 校验输入与输出字节并在 CPU 上从已抽取的特征重算 FID、选择、区间和门槛。每个臂、每个种子的生成收据可单独恢复。若计时被中断，下次重新完成一个整块，先前尝试仍计入成本。

`selection.json` 保存三臂实际 FID128、选中方向、历史单位重复差值及训练开销。`confirmation.json` 在非单位胜出后保存 FID256、配对差值、延迟中位数及确认开销。单次时间和种子保存在 `confirm256/latency.json`。`completion.json` 最后写入。各阶段成本区分已完成的图像生成、特征抽取、预热和计时，单列中断后实际计算量未知的尝试。阶段墙钟时间从首次执行收据到计算分数及统计量完成，包含 I/O 和重启等待。独立校准及加载模型的工作单独于此时间。
