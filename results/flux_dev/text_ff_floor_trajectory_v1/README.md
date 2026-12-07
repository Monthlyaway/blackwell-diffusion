# FLUX.1-dev 文本前馈层平滑下限的 50 步轨迹诊断

本实验使用首步 CPU 诊断中的同四个 MJHQ 提示词和种子，定位原生模型第 2 个双流块（索引 1）的文本前馈层 `transformer_blocks.1.ff_context`。干预对象是该层第 2 个线性投影的活动 `smooth_factor`。在原向量小于 1e−4 的 492 个位置分别试用 2⁻¹³ 与 2⁻⁷ 的下限，原始平滑向量备份、其他参数和原生 NVFP4 内核均受指纹校验。

**随生成轨迹变化的误差。** 每个提示词先执行一次官方单位配置，再按已登记的轮换顺序新生成弱下限、强下限和独立单位重复的图像。每次均使用官方 dev 的 1024 × 1024、50 步、引导 3.5、原始缓存文本嵌入和种子。记录第 2 个块的文本前馈层每次调用时的输入与输出，核对实际调度时间、BF16 模型时间、初始噪声以及逐步调用顺序。单位重复给出相同设置下的波动参照。输入误差会包含先前去噪步骤和其他层已经传播的差异。

**固定输入的局部误差。** 对官方基线保存的每一步输入，分别调用同一已安装的原生完整前馈层（官方、弱、强）与原始 dev BF16 教师的两层线性变换（包括偏置和 tanh 近似 GELU）。教师只加载这两张权重矩阵及相应偏置。逐步统计各原生输出到固定输入教师输出的平方误差，并核对重新执行的官方前馈输出与轨迹中实际捕获的输出。这里的教师输出以原生轨迹输入为条件，不能替代完整 BF16 模型轨迹。

统计涵盖每步全部 512 个文本 token 和 3,072 个输出通道。CPU 使用 FP64 对 BF16 观测值计算 SSE，按每个提示词、每步及早期（1–17）、中期（18–34）、晚期（35–50）和全程汇总。所有 16 张新 PNG 使用 CPU Clean Inception 抽取 2,048 维特征。在每个提示词上分别比较候选与独立重复相对基线的特征 L2 距离，并报告各臂的描述性轨迹 SSE 与终点距离秩相关。四个提示词和一个层的结果不足以判断总体生成分布的 FID 变化。部署选择由独立的普通 FID128 搜索及 FID256 确认决定。

`prepare` 与 `bind` 核对并登记协议、真实平滑下限的 packed 权重、输入、BF16 教师分片、原生内核与实现。`run` 需要独占 RTX 5090 并使用同一原生模型。`verify` 在 CPU 上核对收据，重算所有逐元素误差和汇总，并从原 PNG 再次抽取终点特征。

```sh
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_trajectory.py run
CUDA_VISIBLE_DEVICES='' PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_trajectory.py verify
```

每提示词的四组普通轨迹保留无损 BF16 输入与输出，每臂约 315 MB；固定输入的四组逐步输出合计约 629 MB。四个提示词约需 7.55 GB（十进制）张量空间。原始张量支持逐元素 CPU 核验。按提示词和物理臂保存原子操作收据，中断后从最近完成的操作继续。`rows/<filename>/summary.json` 提供逐步数据，`results.json` 汇总本组提示词，`completion.json` 最后写入。成本包含 16 次新普通生成、800 个原生去噪步骤、600 次固定输入的原生前馈与 200 次 BF16 教师前馈，实际完成次数、含 I/O 的分项耗时和中断尝试随完成记录保存。带观察钩子和落盘的耗时仅用于本实验成本。
