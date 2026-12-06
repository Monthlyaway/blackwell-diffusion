# 后续 K/V 保护范围控制：独立实现准备

2026-12-06。新增 [安装接口](../src/blackwell_quant/research/scope_control.py) 和 [生成/测速入口](../scripts/generate_scope_control.py)，落实[论文范围对齐记录](BASELINE_SCOPE_PAPER_ALIGNMENT.md)。当前 PixArt 冻结评测仍运行；本次没有启动新 GPU 实验、选新 split 或改动冻结代码。

两种 scope 使用同一个 source run 的实际量化状态：`all` 沿用完整目标集合，`text_kv_bf16` 只把 cross-attention 的 `attn2.to_k/to_v` 恢复为原始 BF16 模块。其他层仍通过原 `replace_layers` 安装相同的 smoothing、低秩、码和 scale，没有重新校准。为复用已有安装器，初始化时先安装完整状态再恢复保存的原模块；这部分发生在推理计时和峰值显存重置之前。

| 模型 | 全部目标 | 保护 K/V | 其余原生量化层 | 被保留 BF16 模块参数字节 |
| --- | ---: | ---: | ---: | ---: |
| PixArt | 280 | 56 | 224 | 148,764,672 |
| SANA | 200 | 40 | 160 | 401,587,200 |

最后一列是受保护模块的参数量，不是新增显存；量化权重/低秩/scale 被释放后的净变化须实测。该控制只对齐 K/V 保护范围，不声称已完整复现论文的其余校准或质量协议。

CPU 已用本地真实模型架构配置建立 meta 模型，检查两种 scope 下全部目标的安装/恢复对象身份和 metadata；四种组合均通过，CUDA 未初始化。[机器记录](../results/research_preparation/scope_control_structure.json)明确区分结构验证和真实前向，未加载权重或提供图像结果。CLI 导入另行检查；真实 native 安装、前向、输出与速度仍待阶段0结束后验证。

后续使用 `scripts/generate_scope_control.py`，指定原自定义 native `--source-run`、新一轮 `--manifest`、`--scope all` 或 `--scope text_kv_bf16`、新 `--output`。编码仍复用原 `run_experiments.py encode`；PixArt 保留已记录的 encoder override。BF16 对照仍由原生成入口在相同新 manifest 上产生。生成后可用已有 `score_runs.py` 评分。

每次输出保存 scope、源配置哈希、相同 state fingerprint、原 runtime 和新增安装接口/生成器哈希、prompt/seed manifest，以及包含 BF16 保护层的完整执行 metadata。源状态/encoder/runtime/package 变化会拒绝复用；同输出目录的不同配置也会拒绝覆盖。

测速在此新入口加 `--benchmark`，使用另一个输出目录：3 次 warmup、10 次单图测量、实际峰值 allocated/reserved 显存。不要用原 `benchmark_frozen_runs.py` 直接测 scoped run；旧脚本不了解这个 scope，不能据其重建正确的保护范围。生成计时仍记录 PNG 保存之外的 pipeline 时间。

阶段0全部完成后再确定新 manifest 与主要指标，依次验证两个 scope 的实际安装，然后生成/评分并判断 K/V 保护的质量和成本影响。此代码准备不构成新方法贡献，也不预断保护一定有效。
