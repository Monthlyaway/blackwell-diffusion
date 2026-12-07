# 研究审查续接

完整审查与可执行迭代方向见 [notes/audit_current.md](../notes/audit_current.md)。

主要证据：
- `results/audit_layer_snapshot.json`：280层I1/I2与强基线，加32图配对bootstrap。
- `results/audit_ridge_probe.json`：4个真实PixArt层，CPU实际比较full/block16/block64、正则强度、补偿幅度、三种训练数据覆盖；连续解与完整NVFP4再量化均有独立激活分数。
- 可复算脚本：`scripts/analyze_layer_results.py` 与 `scripts/probe_ridge_generalization.py`。

最值得立即推进：I1 combined只作用于FF输出/self-attention输出；I2只作用于早期层和文本K/V，混合跨调用与完整帧训练来源，使用更强ridge或较小blend。中间attention输出的默认I2在连续解阶段已出现严重过拟合；不应把失败全部归因于再量化。所有这些都是探索候选，须在真实生成质量与原生成本上确认。
