# 下一轮非对称补偿：CPU 数值准备

2026-12-06。当前13组冻结GPU评测继续由唯一服务执行；本文和 `scripts/oracles/` 仅使用随机小矩阵，在屏蔽CUDA、单CPU线程的进程中核验后续实现条件。没有读取模型权重/校准activation、创建新数据split、改动现有runtime/scorer或运行下一轮模型实验。方法取舍仍等待完整阶段0结果。

论文与源码依据为 [GPTAQ](GPTAQ_SOURCE_REVIEW.md)、[Qronos](QRONOS_SOURCE_REVIEW.md)。这里只解决“移植的算法到底算了什么”，不提供新颖性、图像质量或硬件速度证据。

## 1. 明确固定低秩分支后的目标

以行表示样本：A为reference层输入，Z为student层量化前输入，B为student实际量化输入，W为reference权重，L为固定低秩矩阵，R=W−L。假设相同bias和精确线性算术，完整输出重构等价于：

`T = A @ W.T − Z @ L.T`

`min_Q sum_n w_n ||B_n @ Q.T − T_n||² / sum_n w_n + λ ||Q−R||²`

只有 `Z=A` 或低秩输出差恰好为零时，T才简化为当前I2所用的 `A @ R.T`。固定L并不意味着固定它的输出。在实际BF16低秩两次矩阵乘法中，更一般、可直接核验的接口是 **teacher实际输出减student实际低秩输出和固定student bias**；不能默认把两次乘法先合并成L完全等价。teacher输出如果已经不含bias，就相应使用两路bias之差，避免重复扣除。

[target_contract.py](../scripts/oracles/target_contract.py) 用37行、32输入、3输出、rank2的合成例子检查完整输出误差与正确残差误差的逐元素等价，并用输入漂移反例证明旧目标不能无条件沿用。另以相同BF16输入/因子比较实际两次乘法与float64合并计算，展示即使因子固定也需保留实际数值约定。随机例子的差值只是验证用反例，不代表真实模型误差大小。

## 2. 已通过的离散码与样本权重检查

[机器结果](../results/oracles/target_contract.json)保存种子、源代码哈希和13项检查：

- 一般T目标的Gram更新与独立逐候选完整目标枚举得到相同代码，单遍目标不增加；全零scale block保持零。
- 显式整数行权重与重复同一行的multiset得到相同结果；因此后续控制要匹配实际带重复权重的训练行，不能只匹配“总token数”。
- 通道访问重排携带原物理通道的scale，并还原到原位置后保留目标与合法网格；不能按访问顺序重新分block。
- 回到旧局部输入目标后，**未修改的** `optimize_residual_codes` 与独立float64枚举结果一致。该检查不把旧函数宣称为已支持一般T接口。
- 结果通过现有compact/expand artifact精确float32往返；常量目标保留原始合法码；CUDA未初始化。

运行：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/oracles/target_contract.py
```

这不是CUDA内核等价性检查。后续真实校准适配仍要在相同实际smoothing/down/up/scales、实际activation约定与保护范围上核对导出和native执行。

## 3. 已完成并由主代理复跑的相邻算法核验

两个独立子代理已分别交付代码、实际结果和说明；主代理读完报告与关键代码并在CPU复跑。

| 入口 | 实际核验 | 对下一轮的要求 |
| --- | --- | --- |
| [Qronos oracle](QRONOS_CPU_ORACLE.md) / [脚本](../scripts/oracles/qronos_oracle.py) / [JSON](../results/oracles/qronos_cpu.json) | 9组正常/正则化案例的完整轨迹与独立逐候选枚举、augmented least squares一致，最大轨迹差5.66e−15；病态未正则案例差7.44e−6，保留为未达到容差的诊断。主代理另将Schur、fresh tail和单步增量误差加入显式断言并重新运行通过。 | 分别标记论文无正则、公开源码首坐标无正则/尾部ridge、统一ridge扩展。记录绝对λ；不能把三者混为同一目标。 |
| [GPTAQ oracle](GPTAQ_NUMERICAL_ORACLE.md) / [脚本](../scripts/research_oracles/gptaq_oracle.py) / [JSON](../results/research_oracles/gptaq_oracle.json) | 224组pre-update缓存的lazy实现均与逐列式一致；两种lazy语义各自也与独立后缀线性方程参考一致。官方updated-W1相对逐列式，在alpha=.25的112例中76例改变码，在alpha=1时94例改变码。主代理复跑数值payload哈希完全相同。 | 官方缓存移植与pre-update缓存移植必须分别命名；固定并报告blocksize、alpha、dead-fill及实际物理grid映射。不能静默替换算法，也不能用合成差异声称真实生成更好。 |

Qronos的贪心解有明确全局离散最优差距反例；量化连续尾部后完整目标可以增加。因此不要求它满足I2“从全合法初值出发，每个离散坐标不增加目标”的验收条件。GPTAQ官方语义的合成MSE有升有降；这些计数描述预设数学案例，不是模型胜率或新算法质量结论。

这三套脚本的范围也不相同：target检查覆盖了现有artifact的E4M3/block16打包往返；Qronos使用小维度逐坐标非均匀网格；GPTAQ使用32维、物理block16固定网格但没有实际E4M3转换/打包。GPTAQ为隔离缓存递推，等距投影选最低distinct-code index；Qronos使用E2M1偶数编码规则。后续共同比较必须通过同一个实际NVFP4投影适配器处理舍入与零scale，不能把这三个CPU入口直接当成已经统一的native算法库。各自独立参考已使用各自明确的tie规则。

另有两条数值前提得到实测反例：固定BF16写回可能改变边界附近的码点；dead通道对角固定填1会破坏H/C同比缩放不变性。后续应先选择并记录这些语义，再实际验证精度影响，不靠移植弱点制造控制劣势。

所有数值准备通过后，也不能直接宣布模型控制已完成。阶段0结束后，仍须先匹配论文保护范围，再在同数据、部署、选择预算下校准与独立生成，按[目标延续记录](GOAL_CONTINUATION.md)继续研究。
