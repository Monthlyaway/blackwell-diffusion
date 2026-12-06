# 下一轮固定 NVFP4 网格公共接口

2026-12-06。新增 [fixed_grid.py](../src/blackwell_quant/research/fixed_grid.py)，供下一轮 I2、GPTAQ、Qronos 使用同一套保存的物理网格。当前冻结推理、校准、评分代码均未接入或修改；没有运行新一轮求解器、模型或数据 split。

## 接口与数值约定

`FixedNVFP4Grid.from_state(state)` 接受现有 expanded 或 compact 校准 state；读取 `scales` 和 `global_scale`，不重算任何 scale。支持当前自定义路径的 **E4M3 `[out,in/16]` block scales + 单个 FP32 tensor-global scale**，不把官方 per-output-channel global scale 偷换成 scalar。

```python
from blackwell_quant.research.fixed_grid import FixedNVFP4Grid

grid = FixedNVFP4Grid.from_state(parent_state)
q = grid.project(weight)                       # 原物理顺序 [out,in]
qj = grid.project(work[:, j], int(order[j]))    # 逐列求解器：传原物理列号
qb = grid.project(work[:, first:last], order[first:last])
candidates = grid.candidates(int(order[j]))    # [out,15]，供 I2 枚举
```

`project`、`candidates` 和 `scales_for` 支持 `output_rows=slice(...)`，供输出分块。每列始终使用 `physical_column // 16` 的保存 scale；访问排序不会重新划分 block。若 parent state 本身已经保存模型通道 permutation，这里的“物理列号”指其保存 residual 的列号，不能再次应用该模型 permutation。

所有投影统一使用 FP32 归一化、已有 `quantizer.round_e2m1` 的 nearest/even 规则，再以 FP32 `code × (E4M3_scale × global_scale)` 返回。不会把解码值先写回 BF16。零 scale 的候选及投影恒为零；非零 scale 下保留负零符号，使合法保存码重新打包后也能保持 nibble 字节。I2 的完整目标完全持平时应保留 incumbent，这是优化器规则；不能把它误写为 nearest/even 投影规则。

此模块不另造编码或打包格式。导出继续使用现有 `compact_state` / `expand_state`；legacy artifact 中 `scale_floor=1e-30` 是解码兼容字段，不是实际硬件 scale，不会把零物理 block 人为变为非零。

## 一次真实模型层的 CPU 核验

脚本：[check_fixed_grid.py](../scripts/research_oracles/check_fixed_grid.py)。机器结果：[native_fixed_grid.json](../results/research_oracles/native_fixed_grid.json)，包含源状态与相关代码 SHA256。

读取实际 PixArt `svd_iter_r32/transformer_blocks.0.attn1.to_q.pt`：`1152 × 1152`，共 **1,327,104 个权重、82,944 个 E4M3 scale block**，global scale `8.372698357561603e-05`。该层没有零 scale block。结果：

- 保存 residual 重投影改变 **0** 个值；compact → expand 精确往返，重新打包的 nibble 字节与原保存状态完全相同。
- 整层随机访问顺序还原后精确一致；跨 block 的列选择、输出行分块、单列接口均保持原物理 grid；候选表包含对应保存值。
- 仅额外检查七个 E2M1 中点的正负两侧和正负饱和，共 16 个值；nearest/even 结果符合预期。单个零 scale block 对这些输入投影均为零。
- 对该层逐项复现现有 exporter 的 BF16 写回、依次除 global/subscale 和原 `fp_quantize`，解码码值改变 **0** 个。这是 CPU exporter 算术检查，不是实际 CUDA pack/GEMM 验收。

运行命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/research_oracles/check_fixed_grid.py
```

结果记录 PyTorch compute/inter-op 各 1 线程，`cuda_initialized=false`。未读取或优化校准 activation，未重新运行三套算法 oracle。

## 必须保留的导出边界

现有 vendor `deepcompressor.backend.utils.fp_quantize` 用 codebook 顺序的 `argmin`，**并非一般输入的 nearest/even encoder**：例如 `0.75` 在公共投影中到 `1.0`，vendor 到 `0.5`；`1.75`、`3.5` 及对应负值也有不同。本次 16 个样例中共 6 个值不同。公共接口先投影到合法码，再走保存/导出路径；不能把任意连续解直接交给 vendor 并声称共享了相同舍入。当前真实层已保存合法值通过了上述 CPU 导出检查。

GPU 队列结束后，下一阶段仍需把三种求解器接入相同 parent 的 smoothing、低秩分支、scales 和保护范围，核对实际 CUDA 导出码/输出，以及零 scale block 在导出和 native 执行中的行为。真实 teacher/student activation 目标也仍按 [ASYMMETRIC_ORACLE_PREPARATION.md](ASYMMETRIC_ORACLE_PREPARATION.md) 的约定处理。本交付只完成公共投影接口与一次真实状态 CPU 验证，不代表阶段1或 native 控制实验已经完成。
