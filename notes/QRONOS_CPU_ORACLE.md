# Qronos 独立 CPU 小矩阵 oracle

2026-12-06。新增 [独立脚本](../scripts/oracles/qronos_oracle.py) 与 [实际运行结果](../results/oracles/qronos_cpu.json)。**9 组要求一致的完整轨迹检查均通过；病态未正则案例作为单独诊断，确实没有达到相同数值容差。** 这验证了明确条件下的数学实现，不是模型质量、原生 NVFP4 编码或 Brevitas 逐位复现。

脚本仅导入 NumPy、CPU Torch 和标准库；没有导入本项目 runtime/calibration 或作者项目。没有模型、捕获 activation、图像、GPU 操作；没有修改冻结计划、队列和共享研究文档。运行前及入口中均设置 `CUDA_VISIBLE_DEVICES=''`、OMP/OpenBLAS/MKL 等线程数为 1；Torch intra-op/inter-op 均为 1。

## 依据、版本和三种语义

实际视觉核对正式 ICLR 2026 PDF 的第 **4、5、14 页**：Eq.(3)–(16)、Theorem 3.1、Lemma 3.2、Algorithm 1；复用已存在的页面 PNG，没有重新生成文件。PDF SHA-256 是 `79739395af62da0016c50da0a88711063ffbefabf8ebe76f177690bd5e090f7b`。同时核对固定源码 commit `fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa` 的 `qronos.py:176–275`，源码 SHA-256 为 `bcc76fc831d90f107aeb4f09d5b2bbda798c945d0a99f72d167a30777c7ed76b`。脚本自身哈希、Python/NumPy/Torch 版本与环境记录在 JSON `provenance/environment`。

本文统一使用行样本约定：`B∈R^(n×d)` 是部署侧输入，`T∈R^(n×o)` 是给定目标，参考权重 `W∈R^(d×o)`。标准 Qronos 对应 `T=A W`；一般残差目标允许直接给出 `T`。矩阵使用 float64，目标是**未除 token 数的 SSE**：

`Jλ(V)=||B V−T||²_F + λ||V−W||²_F`。

| 版本 | 首坐标 λ₁ | 尾部 λ₂ | 解释 |
| --- | --- | --- | --- |
| 论文未正则公式 | 0 | 0 | Eq.(3)–(16) 与 Algorithm 1；Cholesky 路径要求可逆 |
| 固定源码核心的干净 float64 参考 | 0 | 正数 | 首坐标未阻尼，尾部向原权重正则；保留该语义差别 |
| 统一 ridge 扩展 | 同一正数 | 同一正数 | 明确标为数学扩展，不冒称论文原公式 |

`λ₁/λ₂` 是此 oracle 为区分首坐标与尾部所用的记号，不声称论文用它们定义两套正则。本次所有案例的初始连续权重均等于参考 `W`；不涵盖 MagR 等造成 mutable weights 与 `weight_orig` 不同的情况。

固定源码用 `percdamp × 30 次随机 power iteration 的谱估计`，本地 I2 用 `ridge × 平均对角`。本次主数值检查显式记录**最终绝对 λ**，谱测试用精确 `eigvalsh`，另行记录 power iteration 的误差，避免把超参数同名/同值当成相同正则。脚本没有复刻作者 float32 因子计算、block 调度、`c` 覆盖值以及所有 BF16 中间算术；已有细节审查见 [源码审阅](QRONOS_SOURCE_REVIEW.md)。

## 独立验收路径

[direct_greedy](../scripts/oracles/qronos_oracle.py:85)每次枚举当前坐标的 15 个候选，对完整残差直接计算损失，再使用 `np.linalg.lstsq` 在原设计矩阵上求剩余连续尾部。正则使用 augmented design `[B_f; sqrt(λ₂) I]` 与 target `[T−B_p Q_p; sqrt(λ₂) W_f]`；不通过逆矩阵/normal equations 实现此 oracle。

[qronos_fast](../scripts/oracles/qronos_oracle.py:113)独立形成 `H=BᵀB`、`C=BᵀT`、`K=H+λ₂I`。第一坐标使用

`v₀*=(C₀−H₀,f W_f+λ₁W₀)/(H₀₀+λ₁)`，随后投影至固定网格。

尾部用完整 `K⁻¹` 的 Schur 删除式求 `(H_ff+λ₂I)⁻¹`，再计算

`V_f=(H_ff+λ₂I)⁻¹(C_f−H_f,p Q_p+λ₂W_f)`。

从第二坐标开始，对当前连续值最近投影，再用尾部 inverse Gram 的上三角 Cholesky 因子传播误差。每一步同时核对：

- 完整 mixed state（已量化前缀＋连续尾部）是否与独立枚举/lstsq 路径一致；容差 `rtol=2e−8, atol=2e−9`。
- Schur inverse 是否与直接 `solve(K_ff,I)` 一致；尾部状态是否与 fresh augmented least squares 一致。
- 一步 diffusion 的增量是否与直接最小二乘 `minΔ ||B_f Δ−B_t(v_t−q_t)||²+λ₂||Δ||²` 一致。
- 每个最终权重是否属于相应坐标的固定合法集合。

这些检查只对明确要求一致的 9 组做断言；病态未正则一组单列 diagnostics。每一条 `initial / after_round / after_tail` 都存了完整状态、data SSE、reference ridge、总目标。首坐标使用 λ₁ 选择，但 trace 统一记录 λ₂ 目标，避免跨步骤偷偷更换报告分母。

非均匀网格是 `scale_(coordinate,output) × {−6,−4,−3,−2,−1.5,−1,−.5,0,.5,1,1.5,2,3,4,6}`，给定 scale 为 2 的幂，不参与优化。精确中点按 E2M1 幅值编码的偶数 index 处理。维度刻意小于真实 block16；**没有模拟 E4M3 scale 元数据、outer scale、打包、padding 或 native kernel**。

## 实际数值结果

命令于本工作区实际运行，最终版本退出码 0：

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/oracles/qronos_oracle.py
```

随机种子 `20261206`；Python `3.11.15`、NumPy `2.2.6`、Torch `2.7.0+cu128`（仅 CPU 调用）。主案例为 24×5 输入、2 输出；结果含全部小矩阵和轨迹。

| 案例 | 最大完整轨迹绝对误差 | 实际结论 |
| --- | ---: | --- |
| 未正则论文版 | 1.61e−15 | 枚举/lstsq 与高效递推一致 |
| 源码首零/尾正则的 float64 版 | 1.33e−15 | 在所定义语义下相同 |
| 统一 ridge 扩展 | 1.33e−15 | 在该正则目标下相同 |
| 相关输入，`cond(B)≈25.66` | 5.66e−15 | 未正则仍一致 |
| 病态输入，`cond(H)≈9.55e10`，未正则 | **7.44e−6** | 超过轨迹容差；如实保留，不计入通过组 |
| 同病态输入，`λ=.01 λmax(H)` | 2.66e−15 | `cond(K)≈101`，恢复一致 |
| 重复列导致秩亏，同谱正则 | 1.67e−15 | 正则后相同 |
| 任意给定 target | 3.47e−16 | 不要求 target 必须写作某个 `A W` |
| 按 H 对角重排、scale 同步按物理坐标重排 | 1.33e−15 | 同一指定顺序下两求解器一致；不声称不同顺序输出相同 |
| 含 upstream/低秩的完整残差 target | 4.44e−15 | 一般 target 的递推仍成立 |

秩亏未正则版本另做实测：direct `lstsq` 路径有解；依赖可逆 Gram 的 fast 路径按声明拒绝，没有偷偷加 jitter 或用伪逆假称通过。它不证明任意 rank-deficient 情况都不可量化，也不证明论文伪逆版本与某个任意 inverse 补丁等价。

`A=B` 退化检查分别使用 λ=0 和正 λ：Qronos 首坐标/尾部流程与独立 GPTQ 递推**全部最终码完全一致**。该结论只在相同固定网格、顺序、参考和 λ 下成立，不外推不同默认 damping 或不同 dtype 的程序。

## 需要保留的反例和边界

**首坐标的正则差别能改变结果。** 一维 `B=1,T=1.1,W=.2,scale=.25,λ₂=10`：源码式 `λ₁=0` 输出 `1.0`；统一 `λ₁=10` 输出 `.25`。这是两个不同算法的实际输出，不能把它们混成同一 ridge 版本。本例使用干净 float64，不是 BF16 程序输出。

**不是逐步全局单调优化。** 论文未正则案例中 5 次量化步骤的完整 SSE 都高于各自前一连续状态；随后尾部重拟合均降低/保持其对应目标。量化增加约束，当前连续值通常不在合法集合，所以“选了该坐标最好的离散值”不保证优于量化前的连续状态。含低秩目标的 synthetic 案例，统一 ridge 总目标甚至从初始连续状态的 `92.1788` 上升到最终合法矩阵的 `245.4303`。这不是与合法基线的质量比较，也不构成 Qronos 对实际模型的负面结论。

**贪心解不一定是全局离散最优。** 固定 seed 下预先限定 12 个小案例，每个穷举 `15³=3375` 个完整码组合。第一个正差距见 trial 1：Qronos SSE=`0.8279755958`，全局最小 SSE=`0.6361111115`，差=`0.1918644842`；对应码分别为 `[.125,−1,1]` 与 `[−.125,−1,1]`。JSON 保存所有 12 次诊断及该反例的完整输入。没有把“等于全局最优”设为算法验收要求。

**BF16 写回可以改变码点，但并非每个案例都会改变。** BF16 round-to-nearest-even 模拟器用 68 个数与实际 CPU Torch cast 核对，逐值一致。普通 5×2 案例加入 first-argument/tail BF16 写回后，最终码改变数为 **0**，但中间尾部已偏离 exact least squares。构造的明确中点邻近案例 `B=1,T=.7499,W=.5,scale=1` 则从 float64 的 `.5` 变为 BF16 `.75` 中间值投影后的 `1.0`，SSE 分别为 `.06245001` 与 `.06255001`。本模拟保留已定前缀的精确 grid 值，仍用 float64 moments，因此只隔离写回敏感性；不冒称官方所有 float32/BF16/subtraction/block 算术逐位重现。

**谱尺度不等于平均对角。** 当前主矩阵精确 `λmax(H)=46.9497286857`，平均对角 `27.5942425974`，比为 `1.7014320476`。固定另一个种子、30 次 power iteration 得 `46.9497055379`；这只是该矩阵的实际精度，不能声称随机谱估计在全部矩阵上精确。下一轮必须记录绝对 λ 与 SSE/mean-SSE 归一化。

## 一般 target 与低秩分支

干净推导只依赖 `BᵀT`，因此给定 target 的扩展成立，不要求构造某个可逆 `W` 来反求 `A`。这项检查没有把公式适配称为新方法。

若教师输入为 `A`，student 的量化前输入为 `Z`，固定低秩为 `L`、参考权重 `W=R+L`，则

`B Q + Z L − A W = B Q − (A W − Z L)`。

本次随机小矩阵实测两边最大差 `8.88e−16`。错误沿用 `A R` 时，target 的 Frobenius 差为 `4.8590`；令 `Z=A` 后恢复消去，误差 `1.78e−15`。这里的 `Z/B` 是合成矩阵，不是已采集的真实 diffusion student 轨迹。部署时仍需减去实际低秩分支输出，并验证 BF16 打包与真实 native 输入约定。

这份 oracle 可以作为下一轮实现的数学入口：保留论文版、源码语义版和统一 ridge 扩展的标签，先让新实现对齐本例中的固定输入、绝对 λ、顺序与格点，再进行真实层和生成实验。当前证据没有回答哪种求解器产生更好的图像，也没有改变正在执行的冻结研究结果。
