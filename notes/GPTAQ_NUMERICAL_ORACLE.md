**GPTAQ 固定 grid 数学 oracle：官方 lazy 缓存存在可复现的 blocksize 依赖**

2026-12-06。依据 [官方源码审查](GPTAQ_SOURCE_REVIEW.md)，新增独立 [NumPy oracle](/home/agiuser/ycy/blackwell-diffusion/scripts/research_oracles/gptaq_oracle.py)，完整结果、输入张量与反例存于 [gptaq_oracle.json](/home/agiuser/ycy/blackwell-diffusion/results/research_oracles/gptaq_oracle.json)。固定官方参考 commit 为 `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`。本轮仅写这三个新文件；没有修改 runtime、scorer、校准器或冻结配置。

结论：**保存每列更新前权重的 lazy 版本与逐列 GPTAQ 递推一致；官方 updated-W1 语义通常不一致，且结果依赖 blocksize。** 这已由独立的逐后缀线性方程参考核验，不只是两份 Cholesky 代码互比。官方语义的合成输出 MSE 有时更低、有时更高，因此本实验不能支持“修正缓存就一定改善真实模型”的结论。

**三个算法与独立参考。**

固定每个原始输出/输入坐标的 grid 为 `scale·outer·{0,±0.5,±1,±1.5,±2,±3,±4,±6}`，冻结 scale，不做 clipping 搜索。相等距离选最低 code index；act-order 相等对角值按原 index 稳定排序。输入采用行样本记号：`H=X_student.T@X_student/N`、`C=(X_ref-X_student).T@X_student/N`，先显式处理 dead channel，再加 damping；常规 `percdamp=.03`。`U=chol(H_damped^-1).T`，`P=alpha·triu(C@U.T,1)@U`。

| 名称 | 含义 |
| --- | --- |
| `sequential_cholesky` | 每列落到固定 grid 后，向全部后续列传播 GPTQ 舍入项及当前 **更新前** w 的 P 项。 |
| `official_updated_w1` | 按官方代码的缓存语义：block 内使用当前更新前 w；block 外使用逐列更新结束后的 W1 乘 P。W1 在实数算术下等于该 block 的 q。这里只移植缓存数学语义与固定-grid 投影，没有执行官方 PyTorch。 |
| `pre_update_cache` | 保存每列决策前的 w，block 外用此缓存乘 P；保留相同的 GPTQ Err 缓存。这个名称用于显式区分它与官方实现。 |
| 独立慢参考 | 在原始列索引中枚举 15 个候选，每步重新求解未处理 H 主子块的线性方程；没有构造 U 或 P。分别实现逐列与两种 lazy 语义。 |

独立参考的推导：当前列 j、后续原始列集合 S，令 `A=H_damped[S,S]`，则对后续权重的更新为

`(w_j-q_j)·H[j,S]·A^-1 + alpha·w_j·C[j,S]·A^-1`。

这与 Cholesky 逐列式中的 `-(w-q)·U[j,S]/U[j,j] + w·P[j,S]` 对应。慢 lazy 参考在 block 内应用该式，block 外分别使用保存的 w 或最终 q 作为 P 系数；所有坐标循环都保持原 scale 映射。这里验证的是高效 GPTAQ 递推，**不是全局 asymmetric 离散目标的最优解**。

**固定数值协议与通过的验证。**

使用预定 seeds 0–7，每个 fixture 为 64 行、32 输入、3 输出；相关高斯参考输入经预定线性漂移与均匀舍入构造 student 输入。这些 student 数值不是 native NVFP4 activation。权重 grid 的物理组为原始连续 16 列，scale 取精确可表示的简单二进制数，outer=0.75。枚举 alpha∈{0.25,1}、act-order 开/关、blocksize∈{1,2,3,4,8,16,32}，全部保留，无模型/真实数据选择，也没有按结果换 seed。

| 验证 | 结果 |
| --- | --- |
| 32 组逐列式 vs 独立慢参考 | 全部 Q 完全相同；决策前连续值最大差 `1.78e-15`。 |
| 224 组 `pre_update_cache` vs 逐列式 | 全部 Q 完全相同；决策前连续值最大差 `1.78e-15`。 |
| 两种 lazy 各 224 组 vs 各自独立慢参考 | 全部 Q 完全相同；各自最大连续差 `2.22e-15`。 |
| 112 组无 activation 误差控制 | X_ref=X_student，因此 C=P=0；所有 alpha、blocksize、lazy 语义、列顺序均等于独立求解的 GPTQ。 |
| 8 组统计全局缩放、另含 112 组 lazy 控制 | 无 dead channel 时同时缩放 H/C/damping，所有 Q 不变；P 最大差 `2.22e-16`，U 按 `1/sqrt(scale)` 缩放。 |
| act-order grid 正控制 | 原列 scale 随索引映射后逆置换，0 个坐标违反原 grid；与原索引慢参考一致。 |
| act-order grid 负控制 | 故意不随列重排 scale 后，seed 0 的 96 个权重中有 **42 个**不属于原物理 grid；保存具体 Q 与 order。 |
| dead / zero | 显式 dead-column 权重置零、C 对应列置零；逐列与 lazy 独立参考一致。全零 X_ref/X_student 返回有限全零 Q；零 scale 的原始 block 保持全零且合法。 |

**blocksize 反例。** 每个 alpha/blocksize 有 16 个预定案例（8 seeds×2 个列顺序）。以下是官方语义相对逐列式出现不同 Q 的案例数，以及单例最多改变的权重数；总权重数每例为 96。

| blocksize | alpha=0.25：案例数 / 最多权重数 | alpha=1：案例数 / 最多权重数 |
| --- | --- | --- |
| 1 | 13/16；8 | 16/16；21 |
| 2 | 13/16；12 | 16/16；21 |
| 3 | 13/16；8 | 16/16；24 |
| 4 | 14/16；12 | 16/16；24 |
| 8 | 13/16；11 | 16/16；19 |
| 16 | 10/16；9 | 14/16；10 |
| 32 | 0/16；0 | 0/16；0 |

blocksize=32 覆盖整层，没有跨 block 的 P 更新，因此官方语义与逐列式一致。blocksize=1 **不**自动恢复逐列式：此时所有未来列都位于 block 外，官方 P 系数使用 q，而逐列式使用决策前 w。这正是对二者等价性的直接反例。

JSON 保留每个 alpha 遇到的第一个反例的完整 X_ref/X_student/W/grid、处理后的 H/C/order、逐列与 lazy 的 Q 和决策前连续值，其他所有预定案例保留差异与指标。两个首例均为 seed 0、无 act-order、blocksize=1：

| alpha | 改变的权重数 | 逐列输出 MSE | 官方语义输出 MSE |
| --- | --- | --- | --- |
| 0.25 | 3 | 1.290441516 | 1.277902106 |
| 1 | 11 | 1.067356467 | 1.183356817 |

MSE 直接计算 `mean((X_student@Q.T-X_ref@W_original.T)^2)`，不是代码里的 GPTQ `Losses`，也没有把 damping 当作固定中心 ridge。全部 112 例/alpha 中，官方语义在 alpha=.25 时 29 例较低、47 例较高、36 例相等；alpha=1 时 43 例较低、51 例较高、18 例相等。这些频数只描述预定合成案例，不是显著性检验或真实模型胜率。

**dead channel 限定了归一化不变性的前提。**

无 dead channel 时 H/C 同乘 s、damping 同乘 s，两个 U 因子的 `s^-1/2` 与 C 的 s 抵消，P 不变；这不能推出额外 alpha=0.25。另设 seed 0 的 student 第 5 列全零、reference 保持原值，用 `percdamp=.15`。如果模仿官方将 dead 对角固定填 **1**，该常数不随统计缩放，随后平均对角 damping 不再齐次；act-order 还可能变化。

| 列顺序 | alpha | H/C 乘 0.01 后改变的 Q 数 | H/C 乘 100 后改变的 Q 数 |
| --- | --- | --- | --- |
| 原顺序 | .25 | 4 | 0 |
| 原顺序 | 1 | 5 | 0 |
| act-order | .25 | 11 | 1 |
| act-order | 1 | 13 | 0 |

原顺序下也有反例，因此不能把差异全归于排序。该 fixture 基准 damp=0.23071875；H/C 乘 .01 后，官方 unit-fill 给 damp=0.0069478125，而按 s 缩放 dead 填值的策略给正确同比的 0.0023071875。把填值也乘 s 后，8 组测试的 Q、排序及连续轨迹均恢复不变。这是两种显式策略的区别；它不代表必须修改冻结实验，亦不证明哪种策略在真实模型更好。JSON 在 order 不同时将决策前逐位置差标为不可比，避免比较不同原列。

**复现与后续使用边界。**

在仓库根目录执行：

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python scripts/research_oracles/gptaq_oracle.py
```

脚本在导入 NumPy 前固定所有相关线程环境为 1，并将自身 affinity 限制为一个允许的逻辑 CPU；实测 CPU affinity `[0]`，NumPy 2.2.6、Python 3.11.15，完整运行约 1.1 秒。JSON 记录脚本 SHA-256、环境与时间，以及排除执行环境/耗时后的数值 payload 哈希。独立重跑的数值 payload 完全相同，SHA-256 为 `c3b1249df04d4768de60c0dd99bcea97f1dd5e8caa85529fa651d23ecd70125e`。没有加载真实 activation、模型或数据，没有 import GPU 框架、第三方 GPTAQ 源码或项目 runtime。

主代理后续构造 matched fixed-grid 控制时，应分别命名官方缓存移植与 pre-update-cache 移植，固定并报告 blocksize、alpha、dead-fill/damping 和原物理 scale 映射。独立 oracle 可以作为移植正确性检查；本轮没有验证 float32/float16 数值行为、E4M3 实际转换、packed NVFP4、native kernel 或图像生成质量，也没有验证此前静态发现的 sibling 共享 H 副作用。实际研究方向仍须由冻结评估完成后的真实模型结果决定。
