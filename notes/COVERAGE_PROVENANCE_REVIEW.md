# 校准覆盖来源独立 CPU 审阅

2026-12-06；对象为 commit `f37d76f` 的 `scripts/audit_calibration_coverage.py`、`results/calibration_coverage_provenance.json` 和 `notes/CALIBRATION_COVERAGE_FOLLOWUP.md`。

**结论：三个代表层的核心数值与保存索引、形状及源码一致，没有发现需要改写覆盖表的数值错误。** 全部 64 项布尔检查通过，每个已公布的行数、prompt/step/branch 计数和位置去重计数均独立匹配。可用于提出下一轮公平控制，但须保留调用分段、浮点 dtype 和统计独立性的限定，并补足下述实验控制条件。结构证据不支持质量因果判断。

本次没有导入或运行原审计脚本。使用已安装 `.venv/bin/python` / torch `2.7.0+cu128`，仅执行 CPU、小型整数/索引运算，设置 `CUDA_VISIBLE_DEVICES=''`、单 CPU 线程。通过 `map_location='cpu', weights_only=True, mmap=True` 打开三份 capture、三份 SVD 和两份 I2 状态，只访问 metadata、形状及保存索引；没有读取 activation、weight、smooth、低秩因子或量化权重的数值。没有重新计算 `.pt` 全文件哈希、损失、校准、生成或评分，没有接触 GPU 服务、模型、依赖安装、冻结配置或 Git 写操作。只生成本报告和[独立机器记录](../results/calibration_coverage_independent_review.json)。

**来源链与推导前提。** 三层 capture 内的 runtime SHA-256 均为 `ec6b8b00c3325eba395a942c2738b2f87589f62c02032eb50c9142c34c753f92`，与实际源码相同。capture manifest 的 metadata 与 `.pt` metadata 完全一致，生成 manifest 的八个 prompt 顺序也一致。PixArt/SANA capture manifest 哈希分别为 `5ad52bc78c03857f6f6c830937f00d64f4120183e6cfaf22bce2ad993c96ecfa` / `a19233e7489a8d83223ac9f231b14c58f5afd71f8242e2dd350a74344e16805d`，与被审记录相符。baseline 保存的训练/heldout 文件大小、mtime 均与当前文件相符；I2 的 source signatures 与 baseline 相同。I2 保存的脚本哈希也匹配当前 `refine_residual_codes.py`。baseline/export 哈希只在已存 provenance 之间交叉核对，未读取权重载荷重新哈希；stat 相同不能代替内容认证。

[ActivationCapture](../src/blackwell_quant/runtime.py:229) 将每次调用的扁平采样行按追加顺序保存；完整空间帧按调用顺序、再按 batch 分支拼接。三层都只记录一个输入 shape、160 次调用、20 steps 和 8 prompts，故每次采样 `ceil(2048/160)=13` 行，`x` 共 2080 行。这些支持全局 call、branch slot 与 token slot 的结构重建。

从 call `c` 到 `(prompt_slot, step_slot)=(c//20,c%20)` 仍然是**有条件推导**：要求 prompt-major 顺序，且每个 prompt 恰有 20 次该层调用，没有额外调用、重入或不同 prompt 的调用交错。当前[生成循环](../scripts/run_experiments.py:202)按 manifest 顺序调用 `generate_one`，capture 模式不跳过已生成样本；保存 manifest 与该路径相容。但 capture 记录没有 driver 的历史哈希、每 prompt 的独立 call 数或逐调用标签；总数 `160=8×20` 本身不能证明每段均为 20。[原 JSON 的 assumptions](../results/calibration_coverage_provenance.json:457)已正确保留这一前提，不应把它升级成历史逐调用追踪。step slot 不是 scheduler timestep/sigma；branch slot 只是 batch 轴位置，未核验 CFG 条件/无条件含义；text token slot 也未核验 padding/mask 或语义。未核对全网、FLUX 或其他配置。

**独立索引算式与实际数值。** 设输入为 `[B,T,D]`，每调用 13 行。对 `x` 的行 `j`，令 `c=j//13`、`k=j%13`，用精确有理数取整求 `p=floor((B*T-1)*k/12)`，再取 `(branch,token)=(p//T,p%T)`。对完整空间池中的行 `i`，取 `(call,branch,token)=(C[i//(B*T)],(i//T)%B,i%T)`，其中 `C` 是保存完整帧的全局调用列表。

PixArt Q 的预算为 `32768/(2×4096)=4` 个完整调用；SANA Q 为 `8192/(2×1024)=4`。两者均由 `round(i×159/3)` 得 `C=[0,53,106,159]`，映射为 `(0,0),(2,13),(5,6),(7,19)`，不是四个 prompt 的完整轨迹。`spatial_x` 分别为 `[8,4096,1152]` 和 `[8,1024,2240]`。PixArt text K 输入 `[2,300,1152]`，无 `spatial_x`，来源是 `[2080,1152]` 的 `x`。

| 层/状态 | 保存训练行 | 全局调用数／条件成立时的 prompt-step 数 | 不同 call/branch/token 位置 | 重复行 | branch 0 / 1 行数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PixArt Q / SVD | 2048 | 4 | 2048 | 0 | 1055 / 993 |
| PixArt Q / I2 mixed | 4096 | 160 | 4093 | 3 | 2160 / 1936 |
| PixArt text K / SVD | 2048 | 160 | 2048 | 0 | 1100 / 948 |
| PixArt text K / I2 mixed | 4096 | 160 | 2079 | 2017 | 2205 / 1891 |
| SANA Q / SVD | 2048 | 4 | 2048 | 0 | 1011 / 1037 |

[prepare_data](../scripts/calibrate_layers.py:143)优先选择真实空间池；三份 baseline 均是 `separate_activation_records`、seed 0、2048 training / 512 heldout。分别对全池大小 32768、2080、8192 执行独立 CPU `randperm(seed=0)` 并排序，所得训练索引与保存值完全一致；同一 generator 的下一次抽样也匹配保存 heldout 索引。PixArt Q 四个调用分别有 546/516/478/508 行，SANA Q 为 493/491/546/518 行。

[mixed_views](../scripts/refine_residual_codes.py:37)中的第一部分先用 baseline 索引取 2048 行，再保留全部；第二部分用 seed 103 从原始 `x` 的 2080 行中抽 2048 行。独立重放小型索引 generator 与两层保存索引逐项相同。拼接索引的偏移是**完整原始池大小**，PixArt Q 为 32768，text K 为 2080，不能用 2048。两层 I2 的前 2048 个索引均与 baseline 完全相同，后 2048 个索引减去正确偏移后均匹配追加采样。

- PixArt Q：`2048+2048-3=4093`。三处交集 `(call,branch,token)` 为 `(0,0,682)`、`(53,0,2047)`、`(106,0,3412)`；4090 个位置出现一次，3 个出现两次。原四个调用在 mixed 中分别有 559/529/491/521 行，合计 2100/4096；追加部分在每个调用抽到 11–13 行。因此“覆盖全部调用”不等于“按调用均匀加权”。
- text K：两部分本来就是同一 `x` 池，原始行索引交集为 2017，故并集 `2048+2048-2017=2079`；2017 个位置出现两次，62 个出现一次。唯一未被任一部分取到的原 `x` 索引为 590，即 `(call=45,branch=0,token=249)`。拼接空间中的 4096 个索引本身互异，不能据此声称有 4096 个不同来源位置。
- 三种 `linspace` 都因 13 为奇数而在每调用给 branch 0/1 分配 7/6 个候选行；这解释了跨调用部分的分支不平衡，不能把已覆盖两分支理解为等权。

**CPU/GPU `linspace` 边界核查。** [runtime:235](../src/blackwell_quant/runtime.py:235)在 `x.device` 上生成浮点 `linspace` 后 `.long()`，而[审计脚本:55](../scripts/audit_calibration_coverage.py:55)在 CPU 上使用默认 dtype。不同 backend、融合运算或 dtype 一般可能在整数边界附近给出不同截断索引；不能仅由 runtime 文本哈希声称任意 shape 下逐位相同。

当前三个终点为 8191、599、2047，分母均为 12，且各终点与 12 互质。因此 11 个内部有理采样点都不是整数，与最近整数的最小距离均为 `1/12≈0.0833333`。显式 CPU float32、正向乘法、反向单次舍入及两次舍入的模拟全部得到以下相同整数位置，端点也一致：

| shape 的 `B*T` | 整数位置 | 所测舍入表达式的最大绝对误差 |
| ---: | --- | ---: |
| 8192 | 0, 682, 1365, 2047, 2730, 3412, 4095, 4778, 5460, 6143, 6825, 7508, 8191 | 0.000325521 |
| 600 | 0, 49, 99, 149, 199, 249, 299, 349, 399, 449, 499, 549, 599 | 0.0000406901 |
| 2048 | 0, 170, 341, 511, 682, 852, 1023, 1194, 1364, 1535, 1705, 1876, 2047 | 0.0000813802 |

在普通 float32 运算假设下，当前 shape 不存在跨整数边界的问题，故不需修改上述位置数。记录的 torch 版本与当前环境一致，正常默认 dtype 为 float32；已读 runtime/driver 没有更改默认 dtype，但捕获 metadata 未显式保存当时的默认 dtype。本检查没有执行 CUDA，也不是已安装 CUDA kernel 的逐位验证；其他 shape、dtype 或版本仍需重新判断。

**需补入后续控制说明的条件（不是当前数值错误）。**

1. **冻结实际张量，而不只是配置名称、alpha 或 rank。** [FOLLOWUP:29](CALIBRATION_COVERAGE_FOLLOWUP.md:29)和[32](CALIBRATION_COVERAGE_FOLLOWUP.md:32)的固定锚点解释成立，但应明确固定实际 `smooth/down/up`、permutation、权重量化 scale 及基线产物。[calibrate_layers:375](../scripts/calibrate_layers.py:375)从当前训练行计算 `amax`，即便固定 alpha/beta 也可能改变 smooth；随后 `W=original_W*smooth`（[486](../scripts/calibrate_layers.py:486)）。三份保存配置都使用 `full39` smoothing search。I2 源码则复用已有张量并检查不变（[refine_residual_codes:204](../scripts/refine_residual_codes.py:204)）。建议写为“复用同一冻结张量产物”；若随新覆盖重选 smoothing 或低秩，应作为另外一个实验因素报告，不能再称 SVD 是不变锚点。本审阅没有读取张量数值验证其相等。
2. **相同覆盖必须包括重复权重、选择协议；单换算法不能隔离目标。** [FOLLOWUP:31](CALIBRATION_COVERAGE_FOLLOWUP.md:31)至[33](CALIBRATION_COVERAGE_FOLLOWUP.md:33)已有同训练/选择 token 和独立 prompt 验证的方向，建议明确逐行 multiplicity/权重、prompt/step/branch 分布、总行数与不同来源位置数，并记录优化和超参选择预算。两个 I2 状态均实际选择了更新（`baseline_fallback=false`），使用 512+2048 行选择视图、五个 ridge 候选、一次 sweep、两视图最差比率与 baseline 回退（[refine_residual_codes:170](../scripts/refine_residual_codes.py:170)）。两个视图共享 heldout prompts；text K 的保存 heldout 索引还交叠 498 个原始行，并集为 2062，不能当作两次独立验证。train/heldout manifest 的 prompt ID、文本与 seed 集合均不交叠，但已用于选择的 heldout 不是最终无偏测试。建议同一冻结训练行/权重和选择规则下，对同一优化实现仅切换未量化 X 重构与实际 Xq 补偿的目标定义；GPTQ 对 I2 的比较另外报告为算法比较，并保留未参与选择的 prompt 验证。只让 GPTQ/I2 看同一支持集仍不足以把差异归因于目标。
3. **让 CPU 重建的精度假设可见。** [audit:55](../scripts/audit_calibration_coverage.py:55)及[JSON assumptions:457](../results/calibration_coverage_provenance.json:457)没有写明 float32/跨 backend 限定。建议主代理给审计输出补入 dtype 前提、当前有理点距整数边界的核查结果，CPU 重建显式指定 dtype；在未来捕获格式中保存实际行索引/逐调用标签会比重建更强。这里不要求改变当前 runtime，也不需要为此打断 GPU 任务。

“位置”不同于独立样本或不同 activation 向量：相同 prompt 轨迹内相关，文本跨 step 及 padding 也可能数值重复；本次没有做数值/语义去重。局部覆盖差别只能指出混杂因素，不能证明其导致质量变化，也不使整套部署方案之间的结果比较自动无效。后续结论须区分覆盖、行预算、样本权重、优化目标和选择机会；固定实际 smoothing/低秩与量化状态时 SVD 可以复用为锚点，GPTQ/I2 才在对应覆盖上重新拟合。以上限定不改变原文“先做少量匹配控制、再判断目标增量”的方向。

全部逐项检查、索引摘要、浮点误差和补充条件见 `results/calibration_coverage_independent_review.json`。CLI 最后摘要单独放在该 JSON 的 `cli_final_message` 字段，不覆盖本报告正文。

## 主代理处理记录

独立审阅正常退出后，主代理已接收R1/R2/R3：补足实际冻结张量、重复权重与选择预算、同优化实现的目标消融；CPU重建显式指定float32，并记录有理数边界及原始dtype未保存的限制。再次运行的只是CPU索引审计，全部保存状态记录和覆盖计数与审阅前完全相同；冻结runtime未改。处理后的文件哈希见机器记录的`root_resolution`，上文审阅和行号仍对应原目标commit f37d76f，不冒充修改后又做了一次独立审阅。
