# LoRaQ 所链接 TensorCast 仓库的静态源码核查

2026-12-06。对象是 LoRaQ `arXiv:2604.18117v1` 引用的 [ROCm/TensorCast](https://github.com/ROCm/tensorcast)，属于原论文地图快照之后的补充。**公开仓库能支持“使用 TensorCast 进行格式转换/量化模拟”的说法，但目前查看的分支不能提供 LoRaQ 论文方法及主表的完整复现，也不能支持 LoRaQ 已有原生 NVFP4 推理加速的说法。**

本次只做 Git 树、文本与源码静态检查，没有运行下载代码、导入其 Python 模块、安装依赖或使用 GPU。论文配置来自本地 PDF 提取文本；主代理另行核查渲染页。当前仓库版本不等于论文实验使用版本，论文没有固定 commit。

## 已固定的公开版本与查找范围

| 公开分支 | 精确 commit | 跟踪文件数 | 核查结果 |
|---|---|---:|---|
| main | `46ded7295fba6e638e9b55ac93f2bdf016d7f6df` | 42 | 通用 TensorCast 虚拟量化库、简单模块注入示例 |
| loraq | `d2c1b371f85d51051069fe310878a61e48fb1823` | 34 | `examples/loraq/README.md` 是 0 字节占位文件 |
| fp4 | `2154fb5a559f0de07a9627972d58de26fc08d603` | 33 | 增加 NVFP4 风格 datatype，仍是虚拟量化路径 |
| triton | `b0628c5cca531c9a05abd3786caceaa53332de20` | 95 | 通用量化/低精度 attention 研究代码，不是 LoRaQ 模型集成 |

本地 checkout 为 `papers/followup_20261206/loraq/tensorcast`，保持 main。其他分支通过 `git show <commit>:<path>` 读取，没有切换运行。查看了全部四个技术分支的文件清单，并搜索 `LoRaQ / low.rank / Cayley / PixArt / SANA / diffusion / torch.optim / Adam / backward(`：限定的源码、文档和配置文件均无匹配。另检索了 NVFP、延迟、吞吐和 benchmark 术语，再读相关实现与文档；唯一 `speedup` 匹配是 Triton 测试文档中对通用量化的预期，没有 LoRaQ 测量值。该结果仅限上述可获取分支，不推断作者没有其他未公开实现。

## 可直接支持与不能支持的结论

1. **没有找到论文的低秩/旋转优化器及完整模型配置。** [loraq 示例 README](https://github.com/ROCm/tensorcast/blob/d2c1b371f85d51051069fe310878a61e48fb1823/examples/loraq/README.md) 的 Git blob 为 `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`，SHA256 为 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`。它没有行号，因为内容为空。分支名不能当作方法已开源证据；没有 Eq.4 的低秩更新、Eq.7 的可学习旋转、PixArt/SANA 入口、论文表格配置、checkpoint 或评测 manifest。Triton 分支有随机 Walsh–Hadamard 变换，[incoherence.py 第16–52行](https://github.com/ROCm/tensorcast/blob/b0628c5cca531c9a05abd3786caceaa53332de20/tcast/incoherence.py#L16-L52) 的矩阵是随机/结构化生成并设置 `requires_grad_(False)`，不能充作 LoRaQ 的学习旋转。

2. **main 提供的是通用 quantizer 基础设施。** [README 第5–16行](https://github.com/ROCm/tensorcast/blob/46ded7295fba6e638e9b55ac93f2bdf016d7f6df/README.md#L5-L16) 明确 V1 仅支持 virtual casting。实际 [cast.py 第171–184行](https://github.com/ROCm/tensorcast/blob/46ded7295fba6e638e9b55ac93f2bdf016d7f6df/tcast/cast.py#L171-L184) 将量化值返回为原 tensor dtype；[示例 Linear 第24–45行](https://github.com/ROCm/tensorcast/blob/46ded7295fba6e638e9b55ac93f2bdf016d7f6df/examples/utils/modules.py#L24-L45) 对输入/权重 fake quant 后使用普通 PyTorch linear。MX datatype 确实存在：[__init__.py 第185–197行](https://github.com/ROCm/tensorcast/blob/46ded7295fba6e638e9b55ac93f2bdf016d7f6df/tcast/__init__.py#L185-L197)，包括 group32/E8M0 的 MXFP4/6/8 和 MXINT4/8；这不等于低比特打包权重、低秩分支融合 kernel 或模型显存节省已实现。

3. **不能简单说仓库“没有 NVFP4”；应说没有核实到原生 LoRaQ NVFP4 后端。** fp4 分支 [__init__.py 第199行](https://github.com/ROCm/tensorcast/blob/2154fb5a559f0de07a9627972d58de26fc08d603/tcast/__init__.py#L199) 定义 `nvfp4e2 = DataType("e2m1fnuz", "e4m3_t16", ...)`；[cast.py 第160–188行](https://github.com/ROCm/tensorcast/blob/2154fb5a559f0de07a9627972d58de26fc08d603/tcast/cast.py#L160-L188) 添加相关 NaN 处理后，仍返回原浮点 dtype。未见本项目所需的 packed native NVFP4 GEMM、LoRaQ 残差加低秩融合、Blackwell 部署配置或端到端实测。仅凭 datatype 名称也不能声称其双层 scaling、编码与我们的 kernel 完全一致。

4. **Triton 分支的通用 kernel 存在，但不能外推为论文系统结果。** [attention_example.py 第25–44行](https://github.com/ROCm/tensorcast/blob/b0628c5cca531c9a05abd3786caceaa53332de20/examples/attention_example.py#L25-L44) 展示量化 Q/K 后 `tl.dot`，是实际源码而非只有 roadmap；但没有 LoRaQ 双分支方法或 PixArt/SANA 调用链。该版本的 [TritonCast 第19–32行](https://github.com/ROCm/tensorcast/blob/b0628c5cca531c9a05abd3786caceaa53332de20/tcast/tritoncast.py#L19-L32) 把直接支持范围限制为部分 FP8 非压缩输入，[第44–79行](https://github.com/ROCm/tensorcast/blob/b0628c5cca531c9a05abd3786caceaa53332de20/tcast/tritoncast.py#L44-L79) 的通用 cast kernel 调用块被注释、upcast 尚未实现。不能因此断言整个分支不可用；可以明确它不是已经核验的 LoRaQ 部署后端。main 的 C++ extension loader 只是入口，[extension.py 第18–32行](https://github.com/ROCm/tensorcast/blob/46ded7295fba6e638e9b55ac93f2bdf016d7f6df/tcast/extension.py#L18-L32) 需要 `csrc`，对应跟踪树没有该目录的实现。

## 激活精度、rank 和预算：论文陈述与源码证据分开

以下由论文附录 A.1/A.2 的本地提取文本第650–680行支持，**没有公开模型配置可交叉验证**：

| 条件 | 论文设置 | 当前源码核查能确认什么 |
|---|---|---|
| 主表1/2 | 残差 W4A4；低秩输入保留 FP16；SVD rank32、FP16 低秩权重；LoRaQ rank128、4-bit 低秩权重 | 格式转换基础设施存在，未找到这个模型/分支组合配置 |
| 表3/5 | 低秩和残差的 activation 均为 8-bit MX；残差权重4-bit | 不能将其收益直接归为主表同一 W4A4 条件 |
| 表4 | activation 与低秩权重格式相同；rank 增大时 smoothing 的 rank 也增大 | 不是由源码证实的固定 smoothing 一因素消融 |
| 低秩预算 | 主要用 bits/value × rank 表示等名义开销 | 不含完整 scale、padding、打包、临时 buffer、分支 GEMM 成本及 allocator 峰值 |

附录 A.3 定义 SINT4 group64/FP16 scale、MX group32/E8M0 scale；main 预定义 MX 与后者相符。不能拿通用 `int4_f32` 名称替代论文 SINT4 配置，该 datatype 实际是不同 block/scale 定义。模型层面的量化 mask、低秩中间激活处理、完整生成设置、优化细节与随机种子，仍需按论文重实现时明确记录，不得声称从该仓库逐项复现。

## 对下一轮研究的影响

LoRaQ 是必须讨论的“优化低秩量化补偿 + 量化低秩因素 + rotation”近邻；缺少完整公开代码不消除其方法新颖性约束。需要复现时，应写成**基于论文重实现并适配 native NVFP4**，明确 Eq.4/Eq.7、量化格式、物理 rank、smoothing、激活分支与量化 mask。与我们的激活/短 rollout 目标比较，应保持这些条件一致，先排除 rank128 对 rank32、不同 activation 或不同保护范围的预算混杂。

目前不能把 TensorCast 的虚拟量化数值实验、FP4 datatype、Triton 通用示例和 LoRaQ 理论成本拼成“LoRaQ 已经实现相同资源的原生加速”。本项目若有部署贡献，应以自身可复查的实际 kernel、完整质量和真实成本证据支持；当前检查没有测任何吞吐、显存或精度结果，也不改变冻结评测。

结构化记录及14个源码文件的 bytes/Git blob/SHA256、分支、行号和搜索结果见 [loraq_source.json](paper_map_followup/loraq_source.json)。论文 PDF 的固定 SHA256 为 `fef81f2a93057227c1214bc5bd794a255d470cd9eab2ae9a629a0112f727eb50`；全文实验分析由主代理单独维护，本文件仅补充源码可复现性边界。
