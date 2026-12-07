# 论文基线与当前量化范围：需要明确的一个差别

2026-12-06。主代理在并行论文研究期间核对了 SVDQuant 主表/消融图及实现附录，再以当前保存的执行 metadata 和 runtime 核查本项目。这里只做 CPU 读取，未运行新 GPU 实验、修改冻结配置或运行时。

## 已核实的差别

SVDQuant 本地 ICLR 版本附录 D（PDF 第19页）写明：除 FLUX 外，cross-attention 的 key/value projections 保留16位，因为它们在作者测量中占运行时间不到5%。[原 PDF](../papers/pdf/svdquant_absorbing_outliers_by_low_rank_component_for_4_bit_diffusion_models_iclr2025.pdf)、[主代理实际查看的第19页](paper_map/root/svdquant_p19.png)。这个不到5%是论文的条件，不是本机实测。

当前自定义 PixArt/SANA 的目标集合则包含这些投影：

| 当前控制 | 全部目标模块 | 其中 cross-attention K/V | 保存的执行证据 |
| --- | ---: | ---: | --- |
| PixArt SVD32，search128 | 280 | 56 | [layer metadata](../results/pixart/search1024/svd_iter_r32/layer_metadata.json) |
| SANA SVD32，test5000 | 200 | 40 | [layer metadata](../results/sana/test5000/svd_iter_r32/layer_metadata.json) |

上述 K/V 条目全部记录 `execution_kind=native_nvfp4`、rank32、`outer=unit`，并使用实际 FP4 activation 编码。[runtime.py 的 target_layers/replace_layers](../src/blackwell_quant/runtime.py)未排除 K/V；`image_token_layer` 对 K/V 的排除仅是空间舍入/视觉 token 分组标记，不是取消这些层的量化。[机器可核对的记录](../results/paper_baseline_scope_alignment.json)包含具体层名和文件哈希。

## 对现有结论的影响

本项目各自定义方法在同一个目标集合下比较，现有配对结果仍然回答这些配置之间的算法差异。它们应称为“自定义原生迭代 SVD 控制”，不能直接称为论文 SVDQuant 的完整逐项复现。PixArt 的 SVD+GPTQ 控制仍使用本项目目标集合，不能因为有 GPTQ 就消除这一差别。

这不证明 K/V 量化导致了当前某个负结果，也不证明保留 K/V 一定改善生成或节省时间。需要在真实模型上作对应比较才能回答。官方 FLUX native checkpoint 另有独立控制；本条差别不能直接外推到 FLUX。

## 后续研究的具体动作

当前13组冻结测试照常完成，不追溯改动。之后的新一轮搜索应先补齐与论文目标范围一致的 PixArt/SANA 控制：保留 cross-attention K/V 的 BF16 投影，其余静态量化状态尽量相同，明确记录额外高精度参数/显存和实际速度。在同一保护范围下再比较新方法，以免把保护预算变化当作校准算法收益。

先用新一轮选择数据判断这个差别是否实际重要，再决定进一步实验规模。当前 test5000 已属于已观察证据，不能重新包装成后续选择的未使用测试集。本项是基线对齐与研究地图带来的可操作改进，不代表已经获得新质量结果。
