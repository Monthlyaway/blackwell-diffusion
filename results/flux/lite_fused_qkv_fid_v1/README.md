# FLUX.1-schnell Lite 的原生 NVFP4 三投影合并

Lite 发行权重的 76 组 Q、K、V 具有逐字节相同的平滑参数和 rank-64 DOWN，全局尺度均为 1。对每组按输出 tile 的原生物理布局拼接 FP4 权重、E4M3 尺度、UP、通道尺度和偏置，量化一次输入后调用一个宽 GEMM。按普通张量维度直接拼接局部尺度会改变 124,377,735 个打包字节。两个环境独立核对了 1,302,773,760 个输出参数字节。[布局与权重核对](layout.json) · [部署实现](../../../scripts/fid_research/flux_lite_fused_graph.py)

在一条实际的 1024²、四步 RTX 5090 轨迹中，观测到 **1,064 次输入量化、1,064 次原生 NVFP4 GEMM、304 次 AWQ GEMV**。共享输入但保留三个独立输出投影的对照为 1,064、1,672、304 次。同一组实际量化缓冲区交给宽 GEMM 和原始三个投影，对比了 2,286,157,824 个 BF16 输出元素，全部相同。这个检查针对每次投影的相同输入；整条路径的重复采样另受原生累加顺序影响。[GPU 对照](smoke.json) · [仅共享输入的实测](../lite_shared_qkv_fid_v1/smoke.json)

训练使用冻结的 128 条提示和真实 MJHQ 参考，选择依据为解码 PNG 的 clean Inception FID，并实测同场延迟。从缓存文本条件到单图 PIL 输出，运行三种配置，每种预热 3 次、同步计时 10 次。宽 GEMM 的训练 FID 低于独立投影且中位延迟比至多 1.05 时，追加与训练互斥的 256 图确认。[评测协议](protocol.json) · [打分代码](../../../scripts/fid_research/flux_lite_fused_score.py)
