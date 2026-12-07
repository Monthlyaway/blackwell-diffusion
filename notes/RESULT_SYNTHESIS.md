# 当前研究证据图（探索32；最终评测未开始）

所有结果来自固定相同的32个提示词/种子、1024分辨率和真实NVFP4内核。当前没有可靠的独立测试证据表明新方法优于SVD32；小样本均值不是最终结论。

| 方向 | 实际改动 | 当前图像结果与成本 | 下一步判断 |
| --- | --- | --- | --- |
| I1 | activation/error/combined 加权低秩分解；共享rank32预算 | i1_combined: IR 0.98171; 1.488s | 全网较差；FF模块替换1.0616接近SVD。FLUX12B迁移正在进行。 |
| I2 | 连续ridge、混合采样与强正则/验证回退、冻结scale的合法FP4码坐标优化 | i2_discrete_mixed: IR 1.05734; 1.493s | 完整离散码法层验证改善但图像无明确收益；只替换文本KV/FF输出的候选已排队。 |
| I3 | 实际E4M3 blockscale网格与完整残差输出目标；actualXq/referenceX混合对照 | i3_output_mse: IR 1.06603; 1.492s | 原版略高但区间跨零；混合校准两种目标反而降到.9719/1.0061。 |
| I4 | tensor/token/邻域group4/16/64 outer scale；文本KV限定 | i4_group4: IR 1.05729; 3.365s | 最佳在线版本质量接近SVD，但约3.36秒；文本KV限定也未胜出。 |
| I5 | 幅值、时序、相关性通道分组；联合输出误差swap | i5_correlation: IR 1.03564; 1.853s | 三种均未胜出；联合优化的精确父状态回退版本排队，原结果保留。 |
| I6 | 真实二维tile的平衡舍入，原生FP4乘法配合CUDA解包/重排/打包 | i6_spatial: IR 1.03357; 34.086s | 约34秒且质量无优势，不投入内核融合之前先有质量信号。 |
| I7 | ImageReward配置筛选；模块组合；两视图MSE组合 | i7_mixed_best: IR 1.01129; 1.487s | 层MSE组合未改善偏好分数。完成所有后续后扩大搜索128，冻结再做5000。 |

研究观察：局部误差改善不是最终任务改善的充分条件。I7混合组合只把block2自注意力输出层从离散I2改成参考X的I3，代理最差两视图比值从.91510微降到.91382，实际32图ImageReward却低了.04606。该观察需要原生数值诊断及独立图像验证，不能先认定因果机制。

方法边界：超过2048输入维的I1协方差当前使用显式256维块近似；所有推理时间包含实际在线变换。I6耗时不是FP4矩阵乘法本身的速度。FLUX官方per-output-channel scale checkpoint与自定义tensor-global scale应分别标记，算法比较以自定义SVD为控制。

原始来源：results/reports/pixart_search1024/report.json；每个生成目录的config、manifest、逐图timing和metrics；results/i7_mixed_vs_discrete_i2.json。
