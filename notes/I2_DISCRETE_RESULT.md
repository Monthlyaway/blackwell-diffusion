# I2 真正合法编码优化：CPU 实测初步结果

2026-12-06。根代理当前可直接读取本结果并安排原生图像验证。

已完成 `src/blackwell_quant/discrete_residual.py` 与 `scripts/refine_residual_codes.py`。没有修改 runtime.py / calibration.py / calibrate_layers.py，没有启动 GPU。

固定原始 SVD32 的 smoothing、低秩因子、E4M3 block scales 和 FP32 global scale；直接以 `Xq @ Q.T - X @ R.T` 为目标，对所有 15 个合法 E2M1 值做顺序坐标搜索。16通道块内的 Gram 梯度与块间完整输出残差均精确更新。正则中心是原始浮点残差R，lambda=ridge*mean(Xq²)。相比连续最小二乘再量化，此方法始终在合法部署编码空间更新。

训练源与 `refine_ridge_mixed.py` 相同：保存的2048帧内样本 +2048跨调用样本；文本层两部分来自同一原始x池，有重叠，因此4096不是4096独立样本。验证是独立prompt记录的帧内512与跨调用2048两种视图，两者共享prompt，不是相互统计独立。

在四个真实 PixArt 层上，ridge={0,.01,.1,1,10}、1次全坐标sweep：

| 层 | 选中的ridge | 帧内 validation MSE / SVD32 | 跨调用 validation MSE / SVD32 | mixed训练 MSE / SVD32 |
|---|---:|---:|---:|---:|
| block0 attn1 Q | 1 | 0.78049 | 0.66470 | 0.68825 |
| block10 attn1 out | 10 | 0.89254 | 0.83827 | 0.72137 |
| block10 attn2 K | 10 | 0.78671 | 0.79823 | 0.12605 |
| block10 attn2 V | 10 | 0.78451 | 0.79821 | 0.11914 |

这是验证选参后的层重建结果，尚无图像质量结论。每层5个正则候选的总时间约3.4–3.7秒，全部CPU4线程。两种验证视图都优于基线才接受，否则保留原始编码。

有意义负结果：ridge=0时，text K/V训练误差降到约0.003倍，但验证恶化到1.44–1.46倍；self-attention out约1.19/1.05。离散约束本身仍然会过拟合，强正则不可省略。与先前continuous I2不同，强正则离散候选给失败中间输出层带来约11–16%的验证改善。

**已导出完整280层可部署候选**：`artifacts/calibration/pixart/i2_discrete_probe_v1`。其中仅上述4层换编码，其余276层是原始SVD32硬链接。`refinement_summary.json`标记runtime_complete=true；每层report记录所有候选、源签名、基线SHA256、选择规则、导出SHA256、时间、固定scale未改、finite/legal断言。

检查：真实层截取3输出×32输入×64token，与直接计算完整损失、枚举全部15编码的独立oracle对照，4层目标一致；输出逐值合法NVFP4；compact_state强制float32无损roundtrip；原低秩、smoothing与scale逐值不变。float运算顺序导致部分oracle数值未bitwise相等，但直接目标在容差内一致，未声称两种实现bitwise相同。

可供根代理先跑32图验证该4层候选；再把范围扩大到文本K/V、self-attention输出或全部280层。下一轮离线网格建议ridge={1,3,10,30,100}，因为3/4层当前最佳在上界10，可并行评价1、2sweep；必须保留baseline作为候选，不能仅依据训练改善选。

CPU复算命令在 `artifacts/logs/i2_discrete_probe_v1.log` 对应脚本请求中可追溯。GPU扩展（由根代理调度）：

```bash
PYTHONPATH=src .venv/bin/python scripts/refine_residual_codes.py \
  --activations artifacts/calibration/pixart/activations \
  --heldout-activations artifacts/calibration/pixart/heldout_activations \
  --baseline artifacts/calibration/pixart/svd_iter_r32 \
  --output artifacts/calibration/pixart/i2_discrete_modules \
  --layer-regex 'attn2.to_[kv]$|attn1.to_out.0$' --copy-unselected \
  --device cuda --threads 4 --ridges 1 3 10 30 100 --sweeps 1
```

不传layer过滤则全280层优化；同样request可断点继续，输入来源变动或脚本/配置变动会拒绝复用已导出结果。已有probe目录需保持不变，扩展使用新目录。

断点续跑已用相同命令实际验证：4个选中层均SKIP，逐文件导出SHA与输入stat签名检查通过；其余276层与baseline内容一致，完整280层状态可用。日志 `artifacts/logs/i2_discrete_probe_v1_resume.log`。
