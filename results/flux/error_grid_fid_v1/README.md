# FLUX.1-schnell：用图像 FID 选取四步 Euler 时间网格

已有单流投影的首步局部误差份额约为末步的两倍，但局部误差和图像 FID 在增益实验中给出了不同的选择。本实验在官方原生 NVFP4 轨迹上记录四次去噪器实际收到的输入，另加载完整 BF16 模型在相同状态和时间预测速度。校准清单包含十个 MJHQ 类别，每类两条提示，与 FID 训练及确认面板互斥。[已有实测](../phase_local_error_v1/README.md) · [冻结设计](design.md) · [校准提示](calibration.json)

设四步速度残差为 rᵢ，经提示及潜变量坐标平均得到 Gᵢⱼ = ⟨rᵢ,rⱼ⟩。在每步宽度 0.1875 至 0.3125、四步总和为 1 的约束下，求使 hᵀGh 最小的宽度。实际部署会移动去噪器输入时间，后续潜变量随之变化。用原始均匀网格、拟合网格和二者中点分别完整生成 128 张图，以对 2,500 张独立真实图的 FID 选型。非原版胜出时，在另 256 条提示上检验同样的时间改动对 NVFP4 和 BF16 各自的影响，并测量四种部署的延迟。[时间网格求解](../../../scripts/fid_research/flux_error_grid_math.py) · [FID 评分](../../../scripts/fid_research/flux_error_grid_score.py)

Diffusers 先把原 FP32 调度时间转为潜变量的 BF16 精度，再除以 1,000。原网格第二步的调度时间为 750，去噪器实际读取的是 0.75390625。CPU 测试核对了安装版本的真实调度器、完整小型 BF16 流水线的图像输出，以及每条缓存轨迹给教师的输入。[轨迹捕获](../../../scripts/fid_research/flux_error_grid_capture.py) · [普通推理与计时](../../../scripts/fid_research/flux_error_grid_render.py)

仓库根目录下，GPU 任务依次运行。每阶段可以从其已校验的回执续跑。

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
py=.venv/bin/python
dir=scripts/fid_research
out=results/flux/error_grid_fid_v1
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_protocol.py"
for step in native repeat bf16; do "$py" "$dir/flux_error_grid_capture.py" "$step"; done
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_capture.py" geometry
"$py" "$dir/flux_error_grid_render.py" fit
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_score.py" feature-fit
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_score.py" select
if [[ ! -s "$out/completion.json" ]]; then
    for step in holdout-native holdout-bf16; do "$py" "$dir/flux_error_grid_render.py" "$step"; done
    for step in feature-holdout holdout; do env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_score.py" "$step"; done
    for step in clock-native clock-bf16; do "$py" "$dir/flux_error_grid_render.py" "$step"; done
    env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_score.py" finish
fi
```

在注册时，真实 RTX 5090 校准、图像 FID 和部署延迟尚待执行。实测结果分别写入 `geometry.json`、`selection.json`、`holdout_fid.json` 和 `completion.json`。
