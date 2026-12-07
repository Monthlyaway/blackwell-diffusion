# SANA 最后一步的量化误差如何传到终图特征

已有 16 条原生 NVFP4 轨迹记录了同一潜变量上的两次原生预测和一次 BF16 教师预测。逐步 CFG 调度在这些样本上降低了速度场的 Fréchet 距离。本实验固定前 19 步，检验最后一步速度差在解码后能移动多少 Inception 图像特征。原生前缀、文本、种子、求解器历史和解码器对每个提示词的四个版本完全配对。[速度场结果](../public_cfg_distribution_v1/report.md) · [渲染设计](design.json) · [评分设计](scoring_design.json)

| 终步 | 预测与引导 |
| --- | --- |
| stock | 真正推进历史轨迹的原生输出，CFG 4.5 |
| repeat | 同一输入的第二次原生输出，CFG 4.5 |
| teacher | 同一输入的 BF16 教师输出，CFG 4.5 |
| cfg_fd | stock 的原始两个分支，使用已按速度 FD 拟合的第 20 步 CFG |

从原始 CPU 种子重新生成 FP32 初始噪声，将真实记录的 19 个原生预测送入 Diffusers 原版 DPM 调度器。每步先将重建状态舍入为 BF16，与保存的 GPU 去噪器输入比较。第 20 步用四个求解器副本分别更新，并检查终态等于末步输入减去末步噪声尺度乘以相应引导速度。每张图都经过完整的 BF16 DC-AE、1024 像素 RGB 转换和 clean Inception 提取。解码和特征提取使用 CPU，各图共享相同的 CPU 算术。原始 5090 执行只提供已记录的前缀与速度。

第 1–8 个 QDiff 提示参与过 CFG 拟合，第 9–16 个提示作机制留出。主比较在后八个提示上逐一记录相对终步教师的速度、终态、像素和 Inception 误差，以两次原生调用的变化衡量单步生成波动。另将每组图像特征分别附加到相同的 400 张 MJHQ 提示下生成的原生锚点图上，对固定的 2500 张 MJHQ 训练参考图计算经验 Fréchet 距离。这个混合提示、单步替换的敏感性实验与完整 20 步部署的独立 FID400 和 FID5000 分开报告。[独立闭环 CFG 图像实验](../public_cfg_image_fid_v1/README.md)

在 8 个留出提示上，终步 CFG 2.25 使每张图的 Inception 特征都更接近终步教师，平均平方距离从 2.05546 降至 0.68880。以生成输出对 MJHQ 参考的图像 FID 衡量，方向发生变化：408 对 2500 图的经验 FID 从 89.80847 变为 89.81272。相同条件下重复原生调用得到 89.82512，使用真正教师的终步得到 89.82842。400 张共享锚点图的 Inception 特征沿用此前 CUDA 提取，后缀图及参考图在 CPU 上提取，使用相同权重与缩放定义。[完整分解及逐组结果](scoring.md) · [测量数据](scoring.json)

从仓库根目录复现。渲染在每个提示完成后保存 PNG 和校验和，核验阶段依据已保存的 PNG 重新提取特征。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/sana_terminal_image_response.py prepare
.venv/bin/python scripts/fid_research/sana_terminal_image_response.py render
.venv/bin/python scripts/fid_research/sana_terminal_image_response.py verify
.venv/bin/python scripts/fid_research/sana_terminal_features_score.py prepare
.venv/bin/python scripts/fid_research/sana_terminal_features_score.py score
.venv/bin/python scripts/fid_research/sana_terminal_features_score.py verify
.venv/bin/python -m unittest test_sana_terminal_image_response test_sana_terminal_features_score
```
