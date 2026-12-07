# 原生 NVFP4 的终点 FID 监督实验

本轮直接比较生成图像和 MJHQ 参考图的 clean Inception 特征分布。MJHQ 的参考图来自 Midjourney。以下数据均来自单张 RTX 5090。选参和独立确认使用不同的 prompt 与种子清单。FID 随样本数显著变化，因此每个差值都在同一个面板上计算。以前已经查看过的官方 MJHQ5000 分数保留为既有结果。

## 哪些信号传到了图像

- FLUX.1-schnell 的 I3 在 304 个融合组中的 251 组降低了留出层 MSE，但相对自定义 SVD32 的 5000 图 FID 从 18.5167 升至 19.0353。SANA 的同类比较从 16.0071 降至 15.8872。[既有独立测试](../results/reports/final5000/report.md)
- 用相同 clean Inception 实现重算了三模型 20 个配置的搜索 FID。PixArt 两个 64 图半集的方法排名相关系数是 −0.697。64 次重复拆分也出现排序不稳定；局部线性分布导数在现有的小库上误差很大。[128 图分解](SEARCH_FID_128.md) · [重采样实验](FID_ESTIMATOR_CROSSFIT.md)
- 在真实 PixArt 校准输入上，以部署精度因子及 FP4 Q/DQ 计算得到的 FF 输出均值误差方向，在 block 0、14、27 的两组各 8 个提示词间余弦分别为 0.961、0.975、0.987。这产生了一个具体的原生实验方向，即在 FF 输出偏置上施加校准误差向量，并由终点 FID 决定其系数。[层统计](../results/pixart/svd32_conditional_output_drift.json)

## SANA 直接搜索

在 200 个 rank32 原生模块中，共享两个标量，分别乘注意力、前馈层已有的 packed BF16 up 因子。乘法发生在推理之前。对相同的 128 个 prompt/seed，实际生成 1024×1024 图片，每张 20 步，保存 PNG 后以 TF32 关闭的 FP32 clean Inception 提特征。对生成与参考两组特征，以中心化样本交叉矩阵的奇异值和计算完整 2048 维的经验 FID。这与常规协方差形式使用同一个数学目标，适用于样本数小于特征维数的情形。

| 注意力增益 | 前馈增益 | 搜索 FID128 | 均值项 | 协方差项 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 173.5474 | 2.9385 | 170.6088 |
| 1.0625 | 1 | 173.6480 | 2.7031 | 170.9449 |
| 0.9375 | 1 | 171.5751 | 2.9747 | 168.6005 |
| 1 | 1.0625 | 172.0754 | 3.2145 | 168.8609 |
| 1 | 0.9375 | 172.4323 | 2.9634 | 169.4689 |

胜者比本轮重跑的原生基线低 1.9723。两侧扰动的实际图像特征与线性近似差异较大，例如注意力负向扰动的线性预测 FID 为 191.04，实际为 171.58。局部近似给出的最优点是原始参数。搜索使用每个候选实际生成的图像分数选出了 0.9375，随后冻结参数进入预留 256 图确认。[冻结选择](../results/sana/direct_fid_v1/selection.json) · [逐轴响应](../results/sana/direct_fid_v1/local_feature_response.json) · [优化代码](../scripts/fid_research/search_gains.py)

独立确认中，SVD32 的 FID256 为 133.0573，冻结增益为 133.4572，差值 +0.4000。以相同的 8 个 prompt 组同步删除候选、基线和参考行，得到探索性 95% 区间 [−2.4129, +3.2129]。搜索收益未在这个面板复现。相同单卡和 prompt 上交替计时，预热 3 次后的 10 次单图中位延迟为 0.8551 和 0.8543 秒。导出的标准原生状态包含 160 个逐层通过 packed BF16 等价性检查的注意力上投影及 40 个原始 FF 状态。[独立确认](../results/sana/direct_fid_v1/confirmation.json) · [不确定性](../results/sana/direct_fid_v1/confirm/sensitivity.json) · [测速](../results/sana/direct_fid_v1/latency.json) · [部署导出](../scripts/fid_research/export_gains.py)

同种子历史基线与本轮基线并非逐像素一致，因此重新生成了本轮对照。诊断脚本在同一进程内比较 BF16、原生 SVD、被选增益、恢复原生 SVD 的重复运行，记录相同初始噪声、每步 CFG 后的 flow 预测、更新后的 latent，以及对应图片的 clean Inception 特征。[轨迹与同参数复跑](../scripts/fid_research/diagnose_sana_trajectories.py)

24 个搜索提示词的实测重放已完成。BF16 的 24 张图均与历史输出逐像素一致；同进程的两次原生 SVD 输出有 24/24 从第一步预测开始分歧。重复 SVD 的 latent 相对 L2 中位数在第 1、10、20 步依次为 0.00242、0.02385、0.17711，最终图像像素 RMSE 中位数为 22.34/255。固定增益相对第一次、第二次 SVD 的 FID24 差值分别为 −0.642 和 +1.834。配对 prompt 消除了初始噪声差异，但这次实验证明原生路径仍存在运行内波动。BF16 对 SVD 的第 20 步 latent 相对 L2 与终点特征漂移的 Spearman 相关为 0.591，与单图替换 FID 变化的相关仅 0.257。这是参与过搜索的 24 图上的描述性相关。[原始逐步与六层统计](../results/sana/direct_fid_v1/trajectory_layers_search24/report.json)

单提示词的首步干预把分歧定位到低秩下投影。首个 Q 投影在完全相同的 [2048,2304] 输入上重复运行，激活的 FP4 码和 E4M3 scale 逐位一致，FP32 下投影中间值的 65,536 项里有 41,862 项变化，最大绝对差 1.14×10⁻⁵。只改变该中间量可重现所有 488 个 BF16 输出差异。对完整 200 层回放第一次记录的低秩中间量，仍重算 FP4 编码、scale 和原生 GEMM，首步引导预测恢复逐位一致。重复运行的无干预基线首步引导预测 RMSE 为 0.13267。这个回放是机制干预，需要预先保存中间量。[固定输入与回放实测](../results/sana/native_repeat_probe.json) · [复现代码](../scripts/fid_research/probe_native_repeat.py)

根据首步干预，另实现了固定累加顺序的 BF16×BF16 下投影，将 FP32 结果直接写入原生低秩缓冲区。FP4 编码、E4M3 scale、残差 GEMM、已有 up 因子均沿用原生路径。它保留了原有融合量化时的低秩计算，因此有额外开销。独立目录安装 Triton 3.4.0；在当前 SM120 上先验证 256×32 布局、7 个边界行数和随机输入，再用 16 个历史确认 prompt 完整生成。在 SVD32 与冻结增益两种配置下，固定归约的 16/16 图均逐像素复现，原路径均为 0/16。两次测得的候选减基线 ΔFID16 在原路径为 −1.918、+8.722，在固定归约路径上均为 −1.763。同一轮交替测速，基线中位数从 0.9088 秒变为 0.9679 秒，增幅约 6.5%。这个面板用于测量重复性，样本量不足以从中选择部署方法。[像素与质量实测](../results/sana/deterministic_down_pilot16/quality.json) · [独立测速](../results/sana/deterministic_down_pilot16/latency.json) · [内核](../src/blackwell_quant/research/deterministic_down.py) · [轨迹图](../results/sana/direct_fid_v1/trajectory_layers_search24/trajectory_features.png)

## 后续受控比较

PixArt 使用 28 个 FF 输出层的实测原生量化误差构造偏置向量。固定单位偏置校正作为额外对照。搜索从 1000 张基线图开始，每个候选重算其中相同的 80 个 prompt，计算替换后整个库的经验 FID。入围系数在另外 160 个库内位置重新生成、排序。独立 400 图面板评估冻结胜者、单位偏置及原始 SVD32。替换少量图像时的 FID 衡量混合库，独立面板对每个候选的全部图片重新生成。[实现](../scripts/fid_research/pixart_bias_search.py)

在 28 个真实原生 CUDA 层上，校准与留出 prompt 的均值误差方向余弦中位数为 0.9816，范围 0.9060–0.9951。用校准均值校正后的留出均值误差平方范数比中位数为 0.0371。图像级比较继续使用实际生成的 FID。[逐层测量](../results/pixart/fid_bias_v2/local_errors.json)

新的 MJHQ 面板按十个类别等量抽样。保留一份最终 5000 图清单及一份 2000 图验证清单，两者与上述搜索清单均按 ID 和规范化文本排重。此划分衡量同来源泛化。[划分指纹](../results/fid_protocol/protocol.json) · [构建代码](../scripts/fid_research/prepare_bank.py)

FLUX.1-dev 与 schnell 分开使用各自的权重、调度器和文本编码。dev 的默认协议为 1024、50 步、guidance 3.5、文本长度 512。FLUX 实验支持在固定的 304 个 Nunchaku NVFP4 模块上搜索已有 up 因子，提供官方原生配置对照。[FLUX.1-dev 复现说明](FLUX_DEV_NATIVE.md) · [FLUX FID 搜索入口](../scripts/fid_research/search_flux_gains.py)

## 复现 SANA 实验

在仓库根目录使用现有的固定版本模型、数据和环境。下列生成操作使用单卡，按顺序执行。编码仅为已有搜索和确认 prompt 准备缓存。

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv/bin/python scripts/run_experiments.py encode --model sana --manifest artifacts/data/search.json
.venv/bin/python scripts/run_experiments.py encode --model sana --manifest artifacts/data/search_confirm256.json
.venv/bin/python scripts/fid_research/search_gains.py --output results/sana/direct_fid_v1
.venv/bin/python scripts/fid_research/check_gain_response.py --run results/sana/direct_fid_v1
.venv/bin/python scripts/fid_research/diagnose_sana_trajectories.py --layer-probe
```

固定归约的复现使用下列独立安装。SANA 原冻结运行继续使用项目原有环境。

```bash
uv pip install --python .venv/bin/python --target artifacts/software/triton34 --no-deps triton==3.4.0
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python scripts/fid_research/pilot_deterministic_down.py
```

## 提示词条件量化规则的直接 FID 实验

已有历史 MJHQ5000 为每条提示词保存了 SVD32 与 I3 两张实测原生 NVFP4 图。同一提示词选择某一配置时，其保存的图像特征可以直接进入该规则的经验 FID，因而可以在 CPU 上比较整个候选集合。每个模型剔除规范化文本重复项后，将 4998 行按文本哈希固定分为 1600 行拟合、1400 行重排、1998 行留出。全部模型使用相同划分。已有公开汇总包含这个历史面板，新的保留面板仍可用于前瞻验证。

在拟合集的文本上拟合 TF-IDF、24 维截断 SVD 和 4 个词汇聚类，穷举 16 种从聚类到模型权重的指派，并加入 3 个仅由提示词哈希决定的无语义混合对照。计算各规则的完整 2048 维 clean FID。将非恒定聚类规则的前两名、最佳哈希混合和两种恒定配置送入重排。冻结重排 FID 最低的选择后，在留出集同时测量它和重排选出的最佳恒定配置。推理侧的规则只用提示词；类别、参考图及其特征只参与数据集评测。

| 模型 | 固定对照 | 重排 FID1400（固定 → 规则） | 留出 FID1998（固定 → 规则） | 留出差值与近似配对 95% 区间 |
| --- | --- | ---: | ---: | ---: |
| SANA-1.6B | I3 | 44.0043 → 43.9488 | 32.8370 → 32.8440 | +0.0070 [−0.1688, +0.1828] |
| FLUX.1-schnell | SVD32 | 46.4722 → 46.3821 | 35.4261 → 35.5142 | +0.0881 [−0.0678, +0.2440] |

两个重排收益均未在历史留出行复现。双权重方式在本次实验中没有进入部署测速。训练和重排复用已实现的原生图像，留出结果对应这些历史种子的一次实现。配对区间由 9 组各 222 个条目同步删除得到。[优化与复现代码](../scripts/fid_research/fit_prompt_policy.py) · [SANA 留出结果](../results/reports/prompt_policy_historical/sana/holdout.json) · [FLUX 留出结果](../results/reports/prompt_policy_historical/flux/holdout.json)

```bash
for model in sana flux; do
  OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts .venv/bin/python scripts/fid_research/fit_prompt_policy.py --model "$model"
done
```

在另一组按模型成对的历史指标实验中，FLUX-schnell 的 I3 相对 SVD32 在两份 2499 图留出集均变差。128 张候选图的普通 FID 在 59.4% 的重复查询中判对留出差值方向，独立锚点上的配对 KID 为 96.1%。对 SANA 的同类比较，两份留出集符号相反。两种模型各只有一对历史方法，该方向准确率不能直接推导出优化新参数的收益。[指标基准、锚点定义和对照](PAIRED_TERMINAL_OBJECTIVES.md)

## 从图像 FID 梯度更新 PixArt 的原生偏置

1000 条原生 SVD32 图像的基线 FID 为 58.00089。训练时先重新生成其中固定的 10 条，捕获真实原生轨迹的最终 FF 输出、门控、残差、调度器状态及 VAE 解码结果，用这一实现替换库内对应特征，再求 2048 维经验 FID 对这些特征的导数。在最后一个去噪步，通过 clean Inception、VAE、调度器、CFG 和输出头把这个导数传给末块原生 FF 输出偏置。较早去噪步视作常量，BF16 偏置舍入和图像 8 位舍入使用直通估计。搜索中采用的 clean 评分前向保留原始 PNG 字节和 PIL 重采样。最后将更新打包到原有偏置并运行完整 20 步推理。[拟合实现](../scripts/fid_research/pixart_terminal_gradient.py) · [FID 特征导数](../scripts/fid_research/pixart_fid_cotangent.py)

CUDA TorchScript BatchNorm 反传在第二次输入上出错。可复现的修复保留正式 GPU 特征前向，在 CPU 上用相同的 Inception 权重计算输入梯度，然后把像素导数传回 5090；VAE 和去噪末端的反传仍在 GPU 上完成。十条真实轨迹在零更新重放时全部精确复现末步预测、CFG 输出、最终 latent、VAE 像素、PNG 和 GPU Inception 特征。CPU/GPU 前向特征相对 L2 最大差为 5.07×10⁻⁶，第一条成功完成全 GPU 反传的样本在物理偏置处与修复路径的梯度余弦为 0.99967、相对 L2 差为 0.0262。峰值 GPU 分配为 7.33 GiB。[修复代码](../scripts/fid_research/pixart_terminal_cpu_scorer.py) · [逐行审计](../results/pixart/terminal_gradient_cpu_scorer/gradient.json)

FID 下降方向与校准层均值误差校正方向的余弦为 0.0038。十个提示词的梯度和范数为各范数之和的 36.5%。用另一组 20 条提示词完整重跑后，选中的更新 RMS 为原偏置 RMS 的 0.2，实际改动 1152 个通道中的 845 个。与同批次重跑的原始配置相比，替换这 20 行后，千图混合库 FID 从 58.01164 降至 57.97896；单独这 20 行的 FID 从 244.6843 降至 241.0127。该数值用于选择步长。独立的 search400 将对冻结的梯度更新、标量赢家和原始 SVD32 完整生成并计时。[冻结检查点与结果](../results/pixart/terminal_gradient_cpu_scorer/selection.json) · [方向比较](../results/pixart/terminal_gradient_cpu_scorer/direction_diagnostics.json) · [独立验证入口](../scripts/fid_research/confirm_pixart_terminal.py)

已有捕获的工作区使用下列命令复现梯度训练。串行队列会在上游标量搜索完成时启动独立验证。

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=4
.venv/bin/python scripts/fid_research/pixart_terminal_cpu_scorer.py
.venv/bin/python scripts/fid_research/confirm_pixart_terminal.py --require-scalar
```

在标量试验中，80 个替换位置的实际打分选出系数 0.956；在独立的 160 个库内位置上重排后，冻结系数为 1.0。基线、单位校正、0.956 的混合库 FID 分别为 58.00089、57.94706、57.98130。为统一比较，单位校正与标量胜者共享同一个物理检查点。预先登记的后续规则使用 FID400 选择进入 2000 图验证的偏置候选，包含 SVD32、SVD32+GPTQ 和此前按 ImageReward 选出的 I7 三个原生对照。只有候选在 2000 图上优于三个原生对照时，才在本次研究中打开预留的 5000 图面板，同时加入 BF16。[标量冻结结果](../results/pixart/fid_bias_v2/selection.json) · [大面板协议](../results/pixart/registered_panels_v1/protocol.json) · [大面板执行脚本](../scripts/fid_research/promote_pixart.py)

对梯度试验的 20 条步长选择记录做重分，在每个类别的两个提示词中各取一个用于拟合、另一个用于复筛。32 个不同拆分各计算两次交换方向，共 64 个描述性比较，其中 55 个训练半集选中 0.2，9 个选中 0.05，互补半集合使用相同步长的比例为 71.9%。固定 990 个历史特征时，训练半集及互补半集的平均混合 ΔFID1000 为 −0.0175 和 −0.0105。原配置在同 prompt/seed 上重跑后的特征 RMS 差为 0.16435，更新 0.2 相对同轮基线为 0.16883。这些重分共享已观察过的 20 个提示词。[全部重分与特征漂移值](../results/pixart/terminal_gradient_cpu_scorer/within_panel_selection.json) · [复现代码](../scripts/fid_research/audit_mixed_selection.py)

两组各五条轨迹的 126 种不重复拆分，其梯度方向余弦中位数为 0.129。把实际打包后的 0.2 步长更新和总梯度做内积，得到训练行的末步一阶 ΔFID1000 预测 −0.00083。为实测这种近似能指导多大步长，后续试验固定前 19 步，将实际送入末步原生 GEMM 的 FP4 激活、scale 和低秩中间量保存下来，折叠不同偏置后重算最后一段生成并测 FID。固定前缀可在同一生成轨迹上测量正负扰动。[梯度拆分与一阶响应](../results/pixart/terminal_gradient_cpu_scorer/gradient_alignment.json) · [冻结实验设计](../results/pixart/last_step_replay/design.json)

共享千图基线的完整生成用时合计 1563.18 秒。其上标量搜索额外生成 560 张完整图，GPU 同步的生成时间合计 873.37 秒；末步梯度试验额外生成 70 张完整图，其中 10 张用于采集训练轨迹，60 张用于三个步长的选择。两次梯度进程的实际墙钟时间共 140.61 秒，计入第一次失败和修复版的 CPU 评分器反传，未计入两次尝试之间的修复时间。两组数字采用各自日志可还原的计时边界，独立确认与在线推理延迟单独统计。[成本明细与日志指纹](../results/pixart/terminal_gradient_cpu_scorer/fit_cost.json)

## 装载冻结的静态偏置

已导出仅含变动层物理 BF16 偏置的 safetensors。终点梯度文件为 2792 字节、覆盖 1 层，标量文件为 70376 字节、覆盖 28 层。对原始 SVD32 的 28 个物理偏置执行补丁后，逐张量核对了两种结果与确认程序的实际候选完全一致。两种补丁均在生成前安装一次。[检查点和指纹](../results/pixart/fid_deployment/manifest.json) · [导出及安装实现](../scripts/fid_research/export_pixart_bias.py)

```python
# PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
from pathlib import Path
from blackwell_quant.runtime import load_pipeline, replace_layers
from export_pixart_bias import install_bias_file

parent = Path("artifacts/calibration/pixart/svd_iter_r32")
pipe = load_pipeline("pixart")
replace_layers(pipe.transformer, parent, "native")
install_bias_file(pipe.transformer, Path("results/pixart/fid_deployment/terminal.safetensors"), parent)
```

末步 FF 门控在 10 个提示词和两个 CFG 分支中逐元素相同。在 1152 个输出通道上，门控绝对值与 FID 梯度 RMS 的 Spearman 相关为 0.617，原始偏置绝对值与梯度 RMS 的相关为 −0.363。按十条轨迹的总梯度排序，前 16 个通道占梯度平方和的 89.9%，前 64 个占 99.5%。只用五条训练轨迹选前 64 个通道，其在另外五条上保留的总梯度平方和占比中位数为 94.9%；前 16 个的对应比例为 62.9%。这些数值描述末步导数的通道分布，完整采样器中的参数效果由独立生成测量。[通道统计、穷举半集及复现代码](../scripts/fid_research/analyze_terminal_gradients.py)

## PixArt 独立 400 图结果

所有候选在看到这份清单的 FID 前冻结，每种独特权重完整生成 400 个 1024×1024 样本，20 步，CFG 4.5。测时独立于出图，用同一组 prompt 交替执行每个物理配置，预热 3 次再测 10 次。均保留真实 NVFP4 GEMM。两组候选在各自步长筛选面板上的收益均未复现。

| 配置 | FID400 ↓ | 相对 SVD32 的 ΔFID | 近似配对 95% 区间 | 单图中位延迟 |
| --- | ---: | ---: | ---: | ---: |
| 原始 SVD32 | 104.5792 | 0 | — | 1.5216 秒 |
| 28 层标量单位偏置校正 | 104.9165 | +0.3373 | [−1.9051, +2.5797] | 1.5338 秒 |
| 末步 FID 梯度拟合、全 20 步使用的静态偏置 | 106.0306 | +1.4514 | [−0.2850, +3.1878] | 1.5303 秒 |

区间在同一面板上将 prompt 分成 8 等组，同步删除候选、基线和参考行，使用 t 临界值，只反映本次种子实现的样本敏感度。两个候选的点估计均高于 SVD32，按事先登记的规则，本轮静态权重不占用 2000 和 5000 图面板。[独立 FID 与特征指纹](../results/pixart/terminal_gradient_confirm400/verification.json) · [交替测速](../results/pixart/terminal_gradient_confirm400/latency.json) · [晋级决策](../results/pixart/registered_panels_v1/verification2000/outcome.json) · [更新后的 FID–Latency 主图](../results/reports/direct_fid/fid_latency.png)

仅末步更新的后续试验在第一次原生重放中精确复现了末步输出和最终像素，首次两次 Inception 打分的最大绝对差为 6.11×10⁻⁶，旧程序要求特征逐位相同而中止。修订版让所有重放候选通过正式 PNG 评分入口，对评分器的复算误差同时检查相对 L2 和最大绝对值，完整管道像素仍要求逐位相同。两版的训练、复筛和独立清单及选择规则相同。[修订后的设计](../results/pixart/last_step_replay_v2/design.json) · [原生重放](../scripts/fid_research/pixart_terminal_packed.py)

## PixArt 末步对齐后，优化方向能否跨提示词复现

在前 19 步固定的原生轨迹上，对第 20 步最后一个 FF 的物理偏置做了两次 FID 梯度更新。以 40 个提示词拟合，再用 40 个不同提示词复筛。冻结的第二次更新，在复筛千图库中替换 40 行后使 FID 下降 0.00455，配对条件标准误为 0.00635。将同样 40 张生成图与对应的真实图单独评分，FID40 却从 210.4689 升到 210.7570。直接 FID、配对 KID 在相同拟合图像上分别选择第二次更新、保留原始偏置。[复筛审计](PIXART_LAST_STEP_SCREEN_AUDIT.md) · [两种监督的同图对比](PIXART_LAST_STEP_SUPERVISORS.md)

80 个留出提示词的三个配置都从头运行了完整的 20 步。原始 SVD32、仅末步应用冻结偏置、全步应用同一偏置的 FID80 分别为 197.2930、199.0315、196.2213，独立测得单图延迟中位数为 1.5229、1.5275、1.5117 秒。仅末步相对原始 ΔFID 为 +1.7385，近似配对 95% 区间 [−5.47, +8.95]，全步为 −1.0717 [−6.67, +4.53]。80 行取自先前做过静态偏置评测的开发面板。另有一项预先登记的 2000 图研究，将两种权重施加在完全相同的原生前缀上，以隔离算子重复运行所产生的差异。[完整生成 FID](../results/pixart/last_step_replay_v2/independent/fid.json) · [独立计时](../results/pixart/last_step_replay_v2/independent/latency.json) · [2000 图设计](../results/pixart/paired_last_step_verification2000/preregistration.json)

40 条原生轨迹的物理偏置梯度按类别拆成两半，初始、更新一次后的半集梯度余弦中位数为 −0.208 和 −0.597。在现有 rank32 分支中，末步隐激活未中心化二阶矩的首个方向占能量 92.69%，各 CFG 分支内按 token 中心化后，首个方向占 26.70%。40 个提示词的分支均值在提示词之间的方差只占未中心化总能量的 0.59%。这给出了偏置与低秩矩阵的具体区别：上投影可以利用 token 间变化，但沿未经归一化的普通梯度更新时，大能量的常量分量可能占主导。已登记 FID 与锚定配对 KID 的匹配实验。两者都训练同一个原生 BF16 上投影，以激活二阶矩加岭正则来归一化更新，保留现有 FP4 GEMM。拟合候选以各自实测目标排序，报告同图 FID40 与混合 FID1000。[实际激活统计](../results/pixart/terminal_up_fid_v1/hidden_signal.json) · [FID 拟合](../scripts/fid_research/pixart_up_fit.py) · [KID 拟合](../scripts/fid_research/pixart_up_kid_fit.py)

## FLUX 搜索中，小样本 FID 对特征总方差的奖励

在自定义原生 SVD32 上，首轮共生成五组各 128 张图。将注意力低秩增益降至 0.9375 后，FID128 从 179.185 降至 177.850。把差额精确拆成三项，均值偏移为 +0.547，总方差变化为 −4.638，标准化协方差形状变化为 +2.757。相同的单位增益权重重复运行，使用相同的 128 条输入，两次的 FID 相差 2.649，CPU 用同一评分器复算，128 对图均有像素差异。只有两次权重相同的生成，因此这项差值只能描述一次重复测量。[同权重复与配对区间](../results/flux/radius_supervisor_v1/repeat128.json)

用 1499 对历史基线与真实特征估计协方差的标准化相似度，得到 0.8952，128 条查询的对应值为 0.5813。将前者代入方差变化项后，注意力增益 0.9375 的校正差额为 +2.305，前馈增益 1.0625 的校正差额为 −1.277。普通 FID、配对 KID 和校正信号由此选中三种不同权重。在历史 5000 行的两折实验中，128 次抽样下，对独立 FLUX FID 差值方向的判别率从 59.4% 升至 67.2%，SANA 从 49.2% 升至 53.1%。两种模型各只有一对已知的历史配置。校正信号由首轮查询观察提出。三个选中参数及两轮普通 FID 的胜者均在查看新 2000 图评测前冻结。[分解与历史审计](FLUX_RADIUS_FID_SUPERVISOR.md) · [冻结权重与对照](../results/flux/extended_supervisor_holdout/selection.json) · [完整验证入口](../scripts/fid_research/flux_supervisor_holdout.py)

两轮普通 FID 搜索最终保留注意力 0.96875、前馈 1.0，FID128 从 179.1847 降至 174.9108。冻结后在相同的 256 个留出提示词上，SVD32 与该候选分别为 135.1313 和 135.5405，ΔFID 为 +0.4092，按主图固定分组的近似 95% 区间 [−3.4405, +4.2589]。更换分组种子所得区间为 [−2.6288, +3.4472]。首轮的三个等预算选择和第二轮胜者在 2000 图验证中保持原样。[参数冻结](../results/flux/direct_fid_gains_v1/selection.json) · [独立 FID256 配对结果](../results/flux/direct_fid_gains_v1/custom/confirm/paired_delta.json)

FLUX.1-schnell 官方 NVFP4 在同一 256 图清单的 FID 为 135.7229。自定义 SVD32、注意力增益 0.96875、官方 NVFP4 的单图延迟中位数分别为 0.7911、0.7917 和 0.7920 秒。自定义与官方均使用冻结的实际 Nunchaku 路径，增益在出图前折入已有低秩因子。[三组确认](../results/flux/direct_fid_gains_v1/confirmation.json) · [独立计时](../results/flux/direct_fid_gains_v1/latency.json) · [FID–Latency 主图](../results/reports/direct_fid/fid_latency.png)

## 同原生低秩矩阵、同预算的可微监督对照

两种方法均在同一批 40 条原生轨迹、同一个 1152×32 的打包上投影上求导，在另外 40 条固定前缀复筛。FID 分支在训练面板上将实际 FID40 从 241.0534 降到 236.2246，复筛时从 210.4689 升到 210.5059，复筛混合 ΔFID1000 为 +0.00122。KID 分支在训练面板上将配对 KID 降低 0.000304，复筛时配对 KID 相对基线为 +0.000109，但独立于这 40 条拟合轨迹的复筛 FID40 从 210.4689 降到 210.1232。两者依照各自事前冻结的目标均未晋级。4096 组类别均衡半集上的低秩梯度余弦中位数分别为 −0.218 和 +0.009。不同拆分重复使用这 40 条轨迹。[FID 权重与步长](../results/pixart/terminal_up_fid_v1/selection.json) · [KID 权重与步长](../results/pixart/terminal_up_kid_v1/selection.json)

## FLUX 四个冻结选择器的独立 FID256

四种选择已经锁定。开发确认面板使用 256 个新提示词，首轮三个选择器共享相同的五组训练图。配对 KID 选择了单位增益，因此与自定义 SVD32 共享实际测量。第二轮普通 FID 另花四组各 128 张训练图。

| 监督选择 | 注意力 / FF 增益 | FID256 ↓ | 单图中位延迟（秒） |
| --- | --- | ---: | ---: |
| 大样本锚点校正方差项 | 1.0 / 1.0625 | 134.6823 | 0.79151 |
| 配对 KID / 自定义 SVD32 | 1.0 / 1.0 | 135.1313 | 0.79109 |
| 两轮普通 FID | 0.96875 / 1.0 | 135.5405 | 0.79169 |
| 官方 Nunchaku NVFP4 | 官方权重 | 135.7229 | 0.79204 |
| 首轮普通 FID | 0.9375 / 1.0 | 137.1888 | 0.79074 |

校正选择较等预算普通 FID 的 ΔFID256 为 −2.5065，八组配对近似 95% 区间 [−6.4790, +1.4660]。与 SVD32、官方 NVFP4 相比分别为 −0.4490 [−2.6475, +1.7496]、−1.0406 [−5.4905, +3.4092]。三项点估计均有利，但该面板的精度还不足以确定三项总体收益。所有增益均在实际原生低秩因子上实施，各自在线计时包含相同范围。新 2000 图评测将继续使用冻结的四组选择和两个对照。[完整结果与置信区间](../results/flux/supervisor_comparison256/confirmation.json) · [复现脚本](../scripts/fid_research/flux_supervisor_confirm256.py) · [FID–Latency 主图](../results/reports/direct_fid/fid_latency.png)

PixArt 扩大训练预算后的实验使用 400 个新选取的完整前缀求导与实际回放选步长，再以另外 160 个完整前缀复筛。两组都直接用本组生成图及对应 MJHQ 参考计算 FID。该实验同时改变了参与求导的样本数与目标中冻结背景行的比例；它测量两项改动合并后的效果。[训练清单与协议](../results/pixart/fullpanel_up_fid400_v1/design.json) · [实现](../scripts/fid_research/pixart_fullpanel_fit.py)

## 同一批原生图像能否预测大样本 FID 的更新方向

FLUX.1-schnell 首轮注意力增益 0.9375 的 ΔFID128 为 −1.334，四个互补随机二分的八个半集上平均 ΔFID64 为 −3.768。小面板放大了降低增益的表观收益。我们对每一组物理参数独立计算 ΔFID，以四次分割的半集均值估计样本量偏差。若配对差值的期望近似满足 $D(n)=a+b/n$，则从 $n$ 张推算到 $T$ 张的分数为 $D_n+(1-n/T)(D_n-\bar D_{n/2})$。只复用已生成的特征，选参成本不增加生成次数。FLUX 的五组 128 图查询以 2000 为目标样本量时改选前馈增益 1.0625，与径向校正规则一致。SANA 仍选注意力增益 0.9375。这是观察 FID256 后的回顾性分析，两种规则选中同一组物理权重只对应一次实际确认。[FLUX 候选分数](../results/reports/paired_size_fid/flux_five_arms.json) · [SANA 候选分数](../results/reports/paired_size_fid/sana_five_arms.json)

在既有、按文本去重的历史两折面板上，复用全部 64 次随机抽样，并用各自对侧独立 2499 张的 I3 减 SVD32 的 FID 差作为目标。128 图下，FLUX 的方向命中率由 59.4% 到 71.9%，MAE 由 1.514 到 1.399。SANA 命中率由 49.2% 到 43.0%，MAE 由 1.344 到 1.283。重复随机子样本共享部分行，每模型的干预只涉及一对检查点。没有据此改变已登记的确认实验。[全部预算和逐次差值](../results/reports/paired_size_fid/historical.json) · [实现](../scripts/fid_research/paired_size_fid.py)

另一个对照保持生成配置数和随机数相同，把 128 对查询中的真实图改为 1499 个独立真实锚点。历史 FLUX 的 128 图方向命中率由 59.4% 到 75.0%，再校正径向项后为 86.7%。SANA 分别为 49.2%、32.0%、43.8%。直接增大真实参考库在 FLUX 的实际五组增益中仍选注意力 0.9375。验证对微小权重改动的排序必须用实际新图。[独立真实参考实验](../results/reports/reference_bank_fid/historical.json) · [五组 FLUX 增益的结果](../results/reports/reference_bank_fid/flux_first_round.json)

FLUX 的另一项检验以首轮五组实测特征近似每条提示词的局部响应，在第二轮四个配置上检查预报。在注意力增益 0.96875 处，邻近增益的特征取平均会把生成协方差迹压至 160.633，原生生成的实际协方差迹为 201.543。特征平均所算 FID128 为 152.630，实测为 174.911。后续步长接受规则使用真实原生生成图或已验证的原生终步回放。[局部特征响应与四个留出配置](../results/flux/local_feature_response_v1/README.md)

## PixArt 的 FID400 梯度在原生低秩分支上是否可复现

400 条轨迹全部完成 FID400 对最后一层 FF 上投影的求导。对贡献作按类别平衡的随机二分，共用原始 400 图 FID 余切。抽取 40 条时，两个半集方向余弦中位数为 0.010，抽取全部 400 条时为 0.086，后者有 64.9% 的二分余弦为正。此计算衡量同一 FID400 内各提示词贡献的相容程度；另取两个面板独立计算 FID 梯度会同时改变余切。[梯度分布和原始激活矩的谱](../results/pixart/fullpanel_up_fid400_v1/gradient_diagnostics.json)

将各提示词的物理权重梯度投影到 32 个激活二阶矩本征方向。最大能量的激活方向占总权重梯度平方范数的 90.94%。逐列估计提示词之间的离散程度后，32 列中有 14 列的梯度和平方能量超过离散估计，总离散与总能量之比为 0.926。新实验据此用逐列正部收缩因子调节 FID400 梯度，接着沿用原先的岭预条件、输出扰动 RMS、五个 BF16 步长、原生终步回放和 160 图复筛。不同提示词共用全样本协方差，离散项是启发式惩罚。收缩设计在获得原算法的 160 图分数前登记。[各列实测值](../results/pixart/fullpanel_shrunk_fid400_v1/direction.json) · [冻结设计](../results/pixart/fullpanel_shrunk_fid400_v1/design.json) · [收缩实验代码](../scripts/fid_research/pixart_shrunk_fid.py)

同批捕获还支持对实际 FP4 权重组 E4M3 scale 求导。按类别各取 10 张，实测原始 FID100 为 175.3574。每个非零更新移动一个硬件可表示档位，由 FID100 的实际回放在 0%、1%、10%、100% 四种改动预算中选取。训练成本最多 100 次 VJP 与 300 次非零候选回放，选择后在同一 160 张复评。三种 PixArt 方法共享复评提示词，正式检验需要新的独立面板。[硬件 scale 的设计](../results/pixart/terminal_scale_fid100_v1/design.json) · [梯度和原生回放](../scripts/fid_research/pixart_terminal_scale.py) · [拟合实现](../scripts/fid_research/pixart_scale_fit.py)

FID400 的五个实际步长（−0.2、0、0.2、0.8、2.0）得到 104.9042、104.7300、104.6376、104.2717、103.8117。选择的 2.0 步长使训练 ΔFID 为 −0.9183，其中均值项 +0.0303、协方差尺度项 −0.4089、协方差形状项 −0.5397。逐提示词的权重一阶预测与实际特征位移在 FID 余切上的投影具有 0.695 的 Spearman 相关，权重梯度范数同实际特征位移范数的秩相关为 0.705。对新 160 个提示词，原配置与候选的实测 FID 分别为 157.56417 和 157.56467。均值、尺度、形状的变化分别为 +0.0415、+0.0222、−0.0632。按预登记规则停止这个权重的 800 图确认。[五个原生步长及冻结权重](../results/pixart/fullpanel_up_fid400_v1/fit_selection.json) · [160 图结果](../results/pixart/fullpanel_up_fid400_v1/selection.json) · [训练特征分解](../results/pixart/fullpanel_up_fid400_v1/response_fit.json) · [复筛特征分解](../results/pixart/fullpanel_up_fid400_v1/response_rerank.json)

将两组生成样本数量均衡到每类 16、总数 160，并共用另外 400 个真实参考特征，24 次重叠训练子样本的平均 ΔFID 为 −0.9591，160 图复筛为 −0.0362。改为各自对应的真实图，分别为 −1.1621、+0.0005。不同真实参考的抽样不能解释大部分拟合与复筛差距。复筛时，仅将 FID 一阶导数作用于实际测得的特征位移会预测 −1.0687，而实际变化接近零。我们因此保留原定未晋级记录，另登记以 FID160 在相同五个物理步长中选择的实验。零与 2.0 的分数已经观察过，160 张只用于选步长。其余三步各增加 160 次原生末步回放，若入围则在另 800 张上测普通部署 FID 和延迟。[固定真实参考的转移实验](../results/pixart/fullpanel_up_fid400_v1/panel_transfer.json) · [验证选步长预登记](../results/pixart/validated_fid_step_v1/design.json) · [独立 800 图协议](../results/pixart/validated_fid_step_confirm800_v1/preregistration.json)

## SANA 与 PixArt 的实际验证结果

SANA 的配对 KID 胜者已在原先的 256 张确认提示词上完成实际生成。其注意力增益为 1.0625，FID 为 131.9062，单图中位延迟为 0.8556 秒。直接 FID 和径向校正 FID 共享注意力增益 0.9375，FID 为 133.4572，延迟为 0.8543 秒。原始 SVD32 为 133.0573、0.8551 秒。KID 选择相对直接 FID 选择的 ΔFID 为 −1.5510，八组配对近似 95% 区间 [−3.7802,+0.6782]；相对原始 SVD32 为 −1.1510 [−4.1452,+1.8431]。KID 候选是本次新增的完整 256 图结果，另两臂复用先前的生成记录。已冻结新的 2000 图协议，同时比较 SVD32、I3 和两种选择。验证只复用经过逐行核对的同配置、同种子、同图像缓存。[256 图结果](../results/sana/radius_supervisor_v1/confirmation.json) · [2000 图协议](../results/sana/radius_supervisor_verification2000_v1/protocol.json)

PixArt 的 E4M3 scale 实验中，实际改动 3317、33177、331774 组时，训练 FID100 分别为 174.9237、174.7627、174.6881，原始为 175.3574。大步胜者的原生权重梯度一阶预测为 −1.1572，实际训练 ΔFID 为 −0.6693。复筛 FID160 从 157.5642 到 157.6183，差为 +0.0542，八组配对近似 95% 区间 [−0.1259,+0.2342]。换成统一且独立的 400 张真实参考，生成子样本各取 100 张，训练 ΔFID 为 −0.6034，复筛多次子样本均值为 +0.0890。使用实际 E4M3 档位可以降低训练目标，当前更新未在新提示词上降低 FID。[物理 scale 选择](../results/pixart/terminal_scale_fid100_v1/selection.json) · [样本转移检查](../results/pixart/terminal_scale_fid100_v1/panel_transfer.json)

PixArt rank32 的另一项实验在复筛上实测所有五个物理步长。步长 −0.2、0、0.2、0.8、2.0 的 FID160 依次为 157.5922、157.5642、157.5048、157.5146、157.5647。在训练 FID400 上取胜的是 2.0，以 FID160 选步长则为 0.2。这个 0.0594 的差值用于选参。独立 800 图使用完整普通推理、共享前缀的额外配对试验与独立端到端计时。SVD32、SVD32+GPTQ、既有 I7 和 BF16 的新 5000 图测试也已在看到任何 FID800 分数前登记。[复筛步长与冻结权重](../results/pixart/validated_fid_step_v1/selection.json) · [FID800 协议](../results/pixart/validated_fid_step_confirm800_v1/preregistration.json) · [FID5000 冻结协议](../results/pixart/terminal_fid_final5000_v1/protocol.json)

单卡执行日志记录了 FID400 梯度、五个步长及 FID160 复筛共 30 分 47 秒，SANA 缺失的 256 图、评分和计时共 4 分 55 秒，复用 PixArt 前缀的 E4M3 scale 训练及复筛共 3 分 20 秒。这里的墙钟包含输入校验和评分，单图推理延迟使用专门的同步计时。[工作队列](../scripts/fid_research/direct_stages.bash) · [单图延迟与质量主图](../results/reports/direct_fid/fid_latency.png)

收缩更新在同一 160 张复筛图上得到 FID **157.0886**，普通梯度为 **157.5647**，原始 SVD32 为 **157.5642**。收缩相对原始的 ΔFID 为 −0.4755，八组配对近似 95% 区间 [−1.1539,+0.2029]；相对普通梯度为 −0.4760 [−0.9768,+0.0247]。训练 FID400 则是收缩 104.2843、普通梯度 103.8117。保持相同的 400 张独立真实参考、两端都用 160 个生成样本时，收缩的训练子样本和复筛 ΔFID 分别为 −0.4803、−0.3020。收缩降低了训练集上取得的收益，同时其更新方向在本次复筛上保留了部分收益。800 图普通部署与共享前缀评分检验这一现象是否可以再次复现。[冻结的收缩参数与 FID](../results/pixart/fullpanel_shrunk_fid400_v1/selection.json) · [同前缀全部配对差与区间](../results/pixart/terminal_optimizer_comparison160.json) · [收缩更新的固定参考诊断](../results/pixart/fullpanel_shrunk_fid400_v1/panel_transfer.json)

从仓库根目录，用已有原生权重、清单、缓存和本地 Python 环境运行单卡研究队列。队列每个阶段读取最新的候选完成记录，遇到已有结果继续后续阶段；训练和时间测量共用同一块 RTX 5090。单独复核新方法时，在已完成的 400 个物理梯度上执行以下入口。

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/fid_research/pixart_shrunk_fid.py --prepare
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/fid_research/pixart_shrunk_fid.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/fid_research/pixart_shrunk_confirm.py
```

完整 GPU 队列使用 `bash scripts/fid_research/run_direct_stages.sh`，绘图使用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/fid_research/plot_fid_latency.py`。FID160 的不同候选共享同一组实际前缀，普通部署的 FID800 在端到端重新生成的图像上计算，能够与单图端到端延迟配对进入主图。

权重更新几何给出了一个等幅对照。用 400 条实际末步隐激活的二阶矩计算，普通和收缩的两个冻结 BF16 权重扰动在低秩分支输出处的 RMS 为 0.182371 和 0.182378。两者在这个激活度量下的方向余弦为 0.579。普通更新有 56.87% 的输出扰动能量落在保留的 14 个方向上，收缩更新为 99.97%，余量包含 BF16 舍入。事后按训练 FID 匹配普通步长，0.8 的训练 FID400 为 104.2717，与收缩 2.0 的 104.2843 接近；两者复筛 FID160 分别为 157.5146 和 157.0886。[权重与激活空间中的测量](../results/pixart/fullpanel_shrunk_fid400_v1/update_geometry.json) · [实际步长的特征空间余项](../results/pixart/validated_fid_step_v1/endpoint_curvature.json)

在上述同前缀复筛上，收缩更新的配对 KID 差却为 **+0.00008736**，固定 400 对独立锚点、只对 160 条查询进行八组删组的近似 95% 区间为 [+0.00000312,+0.00017160]。此度量使用三阶多项式核，方向与 FID160 相反。两种度量在本实验中分别记录，800 图仍按预先指定的标准 FID 确认。另将训练贡献按类别均衡二分，在一半重新估计收缩系数，在互补一半上计算相同输出扰动 RMS 对应的一阶 FID 改善。在 512 个随机二分及其交换方向中，普通梯度为正的比例 56.25%，收缩梯度为 73.63%。两半所保留方向的 Jaccard 中位数只有 0.278。这些二分共用原始 FID400 余切和激活基底。[同组 FID、KID 与配对区间](../results/pixart/terminal_optimizer_comparison160.json) · [对半稳定性审计](../results/pixart/fullpanel_shrunk_fid400_v1/split_reproducibility.json)

历史选择器的检验扩展到两模型各三个原生配置，并另加 BF16 质量对照，每模型使用了已有的四组 5000 图。每臂查询 128 图时，FLUX 的配对 KID 在原生三臂上选中对侧 2499 图最佳配置的比例为 74.2%，普通 FID 为 30.5%。FLUX 两折的最佳均为 SVD32，固定 SVD32 的平均代价为零。SANA 两折最佳分别为 I3 与 SVD32，配对 KID 与普通 FID 命中率分别为 25.0% 与 25.8%。这组检查说明小面板监督的价值取决于模型、候选集合以及维持基线这个可用决策。[跨配置的完整结果和命中率](../results/reports/selector_controls/README.md)

还在 100 条已存原生 scale 梯度上检验了同一思路。对 E4M3 实际升降一档的预测改善，用逐坐标梯度离散度降权，在两种规则间严格匹配改动组数。对 128 个类别平衡的二分及其反向，取 1% 的组时，两种规则在互补半集上的平均一阶预测改善分别为 −0.0171、−0.0127；取 10% 时为 −0.0306、−0.0192。两种预算中，降权后的预测改善为正的比例只有 9.0% 和 3.9%。该诊断没有为把同一收缩规则直接移植到独立物理 scale 提供足够依据，当前没有为此增加 GPU 候选。[全部拆分和可表示档位的对照](../results/pixart/terminal_scale_fid100_v1/scale_stability.json)

## PixArt 训练时，哪些图像改变了 FID 给同一张生成图的梯度

从 400 条已生成的训练轨迹取出 20 张固定查询图，每个 MJHQ 类别两张。给它们配上不同的生成同伴，同时从 440 张与训练、复筛均分离的真实图中抽取两个互不相交的参考组。四种交叉组合均重新求完整经验 FID 的导数。下表给出 24 次类别均衡重抽样中，固定查询图的 Inception 特征梯度余弦中位数。每次重抽样内的两组替换样本互不重叠，不同重抽样会重复使用图像。

| 每组生成图 | 每组真实图 | 只更换真实图 | 只更换生成同伴 | 两者都更换 |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 80 | 0.403 | 0.817 | 0.381 |
| 80 | 160 | 0.561 | 0.866 | 0.520 |
| 160 | 80 | 0.386 | 0.901 | 0.370 |
| 160 | 160 | 0.398 | 0.786 | 0.355 |

四组预算下，更换真实参考都比更换生成同伴更容易改变梯度方向。用原收缩权重产生的实际特征位移投影这些梯度，在 80/80 配置下，替换真实图时逐图一阶变化符号的一致比例中位数为 77.5%，替换生成同伴时为 90.0%。这些数值针对训练面板的特征梯度及已实现的端点位移。[物理端点与交叉重抽样](../results/pixart/fid_context_gradient/study.json) · [可复现分析](../scripts/fid_research/pixart_fid_context.py)

为检验参考库大小对实际训练的作用，另从 MJHQ 抽取每类 250 张真实图。选样排除既有 8 份清单中重复的 ID、规范化文本及归档 JPEG 的 CRC/长度，得到独立训练用的 2500×2048 特征库。固定全部 400 张生成图，在这个库中取同样大的两组不相交真实图。每组分别取 400、800、1250 张时，两组 FID 特征梯度之间的余弦中位数依次为 **0.409、0.576、0.679**。原先配对 400 参考和新 2500 参考给出的梯度余弦为 **0.524**。沿实测收缩特征位移的解析方向导数为 −1.094774943，中央差分为 −1.094774941。用新目标重新评估已生成的旧候选，两种优化器均继续选择各自的最大正步长 2.0。更换参考后的重新拟合将重新计算全部 400 个 VJP。[参考库及评分器](../results/fid_protocol/real_fit2500/protocol.json) · [真实端点的训练目标对照](../results/pixart/large_real_shrunk_fid400_v1/objective_response.json)

新实验保持末步原生 NVFP4 层、rank32 上投影、400 个生成提示词、收缩公式、激活度量下的步长预算，以及五个物理候选不变。每次计算损失时，400 张生成图与固定 2500 张真实图共同决定标准经验 FID。该对照也改变了参考图的身份、与生成提示词的配对关系及参考端 CPU/GPU 提取路径。训练前已经登记，冻结一个权重后，先以标准匹配 FID160 复筛。通过时，在相同 800 个独立提示词上实际部署生成，与已冻结的原始 SVD32 及原收缩权重比较。跨参考库不比较绝对训练 FID。[训练设计](../results/pixart/large_real_shrunk_fid400_v1/design.json) · [原生权重训练代码](../scripts/fid_research/pixart_large_real_fit.py) · [独立普通部署协议](../results/pixart/large_real_shrunk_confirm800_v1/preregistration.json)

## PixArt 收缩更新的独立 FID800 与原生部署延迟

400 图拟合和 160 图复筛结束后，权重保持冻结。另取每类 80 个新提示词，各完成 20 步、1024 分辨率的原生推理。收缩在 160 图复筛上取得的 −0.4755 FID 未在 800 图上复现。

| 配置 | FID800 | 相对原始 ΔFID，配对近似 95% 区间 | 单图中位延迟 |
| --- | ---: | --- | ---: |
| 原始原生 SVD32 | 68.2407 | 对照 | 1.5166 s |
| 同一原生轨迹前缀，仅替换末步上投影 | 68.4082 | +0.1674 [+0.0093, +0.3256] | 共用前缀，未独立计时 |
| 末步权重部署后从头生成 | 68.5784 | +0.3376 [−0.2645, +0.9398] | 1.5264 s |

在相同前缀上，均值项变化 +0.0272，协方差项变化 +0.1402。普通部署比原始配置慢 0.65%，通过 5% 成本门槛。两种质量比较的点估计均偏向原始权重，依照预登记规则，本次收缩权重退出 5000 图晋级。固定开发面板普通 FID、径向校正、不随查询更换真实参考、按图像数外推等预测的负方向均未复现，配对 KID 预测的正方向与两次比较一致。该检验只有一组权重。十组删组区间反映本次原生执行下的样本敏感度。[生成和晋级收据](../results/pixart/shrunk_up_confirm800_v1/completion.json) · [完整 FID](../results/pixart/shrunk_up_confirm800_v1/fid.json) · [生成时间](../results/pixart/shrunk_up_confirm800_v1/latency.json) · [冻结预测的逐项复核](../results/pixart/terminal_forecast800/shrunk_FID400_result.json) · [FID–Latency 主图](../results/reports/direct_fid/fid_latency.png)

对同一候选的 800 图进一步拆分，沿完全相同的原生前缀替换上投影，逐图 Inception 特征位移 L2 中位数为 1.389；保持候选权重相同、重新独立运行前缀，位移中位数为 7.763。固定前缀的配对 KID 差为 +0.00005115，固定 400 对锚点的近似 95% 区间 [+0.00001821,+0.00008408]。普通部署的配对 KID 为 +0.00003949，区间跨零。类别与当前交替执行先后次序重合；这里没有独立的执行顺序处理效应估计。[特征位移、同批与锚定 KID](../results/pixart/shrunk_up_confirm800_v1/execution_dispersion.json)

从这 800 组共享前缀中按类别均衡重取 48 组 160 图，平均 ΔFID160 为 +0.1881，其中 9 组低于零，全部高于原先开发面板的 −0.4755。将真实参考统一固定为同一批 2500 张，原开发集为 −0.2206，独立集的 160 图子样本平均为 +0.1405，完整 800 图为 +0.1447。把 800 图的打分样本数降回 160 并未重现原开发收益。48 个子集之间存在样本重叠，分位数用于描述重抽样的敏感度。[样本数及真实参考控制](../results/pixart/shrunk_up_confirm800_v1/sample_size_transfer.json)

在 FLUX.1-schnell 和 SANA-1.6B 上复用了各五组、每组 128 张已经物理生成的查询图。把标准 FID 的真实参考换成训练专用的 2500 张后，FLUX 仍选注意力 0.9375、前馈 1.0；SANA 从注意力 0.9375、前馈 1.0 改选注意力 1.0、前馈 1.0625。SANA 新选择较零更新的训练 ΔFID 为 −1.5483。将真实参考重新分成每组 400 张的独立两半，24 次重复所得 48 组全部选择该前馈增益。查询生成图在所有比较中完全相同。SANA 为这个新选中的物理配置补充同协议的独立 FID256 和延迟。[各臂实测与参考子样本](../results/reports/gain_real_reference/selectors.json) · [对照与独立部署协议](../results/sana/large_real_supervisor_confirm256_v1/protocol.json)

SANA 的前馈增益候选已在相同 256 个留出提示词上从头生成。下表四个配置采用同一次独立交替测速，每种配置预热 3 次、计时 10 次。已有三个对照沿用同一 256 图面板上的生成特征，全部原始图像及特征哈希已复核。

| 训练时的选择规则 | 注意力 / FF 增益 | 标准 FID256 | 本轮中位秒/图 |
| --- | --- | ---: | ---: |
| 原始 SVD32 | 1.0 / 1.0 | 133.0573 | 0.9121 |
| 128 生成 / 128 匹配真实的 FID | 0.9375 / 1.0 | 133.4572 | 0.9089 |
| 配对 KID | 1.0625 / 1.0 | 131.9062 | 0.9147 |
| 128 生成 / 2500 独立真实的 FID | 1.0 / 1.0625 | 133.4145 | 0.9154 |

扩大真实参考库的候选，相对原始 SVD32 的 ΔFID256 为 +0.3572 [−2.6005,+3.3149]，相对匹配参考 FID 选择为 −0.0428 [−1.6645,+1.5790]，相对 KID 选择为 +1.5083 [−0.5642,+3.5807]。括号是 8 组配对删组近似 95% 区间。该候选在训练参考重抽样中选择稳定，这一稳定性在本次留出集上没有转化为优于 SVD32 的点估计。[冻结结果、三个配对比较与时间记录](../results/sana/large_real_supervisor_confirm256_v1/confirmation.json)

在相同 400 条原生轨迹上重新求导之后，两种参考库给出的 Inception 特征梯度余弦为 0.524，反传到同一 1152×32 原生上投影后，求和梯度的余弦为 0.863。逐图物理梯度余弦的第 10、50、90 百分位分别为 0.223、0.727、0.924。两个收缩器各保留 14 个激活方向，但交集仅有 7 个。经预条件和收缩，在激活二阶矩度量下的单位更新方向余弦为 0.366。比较时全部 400 个输入捕获、原始权重、逐图低秩激活二阶矩一致。[特征梯度到实际参数更新的对照](../results/pixart/large_real_shrunk_fid400_v1/weight_gradient_transfer.json)

大参考库 FID 的实际最优训练步长为 2.0，训练 FID 从 90.4900 降至 90.0717。同权重的匹配参考训练 FID400 从 104.7300 降至 104.4355。冻结后，匹配 FID160 从 157.5642 变为 157.5724，差值 +0.0083 [−0.3606,+0.3771]。相对用 400 张匹配真实图训练的收缩版本，差值 +0.4838 [+0.0022,+0.9654]。本次 FID160 门槛未通过，单独的普通 FID800 阶段生成零张新图。已登记等预算 FID 和标准三次核 KID 训练的另一项比较，采用二者训练损失各自选出的物理权重，使用独立于该 800 图清单的 400 个验证提示词。[大参考库权重与验证对照](../results/pixart/large_real_shrunk_fid400_v1/selection.json) · [三臂前缀与部署协议](../results/pixart/large_real_fid_kid_confirm400_v1/protocol.json)

用原先留出的 8 个 QDiff 校准提示词检验末步层的量化误差。每个提示词保留第 20 步的 13 个输入 token，与 BF16 原始层在相同输入上的输出比较。所有候选共享实际 Nunchaku 产生的激活码、E4M3 scale 和低秩下投影。原始 SVD32 的 MSE 为 0.03197，匹配参考的普通/收缩 FID 更新分别为 0.06842/0.08724，大参考库收缩更新为 0.06554。以这 104 个 token 计算，重建 MSE 对原生上投影的局部梯度与两种完整 FID400 物理梯度的余弦分别为 0.0002、−0.0124。另取其中一个提示词的末步完整 8192 个 CFG token，两余弦分别为 −0.0168、−0.0274。激活量化相对 L2 分别为 9.19%、9.15%。这些角度比较来自不同图像来源的两个损失，局部测量只覆盖最后一个 FF 输出层。[原生误差与梯度方向](../results/pixart/terminal_teacher_error/fid_updates.json) · [可复现硬件测量](../scripts/fid_research/pixart_teacher_error.py)

在完全相同的 400 张生成图和 2500 张真实图上，标准三次核 KID 与 FID 对生成特征的梯度余弦仅为 0.1581。将两种损失用于重评此前匹配 FID 训练的五个实际步长，普通梯度线和收缩梯度线均出现同一分歧：FID 选 2.0，标准 KID 选 0。KID 训练使用所有非对角组内核项和全部跨组核项，拟合与选步长均用标准 KID。新实验对两种损失给出相同 400 次物理 VJP、相同的 5 个步长、同一原生层以及相同的激活预条件和收缩方法，主要评测终点为两种训练赢家在新的 400 条共享原生前缀上的标准 FID 差。[实际候选重评与可微损失](../results/pixart/large_real_shrunk_kid400_v1/objective_response.json) · [KID 拟合](../scripts/fid_research/pixart_large_real_kid_fit.py)

相同新参考库下，标准 FID 和标准 KID 反传到物理上投影的总梯度余弦为 0.465。经过相同激活预条件与收缩后，两种更新在输出激活度量下的方向余弦为 0.232。以一个单位步长的一阶预测计算，FID 方向使 FID 和 KID 分别变化 −0.4671、−0.00001404；KID 方向的相应预测为 −0.1036、−0.00018864。两者在原点均存在共同的一阶下降分量，实际离散舍入及有限步长后的指标仍需重放测量。[交叉目标的物理梯度与方向导数](../results/pixart/large_real_objective_geometry/joint.json)

## 同预算 FID 与 KID 如何选择原生权重

在相同的 400 条 PixArt-Σ 轨迹和 2500 张真实参考图上，标准三次核 KID 选中了步长 2.0。训练 KID 从 0.00189515 降至 0.00175398。同一训练面板上的标准 FID 在步长 0.8 为 90.4244，在步长 2.0 为 90.5262，原始值为 90.4900。FID 自己训练的方向也选择步长 2.0，达到 90.0717。两种损失既给出了不同的参数方向，也对同一方向的有限步长给出了不同排序。[五个 KID 训练步长](../results/pixart/large_real_shrunk_kid400_v1/fit_selection.json) · [五个 FID 训练步长](../results/pixart/large_real_shrunk_fid400_v1/fit_selection.json)

冻结后，在同一批 160 条开发前缀上，SVD32、FID 训练及 KID 训练分别得到 157.5642、157.5724、157.8124。KID 训练减 FID 训练为 +0.2400，配对近似 95% 区间为 [−0.4300,+0.9100]。独立 400 图比较已提前锁定两组训练赢家，符合开发门槛与否都进入这个比较。[开发集配对结果](../results/pixart/large_real_shrunk_kid400_v1/comparison_to_large_fid160.json) · [独立协议](../results/pixart/large_real_fid_kid_confirm400_v1/protocol.json)

两种训练共用 560 条已捕获的基线轨迹与同一份真实特征库。每种实际写入 400 个物理 VJP 和 1760 个候选图像特征，后者来自 4 个非零步长各 400 次的末步重放及冻结赢家的 160 次开发重放。从队列阶段开始到结果落盘，FID 耗时 735.84 秒，KID 耗时 739.36 秒。两数包含模型载入和评分，均未计入先前的共享数据准备、独立确认及部署测速。[队列时间戳](../artifacts/logs/direct_research.log)

独立 400 图普通部署结果如下。各臂使用相同提示词和种子从头生成，计时独立于评分。共享前缀另取一次原生 SVD32 轨迹，在同一个已实现的第 20 步输入上分别应用每组冻结权重。

| 原生上投影 | 共享前缀 FID400 | 普通部署 FID400 | 普通部署相对 SVD32 的 ΔFID [约 95% 区间] | 中位秒/图 |
| --- | ---: | ---: | ---: | ---: |
| SVD32 | 104.1001 | 103.6779 | 对照 | 1.5112 |
| FID 训练 | 104.2326 | 104.5194 | +0.8415 [−0.2239,+1.9070] | 1.5172 |
| KID 训练 | 104.3569 | 104.1499 | +0.4720 [−0.6724,+1.6164] | 1.5204 |

预登记主比较为共享前缀下 KID 训练减 FID 训练，ΔFID 为 +0.1243 [−0.1851,+0.4338]。普通部署下同一比较为 −0.3696 [−1.5443,+0.8052]。两种执行方式均未分辨出两种训练目标之间的优劣。共享前缀的 KID 训练相对 SVD32 为 +0.2569 [+0.1074,+0.4063]。[六组配对差与分项](../results/pixart/large_real_fid_kid_confirm400_v1/fid.json) · [交替测速](../results/pixart/large_real_fid_kid_confirm400_v1/latency.json)

在上述独立图像上沿用训练时的 2500 张参考，再分别检查训练目标。共享前缀下，FID 训练相对 SVD32 的原目标差为 +0.04088 [−0.14162,+0.22337]，KID 训练的原目标差为 +0.00006469 [+0.00000897,+0.00012040]。这一次训练收益的消失，在参考库和评分公式均固定时也能观测到。普通部署 KID 的相应差为 −0.00002060 [−0.00035282,+0.00031162]，区间较宽。[同目标留出测量](../results/pixart/large_real_fid_kid_confirm400_v1/objective_transfer.json) · [复算代码](../scripts/fid_research/pixart_objective_transfer400.py)

为限制大参考库 FID 更新造成的局部失真，在 8 个训练提示词的 2080 个激活行上估计了原生低秩隐激活的二阶矩和相对 BF16 输出的残差。以二者构成的正则二次重建误差为约束，最大化实际 FID400 梯度预测的下降。在 BF16 权重舍入后，半步符合训练约束，训练重建 MSE 从 0.04394 降至 0.04078。对另外 8 个提示词的末步，原始、半步和先前无约束 FID 更新的 MSE 为 0.03197、0.03914、0.06554。半步减小了无约束更新造成的损失，仍高于原始值。冻结半步的实际图像重放以 FID/KID 分别评分。[物理层实验](../results/pixart/terminal_reconstruction_ellipsoid_v1/diagnostic.json) · [图像评分协议](../results/pixart/terminal_reconstruction_ellipsoid_v1/image_replay/design.json)

实际生成图像上，半步令固定参考训练 FID 由 90.4900 降至 90.3054，匹配参考训练 FID 由 104.7300 降至 104.5967。匹配开发 FID160 由 157.5642 降至 157.5195，Δ 为 −0.04464 [−0.40638,+0.31709]，匹配开发 KID 差为 +0.0000076。按冻结规则，半步进入上述 400 条独立提示词的普通部署对照。[拟合与开发的实际图像评分](../results/pixart/terminal_reconstruction_ellipsoid_v1/image_replay/scores.json) · [晋级和部署协议](../results/pixart/terminal_reconstruction_ellipsoid_v1/ordinary_confirm400/protocol.json)

该半步独立普通部署的 FID400 为 **104.1303**，相对同一面板既有的 SVD32 为 **+0.4524 [−0.6401,+1.5449]**。相对无约束 FID 更新为 −0.3891 [−1.5626,+0.7843]，相对 KID 更新为 −0.0196 [−1.1736,+1.1345]。同次交替计时中，SVD32 与约束半步分别为 1.5240、1.5366 秒/图。局部约束降低了训练损失并通过了开发复筛，独立部署点估计仍落后 SVD32，因此这一权重不进入 5000 图终评。[新生成的 400 图配对结果](../results/pixart/terminal_reconstruction_ellipsoid_v1/ordinary_confirm400/fid.json) · [同轮部署测速](../results/pixart/terminal_reconstruction_ellipsoid_v1/ordinary_confirm400/latency.json)

## 原生 E4M3 scale 的更新自由度

在 PixArt 末步 FF 输出层，相邻 16 个输入权重共用一个 E4M3 微缩放因子，每个输出通道有 288 个因子。原有方法按实际相邻 E4M3 档位和逐因子 FID 梯度分别选择升降。新的约束让同一输出通道内的因子共享升降方向，仍按每个因子的实际相邻档位写回。只用一半提示词选择方向和要更新的通道，再用另一半的物理 FID 梯度预测这个更新。比较双方每次改动相同数量的 scale。[实现及档位定义](../scripts/fid_research/pixart_tied_scale_transfer.py)

100 条轨迹按类别均衡二分 32 次，每次交换拟合侧和评分侧。下表的“预测下降”是另一半 VJP 贡献在拟合侧权重更新方向上的负内积，正值有利。两半共享完整 FID100 的特征梯度，且不同划分重叠。

| 预算 | 实际改动因子数 | 逐因子预测下降均值 | 共享方向预测下降均值 | 逐因子 / 共享方向预测改善次数 |
| --- | ---: | ---: | ---: | ---: |
| 约 1% | 3168 | −0.01176 | −0.00325 | 3 / 22，均为 64 次中 |
| 约 10% | 33119–33120 | −0.02196 | +0.00342 | 1 / 44，均为 64 次中 |
| 全部可选 | 322270–329471 | −0.02507 | +0.00259 | 0 / 42，均为 64 次中 |

10% 预算下，拟合侧的预测下降中位数则是逐因子 0.7152、共享方向 0.0851。减少选择自由度使拟合侧的最优预测变小，互补半集的预测符号更稳定。是否改善生成图像由实际原生重放和独立标准 FID 决定。[逐次划分与等字节对照](../results/pixart/terminal_scale_fid100_v1/tied_scale_transfer.json)

## 生成样本对协方差监督的影响

在与研究面板排重的既有 5000 张真实图上估计 Inception 特征的 PCA 基底，保留全部 2048 维，将连续 16 个主成分组成一组。监督保留完整均值距离及每个组内的高斯协方差 Fréchet 距离。5000 张真实图仅参与估计基底，实际损失的真实参考仍是 2500 张。400 个生成样本给出的分组与标准 FID 特征梯度余弦为 0.274。在既有大参考 FID 更新方向上，分组损失选中的实际步长为 0.8，标准 FID 选中 2.0。[实际曲线和有限差分核验](../results/pixart/block_fid_response_v1/response.json)

固定 20 个查询提示词，用两组不相交的 190 个生成同伴和两组不相交的 1250 张真实图计算四种组合。八次均衡重抽样中，仅替换真实参考时，标准与分组特征梯度的余弦中位数为 0.782、0.877。仅替换生成同伴时，两者为 0.762、0.381，同时替换则为 0.591、0.262。依据这次实验，分组削弱了对真实参考的敏感性，却增加了对生成样本的敏感性。暂缓为这个 PixArt 目标做新的 GPU 拟合。[交叉重抽样程序](../scripts/fid_research/pixart_block_fid_response.py)

进一步固定全部 2500 张真实参考，并使用相同提示词、种子、SVD32 权重的两次实际生成，区分换提示词和重跑原生轨迹的影响。固定的 20 个查询在两次生成间的 RGB 平均绝对差中位数为 13.52/255。在 210 图条件下，只替换 190 个同伴的重复轨迹，查询梯度余弦中位数为 0.912；只替换查询自身的重复轨迹为 0.783；改用另一组提示词作为同伴为 0.731。特征比较包含缓存提取时批量 1 和批量 8 的差别，RGB 差直接来自实际图像。往 400 条可变训练轨迹中加入 400 条冻结轨迹，再计算标准 FID，对 400 条可变轨迹的梯度范数降到原来的 45.0%，方向余弦为 0.779。对四组已有原生步长，新增冻结样本均未改变 FID 选出的步长。[梯度、实测步长及生成证据](../results/pixart/generated_context_v1/study.json)

将相同组宽用于另两个模型的历史选择器，每折用独立的 1499 对基线与真实特征估计 PCA，三个原生候选各查询 128 图，以对侧 2499 图的标准 FID 为目标。FLUX.1-schnell 的普通 FID、分组 FID、配对 KID 选中最佳配置的比例为 30.5%、53.9%、74.2%，两折最佳均为 SVD32。SANA 的相应比例为 25.8%、25.0%、25.0%，分组 FID 的平均留出代价为 0.1734，高于普通 FID 的 0.1509。此处以已完成的历史数据比较对三个候选的排序。[FLUX 重抽样](../results/reports/block_fid128/flux.json) · [SANA 重抽样](../results/reports/block_fid128/sana.json)

## PixArt 精度范围与有效文本 token

同一批 400 个独立提示词、同一组真实参考、20 步普通部署，新增两个精度对照。前三组沿用已冻结的生成特征，后两组各从头生成 400 张。五组在本轮重新交替计时，每种配置预热 3 次、计时 10 次。K/V 对照沿用自定义 SVD32 权重构造，仅保护范围与 SVDQuant 论文一致。

| 配置 | 原生 NVFP4 投影数 / 目标投影数 | FID400 ↓ | 中位秒/图 ↓ |
| --- | ---: | ---: | ---: |
| 自定义 SVD32 | 280/280 | 103.6779 | 1.5349 |
| 末步 FID 训练 | 280/280 | 104.5194 | 1.5276 |
| 末步 KID 训练 | 280/280 | 104.1499 | 1.5256 |
| 全 BF16 | 0/280 | 103.6283 | 2.0350 |
| 自定义 SVD32，文本 K/V 保留 BF16 | 224/280 | 102.5389 | 1.5295 |

保留文本 K/V 相对全部量化的 SVD32，ΔFID400 为 −1.1390，十组配对删组近似 95% 区间为 [−2.8605,+0.5826]。它比全 BF16 快 1.331 倍。末步 FID 与 KID 训练相对文本 K/V 对照的差分别为 +1.9805 [+0.1115,+3.8495] 和 +1.6109 [+0.4121,+2.8098]。区间按单项比较计算，反映当前固定种子的提示词敏感度。[五组分数与差值](../results/pixart/fid_kid_scope_baselines400_v1/comparison.json) · [同轮计时](../results/pixart/fid_kid_scope_baselines400_v1/latency.json) · [主图](../results/reports/direct_fid/fid_latency_main.png)

在这个面板另存的两次 SVD32 原生生成间，单图 Inception 位移 L2 中位数为 7.54。沿相同末步输入替换 FID 或 KID 训练权重，位移中位数分别为 1.29 和 1.18。逐提示词随机交换同一 SVD32 已实现的两张输出，128 对互补分组的 ΔFID400 均方根为 0.564，对称中央 95% 范围为 [−1.121,+1.121]。该范围以这两次生成和这组参考为条件。类别内随机化的执行次序进入十折预测后，对逐图位移和 FID 贡献均未降低预测误差。[普通部署的重复波动](../results/pixart/large_real_fid_kid_confirm400_v1/native_order_noise.json)

旧档案在每块、每步从展平的 600 个文本位置抽取 13 行。8 条校准文本和另 8 条留出文本在正提示分支的有效长度为 11–21，抽样最早落在该分支的位置 49，全部错过。每条记录只覆盖无条件分支第 0 个有效 token，多个去噪步重复相同的文本输入。利用保存的掩码、T5 embedding 和教师 caption projection 恢复有效 token，在原有抽取位置与档案相比，逐提示词相对 L2 为 0.000087–0.000989。[抽样与输入验证](../results/pixart/text_kv_mask_diagnostic_v1/diagnostic.json)

用 CPU 解码权重近似计算 28 块的注意力，固定 8 条留出文本和教师 Q 输入，只量化 V 或只量化 K 的正提示注意力输出 MSE 分别为 1.54×10⁻⁶ 和 0.758×10⁻⁶。用另一组 8 条文本、同样 104 个 token 样本做带正则的上投影拟合，有效 token 拟合优于旧采样拟合，仍比未修改 SVD32 的留出注意力输出 MSE 高 31.9%。原生实验将文本覆盖提高到 250 个拟合提示词，另用 60 条诊断，写回现有 rank32 上投影。五种 K/V 步长由 200 张实际生成图的普通 FID 选择，预留另 800 个提示词与原始 SVD32 及 K/V 保留 BF16 的对照比较。800 个提示词排除了所有既有注册面板、历史搜索和终评、2500 张训练参考的身份、规范化文本及 JPEG 字节重复。[逐块掩码实验代码](../scripts/fid_research/pixart_text_kv_mask.py) · [独立登记](../results/pixart/masked_kv_fid_v1/protocol.json)

## 用局部高斯距离选择已有权重

在两模型各三组历史原生配置上核验 FID 的局部二阶近似。完整 2048 维均值项，加上真实特征协方差前 64 个特征方向上的二阶矩项。投影后按 1/[2(λᵢ+λⱼ)] 衡量二阶矩变化，拟合基底和估计基线矩均使用 1499 对锚点。相对基线的查询差使用成对生成特征，二次项去除自身乘积。两折对侧各 2499 张图的标准 FID 给出目标排序。每折重抽 64 个重叠查询子集，属于在已知历史数据上的测量。[计算与公式](../scripts/fid_research/local_bures_kernel.py) · [议定抽样与复算](../scripts/fid_research/selector_local_bures.py)

| 每种配置查询 128 张 | 普通 FID 选择的额外 FID ↓ | 配对 KID | 局部二阶近似 | 总取 SVD32 |
| --- | ---: | ---: | ---: | ---: |
| FLUX.1-schnell | 0.1611 | 0.0353 | 0.1067 | 0.0000 |
| SANA-1.6B | 0.1509 | 0.1601 | 0.1434 | 0.1777 |

表中的额外 FID 是每次选择的配置与该折真实最佳配置之间的标准 FID 差。schnell 两折的最佳均为 SVD32。将该目标应用于两模型原来各五组实际运行的增益参数，schnell 选择原始增益，SANA 选择注意力 0.9375、前馈 1.0。两者均与已有物理点重合，已经登记的 2000 图验证可衡量它们的表现。[schnell 历史结果](../results/reports/local_bures/flux.json) · [SANA 历史结果](../results/reports/local_bures/sana.json) · [五组增益的实际选择分数](../results/reports/local_bures/gain_selection.json)

250 条拟合文本的正向有效 token 总数为 11,166，60 条诊断文本为 3,462。每条文本的两个 CFG 分支分别占一半拟合权重，在分支内按有效 token 等权。这样同一条长提示词不会单凭长度主导拟合；空负提示词仍会占一半总权重。两组文本均与 FID200 搜索及 FID800 确认清单排重。[冻结校准及掩码统计](../results/pixart/text_kv_fid_v1/calibration/protocol.json) · [原生权重拟合](../scripts/fid_research/pixart_text_kv_calibrate.py) · [普通部署搜索与确认](../scripts/fid_research/pixart_kv_fid_search.py)

旧校准中的空负提示词只有一个有效 token，沿该分支替换 K 在 CPU 注意力计算中的影响为零。28 块各自用一个向量修正空分支的 V 偏置，模拟误差下降 99.996%。向正条件分支施加相同偏置，留出误差反而增加 53.3%。这组模拟测量提示应区分 CFG 两个分支。所列 63 KiB 为 28×1152 个 BF16 向量的数据量，当前没有这种常量替换的部署 FID 或延迟。[注意力误差及偏置对照](../results/pixart/text_kv_mask_diagnostic_v1/value_bias.json)

在相同的 60 条独立文本上，以 10、40、100、250 个类别均衡的嵌套训练提示词，比较同一掩码、岭系数和 BF16 舍入下的拟合方向。CPU 解码参考中，10 个训练提示词使正条件 K/V 输出 MSE 分别升高 7.27% 和 10.22%；40 个时两者已低于 SVD32；250 个时分别降低 5.14% 和 4.98%。最后一组对每个 K/V 家族的 28 个块和 60 个留出提示词分别求平均，改善覆盖 28/28 个块和 60/60 条提示。负分支对应同一空 token，250 个时 K 误差升高 0.27%、V 降低 0.24%。这是低秩上投影的局部输出误差，FID200 仍须由正式生成选择步长。[逐提示、逐块及不同训练规模](../results/pixart/text_kv_mask_diagnostic_v1/learning_curve250.json)

在同样 250 条训练、60 条留出文本上，再将每种拟合固定为每提示 13 个位置，保持提示词权重、正负分支各半、岭系数以及所有量化权重相同。复用原展平采样位置使留出正条件 K、V 的 MSE 比 SVD32 分别升高 7.85% 和 13.36%。保留原来的两分支位置数量，仅将位置限制在掩码内，K、V 的 MSE 分别降低 3.52% 和 3.11%。将 13 个位置再分配为一个空负 token 和 12 个有效正 token，则分别降低 4.55% 和 4.31%。此处训练行数完全相同，结果来自 CPU 解码权重。短提示词在等预算采样时允许重复有效 token。[等预算 250 条提示词的每层留出误差](../results/pixart/text_kv_mask_diagnostic_v1/matched_budget250.json) · [采样与评分](../scripts/fid_research/pixart_text_kv_budget.py)

## FLUX.1-dev 的 50 步直接搜索

RTX 5090 上，官方 Nunchaku 原生 NVFP4 在 1024 分辨率、guidance 3.5、512 个文本 token、50 步下完成第一组 128 图搜索生成。单位增益的训练 FID128 为 170.1502，其中均值项 3.6745、协方差项 166.4757。该点作为两族 rank32 上投影增益搜索的原点，独立 FID256 另外生成和计分。[原点的生成与分数](../results/flux_dev/direct_fid_gains_v1/official/search/a1.000000000_f1.000000000/fid.json) · [冻结目标](../results/flux_dev/direct_fid_gains_v1/design.json)

## 相同生成预算下的 FID 查询分配

在上述两模型各三组原生权重的历史图像上，固定每次选参可生成 384 张图。均分方案给每种配置 128 张。分阶段方案先给每种配置 64 张，按标准 FID 淘汰一组，将余下两组各增至 160 张。每次抽样共用相同顺序的提示词，统一以对侧 2499 张图的标准 FID 衡量选择代价。schnell 的平均额外 FID 从均分的 0.1611 变为分阶段的 0.1757，SANA 从 0.1509 变为 0.1614。首阶段错误淘汰最终最佳配置的频率分别为 32.0% 和 35.9%。设定末位与次末位差超过 2.365 个配对删组标准误才淘汰，实际触发率仅为 0% 和 1.6%。在当前原生候选的效应量下，保留相等样本数有实验依据。上述重抽样均在已知历史结果上进行，各次抽样存在样本重叠。[逐次分配与选择代码](../scripts/fid_research/fid_query_allocation.py) · [schnell](../results/reports/fid_query_allocation/flux.json) · [SANA](../results/reports/fid_query_allocation/sana.json)

FLUX.1-dev 首个非单位候选把所有注意力 rank32 上投影增益从 1.0 降到 0.9375，训练 FID128 上升到 179.2292，Δ 为 +9.0790 [近似 95% 区间 +2.0996,+16.0584]。schnell 的 4 步自定义 SVD32 在完全相同的提示词与真实参考上，该增益的 ΔFID128 为 −1.3343 [−9.9963,+7.3278]。架构变体、基础权重、步数、guidance 及文本编码设置随部署一同改变。这两个查询点不构成独立确认或最终增益选择。[跨部署的两个物理点](../results/flux_dev/attention_probe_transfer128.json)

PixArt 掩码校准已在 RTX 5090 上实际运行。20 步普通轨迹核验了每一步的 56 个 K/V 输入与 28 个注意力掩码，随后在原生打包输入上完成 250 条文本的拟合并冻结 56 组 BF16 上投影。60 条独立诊断文本上，正条件原生 K 的逐层平均 MSE 从 0.00082530 降至 0.00078289，V 从 0.00057944 降至 0.00055056。空负提示词 K 从 2.030×10⁻⁶ 变为 2.034×10⁻⁶，V 从 0.7865×10⁻⁶ 变为 0.7846×10⁻⁶。随后在普通完整生成轨迹上比较五个候选的 FID200。[原生运行与每层独立 MSE](../results/pixart/text_kv_fid_v1/calibration/completion.json) · [冻结的打包前上投影参数](../results/pixart/text_kv_fid_v1/calibration/weights.safetensors)

文本 K/V 终评以相同的 5000 个新提示词比较三组普通部署。准入条件为 FID200 选中与原始 SVD32 不同的物理权重，独立 FID800 的点估计低于 SVD32，且同轮中位延迟不超过其 1.05 倍。终评协议于 06:52:48 登记，当时有 77/200 条搜索提示词的生成收据，尚无 FID200 分数或冻结赢家。FID800 和最终图像均在此后生成。[终评协议与登记时点](../results/pixart/masked_kv_final5000_v1/protocol.json)

SANA-1.6B 的 40 个文本 K/V 投影也使用了每步从两支共 600 个位置均匀取 13 行的旧档案。8 条拟合文本共有 100 个有效正向 token，另 8 条留出文本共有 97 个。两批的实际抽取分别都只覆盖了 8 个空负分支有效 token，覆盖的正向有效 token 均为零。40 个投影的采样输入逐值相同，每条文本在 20 步间也逐值相同。利用对应 Gemma embedding、SANA caption projection 和 RMSNorm 在 CPU 重建原采样位置，相对 L2 最大为 0.000866。这次只检验了校准档案覆盖。[SANA 逐提示与逐层核验](../results/sana/text_kv_mask_diagnostic_v1/coverage.json) · [复算程序](../scripts/fid_research/sana_text_mask_coverage.py)

在 SANA 和 schnell 已完成的三个原生量化配置上，另检验了能否通过选择更有代表性的提示词提高 FID 选参效率。每次每种配置查询相同 128 个位置，按 128 对匹配图像的普通 FID 选参，再以对侧 2499 张图的标准 FID 计算选中配置距最佳配置的差。在 1000 张已知真实参考的前 32 个主轴上递归按中位数二分为 128 组，用等包含概率的系统抽样选取提示词。两折各重抽 64 次，真实参考特征均值的平方误差随分层从 1.413 降至 1.168。SANA 的平均选择代价从简单随机抽样的 0.128 升到 0.173，schnell 从 0.155 变为 0.152。各次抽样有重叠，两模型共用提示词。可见这批真实特征的覆盖程度提高，独立选参代价没有一致下降，正式生成清单继续沿用原登记。[抽样与重算代码](../scripts/fid_research/fid_prompt_sampling.py) · [SANA 逐次选择](../results/reports/fid_prompt_sampling/sana.json) · [schnell 逐次选择](../results/reports/fid_prompt_sampling/flux.json)

## 掩码 K/V 修正的五点 FID 搜索

200 个提示词、每种配置各自从头生成一张 1024 图。相对同轮 SVD32 的 FID200 145.0930，只改 K 为 145.5450，只改 V 为 144.6574，两者均施加完整修正为 145.8975，两者各施加半幅为 142.9620。由最低搜索 FID 选出半幅。原生局部拟合墙钟 19.1 秒，五点搜索从启动到完成 1655.5 秒（1000 次完整生成及评分），独立验证另计。200 个提示词的 CPU 解码局部误差都随 K-only、V-only 更新降低，但降幅与各提示词对配对 FID 改善贡献的 Spearman 相关只有 −0.0266、+0.0180。[选参结果](../results/pixart/masked_kv_fid_v1/selection.json) · [逐条关联与预登记](../results/pixart/masked_kv_fid200_prompt_association_v1/result.json)

将这批提示词随机分成类别均衡且互补的两半，100 条选参时有 112/128 次仍选中半幅，对侧 100 条的实际平均改善 2.106 FID。重复划分共用同一批图像。同权原生基线在这 200 个固定种子上的第二次生成与第一次均存在像素差异。保留实际生成和原执行次序，在五臂无差异假设下按原实验随机化结构重派标签，观测到的 2.131 改善对应尾部比例为 0.101。半幅权重及三组普通部署比较均已冻结。[对侧重抽样](../results/pixart/masked_kv_fid200_selection_stability_v1/result.json) · [原生重复波动与五臂选择](PIXART_FID200_REPEAT.md)

已登记独立的全去噪轨迹求导实验，以半幅增益为初值。40 条新轨迹对 2500 个独立真实特征的 FID 提供同一组图像梯度。沿完整 20 步和仅末步反传，分别更新同一对 K/V 增益。每种方法在另外 100 条提示词上按实际 FID 选步长，用另 400 条做普通部署比较。训练与搜索使用固定的下投影累加顺序。PixArt 的固定顺序复现性、实际显存和梯度首先由单图现场验证。[新面板与选择规则](../results/pixart/trajectory_gain_fid_v1/protocol.json)

搜索选中的半幅已导出为可由普通原生加载器直接读取的 280 层校准状态。56 个打包上投影的联合哈希与搜索执行记录一致。可在设置 `PYTHONPATH=src:scripts:vendor/deepcompressor` 后运行 `.venv/bin/python scripts/fid_research/export_pixart_kv.py` 重建。[完整原生权重](../artifacts/calibration/pixart/fid_kv_grid) · [导出身份](../artifacts/calibration/pixart/fid_kv_grid/export.json)

FID200 中，半幅权重相对原始 SVD32 的 −2.1310 可拆为特征均值项 −0.0669、协方差径向项 −1.0073 和归一化协方差重叠项 −1.0567。用另 1000 对原始 SVD32/真实图估计协方差重叠来修正径向项，得到对 FID800 差值的预测 −1.5185。另在这 200 对查询图上加入同一组 600 对基线/真实特征，把只改变 200/800 样本的 FID 改变量乘四，八次背景抽样的均值预测为 −1.5376。后者是对所有图像都更新时的一阶外推。两者都保留了先在 200 条查询上挑选赢家的偏差。预测在独立集生成 308/800 条、还没有独立图像特征时冻结。[预测、协方差分解与抽样记录](../results/pixart/masked_kv_fid_forecast800/forecast.json)

## PixArt 半幅 K/V 的独立 800 图普通部署

从头生成三组共 2400 张图，单卡阶段耗时 68 分钟，包含新文本编码和独立计时。半幅 K/V 为 67.2292 FID、1.5261 秒/图，原始 SVD32 为 67.3460、1.5328 秒/图，保护文本 K/V 的 SVD32 为 67.9357、1.5213 秒/图。半幅减原始 ΔFID 为 −0.1168，十组配对删组近似 95% 区间 [−1.0473,+0.8138]。半幅减保护文本 K/V 为 −0.7065 [−1.6401,+0.2272]。两个区间均跨零。相对原始的中位延迟比为 0.9956。实际点估计达到已登记的 5000 图准入条件，三组终评身份已冻结。搜索 FID200 直接外推、径向修正和共用背景外推的绝对误差分别为 2.014、1.402、1.421 FID。[独立 FID、时间和配对区间](../results/pixart/masked_kv_fid_v1/confirmation.json) · [已冻结的终评权重与对照](../results/pixart/masked_kv_final5000_v1/selection.json) · [预测核验](../results/pixart/masked_kv_fid_forecast800/outcome.json) · [部署主图](../results/reports/direct_fid/fid_latency_main.png)

## 全轨迹梯度与实际物理扰动的单图试验

RTX 5090 已完成 1024 分辨率下的 20 步双增益反传。下投影使用固定累加顺序后，单条实际轨迹两次生成的 RGB 与最终 latent 均逐值相等。20 个去噪步重算预测相对 L2 均为零，PyTorch 峰值分配 8.96 GiB。本次接口实验使用一张图的 Inception 特征线性读出。全轨迹直通估计给出的 K、V 导数为 (+0.2984, −0.6038)，仅末步为 (+0.0020, +0.0008)。在相同种子的四个实际物理增益点（各轴 ±0.125）完整重新生成后，中心割线为 (−1.6076, +3.8960)。即使前向重放精确，单图这两个坐标的直通导数符号均与有限扰动相反。下一项已登记的 40 图 / 2500 真实图 FID 实验会在共同中心图像、特征与相同四个物理端点上检验这种差异。单图线性读出不能用于推断完整 FID 的梯度。[GPU 实测、四幅真实扰动及峰值显存](../results/pixart/trajectory_gain_fid_v1/pilot/completion.json) · [实际 FID 割线实验设计](../results/pixart/trajectory_gain_finite_difference_v1/protocol.json)

独立 800 条提示词的局部投影误差均在半幅权重下降，K/V 的逐提示平均降幅为 3.92%/3.99%。在半幅与原始生成特征之间做直线积分，将固定参考下的 ΔFID 分解为逐提示贡献，398 条贡献为正，800 项贡献之和与普通 FID 差的绝对误差为 0.00000452。预登记的类别内 Spearman 相关为 −0.0467，单侧置换 p=0.9044。该积分路径属于 Inception 特征空间，与实际扩散轨迹不同。[独立逐提示归因和统计检验](../results/pixart/masked_kv_confirm800_attribution_v1/result.json)

### 复算命令

从仓库根目录运行以下命令。阶段执行器复用已冻结的权重、清单和已完成的逐提示记录。研究机使用一条 GPU 队列，现有运行期间可单独执行 CPU 检查。

```bash
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest test_pixart_native_vjp test_pixart_trajectory_vjp test_pixart_trajectory_metric test_pixart_trajectory_gain test_pixart_gain_finite_difference
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/export_pixart_kv.py --role grid
.venv/bin/python scripts/fid_research/plot_fid_latency.py
```

GPU 研究队列的入口为 `bash scripts/fid_research/run_direct_stages.sh`。独立运行全轨迹拟合时，`pixart_trajectory_gain.py` 依次接受 `pilot`、`fit`、`search` 和 `confirm`。实际物理 FID 割线使用 `pixart_gain_finite_difference.py` 的 `fit`、`compare`、`search` 和 `confirm`。两者共用同一份哈希校验的 FID40 中心特征、真实 FID 参考和独立 400 图清单。[完整阶段顺序](../scripts/fid_research/direct_stages.bash)

在正式四个物理端点对应的增益 0.5±0.125 上，真实 BF16 上投影的中心割线与未舍入直通方向的余弦为 K 0.922、V 0.952。对 60 条独立文本的有效正向 token，经过低秩隐激活后为 0.812 和 0.933；算上 CPU 解码原生 FP4 残差、偏置和 BF16 输出舍入后为 0.474 和 0.865。K 的 64.4%、V 的 27.5% 加权输出坐标在上下两个端点间数值相同。由此提出用原生 K/V 层输出的实际物理割线修正标量增益梯度，将直接在同一 FID40/2500 目标上对照整条轨迹的实际物理割线。[实际权重与 CPU 解码投影逐层对照](../results/pixart/text_kv_mask_diagnostic_v1/secant_rounding60.json)

在原生 K/V 输出处，用同一组文本对打包权重的两侧各前向一次，直接测量 BF16 舍入后的输出差。它在完整 20 步反传中替代增益的直通导数。两种反传读取同一张图、同一份 FID 特征余切和同一份 VAE latent 余切。晋级依据是新方向与四个完整生成端点所测 FID40 中心差分的余弦为正，并严格高于原始全轨迹直通梯度的余弦。之后以独立 FID100 选步长，候选赢过中心才进入普通部署 FID400。每个候选仍可直接打包进原有 NVFP4 模型。[拟合登记](../results/pixart/trajectory_local_kv_secant_v1/fit_protocol.json) · [独立评测登记](../results/pixart/trajectory_local_kv_secant_v1/evaluation_protocol.json) · [反传实现](../scripts/fid_research/pixart_kv_local_secant.py)

FLUX.1-schnell 首轮五组实际图像上，注意力和 FF 增益的 FID128 中心差分为 +37.04 和 −2.97。将相同的 128 条提示词按类别重复等分 512 次，两半的方向余弦中位数为 0.796，两个增益的斜率符号一致率分别为 92.4% 和 27.9%。在已完成的第二轮上回顾检验，如果只有一次新查询预算，按线性模型或可分离二次模型挑出的点均未优于已有的 177.85 FID；实际四个新点中的最低值为 174.91。这项检验评估对同批提示词上新配置的预测；512 次划分重复使用相同图像。FLUX.1-dev 上相同的单查询决策在第二轮出分前登记。[成对分半](../results/flux_dev/round0_direction_stability_v1/schnell.json) · [实测单查询结果](../results/flux_dev/round2_fid_forecast_v1/schnell_outcome.json) · [前瞻规则](../results/flux_dev/round2_fid_forecast_v1/protocol.json)

FLUX.1-dev 的官方原生权重在首轮的 FID128 为 170.1502。注意力增益的负、正扰动为 179.2292 和 177.0797，FF 增益的负、正扰动为 174.9614 和 173.5402。按最低实测分数，保留两个单位增益。两条中心割线均为负；在这个半径上，正方向的两个实际端点仍比当前中心差。512 组互补半样本上的二维斜率余弦中位数为 −0.702，仅 18.6% 为正。下一轮半径减半，两个单查询预测在任何新端点出分前已冻结。[首轮实际 FID](../results/flux_dev/direct_fid_gains_v1/rounds/0.json) · [方向稳定性](../results/flux_dev/round0_direction_stability_v1/dev.json) · [第二轮前瞻预测](../results/flux_dev/round2_fid_forecast_v1/dev_forecast.json)

### 同一批图上的全轨迹 FID 梯度与实际物理更新

40 条单卡固定顺序的原生轨迹对 2500 张真实图的中心 FID 为 **239.6874**。分别只改 K 或 V 增益 0.125，K−、K+、V−、V+ 的实测 FID 为 **240.0933、246.3166、234.7959、242.2113**。完整 20 步直通反传得到增益斜率 **(−17.7350, −0.2236)**，四个完整生成端点的斜率为 **(+24.8932, +29.6615)**，余弦 **−0.6525**。仅末步反传的方向余弦为 0.8239，两个分量绝对值均小于 0.006。用同一中心 FID 余切乘实测图像特征位移，得到 **(+21.0931, +21.7377)**，方向余弦为 **0.9974**。单图试验中使用过的同一提示词在本次重新生成，中心和四个物理端点对应的五张 PNG 均逐字节重复。[方向图](../results/reports/direct_fid/pixart_fid40_directions.png) · [物理端点及特征](../results/pixart/trajectory_gain_finite_difference_v1/fit/completion.json) · [方向比较](../results/pixart/trajectory_gain_finite_difference_v1/fit/ste_comparison.json) · [跨运行复核](../results/pixart/trajectory_gain_finite_difference_v1/fit/pilot_entry_repeat.json)

在 40 张有扰动的图外加入同一半幅模型的 200 个固定训练图，物理方向与原 FID40 的余弦仍为 0.9862。沿两端点间的特征直线积分可分解每条提示词对端点 FID 差的贡献，中心 FID 余切与实际特征位移的逐提示词方向余弦中位数为 0.9086。实际生成图随物理增益变化的方向在此处比对 FID 统计量做线性近似影响更大。真实端点变化在第一步去噪时已出现明显的二阶余项。对于 K，按提示词池化的偶对称位移范数与奇对称位移范数之比从第一步的 1.73 变为最终 latent 的 1.62。这些数值均对应预设的有限扰动半径。[训练背景大小检验](../results/pixart/trajectory_gain_context_v1/README.md) · [逐提示、逐时间窗分解](../results/pixart/trajectory_gain_slope_error_v1/result.json) · [原生轨迹](../results/pixart/secant_trajectory_v1/result.json)

四个已渲染的端点中，V 减小到 0.375 的 FID40 比中心低 4.8915；K 往两侧走都使 FID 上升。基于这一结果，新增仅保留已实测最优端点的对照，零额外拟合生成。该对照在 FID40 后制定，在 FID100 和独立 FID400 前冻结，将与沿中心差分同时改变 K/V 的策略同场评估。[实测端点选择](../results/pixart/trajectory_poll_winner_v1/fit.json) · [验证登记](../results/pixart/trajectory_poll_winner_v1/protocol.json)

局部输出割线的首次 GPU 重放通过了中心预测完全一致的检查，在对比不同反传运行的 latent 余切范数时超出预设容差。该次没有发布任何逐图局部梯度。修订的实现保留原 STE 的完整计算图，在同一次反传中读取各层输出余切，同时计算原始与物理割线两组参数梯度，可逐步记录原 STE 重放漂移。修订保留先前的增益、FID 目标与晋级条件，独立验证尚未开始。[失败和修订记录](../results/pixart/trajectory_local_kv_secant_v1/registration_history/first_replay_input_vjp_mismatch/amendment.json) · [同次反传算子](../scripts/fid_research/pixart_same_graph_secant.py)

将 40 条拟合提示词分为类别均衡的互补两半，每个半集重新计算对全部 2500 个真实特征的实际 FID20。V 减小端点在 1024 个半集中有 810 次最低；其中 649 次在互补提示词上仍优于中心，互补半集平均改善 3.177 FID。40 次逐条删除时它都保持最低。该分析在查看 FID40 后进行，反复使用同一训练集。它支持在同一物理方向继续逐步查询真实 FID。泛化收益以冻结的 FID100 和普通部署 FID400 为准。[分半与逐条删除诊断](../results/pixart/trajectory_poll_winner_v1/split_diagnostic/README.md)

### 从实测下降端点继续优化

PixArt 从已观测的最低端点 (K=0.5, V=0.375) 出发，保持同一组 40 条提示词和 2500 张 MJHQ 参考图。首个新查询将 V 降至 0.25。完整生成后的 FID 严格下降才接受该步；首次未改善时再查询一次中点，最多新增四组权重。胜出的静态权重与原端点、半幅中心在同一个 FID100 上选参，随后比较普通部署 FID400。独立比较在新查询前已登记。[训练和验证规则](../results/pixart/trajectory_physical_line_v1/protocol.json) · [实际搜索程序](../scripts/fid_research/pixart_physical_line_search.py) · [单卡队列](../scripts/fid_research/direct_stages.bash) · [条件终评](../results/pixart/trajectory_physical_line_final5000_v1/protocol.json)

对原五点中的 V 减幅端点，固定全部 40 条生成轨迹，只更换类别均衡的 100 张参考图，64 次均得到低于中心的 FID。固定全部 2500 张参考图，改用 20 条生成轨迹，64 次中有 7 次次序反转。将两侧子集完全交叉后，V 减幅相对中心的 ΔFID 方差在本设计下有 89.78% 来自生成子集，5.20% 来自参考子集，5.02% 来自交互。重复抽取共享底层图像；该比例描述既有训练池。后续预算优先用于新增生成提示词。[4096 组交叉计算与精确 FID 核验](../results/pixart/trajectory_gain_sampling_v1/README.md)

另用两组已有的普通原生生成图对提示词长度门控直接最小化 FID200。每条提示词只选取一个已完整生成的图像特征，静态半幅和原始 SVD32 作为同场对照。训练词数四分位给出 11、16、32 三个阈值，考察六种长短词分配。最低的动态规则为 143.5184，所有提示词使用半幅为 142.9620。按预定规则保留半幅。800 条独立提示词复用相同物理模型的已发表结果，为 67.2292 FID、1.5261 秒/图；新增生成数与计时调用数均为零。[八次精确 FID 查询](../results/pixart/prompt_gain_fid_v1/selection.json) · [图像与独立指标](../results/pixart/prompt_gain_fid_v1/validation.json) · [测速来源](../results/pixart/prompt_gain_fid_v1/latency.json)

为检验增加生成提示词能否改善同一物理线搜索的选参，将原 40 条拟合图与原需生成的 100 条复筛图合并。对半幅中心、原 FID40 最低端点、连续线搜索最低端点，分别以同一份 2500 张参考特征直接计算 FID140，按最低值冻结参数。全部 140 个位置使用真实完整图像特征。同一实现也报告单用 100 张生成图时小参考库与大参考库的分数。拟合阶段的 40 条提示词参与过产生候选。最终比较使用另外 400 条提示词的普通部署。该规则在两种独立面板开始前冻结，三组候选所需训练图均已包含在原有运行预算中。[FID140 选参协议](../results/pixart/trajectory_pooled_fid_v1/protocol.json) · [合并实际图像特征与普通验证代码](../scripts/fid_research/pixart_pooled_physical_fid.py)

FLUX.1-dev 的最初四条搜索提示词在早期 smoke 运行与正式增益搜索的单位配置中重合，原生检查点、文本编码、生成实现、种子和 50 步参数相同。四个 PNG 都不同，逐图 8-bit RGB 的 RMSE 为 13.22、67.06、5.96、4.99。用同一个 CPU clean Inception 重提全部相关图像，两个原生入口的平均特征 L2 距离为 4.971，四个首轮增益端点相对正式中心的距离为 9.179–11.301，全精度旧图相对正式中心为 7.734。将 128 个搜索位置中的这四张替换为早期单位权重图像，其他 124 张及真实参考不变，FID128 上升 0.1682。这个数只描述四个位置的实测替换。两入口的进程、CPU 线程数和运行现场有差异，结果不能单独定位某一内核的随机性。[原始逐图结果与哈希](../results/flux_dev/repeat_features4_v1/result.json) · [可重算的 CPU 分析](../scripts/fid_research/flux_dev_repeat_features.py)

FLUX.1-dev 第二轮四个新点的 FID128 分别为 173.9123、176.0921、171.9678、173.0024，均高于官方单位增益 170.1502。首轮预报的线性模型选择了实测 176.0921 的点，二次模型选择了 173.0024 的点；实际接受规则保留原始权重。将九组完全相同的生成图改为与 2500 张独立 MJHQ 参考图比较，前馈增益 1.0625 得到 165.0263，单位增益为 165.0582；在原 128 张匹配参考下二者分别为 173.5402 和 170.1502。0.0319 的训练差值用于确定后续查询对象。单卡后续只对这两个实际配置各补 128 条新提示词，以 256 张生成图对相同 2500 张参考图的 FID 决定更新；另有独立 256 条提示词用于普通部署确认。128 条新增训练提示词的清单在末个原始查询完成前冻结。[实测第二轮与预报](../results/flux_dev/round2_fid_forecast_v1/dev_outcome.json) · [九组 FID 与冻结挑战者](../results/flux_dev/pooled_fid_v1/challenger.json) · [新提示词与选择协议](../results/flux_dev/pooled_fid_v1/protocol.json) · [运行入口](../scripts/fid_research/flux_dev_pooled_fid.py)

原 128 条 FLUX.1-dev 训练提示词中，植物 21 条，服装和车辆各 7 条。最终 MJHQ5000 的十类各占 10%。在不增加生成图的条件下，将每个类别的生成特征总权重固定为 0.1，合并计算加权均值和协方差，再与原 2500 条真实参考的均值和协方差计算 Fréchet 距离。只比较同一对已实测的物理权重。前馈增益 1.0625 相对单位权重的普通 ΔFID 为 −0.03195，按类别等权后的差为 −0.53083，其中均值项 −0.06894、协方差项 −0.46189。有效生成样本数按权重计算由 128 降至 114.46。两种训练目标冻结了同一选择。这一对选择在新增 128 条提示词上必然使用相同权重，其共同选择能否优于官方仍可用实际图像检验。该新增面板只对第一批上冻结的选择独立，随后参与父实验的 FID256 选参。[第一批的冻结选择与实际分数](../results/flux_dev/category_fid_v1/choice.json) · [训练与检验程序](../scripts/fid_research/flux_dev_category_fid.py)

FLUX.1-dev 的 BF16 对照复用官方 NVFP4 的独立 256 条提示词、真实参考和 13 条测速提示词，两者均以 1024 分辨率、固定种子、50 步、guidance 3.5、512 文本 token 运行。合并 FID 方法也在新增 128 条训练提示词生成前登记了条件 FID5000。非单位模型只有在普通部署 FID256 严格优于官方且单图中位延迟不超过官方的 1.05 倍时，才会与官方各生成 5000 张终评图。[BF16 对照协议](../results/flux_dev/bf16_confirm256_v1/protocol.json) · [合并 FID 的终评协议](../results/flux_dev/pooled_fid_final5000_v1/protocol.json)

12 月 7 日，FLUX.1-dev 官方 NVFP4 在 256 条独立提示词上得到 FID **131.9816**，50 步单图中位延迟 **8.4799 秒**，十次范围 8.4728–8.4898 秒。两轮常规 FID128 搜索均选中官方单位权重，故独立 FID 差严格为 0，按登记规则无需生成两份相同配置的 FID5000。官方 FLUX.1-schnell 在完全相同的 256 个提示词、种子和参考特征上为 135.7229、0.7920 秒。两种部署的配对 FID 差（dev 减 schnell）为 −3.7414 [−9.0970,+1.6143]，各自单图中位延迟之比 10.706。模型权重、步数、文本长度与 guidance 均随部署改变。[dev 独立 FID 与计时](../results/flux_dev/direct_fid_gains_v1/latency.json) · [常规搜索终评决定](../results/flux_dev/direct_fid_final5000/completion.json) · [逐模型 FID、计时来源和配对区间](../results/flux_dev/official_pair256.json)

对 SANA 与 schnell 既有的三个原生配置，用相同的 128 个生成提示词、1499 个固定参考与对侧 2499 条提示词的普通 FID 回放类别加权选参，平均额外 FID 分别从 0.19530 降至 0.18089、从 0.12661 降至 0.11960。两模型各有 18/128 次选择变化，抽样间有重叠。把同一规则实际用于两模型的五组原生增益后，均选中与普通大参考 FID 相同的配置。SANA 所选增益的普通 FID256 为 133.4145（单位 133.0573），schnell 为 137.1888（单位 135.1313）。两模型的选择均在 2000 图结果前冻结，schnell 的对应物理点已在该面板登记。[历史回放](../results/reports/category_weighted_rank_replay/README.md) · [实际增益选择与留出分数](../results/reports/category_weighted_gain_transfer/README.md)

PixArt 的连续物理线搜索已完成。固定 K=0.5，从 V=0.375（FID40/2500 为 234.7959）继续到 V=0.25 得到 238.2479。按预定规则，首次未改善后补测一次中点 V=0.3125，得到 242.8178。两次均由同样 40 个提示词的完整原生生成图计分，决定保留 V=0.375，用时 145.8 秒、80 次新增生成。该线搜索所保留的物理端点与原五点查询相同，后续复筛和普通部署按权重身份复用图像。[实际提案、接受决定和成本](../results/pixart/trajectory_physical_line_v1/fit.json)

用五次（SANA）或九次（schnell、dev）原生实测 FID128 查询做下降搜索，三模型训练 ΔFID 分别为 −1.972、−4.274、0.000。冻结选择后的 FID256 差值分别为 +0.400、+0.409、0.000。schnell 与 dev 的非基线查询都是 1024 张，两者的同步生成时间分别为 816.03 秒和 8693.29 秒。这里按每个变体原始生成的实际成本计量。每个训练集差值与同一模型、同一基础量化权重的单位配置比较。[成本与独立复测](../results/reports/direct_fid_query_cost/README.md)

PixArt 的完整轨迹梯度和末步梯度各提供两个候选，连同半幅中心和原始 SVD32 共做了 600 次原生生成。在匹配 FID100 上，半幅中心、完整轨迹小步和末步小步分别为 172.1614、171.3853、171.4887，SVD32 为 171.6394。两个优化器都在各自候选内选择了小步。在搜索分数发布前记录物理 FID40 方向对五个位置的线性预测，只更换生成提示词、保留训练用 2500 张真实参考时，它对十对配置排对八对；改用匹配 100 张参考时排对五对。十对排序由五个配置共用得到。完整轨迹小步的两种参考 ΔFID 分别是 +0.1544、−0.7761。FID100 参与步长选择，普通 FID400 单独确认。[实际六臂 FID100 及参数](../results/pixart/trajectory_gain_fid_v1/search/selection.json) · [发布前记录的预测与两种参考的实测](../results/pixart/trajectory_gain_search_transfer_v1/README.md)

固定 K=0.5、V=0.375，按两种近似梯度的共同有符号排名，取最低四块 [11,3,1,7] 和最高四块 [0,9,5,6]，给两组 V 施加相反的 0.125 修正。每个方向各生成 40 张。实际 FID40/2500 从 234.7959 上升至 237.2430（高排名组降低）、240.1265（高排名组提高），两组均由实际 FID 拒绝。新增 80 图，拟合阶段用时 145.1 秒。[分组、两个方向的物理权重与实测分数](../results/pixart/gradient_group_fid_v1/fit.json)

六臂 FID100 暴露出更换参考集可改变候选排名。现用已生成的全部六套图分别最小化匹配 100 参考 FID 与固定 2500 参考 FID。两种选择都冻结后，用同一独立普通 FID400 比较。该比较在六臂复筛结果公布后设计，独立 400 面板尚未开始。[样本、获胜规则与成本](../results/pixart/search_reference_choice_v1/design.json)

用实际整图 FID40 的 K/V 中心差分提出的两步更新在匹配 FID100 上分别为 170.8438、171.7300。中心为 172.1614，完整轨迹 STE 赢家为 171.3853。新增两组各 100 图，实际选中 [K=0.29019, V=0.25]。对另一组六臂进行同图比较，匹配参考选 [0.75,0.50315]，固定 2500 参考选 [0,0.36163]。把后者减前者，匹配 100 参考为 +0.1358；将固定 2500 参考分为 25 组互不重叠、类别均衡的各 100 张，差值覆盖 −3.888 至 −0.121。参考图、提示词关联和此前提取场景均可能影响此次比较。用同一批参考图交换半组匹配关系的检验和另外 400 个普通部署提示词提供后续验证。[整图差分的 FID100](../results/pixart/trajectory_gain_finite_difference_v1/search/selection.json) · [六臂两种 FID 的选参](../results/pixart/search_reference_choice_v1/selection.json) · [独立参考等样本复算](../results/pixart/trajectory_gain_search_transfer_v1/reference_partitions/README.md)

实际 FID40 选出的轴向端点 (0.5,0.375) 在另外 100 条提示词上为 170.1780，相对中心 −1.9834 [−6.9176,+2.9508]，相对原始 SVD32 −1.4614 [−4.8859,+1.9631]。用固定 2500 参考对同 100 张图计分，端点相对中心的差为 −1.3860；合并 40 和 100 个实际特征再算 FID，端点为 157.6312，中心为 159.5898。以此为起点，再只对 K 做一次双向坐标搜索，直接按 FID140 决定是否及往哪边追加一次同向查询。普通 FID400 对该阶段保持独立。该轮设计在 400 图生成前冻结。[九个物理点与实测区间](../results/pixart/trajectory_query_map_v1/README.md) · [直接 FID140 坐标更新规则](../results/pixart/pooled_coordinate_fid_v1/design.json)

保持六个配置的 100 张生成图及相同的 100 张参考图，将每类提示词拆成两半，比较两侧各自匹配参考与交换两组参考的结果。末步大步减完整轨迹小步的平均半组 ΔFID 在匹配时为 +0.559，交换时为 −2.159。32 次分组的平均交互差 +2.718 中，协方差项占 +2.557。每次只改变提示词与参考子集的对应关系，同组中生成和参考侧的样本数均为 50。32 次分组共享图像。普通 FID400 开始前已登记其方向复验。[同一图集的配对与交叉比较](../results/pixart/trajectory_gain_search_transfer_v1/pairing/README.md)

## 完整轨迹 FID 梯度的普通部署确认

PixArt 的 40/2500 图 FID 产生梯度、独立 100 条提示词选择步长，最终配置在另 400 条新提示词上原生运行。每组实际生成 400 张，共 2000 张。完整反传与仅末步反传的 K/V 增益分别为 (0.75, 0.503151) 和 (0.25, 0.430812)。同场每组预热三次、计时十次。

| 配置 | 匹配 FID400 ↓ | 秒/图，中位数 |
| --- | ---: | ---: |
| 原始 SVD32 | 102.2788 | 1.5272 |
| 半幅 K/V 中心 | 101.5835 | 1.5370 |
| 完整 20 步 FID 梯度 | 100.9434 | 1.5332 |
| 仅末步 FID 梯度 | 101.8099 | 1.5245 |
| 文本 K/V 保留 BF16 | 102.1876 | 1.5260 |

完整轨迹相对 SVD32 的配对差为 −1.3353 [−3.1728,+0.5021]，相对半幅中心为 −0.6401 [−2.0094,+0.7293]，相对仅末步为 −0.8665 [−2.2391,+0.5061]，相对保护文本 K/V 为 −1.2441 [−3.2431,+0.7548]。区间按同种子十组配对删组估计。完整轨迹配置的中位延迟是 SVD32 的 1.0039 倍，满足预先冻结的 FID 和延迟条件。[五臂实测](../results/pixart/trajectory_gain_fid_v1/confirm/completion.json) · [联合时延](../results/pixart/trajectory_gain_fid_v1/confirm/latency.json) · [5000 图选择回执](../results/pixart/trajectory_gain_final5000_v1/selection.json)

双种子实验在此批 400 图出分前冻结。它沿用 40 条训练提示词，将另 40 个预先由 ID 派生的种子分配给同样的两个 V 端点，检验第一批 FID40 的改善是否重现，随后以两次噪声的全部生成特征计算 FID80 选参。[双种子选参设计](../results/pixart/trajectory_seed_fid_v1/design.json) · [逐提示词 FID 贡献跨种子检验](../results/pixart/trajectory_seed_fid_v1/attribution_design.json)

在半幅中心 40 条轨迹上，把每次去噪对 K 的 FID 直通梯度按正向时间累加，前 4 步为 −24.49285，后 16 步为 +6.75784。给前 4 步 K 加 u、后 16 步 K 减 u/4，这个单参数在该中心的梯度为 −26.18231。40 条提示词的贡献恰好 20 正、20 负，贡献绝对值最大的 5 条占绝对值之和的 74.86%。从同一 FID 梯度分解中移除任一条贡献后，总和范围为 [−27.54427,−9.50536]；这项计算固定原始 FID 的特征梯度。新的两阶段实验从实际选中的静态 K=0.75 出发，双向尝试和是否继续都由真实生成图 FID 决定。普通部署的上一批 400 图已用于形成设想，验证使用独立的新面板。[原始逐步梯度](../results/pixart/trajectory_gain_fid_v1/fit/gradients) · [时序增益与选参设计](../results/pixart/time_contrast_fid_v1/design.json)

固定 V=0.375 的 K 坐标优化实测 280 张新训练图。K 为 0.375、0.5、0.625 时 FID140 依次为 157.6956、157.6312、159.4021，保留 K=0.5。K=0.375 虽在单独的 100 图子集上优于中心（180.7300 对 182.0020），在 40 图子集上却升至 239.3119（中心为 234.7959）。已按预设合并 140 图的目标关闭同向延伸，新坐标确认与终评的新增图数均为零。[完整接受轨迹](../results/pixart/pooled_coordinate_fid_v1/fit.json) · [终评决定](../results/pixart/pooled_coordinate_fid_v1/final5000/completion.json)

双种子的端点相对中心 ΔFID40 分别为 −4.8915 和 −1.4975，合并 80 图后为 −2.8066 [−7.2080,+1.5949]，两种选参方式均保留端点。在相同的 40 条提示词上，对各行终图特征从中心到端点的位移积分 FID 梯度，两个种子的分摊之和分别复现总差到 4×10⁻¹⁰ 和 4×10⁻¹¹ 以内。每类扣去均值后，两次贡献的相关系数为 −0.0401，类内置换单侧 p=0.5768。完整 FID 在两种子上同方向，具体哪条提示词贡献改善未表现出稳定排序。[样本与区间](../results/pixart/trajectory_seed_fid_v1/README.md) · [行贡献与置换结果](../results/pixart/trajectory_seed_fid_v1/attribution.json)

六臂的两种 FID100 选择规则，在普通 400 图上得到 100.9434（匹配参考选的完整轨迹小步）与 101.9070（2500 参考选的末步大步）。后者相对前者为 +0.9636 [−0.2573,+2.1844]，相对 SVD32 为 −0.3718 [−1.9963,+1.2528]，未达到单独的 5000 图门槛。等样本配对与交叉参考的交互在 400 条独立提示词上为 +0.1488，达到预先规定的正向条件；其大小小于此前 100 图上的 +2.7182。400 图的配对和交叉均给完整轨迹配置较低的平均 FID。[对照](../results/pixart/search_reference_choice_v1/confirm/completion.json) · [独立配对效应复验](../results/pixart/trajectory_gain_search_transfer_v1/pairing/README.md)

独立于上述计时，将导出的完整轨迹权重直接从磁盘加载，经正常 native 入口重建 280 层。56 个 K/V 的设备打包指纹与训练配置相同，固定归约逐像素重现原搜索图。普通执行在相同 13 个提示词/种子上与单独的全 BF16 模型交错运行，各预热 3 次再计时 10 次。导出模型中位 1.51495 秒/图，BF16 为 2.02733 秒/图，同场比值 1.33822。该 BF16 对照为单图延迟测试。[设备校验与联合测速](../results/pixart/full_export_ordinary_check_v1/completion.json) · [普通原生推理图](../results/pixart/full_export_ordinary_check_v1/ordinary.png)
