# 用标准 MJHQ 图像 FID 训练 SANA 的末步更新

从已登记的 400 条 MJHQ 搜索提示中按固定哈希每类选 12 条，得到 120 条。对每条提示，用公开 SANA 原生 NVFP4 权重执行完整的 20 步普通生成，保存最后两次引导速度、末步输入、求解器历史、原始终态和 PNG。零更新需要复现普通管线的终态和 RGB。120 张生成图与同序的 120 张 MJHQ 参考图直接计算标准 2,048 维图像 FID。[训练提示及种子](train120.json) · [模型、内核、去重与回放协议](capture_protocol.json)

此前在八条 QDiff 轨迹上，从图像 FD 反传得到的通道更新在拟合样本上优于共享系数，两个留出面板上都落后于共享系数。训练提示四对四二分后，通道梯度的平均符号一致率为 45.18%。这次在 120 条真实 MJHQ 训练提示上重新计算参数梯度，直接从这批图像学习共享系数与通道差异。[先前的梯度与实际图像对照](../terminal_channel_fid_v1/README.md)

在原始系数为零处，先计算完整 FID 对全部 120 个生成特征向量的导数。然后从各自的解码图像将导数传回对应的末步更新。保留 CUDA 的 BF16 DC-AE 前向与原始 RGB，CPU clean Inception 反向使用舍入的直通估计和缩放近似导数。每条提示单独核对来源、RGB 和特征，并保存其 32 个通道贡献。

训练程序提出三类方向。

- 将所有通道梯度合并，给整个末步使用同一更新系数。
- 将逐通道梯度向共享均值收缩。不同提示对同一通道偏差的内积越低，保留的通道差异越小。
- 保留逐通道梯度的所有符号。

在每个方向上比较半径 0.25 和 0.5，保留原始零更新，合并得到同一组 32 个系数的候选。每个物理候选都使用同一条前缀完成新末步更新、完整解码、PNG 转换和特征评分。选择实际 FID120 最低者。最多需要 120 条完整原生轨迹和另外 720 次后缀解码。搜索成本与普通单图部署延迟分别记录。[优化、平局处理与评测范围](optimizer_protocol.json) · [可加载的调度器](../../../src/blackwell_quant/research/sana_terminal_channel.py)

单卡队列按以下顺序执行训练阶段。独立质量与延迟结果以普通部署的留出测量为准。

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/fid_research/sana_mjhq_channel_capture.py smoke
.venv/bin/python scripts/fid_research/sana_mjhq_channel_capture.py capture
.venv/bin/python scripts/fid_research/sana_mjhq_channel_capture.py score
.venv/bin/python scripts/fid_research/sana_mjhq_channel_optimizer.py gradient
.venv/bin/python scripts/fid_research/sana_mjhq_channel_optimizer.py select
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_mjhq_channel_optimizer.py verify
```

## 独立 400 提示确认

在本实验生成首张图像前已固定确认面板和晋级规则。若 FID120 选中零更新，确认阶段新增图像、预热和计时次数均为零。若选中非零更新，两种精度分别生成原始配置和选中配置，每组 400 张。四组共用提示、种子、真实 JPEG 和每条提示的生成进程。低精度采用公开的 SANA NVFP4 权重，另两组使用 BF16 权重。确认面板与本次训练和共同终评面板互斥，此前的 SANA 实验用过这组提示。[普通部署与晋级协议](holdout_protocol.json) · [实现与运行时摘要](holdout_implementation.json)

每组实际执行 20 次去噪，报告通过 clean Inception 提取的图像 FID、两种精度内的更新效应以及效应之差。95% 区间在五组特征上共用十个按类别平衡的删除组。计时卸载观测钩子，交错执行每组 3 次预热和 10 次同步单图推理，涵盖缓存条件输入至 PIL 图像。晋级要求原生 NVFP4 的 FID400 严格下降且更新后单图耗时中位数与原始配置之比不超过 1.05。

在上述拟合与核验命令之后执行以下两条命令。第一条自动处理零更新或四组部署，第二条使用已封存的 PNG、收据、特征和时钟重算，生成 `holdout.verified.sha256`。结果文件为 `holdout_result.json` 和 `holdout_report.md`。

```bash
.venv/bin/python scripts/fid_research/sana_mjhq_channel_holdout.py confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_mjhq_channel_holdout.py verify
```

## 共同 5,000 图终评

FID400 与同场延迟通过门槛时，在与训练、确认均互斥的 5,000 条 MJHQ 提示上生成选中配置。公开权重的原始调度器复用同一面板上已核验的生成特征，另在新进程与候选交错计时。报告提供原始发行版、同场重测发行版和候选三行部署数据，并从特征及逐图时钟独立复算。未晋级时记录关闭原因及零次终评生成。[晋级规则](../mjhq_channel_gradient_final5000_v1/gate.json) · [终评实现绑定](../mjhq_channel_gradient_final5000_v1/protocol.json)

```bash
driver=scripts/fid_research/sana_mjhq_channel_final5000.py
out=results/sana/mjhq_channel_gradient_final5000_v1
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
if .venv/bin/python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$out/decision.json"; then
    .venv/bin/python "$driver" quality
    .venv/bin/python "$driver" time
fi
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

首次 CPU 预检发现，引用发行版来源表的辅助文件在偏置实验中追加了延迟比的说明，文件哈希发生变化。已在训练图像生成前核对两版 `release_source` 的语法树完全相同，更新这一项文件哈希，重新通过预检。[首次绑定](../mjhq_channel_gradient_final5000_v1/protocol_initial.json)

### 在相同 PNG 上核对 CPU 图像梯度

首次 120 张标准 GPU FID 为 **174.406693**。第一条图像的 CPU/GPU Inception 相对 L2 差为 0.000104，超过旧程序的 0.000100 阈值，训练在产生第一条梯度前退出。独立在 CPU 上从磁盘逐张提取原始 PNG，120 张中有 28 张超过该阈值，最大相对 L2 差 0.000150，最大逐元素差 0.000657。将这份 CPU 生成特征与同一 GPU 真实特征比较，得到 174.407079。[逐图差异和输入哈希](adjoint_check/reference.json)

重跑时使用原始 GPU 特征计算集合 FID 及其导数。分别在相同后端核对 VJP 前向和存档 PNG：GPU 解码 RGB 逐字节一致，CPU 导数前向的全部 120 个特征向量与同设备物理 PNG 提取逐项相等。在相同的零更新末步潜变量上，共享一次解码器反传，分别求出历史速度通道系数和常量速度偏移的梯度。最大 CUDA 内存分配 16.79 GiB。候选的训练分数仍使用 GPU 从实际 PNG 提取的图像特征。[逐图梯度收据](adjoint_check/complete.json) · [复现实验代码](../../../scripts/fid_research/sana_mjhq_vjp_replay.py)

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_mjhq_vjp_replay.py references
.venv/bin/python scripts/fid_research/sana_mjhq_vjp_replay.py backward
.venv/bin/python scripts/fid_research/sana_mjhq_channel_optimizer.py gradient
.venv/bin/python scripts/fid_research/sana_mjhq_channel_optimizer.py select
```

### 训练图像的真实前向结果

保持每条提示前 19 步的实际 NVFP4 轨迹和同一真实 JPEG。中心梯度在 19 个通道建议正更新，在 13 个通道建议负更新。每个提议执行真实末步、BF16 解码、PNG 和 GPU clean Inception 评分。

| 系数配置 | FID120 的一阶预测变化 | 实际 FID120 | 实际变化 |
| --- | ---: | ---: | ---: |
| 零更新 | 0 | 174.406693 | 0 |
| 统一 +0.25 | −0.194052 | 174.149945 | −0.256748 |
| 统一 +0.5 | −0.388104 | 174.100972 | −0.305721 |
| 分通道 ±0.25 | −0.600566 | 173.987405 | −0.419288 |
| 分通道 ±0.5 | −1.201132 | **173.634098** | **−0.772595** |

120 个共同原生前缀产生了 480 张新的候选 PNG。按各提示估计的通道间差异经收缩后落在统一增益上，训练最低值来自未收缩的 32 通道方向。四臂 FID400 采用训练选中的 ±0.5，独立检验这个通道方向是否迁移。[提议与梯度](proposals.json) · [训练选择](selection.json) · [后续两折验证](../mjhq_channel_crossfit_v1/protocol.json)

### 独立 400 条的轨迹核验

调度器的 20 个时间步是整数。传给去噪器的同一时间步会广播为两个浮点数，对应无条件和有条件分支。原生成器已逐元素核验 CFG、末步速度和求解器阶数，四组部署均完成了 400 张图。原复核器按整数序列计算预期 JSON 哈希，在读取这些真实轨迹时退出。按实际浮点序列重建预期哈希后，1,600 张 PNG 的 RGB 字节、提示、种子、执行身份和对应轨迹全部通过核验。原始观测保存在各组的 `confirm/observed` 目录。

新机器可以用 `sana_mjhq_channel_generate.py` 从头生成。已有图像可以依次运行 `sana_mjhq_observed_steps.py audit`、`holdout confirm` 和 `holdout verify`，后两条命令使用同一脚本。该脚本也为后续两折和终评实验提供一致的时间步编码。[四种部署的原始及复核哈希](trace_representation.json)
