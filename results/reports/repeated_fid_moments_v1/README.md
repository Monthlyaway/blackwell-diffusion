# 用两次生成的图像分布为 SANA 选择量化部署

在同一批提示和种子上，SANA 原生 NVFP4 内核的重复运行会生成不同图像。这里比较两种使用相同两批生成图的 FID 选参规则。最终评测在另外 400 条提示上使用一次生成所得到的标准 CleanFID。研究复用已有实验的图像、特征与计时。

## 两种评分

设两次生成的 Inception 特征分别为 $X_1,X_2$，它们共用同一个参考图像特征矩阵 $Y$。

- **A** 对两个标准 FID 取均值。
- **B** 用两个生成均值的平均数作为生成均值、两个各自无偏样本协方差的平均数作为生成协方差，计算它与 $Y$ 的高斯 Fréchet 距离。

对每一轮单独中心化并除以 $\sqrt{n-1}$，得到 $L_1,L_2,L_y$。B 的生成协方差因子由 $L_1,L_2$ 纵向拼接后除以 $\sqrt 2$ 得到。该因子与 $L_y^\top$ 相乘，其核范数给出 FID 的协方差交叉项。相同的两轮输入精确返回单次 FID。A 减 B 中的均值项是 $\|m_1-m_2\|^2/4$。其余为协方差的 Jensen 差，理论上非负。[计算代码](../../../scripts/fid_research/sana_repeated_fid_math.py) · [独立稠密协方差验证](../../../scripts/fid_research/test_repeated_fid_moments.py)

## 历史可行性实验

此前 SANA 的四项偏置搜索只对发行权重和搜索选中的早层偏置进行了重复生成。下表使用两个部署共同具有的两轮 80 张图，逐项核验原始 PNG、MJHQ 参考 JPEG、种子、权重和特征。两轮使用同一批 80 条提示。[复算收据](pilot.json) · [历史数据读取器](../../../scripts/fid_research/sana_repeated_fid_pilot.py)

| 物理部署 | 第一轮 FID80 | 第二轮 FID80 | A | B | A − B 的均值项 | A − B 的协方差项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 发行权重 | 187.6461 | 183.7610 | 185.7036 | 182.9999 | 0.1244 | 2.5792 |
| 早层偏置 | 183.8597 | 187.2245 | 185.5421 | 182.9701 | 0.1074 | 2.4646 |

两次标准 FID80 的排序相反，A 和 B 均选中早层偏置。早层偏置减发行权重的搜索分差从 A 的 **−0.1615** 缩小到 B 的 **−0.0298**。两个部署的平均协方差处理带来了不同幅度的分数变化。这批历史图只能检验计算与选择规则，两种规则在此处选择了同一物理部署。

## 登记的独立实验

主实验比较发行输出头（stock）、全程静态最小二乘头（static）、全程静态速度场 Fréchet 头（moment）三个原生 SANA 部署。每种规则在同样的两轮、每轮 400 条搜索提示上选择最低分。精确平局依次优先 stock、static、moment。stock 和 static 来自同场交错运行。moment 在各自独立的进程中生成，搜索时进程与头的差异相互混杂。独立确认将三个头放在同一会话内交错运行。[上游研究协议](../../sana/public_velocity_fd_fid_v1/protocol.json)

协议在北京时间 **2026-12-07 23:38:45** 冻结。当时 donor 搜索 A 已写入 249 行生成收据，两项源研究均无搜索特征、搜索完成收据或确认评分。程序在对两种规则计算选择后原子写入 `fit.json`，再记录 `fit_chronology.json`。若任一研究的任一确认尝试已完成 400 行生成、已产生特征或已封存分数，时间标志将保守地记为未证实。程序复用上游收据核验器，重读生成图哈希、行序、权重、进程、真实图像和特征。早期登记与实际选参时间分别记录。[冻结协议与登记现场](protocol.json) · [分析程序](../../../scripts/fid_research/sana_repeated_fid_study.py)

主要比较为 B 选中头减 A 选中头的独立 FID400，附十个类别平衡删组的配对近似 95% 区间。若两者选中同一物理头，该差值结构性为零。另存两者相对实测最优头的 regret、三组有方向的差值及预测误差。三组差值共享物理头。完整确认的机器可读输出为 `holdout.json`，表格为 `result.md`。

## 独立确认结果

规则 A（两轮 FID 算术平均）和规则 B（先平均高斯矩再算 FID）均选择了原始头。两种规则给原始头的搜索分数分别为 103.6518 和 99.4723。独立 400 条提示上的标准 FID 为 **104.7048**，在三个候选中最低。由于两种规则选中同一个物理头，B 减 A 的留出差值恒为零。这次实验中，先平均高斯矩降低了评分数值，部署选择与其独立 FID 均未改变。[冻结时点](fit_chronology.json) · [选择、留出分数与遗憾](result.md)

## CPU 复算

从仓库根目录执行。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/sana_repeated_fid_register.py
.venv/bin/python scripts/fid_research/sana_repeated_fid_study.py bind
.venv/bin/python scripts/fid_research/sana_repeated_fid_pilot.py
.venv/bin/python -m unittest test_repeated_fid_moments test_sana_repeated_fid_study test_second_order_transport_public
```

源研究发布 `both_selections.json` 后运行 `sana_repeated_fid_study.py fit`。源研究发布 `verified.sha256` 且本研究选择已冻结后运行 `sana_repeated_fid_study.py holdout`。同一驱动的 `watch` 模式每 30 秒检查源收据并执行这两步，完成即退出。
