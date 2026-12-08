# 用两次真实原生轨迹检查 SANA 物理输出头的配对 FID 方差

在相同的 120 条 MJHQ 提示上找到了两套能够重放末步的原生状态。逐行核对了提示、种子、嵌入摘要、图像与张量字节。两次使用同一 SANA-1.6B 公开 NVFP4 模型、1024 分辨率、20 步和 CFG 4.5；120/120 对原始输出的末端潜变量和 RGB 都不同。固定候选只改最后一次前向时的输出投影，改动 64,744 个 BF16 权重，偏置与公开版本逐值相同。候选在 A 的 120 条提示上拟合并选出。[逐行路径、文件摘要与张量形状](inventory.json) · [冻结候选](../physical_head_fid_v1/selection.json)

| 状态来源 | 发行版输出头 | 同一冻结候选头 |
| --- | --- | --- |
| A，原物理输出头实验 | 120 张原始 PNG。保存末步真实头输入、原头输出、求解器历史与对应潜变量 | 120 张在 A 的相同输入与历史上重放的候选 PNG |
| B，独立的原生 FF-UP 训练轨迹 | 120 张原始 PNG。保存 FF pointwise GEMM 的激活码、尺度与秩分支，以及门控、残差、条件和求解器历史 | 尚需渲染 120 张。该 FF-UP 实验已有的正负端点改变了 FF 权重 |

别的归档不能填补第四格。此前通道实验的 120 条状态只有当前/前一步速度、采样器历史和末端潜变量；对新头权重的真实 GEMM 需要 2,240 维头输入。新 400 条共前缀实验为每条提示保存一条前缀和三种头的输出。历史 400 条普通部署的两个头分别运行，只有 PNG 与回执。两份 400 提示的 ID 交集为零。[新 400 共前缀采集](../paired_physical_head400_v1/capture.json) · [历史 400 普通部署代码](../../../scripts/fid_research/sana_physical_head_confirm.py)

补齐 B 候选只需要 **120 次原生末块 pointwise GEMM，240 次 DC-AE 解码，零次完整去噪轨迹**。每行先复现 B 原始 FF 输出摘要、末端潜变量摘要，以及 B 的原始 RGB，再在相同的归一化输入上运行冻结的 BF16 候选头。确认阶段使用同一 CPU clean Inception 提取四种真实 PNG 和 120 张匹配 JPEG。[重放代码](../../../scripts/fid_research/sana_coupled_prefix.py) · [评分代码](../../../scripts/fid_research/sana_coupled_prefix_score.py)

第四格完成后，程序以固定 PCG64 抽取 128 个逐提示 A/B 选择掩码，并计算它们的补掩码。对同一组选中的候选图，分别与同前缀或相反前缀的原头图比较整组 FID。每对正反掩码中，两种配对方式的平均 ΔFID 应严格相等，因为候选 FID 相同，两个原头 FID 只是互换了顺序。实际方差和分位数取决于尚待生成的 B 候选图。这项诊断使用固定提示和每条两次原生实现，不能估计独立部署的总体置信区间。可复现的 CPU 合成检验覆盖配对恒等式、零改动端点和等价 FID 计算。[分析设计](design.md)

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_coupled_prefix.py inventory
.venv/bin/python scripts/fid_research/sana_coupled_prefix.py render
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_coupled_prefix_score.py extract
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_coupled_prefix_score.py score
```
