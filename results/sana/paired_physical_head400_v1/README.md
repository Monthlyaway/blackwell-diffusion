# 新 MJHQ400 上的 SANA 末步物理输出头比较

在两种已冻结的输出头上比较面向配对 FID120 与面向 520 张生成图、2,500 张真实图的 FD 训练目标。主比较为 FD520 头减配对 FID120 头的图像 FID400，另报告两者分别减发行版。协议和 400 条新提示在旧面板的两头普通部署确认出分前封存。旧 120 条训练样本上的重复原生生成，对最终 2048 维 Inception 特征的中位 L2 影响为 6.15，原头与拟合头在同一前缀上的中位差为 1.29。该量级差异促成这次对照。[训练诊断](../physical_head_distribution_v1/README.md) · [确认协议](protocol.json)

## 新评测面板

从原始 MJHQ-30K 图片归档确定性抽取，每类 40 条。登记时冻结了 246 份历史样本清单，以及实际已出现在项目中的 19,968 个 MJHQ 文件名。额外加锁的排除项包括 120 条训练提示、400 条训练背景提示、2,500 张真实训练图、此前 400 条确认提示和统一终评 5,000 条提示。排除使用过的 ID、文件名、种子、规范化提示以及源 JPEG 的 CRC32 与字节数。每张选中 JPEG 另行计算 SHA-256。复现读取冻结的文件名位图和历史清单，随后新产生的 JPG 不影响本次面板。[冻结库存](prior_inventory.json) · [提示、种子与参考路径](confirm400.json)

## 实际生成与评分

每条提示普通运行公开 Nunchaku NVFP4 SANA-1.6B 一次，20 步、CFG 4.5、1024×1024、单图生成。最后一次输出头调用保留两个 BF16 分支的输入、原头输出、CFG 后速度、末步调度器状态与发行版隐变量。逐条从已保存的终态重新运行真实发行版 BF16 GEMM、CFG 及求解器，要求输出张量和原始隐变量逐值相同，重新解码的 RGB 和保存的无损 PNG 逐字节对应。

两个冻结的替代 BF16 头分别在同一前缀上完成末步 GEMM、CFG、调度器更新和 DC-AE 解码。总计 400 张原始发行版 PNG 和 800 张替代头 PNG。三臂特征和真实参考使用同一 CUDA clean Inception 提取，关闭评分 TF32，batch 8。配对删组每次从十类各移除四条提示，同时移除三臂和真实图的对应特征。报告完整 FID 和一个主比较、两个次比较的 t(9) 近似 95% 区间。适用范围为共同前缀图像质量。独立运行三个部署的端到端延迟需引用单独时钟；本研究不生成延迟值。

## 复现

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
driver=scripts/fid_research/sana_paired_physical_heads.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_paired_physical_panel.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
.venv/bin/python "$driver" smoke
.venv/bin/python "$driver" capture
.venv/bin/python "$driver" extract
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" evaluate
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

第一个 GPU 阶段准备 400 个冻结输入的文本嵌入，仅在第一条执行原始采样器和发行版末步复现。全量采集复用这一条的终态，随后还有 399 条普通轨迹。检查点仅保留最后一步所需张量与对应 PNG，位于本实验目录。评分后可用 `features.npz`、`result.json` 和 `report.md` 复核数值。源码检查和逐图完整性验证还需要原始状态、PNG 与源图像。


新面板已完成 400 条普通发行版前缀和 800 张替代输出头图。发行版、配对 FID120 头、FD520 头的实图 FID400 分别为 **102.640464、102.640461、102.668137**。主比较 FD520 减配对头为 **+0.027677 [−0.160599,+0.215952]**。使用相同隐状态重新计算发行版头，在 400 条提示上的末步隐变量与解码 RGB 均逐值复现。图中普通部署和共前缀使用两组不同的 400 条提示。[全部配对区间](report.md) · [实际图像特征](features.npz) · [激活和 FID 有限变化](../head_activation_transfer_v1/README.md) · [FID–Latency 与配对差图](ordinary_and_paired_fid400.png) · [矢量图](ordinary_and_paired_fid400.pdf)
