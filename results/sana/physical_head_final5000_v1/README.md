# SANA 末步输出头的统一终评协议

权重和准入条件已在独立 400 条提示出分前登记。MJHQ120 的生成图像 FID 梯度确定了一个具体的 BF16 输出头。部署使用公开的 Nunchaku 原生 NVFP4 SANA，前 19 步使用发布头，仅末步更换矩阵。若这个权重在独立 400 条完整生成轨迹上取得更低的 FID，且同场计时的中位延迟比不超过 1.05，才在统一的 5,000 条 MJHQ 提示上生成候选。两项条件由脚本从原始 FID400 与计时复核。[冻结的权重与准入条件](gate.json) · [终评参数与源文件哈希](protocol.json)

全流程用同一张 RTX 5090、1024×1024、20 步、CFG 4.5。每条提示的随机种子、文本嵌入、真实 JPEG 和官方特征评分器与已核验的发行版完全对应。终评复用发行版 5,000 张归档生成图的特征，指明其单独生成会话。候选普通推理逐图保留输出头调用数、进程及解码 RGB 哈希。两组在新的同一进程交错测时，各预热 3 次、同步计时 10 次。配对 ΔFID5000 的近似 95% 区间使用十次分层删组，每组移除十类各 50 条。原始发行版延迟和本次同场重测分开列入部署表。

在仓库根目录执行。正向生成和计时使用空闲的独占 GPU。判定未晋级时，直接从 gate 进入 verify。

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
driver=scripts/fid_research/sana_physical_head_final5000.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
# 晋级后执行
.venv/bin/python "$driver" quality
.venv/bin/python "$driver" time
# 两种晋级判定均执行
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

核验后生成 `report.md`、`publication.json` 和 `verified.sha256`。有终评图像时，`deployment_sources.csv` 将每一个 FID 与耗时点绑定到对应特征、时钟和图像清单，可由 `scripts/fid_research/verify_deployment_table.py --index results/sana/physical_head_final5000_v1/deployment_sources.csv` 独立复算。
