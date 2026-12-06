# GPU 恢复后的原队列续跑

**2026-12-06 23:05 CST：用户已要求停止并归档，goal 为 paused。以下为历史恢复步骤，不得自动执行。当前状态以 [暂停归档](archives/20261206_pause/README.md) 为准。**

**2026-12-06T19:31:41+08:00：以下恢复验收与服务重建已经执行成功，队列PID9355已运行。不要重复创建。具体当前进展以LIVE_HANDOFF为准；后文保留故障时说明和恢复命令。**

2026-12-06 18:54 CST。在线 NVML reset、FLR、显卡专属分支 secondary bus reset 均未使 GPU 恢复；驱动报告 Xid 79 / Xid 154（Node Reboot Required）。当前未重启主机，未终止非 GPU 机器人服务。实验服务已失败，当前没有运行中的实验队列。

已保存原服务定义：`artifacts/logs/nvfp4-frozen-campaign-20261206.service.snapshot`。它原为 transient user unit，整机重启后可能消失。不要把服务快照误认为已安装的自启动服务。

在线恢复结束时尝试恢复 `reset_method`：写回 `flr bus` 报 EINVAL；写 `default` 成功，但当前重新探测只列 `flr`。这是当前启动的 sysfs 状态，未改内核启动参数或持久配置，未声称原有两项已恢复。

## 恢复后先验收 GPU

在本仓库执行以下检查，只有全部通过才启动实验。当前故障状态下不要重复运行评分碰运气。

```bash
cd /home/agiuser/ycy/blackwell-diffusion
nvidia-smi
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available()
x = torch.eye(64, device='cuda', dtype=torch.float32)
y = x @ x
torch.cuda.synchronize()
assert torch.equal(x, y)
print('CUDA actual matmul passed:', torch.cuda.get_device_name())
PY
cat /sys/bus/pci/devices/0000:02:00.0/current_link_speed
cat /sys/bus/pci/devices/0000:02:00.0/current_link_width
journalctl -k -b --no-pager -g 'Xid|AER:|PCIe Bus Error'
```

核对本次恢复/运算之后是否出现新增同类错误，记录链路；故障前 PCIe 宽度未留存，不据故障后的 x2 推断故障前配置。已有性能测量仍是原环境测得，后续若硬件配置改变，分别记录。

## 恢复原服务

若 `systemctl --user show nvfp4-frozen-campaign-20261206.service -p LoadState -p ActiveState` 显示原 unit 仍已加载且 failed/inactive，执行：

```bash
systemctl --user reset-failed nvfp4-frozen-campaign-20261206.service
systemctl --user start nvfp4-frozen-campaign-20261206.service
```

若整机重启导致原 unit 为 not-found，则按原参数创建一次：

```bash
systemd-run --user \
  --unit=nvfp4-frozen-campaign-20261206 \
  --description='Frozen SANA FLUX PixArt NVFP4 evaluation' \
  --working-directory=/home/agiuser/ycy/blackwell-diffusion \
  --property=StandardOutput=append:/home/agiuser/ycy/blackwell-diffusion/artifacts/logs/resume_frozen_systemd_1206.log \
  --property=StandardError=append:/home/agiuser/ycy/blackwell-diffusion/artifacts/logs/resume_frozen_systemd_1206.log \
  --setenv=PYTHONPATH=src:vendor/deepcompressor \
  --setenv=HF_HUB_OFFLINE=1 \
  --setenv=TOKENIZERS_PARALLELISM=false \
  --setenv=OMP_NUM_THREADS=8 \
  --setenv=MKL_NUM_THREADS=8 \
  /home/agiuser/ycy/blackwell-diffusion/.venv/bin/python scripts/execute_frozen_campaign.py
```

原 unit 若已 active，不再创建第二个队列。以上命令只保存在此，尚未在故障 GPU 上执行。

## 续跑内容

- SANA 四组各 5000 图及评分已完成；FLUX 四组各 5000 图已生成。共 40,000 张，无需因硬件故障重新生成。
- FLUX 尚无完整 metrics.json。BF16 在 FID CUDA 阶段失败，其前四项内存中结果没有完整落盘；按原 CUDA 五指标配置重新评分，不跳过 FID、不拼接半成品。
- 原队列会复用已完成图像、评分及有效 benchmark，接着完成 FLUX 四组评分及报告，再进入 PixArt 五组。
- 冻结 runtime/scorer/config 未改；后续先读完整结果、看图，再依据 `GOAL_CONTINUATION.md` 继续真实研究。13 组只是阶段 0，不能据此结束总目标。
