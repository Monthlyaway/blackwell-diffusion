# 2026-12-06 FLUX 评分期间 GPU 掉线诊断

诊断时间：2026-12-06 18:44 CST。本次子任务仅进行了 CPU / 只读诊断；没有重启服务、GPU reset、模块卸载、PCI 写入、kill 或评分配置修改。

## 结论

这是已被内核确认的 GPU / PCIe 设备掉线。驱动明确要求 **Node Reboot Required**，因此不能仅通过重启 Python 评分进程恢复。评分代码在 FID Inception CUDA 调用处报告异常，但该调用栈不能证明 FID 实现导致故障。

最小有依据的恢复路径是由主进程保存续跑信息后恢复节点（驱动建议节点重启），待设备重新可用后继续同一冻结评分。若主进程另选在线 reset / 驱动恢复，它属于尝试，成功不能由 `lspci` 仍能列出设备来判定；需要 NVML 可用和一次 CUDA 实际运算成功。本文不执行恢复操作。

## 直接证据

- `artifacts/logs/flux_test5000_score.log`：`evaluation.py:263` 的 `model(torch.stack(tensors).to(self.device)).cpu().numpy()` 抛出 `RuntimeError: CUDA error: unspecified launch failure`。
- `systemctl --user show nvfp4-frozen-campaign-20261206.service`：`ActiveState=failed`、`SubState=failed`、`MainPID=0`、`Result=exit-code`、`ExecMainStatus=1`，退出时间 **18:40:18 CST**。
- `journalctl -k` 可读。18:30–18:42 窗口内，PCIe 错误从 **18:40:02** 开始，包含 10,915 行 `PCIe Bus Error`；大量 `RxErr`、`BadTLP`、`BadDLLP`、`Rollover`、`Timeout` 在掉线前出现。
- **18:40:16**：GPU `0000:02:00.0` 和同设备音频功能 `0000:02:00.1` 均出现 `AER: PCIe Bus Error: severity=Uncorrectable (Fatal), type=Inaccessible`。
- 同秒 NVIDIA 驱动记录：

```text
NVRM: Xid (PCI:0000:02:00): 69, pid=2413505, name=python, Class Error: ChId 0004, Class 0000cec0, Offset 00000188, Data ffffffff, ErrorCode 0000000c
NVRM: Xid (PCI:0000:02:00): 79, pid=2413505, name=python, GPU has fallen off the bus.
NVRM: Xid (PCI:0000:02:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)
```

- **18:40:17**：上游端口 `0000:00:06.0` 两次记录 `AER: device recovery failed`。
- 18:43–18:44 只读检查：`lspci` 仍能列出 `10de:2b85` 且绑定 `nvidia`；这与 CUDA / NVML 已失联并不矛盾。
- sysfs 的 GPU 和上游端口均报告 `current_link_speed=32.0 GT/s PCIe`、`current_link_width=2`，最大支持 `32.0 GT/s`、`16` lane。没有本次故障前的对应 sysfs 快照，因此只能报告当前 x2，不能断言本次故障把 x16 降成了 x2。
- sysfs 上游端口 `aer_rootport_total_err_cor=13058`、`aer_rootport_total_err_fatal=1`；GPU correctable 总计 1455，其中 `Rollover=1124`、`Timeout=1454`。这些是累计计数，不是单次故障事件数。
- Xorg PID **8715** 当时仍存在。若选择在线模块恢复，它可能阻止释放 NVIDIA 模块；本子任务未停止它。

## 根因边界

PCIe 物理 / 链路层错误先发生，随后两个 PCI 功能不可访问并触发 Xid 79，足以支持“设备 / 链路故障”判断。现有日志无法在插槽/连接、供电、主板链路、GPU 固件/驱动等原因间继续唯一归因，也没有证据要求修改冻结 scorer、降低模型规模或更换指标。Xid 69 与评分 PID 的关联不单独证明评分 kernel 有缺陷。

## 恢复与续跑注意点

1. 保存本次日志和当前冻结计划后，由主进程负责恢复。Xid 154 的明确恢复动作是节点重启；避免循环重启评分服务来碰运气。若节点恢复后设备仍不可用，则进一步重置电源 / 硬件排查是下一层恢复，不能假定已经解决。
2. 恢复后先确认 NVIDIA 设备可读、无同类新增 AER / Xid，并做一次 CUDA 实际运算验证，再启动唯一实验队列。记录恢复后的 PCIe 链路速率和宽度；若与既有性能测量环境发生变化，性能解释应保留该事实。
3. 保留已生成的 FLUX 四组各 5000 张。无需为了本次评分错误重新生成；`run_experiments.py` 已有按已有图像和记录跳过的续跑逻辑。
4. 本次读取 `results/flux/test5000/*/metrics*` 尚无匹配文件。`score_runs.py` 仅在一个 run 的全部指标完成后原子写出 `metrics.json`，因此 BF16 此前在内存中算过的 CLIP / IR / LPIPS / PSNR 没有可复用的已落盘完整结果，需按原命令重算该 run 的全部指标。不要拼接不完整均值或绕过 FID。
5. 保持原 `--device cuda`、4 个评分 CPU 线程、五指标顺序、数据 manifest、scorer 及冻结配置。`score_runs.py` 会核对图像/配置/source hash，只有 `scoring_request` 完全一致的既有完整指标才会跳过。
6. 完成 FLUX 统一评分后继续 PixArt；总研究 goal 仍未完成。

可重读的关键日志命令：

```bash
journalctl -k --since '2026-12-06 18:40:00' --until '2026-12-06 18:40:20' --no-pager -g 'Xid|severity=Uncorrectable|device recovery'
```

## 18:50 后追加：机器人 live 服务约束下的在线恢复判断

本节只读分析，不执行任何恢复命令。主进程补充：不能整机重启；display-manager 已停，SIGKILL 后 Xorg 仍在；已做 GPU FLR，返回 0，但 NVML 仍不可用。

### 当前更具体的证据

- `lspci -t` 和 sysfs 实际路径确认：`0000:00:06.0` 的 secondary/subordinate 均为 **02**，下游仅 `02:00.0` NVIDIA GPU 与 `02:00.1` NVIDIA 音频。IOMMU group 14 也只有这两个功能。网卡 `83:00.0/.1` 和 NVMe `01:00.0` 在其他分支。
- 因而该端口的 **subordinate bus reset** 在 PCI 拓扑范围上只重置 GPU 及 HDMI 音频，不重置网卡、磁盘或机器人连接所在的其他 PCI 分支。它仍会影响依赖该 GPU / HDMI 音频的服务；拓扑隔离不等于能保证整个内核不受一个已故障驱动的影响。
- 当前 GPU 与音频 sysfs 都显示 **2.5 GT/s ×2**；FLR 前为 32.0 GT/s ×2。当前数值可能涉及空闲状态，不能仅凭它宣布链路再次异常。
- Xorg 8715 仍为 **R**、1 个线程，`SigPnd=0x100`、`ShdPnd=0x4100`，其中 SIGKILL 位已挂起但尚未退出。说明继续发送 SIGKILL 没有新增价值。普通用户不能读取其内核 stack；应由主进程有权限的只读调用检查具体等待/自旋位置。
- `/proc/modules`：nvidia_uvm usage 8、nvidia_drm 6、nvidia_modeset 11、nvidia 124。模块使用计数不是精确的 GPU 文件句柄数，但与尚不能正常卸载一致。
- 已读当前安装的 NVIDIA **570.153.02** 驱动源码 `/usr/src/nvidia-570.153.02/nvidia/nv-pci.c:982`。`nv_pci_remove()` 在非 eGPU 的 `nvl->usage_count != 0` 时明确进入 **无超时 while 循环**，每 500 ms 释放/重新获取锁后重查，注释写明不能直接返回以免破坏状态。它还会先等待 open queue 和 `ldata_lock`。
- **unbind 和 PCI remove 都进入这一 remove 回调**。remove/rescan 不会绕过持卡客户端，也不能修复一个卡在 remove 回调里的解绑操作。若调用进入内核等待，用户态 `timeout` 不能保证该 sysfs 写操作被撤销或终止。

### 具体建议：当前不要先做 unbind / remove

现状下直接 `unbind/rebind` 的障碍首先是旧客户端不能退出；`remove/rescan` 的障碍相同且多了重新枚举环节，因此后者不比前者更有把握。即使 FLR 修复了硬件，NVIDIA 的旧 RM / 客户端仍可能保留 lost 状态。

如主进程决定再尝试一次在线恢复，当前有合理依据且物理范围最小的硬件步骤是该独占 GPU 分支的 **一次 subordinate reset**，使用内核现成接口（确认为存在），不手工改 PCI bridge control、不删除 root port：

```bash
sudo sh -c 'printf "1\n" > /sys/bus/pci/devices/0000:00:06.0/reset_subordinate'
```

这比重复 FLR 多覆盖了 GPU 两个功能及其下游总线，有机会让硬件返回可访问状态、使旧客户端走完失败退出路径；**不能承诺它清除驱动 lost 标记，也不是 NVIDIA Xid 154 所保证的恢复方式**。在仍绑定驱动时做硬件 reset 有实际内核风险；主进程应把它作为一次有限的恢复尝试，不应并行发起 reset / unbind / remove。

在执行前，主进程应以特权只读确认 `/dev/nvidia*` 和该 GPU 对应 DRM 节点的持有者，避免把真实机器人进程当作残留实验进程结束。可读取 `/proc/8715/stack` 判断 Xorg 卡在何处。

### 该次尝试之后的最少分支

1. **Xorg / 其他持卡客户端仍不能退出，或 sysfs 写操作不返回**：停止进一步在线 reset、unbind、remove；不要开第二个写操作，也不要 force-rmmod。此时 driver remove 的已知无限等待条件仍存在，在线 rebind 没有可靠前置条件。应保留机器人 live 服务和现场，GPU 研究暂时无法恢复到可运行状态。
2. **客户端释放，NVML 已恢复**：一次 CUDA 实际运算通过且无新增 Xid / AER 后，恢复原唯一队列；无需 remove/rescan。
3. **客户端已释放，但 NVML 仍失败**：此时才有条件重建该卡的驱动状态。优先正常卸载空闲 NVIDIA UVM/DRM/modeset 模块，再选择常规驱动重新加载，或仅对本卡做下面的 unbind/rebind。不要 `rmmod -f`。如果正常模块卸载仍报 in use，需要查明持有者，不能把失败当成功继续。

仅当所有持有者已退出、没有前序挂起的恢复写操作时，设备局部解绑/重新绑定命令为：

```bash
sudo sh -c 'printf "0000:02:00.0\n" > /sys/bus/pci/drivers/nvidia/unbind'
# 只有上一步已结束、device/driver 链接已消失后，才能执行下一步。
sudo sh -c 'printf "0000:02:00.0\n" > /sys/bus/pci/drivers/nvidia/bind'
```

若 bind 返回错误或 NVML / CUDA 仍失败，不重复循环。PCI remove/rescan 只有在上述正常解绑已经成功、确实需要重新发现 PCI 设备时才有额外价值；当前 GPU PCI 设备一直存在，因此**它不是最小下一步，也没有证据显示成功率高于重新绑定**。若后续确需 rescan，作用于 `0000:00:06.0/rescan` 即可，无需全系统 PCI rescan。不要 remove 上游 root port。

恢复成功标准：NVML 正常识别相同 GPU，CUDA 实际运算完成，驱动无新 Xid 79/154，恢复窗口无持续 AER 错误。`reset` 返回 0、PCI ID 可读、driver 链接存在都不足以单独证明成功。

### 18:51 尝试后的最终在线恢复边界

主进程报告已执行上述一次 `00:06.0/reset_subordinate`，返回 0，但 `nvidia-smi` 仍报 Unknown Error。本子任务随后独立只读确认：Xorg 8715 仍为 `R+`，SIGKILL 仍挂起（`SigPnd=0x100`、`ShdPnd=0x4100`），GPU 仍绑定 nvidia；内核 **18:51:10** 新增 3 行上游端口 `RxErr`。

因此前述分支 **1** 已触发：FLR 与一次局部总线 reset 都没有恢复 NVML，也没有释放被卡住的客户端。现在不继续 unbind / remove / rescan / force-rmmod；本机驱动源码显示它们不能绕过持有者，继续尝试会添加无法可靠终止的内核等待，且没有新增恢复依据。不得为实验重启仍承载真实机器人 live 服务的整机。

主进程负责恢复 `reset_method` 原值、保存冻结实验续跑入口与现场。GPU 侧实验目前确实停止，不能以“等待评测”描述；恢复需要可安排的设备/节点维护窗口或外部硬件状态改变。本文并不要求终止其他可独立推进的研究工作，也不把总 goal 标为完成。


## 2026-12-06T19:31:41+08:00 外部重启后恢复

新boot ID `dcdfa557-ddca-4419-949d-2a7d0aa60274`；NVML恢复，RTX5090 UUID与故障前一致。实际CUDA矩阵乘与同步/结果检查通过。驱动570.153.02、PyTorch2.7.0+cu128保持不变；空闲PCIe为2.5GT/s ×2。启动及验收窗口未发现Xid/PCIe Bus Error。原transient unit重启后not-found，已按原参数重建，PID9355、active/running；复用已有生成和SANA评分。恢复时占卡的coap-vision.service已按用户授权正常stop，未disable/mask。主进程未执行整机重启。


## 20:02 恢复后的原评测通过故障点

FLUX BF16的5000张原CUDA五指标已完整落盘，FID为18.987379436312494、status=ok/count=5000；此前故障发生的FID阶段本次实际完成。19:30以来内核日志没有新的Xid或PCIe Bus Error。原评分进程22722继续后续量化组，主服务9355保持active。硬件恢复已由真实完整评分进一步确认，无需重复在线恢复操作。
