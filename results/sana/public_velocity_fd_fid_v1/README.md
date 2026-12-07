# 静态 SANA 输出头的配对监督与分布监督

在相同的 8 条速度场轨迹上，用配对最小二乘和逐时间步边缘高斯 Fréchet 距离分别拟合 32 个通道缩放与 32 个截距。两组解都已折叠进同样大小的 BF16 输出头。原版 SANA Nunchaku 检查点的 160 个原生 NVFP4 逻辑投影保持启用，每组均以同一个输出头执行全部 20 步。这个比较源于另外 8 条速度轨迹上出现的代理指标排名差异，登记于首次图像 FID 搜索结果产生前。[速度场分布结果](../public_velocity_fd_v1/report.md) · [图像评测协议](protocol.json)

| 组别 | 物理输出头 | 搜索图像来源 |
| --- | --- | --- |
| stock | 原版检查点 | 姊妹实验的两个独立生成会话 |
| static | 配对最小二乘 | 与 stock 同场，复用两个实际生成会话 |
| moment | 通道边缘分布拟合 | 两个新的独立进程，每个生成 400 张 |

三个头在同样的 400 条 MJHQ 搜索提示词、种子和 JPEG 上分别得到两次 CleanFID400。按两次完整 FID 的算术均值选择，精确相同时优先 stock，其次 static，再次 moment。搜索中 moment 与两个对照在不同进程运行，各次分差同时包括进程间生成波动；两次重复使用同一批提示词。选择文件保留逐次及平均 FID、所有配对差异、删除组区间、相同 PNG 数和逐特征重复均方差。

两个实验都冻结赢家后，再在另外 400 条提示词上生成 1,200 张新图。三个固定头在同一进程内逐提示词交错生成。主要比较是 **moment − static 的 FID400**，无论哪一个头赢得搜索都报告。次要比较包含两个头分别相对 stock 的差值，以及预先选出的头相对 stock 的差值。每个删除组在每类删去 4 张图，使用十组配对删除获得近似 t(9) 95% 区间。这个确认集与本次搜索和速度拟合分离，曾用于此前的 SANA depth 开发。

每次新的生成使用独立尝试目录。观察器在质量阶段验证每张图的 20 次实际头调用，同时将像素摘要绑定到原始 PNG。三个头常驻。确认延迟在同一进程中单独计时，每个头交错预热 3 次、同步计时 10 次，包含缓存嵌入读取、去噪和 VAE 解码。计时前移除质量观察器并核对权重和存储地址，计时后再次核对。

## 两轮图像 FID 搜索

| 固定输出头 | A 的 FID400 | B 的 FID400 | 平均 FID400 ↓ |
| --- | ---: | ---: | ---: |
| 原始 stock | 103.7008 | 103.6029 | **103.6518** |
| 速度 MSE 拟合 static | 104.0718 | 105.0093 | 104.5406 |
| 速度场边缘 Fréchet 拟合 moment | 103.7711 | 103.9291 | 103.8501 |

400 个独特提示词、两次原生生成后，按搜索 FID 冻结了原始头。moment 相对 static 的平均 ΔFID400 为 **−0.6905**，配对删组近似 95% 区间为 **[−1.8308, +0.4498]**；相对原始头为 **+0.1982 [−0.3728, +0.7693]**。搜索阶段的 moment 独立于对照进程。三种头在两次生成之间各有 400/400 张 PNG 发生变化。独立确认会在同一进程内交错生成这三组图。[分数、权重与配对删组](selection.json) · [两项实验冻结回执](both_selections.json)

用 `scripts/fid_research/verify_sana_head_fids.py` 分别传入本目录与姊妹实验的 `search-a`、`search-b` 子目录，可以核验四个生成会话的原始运行绑定并从图像特征直接重算表中六个标准 FID。

## 独立确认的图像 FID 与延迟

冻结两项研究的选择后，另取 400 条提示词，在同一个新进程中为每个提示词交错生成三张 1024×1024 图像。两轮搜索的赢家原始头在这批图上仍有最低的 FID。该面板与本次搜索、速度场拟合分离，曾用于此前 SANA depth 的开发。[提示词面板记录](protocol.json) · [确认结果](confirmation.json)

| 静态原生部署 | 留出 FID400 ↓ | 单图中位耗时，秒 | 相对原始头 ΔFID400（近似 95% 区间） |
| --- | ---: | ---: | ---: |
| 原始 stock | **104.7048** | 0.5603 | 0 |
| 速度 MSE 拟合 static | 105.1836 | 0.5607 | +0.4789 [−1.7013, +2.6591] |
| 速度场 Fréchet 拟合 moment | 105.6689 | 0.5611 | +0.9641 [−0.5330, +2.4612] |

主要比较 moment 减 static 在搜索中的两轮平均为 −0.6905，在独立确认中为 **+0.4852 [−0.9573, +1.9277]**。速度分布上的改善未在这批图像上复现为 FID 改善。区间来自十组类别平衡的配对提示词删除。三种部署在同一张 RTX 5090 上各预热三次、同步计时十次，moment/static 的中位耗时比为 1.0006。先前姊妹实验在这批提示上独立运行了另一遍 stock，得到 104.4974；表中各项差值始终使用当场的 104.7048 作为 stock 对照。[原始 FID 与图像特征哈希](confirm/completion.json) · [完成回执](completion.json) · [姊妹实验的独立 stock 计时](../public_velocity_fid_v1/confirm/latency.json)

在仓库根目录运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/fid_research/verify_sana_head_fids.py results/sana/public_velocity_fd_fid_v1/confirm` 可使用保存的特征独立复算表中三个 FID。

## 顺序执行

从仓库根目录执行。两次搜索以及两个确认阶段各使用独立 GPU 进程。任一确认任务的前置凭据为本目录的 `both_selections.json`。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
moment=scripts/fid_research/sana_public_velocity_fd_fid.py
schedules=scripts/fid_research/sana_public_velocity_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$moment" prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$schedules" search-a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$schedules" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$schedules" select
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$moment" search-a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$moment" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$moment" select
test -f results/sana/public_velocity_fd_fid_v1/both_selections.json
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$schedules" confirm
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$moment" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$schedules" verify
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$moment" verify
```

`selection.json` 与 `selected_head.safetensors` 保存冻结赢家和可部署头。`both_selections.json` 将两个研究的冻结文件绑定在一起。`confirmation.json` 包含所有确认 FID、配对差值、计时来源、特征和物理权重哈希；`completion.json` 记录完整独立确认的签名和图像计数。
