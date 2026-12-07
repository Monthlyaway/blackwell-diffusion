# PixArt-Σ 普通生成图的直接 FID 秩搜索

在同一批 100 条提示词上生成 300 张图，以三组完整权重中最低的实测图像 FID 选择赢家。确认阶段固定该选择，在另外 400 条提示词上与两个统一秩对照比较。三种权重都使用原生 NVFP4 仿射层，普通推理分辨率为 1024×1024、20 步、CFG 4.5、batch 1。[实验登记](protocol.json)

| 配置 | R16 投影 | R32 投影 |
| --- | ---: | ---: |
| 统一 R16 | 280 | 0 |
| 统一 R32 | 0 | 280 |
| 混合秩 | 253 | 27 |

混合模型替换 5 个文本 K 投影和 22 个文本 V 投影。每个替换包含量化残差主支路和对应的低秩因子。层级分配来自已经冻结的 8 条校准提示词拟合，另用 8 条提示词报告局部注意力输出误差。[来源分析](../report.md) · [逐层映射](../rank_map.json) · [完整物理权重记录](weights.json)

搜索和确认分别包含 MJHQ 的 10 类，每类各 10 或 40 张。两批样本彼此独立，分别排除了原始 128 条校准清单、历史 32+96、原始 test5000、已登记 final5000 的样本 ID、文件名、规范化提示词、提示词/种子组合及 MJHQ 图像 ZIP 的 CRC/长度组合。逐张比对了本地参考 JPEG 与 MJHQ 归档字节。此前的轨迹研究使用过这两批开发提示词，其 R32 在 400 张普通生成上的结果当时已经公开。[样本隔离与文件校验](protocol.json)

搜索重新生成完整三组，因为此前的搜索图使用固定归约顺序。确认中的 R32 质量复用已核验的 400 张普通生成图及对应 Inception 特征。若赢家为统一秩，确认新增 400 张 R16 图。若混合秩胜出，确认新增 R16 和混合秩各 400 张。每个阶段分别对该阶段的全部独立权重交错计时，每组预热 3 次并同步计时 10 次，以中位数作为单图延迟。报告同时给出赢家分别减去两个对照的 ΔFID400 和 10 个类别均衡删除组的配对近似 95% 区间。

## 复现

从仓库根目录执行。实验登记和测试使用 CPU。已冻结的登记与权重可重复核验。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/pixart_rank_fid.py prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_pixart_rank_fid test_pixart_rank_fid_weights
```

GPU 可用后执行以下命令。也可将 `run` 拆为 `search` 和 `confirm` 两次调用。各阶段按提示词保存图像和校验值，可重启续跑。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/fid_research/pixart_rank_fid.py run
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/pixart_rank_fid.py verify
```

`search/selection.json` 记录三个实测 FID100 和选中的完整权重。确认结束时写入 `results.json`、`report.md`、`fid_latency.png` 和 `completion.json`。实际生成后，CPU 复核会从已校验的特征重算搜索 FID、选择、确认 FID 和配对区间，再比对同轮计时和产物哈希。
