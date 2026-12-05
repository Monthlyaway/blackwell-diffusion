# Blackwell NVFP4 图像 DiT 实验

在 RTX 5090 上测试附件末尾的七个方向：误差感知低秩、量化误差回归补偿、E4M3 block scale 搜索、激活 outer scale、通道分组、二维平衡舍入、ImageReward 配置搜索。研究依据和证据边界见 `notes/research_reading.md` 与 `notes/RESEARCH_PLAN.md`。

**研究进行中。当前原生内核测试和评分器检查不等于生成质量结论。** 真实模型与指标结果必须以对应生成目录的配置、样本清单、逐样本结果为依据。模型：PixArt-Σ、SANA-1.6B、FLUX.1-schnell 12B。

## 运行

Python 在 `.venv/bin/python`；外网下载代理为 `http://127.0.0.1:7897`。Python 依赖通过用户提供的内网索引安装，不走该代理。所有下载固定版本且校验 SHA256；模型和数据位于 `artifacts/`，上游仓库位于 `vendor/`。

```bash
export PYTHONPATH=src:vendor/deepcompressor
.venv/bin/python scripts/campaign.py prepare-pixart
.venv/bin/python scripts/research_queue.py baseline
.venv/bin/python scripts/research_queue.py weighted
.venv/bin/python scripts/research_queue.py scales
.venv/bin/python scripts/research_queue.py online
.venv/bin/python scripts/research_queue.py ranks
```

首轮以独立的 8 个校准 prompt、8 个层验证 prompt 和 32 个搜索 prompt 在 512 分辨率探索。所有候选用相同文本 embedding、种子、步数、分辨率和原生执行后端。后续扩展搜索集、组合候选，冻结选择后推进至 1024 和官方 MJHQ 5000 协议。

```bash
.venv/bin/python scripts/score_runs.py --manifest artifacts/data/search.json \
  --limit 32 --reference results/pixart/search512/bf16 \
  --runs results/pixart/search512/svd_iter_r32 results/pixart/search512/i1_error
```

`select_candidates.py` 在 search 集上实施 I7；禁止把最终 test5000 放入选择。`plot_campaign.py` 从真实计时和评分绘图，Q/DQ 与原生路径分开。PSNR/LPIPS 对比相同种子的 BF16 生成结果；FID 使用真实 MJHQ 图像。计时包含缓存 embedding 加载/传输、去噪、VAE 和 PIL，不包含文本编码、模型加载和 PNG 写盘。

## 实现与复现

- `src/blackwell_quant/calibration.py`、`scripts/calibrate_layers.py`：full39 smoothing 搜索、最多100步迭代 SVD、full-Hessian GPTQ 与 I1–I6。
- `src/blackwell_quant/native.py`：真实 Nunchaku CUDA FP4 路径；不存在 BF16 GEMM 替代的静默回退。
- `src/blackwell_quant/flux_fused.py`：按官方304个融合组安装候选，共享相同低秩预算。
- `src/blackwell_quant/runtime.py`：真实 diffusers 生成、跨步激活采集和缓存来源校验。
- `src/blackwell_quant/artifacts.py`：无损 FP4 artifact 存储，加载恢复原 float32 数值。
- `notes/evaluation.md`：数据拆分、真实指标、选择和绘图协议。

默认校准采用真实硬件的激活编码约定。高于2048输入维的加权协方差默认使用256块近似，随机 SVD、迭代与所有候选得分均记录。rank8 在当前内核中填充为实际 rank16；I4/I5/I6 的在线变换计入延迟。当前 I6 原生实现开销较大，只能视作待验证的质量候选。
