# SANA-1.6B 输出头的双重复 FID 搜索

在图像搜索评分前，可以先明确局部误差会选哪一臂。用此前 8 条留出速度轨迹的逐步数据等权平均，`late` 取原始头前 8 步和对角头后 12 步的误差。两种局部计算均选 `late`。这些误差来自原始头推进的固定潜变量，三臂的闭环图像则由各自头输出推动全部 20 步。[逐步误差源数据](../public_velocity_v1/fit/result.json)

| CFG 速度相对同输入 BF16 教师的 MSE，越低越好 | stock | static | late |
| --- | ---: | ---: | ---: |
| 每步 16 个空间位置，重放实际折叠后的头权重 | 0.056437 | 0.054847 | 0.054437 |
| 每步 1,024 个位置，重放通道仿射与分支 BF16 舍入 | 0.053471 | 0.051980 | 0.051630 |

三种推理配置共享公开 Nunchaku NVFP4 检查点、160 个原生低精度逻辑投影、同一 20 步求解器及 CFG 4.5。每张图在 1024×1024 下单独生成。

| 配置 | 第 1–8 次输出头调用 | 第 9–20 次输出头调用 |
| --- | --- | --- |
| stock | 原始 BF16 头 | 原始 BF16 头 |
| static | 拟合的对角头 | 拟合的对角头 |
| late | 原始 BF16 头 | 拟合的对角头 |

切换位置取自先前 8 条拟合、8 条留出速度场轨迹的步序分析。由于这些结果决定了候选配置，16 条轨迹全部属于本轮开发数据。每个原生头只占常驻的一套参数，按实际调用计数切换，图像内不拷贝权重。普通各组使用相同的被动观察器，验证每次图像实际访问的 20 个头，并将其开销计入确认阶段延迟。[局部速度场证据](../public_velocity_v1/fit/report.md) · [预注册协议与物理指纹](protocol.json)

两次独立进程分别在相同的 400 条 MJHQ 提示词和种子上，为三种配置各生成 400 张图。两次进程的局部配置顺序在 341 条提示词上不同。每个进程单独按完整的 400 个生成特征和 400 个真实特征计算标准 CleanFID。**选择两次 FID 算术平均值最低的配置**，精确平分时依次取 stock、static、late。10 个删除组各含每个类别 4 条，用同一组索引从两个进程和所有配置中同时删除，加算平均分差的配对区间。

确认使用另外 400 条提示词，只生成预先选中的配置和 stock。若 stock 获胜，两种身份共用一份生成和计时。此确认面板曾用于 SANA 深度校准开发，与此前公开检查点评估的 400 条提示词不同。已核验搜索、确认、16 条速度校准、先前公开确认集和两份 5000 张清单的样本隔离。只有与 stock 不同的赢家满足确认 ΔFID<0、同场中位延迟比≤1.05 时，才有一次更大 final5000 的登记名额。

## 两次搜索的实测结果

两次独立进程共生成 2,400 张图，覆盖同样的 400 个提示词和种子。根据预注册的平均 FID400，**保留原始头 stock**。局部速度场 MSE 最低的 late 在第一轮排第一，第二轮排第二。全程校准在两轮均排第三。[冻结选择与九项配对比较](selection.json) · [第一轮](search-a/completion.json) · [第二轮](search-b/completion.json)

| 物理配置 | 搜索 A | 搜索 B | 平均 FID400 ↓ | 平均 ΔFID 对 stock（近似 95% 区间） |
| --- | ---: | ---: | ---: | ---: |
| stock | 103.7008 | 103.6029 | **103.6518** | 0 |
| static | 104.0718 | 105.0093 | 104.5406 | +0.8887 [−0.0043, +1.7818] |
| late | 103.5502 | 104.7707 | 104.1605 | +0.5086 [−0.6791, +1.6963] |

区间通过十组配对删除提示词计算。每次删除时两次进程使用相同的剩余行，因此只反映搜索提示词分组的敏感性。选择文件与部署权重均已冻结。按照只验证赢家和原始头的协议，两者现在共用一套独立确认图和一份延迟。[选定头权重](selected_head.safetensors)

在仓库根目录运行下列命令，可对照已发布的特征、提示词顺序和评分器指纹，独立复算表中六个 FID。

```bash
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/fid_research/verify_sana_head_fids.py \
  results/sana/public_velocity_fid_v1/search-{a,b}
```

## 独立确认

冻结的赢家 stock 在另一组 400 条 MJHQ 提示词上得到 **FID400 104.4974**。同一张 RTX 5090 上，预热三次、同步测量十次，单图中位耗时 **0.5611 秒**，范围为 0.5535–0.5728 秒。确认集与本次训练和搜索分离，先前用于 SANA depth 开发。[生成特征](confirm/features/stock.npz) · [确认结果](confirmation.json) · [原始计时](confirm/latency.json)

协议规定按搜索赢家与原始头的物理身份去重，因此本轮确认共生成 400 张图。赢家与对照的差值恒为零，后段校准头没有进入本次确认。此分支未获得额外的 FID5000 名额。[完成回执](completion.json)

## 生成和选参

从仓库根目录用独立进程依序执行。两次搜索各需 1,200 张普通生成图。每行都有独立 PNG 和运行记录，可从中断点继续。搜索与确认嵌入缺失时，会在其首次 GPU 阶段补齐并绑定有序哈希。确认延迟使用交错 3 次预热加 10 次同步测量，涵盖实际的头选择和生成图返回。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
driver=scripts/fid_research/sana_public_velocity_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" select
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

两个会话分别生成 `search-a/completion.json`、`search-b/completion.json`。`selection.json` 记录两次实际分数、均值、配对删除敏感性、选中头的 20 步顺序和权重哈希。`confirmation.json` 包含独立确认的 FID、配对差值与同步延迟。`completion.json` 为最终确认完成凭据。更大 final5000 的运行不在该驱动内。
