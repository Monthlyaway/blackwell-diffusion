# FLUX.1-schnell 上 FID 与配对 KID 的前瞻性选参对照

两种优化器在同一个已有低秩因子搜索空间内，用完全相同的生成结果选择原生 NVFP4 的注意力和前馈增益。这个实验测量监督信号对落地参数的影响。历史上配对 KID 较容易识别 I3 比 SVD32 差，本次的五组参数不同，可以检验这一现象能否推广。[历史对照](PAIRED_TERMINAL_OBJECTIVES.md)

在当前 FLUX 增益搜索产生首轮图像之前，已登记搜索方向、两个选择规则、同分处理、主对比和验证面板。128 个查询 prompt 上分别生成五组 1024×1024 四步图像。零增益变更、注意力减或增 1/16、前馈减或增 1/16 各有 128 张，共 640 张。模型使用自定义 rank32 SVD32 原生状态。选择器共同复用首轮缓存的每一张图片及其 clean Inception 特征。先核对生成图 SHA256、有序 ID、原生参数、代码与软件版本，再在缓存特征上重新计算实际 FID。[冻结协议](../results/flux/prospective_supervisors_v1/protocol.json)

- FID 选择器取五个查询 FID128 中的最小值。候选和 MJHQ 参考使用相同的 128 个查询位置。
- 配对 KID 选择器比较每张候选图与当次原生 SVD32 查询图的核特征差，通过 1499 个历史 SVD32 和参考图对估计锚点核均值，再加去对角的二阶 U 统计项。锚点不含本轮查询、旧 256 图确认或新 2000 图验证中的 ID 或规范化文本。锚点两端各需 1499 个已缓存的历史特征。锚点在 CPU 提取，本轮查询在 GPU 上关闭 TF32 提取，两者使用同一 clean Inception 权重。本实验不需重新生成锚点。
- 候选按登记顺序比较，遇到完全同分保留较早者。两位胜者写入 `selection.json`，随后才开始验证生成。旧 256 图确认成绩不参与任何决策，验证目录单独建立。

验证使用同一份 `verification2000` 中的 2000 个类别均衡 prompt、种子及对应的 MJHQ 参考。两个胜者、SVD32 原生基线和官方 Nunchaku 原生权重均通过相同 RTX 5090 路径重新生成，配置相同的角色只算一臂。需新增 4000–8000 张验证图。主对比为 KID 胜者减 FID 胜者的 FID2000，负数支持 KID 选择。如果胜者相同，主对比恒为零。另记录两位胜者分别减原生 SVD32 与官方权重的差值。不同配置的比较采用十次配对删组计算近似 t 区间，每组同时删去 200 个候选、对照及对应参考样本。区间反映固定扩散种子下的 prompt 组成敏感性。多次比较所产生的区间未做多重性调整。

延迟评测包含缓存文本嵌入的读取、去噪、VAE 和 PIL 转换，每组预热 3 次、正式测量 10 次，CUDA 同步。每个不同的胜者与 SVD32 交替测速；官方模型单独加载测量。`confirmation.json` 和 `latency.json` 将保存主对比、次对比、特征哈希与原始计时。此次使用的是验证集，最终 5000 图清单继续留给锁定方案。

## 复现

先在 CPU 验证及登记协议。在 `direct_fid_gains_v1/rounds/0.json` 产生后，可在 CPU 单独冻结两位胜者。最后在原搜索使用的 Python 环境和数值策略下串行运行完整验证。默认输出为 `results/flux/prospective_supervisors_v1`。[实现](../scripts/fid_research/compare_flux_supervisors.py)

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/compare_flux_supervisors.py --plan-only
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/compare_flux_supervisors.py --select-only
.venv/bin/python scripts/fid_research/compare_flux_supervisors.py
```
