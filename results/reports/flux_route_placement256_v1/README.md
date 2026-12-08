# FLUX 按图像 FID 学到的增益该用在哪条提示上？

在同一批 256 条历史提示上，每一类 MJHQ 提示使用高增益的次数保持不变，只在类内打乱哪些提示用高增益。每次从两个原生 NVFP4 端点为每条提示选一张实际生成的 PNG，对 256 张匹配真实图重新计算 FID。冻结的 schnell 策略在两种模型上的得分均低于 255 次随机分配的均值。schnell 有 31 次随机分配取得更低的 FID，dev 使用本模型文本时有 15 次。[事前固定的置换协议](design.md) · [逐次图像 FID](results.json)

| 生成模型与路由输入 | 高增益条数 | 冻结决策 FID | 类内置换平均 FID | 冻结减置换平均 | 置换 FID 5%–95% | 包含观测值的下尾秩 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| schnell，256 位置 | 128 | 134.16409 | 134.81937 | −0.65528 | 133.82902–135.74897 | 32/256 |
| dev，复用 schnell 的决定 | 128 | 132.13392 | 132.55804 | −0.42412 | 131.74457–133.41228 | 52/256 |
| dev，读取自身 512 位置 | 112 | 131.67521 | 132.50296 | −0.82775 | 131.66684–133.33780 | 16/256 |

dev 上改读自身文本后，有 80 条路由发生变化，原始 FID 下降 0.45871。将两套决定用同一个类内排列移动，保留每类的两套高增益条数及其交集，平均差为 −0.05509，两者相差 −0.40363。255 次配对置换中有 72 次改善更大，配对差的 5%–95% 范围为 [−1.05959, +0.90482]。本批数据中具体提示的选择影响点估计，其影响落在置换的常见范围内。

全部数值复用固定提示、种子、实际端点图与原始匹配参考，无新增 GPU 生成。原始 256 图的得分在本次诊断前已知。置换分位数衡量同一批图对分配方式的敏感性。未测这批置换的动态推理时长。独立 SVD 复算了全部 768 个 FID，最大绝对差为 1.65e−10。[历史 schnell 实验](../../flux/policy_expected_fid_exploratory_v1/README.md) · [原生 dev 端点与冻结决策](../../flux_dev/schnell_policy_transfer_v1/README.md) · [计算程序](../../../scripts/fid_research/flux_route_placement256.py)

```bash
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor \
  .venv/bin/python scripts/fid_research/flux_route_placement256.py measure
```
