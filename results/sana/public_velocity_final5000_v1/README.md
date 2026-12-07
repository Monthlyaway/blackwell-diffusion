# SANA 输出头的条件 FID5000 终评

本驱动实现输出头开发协议预先分配的一个条件终评名额。冻结时尚未取得该研究的开发决策。SANA 使用原始 Nunchaku wheel、第三方 SVDQuant NVFP4 发布模型和 160/200 个原生低精度逻辑投影。输入尺寸 1024 px，每张图 20 步、CFG 4.5、batch 1，VAE 和输出头均保持 BF16。[原开发协议](../public_velocity_fid_v1/protocol.json) · [终评协议](protocol.json)

| 阶段 | 提示及样本量 | 决策 |
| --- | --- | --- |
| 搜索 | 同一组 400 个提示和种子，两个独立进程，stock、static、late 各生成两次，共 2400 张图 | 分别计算两个标准 Clean-FID400，取算术平均值最低的配置，平分按 stock、static、late 排序 |
| 独立确认 | 另外 400 个固定提示，stock 和选中配置，别名合并 | 赢家与 stock 不同，确认 ΔFID 严格小于 0，且同场中位延迟比 ≤1.05 时晋级 |
| 条件终评 | 原统一 MJHQ 5000 个提示、种子、JPEG 和簇，各类别 500 张 | 只评价晋级配置和 stock。以 10 个各含 500 个样本的平衡删除组报告配对差值与近似 t(9) 区间 |

通过开发阶段的 CPU 验证后，门控读取已验证的完成标记，并重放两次搜索的 PNG、特征、实际访问头的调用序列、进程标识，以及独立确认的 FID、顺序、权重词和原始耗时。门控先冻结 `decision.json`。未晋级时，这个文件就是终点，此时终评渲染数和计时数都为零。

若晋级，终评沿用先前原始发布模型在独立会话生成的 5000 张 stock 图像。该会话只激活 stock，运行时走原始发布模型的输出头。终评核对 donor 的验证标记、物理发布版本、行序、种子、参考 JPEG、嵌入哈希、逐图 PNG、绑定的普通特征、FID 和已记录的原始时钟。它要求两路真实图像的 5000 × 2048 特征逐元素一致。只有赢家新生成 5000 张质量图像，生成每张图时逐次核验实际执行的 20 个头，并保存对应的 RGB 回执。由于 stock 和赢家来自不同生成会话，这个对比包含普通发布模型跨会话的变动。[stock 生成协议](../public_bias_final5000_v1/protocol.json)

速度对比使用另外 26 次普通推理。stock 与赢家在同一新会话交错计时，均安装开发驱动的被动头调用观察器。前 3 个提示每组预热，随后 10 个提示每组同步计时，输入提示和种子配对。旧 stock 时钟只作为 donor 来源信息。比较使用本次两组中位数。

## 运行

从仓库根目录执行。每个阶段都会校验预登记、模型和原始 wheel。门控需要开发目录 `public_velocity_fid_v1/verified.sha256`。只有已晋级且 stock 的 `public_bias_final5000_v1/verified.sha256` 到齐后才运行终评。CPU 重放完成会生成此目录的 `verified.sha256`。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
driver=scripts/fid_research/sana_public_velocity_final5000.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
```

```bash
# Run only after decision.json reports promote=true and stock verification is complete.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" run
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

`confirmation.json` 记录赢家和 stock 的完整 FID、逐组删除结果、区间、实际头顺序的回执摘要、两组新计时及 stock 来源。`deployment/` 包含两套原始字序的 BF16 输出头、20 步日程、基础发布版本以及物理摘要。复用时从仓库环境载入该目录，观察器会验证每张图的执行序列，`restore()` 将管道恢复到初始状态。

```python
from sana_public_velocity_final5000 import OUT, load_export, read

folder = OUT / 'deployment'
arm = read(folder / 'deployment.json')['selected']
deployment = load_export(folder)
try:
    image = deployment.image(arm, row)  # MJHQ row with its cached SANA embedding
finally:
    deployment.restore()
```
