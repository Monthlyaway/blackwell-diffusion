# 离线校准成本：可以报告的范围

本记录只读取已有 JSON/JSONL，未加载权重、使用 GPU 或重跑校准。逐层汇总与来源 SHA256 保存在 `results/offline_cost_segments.json`。

现有记录能够说明离线工作量，但不能还原整个研究或每个算法从零开始的总耗时。`calibrate_layers.py` 的 calibration_seconds 是某层校准函数的 host 计时段；metric_seconds 另计，加载、激活采集、导出和任务调度未全包含，CUDA 同步点也不是专门的性能测量设计。部分候选共享 smoothing/SVD 缓存，必须保留命中数量；不能把这些有缓存的计时和独立基线作直接速度比。

| 模型 / 方法 | 层或融合组 | 已记录校准段之和（秒） | 解释 |
| --- | ---: | ---: | --- |
| PixArt SVD32 | 280 | 198.79 | 仅记录的校准段，非完整流程 |
| PixArt SVD+GPTQ | 280 | 357.79 | 279层复用低秩及smoothing |
| PixArt I1 combined | 280 | 26.29 | 全部280层复用smoothing |
| PixArt I3 output | 280 | 10.39 | 全部280层复用低秩及smoothing |
| PixArt I6 | 280 | 160.98 | 此项为离线段；不能混作约34秒的在线单图耗时 |
| SANA SVD32 | 200 | 114.15 | 仅记录段 |
| SANA I1 / I3 | 200 | 40.50 / 57.23 | 全部200层复用smoothing |
| FLUX SVD32 | 304 | 404.24 | 真实12B融合组，非小模型替代 |
| FLUX I1 / I3 | 304 | 160.61 / 229.74 | 全部304组复用smoothing |

全层离散 I2 的280条 refinement 记录之和为 **1457.62秒**，包括五个ridge候选和两个验证视图的搜索，不含父SVD、激活采集、最终compact导出及导出文件哈希。这是本次记录段的总和，仍不称作完整wall-clock。其更好的LPIPS参考保真度和ImageReward未明确提高，应与这一离线成本一起解释。

组合候选复用父层参数和timing元数据，不能把复制的数字再次累加为组合方法新增成本。重复/失败尝试不包含在本汇总中；每个(method,layer)仅保留最后一条有timing的成功记录。原始记录和所有失败日志仍保留。

硬件/软件：RTX5090、SM120、32GB，驱动570.153.02，Python3.11.15；完整包锁定见 `configs/python_freeze.txt`，上游commit见 `configs/environment.json`。在线最终延迟由独立热身3次、测量10次的单图benchmark产生，不使用上述离线数字。显存字段是Torch peak allocated，另外保存reserved峰值及原始nvidia-smi快照，不能把它简称为覆盖所有驱动分配的精确峰值。
