# 当前复现入口与结果状态

完整任务仍在执行；本文件不代表最终5000已完成。模型权重、校准状态、文本缓存和图像保留在本机当前目录。源代码和小型证据保存在Git，模型和大量图像由.gitignore排除。Python版本/包锁定见configs/environment.json和configs/python_freeze.txt，上游commit见环境配置和artifacts/data/protocol.json。

已完成PixArt search128：results/pixart/selection/confirm128.json。相同目录的screen32_metadata与screen32_report保存扩展前的配置、逐图分数与报告；直接读取live search1024目录可能得到128图，因此不能把它和旧32均值混比。SANA/FLUX在各自扩展前按同样方式归档。

PixArt最终计划为results/pixart/test5000/frozen_plan.json，含BF16、SVD32、I7 FF-output组合、GPTQ和额外full discrete I2。额外I2的依据是search128的BF16保真度信号，声明早于任何最终图像/分数，未改变I7按ImageReward选优。最终数据为原官方MJHQ5000 ID、提示词、种子；与搜索集无ID/规范化提示词重叠。

## 已排队的真实执行

现有唯一GPU协调链为after_confirmation.py等待complete_confirmation.py的三模型确认，然后freeze_confirmed_campaign.py和execute_frozen_campaign.py。**有活动队列时不要再次启动这些命令。** 单卡顺序SANA、FLUX、PixArt，所有最终配置batch1，评分使用经实测验证的CUDA FP32且禁用matmul/cuDNN TF32。

完整后续入口（仅在原队列已退出时恢复）为：

```bash
export PYTHONPATH=src:vendor/deepcompressor
.venv/bin/python scripts/execute_frozen_campaign.py
```

该入口核验冻结计划，复用完成的独立10次单图计时，恢复文本编码和逐图生成，再进行全部五指标评分与报告。单图PNG采用原子保存，只有完整可解码PNG和匹配计时同时存在才跳过；中断恢复不改变种子或采样算法。已有完整评分只有请求配置、图片哈希和评分源码完全匹配时才复用。

原complete_confirmation.py不能用于重新启动一个已经扩到128的初始32评分阶段。若确认中断，应先看每模型confirm128.json及对应日志，只恢复尚未完成模型的confirm_survivors.py；不要启动prefix32 watcher去覆盖128图指标。

最终报告入口为scripts/report_final.py，核验实际5000、源配置/图像/评分哈希、真实独立计时，然后输出FID/ImageReward/CLIP与延迟图、全部指标CSV和相对SVD/强控制/BF16的配对区间。LPIPS/PSNR对同提示词/种子的BF16；FID对真实MJHQ原图。显存报告明确为Torch peak allocated，保留reserved峰值和原始nvidia-smi快照。

最终图表与结论必须等真实结果完成后读取results/reports/final5000；脚本准备好、文本编码完成或任务排队均不等于完成评估。
