# 公开 SANA 原生 NVFP4 的物理偏置折叠实验

FID80 在相同的 80 个 MJHQ 提示与随机种子上比较四个候选，每类 8 个提示。候选依次为原始公开检查点、所有 20 个块的半强度折叠、所有块的全强度折叠，以及前 10 个块的全强度折叠。每个块修改交叉注意力查询和输出投影的 BF16 偏置。前半网络的候选来自校准时观察到的深度差异。两处偏置同时折叠后，前十个块的局部残差 RMS 误差降低 27.36%，后十个块升高 36.12%。四个候选各自生成 80 张完整的 20 步、1024 像素普通推理图像。按实测 Clean-FID 取最小值，完全相同的得分按上述顺序选取。[预注册](protocol.json) · [校准实测](../public_nvfp4_baseline_v1/bias_response/report.md)

入选状态在与 FID80 分离的 400 个提示上，与公开模型的普通推理结果配对比较。这个开发面板已有其他 SANA 配置的实测结果。若入选权重有变化，确认阶段重新加载导出的物理偏置，在同一组真实参考上计算 FID400 和十组配对删组区间，并在同一会话交错测量入选模型与公开模型的单图延迟。每个模型预热 3 次并同步计时 10 次。若原始公开模型入选，复用其 FID400 和计时原始记录，以同一物理模型的零差值登记。搜索与确认的 ID、规范化文本、真实图片哈希均已检查互斥。校准的 16 个提示与两面板的 ID 和规范化文本互斥。[参照模型协议](../public_nvfp4_baseline_v1/protocol.json)

## 运行与复核

在仓库根目录运行。GPU 阶段使用此项目的单 GPU 队列，按顺序运行下列入口。搜索需要原始公开检查点通过 GPU 轨迹及 FP4 内核检查，确认还需要其普通 FID400 完成回执。

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_public_bias_fid.py prepare
.venv/bin/python scripts/fid_research/sana_public_bias_fid.py search
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_public_bias_fid.py verify-search
.venv/bin/python scripts/fid_research/sana_public_bias_fid.py confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_public_bias_fid.py verify
```

`selection.json` 绑定 FID80 的选参结果、原始图像与特征来源、选中偏置文件的 SHA-256。`confirmation.json` 保存 FID400 的配对结果、单图时间和输入来源，`completion.json` 绑定确认回执。最多新增 720 张质量评测 PNG。在既有 SANA 搜索目录 128 张图片约 218 MiB 的条件下，预计约 1.2 GiB 图像空间。每行生成独立保存，可从已完成行继续；只有完整特征库才会发布 FID。

## 从入选文件部署

`selected_biases.safetensors` 由完成的 FID80 搜索导出，包含 40 个注册键的完整物理偏置张量。每个张量均为打包顺序的连续 CPU BF16，长度为 2,304。原生模块登记的键名为 `transformer_blocks.{i}.cross_attn.q_linear.bias` 和 `transformer_blocks.{i}.cross_attn.out_proj.bias`。先加载已登记的公开模型，再一次性将张量交给原生 C++ 模块。保留模型原有的 FP4 主矩阵、微尺度和 rank-32 分支，普通去噪调用直接使用已装入的偏置。以下代码与 FID400 的实际装载方式一致。[驱动](../../../scripts/fid_research/sana_public_bias_fid.py) · [物理打包](../../../scripts/fid_research/sana_public_bias_adapter.py)

```python
from safetensors.torch import load_file
import sana_public_nvfp4_eval as stock
import sana_public_bias_fid as study

folder = study.OUT
choice = study.read(folder / 'selection.json')
path = folder / 'selected_biases.safetensors'
assert study.digest(path) == choice['packed_biases_sha256']
pipe = stock.load_public()
block = pipe.transformer.transformer_blocks[0]
biases = load_file(path, device='cpu')
block.m.loadDict(biases, True)
```

公开检查点固定为 `trashlaji/svdq-nvfp4-sana-1600m` 的 `6ae2af2bbc0ffbb22f8f84dce3d77af71c71e88d`，使用 Nunchaku 1.0.2。其交叉注意力 Q 和输出投影构造时启用偏置。`loadDict` 的第二个参数为 `partial=True`；它复制命中的已注册参数，在函数返回前同步设备。导出文件含所有 20 块的两种偏置，切换到前十层方案时也恢复后十层的原始物理字节。[原生实现](../../../vendor/nunchaku/nunchaku/csrc/module.h) · [投影键注册](../../../vendor/nunchaku/src/SanaModel.cpp) · [加载逻辑](../../../vendor/nunchaku/src/Module.h)
