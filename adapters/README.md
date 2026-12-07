# PixArt-Σ 和 SANA-1.6B 原生 NVFP4 适配器

从仓库根目录运行。适配器以完整 BF16 矩阵替换本项目 `svd_iter_r32` 校准状态中的逻辑 `up`。PixArt 完整去噪梯度权重包含 28 个块的 56 个 K/V 矩阵，文件大小为 4,134,496 字节。SANA 只改 K 的权重包含 20 个块的 20 个矩阵，文件大小为 2,869,248 字节。选择依据与普通推理核验见各自清单。[PixArt 清单](pixart-full-fid/manifest.json) · [SANA 清单](sana-k-fid/manifest.json)

PixArt 半幅 K/V 适配器包含相同 56 个上投影，各取校准更新的一半，大小为 4,134,496 字节。FID200 从五组权重中选择了这套参数。其普通原生部署在 1,200 条留出提示词上的 FID 为 49.6651。按清单重建后，280 个层文件逐字节匹配原实验发布的完整状态。[半幅清单](pixart-half-kv-fid/manifest.json) · [实测质量及延迟](../results/pixart/masked_kv_pooled_holdout1200_v1/README.md)

## 从已有基线安装

```bash
.venv/bin/python scripts/native_up_adapter.py install adapters/pixart-full-fid \
  artifacts/calibration/pixart/svd_iter_r32 artifacts/rebuilt/pixart-full-fid
.venv/bin/python scripts/native_up_adapter.py install adapters/pixart-half-kv-fid \
  artifacts/calibration/pixart/svd_iter_r32 artifacts/rebuilt/pixart-half-kv-fid
.venv/bin/python scripts/native_up_adapter.py install adapters/sana-k-fid \
  artifacts/calibration/sana/svd_iter_r32 artifacts/rebuilt/sana-k-fid
```

安装和导出只需 CPU、PyTorch 与 safetensors。安装后，将输出目录传给对应模型的 `scripts/run_experiments.py generate --backend native --state-dir`。从已安装或已核验的状态单独导出适配器，可执行以下命令。

```bash
.venv/bin/python scripts/native_up_adapter.py export adapters/pixart-full-fid \
  artifacts/rebuilt/pixart-full-fid /tmp/pixart-up.safetensors
.venv/bin/python scripts/native_up_adapter.py export adapters/sana-k-fid \
  artifacts/rebuilt/sana-k-fid /tmp/sana-up.safetensors
```

在 PyTorch 2.7.0+cu128 下用实验基线实际重建后，PixArt 的 280 个、SANA 的 200 个层文件均与普通推理已核验的导出逐字节相同。`install` 打印输出目录的 `state_fingerprint`，`export` 打印适配器的 SHA-256。校准耗时、路径及 PyTorch 序列化可能改变层文件的 SHA-256。遇到文件指纹差异时，工具逐层核对逻辑张量的类型、形状和每个字节、NVFP4 编码与解码元数据以及配置，基线和结果均须匹配清单中的 `native_weights_sha256`。

## 在没有基线的机器上生成校准状态

备好项目模型、MJHQ 校准清单和运行环境，在 GPU 上执行相应模型的采集与校准。已有原始激活和留出激活时，可以直接执行该模型的 `research_queue.py` 命令。[PixArt 采集](../scripts/campaign.py) · [SANA 采集](../scripts/prepare_model.py) · [基线校准](../scripts/research_queue.py)

```bash
export PYTHONPATH=src:vendor/deepcompressor
.venv/bin/python scripts/campaign.py prepare-pixart --encoder-override artifacts/models/flux/text_encoder_2
.venv/bin/python scripts/research_queue.py baseline --model pixart --calibration-only

.venv/bin/python scripts/prepare_model.py --model sana
.venv/bin/python scripts/research_queue.py baseline --model sana --calibration-only
```

这些命令分别将基线写入 `artifacts/calibration/{pixart,sana}/svd_iter_r32`。上面的逐字节验证使用了本研究已有的两份真实基线。新采集的激活或新的校准运行若产生不同权重，安装程序会报告不兼容。
