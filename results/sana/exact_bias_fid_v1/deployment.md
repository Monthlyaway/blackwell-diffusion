# 公开 SANA 原生自注意力输出偏置

三个候选共享同一份重编译的 Nunchaku v1.0.2，以及公开检查点的原始权重。补丁只在自注意力输出投影中启用权重文件已有的通道偏置。QKV 投影沿用上游配置。对全部 20 个块同步设置偏置强度 0、0.5 或 1，保留物理补齐通道，用相同 80 个提示和种子各生成 80 张图，以匹配真实图像的实测 Clean-FID 选取强度。完整强度的 20 个张量逐字与公开文件相同。[预注册](design.json) · [上游补丁](../../../scripts/fid_research/sana_exact_output_bias.patch)

确认使用与搜索分离的 400 个提示，同时测量同一重编译后端的零偏置和已选偏置。若选中零偏置，只生成一组确认图。原始发行版提供同一面板的外部 FID400 和独立时段测得的延迟。用同一重编译版本的零偏置与已选偏置估计偏置本身的效果。原发行版和重编译零偏置的 FID 差反映两套后端的整体差异。[原发行版协议](../public_nvfp4_baseline_v1/protocol.json)

在仓库根目录用现有环境登记设计。后续命令需先完成隔离编译并生成本目录的 `build.json`。绑定阶段校验加载的扩展、Python 包装器的实际路径与哈希、补丁和上游版本。GPU 烟雾测试记录原生 FP4 内核轨迹和单条完整的 20 步生成，再使用固定输入单独运行每个块，检查门控前的输出对交替正负通道的偏置脉冲是否响应。

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
script=scripts/fid_research/sana_exact_bias_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$script" prepare
export PYTHONPATH=artifacts/software/sana_attention_bias/source:$PYTHONPATH
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$script" bind
.venv/bin/python "$script" smoke
.venv/bin/python "$script" search
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$script" verify-search
.venv/bin/python "$script" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$script" verify
```

FID80 选择产生 `selection.json` 和 `selected_biases.safetensors`。该文件包含全部 20 个打包的 BF16 输出偏置。确认阶段载入这份实际导出文件。部署时用已通过 `bind` 校验的补丁运行环境加载公开检查点，将导出字典传给 `pipe.transformer.transformer_blocks[0].m.loadDict(biases, True)`。原始发行版的这些输出投影未登记偏置，使用新权重需要已登记的隔离扩展。[运行代码](../../../scripts/fid_research/sana_exact_bias_fid.py)
