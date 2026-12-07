# SANA-1.6B 公开 NVFP4 检查点与本地 BF16 基线核验

外部对照采用第三方发布者 `trashlaji` 的完整检查点，固定修订 `6ae2af2bbc0ffbb22f8f84dce3d77af71c71e88d`。Nunchaku 官方仓库固定修订 `437e41b979ec875f63c18e67d55373aa5230c308` 列出的量化权重是 `svdq-int4_r32-sana1.6b.safetensors`。第三方发布页没有训练或搜索过程说明。[第三方 NVFP4 文件](https://huggingface.co/trashlaji/svdq-nvfp4-sana-1600m/tree/6ae2af2bbc0ffbb22f8f84dce3d77af71c71e88d) · [官方 INT4 文件](https://huggingface.co/nunchaku-ai/nunchaku-sana/tree/437e41b979ec875f63c18e67d55373aa5230c308)

三个公开文件已完成大小和 SHA-256 校验，配置另核对 Hugging Face 的 Git blob ID。逐元素对照的本地 BF16 Transformer 来自固定修订 `ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab`。完整记录包含模型和已安装扩展哈希、每个张量的形状和数据类型、每层误差和补齐通道计数。报告中的相对 L2 以本地 BF16 的 L2 范数为分母。[BF16 来源](https://huggingface.co/Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632/tree/ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab) · [CPU 审计数据](weights.json)

| CPU 比较项 | 元素数 | 不同元素数 | 最大绝对误差 | 相对 L2 |
|---|---:|---:|---:|---:|
| 块外 16 个 F32 张量对 BF16 文件 | 46,049,952 | 46,049,234 | 0.0155292 | 0.00165975 |
| 同一批张量按加载器要求转换为 BF16 后 | 46,049,952 | 0 | 0 | 0 |
| 对齐布局的块内 BF16 参数与解包偏置 | 203,674,880 | 0 | 0 | 0 |

第三行包括 20 层的文本交叉注意力 K/V 权重及偏置、深度卷积权重及偏置、`scale_shift_table` 和能直接对照的四个投影偏置。原版 Diffusers 按连续两半存放 GLU 的值与门控，Nunchaku 按相邻两个通道存放。转换通道顺序及卷积核空间轴后，全部 2,027,520 个深度卷积系数逐元素一致。仅变换空间轴时，相对 L2 为 1.41418。合并的交叉注意力 KV 权重按输出维度前后两半拆成 K 和 V。[逐层证据](weights.json) · [GLU 的通道读取](../../../vendor/nunchaku/src/kernels/zgemm/gemm_base.cuh) · [SANA 的交叉注意力与前馈层](../../../vendor/nunchaku/src/SanaModel.cpp)

两份 Transformer 配置仅 `mlp_ratio` 有差异，公开为 2.5，本地为 2.5145。前者逻辑宽度 5600，原生 C++ 构造器按 64 向上补到 5632。逐层检查最后 32 个逻辑通道及其门控配对，本地 BF16 的 inverted、depthwise、point 权重与相关偏置均为零。公开模型的对应 E2M1 主支路、带 E4M3 和每行缩放的主支路、rank-32 的输出行及输入列、深度卷积和相关偏置也均为零。此宽度差在上述参数中表现为零填充。[逐层通道统计](weights.json)

20 层共 1,080 个块内张量。每层有 7 个含 E2M1 双值打包权重、每 16 输入通道一个 E4M3 微尺度及 BF16 rank-32 分支的投影。关闭 PAG 后，每层执行其中 6 个，文本交叉注意力 K/V 和深度卷积保持 BF16。Nunchaku C++ 的 BF16+FP4 模板包含 LiteLA 自注意力输出和 GLU 输入量化；其主乘法发出 `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`。本机 Nunchaku 扩展的符号表中也存在 BF16 LiteLA 与 FP4 GEMM 的联合实例。CPU 审计核实了权重格式、加载器及编译路径，实际生成、FID 和端到端延迟需由同一协议的 GPU 运行测定。[BF16+FP4 模板](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4_launch_bf16_fp4.cu) · [调用分派](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh) · [原生矩阵乘法](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh)

**实际部署差异涉及自注意力输出偏置。** 公开文件保存的 `attn.out_proj.bias` 解包后与本地 BF16 在全部 44,800 个有效位置相同且非零，最大绝对值 3.734375。Nunchaku 的 `SanaLinearTransformerBlock` 构造自注意力时给 `bias` 传入 `false`，该标志同时用于 QKV 和输出投影，`Module::registerParams` 跳过未分配的偏置。已安装二进制的 `0x67067d` 将该标志清零，`0x670684` 调用注意力构造器，`0x66fd58` 与 `0x66fd6e` 把同一标志传入输出 GEMM。原样运行公开模型时，基线 FID 差异涵盖这项运行时差异，偏置遗漏对 FID 的具体贡献需要单独测量。[构造器](../../../vendor/nunchaku/src/SanaModel.cpp) · [参数注册](../../../vendor/nunchaku/src/Module.h) · [已安装扩展 SHA-256](weights.json)

## 复现

在项目根目录执行以下命令。第二条命令在 CPU 上从模型文件重新计算审计，并逐字节检查冻结回执。回执 SHA-256 为 `de6e2fbee42e798ee9ae53c2ea67b02499520672c9c36e638a3800b0e273a08f`。

```bash
.venv/bin/python scripts/fid_research/download_sana_public_nvfp4.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor \
  .venv/bin/python scripts/fid_research/verify_sana_public_nvfp4.py --check
```

Nunchaku 1.0.2+torch2.7 使用目录形式的 legacy 加载器。CPU 实际实例化了该加载器的 meta 模型并核对其外层参数形状和 dtype。以下是 GPU 评测所需的调用，根路径相对项目目录，文本嵌入由评测驱动传入。

```python
import torch
from diffusers import SanaPipeline
from nunchaku.models.transformers.transformer_sana import NunchakuSanaTransformer2DModel

transformer = NunchakuSanaTransformer2DModel.from_pretrained(
    "artifacts/models/sana_public_nvfp4", device="cuda", precision="fp4",
    torch_dtype=torch.bfloat16, pag_layers=[], local_files_only=True,
)
pipe = SanaPipeline.from_pretrained(
    "artifacts/models/sana", transformer=transformer, tokenizer=None, text_encoder=None,
    variant="bf16", torch_dtype=torch.bfloat16, local_files_only=True,
).to("cuda")
```
