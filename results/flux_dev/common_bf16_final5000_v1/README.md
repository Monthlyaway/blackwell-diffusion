# FLUX.1-dev 全 BF16 的统一 FID5000 对照

在统一 MJHQ5000 的 5,000 条提示词和种子上，各生成一张普通 1024×1024 图片。固定使用原版 FLUX.1-dev、50 步、guidance 3.5 和 512-token 文本缓存。BF16 完整变换器包含 19 个双流块和 38 个单流块。本对照用于衡量原生 NVFP4 相对全精度的质量与速度，预先固定全部参数。

注册记录绑定原始三个 BF16 权重分片、VAE、调度器、文本编码器、运行环境、代码与清单。执行前重算变换器和 VAE 文件哈希，检查加载到 CUDA 的变换器类型、BF16 精度和动态位移调度器。运行逐图保存 PNG 与包含 ID、种子、执行来源和图片哈希的回执。中断后的同一命令会沿用已通过检查的输出。按既有开发面板测得约 23.7 秒/图估算，5,000 张生成约需 33 个 GPU 小时。

生成图使用 CUDA、batch 8、关闭计分 TF32 的 2048 维 Clean-FID Inception 特征。参考特征直接读取已完成的 PixArt 公共对照，核对该臂的完成回执、JPEG 内容哈希、样本顺序、提取器及权重。FID 使用 FP64 均值及无偏经验协方差。CPU 验证逐一核对生成图、特征、计时、来源和分数，成功后写出 `verified.sha256`。[公共协议](../../fid_protocol/unified_native_final5000/protocol.json) · [本臂协议](protocol.json)

BF16 单独计时，使用与 dev 原生臂一致的 13 对提示词与种子。预热三次，随后十次同步、batch-one 的调用包含已缓存嵌入的读取传输、去噪、VAE 和 PIL 转换。计时边界在模型加载之后与 PNG 保存之前。每臂保留实际测量会话。

从仓库根目录运行。前两行设置与 dev 原生生成和特征提取相同的环境。`register` 和 `verify` 均可在 CPU 上运行。生成交由单卡队列串行调度。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
unset MKL_NUM_THREADS
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/flux_dev_bf16_common5000.py register
.venv/bin/python scripts/fid_research/flux_dev_bf16_common5000.py run
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/flux_dev_bf16_common5000.py verify
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_flux_dev_bf16_common5000
```
