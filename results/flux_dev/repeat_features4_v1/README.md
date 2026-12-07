# FLUX.1-dev 相同官方权重的两次生成

在首四条相同提示词和种子上，早期原生 smoke 与正式增益搜索的原生中心得到不同的 RGB 像素。已有逐图比较记录了 Inception 特征差异与仅替换这四张图的 FID128 变化。[像素与特征实测](result.json)

## 对差异来源的复核

| 疑点 | 代码与本次 CPU 实验 |
| --- | --- |
| 输入提示词与编码 | 两份清单前四行全字段相同，保留了原文本末尾空格。两个入口从相同路径读取 dev 专用 BF16 embedding，搜索会先验证已有缓存。当前四份缓存文件的修改时间均早于两组 PNG。历史生成时未另存 embedding 字节哈希。 |
| CPU 线程数与初始噪声 | 按两入口的 8、4 个线程，对四个原种子分别重放安装版 Diffusers 的 `prepare_latents`。实际生成函数每张图新建 CPU generator，先在 CPU 产生 BF16 噪声，再移到设备并重排。CPU 重放得到的四对 `[1,4096,64]` packed latent 逐位相同。 |
| 生成器、调度器与 VAE | 两入口的共用生成源码哈希匹配。均用 Diffusers FluxPipeline、同一份 Nunchaku V2 官方 NVFP4 检查点、BF16 dtype、1024 分辨率、50 步、guidance 3.5、512 个文本 token 和 batch 1。同一份 VAE 与 scheduler 配置有匹配的原始凭证。FlowMatchEulerDiscreteScheduler 的随机采样关闭。 |
| 搜索中心是否改写权重 | 搜索保存 304 个上投影副本，对 FP32 临时副本乘增益，将结果写回 BF16。用安装版 Nunchaku 的键名转换和搜索驱动的实际 `Campaign.apply` 在 CPU 重放，官方两个家族全部 67,239,936 个 BF16 值均逐位不变，且没有非有限数或次正规数。正式配置未加载自定义权重或额外适配器。 |
| 生成进程 | 搜索额外保存投影副本并写回参数，改变了 GPU 分配和执行历史。首次中心出图前 ImageEvaluator 仅初始化 Python 容器，打分模型延迟加载。搜索记录 TF32 为 cuDNN 开、矩阵乘关。早期 smoke 的收据没有记录 TF32 开关和全部内核状态。 |

两次作业没有保存原始逐步 latent、逐层激活或 CUDA 执行轨迹。现有证据排除了上述 CPU 重放中的线程数改变噪声、单位增益改变上投影数值这两种解释。Nunchaku 的融合低秩下投影使用跨块 FP32 加法，SANA 已有固定输入重放和干预结果。要在 dev 上定位来源，可在同一已加载的官方模型、同一个输入上重复调用首个图像 QKV 投影，分别逐位比较输入、FP4 码、E4M3 scale 与 FP32 低秩输出，再用保存的低秩输出重放同一层。dev 的该项 GPU 干预尚未执行。[CPU 逐项记录](input_audit.json) · [两入口共用代码](../../../src/blackwell_quant/research/flux_dev.py) · [SANA 首步干预](../../sana/native_repeat_probe.json)

从仓库根目录运行下列命令可复核缓存、物理权重与四行噪声。原始 PNG 和独立 FID 面板均只读。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts:vendor/deepcompressor \
    .venv/bin/python scripts/fid_research/flux_dev_repeat_inputs.py
```
