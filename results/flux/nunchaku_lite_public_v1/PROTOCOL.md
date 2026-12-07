# FLUX.1-schnell 公开 NVFP4 转换版配对实验

## 比较对象

两端共享原始 Nunchaku rank-32 权重来源。发布的 Lite 转换版含 418 个拆分的 NVFP4 投影，组大小为 16，发布格式中的低秩维度补齐至 64。另有 76 个 INT4 W4A16 投影，组大小为 64。原始部署使用 304 个融合的 rank-32 NVFP4 模块。两者使用不同版本的 Torch、Diffusers 和原生扩展，FID 与延迟反映整套部署的差异。转换版使用 Diffusers 注册的 Nunchaku Lite 量化器及其 v2 内核。

共享组件包括同一 VAE、scheduler，以及逐提示词缓存的 BF16 T5 与 pooled CLIP。模型卡的 NF4 T5 和作者机器上的速度属于另一部署配置。

## 样本、FID 与计时

质量面板含 256 个 MJHQ 提示词、对应的真实 JPEG 和固定 CPU 种子。图像为 1024 × 1024，四步，guidance 0，batch size 1，文本长度为 256。两种运行时在全部 256 个质量种子和独立的 13 个计时种子上逐字节核验了 BF16 初始噪声与位置索引。四步实际 timestep 为 1000、750、500、250，sigma 为 1、0.75、0.5、0.25、0。

原始部署复用同一组先前普通生成的 256 个逐样本 PNG，新生成 Lite 的 256 张图像。以同一 CUDA clean Inception 提取 2048 维特征，batch size 8，关闭 TF32。对两组分别计算与同一批真实 JPEG 的经验 FID。主要对比量为 Lite FID 减原始 FID。使用 PCG64 种子 20261206 将 256 个配对三元组分为八组，每次删除同一组 32 条记录，计算近似双侧 95% t7 区间。该区间描述固定种子与有限面板对样本组成的敏感性。报告包括均值项、协方差项、配对特征位移和完全相同的 PNG 数量。原始 FID256 在预登记时已经公开。该面板用于部署对照，研究的独立 2000/5000 图验证另行报告。

两端分别进行四张 smoke 生成。在独占的单张 RTX 5090、各自兼容的软件环境中，对另一组相同提示词执行三次预热和十次正式计时，每次调用前后同步 CUDA，报告秒/图中位数及原始十次调用。计时含本地缓存读取、身份和形状核验、文本条件 H2D、四步去噪、VAE、输出 RGB PIL。模型加载、预热和 PNG 压缩在正式计时之外。峰值显存取正式计时会话内含预热的 Torch allocator 读数。

[原始登记](intent_initial.json) · [修订登记及原因](intent.json) · [质量面板](quality_design.json) · [计时面板](clock_design.json) · [原始质量来源](official_source.json)

## 复现

在仓库根目录使用已有主环境及其公开基线素材。需具备原始权重、项目缓存的文本条件、MJHQ JPEG，以及已登记的原始 256 PNG 和两份 Inception 特征。下列命令将 Lite 的文件和环境安装到独立子目录。外网下载可通过本机 HTTP 代理。所有正式过程使用本地文件。

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
run=results/flux/nunchaku_lite_public_v1
assets=artifacts/software/nunchaku_lite_public_v1
mainpy=.venv/bin/python
litepy=$assets/env/bin/python
worker=scripts/fid_research/flux_lite_public_native.py
score=scripts/fid_research/flux_lite_public_comparison.py
envcheck=scripts/fid_research/flux_lite_public_environment.py

https_proxy=http://localhost:7897 http_proxy=http://localhost:7897 "$mainpy" "$envcheck" fetch
uv venv "$assets/env" --python "$mainpy"
https_proxy=http://localhost:7897 http_proxy=http://localhost:7897 uv pip install \
  --index-url https://pypi.org/simple --python "$litepy" -r "$run/requirements.lock"

CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 "$litepy" "$envcheck" verify
CUDA_VISIBLE_DEVICES='' "$mainpy" "$score" prepare
CUDA_VISIBLE_DEVICES='' "$mainpy" "$worker" kernel
CUDA_VISIBLE_DEVICES='' "$litepy" "$worker" abi
CUDA_VISIBLE_DEVICES='' "$mainpy" "$worker" noise --backend official
CUDA_VISIBLE_DEVICES='' "$litepy" "$worker" noise --backend lite

"$mainpy" "$worker" smoke --backend official
"$litepy" "$worker" smoke --backend lite
"$mainpy" "$worker" time --backend official
"$litepy" "$worker" time --backend lite
"$litepy" "$worker" generate --backend lite

env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$mainpy" "$score" extract
CUDA_VISIBLE_DEVICES='' "$mainpy" "$score" evaluate
CUDA_VISIBLE_DEVICES='' "$mainpy" scripts/fid_research/verify_deployment_table.py \
  --index "$run/deployment_sources.csv"
```

公开权重的 SHA-256 为 `7d27f4edb3d5399b5e514d102a577d95e33762e13909b03eedf7edc4ba4b5b5d`，长度为 7,302,262,284 字节。预检验证实际归档中全部 3,816 个张量条目、组尺度和低秩数据格式，并检查发布二进制中的 SM120a 原生 FP4 MMA 指令。环境记录含实际安装的包版本及与上游源码匹配的校验和。

[下载地址与校验和](source_files.json) · [环境锁](requirements.lock) · [环境核验](environment.json) · [内核](kernel_preflight.json) · [ABI](lite_abi.json)
