# FLUX.1-dev 原生 NVFP4 的提示词增益与同场计时

在独立的 128 条提示得到图像 FID 前登记本阶段。四折 FID 拟合的整体胜者必须是文本规则，且其匹配 FID128 必须同时低于单位增益与常数高增益。满足条件时在既有 256 条确认提示上实测普通生成；关闭时记录零张新图、零次预热和零次计时。三个面板按提示 ID、规范化文本、参考图像字节分别核对互斥。单位增益在 256 条提示上的结果此前已公开，上游常数增益实验也使用这一面板。[晋级与硬件协议](protocol.json) · [原生图像 FID 拟合](../prompt_gain_fid_v1/README.md)

动态配置为每条提示重新调用一个常驻的 FLUX.1-dev 原生 NVFP4 模型，50 步、1024×1024、CFG 3.5、batch 1。在 CPU 从当次缓存的 pooled CLIP 文本向量预测前馈增益，向 152 个前馈投影安装对应的一组 BF16 rank32 上投影值。注意力侧的 152 个投影保留原始因子，304 个线性层继续使用原生 NVFP4 内核。两套前馈因子均在启动时准备；高增益端点采用 FP32 乘 1.0625 再转 BF16。每次普通调用读取一次缓存条件，使用该行的原始扩散种子，完整生成 PIL 图像。[部署实现](../../../scripts/fid_research/flux_dev_prompt_deployment.py)

单位端点复用已核验的 256 张生成图及 clean Inception 特征。若上游已在这组提示上生成常数高增益的 256 张图，核验并复用；否则补齐常数高增益。动态配置在每条提示上重新执行推理。三臂对同一个匹配参考库计算 FID256，使用八个共同的 32 图删除组计算动态配置相对两个静态端点的近似 95% 区间。动态臂复用训练时冻结的 768 维预测器，两套静态对照各自固定增益。

另开一个计时进程加载同样的检查点，取固定的前 13 条确认提示，以平衡顺序交错执行三种方法。每臂三次预热、十次同步单图计时，覆盖读取文本缓存、传输、去噪、解码与 PIL 转换；动态配置的每次实测还包括文本预测和完整前馈因子安装。静态臂的目标因子在计时器开始前就位。质量进程和计时进程分别记录 PyTorch/CUDA、CPU/GPU 身份和 CUDA 峰值分配及预留显存。

从仓库根目录执行。各阶段均可重入，`verify` 从归档 PNG、特征和原始计时重算发布表。正式执行由单卡队列按阶段条件调度。[阶段程序](../../../scripts/fid_research/flux_dev_prompt_gain_confirm256.py)

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset MKL_NUM_THREADS
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
driver=scripts/fid_research/flux_dev_prompt_gain_confirm256.py
out=results/flux_dev/prompt_gain_confirm256_v1
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" register
# 上游 prompt_gain_fid_v1/outcome.json 已完成
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" gate
if .venv/bin/python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$out/decision.json"; then
    # 等 pooled_fid_v1/completion.json 就绪后复用已生成的静态对照
    .venv/bin/python "$driver" quality
    .venv/bin/python "$driver" time
fi
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```
