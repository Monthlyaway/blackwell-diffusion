# FLUX.1-dev 八步 FID 能否筛选五十步增益

此前用 FLUX.1-schnell 的分数校正 FLUX.1-dev 的小样本 FID，两个半组内四个增益方向的相关系数介于 −0.129 和 +0.259 之间。按同组 FID64 衡量，校正把平均选参遗憾从 0.7578 增至 0.7817。本实验保留 dev 检查点、模型和输入，考察缩短采样步数后各组增益之间的相对质量能否保持。[跨模型实测](../cross_model_fid_v1/README.md)

使用原搜索的 128 个 MJHQ 提示词、种子、JPEG 参考及 dev 文本嵌入。普通批一生成使用官方 Nunchaku NVFP4 rank32、1024 像素、引导系数 3.5、512 词元上限。按照原第零轮顺序评估单位增益、注意力减/增、前馈减/增，步长均为 1/16。原五十步的 640 张 PNG 和干净 Inception 特征已有存档。新增质量评测要生成 640 张八步 PNG，对同一组真实图片提取的特征计算经验 FID。[预注册协议](protocol.json)

两个类别分层的 64 样本半组沿用先前的随机种子 436007。每个半组独立比较五种增益的八步和五十步 FID，须同时满足 Spearman 相关系数至少 0.5，且五十步冠军位于八步前两名。两折均通过才写入筛选资格。相关系数使用平均秩，恒定分数无法通过。前两名和冠军的并列按原候选顺序确定。结果另含完整 FID128、每个增益相对单位增益的带符号差值、跨半组匹配与逐个类别删除的敏感性分析。五十步的历史端点在注册时已知，该检查只衡量这五种增益在这个搜索面板上的筛选能力。

两种步数的延迟在同一张 RTX 5090 上新测。一次加载同一个官方模型，在原前 13 个提示词上交错运行单位增益，每种步数预热 3 次、计时 10 次。计时包含普通输入传送、去噪、VAE 和 PIL 输出。原 640 次五十步质量调用共 32,000 次去噪，新增八步质量调用需要 5,120 次去噪，再加 754 次计时与预热去噪。运行记录分别保存实际计时、特征提取次数、重试及耗时未知的中断调用。筛选通过仍需在五十步上验证后续候选。[驱动程序](../../../scripts/fid_research/flux_dev_step8_fidelity.py)

## 复现

从仓库根目录使用原环境。保持一个 GPU 进程和一个推理流。Torch CPU 算子沿用原实验的四线程，互操作和 OpenBLAS 各一线程。每臂每行保存 PNG、SHA256 和同步耗时，每个受保护的源文件或输入变化都会使验证失败。

```bash
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_step8_fidelity.py prepare
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_step8_fidelity.py run
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_step8_fidelity.py verify
```

中断后重跑 `run`，已核验的质量图像按行续用。中断的配对计时整组重测，以保持两个速度处于同一次会话。完成标记为 `completion.json`，逐项实测在 `result.json`，匹配计时在 `latency.json`。筛选结论读取 `screen_qualified`。[CPU 测试](../../../scripts/fid_research/test_flux_dev_step8_fidelity.py)
