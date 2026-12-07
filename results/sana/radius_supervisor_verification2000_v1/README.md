# SANA-1.6B 原生 NVFP4 的 2000 图确认

使用已登记的 verification2000 提示词和种子，按同一份 MJHQ 真实参考图计算 Clean-FID。注意力、前馈的单位增益 SVD32 是基线。原始 FID 和半径校正 FID 都选中注意力 0.9375，配对 KID 选中注意力 1.0625，所有 SVD32 配置的前馈增益都是 1。第四组是单独校准的原生 I3，注意力及前馈增益均为 1。主要对比为 KID 选中配置相对原始 FID 选中配置的 FID2000 差值。256 图结果是次要证据。

建议在同机的 stable_search400 完成后运行，以便直接使用其原生 2000 图实测。GPU 命令在仓库根目录执行。

```bash
PYTHONPATH=artifacts/software/triton34:src:scripts:vendor/deepcompressor \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
.venv/bin/python scripts/fid_research/sana_radius_holdout.py
```

CPU 登记可在同一命令后加 `--prepare`，并设置 `CUDA_VISIBLE_DEVICES=''`。登记验证源模型、软件版本、生成精度、2000 个真实参考图的内容以及与搜索和锚点的 ID、提示词隔离。执行时再核对 embeddings 文件哈希，选择符合原生部署、检查点、增益、行号、种子和提取精度的缓存。完整缓存复用特征与图像，部分缓存按逐图记录接续。计时复用相同配置和相同提示词的原生测量，缺失计时按三次预热、十次同步调用补测。

完成文件为同目录的 `confirmation.json`。其中记录四组实测 FID2000、部署计时、全部配对区间、源特征位置和校验和。每个物理配置在相同十组提示词上删组估计灵敏度，配置相同的两个选择规则共用一个点。[冻结协议](protocol.json)

在运行任何验证臂前补入了断点续跑时固定缓存来源的实现，并保留初次 CPU 登记。两版登记仅执行脚本的 SHA-256 有差别，面板、增益、对照、指标及所有其他输入均相同。[初次登记](initial_protocol.json)
