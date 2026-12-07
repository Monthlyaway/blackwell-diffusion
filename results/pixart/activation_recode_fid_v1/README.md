# 图像 FID 选择 PixArt-Σ 的原生 NVFP4 激活编码范围

同一 16 元素组的 E4M3 尺度经舍入后，与生成 E2M1 激活码时使用的 FP32 值可能不同。用已存尺度重新选取最近的 E2M1 码，在八条留出 BF16 轨迹的 224 个图像投影上均降低了激活 MSE，合计约降低 5.0%，同输入物理投影的输出 MSE 约降低 3.0%。在另八条拟合轨迹上，交叉注意力查询投影贡献了 10,994.7 的绝对输出 SSE 改善，占总计 19,858.3 的 55.4%。据此只向图像 FID 提交三种原生部署。它们共享 SVD32 检查点和 280 个 NVFP4 GEMM，56 个文本 K/V 均使用发行版编码器。[物理激活与投影分析](../activation_scale_recode_v1/train_summary.json) · [编码器与精确舍入](../stored_scale_encoder_v1/README.md)

| 搜索臂 | 发行版激活编码投影数 | 用已存尺度重编码的投影数 |
| --- | ---: | ---: |
| wheel，原始 SVD32 | 280 | 0 |
| recode_q，交叉注意力的图像查询 | 252 | 28 |
| recode_all，全部图像投影 | 56 | 224 |

两个独立进程分别为相同的 200 条 MJHQ 提示和种子各生成 600 张 PNG。每条提示内交错运行三套部署，两次进程采用不同的类别平衡顺序。每次单独用匹配的 200 张参考 JPEG 计算标准 clean Inception FID200，取两次得分算术均值最低的物理部署；精确同分顺序为 wheel、recode_q、recode_all。新增搜索图共 1,200 张。两次进程共享提示与种子，因此衡量的是同一面板上的重复波动。每次质量实验都记录所有 20 步及 280 个投影的实际发行版编码、重编码、编译对照和 FP4 GEMM 的调用次数，和输出 PNG 的 SHA-256。[实验登记](protocol.json)

确认集另取 400 个提示，每类 40 个。登记时排除了当时本机 243 份历史输入清单与 19,568 张已落盘的 MJHQ 参考图，其中包括 K/V 搜索 200、格点归约确认 400、统一终评 5,000 和训练参考 2,500。400 张参考 JPEG 按归档字节验证，提示词、种子和内容排除范围保存在审计记录中。两个 FID 研究可以分别冻结赢家，使用各自的留出集。原始、赢家、局部 MSE 选择的全量重编码以及相同布局的全量编译控制均在本研究的 400 条提示上部署。若 28 层胜出，另对相同的 28 层部署普通编码的编译控制。编译控制与重编码核采用相同启动布局，控制保留原有编码。相同物理臂只生成一次。基线或全量胜出时为 3 臂，28 层胜出时为 5 臂。[确认集](confirm400.json) · [排除清单与输入校验](panel_audit.json)

主要报告赢家减发行版、赢家减局部选择两项 FID400 差，另报告同布局重编码减编译控制、编译控制减发行版及所有独立物理对照。各 FID 和差值均计算十个类别平衡配对删组的近似 t(9) 区间。每臂另用相同的 3 个提示预热、10 个提示同步计时，单图时钟包含普通 20 步去噪、VAE 和 PIL 转换，计时前移除质量记录钩子并完成编码模式切换。新的编码模式在该环境中的实际收益须依硬件证据、完整图像和同步计时评定。[硬件与速度门槛](../stored_scale_smoke_v1/protocol.json)

## 运行与复算

在单张 RTX 5090 上完成已登记的字节、低秩单分块、内核和延迟检验后，若 224 层重编码的中位延迟不超过同场发行版的 1.05 倍，以下驱动开放图像生成。实验使用本地已固定的模型、原生量化权重、MJHQ、Inception 与编译库。注册与选择、封存复核均可在 CPU 上运行。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
driver=scripts/fid_research/pixart_recode_fid.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" register
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" bind
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" search-b
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" select
CUDA_VISIBLE_DEVICES=0 .venv/bin/python "$driver" confirm
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_pixart_recode_fid
```

每个搜索进程使用独立尝试目录。只有完整的一次进程调用可发布该次搜索结果，失败的尝试保留现场，重启时使用新的隔离目录。CPU 复核会重读有序 PNG 和 JPEG 的 SHA-256、原始 FID 特征、捕获的实际调用计数、选择和计时。研究目前止于这项独立 FID400 的预定评估。[生成、选择与复核程序](../../../scripts/fid_research/pixart_recode_fid.py) · [面板固定程序](../../../scripts/fid_research/pixart_recode_fid_panel.py)
