# FLUX.1-dev 平滑下限的共同 FID5000 终评

本终点评估前一阶段按真实图像 FID 选出的静态平滑下限。候选只改变第 1 个双流块文本前馈下投影 `transformer_blocks.1.ff_context.net.2.smooth_factor` 中原值小于 0.0001 的 492 个位置。若 FID128 选择官方单位，或候选在独立 FID256 上未同时达到更低 FID 和不超过单位 1.05 倍的中位延迟，立即记录 `not_advanced`、样本数 0。门槛关闭时无需等待官方终评。[筛选与确认实验](../text_ff_floor_fid_v1/README.md) · [终评协议](protocol.json)

通过门槛时，使用从未参与此选参的共同 MJHQ 5000 条提示词、种子与真实 JPEG。两臂使用官方 NVFP4 rank32 检查点、1024 像素、50 步、引导 3.5、文本长度 512 和批量 1。官方质量图像与特征从已完成的共同 dev 基线原位读取，逐项核对源模型、配置、图像、特征、顺序、分数与参考图 SHA256。新生成的 5000 张图仅属于已冻结的下限。选择一旦登记不会更换，也不会因为官方对照未就绪而重复生成官方图。[官方共同对照驱动](../../../scripts/fid_research/flux_dev_unified_final5000.py)

确认报告包含两臂 FID、候选减官方的 FID 差值及十个配对删除组的近似 t(9) 区间，每组包含每类 50 条记录。两臂在同一新会话的相同 13 条提示词上各预热 3 次、计时 10 次。普通生成包含文本嵌入传送、50 次去噪、VAE 和 PIL 输出，静态权重安装在计时外。完整完成需新增 5000 次质量推理和 26 次延迟推理，共 251,300 次去噪。实际重试、已完成操作耗时及中断尝试另外记录。

## 队列与复现

在仓库根目录运行 `scripts/fid_research/flux_dev_floor_final5000.py`，参数顺序如下。

| 命令 | 依赖 | 产出 |
| --- | --- | --- |
| `prepare` | 共同清单、原始 MJHQ ZIP 与已经注册的筛选协议 | 封存协议、顺序、真实 JPEG 摘要及配对分组 |
| `bind` | 筛选实现和 CPU 复原的打包平滑向量 | `implementation.json` 及两份逐字节校验的单参数 safetensors |
| `gate` | 上游筛选 `completion.json` | 冻结 `selection.json`；未晋级时同时写零样本 `completion.json` |
| `run` | 晋级时额外等待官方共同 dev 终评 `completion.json` | 来源、逐图记录、特征、`ordinary/latency.json`、`confirmation.json` 及 `completion.json` |
| `verify` | 本目录已有 `completion.json` | 在 CPU 上重验完整记录及 FID；关闭的终点不会访问共同终评图像 |

运行环境采用 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=4`、未设置 `MKL_NUM_THREADS` 和 `PYTHONPATH=src:scripts:vendor/deepcompressor`。CPU 阶段可设置 `CUDA_VISIBLE_DEVICES=''`，晋级后的 `run` 使用独占单张 RTX 5090。确认报告里的相对收益仅比较各自已验证的官方对照。[程序](../../../scripts/fid_research/flux_dev_floor_final5000.py) · [CPU 测试](../../../scripts/fid_research/test_flux_dev_floor_final5000.py)
