# PixArt 原生 NVFP4 激活的 E4M3 尺度回读

Nunchaku 在每组 16 个激活上用未舍入的 `amax/6` 分配 E2M1 码，后续 NVFP4 GEMM 用舍入后的 E4M3 尺度解码。本实验在指定原生投影上回读同一个 E4M3 字节，用它重新选择最近的 E2M1 码。给定这一尺度，重编后的码逐元素最小化反量化平方误差。这个局部性质能否降低生成图 FID，需要同一真实图片参考分布上的独立实测。仓库的 `nvfp4(round_scale_first=True)` 已有先舍入尺度的软件参考。这里把这一选择接入 SM120a 的原生采样路径，可由 FID 选择部署层。

上游提交为 `c01772562ab103d4958349250df626696d763d89`。构建脚本复制核头文件到临时目录，在 `gemm_w4a4.cuh` 的两个编译期分支实例化重编码。每个分支延用上游的输入平滑、E4M3 字节位置、E2M1 打包和 rank32 BF16 矩阵乘加。两种实现共用输出缓冲区布局，原生 FP4 GEMM 继续读取同一组物理权重。rank 输出仍采用 FP32 原子加，跨调用应按实测的原子归约噪声解释。[构建脚本](../../../scripts/fid_research/build_pixart_stored_scale.py) · [CUDA 入口](../../../src/blackwell_quant/research/cuda/stored_scale.cu) · [逐层部署](../../../src/blackwell_quant/research/stored_scale.py)

## CPU 算术检查

对全部 32,640 个非负有限 BF16 字和 126 个正有限 E4M3FN 尺度，程序枚举了 4,112,640 对输入。比较标准是直接在 FP64 比较 BF16 输入与可精确表示的七个决策边界，并在中点选择偶数码。882 对恰在中点。如果用按最近偶数舍入的 FP32 尺度倒数乘 BF16 输入，会在 42 个中点选错。

原生实现先将归一化的 FP32 对按最近偶数舍入到 FP16，再转回 FP32 交给原有 E2M1 指令。各中点到最近非中点的距离至少为对应一侧 4.26667 个 FP16 ULP。在正确舍入的 FP32 倒数字附近逐字测试偏移 −4 到 +4，九次枚举均得到零个错码。对于正尺度，保留输入符号，包括下溢得到的负零。尺度字节为零时两个输出码均置为正零。物理位序与 GPU 上的倒数、平滑及 rank 输出由另行注册的硬件实验验证。[算术结果](rounding.json) · [穷举脚本](../../../scripts/fid_research/pixart_stored_scale_rounding.py)

## SM120a 构建结果

在隐藏 CUDA 设备的环境下，用项目已有 CUDA 12.8.93 工具链分别在两个输出目录构建，生成的共享库、构建回执逐字节相同。库大小 182,808 字节，SHA-256 为 `b10277f03a525c4cd023f9f4cfbfc85f66f0c22bc9d6c64867c20a021a92049d`。仓库保留两份 cubin、反汇编、共享库及依赖的摘要，二进制可在 `artifacts/software/pixart_stored_scale/` 重建。[完整回执](build.json)

| 静态指标 | 原版控制核 | 回读重编码核 |
| --- | ---: | ---: |
| SASS 指令总数 | 3,648 | 4,080 |
| E4M3 打包 / E2M1 打包 | 16 / 64 | 16 / 64 |
| E4M3 双字节解码 / FP32 对舍入到 FP16 | 0 / 0 | 16 / 64 |
| BF16 HMMA / 直接 FP32 原子加 | 64 / 32 | 64 / 32 |
| 线程寄存器 / 栈字节 / 静态共享字节 | 168 / 64 / 1,024 | 168 / 64 / 1,024 |

静态共享字节另加启动时指定的动态共享内存。两者的寄存器和栈指标相同，指令总数和局部存储指令数不同。推理延迟以同设备、同推理配置、交错重复的实测为准。

## 本机复现

运行时环境为项目的 `.venv`，含 PyTorch 2.7.0+cu128、Nunchaku 1.0.2+torch2.7 和 Triton 3.3.0 的 NVIDIA 二进制工具。构建复用 `artifacts/software/sana_attention_bias/{source,cuda}` ，并检查工具与所用头文件的固定 SHA-256 以及源码版本。默认目录可用构建脚本的 `--source`、`--cuda`、`--binutils` 覆盖。以下命令在仓库根目录执行。

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=src
.venv/bin/python scripts/fid_research/build_pixart_stored_scale.py
.venv/bin/python scripts/fid_research/build_pixart_stored_scale.py --verify-only
.venv/bin/python scripts/fid_research/pixart_stored_scale_rounding.py
.venv/bin/python scripts/fid_research/test_pixart_stored_scale.py
```

本轮七项 CPU 测试通过。硬件 smoke 将先与 Nunchaku wheel 核的输出逐字节核对，再用独立的 BF16/E4M3 判定来核对重编码，在完整采样中记录 224 个图像投影的实际调用与延迟。随后由真实图像 FID 判定部署策略。[硬件协议](../stored_scale_smoke_v1/protocol.json)
