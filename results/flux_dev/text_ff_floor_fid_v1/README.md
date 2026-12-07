# FLUX.1-dev 文本前馈平滑下限的 FID 搜索

前期使用四条提示词的首步教师激活诊断局部量化误差。在第 1 块文本前馈下投影上，前两条选出的下限 2⁻⁷ 把后两条提示词的局部输出相对 L2 从 0.121812 降到 0.027396。原生图像实验把实际生成图与对应 MJHQ 真实 JPEG 的 FID 作为目标，比较官方单位、下限 2⁻¹³ 和 2⁻⁷；前期诊断产生的原生生成图数为零。[局部诊断](../text_ff_smooth_floor_v1/README.md)

唯一可变参数是 `transformer_blocks.1.ff_context.net.2.smooth_factor`。仅对官方原始值小于 0.0001 的 492 个位置设下限，候选打包值与局部诊断逐字节核对。安装在普通生成调用之前完成，两个非单位状态之间先恢复官方单位。活体预检验证候选和恢复后的活动张量，并对所有其他 Transformer 参数、缓冲区和 Nunchaku 外尺度取指纹。所有配置使用同一套原生 NVFP4 rank32 投影、1024 像素、50 步、引导系数 3.5、512 词元上限和批量 1。[实验协议](protocol.json) · [实现绑定](implementation.json)

| 阶段 | 生成与配对 | 预先固定的决策 |
| --- | --- | --- |
| FID128 | 在既有 128 个搜索提示词和种子上为两个下限各生成 128 张，复用经图像与特征校验的 128 张单位图 | 实测 FID 最低者胜。并列优先单位、再选 2⁻¹³。单位胜出即关闭 |
| FID256 | 非单位获选后，使用与搜索分离的 256 条提示词、种子和真实图，重新交错生成单位和候选共 512 张 | 候选 FID 严格低于同批单位，且中位延迟不超过单位的 1.05 倍，才有资格进入共同 FID5000 |
| 延迟 | 在原搜索前 13 条提示词上测两臂，每臂 3 次预热与 10 次计时，交错使用同一已加载模型 | 同步测量完整普通批一调用，包含嵌入传送、去噪、VAE 和 PIL 输出 |

开始搜索时，如果已有完整 V 行搜索选择记录，程序重验其普通单位图、运行配置、提示词、嵌入、特征和真实参考。若该搜索尚未完成，则重验原官方 FID128 图像。两种来源都与新生成的下限图属于不同会话。程序在第一张下限图生成前封存来源，续跑遵循原分配。已有但损坏的 V 行结果会使核验失败。确认阶段另外比较新单位与历史同 256 行单位间的 FID 漂移。候选对新单位和新单位对旧单位的差值各用八个共同删除组计算近似 t(7) 区间，每组 32 行，每类计数在各组间最多相差一条。[来源与标记的实现](../../../scripts/fid_research/flux_dev_floor_fid.py)

正常搜索新增 256 次普通推理、12,800 次去噪；原单位 128 张来自存档。晋级到确认阶段再新增 512 次质量推理与 26 次预热及计时推理，即 26,900 次去噪。结果包含逐操作耗时、已完成调用、断点续跑与中断尝试。已知的历史 FID 和四条输入的局部误差不能给出这两个下限的实际 FID。

## 运行与标记

```bash
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_fid.py prepare
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_fid.py fit
env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_fid.py confirm
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/flux_dev_floor_fid.py verify
```

`run` 可在一个进程中执行筛选和有条件的确认。GPU 模式使用单 RTX 5090、单推理流，Torch CPU 线程数与所选单位来源一致。准备阶段产生 `protocol.json` 与 `implementation.json`。开始筛选时产生 `fit_source.json`，训练完成得到 `selection.json`。单位胜出会在 `fit` 直接写出 `completion.json` 的 `closed_unit` 状态。其余情形由 `confirm` 写出 `confirmation.json`、`confirm256/latency.json` 和 `completion.json`。共同终评只读取经 `verify` 验证的 `status=measured`、`advance=true` 结果。[CPU 测试](../../../scripts/fid_research/test_flux_dev_floor_fid.py)
