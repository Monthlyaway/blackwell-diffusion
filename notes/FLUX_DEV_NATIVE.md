# FLUX.1-dev 单卡 BF16 与官方 NVFP4 秩 32 对照

入口使用 guidance-distilled `FLUX.1-dev` 自身的 scheduler、VAE、transformer 和文本编码器。默认两种精度均用 1024 分辨率、50 步、guidance 3.5、最大文本长度 512 和单图生成。文本编码单独运行，两种精度共享该版本的 BF16 embedding。参数依据见[模型卡](../artifacts/models/flux_dev/README.md)。

本地 BF16 文件经逐文件校验，23 个运行时文件匹配官方 revision `45d95c497444bbaebe766e1528792fc9158c0c3a`。小文件按 Git blob 验证，LFS 文件按 SHA256 验证，逐文件保留本地 SHA256。见[校验记录](../results/flux_dev/checkpoints_bf16.json)。

Nunchaku 的固定 revision 是 `1a3d3f78b545e33a0897da2101150292ebbd158a`，文件 `svdq-fp4_r32-flux.1-dev.safetensors` 大小 7,038,706,888 字节，发布的 SHA256 为 `47188bd6b236c72203ac43219d5ee285baf699d06877fc4ecec217631a57cb2f`。准备脚本在收齐后校验整个文件，在 CPU meta 设备实例化已安装的 Nunchaku V2，并验证 304 个 W4A4 层的形状、类型和秩。完整通过才写入 `artifacts/models/flux_dev_native/verified.json`。完整文件 SHA256 与发布值一致，本机验证已通过。进一步在 CPU 上用已安装的 Nunchaku V2 实际装入 dev 和 schnell 的全部打包权重，并对两者分别检查 304 组低秩参数的增益写回与恢复逐值一致。dev 的 BF16 管线也已在 CPU 实际加载，transformer 共 11,901,408,320 个参数。两轮合成特征 FID 搜索按预期恢复已知系数。CPU 检查详情见[执行记录](../results/flux_dev/adapter_cpu_checks.json)。该执行记录包含 0 张生成图，RTX 5090 的图像质量和延迟需按下述流程实测。

从仓库根目录复现，`MANIFEST` 为含 `filename`、`prompt`、`seed` 等字段的既定清单，按各次试验的预登记选择。

```bash
export PYTHONPATH=src:vendor/deepcompressor
export HTTPS_PROXY=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897
.venv/bin/python scripts/verify_flux_dev_base.py --fetch
.venv/bin/python scripts/prepare_flux_dev_native.py
.venv/bin/python scripts/run_flux_dev.py encode --manifest "$MANIFEST"
.venv/bin/python scripts/run_flux_dev.py generate --kind bf16 --manifest "$MANIFEST" --output results/flux_dev/search/bf16
.venv/bin/python scripts/run_flux_dev.py generate --kind native --manifest "$MANIFEST" --output results/flux_dev/search/official_r32
.venv/bin/python scripts/run_flux_dev.py benchmark --kind native --manifest "$MANIFEST" --output results/flux_dev/timing/official_r32
.venv/bin/python scripts/score_runs.py --manifest "$MANIFEST" --runs results/flux_dev/search/bf16 results/flux_dev/search/official_r32 --metrics fid --device cuda
```

研究循环可调用 `blackwell_quant.research.flux_dev.load_pipeline('native')` 加载已验证的原生模型，再调用 `generate_one(pipe, row)`，输出和上述 CLI 共用同一生成函数。候选参数每次更新后须生成完整对应图像，依据研究循环预登记的终端 Inception FID 更新参数。测速独立进行，3 次预热后 10 次测量，包含缓存 embedding 载入和传输、去噪、VAE 与 PIL 转换。

## 以生成图像 FID 直接更新原生低秩因子

独立入口同时支持 dev 和 schnell。每一轮实际生成并评分当前点和两组增益各自的正负探测点，再用这些点中实测搜索 FID 最低者作为下一轮中心。后续轮次的探测半径减半。注意力和前馈各覆盖 152 个原生 W4A4 模块，增益在采样前写入已有的 `proj_up`。每种配置在同一 split 使用相同的 prompt、种子和图像数，测试时保留相同物理 rank 和前向算子。代码记录各轮选择、每个候选逐图计时、原生 checkpoint、软件包、源码、参考图片与特征文件哈希。选择冻结后才计算独立 prompt 的确认 FID。

```bash
export PYTHONPATH=src:scripts:vendor/deepcompressor OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/fid_research/search_flux_gains.py --model dev --train-base official \
  --search-count 128 --confirm-count 256 --rounds 2 --output results/flux_dev/direct_fid_v1
.venv/bin/python scripts/fid_research/search_flux_gains.py --model schnell --train-base custom \
  --custom-source results/flux/search1024/custom_svd_iter_r32/config.json \
  --search-count 128 --confirm-count 256 --rounds 2 --output results/flux/direct_fid_v1
```

用 `--plan-only` 可在 CPU 校验输入并冻结实验设置。schnell 命令优化自定义 SVD 对照，并补测相同数据上的官方量化；dev 命令针对官方 checkpoint 优化。dev 自定义 SVD 对照需要从 dev 自身权重校准、保留 activation groups 和来源配置后，才能传入 `--custom-source`。两种模型协议中生成步数、guidance、文本长度都不同，FID 和延迟分别在各自模型内比较。

独立试验完成后可以直接重建选择的配置。下段复用同一生成实现；`row` 是该模型已编码且含种子的单条清单记录。

```python
import json
from pathlib import Path
from types import SimpleNamespace
from fid_research.search_flux_gains import Campaign, digest, source_metadata

run = Path('results/flux_dev/direct_fid_v1')
design = json.loads((run / 'design.json').read_text())
selection = json.loads((run / 'selection.json').read_text())
assert selection['design_sha256'] == digest(run / 'design.json')
custom = design['source']['custom']
source = source_metadata(design['model'], Path(custom['source_config']) if custom else None)
assert source == design['source']
experiment = Campaign(SimpleNamespace(model=design['model'], output=run), design, source, design['train_base'])
experiment.apply(selection['chosen'])
image = experiment.image(row)
```
