# 数据与评估协议

本实验固定使用 DeepCompressor commit `69f3473f5e1c1504bae35cc50c7858ef900a9b17` 的 MJHQ 选样规则；下载源固定到 Hugging Face revision，实际 SHA256 写入 `artifacts/data/protocol.json` 和 `artifacts/eval_models/assets.json`。

## 数据划分

`scripts/prepare_data.py` 已生成 JSON 与 JSONL 两种格式：

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| `artifacts/data/calibration.json` | 128 | 官方 qdiff COCO prompts，用于量化校准 |
| `artifacts/data/search.json` | 128 | MJHQ 独立搜索集，用于 I7 配置选择 |
| `artifacts/data/test5000.json` | 5000 | 官方 MJHQ 5000 测试集，只用于冻结配置后的最终评估 |

所有记录包含 `id`、`filename`、`prompt`、`seed`、`split`；MJHQ 记录还包含 `category`、`reference_image`。生成文件必须按 `<filename>.png` 保存。图像随机种子使用官方 `hash_str_to_int(filename)`：初值 0，逐字符 `h = (31*h + ord(c)) % 1000000007`。生成器放在 CPU 或 GPU、模型分辨率、步数和 scheduler 必须由运行记录另行固定；相同整数 seed 不足以保证不同 generator device 的噪声一致。正式协议使用官方评估中的 CPU `torch.Generator`。

MJHQ 源：`playgroundai/MJHQ-30K`，revision `15b0a659e066e763d0e9a6cd8f00e25f8af5e084`。从 `meta_data.json` 原始 insertion order 的键开始，以 `random.Random(0).shuffle(names)` 打乱，取前 5000，再排序。这个步骤与官方 `dataset/data/MJHQ/MJHQ.py::_generate_examples` 一致，不能替换成 NumPy shuffle，也不能先排序后 shuffle。

搜索集从其余 ID 中用 seed `20261205` 抽取，再排序；校准集使用 qdiff 的原始 YAML 键、`Random(0)`、128 样本和 `repeat=1`。脚本逐对检查 ID 与 NFKC/casefold/空白规范化后的文本，确保三个集合无交叉。同一测试集内部若有重复文本仍保留，以忠实复现官方选样。

初始 JSONL SHA256：

- calibration: `2bac17afb63621238d5e061f0c8664b10e32ae08b83820170637afd2f2d81537`
- search: `1eacff56551818b92ffb0672f07660f03b20940dac0af38a44271fecf59f580d`
- test5000: `95599640fd5a55f0097bbd16045b67e6c1079887142ad1f29e8b4a3afae704b4`

MJHQ 图像压缩包是 3,600,520,871 字节；脚本仅解压搜索与测试需要的 5128 张原图，保留完整 archive。官方 builder 将该数据集许可标为 Playground v2.5 Community License，并给出原链接；数据集 README 同步保存在 sources 目录，使用时需遵守其适用条款。

```bash
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 \
  .venv/bin/python scripts/prepare_data.py --download-images --download-models
```

大文件支持 4 路有界 Range 下载、断点续传和对照 HF LFS SHA256 验证，不需要 GPU。小文件使用固定 revision 的 `huggingface_hub`。

## 真实指标接口

`src/blackwell_quant/evaluation.py` 的 `ImageEvaluator` 默认在 CPU，只有调用方显式传 `device="cuda"` 才会使用 GPU。模型按需加载，评估阶段只读取本地权重，禁止无声下载或替换评价模型。

| 指标 | 实现与比较对象 |
| --- | --- |
| PSNR | RGB [0,1]、逐图计算后取平均；严格与相同 filename/seed 的 BF16 图像成对，不缩放 |
| LPIPS | 官方 LPIPS AlexNet v0.1，真实 ImageNet AlexNet trunk 与包内 learned linear weights；与 BF16 成对 |
| CLIPScore | `openai/clip-vit-large-patch14`；`max(0, mean(100*cos(image,text)))`，与官方 torchmetrics 定义一致，77-token 截断 |
| ImageReward | `THUDM/ImageReward` 的官方 v1.0 checkpoint、BLIP 预处理与 reward 归一化；可直接用于 I7 搜索 |
| FID | clean-fid `clean` resize + NVIDIA TorchScript InceptionV3 2048-D；对照选中 MJHQ 原图，**不是 BF16 生成图** |

不使用 FID 描述个位数样本的最终质量；少于 5000 时输出标记为 exploratory。正式 5000 协议必须明确模型、分辨率、scheduler、步数和 seed，候选之间完全相同。像素相同的图像 PSNR 为 `Infinity`，JSON 中明确保存为字符串，不截断成任意大值。

```bash
PYTHONPATH=src .venv/bin/python -m blackwell_quant.evaluation \
  --manifest artifacts/data/search.json \
  --generated results/candidate/images --reference results/bf16/images \
  --metrics psnr lpips clip_score image_reward fid \
  --device cpu --batch-size 8 --output results/candidate/metrics.json
```

缺少图像、权重或依赖时默认抛错。只在显式 `--allow-missing` 时将失败指标保存为 `status="unavailable", mean=null, count=0` 和真实异常；不会用零或代理指标顶替。所有逐样本指标保存 per-sample 分数及标准误。

I7 可复用同一个对象，调用 `image_reward_scores(images, prompts)`；images 可为 PIL 图像或文件路径。`paired_score_difference` 在相同 prompt/seed 上做配对 bootstrap，给出均值差、95% CI 与胜率。搜索只能访问 search，不能读取 test5000 分数选择配置。

依赖由主实验环境统一安装，本脚本不改环境。需要 `numpy pillow torch torchvision transformers lpips clean-fid image-reward`，ImageReward 上游包还需要 `openai-clip timm fairscale`。下载权重为 CLIP-L/14（revision `32bd64288804d66eefd0ccbe215aa642df71cc41`）、ImageReward（`5736be03b2652728fb87788c9797b0570450ab72`）、BERT tokenizer（`86b5e0934494bd15c9632b12f734a8a67f723594`），以及官方 AlexNet 和 Inception 权重。

## 验证记录

- 两个脚本通过 AST 语法检查。
- 生成清单通过三组交叉 ID/规范化文本无重叠断言，数量为 128/128/5000。
- 在 CPU 上以解析可解的黑色与像素值 10 的 RGB fixture 验证 PSNR 为 `28.130803608679106 dB`。
- 验证缺少 ImageReward 依赖时返回 unavailable/null，没有伪造分数。
- 权重下载与真实模型 smoke 结果在后续实验记录中补充；上述 fixture 仅验证评估实现，不是生成模型实验结果。

## I7 两阶段选择与绘图

`scripts/select_candidates.py` 读取各 run 的 `config.json`、`manifest.json`、逐样本 `metrics*.json`。它验证 prompt/seed 与规范 search manifest 一致，拒绝任何测试 ID、测试 prompt、无效/缺失评价分数、候选间样本不一致和采样配置不一致。排序键是 mean ImageReward，只有精确同分才用 mean CLIPScore；同时报告相对于 SVD baseline 的 paired bootstrap CI。

第一阶段使用例如 16 条 search prompts，保存 `metrics_screen.json`。第二阶段只评估第一阶段保留配置，并扩大到例如 64 或 128 条，保存 `metrics.json`。两个阶段使用同一个 run 路径和相同配置；第二阶段样本集合必须严格包含第一阶段。baseline 始终保留用于配对对照。最终 test5000 评分必须发生在这个选择输出冻结以后。

```bash
.venv/bin/python scripts/select_candidates.py --stage screen \
  --runs results/svd results/i1 results/i2 results/i3 --baseline results/svd \
  --metrics-filename metrics_screen.json --top-k 3 --output results/i7_screen.json

.venv/bin/python scripts/select_candidates.py --stage confirm \
  --runs results/svd results/i1 results/i3 --baseline results/svd \
  --screening results/i7_screen.json --output results/i7_selection.json

.venv/bin/python scripts/plot_campaign.py \
  --runs results/svd results/i1 results/i3 --quality image_reward --output results/plots_search
```

选择工具假定生成器在 `manifest.json` 记录生成过的完整样本集合。第二阶段可保留第一阶段图片并增量生成，然后重新计算扩大集合的分数；不得覆盖量化配置。输出包含 chosen run/config、源指标 SHA256、完整 ranking、bootstrap、前阶段 evidence 与显式的测试集未参与选择声明。

`scripts/plot_campaign.py` 从 `samples.jsonl` 读取真实测量，剔除 warmup 和 activation capture。按模型、分辨率、步数、GPU、评价 ID 集合分组，不混合不可比较的点。native 与 BF16 进入实测延迟图；`execution_kind=reference` 的 QDQ 只出现在独立质量图中。输出 PNG/PDF 和原始 CSV/JSON，默认 ImageReward，也支持 `--quality fid`。如果缺少真实质量或有效计时则报错，不绘造结果。

CPU fixture 验证已覆盖选择排序、CI、扩大子集要求、淘汰候选拒绝、native/QDQ 图分离。fixture 位于临时目录，不作为研究结果保留。

环境兼容：OpenAI CLIP 使用已弃用的 `pkg_resources.packaging`，ImageReward 1.5 使用 transformers 旧导入路径。评估模块只在导入时将包装版本解析与三个已经迁移的 utility 指向其当前同一实现，并立即恢复命名空间；没有修改依赖文件、评分模型结构或权重。ImageReward import 已在当前 transformers 4.56.2 环境通过。

## 真实评价模型 CPU 验证（2026-12-06）

`scripts/check_evaluation.py` 已在显式 `CUDA_VISIBLE_DEVICES=""` 的进程内，通过全部五种真实指标。输入为两张 MJHQ search 原图，复制为无损 PNG，仅验证评价器，**不构成生成模型的实验结果**。详见 `artifacts/eval_smoke/manifest.json`、`metrics.json` 与 `check.log`。

| 检查 | 结果 |
| --- | ---: |
| 同图 PSNR | Infinity |
| 真实 CLIP-L/14 图文评分 | 32.48415279388428 |
| 真实 ImageReward-v1.0 偏好评分 | 1.752117097377777 |
| 同图 LPIPS AlexNet | 0.0 |
| 同分布 clean-FID | -0.0005269286397719952 |

最后一项保留了 clean-fid 原始数值；两个样本的秩亏协方差在矩阵平方根计算中出现约 `5.3e-4` 的浮点残差，处于预设同分布容差 `1e-2` 内，未人为改成零。正式 FID 仍使用独立官方 5000 样本。

权重实际 SHA256：

- CLIP-L/14: `a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb`
- ImageReward: `d71dc8d4912bc633c06ab8ef1ef6a81e8199d4369f14b47b29baf1d19de561f6`
- AlexNet: `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`
- NVIDIA Inception: `f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4`

前两项与 HF LFS 完整 SHA256 对照，AlexNet 对照 torchvision 官方文件名中的哈希前缀，Inception 从 clean-fid 使用的 NVIDIA 官方 URL 下载并记录完整 SHA256。完整资产记录包含所有配置与 tokenizer 文件，位于 `artifacts/eval_models/assets.json`。

复核命令：`.venv/bin/python scripts/check_evaluation.py`。若 smoke 输入清单不存在，脚本从已经下载的 search 原图选择两张并准备无损 PNG；该命令不下载模型，不占 GPU。
