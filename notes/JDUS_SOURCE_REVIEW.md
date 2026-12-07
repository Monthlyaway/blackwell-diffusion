# JDUS：本地源码核查，非论文主表阅读

2026-12-06。工作：**Exact Channel Decoupling via Joint Diagonalization and Uniform Splicing for Diffusion Transformer Quantization**；公开仓库 <https://github.com/KdxftXr7/JDUS-DiT>。只静态读取本地 checkout，未联网、未运行仓库脚本/模型、未导入仓库模块、未安装依赖、未加载 `.pth`、未使用 GPU、未触碰服务及冻结实验。研究边界依据 [PAPER_RESEARCH_MAP.md](PAPER_RESEARCH_MAP.md) 与 [IDEA_EVIDENCE_INDEX.md](IDEA_EVIDENCE_INDEX.md)。所有建议均须等待当前冻结 campaign 完成后由主代理决定。

**结论：可见实现是“跨调用均匀抽 token → 两个通道协方差的广义特征分解 → percentile 对角平衡 → 随机 Hadamard → 分组均匀 INT GPTQ 权重与动态激活 Q/DQ → 浮点 linear”。不是 native NVFP4，也没有可核实的论文主结果数字。** 与本项目最直接的重叠在校准分布 C、等价变换 T、GPTQ/scale 目标 Q/O；不能将它描述为 I2 的实际量化激活补偿、I5 的通道排列或在线低秩分支。

## 可复核版本与证据范围

- HEAD：`eb9a6d4e0b4221a7ad1e4d7f3cbbc267b6cfd0c3`，与任务要求一致；Git tree：`1069919019fc59d410d464368777ab0a8ca0e462`；检查时该 checkout `git status --short` 为空。
- 44 个 Git 跟踪文件的内容 manifest SHA-256：`8f95df7e642fd50460e79e53f56436a5984ef04b3fda620aba9eecc8da0451fd`。算法：按相对路径排序，逐文件 SHA-256，再对 UTF-8 `path + NUL + sha256 + LF` 的拼接求 SHA-256。完整逐文件 hash、实际检查区间、调用链见 [jdus_source.json](paper_map_followup/jdus_source.json)。哈希覆盖不等于逐行阅读所有 Hadamard 常数。
- 核心 `quant_utils/jdus/jdus_quant_layer.py` SHA-256：`27ed17cb2222f9adb5929ebd50f5acd2ed84455216d571b349cacc06fd7154a7`；`base_quantizer.py`：`2418eda7cc24a124556b5634073681b2b53fd95edc62485106b98de82f811d1d`。
- **PDF 仍缺。** 此仓库没有 PDF，README 没有该论文的可取得 PDF 链接；先前官方 NeurIPS 条目也未提供可取得 PDF 是任务交接事实，本次没有重访网站。不能据此断言全球不存在 PDF。没有阅读/渲染该论文页、公式编号或主表。下文数学是从实现推导，绝非冒充原文公式。
- 静态校验仅包括文件/引用/哈希核对及 Python 标准库 AST 语法解析；未验证端到端可运行性、数值稳定性、质量或速度。

下文源码相对路径均以 `papers/followup_20261206/jdus/repository/` 为根，行号对应上述 HEAD；入口引用可从 [DiT 入口](../papers/followup_20261206/jdus/repository/dit/ptq_inference.py)、[PixArt 入口](../papers/followup_20261206/jdus/repository/pixart/ptq_inference.py)、[JDUS 层](../papers/followup_20261206/jdus/repository/quant_utils/jdus/jdus_quant_layer.py)、[量化器](../papers/followup_20261206/jdus/repository/quant_utils/base/base_quantizer.py) 打开。

## 1. 入口、数学对象与执行顺序

**实际示例路径。** `dit/w{3,4}a4.sh:1` → `dit/ptq_inference.py:48–132` → `QuantDiT` 加载权重、递归替换线性层（`dit/models/quant_dit.py:59–75`）→ `quant_layer_refactor_` 按 regex 选择 `JdusQuantizedLinear` 并先检查高精度例外（`quant_utils/base/quant_model.py:16–43`）。逐层从文件取校准输入、`get_uts_calib`、`get_jdus`、`update_quantized_weight_rotated(args.gptq)`，随后 `set_init_done` 和 DDIM 生成（入口136–167）。递归函数为 `quant_utils/utils.py:18–49`。

PixArt 是 `pixart/w{3,4}a4.sh:1` → `pixart/ptq_inference.py:44–117` → 加载自定义 pipeline/transformer → `pipe.convert_quant`（`customize_pipeline_pixart_sigma.py:209–212`）→ transformer 递归替换（`customize_pipeline_pixart_transformer_2d.py:181–196`）→ 同样逐层拼接、构造变换、GPTQ → pipeline 采样。入口99–102的 metadata 检查是调用链的实际前置门槛，见后述缺口。这里“实际路径”指静态可达调用，**不表示本次运行成功**。

令原始线性层为 `Y = X Wᵀ + b`，`X ∈ R^(N×C)`、`W ∈ R^(O×C)`，C 为输入通道。`get_jdus` 的顺序（`jdus_quant_layer.py:24–52`）：

1. 保存输入；生成 C×C 的随机符号归一化 Hadamard 矩阵 H。`random_hadamard_matrix` 先造随机 ±1 对角阵，再经 `matmul_hadU`（`quarot_utils.py:159–193`）。实际对象是全维稠密矩阵；不是逐 block16 的排序。1152/4608 的 `get_hadK` 会走 K=144 分支（101–155），其固定矩阵由 `hadamard_mat.pth` 读取（262–267）；本次只对这个数据文件求 hash，未反序列化。
2. 将 X/W 转为 float64，按 `np.cov(..., rowvar=False)` 计算 **中心化、样本归一化的 C×C 通道协方差** `C_X`、`C_W`（32–33）。W 的观测轴是 O 个输出行。不是未中心化 `XᵀX`，也不是激活量化误差协方差。
3. 对 `C_W = U diag(λ) Uᵀ` 做 `λ̃_i = max(λ_i, max(λ)·τ)`，构成 `A = C̃_W⁻¹ = U diag(1/λ̃) Uᵀ`；τ=`svd_threshold=1e-3`（35–37）。变量名虽含 SVD，调用的是 `np.linalg.eigh`，并未截断为低秩。若最大特征值为零，比例下界也为零，源码没有额外绝对下界。
4. `ε_X=max(ε₀,10 ε₀ max diag(C_X))`，`B=C_X+ε_X I`，ε₀=`1e-5`（39–40）。调用 `scipy.linalg.eigh(A,B)` 得 G 和 Λ（42），即 `A G = B G Λ`，按该求解器归一化有 `Gᵀ B G=I`、`Gᵀ A G=Λ`。
5. 构造 `X₀=XG`、`W₀=WG⁻ᵀ`，逐输入通道取二者绝对值的99.5百分位 `p_X,p_W`，各下截断到 `1e-5`。令 `S=diag(p_W^α / p_X^(1−α))`；DiT α=.5，PixArt α=.61。最终 `M=G S H`，权重侧矩阵 `M⁻ᵀ`（44–52）。这里的 percentile 用于平衡，不等于截掉0.5%激活。
6. 用未量化的变换后校准输入 `X_M=XM` 构造 GPTQ Hessian；变换权重 `W_M=WM⁻ᵀ` 后作 GPTQ Q/DQ，结果写入 `self.weight.data`，丢弃保存的 `input_data`（54–85）。在线逐调用计算 `x.double() @ M`，转回输入 dtype，动态 A Q/DQ，然后 `F.linear(x, self.weight.to(x.dtype), bias)`（87–101）。

**“exact”的可证明范围。** 对任意可逆 M，在精确算术和量化前 `(XM)(WM⁻ᵀ)ᵀ=XWᵀ`，bias 不变。若用正则后的 B 和裁剪后的 `C̃_W`，有 `Gᵀ B G=I` 和 `G⁻¹ C̃_W G⁻ᵀ=Λ⁻¹`，这才是这里两个互为逆转置的坐标系同时对角化的对象。原始统计满足 `Gᵀ C_X G=I−ε_X GᵀG`；实际 `C_W` 也不一定等于 `C̃_W`。S 保留上述正则对象的对角性，但追加 H 一般重新引入非对角项。因而不能说最终 `XM/WM⁻ᵀ` 的原始协方差都严格对角，也不能把浮点/量化后的输出称为严格等价。源码没有对应的误差上界或数值验证。

## 2. Uniform splicing、校准分布与优化目标

`get_uts_calib` 是与 uniform splicing 对应的可核查操作（DiT入口31–46、105–111；PixArt入口26–41、80–86）。输入是 `activation[T,N,C]`；入口令 `norm_weights=ones(T)/T`。每次调用抽 `floor(N/T)` 个 token，将所有取整余数加到 `argmax(token_counts)` 对应的第一槽，再在各槽内 `randperm(N)` 无放回抽取，拼成 **N×C 而非 TN×C**，最后再 shuffle。所谓“uniform”有取整余数偏向首槽；不加显著性、梯度或任务权重，不保留空间/完整序列次序，也不确保 conditional/unconditional 各占固定数。

T 是保存 hook 的**调用次数**，不是总能直接解释为唯一时间步数。DiT 的单次完整轨迹使第一维对应100次去噪；PixArt 多个 prompt batch 的输出被连续 append，第一维混合了 batch 与 timestep。因此该实现是对调用槽近似均匀抽样，没有显式时间标签或按时间聚合逻辑。README 也未定义论文中 US 的更完整语义；不可补造理论定义。

| 项目 | 本地可证明配置/行为 | 具体来源与限制 |
| --- | --- | --- |
| DiT 校准 | 每层重新抽50个不同 ImageNet class ID，随机初始噪声；CFG1.5使网络输入含条件/无条件两半；每个 Linear 单独跑完整100步轨迹 | `dit/get_calib_data.py:28–41,66–111,143–163`；shell固定CFG1.5/100步，seed未传，默认0（178）。每层 RNG 继续前进，非所有层共享同一批50轨迹；收集的是生成轨迹输入，并非真实图像输入 |
| DiT 时间 | `create_diffusion("100")` 对1000步 linear noise schedule 做单段等间隔取整 respacing，再倒序DDIM，eta默认0 | `dit/diffusion/__init__.py:10–45`、`respace.py:31–62`、`gaussian_diffusion.py:600–680`；不是字符串 `ddim100` 的特殊整数 stride 分支。`respace.py:124–136` 根据 cfg_scale 路由到 `forward_with_cfg`；后者只对前三个输出通道做CFG（`models.py:275–293`） |
| PixArt 校准 | `samples_8.txt` 的8行非空prompt，默认batch4、20步、seed42；每个 Linear 重跑2个batch，每个batch新建 generator 并重新设seed42 | `pixart/get_calib_data.sh:1–4`、`get_calib_data.py:59–80,105–149`。通常为40次hook，但确切次数取决于外部加载 scheduler；本次无运行日志确认。校准用 stock Diffusers pipeline；CLI `--cfg-scale` 被解析但未传给 pipeline，不能把任意CLI设置视为已生效 |
| 保存结构 | 每次hook将前导 batch/token 轴展平，逐调用 `stack`，按层 `.pth`/`.pt` 保存；`../../calib_data.pth` 实际被当目录 | 两个 `get_calib_data.py` 的 hook/process/save_path。不保存prompt/时间/CFG分半标识。注意同token数不等于独立prompt数 |
| GPTQ reshape | DiT `calib_batch_size=50`，PixArt=8；将拼接后的N行重排 `[B,N/B,C]` | `jdus_quant_layer.py:65–79`。该B控制 Hessian 归一化/reshape，不代表拼接后仍有B条完整轨迹；N必须可整除B |

**优化目标必须分开描述。** JD 没有优化器训练、学习率、epoch或图像损失；它是一次协方差分解，加固定 α 的 percentile 平衡与随机 H。`torch.optim` 的 import 不表示执行了训练，两个入口都禁用梯度。GPTQ 的 `H_GPTQ = (2/B) X_MᵀX_M` 是**未中心化**的变换输入二阶矩（`base_quantizer.py:268–287`），加 `.01·mean(diag(H)) I`，Cholesky 求逆因子，按128列 block 做误差反馈（289–360）。没有 act-order 排序；没有低秩残差或高精度通道支路。

它对应给定 `X_M` 的标准权重输出重构近似目标 `||(W_M−Q_W)X_Mᵀ||²_F`，并未把实际 `Q_A(X_M)` 放进 Hessian/补偿目标。scale 搜索又是另一代理：每个输出行、每128列组，以区间缩小因子 `p=1−i/100, i=0…79`，在80个候选中最小化 `Σ|w−DQ(Q(w))|^2.4`。配置叫 `mse=True`，默认 norm 实为2.4，不能写成纯L2 MSE。默认 perchannel=True、channel_group=1、clip_ratio=1、grid=100、maxshrink=.8；group/block均128（`base_quantizer.py:67–100,611–670`）。候选scale是普通浮点实数，不受 E4M3 表示约束；这不是本项目的合法 E4M3 scale 搜索。

## 3. 格式、保护层、在线操作与预算

四份 YAML 均配置非对称均匀量化：W=3或4位，A=4位，`group_size=128`、weight `gptq=True`，四个推理 shell 均传 `--gptq`。DiT YAML 的 `group: tensor` 在 `BaseQuantizer` 中没有读入（25、35行被注释）；实际权重粒度是**每输出行×连续128输入通道**，activation粒度是**每token×连续128输入通道**。不是整张量单scale，也不是 NVFP4 block16。

码本为 `k∈{0,…,2^b−1}`，`k=clamp(round(x/δ)+z)`、`DQ=δ(k−z)`。GPTQ见 `base_quantizer.py:700–714`；activation逐调用从组内包含零的min/max求scale和zero point（421–478），再反量化（481–504）。没有 E2M1 非均匀值表、E4M3 block scale、FP32 tensor outer、FP4打包或native FP4 GEMM。整数样值和反量化值保存在浮点 tensor；主线性层用浮点 `F.linear`。`use_kernel=False`（`quant_layer.py:49`）；`--hardware/--profile`只解析，入口没有消费它们。

| 保护范围 | 源码可确定内容 |
| --- | --- |
| DiT | `remain_fp_regex="t_embedder|adaLN_modulation|final_layer"`，JDUS regex=`attn|mlp`（两个DiT YAML:6–11）；每个block的attention投影/MLP匹配。patch Conv、label Embedding不属于Linear替换；norm、非线性、attention矩阵运算不经这些INT量化器。入口先 `model.half()`，保护表示此处FP16常规路径，不意味所有内部算子都强制FP16 |
| PixArt | `pos_embed|norm_out|adaln_single|caption_projection|proj_out` 保留；JDUS=`ff.net|attn`（两个PixArt YAML:3–10）。self/cross-attention投影均匹配，**没有对cross K/V单独豁免**；VAE/text encoder不在 `pipe.transformer.convert_quant` 范围。模型以FP16加载；具体scheduler/model config来自外部checkpoint，不能由本地类默认完全替代 |
| 共同 | bias保留原浮点（`quant_layer.py:34–41`）；attention logits/softmax/AV、normalization/残差、scheduler、VAE等未被当前INT Linear路径量化。仓库中存在attention量化类，并不代表此入口启用它 |

**在线与静态内存。** 每个 JDUS Linear 新增一次 C×C 稠密 float64 输入变换（约 `2NC²` 浮点操作，代数计数，非实测），再做float→输入dtype转换、逐组动态min/max与Q/DQ、浮点linear；没有把M吸收到上游norm/残差中，没有在线fast-Hadamard调用。权重变换/GPTQ在离线入口执行，但此入口每次推理启动都会重新构建，没有实际调用已导出量化状态加载路径。

`get_jdus` 将 H、M、M⁻ᵀ 三个 C×C float64 tensor 留作对象属性，更新权重后没有删除；仅 `input_data` 被删除（`jdus_quant_layer.py:26,51–52,81–85`）。故这份实现每层保留的变换数组约 **24C² bytes**，其中推理必用M为8C²；例如C=1152三者30.375 MiB，C=4608三者486 MiB。这是源码结构推导，**不是实测显存，也不是论文报告预算**。M等不是 `nn.Parameter` 或 registered buffer，常规state_dict/.to语义也不能自动保证保存/迁移它们。

`self.fp_module`/`fp_weight`仍保留原始权重对象（同一原始Parameter的引用不重复算一份）；GPTQ后的反量化权重由 `.float()` 输入得到FP32且单独保留，forward再转到x dtype（`quant_layer.py:20–41`、`jdus_quant_layer.py:81,100`）。因此示例中量化主权重本身不是O×C×b/8压缩存储，通常还保留原FP16权重；bias共享。动态scale/z数组每次形如 `[N,C/128]`；另有变换/量化中间量、离线C²协方差/Hessian及求逆工作区。GPTQ helper只保留最近一组scale/z，主路径保留DQ权重，未形成完整打包导出预算。无训练参数增量可报为LoRA rank；这里的额外状态是满秩变换和重复权重存储。

仅能证明上列操作/状态存在。**W3A4/W4A4标签不证明3/4位硬件执行、压缩率、带宽或速度提升**；没有本地benchmark日志、设备条件、延迟、峰值显存、校准wall-clock或摊销数据可填写。

## 4. 未被示例调用的代码与复现缺口

| 代码/配置 | 静态核查结果 |
| --- | --- |
| `quarot_utils.py:2–81,196–255` | pre/post/embedding/head rotation、LN融合/均值融合、`matmul_hadU_cuda`、`apply_exact_had_to_linear`均无当前入口调用；JDUS文件仅import了 `matmul_hadU_cuda`。真实调用的是生成H所用的 `random_hadamard_matrix → matmul_hadU → get_hadK`，在线是稠密matmul。不能用闲置fast-Hadamard函数宣称在线融合 |
| `quant_utils/base/quant_attn.py` | CogVideoX风格attention-map量化辅助类无本地模型导入/实例化；`forward_with_quant_params`只被它引用。示例配置也没有attn块，不能把其中视频分块/混精度当JDUS图像主线 |
| mixed precision、静态RTN、训练时间采样器 | 四份YAML位宽均为标量，未走ListConfig混精度分支；当前weight走GPTQ，非普通StaticQuantizer RTN；`dit/diffusion/timestep_sampler.py`的训练schedule sampler未被两个生成/校准入口导入。JDUS的时间抽样来自hook后`get_uts_calib` |
| `dit/models/quant_dit.py:40–54,90–138` | 旧INT8导出helper与注释中的W8A8 kernel无入口调用，相关extension import也被注释（34–37）。不能当native W4A4/NVFP4后端 |
| quant state save/load、checkpoint/profile选项 | 模型内定义save/load helper，但推理入口不调用；`quant_param_ckpt`、`quant_weight_ckpt`、hardware、profile只是解析项。PixArt `--ckpt/--smooth_quant/--cfg-scale`也未控制其预训练加载/forward |
| `pixart/ptq_inference.py:99–102` | 强制检查 `metadata.pt`；仓库唯一metadata引用即此处，校准脚本只按层保存activation、不生成metadata。本地没有该文件。因此文档展示的校准→推理流程缺少这个前置产物；不是本次已实测报错 |
| 缺层activation | 两入口找不到层文件时warning后skip，但量化层M仍None且quant_mode仍True；后续forward使用M，未见安全回退到FP模块（DiT94–100、PixArt73–75、JDUS18,91–100） |
| `--gptq`与YAML两开关 | 给定YAML `gptq=True`时，构造wrapper暂时因H=None原样返回W，之后只有CLI `--gptq`才采集H（`base_quantizer.py:289–292`；JDUS57–81）。若用户只省略CLI flag，weight会保持未量化的变换权重，不能把它称为同配置RTN；四个发布shell确实都带flag |

这些问题说明应先复核产物/调用链，不能证明作者论文实验也存在相同问题，更不能推断结果真实性。未执行仓库脚本，未做任何修复。

## 5. 结果数字与公平比较条件：有配置，无主表

README 仅说明DiT/PixArt用途、DiT-XL/2 ImageNet256²/100步示例和用ADM suite计算FID/sFID/IS/Precision（README:25–75）；没有结果表、图、方法对比分数、消融、速度/显存数字或论文PDF。源码/配置也没有可当作主结果的评测记录。依赖中存在 `pytorch-fid` 不构成已评测证据。

| 条件 | DiT本地示例 | PixArt本地示例 |
| --- | --- | --- |
| 模型/数据 | DiT-XL/2，depth28/hidden1152/heads16，ImageNet class条件；具体checkpoint revision/hash未附 | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`，README称COCO；checkpoint revision/hash、COCO split/选取规则与参考图未附 |
| 步数/分辨率/CFG | shell100步、256²、CFG1.5；DDIM eta0；上述前三通道CFG细节须保留 | CLI默认20步；不传height/width，以加载模型sample_size×VAE scale factor为准，类默认128且目标模型标为1024；**1024²是目标配置推断，非本地运行验证**。custom pipeline默认guidance4.5，CLI cfg没有传入；scheduler具体类/配置外置，未知 |
| 生成数量/batch/seed | 默认resume0，1000类×每类10张=10000张；网络CFG batch20；seed42 | prompt文件1024行，其中第444行为空；入口strip后仍append，默认batch1意味着请求1024张、包含1个空prompt；seed42，每batch重置generator。与8个校准prompt按strip精确匹配重叠数0，不证明语义去重或独立数据来源 |
| 文件输出 | PNG，VAE `/0.18215`；`ptq_inference.py:134–167` | JPG，`ptq_inference.py:123–144`，reference预处理/评测脚本未知 |
| 主表指标/样本数 | **缺**。10000是此代码计划生成数，不能替论文主表评测数 | **缺**。1024是本地prompt行数，不能替论文主表评测数 |
| 公平baseline | **缺**：无BF16/FP16/RTN/其他方法结果及同数据、同seed、同保护层、同校准量、同搜索预算条件 | **缺**；README致谢ViDiT-Q/VETA-DiT不等于公平baseline实验 |
| 质量—成本证据 | FID/sFID/IS/Precision/IR/CLIP/LPIPS/PSNR数值、置信区间、设备/计时范围、显存、离线成本均缺 | 同左 |

不能填补任何未公开数值，也不能把当前项目的PixArt MJHQ、20步、nativeNVFP4 block16成本点与这里COCO/INT group128拼成公平排名。

## 6. 与 I1–I7 的交集、可借鉴点和下一轮诊断

以下本项目事实只取自开头两份研究边界文档，没有读取运行中的结果或项目runtime。

| 方向 | 重叠与具体区别 |
| --- | --- |
| I1 误差感知低秩 | 都利用二阶统计；JDUS同时使用中心化X/W协方差并作满秩可逆坐标变换，无量化误差二阶矩、无rank受限高精度补偿。不能把JD eigendecomposition写成加权SVD低秩，也不能用相同“4bit”忽略其满矩阵在线成本 |
| I2 合法code补偿 | GPTQ也作离线权重误差反馈；JDUS Hessian输入是未量化XM，未直接优化 `Q_A(XM) Q_Wᵀ ≈ XWᵀ`，没有枚举15个合法E2M1值。I2固定低秩/scale并吸收实际activation误差的区别仍存在；离线补偿原则本身并不因此新颖 |
| I3 合法scale搜索 | JDUS已有分组区间/scale搜索，不能主张“首次搜索scale”。其候选是均匀INT普通浮点scale、目标Σ|e|^2.4；I3受E4M3/E2M1与完整输出残差约束，固定低秩且用实际Xq。格式、目标、校准分布须分别控制 |
| I4 activation outer | 都可能通过重分配动态范围降低误差；JDUS的S是离线通道对角等价变换，A是逐token/group128普通浮点scale，没有NVFP4 tensor/token outer和E4M3归零分析 |
| I5 通道分组 | 都改输入通道坐标，但JDUS是满秩混合GSH，不是置换、相似度排序或有限swap；US拼接的是跨调用token行，完全不是通道splicing。可借二阶统计诊断，不能当成已实现OCG或I5变体 |
| I6 空间舍入 | 本路径独立round/clamp，不维护2×2空间tile；校准拼接还打乱空间次序。没有频谱/均值误差目标或原生重打包机制 |
| I7 终任务选择 | 没有图像指标驱动的候选选择或heldout保护；α=.5/.61是给定配置，来源/搜索过程未披露。不要把GPTQ clip网格称作终任务搜索 |

**可借鉴：**（a）将跨调用校准覆盖作为独立变量，记录timestep/CFG/prompt并按prompt划分；不能直接复制丢失标签和余数偏首槽的采样。（b）将协方差条件数、正则幅度、percentile平衡前后的通道尾部作为离线诊断量。（c）用同校准分布、同保护范围的强GPTQ clip搜索作为对照，并明确其L2.4目标与I2/I3目标差别。（d）先检查变换的未量化等价性和量化后目标失配，再讨论生成质量。

**不应直接迁移：** full C×C float64在线M、保留三份稠密矩阵、INT group128/非对称zero-point、无真实Xq的GPTQ目标、未使用的CUDA/INT8辅助路径。这些都不满足当前nativeNVFP4 block16/物理rank与原生打包约束。若未来采用结构化/可融合变换，必须重做数值、格式、预算、内核和公平baseline证明，不能借此代码的位宽标签获得系统结论。

仅建议两个最有信息量的后续判断；**本次没有启动它们**：

1. **先区分校准覆盖与量化激活补偿目标。** 冻结实验完整报告后，在新的开发/确认数据上，保持smoothing、scale、物理rank、保护层和token预算不变，先只对比当前采样与有标签的跨时间/CFG分层抽样，再检查同一数据下标准GPTQ的未量化X目标与I2实际Xq目标。记录按时间/模块的heldout `Q_A(X)Q_Wᵀ` 输出误差及activation误差相关项。若收益只由覆盖带来，优先修校准；若同覆盖下I2仍改善，才支持实际activation补偿的增量。层误差只作机制诊断，最终仍需独立生成/保真度结果及同路径成本。
2. **先判断“decoupling”是否命中本格式的主要损失。** 只选少数关键层，在新的离线诊断中分别记录原始C_X、加ε后的B、裁剪C_W、G/S/H各阶段的off-diagonal能量、条件数与量化前等价误差；同时用合法NVFP4 block16比较实际输出目标。若只有正则统计变得对角、尾部或实际量化输出无改善，就不投资在线满矩阵旋转；若信息集中在少数通道/模块，优先研究可编译的分组/对角或受预算约束的补偿。此处提出判断标准，不预言收益，也不将源码代数性质当作生成机制已被验证。

这份材料可填补“JDUS公开源码究竟做什么”的查新缺口；PDF主表、方法论论证、完整实验协议及真实硬件证据仍须保持缺失标记。
