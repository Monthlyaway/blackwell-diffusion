# FD520 输出头的原生独立确认

训练用的生成分布由 400 张发行版锚点和 120 条可变样本组成，参考分布有 2,500 张真实图像。按该 FD520 在发行版、已有配对 FID120 拟合头、新 FD520 拟合头间选型，相等时按上述顺序选取。训练用的提示、锚点和真实参考均与确认集分开。独立确认使用预定的 400 条 MJHQ 提示，固定输入种子、缓存嵌入和对应真实 JPEG。此前其他 SANA 研究用过相同面板。既有两个对照的普通图像与时钟来自父实验。[训练设计](design.md) · [确认协议](confirm_protocol.json)

独有的 FD520 拟合头在训练选型中胜出时，整程执行 20 步、CFG 4.5、单图 1024×1024 的原生 SANA。前 19 步使用公开发行权重，末步使用已冻结的 BF16 输出头。只生成这个候选的 400 张 PNG。发行版和 FID120 拟合头各 400 张，复用已核验的同序父实验 PNG、参考和 Inception 特征。三组在独立会话用同一 RTX 5090 交错计时，起始时序逐提示轮换，各预热 3 次并同步计时 10 次。从加载缓存文本嵌入到返回 PIL 图像，不计模型加载、特征提取和 PNG 写盘。

若选中已有端点或新头与已有物理权重逐值相等，不追加质量图或计时。此时重算已测两臂的 FID400 及配对差，并列出来源时钟。物理别名沿用其同一端点的质量和延迟。对独有且落选的 FD520 头，不给出留出数值。所有实测组的差异使用相同的十个类别平衡删除组，每组移除每类四条及其参考图。独有的 FD520 头同时改善发行版和旧拟合头的留出 FID，且中位延迟不超过发行版的 1.05 倍，才取得未来统一 FID5000 评测资格。

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
driver=scripts/fid_research/sana_anchored_head_confirm.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" prepare
# 父实验 400 条普通确认和本次训练选择均核验后执行
.venv/bin/python "$driver" generate
.venv/bin/python "$driver" time
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" evaluate
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$driver" verify
```

最终数字和报告写入同目录的 `confirm_result.json`、`confirm_report.md`、`confirm_completion.json`，核验标记为 `confirm.verified.sha256`。
