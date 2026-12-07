# 用完整图像 FID 拟合 FLUX.1-dev 的提示词增益

原生 SVDQ NVFP4 的两套静态配置均在同一组 128 条 MJHQ 提示上完成过 50 步、1024×1024、CFG 3.5 的单图生成。原搜索在九个配置中用 2,500 张 MJHQ 训练参考图选出了前馈增益 1.0625。使用 128 张匹配参考时，单位增益在这两套配置中领先。本实验检验能否从推理前已有的 CLIP 文本向量判断哪些提示更适合提高前馈增益。[物理端点](../pooled_fid_v1/challenger.json) · [权重误差与图像 FID](../packed_weight_audit_v1/REPORT.zh.md)

对同一提示，在单位增益图组中替换一张高增益图，再在高增益图组中反向替换一张单位增益图。两次完整图像 FID 的有向变化取平均，得到这个提示的训练标签。以 768 维 pooled CLIP 条件做带截距的岭回归，预测变化小于零时提高前馈增益。每折重新计算该折训练图像的替换标签，然后把四折留出提示各自选中的图像合并计算一个完整的 FID。最终动态模型用全部 128 条重新拟合。[模型与精确 FID 替换实现](../../../scripts/fid_research/flux_prompt_response.py) · [预先冻结的协议](protocol.json)

| 训练选项 | 128 张生成图对固定 2,500 张参考图的 FID |
| --- | ---: |
| 官方单位增益 | 165.058226 |
| 前馈增益 1.0625 | 165.026279 |
| 提示词预测 | 164.558248 |

四折留出预测在 58/128 条提示上选择提高前馈增益。按上述三者的实际图像 FID 选中**提示词预测**。两个端点均来自历史原生生成，本次拟合额外生成 0 张。端点先在这些训练图上筛选，因此交叉拟合分数仍用于开发。[拟合系数、逐提示成本及选择](selection.json) · [逐图收据](train_sources.json) · [拟合特征](train_features.npz)

独立测量使用另一组 128 条已冻结的提示。每个提示从该提示的两张原生图中按冻结规则选择一张，按匹配的 128 张参考 JPEG 计算主 FID，并使用固定 2,500 张训练参考图计算次要 FID。保留单位增益、常数高增益、完整拟合的文本规则和训练选中的配置。该组也参与上游静态增益的拟合。本实验使用离线逐行选择，动态安装和执行增益的端到端延迟需要另行测量。[独立面板](../pooled_fid_v1/new_fit128.json)

从仓库根目录运行。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset MKL_NUM_THREADS
export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor
.venv/bin/python scripts/fid_research/flux_dev_prompt_gain_fid.py fit
# 上游 pooled_fid_v1/selection.json 完成后执行
.venv/bin/python scripts/fid_research/flux_dev_prompt_gain_fid.py evaluate
```
