# SANA test5000：生成阶段的固定示例预览

本页是独立 test5000 的定性预览，创建于 2026-12-06，SANA naive 的 5000 张生成尚在进行时；完整 5000 张质量指标尚未产生。四个方法均已冻结。本预览没有读取任何部分质量分数，没有修改候选、配置、生成代码或队列，也不能作为选参依据。后续自动最终报告仍需全部 5000 张的完整性验证与完整评分。

## 来源与复现

- 对比图：[sana_test5000_fixed_first6_preview.png](../results/reports/sana_test5000_fixed_first6_preview.png)。实际调用 `view_image` 查看了这张图。
- 来源记录：[sana_test5000_fixed_first6_preview.json](../results/reports/sana_test5000_fixed_first6_preview.json)，包含 manifest / selection policy / 各运行配置的 SHA256，以及 24 张输入图片逐张 SHA256、样本 ID、seed 和完整提示词。
- 样本严格采用 [final_visual_examples_policy.json](../results/final_visual_examples_policy.json) 预先规定的 test5000 索引 **0–5**。渲染程序检查了 policy、manifest、每个运行中的提示词和 seed 一致性。
- 列顺序：`bf16`、`svd_iter_r32`、`i3_output_mse`、`naive`。每格是原始 1024×1024 图片的 384×384 缩略图，总图为 1536×2739；缩略图不适合裁决像素级细节。

CPU 复现命令：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/render_comparison.py \
  --runs results/sana/test5000/bf16 results/sana/test5000/svd_iter_r32 \
         results/sana/test5000/i3_output_mse results/sana/test5000/naive \
  --manifest artifacts/data/test5000.json --indices 0 1 2 3 4 5 \
  --selection-policy results/final_visual_examples_policy.json \
  --size 384 --output results/reports/sana_test5000_fixed_first6_preview.png
```

## 实际可见观察

| 固定索引与场景 | 共同点和差异 |
| --- | --- |
| 0：白背景草本饮品 | 四列都有白背景、透明杯和绿色枝叶，构图相近。naive 的杯口左侧多出一根斜向条纹状物体，叶片和底部散落细节也不同；不能仅由提示词判断该附加物的总体质量影响。 |
| 1：乌冬面 | 四列都是木桌上的深色碗、橙黄色面条及虚化餐厅背景。碗的轮廓和主体位置接近，面条形状、碗壁纹样、筷子位置及桌面碎屑不同。仅由缩略图不能判断乌冬种类是否准确。 |
| 2：青铜与深青色奇幻景观 | 四列均保留水面、远处暖色地平线、青色天空与前景小人。岩峰轮廓、云纹、倒影和人物相对位置有变化；各列仍呈现完整的景观结构。 |
| 3：太空护卫舰 | 四列均有完整舰船、星空、行星和明亮旋涡背景。SVD 的舰船更接近正面，BF16、I3 和 naive 更接近斜前方视角；舰体、桅杆、帆面和背景行星位置均有变化。提示词包含 `front view`，但这里不据此给方法总体排名。 |
| 4：晴天奇幻城市天际线 | 四列都有晴空、尖塔、红瓦屋顶和河流。SVD 与 I3 相比 BF16 出现较明显的建筑排列、太阳位置和河道构图变化，naive 的大体布局较接近 BF16。可见黑色画幅边缘：I3 顶部有明显黑带，底部也可见黑边；其他列的底部也能见到不同程度的黑边。BF16 本身也有底部黑边，因此不能把所有边框现象归因于量化。 |
| 5：巴黎与亚利桑那沙漠夜景 | 四列均能辨认埃菲尔铁塔、城市灯光、红色台地和仙人掌。SVD 左侧出现明显更高的细长岩柱，I3 与 naive 的前景仙人掌、台地分布和铁塔相对位置也有变化；夜景的主要元素仍在。 |

这 24 张缩略图没有出现整幅纯噪声、全黑、全白或完全不可辨认的场景崩溃。这个判断只描述已查看的固定示例，**不等同于完整 5000 张不存在异常**，也不排除细节错误、黑边或提示词符合度问题。

固定 6 图既不能支持总体生成质量排序，也不能证明 I3、SVD 或 naive 的统计收益。相对 BF16 的视觉相似性也不是生成质量本身。FID、ImageReward、CLIP 和与 BF16 的保真度指标仍需等待完整冻结评测，最终性能判断还需结合独立延迟与显存测量。
