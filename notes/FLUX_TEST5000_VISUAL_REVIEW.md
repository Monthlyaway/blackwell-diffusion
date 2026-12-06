# FLUX test5000：固定样图观察

2026-12-06，主进程在完整质量评分仍运行时实际查看了四种配置的固定六行样图。样本沿用 `results/final_visual_examples_policy.json`：test5000 manifest 前六行，规则创建于 05:33，未按本次评分或观察结果挑选。使用已有 `scripts/render_comparison.py`，没有改冻结推理或评分代码。

- [四列六行对照图](../results/reports/final5000/flux/fixed_first6.png)
- [图像、配置、prompt/seed 和选择规则溯源](../results/reports/final5000/flux/fixed_first6.json)

列顺序为 BF16、自定义 SVD32、官方 native v2、自定义 I3。以下仅是这些具体样本的直接视觉观察，不据六图推断总体排名。

| 固定行 / prompt | 实际观察 | 对结果解释的用途 |
| --- | --- | --- |
| 0 / drinking herbs | 四列都保留白背景、花草和中央玻璃杯。BF16 杯中有绿色枝叶，自定义 SVD32 杯中枝叶基本消失；官方及 I3 杯中有绿色枝叶，但形状及周围植物细节不同。 | 存在局部内容变化，不能仅看宏观构图就认为输出等价；这一行也不能单独证明 I3 整体保真度更好。 |
| 1 / udon, photorealistic, very detailed | 四列均生成灰蓝长发的女性角色近景，没有乌冬面。主进程另外查看了对应 MJHQ food 参考图，参考确为一碗乌冬面。四列人物细节也不同。 | 这是包含 BF16 在内的共同语义失败，不能归为量化方法独有的错误，也不能因保持 BF16 的人物构图就声称符合 prompt。其成因没有通过这一张图确定。 |
| 2 / apocrypha landscape | 四列均为青色山峰、水面和橙黄色天体；山峰轮廓、中央建筑、反光纹理有变化。 | 场景类别和色调稳定，但像素/感知保真度仍可能不同。 |
| 3 / Frigate Ship | 四列都有迎面船体、星空、月亮和橙色地平线；帆与桅杆、船体倾向、月亮位置明显变化。 | 可以直观看到几何及布局漂移，需结合全样本 LPIPS/PSNR，而非只用好看与否判断。 |
| 4 / Norrköping skyline | 四列均保留暖色天空、云层和中心尖塔；天空与建筑的局部形状有差异。 | 此样本宏观构图较稳定，无法从缩略图确定方法排名。 |
| 5 / Paris / Arizona desert at night | 四列均为黑色夜空、发光埃菲尔铁塔和道路灯光；灯轨、路面及前景几何有差异，均未明显呈现 prompt 中的沙漠。 | 同样说明文本符合度与保持 BF16 输出是不同维度。 |

## 与后续定量结论的衔接

针对 udon 这一处具体语义失败，另做了最小输入核对：实际缓存 `artifacts/embeddings/flux/2b2ad6c41d371c657b2ef2bf.pt` 保存的 prompt 为原始 `udon, photorealistic, very detailed `，model 为 flux，encoder provenance 与当前缓存一致；张量形状为 `[1,256,4096]` 和 `[1,768]`。`runtime.generate_one` 按 prompt 哈希取缓存并检查这些字段，渲染脚本也已验证四个 run 的该行 prompt/seed 与固定 manifest 相同。未发现简单的文件名/prompt 元数据错配；这项核对没有重新执行文本编码，不能单凭它唯一确定语义失败的成因。

这些固定样图已经展示了“局部内容变化”和“所有精度共同存在的文本符合度失败”，但不能支撑某个量化方法的总体优势。仍需读取四组完整的 CLIP、ImageReward、FID、LPIPS、PSNR，以及与自定义 SVD 和官方 native v2 分别比较的配对结果。质量、BF16 保真度和系统成本应分别解释，不把某一行有利现象或单一保真度指标包装成普遍质量改善。

这批 test5000 已用于观察；下一轮可以由其提出假设，不能再称为下一轮未见测试。没有据这六行改变当前候选、配置或评分参数。
