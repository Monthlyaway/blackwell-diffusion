# 下一轮数据边界：先核对可用性，不提前开始实验

2026-12-06，CPU静态检查。根据论文地图要求，下一轮不能把已观察的final5000再次称为未见test。本次只核查本地数据和历史/预留manifest，不读取图像评分、不选择新候选、不生成新数据划分；现有冻结队列照常运行。

[可复现审计脚本](../scripts/audit_next_round_data.py)、[实际审计结果及输入哈希](../results/next_round_data_readiness.json)。

- 固定MJHQ源共30,000条，revision `15b0a659e066e763d0e9a6cd8f00e25f8af5e084`，metadata哈希与原协议一致。
- 保守排除所有本地记录或预留的完整prompt manifest，包括calibration128、search128、当前test5000和预先准备的search_confirm256；不只排除实际生成的前缀。合计5,512个唯一ID，其中qdiff与MJHQ属于不同来源。
- 余下24,561条唯一规范化prompt；再排除去标点后同词序重复，得到 **24,545条**，十类别各2,413–2,492条，均在已有3.6GB图像压缩包中找到非空成员。
- 预留search_confirm256的ID与已记录results生成manifest无交集。本审计仍整体排除它，不把“没发现结果manifest”扩大为已经证明从未使用。

因此无需为了新的prompt级划分立即下载另一份MJHQ。当前数字只是可用性：未做语义近重复筛查、未解码这些参考图、没有新split/seed分配，没有编码或GPU实验。词面不重复不等于语义独立；压缩包目录有文件也不等于完整解码验证。结果manifest含某prompt不表示其每张图都完成或被评分。

阶段0结束后，结合完整PixArt/FLUX结果决定主指标、最小有意义增益、护栏及样本量，再在上述未使用池中建立校准/选择/确认/报告边界，保留跨split近重复检查和版本化manifest。新的MJHQ prompt检验的是同来源prompt泛化；新seed检验seed稳健性；第二数据集需要另列来源，三者不能互相替代。

此项核查完成的是后续研究的可执行准备，不构成新的质量证据，也不改变[持续目标](GOAL_CONTINUATION.md)的完成标准。
