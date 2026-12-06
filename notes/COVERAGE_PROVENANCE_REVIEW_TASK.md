你是主代理派出的独立 CPU 审阅子代理。主代理刚完成 `scripts/audit_calibration_coverage.py`、`results/calibration_coverage_provenance.json`、`notes/CALIBRATION_COVERAGE_FOLLOWUP.md`（commit f37d76f），希望将它用于下一轮校准分布/目标的公平控制。请独立核查这些结论是否由既有记录和代码支持。

范围：静态阅读 `src/blackwell_quant/runtime.py` 的 ActivationCapture、`scripts/calibrate_layers.py` 的 prepare_data、`scripts/refine_residual_codes.py` 的 mixed_views；允许用已安装 `.venv/bin/python`、torch CPU mmap/weights_only 只读取三个代表层的 metadata/形状/保存index。可读现有 manifest/provenance。不得使用 CUDA、加载整模型、运行新校准/损失/生成/评分、下载或安装依赖、改动runtime/scorer/冻结配置、控制任何GPU服务。当前唯一GPU服务 nvfp4-frozen-campaign-20261206.service 必须继续。不要创建用户chat、更新goal或提交Git。

重点核对：
1. 根据保存runtime哈希、恒定输入shape、call数量和生成顺序重建prompt/step/branch/token位置是否成立，哪些只是有条件推导。step index不等于scheduler timestep，branch slot不等于已核验CFG语义。
2. 帧内原index与I2 concatenated source index映射；PixArt Q 2048行/4组合→4096行/160组合/4093位置，text K mixed 2079位置/2017重复，SANA Q四组合的数值是否一致。尽量用独立算式/小型读取核对，而不是只运行原脚本声称通过。不要读取大型activation内容或评估数值loss。
3. CPU重建torch.linspace位置是否会受GPU生成时浮点舍入影响；如有潜在边界，确认当前shape是否跨整数边界，再限定结论。
4. 解释是否正确：同源位置与独立样本不同；局部覆盖差别不证明质量因果；固定smoothing/低秩时SVD是固定锚点，GPTQ/I2需同覆盖/预算控制。是否遗漏其他足以改变后续建议的条件。

只写 `notes/COVERAGE_PROVENANCE_REVIEW.md` 与 `results/calibration_coverage_independent_review.json`。有问题给具体文件/行号、证据及修正建议；无问题明确范围和检查到的实际数值。不要改被审阅文件；主代理会处理修正与归档。不要重复整个论文地图。最终输出简短摘要，CLI最后消息另存，避免覆盖主报告。默认自身模型设置，不再派出子代理。
