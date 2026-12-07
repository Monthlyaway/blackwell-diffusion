"""Render the frozen SANA terminal blend results as a compact research note."""
from atomic_metadata import atomic_write_text
from sana_terminal_blend_register import OUT, read, require, sha


def report():
    plan = read(OUT/'design.json')['design']
    local,fit,test = (read(OUT/p) for p in ('local_fit.json','fit.json','result.json'))
    require(sha(OUT/'design.json') == local['design'] == fit['design'] == test['design'] and
            fit['local_fit'] == sha(OUT/'local_fit.json') and test['fit'] == sha(OUT/'fit.json') and
            test['heldout_ids'] == plan['heldout'] and fit['fit_ids'] == plan['fit'], 'Changed study linkage')
    first,repeat = [test['image'][run] for run in ('native','native_repeat')]
    rows = [('原始', 'stock', 'stock'),('图像 FD 选择', 'image_fd', fit['selection']),('局部教师 MSE 拟合', 'local_mse', 'local_mse')]
    a = fit['image_coefficient']
    lines = ['# SANA 终步速度混合的图像 Fréchet 实验','',
        f"固定前 19 次求解器更新，在第 20 次将引导速度改为 `v20 + a × (v19 − v20)`。在 8 个拟合提示上，以实际解码图像的 Fréchet 距离选得 **a = {a:g}**。在另外 8 个提示上，所选系数相对原始后缀的图像 FD 差值为 **{first['minus_stock']['image_fd']:+.6f}**，使用同一前缀上再次采得的原生速度为 **{repeat['minus_stock']['image_fd']:+.6f}**。每次评分都将 8 张 QDiff 提示的后缀图与固定的 400 张 MJHQ 原生锚点图合并，对 2,500 张独立的 MJHQ 训练参考图计算普通样本高斯 Fréchet 距离。[逐项实测与来源](result.json)",'',
        '| 系数来源 | a | 拟合 8，首轮 FD | 留出 8，首轮 FD | 留出 8，重复 FD | 首轮相对原始 | 重复相对原始 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for title,k,q in rows:
        lines.append(f"| {title} | {test['coefficients'][k]:.6f} | {fit['fit']['fd'][q]:.6f} | {first['fd'][k]:.6f} | {repeat['fd'][k]:.6f} | {first['minus_stock'][k]:+.6f} | {repeat['minus_stock'][k]:+.6f} |")
    grid = ', '.join(f"{v:g} → {fit['fit']['fd'][k]:.6f}" for k,v in fit['grid'].items())
    lines.extend(['',f'拟合网格中的系数及其混合提示锚点图像 FD 依次为 {grid}。同分时按冻结的网格顺序选择，第一项为原始系数 0。连续回归系数单独评估。[冻结选择及拟合图像收据](fit.json)','',
                  '## 速度误差和重复推理波动','',
                  '| 冻结的系数 | a | 拟合教师 MSE | 留出教师 MSE | 拟合两次原生差异的半均方 | 留出两次原生差异的半均方 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for title,q,trained in [('原始','stock','stock'),('图像 FD','image_fd','image_fd'),('教师 MSE','local_mse','mse'),('两次重复差异','repeat','repeat')]:
        l,r = fit['fit_local']['scores'][trained],test['local']['scores'][q]
        lines.append(f"| {title} | {r['weight']:.6f} | {l['teacher_mse']:.6f} | {r['teacher_mse']:.6f} | {l['repeat_half_mse']:.6f} | {r['repeat_half_mse']:.6f} |")
    m = test['local']['mechanism']
    per = test['per_prompt']
    n_teacher = sum(x['scores']['local_mse']['teacher_mse'] < x['scores']['stock']['teacher_mse'] for x in per.values())
    n_noise = sum(x['scores']['repeat']['repeat_half_mse'] < x['scores']['stock']['repeat_half_mse'] for x in per.values())
    lines.extend(['',f"对每个原生实现记 `e = v20 − T20`、`d = v19 − v20`。两个实现和 8 个拟合提示等权，教师 MSE 的最小二乘系数是 `−E[e·d]/E[d·d]`。对两次实现的差分做同样的回归得到最小重复差异系数。两个无约束估计分别为 {local['unconstrained']['mse']:.6f}、{local['unconstrained']['repeat']:.6f}，部署系数限定在 [−0.5, 1]。留出提示中，局部回归在 {n_teacher}/8 个上降低教师 MSE，最小重复差异系数在 {n_noise}/8 个上降低两次前向的半均方差。[拟合统计量](local_fit.json)",'',
        f"教师 T20 使用与原生第 20 步相同的输入。第 19 步的 v19 来自更早的状态与时刻，它与 T20 的留出 MSE 为 {m['previous_native_to_terminal_teacher_mse']:.6f}。在第 19 步自身状态上相对 T19 的 MSE 为 {m['previous_same_state_teacher_mse']:.6f}。教师两步自身的速度变化均方为 {m['teacher_trend_mse']:.6f}。两次独立记录的原生前向在同一状态配对，相邻两步的重复差异半内积为 {m['terminal_previous_repeat_half_dot']:.6f}。这一比较同时含数值实现的重复波动、状态演化与原生和教师之间的差异。",'',
        '## 输入和解码路径','',
        '每个 QDiff 提示在 5090 上真实记录过两次原生前向和一次 BF16 教师前向。程序从原始 CPU 噪声种子重建原始 19 次更新，逐步核对 BF16 输入。第 20 步在同一 FP32 状态上复制生产 DPM 调度器，每一对 v19 与 v20 取自同一轮记录。中点阻尼研究保留了原始终步，本实验固定前缀并替换终步引导速度。', '',
        '后缀共用 CPU 上的 BF16 DC-AE、1024×1024 无损 RGB 转换和 clean-Inception 提取器。原始控制逐图核对了末步速度、终态、归档 PNG 的哈希，并从 PNG 重新提取特征，要求每个浮点数与原特征完全相同。图像 FD 由当前特征重新计算。锚点沿用同权重 CUDA 提取的特征，参考图和 QDiff 后缀在 CPU 上提取。[冻结协议](design.json) · [实现校验和](implementation.json)', '',
        '16 个 QDiff 提示在早期机制实验中已使用。每个留出分数仅替换 408 张生成图中的 8 张，训练与留出共用锚点和参考库。结果衡量混合提示下末步替换对图像分布的影响。常规 MJHQ 完整生成的 FID、5090 推理延迟以及该效应能否归因于量化，均需独立部署实验。', '',
        '从仓库根目录复现。`run` 顺序冻结协议、拟合两种目标并执行留出评估。`verify` 重新核验 PNG、提取图像特征、拟合并评分。', '',
        '```bash',"export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3",'export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor',
        '.venv/bin/python scripts/fid_research/sana_terminal_blend.py run', '.venv/bin/python scripts/fid_research/sana_terminal_blend.py verify',
        '.venv/bin/python -m unittest test_sana_terminal_blend_local test_sana_terminal_blend_render',
        '.venv/bin/python scripts/fid_research/report_sana_terminal_blend.py','```',''])
    i = lines.index('## 速度误差和重复推理波动')
    changes = {r:{a:x['terms'][a]['covariance_distance']-x['terms']['stock']['covariance_distance'] for a in ('image_fd','local_mse')}
               for r,x in test['image'].items()}
    lines[i:i] = [f"图像目标所选系数在两次留出实现上的协方差项分别变化 {changes['native']['image_fd']:+.6f}、{changes['native_repeat']['image_fd']:+.6f}。局部回归系数的同一项分别变化 {changes['native']['local_mse']:+.6f}、{changes['native_repeat']['local_mse']:+.6f}。",'']
    paired = read(OUT/'feature_pairing.json')
    require(paired['source'] == sha(OUT/'result.json'), 'Changed paired-feature endpoint')
    point = lines.index('## 输入和解码路径')
    features = ['## 同一提示的终图特征','',
                '对同一前缀另有一个 BF16 教师末步的解码图。重新抽取配对 PNG 的 2048 维 Inception 向量，计算 8 个提示的平均平方欧氏距离。这个附加读数在训练网格结束后、留出汇总完成前登记。[次要读数登记](feature_pairing_design.json) · [逐图特征距离](feature_pairing.json)','',
                '| 系数来源 | 首轮对教师 | 重复对教师 | 两次原生特征差异的半平方距离 |','|---|---:|---:|---:|']
    for title,k,_ in rows:
        d = paired['mean'][k]
        features.append(f"| {title} | {d['native_teacher_sq_l2']:.6f} | {d['native_repeat_teacher_sq_l2']:.6f} | {d['draw_half_sq_l2']:.6f} |")
    lines[point:point] = features+['']
    if a < 0 < test['coefficients']['local_mse']:
        point = lines.index('## 速度误差和重复推理波动')
        lines[point:point] = [f"图像目标选择将末步速度沿着从 v19 到 v20 的方向再外推 {abs(a):g} 倍。局部回归则将末步速度向 v19 拉近 {test['coefficients']['local_mse']:.4f} 倍。",'']
    proof = read(OUT/'feature_verification.json')
    require(proof['source'] == sha(OUT/'result.json') and proof['feature_archive'] == sha(OUT/'features.npz'), 'Changed archived features')
    point = lines.index('## 输入和解码路径')
    lines[point:point] = [f"独立核验从每张 PNG 重新提取了浮点特征，使用 QR 压缩参考矩阵并计算 SVD 重算所有训练与留出的图像 FD。最大绝对差为 {proof['max_abs_fd_difference']:.2e}。[可复用特征矩阵](features.npz) · [核验收据](feature_verification.json)",'']
    command = '.venv/bin/python scripts/fid_research/report_sana_terminal_blend.py'
    lines.insert(lines.index(command),'.venv/bin/python scripts/fid_research/verify_sana_terminal_blend_features.py')
    lines.insert(lines.index(command),'.venv/bin/python scripts/fid_research/sana_terminal_blend_pairing.py score')
    atomic_write_text(OUT/'README.md','\n'.join(lines))


if __name__ == '__main__':
    report()
