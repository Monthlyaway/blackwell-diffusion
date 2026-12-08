"""Publish absolute common-panel SANA FIDs and separate the rebuilt bias and backend contrasts."""
import argparse
import csv
from io import StringIO
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t

from atomic_metadata import atomic_write_text
from sana_repeated_fid_register import ROOT, read, sha
from verify_deployment_table import verify

SANA = ROOT/'results/sana'
RELEASE = SANA/'public_bias_final5000_v1'
REBUILT = SANA/'exact_bias_final5000_v1'
MANIFEST = ROOT/'results/fid_protocol/final5000.json'
ARMS = ('released', 'zero', 'half')
NAMES = {'released':'原发行版', 'zero':'重编译内核，零偏置', 'half':'重编译内核，半幅偏置'}


def require(value, message):
    if not value:
        raise ValueError(message)


def rel(path):
    return str(path.relative_to(ROOT))


def measured(directory):
    end = read(directory/'completion.json')
    marker = (directory/'verified.sha256').read_text().split()
    require(marker == [sha(directory/'completion.json'), rel(directory/'completion.json')]
            and end['status']=='measured' and end['n']==5000
            and end['confirmation_sha256']==sha(directory/'confirmation.json')
            and end['latency_sha256']==sha(directory/'latency.json'), 'Unbound final measurement')
    return end, read(directory/'confirmation.json')


def release_source():
    end, score = measured(RELEASE)
    with (RELEASE/'deployment_sources.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==1, 'Expected the separately timed release control')
    row = rows[0]
    require(row['method']=='stock' and row['score_sha256']==end['confirmation_sha256']
            and row['generated_sha256']==score['feature_sha256']['stock']
            and row['reference_sha256']==score['feature_sha256']['reference']
            and row['manifest_sha256']==sha(MANIFEST), 'Different release source or population')
    verify(row)
    return row


def checked_contrasts(stats):
    contrasts = {}
    for a,b in [('half','zero'), ('half','released'), ('zero','released')]:
        contrast = stats['contrasts'][a+'_minus_'+b]
        delta = stats['scores'][a]['fid'] - stats['scores'][b]['fid']
        drops = [s[a]['fid']-s[b]['fid'] for s in stats['deleted_scores']]
        require(len(drops)==10, 'Expected ten paired stratified deletions')
        se = float(3*np.std(drops))
        width = t.ppf(.975,9)*se
        interval = [delta-width,delta+width]
        require(math.isclose(delta,contrast['delta'],rel_tol=0,abs_tol=1e-8)
                and np.allclose(drops,contrast['deleted'],rtol=0,atol=1e-8)
                and np.allclose(interval,contrast['approximate_t95'],rtol=0,atol=1e-8),
                'Paired contrast differs from its deleted-group scores')
        contrasts[(a,b)] = (delta,*interval)
    return contrasts


def publish():
    donor = release_source()
    end, score = measured(REBUILT)
    plan, clock = read(REBUILT/'protocol.json'), read(REBUILT/'latency.json')
    require(plan['n']==score['n']==5000 and plan['arms']==['zero','half']
            and plan['new_images']==score['new_images']==10000 and plan['reused_images']==5000
            and score['external']['stock_completion_sha256']==end['stock_completion_sha256']==sha(RELEASE/'completion.json')
            and score['external']['feature_sha256']['stock']==donor['generated_sha256']
            and score['external']['latency_sha256']==donor['timing_sha256']
            and score['physical']==plan['physical'] and score['groups_sha256']==plan['group_assignments_sha256']
            and score['manifest_sha256']==plan['manifest_sha256']==donor['manifest_sha256']
            and score['rebuilt_timing']['sha256']==end['latency_sha256']
            and clock['warmup']==3 and clock['timed']==10, 'Different final panel, model arms or clocks')
    stats = score['statistics']
    contrasts = checked_contrasts(stats)
    rows, table = [], []
    for arm in ARMS:
        row = dict(donor, protocol='sana_exact_bias5000', method=arm, score_source=rel(REBUILT/'confirmation.json'),
                   score_sha256=end['confirmation_sha256'], fid_key='statistics/scores/'+arm+'/fid', fid=stats['scores'][arm]['fid'])
        if arm!='released':
            seconds = [s['seconds'] for s in clock['samples'][arm]]
            require(len(seconds)==10 and median(seconds)==score['rebuilt_timing']['seconds'][arm], 'Different rebuilt clock')
            hashes = score['ordinary']['feature_sha256']
            folder = REBUILT/'ordinary/features'
            row.update(generated=rel(folder/(arm+'.npz')), generated_sha256=hashes[arm],
                       reference=rel(folder/'reference.npz'), reference_sha256=hashes['reference'],
                       timing_source=rel(REBUILT/'latency.json'), timing_sha256=end['latency_sha256'], samples_key='samples/'+arm,
                       seconds=median(seconds), min_seconds=min(seconds), max_seconds=max(seconds), calls=len(seconds))
        fid,latency = verify(row)
        rows.append(row)
        table.append(f"| {NAMES[arm]} | {fid:.4f} | {latency:.4f} | {float(row['min_seconds']):.4f}–{float(row['max_seconds']):.4f} |")
    output = StringIO(newline='')
    writer = csv.DictWriter(output,fieldnames=list(donor),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(REBUILT/'deployment_sources.csv',output.getvalue())
    half_time = score['rebuilt_timing']['seconds']['half']
    zero_time = score['rebuilt_timing']['seconds']['zero']
    lines = ['# SANA-1.6B 融合偏置的统一 FID5000', '',
             '在独立的 80 条搜索提示上，生成图像 FID 从零偏置、半幅和全幅三个配置中选出半幅。独立开发集上半幅减零偏置的 FID400 差为 −0.6217。随后冻结两套重编译权重，在共同 MJHQ5000 上各普通生成 5,000 张图。另复用第三方发布的原生 NVFP4 检查点生成的同一批 5,000 张图。[预先登记的协议](protocol.json) · [偏置选择](../exact_bias_fid_v1/selection.json) · [原发行版终评](../public_bias_final5000_v1/README.md)', '',
             '| 物理部署 | FID5000 ↓ | 中位秒/图 | 十次计时范围（秒） |','| --- | ---: | ---: | ---: |',*table,'',
             '三个配置均使用单张 RTX 5090、1024×1024、20 步、CFG 4.5、batch 1。160 个逻辑投影使用原生 NVFP4，40 个文本 K/V 投影使用 BF16。延迟包含缓存文本条件下的去噪、DC-AE 解码及 PIL 转换。重编译的两臂同场交错计时，原发行版来自独立计时会话，每臂预热三次、同步测量十次。[原始计时](latency.json) · [权重覆盖率](../public_nvfp4_baseline_v1/weights.md)', '',
             f'半幅偏置的单图中位延迟是同场零偏置的 **{half_time/zero_time:.4f} 倍**，中位数之差为 **{1000*(half_time-zero_time):+.2f} 毫秒/图**。', '',
             '| 配对比较 | ΔFID5000 | 分层删组近似 95% 区间 |','| --- | ---: | ---: |']
    for (a,b),(delta,lo,hi) in contrasts.items():
        lines.append(f'| {NAMES[a]} 减 {NAMES[b]} | {delta:+.4f} | [{lo:+.4f}, {hi:+.4f}] |')
    lines += ['', '半幅减零偏置衡量同一重编译后端的偏置贡献。零偏置减原发行版衡量更换后端后的变化。每个删组包含十类各 50 条提示，三个配置与参考图按相同行删除。区间反映这批提示词与种子上的取样敏感性。每条提示在每个配置中使用一次普通生成，原生内核重复前向的额外波动需用另一轮生成估计。绝对 FID 使用 2,048 维 clean Inception 特征，并用独立的 QR/SVD 实现复算。[完整分解、删组结果与来源](confirmation.json) · [部署数据源表](deployment_sources.csv) · [FID–Latency 主图](../../reports/direct_fid/fid_latency_main.png)', '',
              '从仓库根目录可用 CPU 核对全部三行和十次原始计时。', '',
              '```bash', 'OPENBLAS_NUM_THREADS=3 .venv/bin/python scripts/fid_research/verify_deployment_table.py --index results/sana/exact_bias_final5000_v1/deployment_sources.csv', '```','']
    atomic_write_text(REBUILT/'README.md','\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-release',action='store_true')
    if parser.parse_args().check_release:
        row = release_source()
        print(row['fid'], row['seconds'])
    else:
        publish()
