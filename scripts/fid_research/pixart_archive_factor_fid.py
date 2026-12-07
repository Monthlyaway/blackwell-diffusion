"""Measure and predict the FID of physically verified whole-layer swaps on archived PNGs."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import os

import numpy as np
from scipy.stats import t

from atomic_metadata import atomic_write_text
from pixart_archive_factor_weights import ARCHIVE, OUT, INDEX, PACKED
from pixart_archive_factor_gptq import ARMS, SWITCH
from pixart_archive_screen import BASE, feature_bank
from pixart_archive_screen_features import ROOT, digest, read, require
from search_fid_features import fid_terms
from search_gains import record

FF = 'i2_discrete_ff_out'
KV = 'i2_discrete_text_kv'
DONOR = 'i2_discrete_mixed'


def panel_inputs():
    """Bind precisely the archive used for the two previous comparisons."""
    hashes = {'protocol':'285817b06242ebfc18fe616f2e9ec0dfc09b485be44740992d6059c56b5d8d6e',
              'extraction':'6d335db80ea2aa813f39c431ef42de5cc2444c3733a735db74933bfba0b22e53',
              'selection':'df2e48ce9e70fee653717ce9b7538d14f68cb15a4a2a2954b236c1f66aa61f78',
              'validation96':'39ea0740e6b4ab4ed4c83aa03e2a4305250a30aade33ac8c36be8ca5a90b753e',
              'evaluation':'bad3b05de87a08a3b0933f5d2731101dc22094847f5a2ffdbef143c0220868fc'}
    require(all(digest(ARCHIVE/(k+'.json'))==v for k,v in hashes.items()),'Different parent archive')
    spec = read(ARCHIVE/'protocol.json')
    extracted = read(ARCHIVE/'extraction.json')
    validation = read(ARCHIVE/'validation96.json')
    observed = read(ARCHIVE/'selection.json')['measured']
    rows = spec['screen_rows']
    arm_rows = {**extracted['arms'],'reference':extracted['reference']}
    banks = {}
    for arm, entry in arm_rows.items():
        x,meta = feature_bank(ROOT/entry['feature'],entry['feature_sha256'],rows)
        require(meta['image_hashes']==entry['image_hashes'] and all(meta[k]==v for k,v in extracted['scorer'].items()),
                'Different archived image or extraction for '+arm)
        banks[arm] = x.astype(np.float64)
    dest = ARCHIVE/'validation96.npz'
    require(digest(dest)==validation['npz_sha256'],'Different 96-image feature bundle')
    with np.load(dest,allow_pickle=False) as bank:
        require(bank['ids'].tolist()==[r['id'] for r in spec['validation_rows']]
                and set(bank.files)=={'ids',*validation['sources']},'Unaligned validation features')
        held = {k:bank[k].astype(np.float64) for k in validation['sources']}
    expected = [{a:m['fid32'] for a,m in observed.items()},read(ARCHIVE/'evaluation.json')['fid96']]
    for block,check in zip((banks,held),expected,strict=True):
        require(all(abs(fid_terms(block[a],block['reference'])['fid']-s)<2e-8 for a,s in check.items()),
                'Recomputed FID differs from archived result')
    return ((rows,banks),(spec['validation_rows'],held)),hashes


def jackknife(point,dropped):
    arr = np.asarray(dropped,dtype=np.float64)
    n = len(arr)
    se = float(np.sqrt((n-1)/n*np.sum((arr-arr.mean())**2)))
    width = float(t.ppf(.975,n-1))*se
    return dict(value=float(point),delete_group=arr.tolist(),se=se,t95=[float(point-width),float(point+width)])


def groups_for(rows):
    n = len(rows)
    order = sorted(range(n),key=lambda i:(rows[i]['category'],rows[i]['id']))
    groups = np.empty(n,dtype=int)
    groups[order] = np.arange(n)%8
    require(n in (32,96) and np.bincount(groups).tolist()==[n//8]*8,'Different deletion group size')
    return groups


def distance_factor(rows, panel, arms, fn):
    """Full and joint delete-group evaluations on all observed and predicted feature banks."""
    groups = groups_for(rows)
    names = [*arms,'reference']
    values = []
    for g in [None,*range(8)]:
        banks = {a:(panel[a] if g is None else panel[a][groups!=g]) for a in names}
        values.append(fn(banks))
    return {k:jackknife(v,[d[k] for d in values[1:]]) for k,v in values[0].items()}


def response(predicted,actual,base):
    expected = predicted-base
    obs = actual-base
    den = np.linalg.norm(obs,axis=1)*np.linalg.norm(expected,axis=1)
    normalized = np.divide(np.einsum('ij,ij->i',obs,expected),den,out=np.zeros_like(den),where=den>0)
    mse = np.mean((actual-predicted)**2,axis=1)
    baseline = np.mean(obs**2,axis=1)
    return dict(per_prompt_cosine=normalized.tolist(),mean_cosine=float(normalized.mean()),
                per_prompt_mse=mse.tolist(),relative_mse_to_no_change=float(mse.sum()/baseline.sum()),
                mean_observed_feature_rms=float(np.sqrt(baseline).mean()),
                mean_predicted_feature_rms=float(np.sqrt(np.mean(expected**2,axis=1)).mean()))


def matched_trace_score(pred, target_trace):
    """Rescale the centered predicted features to an endpoint-only estimate of total feature variance."""
    require(pred['generated_trace']>0 and target_trace>0,'Covariance trace needs to be positive')
    scale = np.sqrt(target_trace/pred['generated_trace'])
    # Scaling the generated standard deviations multiplies the cross-root trace by the same factor.
    return float(pred['mean_squared_distance']+target_trace+pred['reference_trace']-2*scale*pred['cross_root_trace'])


def partial(rows,panel,base,mid,donor,part,total):
    w = part/total
    arms = (base,mid,donor)
    def predictions(x):
        real = x['reference']
        terms = [fid_terms(x[k],real) for k in arms]
        f,m,d = [v['fid'] for v in terms]
        pred_terms = fid_terms(x[base]+w*(x[donor]-x[base]),real)
        pred = pred_terms['fid']
        target = (1-w)*terms[0]['generated_trace']+w*terms[2]['generated_trace']
        calibrated = matched_trace_score(pred_terms,target)
        score = f+w*(d-f)
        return dict(base=f,partial=m,donor=d,partial_minus_base=m-f,donor_minus_partial=d-m,
                    donor_minus_base=d-f,score_prediction=score,feature_prediction=pred,
                    score_prediction_minus_observed=score-m,feature_prediction_minus_observed=pred-m,
                    feature_trace_adjusted=calibrated,trace_adjusted_minus_observed=calibrated-m)
    return dict(base=base,partial=mid,donor=donor,part=part,total=total,
                fid=distance_factor(rows,panel,arms,predictions),
                features=response(panel[base]+w*(panel[donor]-panel[base]),panel[mid],panel[base]))


def union(rows,panel,base,first,second,both,counts):
    arms = (base,first,second,both)
    def predictions(x):
        real = x['reference']
        terms = [fid_terms(x[k],real) for k in arms]
        zero,a,b,joint = [v['fid'] for v in terms]
        pred = fid_terms(x[first]+x[second]-x[base],real)
        actual = terms[-1]
        estimated_trace = terms[1]['generated_trace']+terms[2]['generated_trace']-terms[0]['generated_trace']
        calibrated = matched_trace_score(pred,estimated_trace)
        return dict(base=zero,first=a,second=b,both=joint,first_minus_base=a-zero,second_minus_base=b-zero,
                    both_minus_base=joint-zero,both_minus_first=joint-a,both_minus_second=joint-b,
                    mean_interaction=terms[3]['mean_squared_distance']-terms[2]['mean_squared_distance']
                        -terms[1]['mean_squared_distance']+terms[0]['mean_squared_distance'],
                    covariance_interaction=terms[3]['covariance_distance']-terms[2]['covariance_distance']
                        -terms[1]['covariance_distance']+terms[0]['covariance_distance'],
                    score_sum_prediction=a+b-zero,observed_minus_score_sum=joint-(a+b-zero),
                    feature_sum_prediction=pred['fid'],feature_sum_minus_observed=pred['fid']-joint,
                    feature_sum_trace_adjusted=calibrated,trace_adjusted_minus_observed=calibrated-joint,
                    estimated_trace=estimated_trace,observed_trace=actual['generated_trace'],
                    feature_sum_mean_error=pred['mean_squared_distance']-actual['mean_squared_distance'],
                    feature_sum_covariance_error=pred['covariance_distance']-actual['covariance_distance'],
                    feature_sum_generated_trace_error=pred['generated_trace']-actual['generated_trace'],
                    feature_sum_reference_alignment_error=-2*(pred['cross_root_trace']-actual['cross_root_trace']))
    return dict(base=base,first=first,second=second,both=both,layers=counts,
                fid=distance_factor(rows,panel,arms,predictions),
                features=response(panel[first]+panel[second]-panel[base],panel[both],panel[base]))


def evidence():
    index = read(INDEX)
    require(index['packed_sha256']==digest(PACKED) and index['extraction_sha256']==digest(ARCHIVE/'extraction.json'),
            'Different physical intervention or image archive')
    with np.load(PACKED,allow_pickle=False) as p:
        names,files,data = p['methods'].tolist(),p['files'].tolist(),p['physical_sha256']
    # Independent check: an intermediate lies on a Hamming-distance geodesic
    # iff its projection signatures always equal one of the two endpoints.
    distances = np.count_nonzero(data[:,None,:]!=data[None,:,:],axis=-1)
    geodesics = defaultdict(set)
    for i,j in combinations(range(len(names)),2):
        for mid in np.flatnonzero(distances[i]+distances[j]==distances[i,j]):
            if mid!=i and mid!=j:
                geodesics[(names[i],names[j])].add(names[mid])
    recorded = {(tuple(a['endpoints']),a['intermediate']) for a in index['intervals']}
    require(recorded=={(end,m) for end,mids in geodesics.items() for m in mids},'Hamming interval check failed')
    rectangles = set()
    for ends,mids in geodesics.items():
        for diag in combinations(sorted(mids),2):
            if set(ends)<=geodesics.get(diag,set()):
                rectangles.add(tuple(sorted([ends,diag])))
    require(rectangles=={tuple(sorted(map(tuple,r['diagonals']))) for r in index['rectangles']},
            'Four-corner geodesics differ from diagonal signature multisets')
    for row in index['intervals']:
        mid = data[names.index(row['intermediate'])]
        for k,end in zip(('changed_from_first','changed_from_second'),row['endpoints'],strict=True):
            require(row[k]==np.flatnonzero(mid!=data[names.index(end)]).tolist(),'Incorrect changed projections')
    return index,{arm:data[i] for i,arm in enumerate(names)},files


def measure():
    panels,hashes = panel_inputs()
    index,phys,files = evidence()
    cases = []
    for row in index['intervals']:
        endpoints = row['endpoints']
        side = endpoints.index(BASE) if BASE in endpoints else 0
        origin,donor = endpoints[side],endpoints[1-side]
        selection = [row['changed_from_first'],row['changed_from_second']]
        part = len(selection[side])
        total = sum(map(len,selection))
        arm = row['intermediate']
        stages = {str(len(rows)):partial(rows,x,origin,arm,donor,part,total) for rows,x in panels if {origin,arm,donor}<=set(x)}
        families = Counter(files[i].split('.',2)[2][:-3] for i in selection[side])
        cases.append(dict(base=origin,intermediate=arm,donor=donor,swapped_families=dict(families),panels=stages))
    unions = []
    for rectangle in index['rectangles']:
        diag = rectangle['diagonals']
        # Interactions are sign-invariant up to factorial corner naming; favor SVD as origin when present.
        endpoints = next((s for s in diag if BASE in s),diag[0])
        sides = next(s for s in diag if s!=endpoints)
        base,both = (BASE,next(a for a in endpoints if a!=BASE)) if BASE in endpoints else endpoints
        first,second = sides
        counts = dict(first=int(np.sum(phys[base]!=phys[first])),second=int(np.sum(phys[base]!=phys[second])),remainder=0)
        unions.append({str(len(rows)):union(rows,x,base,first,second,both,counts)
                       for rows,x in panels if {base,first,second,both}<=set(x)})
    masks = [phys[BASE]!=phys[a] for a in (FF,KV,DONOR)]
    f,k,d = masks
    require(not np.any(f&k) and np.all(~(f|k)|d) and np.all(phys[FF][f]==phys[DONOR][f])
            and np.all(phys[KV][k]==phys[DONOR][k]),'FF and KV partials must be disjoint subsets of the donor')
    counts = dict(first=int(f.sum()),second=int(k.sum()),remainder=int((d&~(f|k)).sum()))
    donor_probe = {str(len(rows)):union(rows,x,BASE,FF,KV,DONOR,counts) for rows,x in panels if {BASE,FF,KV,DONOR}<=set(x)}
    switch = read(SWITCH)
    require(switch['archive_sha256']==hashes['extraction'] and switch['factor_order']==list(ARMS) and all(
            switch['projections'][file][key][mode]==phys[a][i].decode()
            for i,file in enumerate(files) for a,key,mode in zip(ARMS,('rank0','rank0','rank32','rank32'),
                ('no_gptq','with_gptq','no_gptq','with_gptq'),strict=True)), 'GPTQ packed hashes differ from archive scan')
    (rows32,x32),(rows96,x96) = panels
    no0,yes0,no32,yes32 = ARMS
    op = union(rows32,x32,no0,no32,yes0,yes32,counts=None)
    displacement = response(x32[yes0]-x32[no0],x32[yes32]-x32[no32],np.zeros_like(x32[yes0]))
    def later(x):
        a,b = [fid_terms(x[name],x['reference'])['fid'] for name in (no32,yes32)]
        return dict(no_gptq=a,gptq=b,delta=b-a)
    tail = distance_factor(rows96,x96,(no32,yes32),later)
    result = dict(inputs=hashes,weight_audit_sha256=digest(INDEX),driver_sha256=digest(Path(__file__)),
                  search_scope='All 42 archived quantized deployments at 280 corresponding projections.',
                  rectangles=unions,partials=cases,discrete_donor_from_ff_kv=donor_probe,
                  gptq=dict(physical_sha256=digest(SWITCH),search32=op,across_background_code_effects=displacement,
                            rank32_remaining96=tail),
                  uncertainty='Same category+ID sorted, round-robin eight deletion groups within each panel. '
                              'Approximate paired t(7) intervals describe fixed-seed row sensitivity. Historical, unadjusted for multiplicity.',
                  interpretation='The unit-count interpolation gives each physically changed projection equal weight. Predicted '
                                 'Inception features are arithmetic combinations of measured embeddings and have no corresponding PNG. '
                                 'Missing-other-layer residuals confound those contributions with interactions between all changes.')
    record(OUT/'fid.json',result,immutable=True)
    return result


def interval(stat):
    return f"{stat['value']:+.3f} [{stat['t95'][0]:+.3f}, {stat['t95'][1]:+.3f}]"


def publish(result):
    index = read(INDEX)
    cases = [r for r in result['partials'] if r['base']==BASE]
    probe = result['discrete_donor_from_ff_kv']['32']
    x,n = probe['fid'],probe['layers']
    rows = [
        '# PixArt-Σ 逐层替换与实测图像 FID','',
        f"在 CPU 上逐层调用原生 Nunchaku 权重打包器，核对全部 {index['method_count']} 套历史量化配置，"
        f"每套含 {index['layer_count']} 个投影。检查了相应位置的权重、尺度、低秩参数、平滑参数与实际激活量化策略。"
        f"穷举得到 {index['interval_count']} 组严格的局部替换关系。每组含两个端点与一个中间模型，中间模型每个完整投影"
        f"均与其中一个端点物理相同。把两组互不重叠投影做全因子比较时，有完整四个权重的组合数为 {index['rectangle_count']}。"
        f"另用投影差异的 Hamming 距离独立复算了全部三元组及四元组。全部权重沿用同一个 PixArt 基础模型的偏置。",'',
        f"下表给出以 SVD32 为端点的全部 {len(cases)} 组关系。“全部改动”指另一个端点相对 SVD32 的实际投影差异。"
        "32 条与另外 96 条提示词均分别使用对应的 MJHQ 参考图，空白表示历史归档缺少所需的 96 张图。",'',
        '| 局部配置 | 全部改动配置 | 局部 / 全部实际改动层数 | 局部 FID32 − SVD32 与近似 95% 区间 | 全部 FID32 − 局部 FID32 | 另 96 张的局部 / 全部 ΔFID（相对 SVD32） |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in sorted(cases,key=lambda r:(r['donor'],r['intermediate'])):
        s = row['panels']['32']
        q = s['fid']
        v = row['panels'].get('96')
        tail = f"{v['fid']['partial_minus_base']['value']:+.3f} / {v['fid']['donor_minus_base']['value']:+.3f}" if v else '—'
        rows.append(f"| `{s['partial']}` | `{s['donor']}` | {s['part']} / {s['total']} | {interval(q['partial_minus_base'])} | {q['donor_minus_partial']['value']:+.3f} | {tail} |")
    if result['rectangles']:
        rows += ['', '## 完整四角的 FID 交互作用','',
                 '设 0 为基线、A 与 B 为两个独立投影组、AB 为同时替换。末列为实测 FID(AB) − FID(A) − FID(B) + FID(0)。','',
                 '| 面板 | 0 | A | B | AB | 配对 ΔΔFID 与近似 95% 区间 |','| --- | --- | --- | --- | --- | ---: |']
        for pair in result['rectangles']:
            for size,r in pair.items():
                rows.append(f"| {size} | `{r['base']}` | `{r['first']}` | `{r['second']}` | `{r['both']}` | "
                            f"{interval(r['fid']['observed_minus_score_sum'])} |")
    gptq = result['gptq']
    numbers = read(SWITCH)['changed']
    t32 = gptq['search32']['fid']
    op96 = gptq['rank32_remaining96']['delta']
    rows += ['', '## GPTQ 与量化基础配置的双因素比较','',
             '另有四个角点完整的算法比较。第一个因素将无平滑、无低秩改为 full39 平滑与迭代 SVD32 的组合。第二个因素切换 '
             'GPTQ 残差舍入。核对 4 × 280 个投影的校准配置及原始采样位置。在每个基础配置内部，切换 GPTQ 时的物理差异均限于 '
             'E2M1 打包权重。两个基础配置重新估算各自的 GPTQ 码字。平滑与低秩共同切换，其单独贡献在这四个点上不可辨识。','',
             '| 基础配置 | 直接舍入 FID32 | GPTQ FID32 | GPTQ − 直接舍入与近似 95% 区间 | 留出激活局部 MSE 变化 | MSE 改善投影数 | 残差码变化比例 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,label,ca,cb,diff in (('rank0','无平滑、无低秩','base','second','second_minus_base'),
                                  ('rank32','平滑 + SVD32','first','both','both_minus_first')):
        c = numbers[key]
        rel_mse = (c['gptq_squared_error_sum']/c['no_gptq_squared_error_sum']-1)*100
        change = 100*c['changed_checkpoint_codes']/c['total_codes']
        rows.append(f"| {label} | {t32[ca]['value']:.4f} | {t32[cb]['value']:.4f} | {interval(t32[diff])} | "
                    f"{rel_mse:+.2f}% | {c['gptq_local_mse_improves']} / {c['layers']} | {change:.2f}% |")
    rows += ['',f"两个基础配置上的 GPTQ 效应之差（平滑 + SVD32 减无平滑、无低秩）为 "
             f"**{interval(t32['observed_minus_score_sum'])}**，其中均值项 {t32['mean_interaction']['value']:+.3f}，"
             f"协方差项 {t32['covariance_interaction']['value']:+.3f}。在相同提示词上，两个基础配置中 GPTQ 导致的 Inception "
             f"位移平均余弦为 {gptq['across_background_code_effects']['mean_cosine']:.3f}。另外 96 张上只可比较平滑 + SVD32 "
             f"基础配置，配对 ΔFID96 为 {interval(op96)}。局部 MSE 按实际输出标量数加权，残差码比例排除了正负零互换。"]
    rows += ['', '## 离散量化的两个局部改动能否预测全网 FID','',
             f"两个局部模型分别将 SVD32 的 {n['first']} 个 FF 输出投影、{n['second']} 个文本 K/V 投影替换为全网离散量化权重。"
             f"全网部署还改动了另外 {n['remainder']} 个投影。相同 32 条提示词上，SVD32、仅 FF、仅 K/V 和全网离散模型的实测 FID "
             f"依次为 **{x['base']['value']:.4f}、{x['first']['value']:.4f}、{x['second']['value']:.4f}、{x['both']['value']:.4f}**。"
             f"将两个局部 FID 相对 SVD32 的变化相加，预测全网 FID 为 {x['score_sum_prediction']['value']:.4f}。"
             f"全网实测值减去该预测的残差为 **{interval(x['observed_minus_score_sum'])}**。"
             f"该残差同时包含其他 {n['remainder']} 个投影的影响及所有改动的交互作用。",'',
             f"在每条提示词上，将两个局部模型相对 SVD32 的 Inception 特征位移相加，用合成特征预测的 FID32 为 "
             f"**{x['feature_sum_prediction']['value']:.4f}**。预测减实测为 {interval(x['feature_sum_minus_observed'])}，其中均值项 "
             f"{x['feature_sum_mean_error']['value']:+.3f}、协方差项 {x['feature_sum_covariance_error']['value']:+.3f}。"
             f"生成特征的协方差迹贡献 {x['feature_sum_generated_trace_error']['value']:+.3f}，与参考分布的交叉平方根项贡献 "
             f"{x['feature_sum_reference_alignment_error']['value']:+.3f}。逐提示词的合成位移与实测全网位移平均余弦为 "
             f"{probe['features']['mean_cosine']:.3f}。用合成特征预测真实全网特征，均方误差为直接用 SVD32 特征的 "
             f"{probe['features']['relative_mse_to_no_change']:.3f} 倍。上述合成特征均没有对应的实际生成图。",'',
             f"进一步用两种局部配置与 SVD32 的实测协方差迹，以“仅 FF 加仅 K/V 减 SVD32”估计全网迹为 "
             f"{x['estimated_trace']['value']:.3f}，全网实测为 {x['observed_trace']['value']:.3f}。"
             f"按这一估计迹等比缩放居中后的合成特征，仍预测 FID32 为 {x['feature_sum_trace_adjusted']['value']:.3f}，"
             f"与实测相差 {interval(x['trace_adjusted_minus_observed'])}。修正总方差后仍有方向及均值误差。此项诊断在观察到特征相加误差后提出。",'',
             '## 用完整端点预测已测的局部配置','',
             '在以 SVD32 为端点的三元组中，仅用 SVD32 和另一端点的图像，以及局部实际改变的投影比例，预测局部配置的 FID。'
             '分数插值在线性空间加权端点 FID，特征插值对同一提示词的两个端点向量加权后再计算 FID。'
             '迹校正沿相同方向缩放居中后的插值特征，使其协方差迹等于端点迹的加权均值。三种方法各投影等权。'
             '空更新预测直接沿用 SVD32 的 FID。下表误差按三元组计算，部分三元组共享同一个部署和同一批图。','',
             '| 面板 | 可比三元组数 | 空更新 | 分数插值 | 特征插值 | 迹校正特征插值 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for size in ('32','96'):
        observed = [r['panels'][size]['fid'] for r in cases if size in r['panels']]
        if observed:
            keys = ('partial_minus_base','score_prediction_minus_observed','feature_prediction_minus_observed','trace_adjusted_minus_observed')
            mae = [np.mean([abs(v[k]['value']) for v in observed]) for k in keys]
            rows.append(f"| FID{size} 平均绝对误差 | {len(observed)} | "+" | ".join(f"{v:.3f}" for v in mae)+" |")
    rows += ['', '四个部署的角点条件限定在互不重叠且严格取自两个端点的完整投影组。单层内部参数的干预需要另行匹配。'
             '历史 ImageReward 晋级决定了哪些配置有 96 张图。配对区间使用同一面板按类别和样本 ID 排序后轮流分配的八个等长删除组，'
             '描述固定种子下的提示词抽样敏感性，区间未经多重比较校正。每臂仅有一次普通部署出图，'
             '单图的差异可能同时受权重与原生归约波动影响。相同 N 内的部署比较共用参考图。','',
             '[GPTQ 逐层打包及误差](gptq_weights.json) · [全部物理替换关系](interventions.json) · [逐层打包指纹](physical_layers.npz) · [FID、预测误差与每条提示词位移](fid.json)','',
             '在仓库根目录执行以下命令可从本地权重重新打包。已有物理指纹和图像特征均随仓库分发，单独复算 FID 可执行环境设置与最后一条命令。','',
             '```bash',"export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2",
             '.venv/bin/python scripts/fid_research/pixart_archive_factor_weights.py',
             '.venv/bin/python scripts/fid_research/pixart_archive_factor_gptq.py',
             '.venv/bin/python scripts/fid_research/pixart_archive_factor_fid.py','```','']
    atomic_write_text(OUT/'report.md','\n'.join(rows))


if __name__=='__main__':
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only procedure')
    publish(measure())
