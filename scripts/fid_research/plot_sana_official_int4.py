"""Read the sealed SANA W4A4 INT4/public NVFP4 development comparison."""
from collections import Counter

import numpy as np

from compare_flux_supervisors import read_feature
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_public import verified
from sana_depth_confirm import verify_numbers
from sana_null_value_repeat import confidence
import sana_official_int4_fid as producer

PANEL = 'sana_official_int4_400'
TITLE = 'SANA · official SVDQuant INT4 and public NVFP4'
PROTOCOL_SHA = 'a6f8630f36d9fe323f9351f845a57d43896a10a08a4370e00e99a34c7a7fe318'
INT4, PUBLIC, HALF = producer.ARMS
LABELS = {INT4:'Official SVDQuant INT4', PUBLIC:'Public Nunchaku NVFP4', HALF:'Exact-half NVFP4'}
require = producer.require


def check_audit(plot, root, plan):
    path = root/'audit.json'
    require(plot.digest(path)==plan['audit_sha256'], 'Different wheel and checkpoint audit')
    audit = plot.read(path)
    wheel, weights = audit['wheel'], audit['weights']
    cubin = wheel['sm120a']
    specimens = cubin['samples']
    require(wheel['extension_sha256']==producer.audit.EXTENSION_SHA and wheel['package_version']==producer.audit.WHEEL
            and cubin['name'].endswith('sm_120a.cubin') and {s['litela'] for s in specimens}=={True,False}
            and all(s['mma'].get('IMMA.16832.S8.S8',0)>0 and s['exit_count']>0 for s in specimens),
            'Missing SM120a S8 IMMA disassembly for ordinary and LiteLA INT4 GEMMs')
    require((weights['repo'],weights['revision'])==(plan['repo'],plan['revision'])==(producer.release.REPO,producer.release.REV)
            and weights['files'][producer.release.WEIGHT]['sha256']==plan['physical'][INT4]==producer.release.FILES[producer.release.WEIGHT][1]
            and (weights['active_quantized_logical'],weights['bf16_text_kv'],weights['blocks'],weights['low_rank'])==(160,40,20,32),
            'Different official INT4 checkpoint or projection coverage')
    return wheel['extension_sha256']


def donor(plot, plan, arm):
    is_public = arm==PUBLIC
    folder = producer.stock.OUT if is_public else producer.EXACT
    stage = folder/('ordinary' if is_public else 'confirm400')
    stamp = 'verified.sha256' if is_public else 'completion.verified.sha256'
    require(producer.verified_completion(folder,stamp)==plan['donor_completion_sha256'][arm], 'Changed donor completion')
    previous = plot.read(folder/'confirmation.json')
    arm_name = arm if is_public else 'half'
    run = plan['donor_run'][arm]
    require(plot.digest((folder if is_public else stage)/'execution.json')==previous['ordinary']['run']==run
            and previous['ordinary']['feature_sha256']==plan['donor_features'][arm]
            and previous['physical'][arm_name]==plan['physical'][arm], 'Different donor features, run or checkpoint')
    return stage, arm_name, previous


def feature_pair(plot, plan, rows, folder, name, run, ordinary):
    require(ordinary['run']==run and ordinary['n']==len(rows), 'Wrong development image realization')
    result = []
    for role in (name,'reference'):
        path = folder/'features'/(role+'.npz')
        sha = ordinary['feature_sha256'][role]
        features, meta = read_feature(path,rows,sha,dict(plan['scorer'],run=run,source=role,
                                       ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
        require(features.dtype==np.float32 and len(meta['image_hashes'])==len(rows), 'Wrong CleanFID feature cache')
        if role=='reference':
            require(producer.study.objhash(meta['image_hashes'])==plan['binding']['references_sha256'], 'Different real MJHQ JPEGs')
        result.append((sha,features))
    return result


def collect(plot, metrics, rows, paired, pending):
    root = producer.OUT
    if not verified(plot,root):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(root/'verified.sha256')]))
        return None
    protocol_path = root/'protocol.json'
    run = plot.digest(protocol_path)
    require(run==PROTOCOL_SHA, 'Changed registered official INT4 comparison')
    plan = plot.read(protocol_path)
    clock, score = root/'latency.json',root/'confirmation.json'
    manifest = plot.ROOT/plan['panel']
    cohort = plot.read(manifest)
    ids = [r['id'] for r in cohort]
    labels = producer.study.groups(cohort)
    group_sha = producer.study.objhash(labels.tolist())
    require(plan['arms']==producer.ARMS and plan['timed_arms']==producer.TIMED and plan['n']==len(set(ids))==len(cohort)==400
            and sorted(Counter(r['category'] for r in cohort).values())==[40]*10
            and plan['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1)
            and plan['manifest_sha256']==plot.digest(manifest) and plan['ordered_rows_sha256']==producer.study.objhash(cohort)
            and plan['group_assignments_sha256']==group_sha, 'Wrong MJHQ cohort or registered execution')
    extension = check_audit(plot,root,plan)
    smoke_sha = producer.smoke_digest(cohort[0],run)
    end = plot.read(root/'completion.json')
    require(end==dict(status='measured',n=400,run=run,smoke_sha256=smoke_sha,latency_sha256=plot.digest(clock),
                      confirmation_sha256=plot.digest(score)), 'Unmatched smoke, timing or quality confirmation')
    result = plot.read(score)
    times = plot.read(clock)
    order = timing_order(cohort,producer.TIMED)
    validate_timing(times,producer.TIMED,cohort,run,order)
    require(plan['timing_order']==order and result['smoke_sha256']==smoke_sha and result['run']==run
            and (result['n'],result['new_images'],result['reused_images'])==(400,400,800)
            and result['physical']==plan['physical'] and result['interleaved_arms']==producer.TIMED and result['historical_arm']==HALF
            and result['latency_sha256']==end['latency_sha256']
            and all(result['median_seconds'][a]==times['median_seconds'][a] for a in producer.TIMED),
            'Different interleaved INT4/public NVFP4 measurement')
    banks, paths = {}, {}
    historical = producer.EXACT/'confirm400/latency.json'
    reference = None
    for arm in producer.ARMS:
        name,folder,arm_run,ordinary = INT4,root/'ordinary',run,result['ordinary']
        if arm!=INT4:
            folder,name,prior = donor(plot,plan,arm)
            arm_run,ordinary = plan['donor_run'][arm],prior['ordinary']
            verify_numbers(prior['scores'][name],result['scores'][arm])
            verify_numbers(prior['deleted_fids'][name],result['deleted_fids'][arm])
            if arm==PUBLIC:
                require(prior['smoke_sha256']==producer.stock.checked_smoke(cohort[0],arm_run),
                        'Different public native NVFP4 trace')
            if arm==HALF:
                raw = plot.read(historical)
                validate_timing(raw,['zero','half'],cohort,arm_run,timing_order(cohort,['zero','half']))
                require(result['historical_latency_sha256']==plan['donor_historical_latency_sha256'][arm]==plot.digest(historical)
                        and raw['median_seconds']['half']==prior['rebuilt_timing']['median_seconds']['half']==result['median_seconds'][arm],
                        'Different archived exact-half session')
        banks[arm], real = feature_pair(plot,plan,cohort,folder,name,arm_run,ordinary)
        if reference is None:
            reference = real
        require(np.array_equal(reference[1],real[1]), 'Different development reference feature matrices')
        paths[arm] = folder/'features'/(name+'.npz')
        verify_numbers(ordinary['scores'][name],result['scores'][arm])
    fids = {a:float(metrics.fid(bank,reference)) for a,bank in banks.items()}
    verify_numbers(fids,{a:s['fid'] for a,s in result['scores'].items()})
    deletes = {a:[] for a in banks}
    for group in range(10):
        keep = labels!=group
        suffix = f'/{group_sha}/drop-{group}'
        ref = (reference[0]+suffix,reference[1][keep])
        for a,(sha,matrix) in banks.items():
            deletes[a].append(float(metrics.fid((sha+suffix,matrix[keep]),ref)))
    verify_numbers(deletes,result['deleted_fids'])
    pairs = {}
    for idx,a in enumerate(producer.ARMS):
        for b in producer.ARMS[:idx]:
            key = a+'_minus_'+b
            c = result['contrasts'][key]
            delta = fids[a]-fids[b]
            value = confidence(delta,(np.array(deletes[a])-deletes[b]).tolist())
            require((c['candidate'],c['control'])==(a,b),'Reversed checkpoint contrast')
            for x,y in [('delta','value'),('delete_group_deltas','deleted'),('se','se'),('approximate_t95','t95')]:
                verify_numbers(c[x],value[y])
            pairs[key] = dict(model='sana',protocol=PANEL,candidate=a,baseline=b,contrast=key,
                              primary=(a,b)==(PUBLIC,INT4),difference=delta,approximate_t95=c['approximate_t95'],
                              groups=10,group_hash=group_sha,source=plot.rel(score),source_sha256=end['confirmation_sha256'])
    require(set(pairs)==set(result['contrasts']), 'Unexpected registered INT4 contrasts')
    points = []
    for a in producer.TIMED:
        fmt = 'packed W4A4 INT4, SM120a S8 IMMA' if a==INT4 else 'native NVFP4'
        parameters = dict(physical=plan['physical'][a],precision=fmt,quantized_logical_projections=160,total_projections=200,
                          nvfp4_logical_projections=160 if a==PUBLIC else 0,extension_sha256=extension)
        arm = plot.Arm(paths[a],banks[a][0],fids[a],dict(median_seconds=times['median_seconds'][a],samples=times['samples'][a]),
                       parameters,[a],a,LABELS[a],'official' if a==PUBLIC else 'other')
        row = plot.development_row('sana',PANEL,arm,400,ids,plan['manifest_sha256'],20,score,clock,protocol_path)
        points.append(dict(row,feature_path=plot.rel(paths[a]),feature_sha256=banks[a][0],
                           native_projection_count=parameters['nvfp4_logical_projections'],total_projection_count=200))
    rows.extend(points)
    primary = pairs[PUBLIC+'_minus_'+INT4]
    paired.append(primary)
    return dict(panel=PANEL,fids=fids,seconds=times['median_seconds'],primary=primary,contrasts=pairs,
                score=plot.rel(score),clock=plot.rel(clock),clock_sha256=end['latency_sha256'],smoke_sha256=smoke_sha,
                exact_half_clock=plot.rel(historical),exact_half_clock_sha256=result['historical_latency_sha256'])


def markdown(evidence):
    if evidence is None:
        return []
    primary = evidence['primary']
    lo,hi = primary['approximate_t95']
    return ['### '+TITLE,'',
            'The 400 newly generated INT4 images were scored against the same MJHQ references as the previously generated public NVFP4 feature bank. Both 1024-pixel deployments were timed again in one interleaved session. The official SVDQuant W4A4 checkpoint packs signed INT4 weights. The SM120a wheel audit found S8 IMMA in ordinary and LiteLA GEMMs. The passing device trace recorded 120 INT4 GEMMs, including 20 LiteLA launches, on the profiled denoiser forward.','',
            '| Released checkpoint | CleanFID400 | Median s/image |','|---|---:|---:|',
            *[f"| {LABELS[a]} | {evidence['fids'][a]:.4f} | {evidence['seconds'][a]:.4f} |" for a in producer.TIMED],'',
            f"Public NVFP4 minus official INT4 gave ΔFID {primary['difference']:+.4f} with paired 95% interval [{lo:+.4f}, {hi:+.4f}] across ten category-balanced deletions. The archived exact-half NVFP4 control had FID {evidence['fids'][HALF]:.4f} and used its own timing session.",
            f"[Development FID](../../{evidence['score'].removeprefix('results/')}) · [Matched timing](../../{evidence['clock'].removeprefix('results/')})",'']
