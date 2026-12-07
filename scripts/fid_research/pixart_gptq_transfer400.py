"""Test the published PixArt FID adapter on the GPTQ residual, with four ordinary native deployments."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.runtime import generate_one, load_pipeline, replace_layers
import pixart_full_export_smoke as smoke
import pixart_joint_ordinary400 as joint
import pixart_gptq_transfer_weights as exporter
from sana_depth_confirm import verify_numbers

ROOT,grid,parent=joint.ROOT,joint.grid,joint.parent
OUT=ROOT/'results/pixart/gptq_transfer400_v1'
PROTOCOL='f449eb6d1c9efb3ead201dcfb28b46c524df4008e87332955cd1bd8b7d433202'
ROLES=('svd','full','gptq','gptq_full')
NEW=ROLES[2:]
TITLES={'svd':'SVD32','full':'SVD32 + FID','gptq':'SVD32 + GPTQ','gptq_full':'SVD32 + GPTQ + FID'}
require, read, digest, objhash=joint.require,joint.read,joint.digest,joint.objhash


def source():
    protocol=read(OUT/'protocol.json')
    require(digest(OUT/'protocol.json')==PROTOCOL and protocol['roles']==list(ROLES) and
            all(digest(ROOT/name)==h for name,h in protocol['source'].items()),'Changed registered developmental FID400')
    spec=read(parent.OUT/'protocol.json')['spec']
    rows=read(parent.OUT/'confirm.json')
    joint_plan=read(joint.OUT/'protocol.json')
    quality=read(joint.OUT/'quality.json')
    previous=read(joint.OUT/'completion.json')
    embeddings=joint.line.embedding_receipt(rows)
    groups=joint.groups(rows)
    require(len(rows)==len({r['id'] for r in rows})==len({r['filename'] for r in rows})==400 and
            embeddings==joint_plan['embeddings'] and objhash([[r['id'],r['seed']] for r in rows])==joint_plan['row_seed_sha256']
            and objhash(groups.tolist())==joint_plan['group_sha256'] and all(
                sorted(Counter(r['category'] for r,g in zip(rows,groups,strict=True) if g==i).values())==[4]*10 for i in range(10))
            and joint_plan['settings']==spec['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch=1,
                    generation_matmul_tf32=False,generation_cudnn_tf32=True)
            and joint_plan['scorer']==spec['scorer']==joint.choice.policy()
            and spec['panels']['confirm']['manifest']==digest(parent.OUT/'confirm.json')
            and objhash([digest(Path(r['reference_image'])) for r in rows])==spec['panels']['confirm']['images']==joint_plan['reference_jpegs'],
            'Changed row, seed, real JPEG, scorer, ordinary graph or matched groups')
    banks,report,_,done=joint.fd.verified_peer('confirm',spec,rows,embeddings)
    original=read(done)
    reference=banks['reference']
    require(quality['reference']==previous['reference'] and report['feature_sha256']['reference']==quality['reference']['sha256']
            and joint.array_sha(reference)==quality['reference_array_sha256'] and previous['protocol']==digest(joint.OUT/'protocol.json'),
            'Different parent and joint real reference')
    donor,proofs={},{}
    expected_kv={}
    for r,key in [('svd',joint.BASE),('full','full')]:
        arm=original['roles'][key]
        donor[r]=banks[arm]
        proofs[r]=quality['sources'][key]
        expected_kv[r]=joint_plan['physical'][key]
        require(proofs[r]==joint.proof(parent.OUT/'confirm/features'/(arm+'.npz')) and
                proofs[r]['sha256']==report['feature_sha256'][arm] and previous['arms'][key]['source']==proofs[r]
                and previous['arms'][key]['physical']==expected_kv[r],'Wrong ordinary donor for '+r)
        verify_numbers(report['scores'][arm],quality['scores'][key])
        verify_numbers(quality['scores'][key],previous['arms'][key]['scores'])
    for k,h in joint_plan['model_files'].items():
        require(digest(ROOT/'artifacts/models/pixart'/k)==h,'Changed PixArt model '+k)
    require(all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in read(parent.CONFIG)['runtime_sha256'].items()),
            'Changed native runtime')
    native=read(parent.CONFIG.with_name('layer_metadata.json'))
    require(len(native)==280 and native==read(ROOT/'results/pixart/search1024/svd_iter_r32+gptq/layer_metadata.json')
            and all(v['execution_kind']=='native_nvfp4' and v['physical_rank']==32 for v in native.values()),'Wrong quantization scope')
    binding=dict(protocol_sha256=PROTOCOL,files={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),
                 Path(grid.__file__),Path(joint.__file__),Path(joint.fd.__file__),Path(parent.__file__),Path(smoke.__file__),
                 Path(exporter.__file__),parent.CONFIG.with_name('layer_metadata.json'),ROOT/'scripts/search_fid_features.py',
                 ROOT/'scripts/benchmark_frozen_runs.py',ROOT/'src/blackwell_quant/runtime.py',ROOT/'src/blackwell_quant/native.py')},
                 donor_run=report['run'],donor_features=proofs,donor_reference=quality['reference'],
                 donor_scores={r:report['scores'][original['roles'][key]] for r,key in [('svd',joint.BASE),('full','full')]},
                 donor_rows_sha256=report['ordered_receipts_sha256'],settings=spec['settings'],scorer=spec['scorer'],
                 expected_packed_kv={'svd':expected_kv['svd'],'full':expected_kv['full'],
                                     'gptq':expected_kv['svd'],'gptq_full':expected_kv['full']},
                 order_sha256=objhash(grid.orders(rows,list(NEW),'masked-kv/fresh400')),timing_order_sha256=objhash(grid.timing_order(rows,list(ROLES))),
                 row_seed_sha256=joint_plan['row_seed_sha256'],embeddings_sha256=embeddings,reference_sha256=spec['panels']['confirm']['images'],
                 group_sha256=joint_plan['group_sha256'])
    joint.bind(OUT/'implementation.json',binding)
    return rows,groups,native,donor,reference,binding


def bind_states(native,binding):
    path=OUT/'weights.json'
    weights=read(path)
    states=weights['states']
    exact={'svd':exporter.SVD,'full':exporter.FULL,'gptq':exporter.GPTQ,'gptq_full':exporter.TRANSFER}
    require(set(states)==set(ROLES) and weights['layers']==280 and weights['rank']==32 and
            set(weights['transferred_layers'])==set(grid.KV) and weights['source_sha256']==digest(Path(exporter.__file__)) and
            weights['source_selection_sha256']==digest(parent.OUT/'search/selection.json') and
            weights['adapter_sha256']==digest(exporter.BUNDLE/'up.safetensors') and
            weights['gptq_config_sha256']==digest(ROOT/'results/pixart/search1024/svd_iter_r32+gptq/config.json') and
            set(weights['residual_codes_by_layer'])==set(native),'Changed GPTQ physical source')
    for role,entry in states.items():
        folder=ROOT/entry['path']
        require(folder==exact[role] and exporter.source_state(folder,entry['state_fingerprint'],set(native))==entry,
                'Wrong complete checkpoint for '+role)
        hashes={}
        for name in grid.KV:
            state=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
            hashes[name]=parent.sha_tensor(parent.pack_up(state['up'].bfloat16()))
        require(objhash(hashes)==binding['expected_packed_kv'][role],'Wrong 56 logical K/V factors in '+role)
    receipt=dict(weights_sha256=digest(path), implementation_sha256=digest(OUT/'implementation.json'),states=states,
                 changed_residual_layers=sorted(n for n,v in weights['residual_codes_by_layer'].items() if v['changed_codes']>0))
    joint.bind(OUT/'state_binding.json',receipt)
    return receipt


def check_device(proofs,native,state,binding):
    require(set(proofs)==set(ROLES),'Expected four different whole checkpoints')
    for role,proof in proofs.items():
        require(proof['state']==state['states'][role] and set(proof['qweight_sha256'])==set(native)
                and set(proof['up_hashes'])==set(grid.KV) and objhash(proof['up_hashes'])==binding['expected_packed_kv'][role]
                and proof['installed_native']==len(native) and proof['capability']==[12,0] and '5090' in proof['gpu'],
                'Wrong live native checkpoint '+role)
    residual={a:proofs[a]['qweight_sha256'] for a in ROLES}
    require(residual['svd']==residual['full'] and residual['gptq']==residual['gptq_full'] and
            sorted(n for n in native if residual['svd'][n]!=residual['gptq'][n])==state['changed_residual_layers']
            and bool(state['changed_residual_layers']),'Live residual codes do not match the four registered roles')


class Deployment:
    def __init__(self,native,state,binding):
        self.pipes={}
        self.proof={}
        for arm in ROLES:
            entry=state['states'][arm]
            pipe=load_pipeline('pixart',native_checkpoint=None)
            if self.pipes:
                pipe.vae=self.pipes['svd'].vae
            installed=replace_layers(pipe.transformer,ROOT/entry['path'],'native')
            require(installed==native,'Wrong full native layer set for '+arm)
            loaded,raw=joint.device_layout(pipe.transformer,sorted(native))
            cores,ups=smoke.device_state(pipe.transformer)
            require(not raw and set(loaded)==set(native) and set(cores)=={n+'.native' for n in native},
                    'Ordinary entry did not install native NVFP4 on all targets')
            pipe.transformer.eval().requires_grad_(False)
            pipe.vae.eval().requires_grad_(False)
            self.pipes[arm]=pipe
            self.proof[arm]=dict(state=entry,installed_native=len(loaded),up_hashes=ups,
                  qweight_sha256={n:parent.sha_tensor(cores[n+'.native'].qweight) for n in sorted(native)},
                  gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))
        check_device(self.proof,native,state,binding)
        self.current=None

    def activate(self,role):
        self.current=self.pipes[role]

    def image(self,role,row):
        require(self.current is self.pipes[role],'Wrong active PixArt pipeline')
        return generate_one(self.current,'pixart',row,1024,20)


def effects(banks,real,labels,coefficients):
    require(set(banks)==set(ROLES) and len(labels)==len(real) and set(labels)==set(range(10)), 'Wrong four-cell layout')
    def score(keep):
        return {a:joint.fid_terms(banks[a][keep],real[keep]) for a in ROLES}
    scores=score(slice(None))
    dropped=[score(labels!=i) for i in range(10)]
    results={}
    for name,w in coefficients.items():
        d={}
        for term in ('fid','mean_squared_distance','covariance_distance'):
            def contrast(s):
                return sum(c*s[a][term] for a,c in zip(ROLES,w,strict=True))
            center=contrast(scores)
            values=np.array([contrast(s) for s in dropped])
            se=np.sqrt(.9*np.square(values-values.mean()).sum())
            width=t.ppf(.975,9)*se
            d[term]=dict(value=center,deleted=values.tolist(),se=se,t95=[center-width,center+width])
        results[name]=d
    return scores,results


def artifacts(result):
    lines=['# PixArt-Σ 的 FID 修正迁移至 GPTQ 残差','',
           '此开发面板的两个 SVD32 对照分数在登记前已知。四组权重使用相同的 400 条提示词、种子和真实参考图，'
           '在 RTX 5090 上以相同的 1024 分辨率、20 步普通 NVFP4 路径生成。每组的延迟取本轮 10 次同步计时的中位数。','',
           '| 权重 | FID400 | 秒/图 |','| --- | ---: | ---: |']
    for a in ROLES:
        lines.append(f"| {TITLES[a]} | {result['scores'][a]['fid']:.4f} | {result['median_seconds'][a]:.4f} |")
    lines+=['','| 配对对比 | ΔFID400 | 近似 95% 区间 |','| --- | ---: | ---: |']
    for k,v in result['contrasts'].items():
        e=v['fid']
        lines.append(f"| {k} | {e['value']:+.4f} | [{e['t95'][0]:+.4f}, {e['t95'][1]:+.4f}] |")
    lines+=['','第一行配对对比比较 GPTQ 上加入同一 FID 更新前后的分数。交互项为该差减去 SVD32 上加入相同更新的差。'
            '每个删除组包含每类四条提示词。两组 SVD32 质量评估复用既有图像与特征，GPTQ 两组均重新生成；四组延迟取自同一会话。','',
            '[数值与来源](results.json) · [同轮计时](fresh400/latency.json) · [FID–Latency 图](fid_latency.png)','']
    atomic_write_text(OUT/'report.md','\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.2,3.9),layout='constrained')
    for a,marker,color in zip(ROLES,['o','D','s','^'],['#536874','#066993','#aa6a2a','#92381e'],strict=True):
        ax.scatter(result['median_seconds'][a],result['scores'][a]['fid'],marker=marker,s=65,facecolors='none',
                   edgecolors=color,linewidths=1.8,label=TITLES[a])
    ax.set(xlabel='Median latency (s/image)',ylabel='FID400',title='PixArt-Σ  ·  1024 px, 20 steps, RTX 5090')
    ax.grid(alpha=.22)
    ax.legend(frameon=False,fontsize=8)
    with NamedTemporaryFile(dir=OUT,suffix='.png',delete=False) as tmp:
        scratch=Path(tmp.name)
    try:
        fig.savefig(scratch,dpi=180)
        scratch.replace(OUT/'fid_latency.png')
    finally:
        plt.close(fig)
        scratch.unlink(missing_ok=True)


def run(stage):
    rows,labels,native,donor,real,binding=source()
    if stage=='prepare':
        return
    state=bind_states(native,binding)
    if stage=='bind':
        return
    done=OUT/'completion.json'
    verify=stage=='verify' or done.exists()
    if stage=='verify' and not done.is_file():
        raise FileNotFoundError(done)
    folder=OUT/'fresh400'
    ex=folder/'execution.json'
    joint.bind(ex,dict(protocol_sha256=PROTOCOL,implementation_sha256=digest(OUT/'implementation.json'),
              state_binding_sha256=digest(OUT/'state_binding.json'),quality_arms=list(NEW),timing_arms=list(ROLES),
              state_fingerprints={a:s['state_fingerprint'] for a,s in state['states'].items()},
              ordinary=True,settings=binding['settings'],scorer=binding['scorer'],embeddings=binding['embeddings_sha256'],
              source_rows=binding['row_seed_sha256'],order_sha256=binding['order_sha256']),verify=verify)
    rid=digest(ex)
    deploy=None
    if not verify:
        parent.runtime()
        deploy=Deployment(native,state,binding)
        joint.bind(folder/'native_readback.json',dict(run=rid,arms=deploy.proof))
    proof=read(folder/'native_readback.json')
    require(proof['run']==rid,'Wrong native readback run')
    check_device(proof['arms'],native,state,binding)
    new,measured=grid.measure(folder,rows,list(NEW),rid,binding['scorer'],deploy)
    require(measured['order_sha256']==binding['order_sha256'] and np.array_equal(new.pop('reference'),real),'Different fresh real features or order')
    latency=folder/'latency.json'
    require(not verify or latency.is_file(),'Missing actual four-arm timings')
    secs=grid.benchmark(folder,deploy,rows,list(ROLES),rid)
    require(objhash(read(latency)['order'])==binding['timing_order_sha256'],'Timing used wrong rows or sequence')
    scores,contrasts=effects(donor|new,real,labels,read(OUT/'protocol.json')['contrasts'])
    verify_numbers(scores,binding['donor_scores']|measured['scores'])
    result=dict(status='measured',n=len(rows),run=rid,protocol_sha256=PROTOCOL,weights_sha256=state['weights_sha256'],
              state_binding_sha256=digest(OUT/'state_binding.json'),native_readback_sha256=digest(folder/'native_readback.json'),
              donor_features=binding['donor_features'],donor_reference=binding['donor_reference'],fresh_feature_sha256=measured['feature_sha256'],
              row_receipts_sha256=measured['ordered_receipts_sha256'],groups_sha256=binding['group_sha256'],
              scores=scores,contrasts=contrasts,median_seconds=secs,latency_sha256=digest(latency),work=read(OUT/'protocol.json')['work'])
    scores_path=OUT/'results.json'
    joint.poll.store_result(scores_path,result)
    if not verify:
        artifacts(read(scores_path))
    report,figure=OUT/'report.md',OUT/'fid_latency.png'
    joint.bind(done,dict(status='measured',n=400,run=rid,results_sha256=digest(scores_path),report_sha256=digest(report),
              figure_sha256=digest(figure),new_quality_images=800,reused_quality_images=800,new_timing_calls=52),verify=verify)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','bind','run','verify'])
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
