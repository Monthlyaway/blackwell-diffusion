"""A second ordinary SANA realization of the four frozen V checkpoints on their FID128 search rows."""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.stats import rankdata, t
import torch

import sana_null_value_factorial as first
from sana_depth_confirm import require, verify_numbers

fid = first.fid
OUT = fid.OUT/'ordinary_repeat128'
ROLES = first.ROLES


def registers():
    rows,directions,banks,real,first_source = first.inputs()
    diagnosis = fid.read(first.OUT/'results.json')
    labels = first.balanced(rows)
    ids = [r['id'] for r in rows]
    require(diagnosis['sources'] == first_source and diagnosis['ordered_arms'] == list(ROLES) and
            diagnosis['deletion']['id_to_group'] == dict(zip(ids,labels.tolist(),strict=True)),
            'First realization or eight matched delete groups changed')
    spec = fid.read(fid.OUT/'fid_protocol.json')
    impl = fid.read(fid.panels.OUT/'fid_implementation.json')
    binding = spec['parent_search_source']['binding']
    cfg = fid.read(fid.parent.CONFIG)
    require(all(fid.digest(fid.ROOT/p) == h for p,h in impl['sources'].items()) and
            all(fid.digest(fid.ROOT/'artifacts/models/sana'/p) == h for p,h in impl['model_files_sha256'].items()) and
            all(fid.digest(fid.ROOT/'src/blackwell_quant'/p)==h for p,h in cfg['runtime_sha256'].items())
            and fid.parent.state_fingerprint(fid.ROOT/cfg['state_dir']) == impl['state_fingerprint'] == cfg['state_fingerprint']
            and impl['scorer'] == spec['scorer'] == fid.parent.policy() and spec['generator'] == impl['generator'],
            'Changed parent model, deployment or Clean-FID configuration')
    require(binding['embeddings_sha256'] == fid.objhash([fid.digest(fid.ROOT/'artifacts/embeddings/sana'/
            (fid.parent.encoder_cache_key(r)+'.pt')) for r in rows]),'Changed cached text embeddings')
    order = first.orders(rows,list(ROLES),'masked-kv/'+OUT.name)
    old = first.orders(rows,list(ROLES[1:]),'masked-kv/search128')
    changed = sum([r for r in order[i] if r!='parent']!=old[i] for i in ids)
    require(changed>0, 'Repeat must vary the first realization arm order')
    plan = dict(first_sources=first_source, diagnosis_sha256=fid.digest(first.OUT/'results.json'), device_binding=binding,
                generation=spec['generator'], scorer=spec['scorer'], image_size=1024, steps=20, guidance=4.5,
                arms=list(ROLES), n=128, new_images=512, one_fixed_seed_per_prompt=True,
                registered_order=order, changed_relative_orders_of_three_previously_interleaved_arms=changed,
                delete_group_by_id=diagnosis['deletion']['id_to_group'], registered_source_sha256=fid.digest(Path(__file__)),
                question='Do ordinary FID128 ranks and the four-arm final-feature interaction reproduce in a fresh run?',
                feature='I=both-null-positive+parent, J=both-parent. For each report both squared norms, cross dot and '
                        'half squared repeat difference; compare I repeat energy to the sum of four per-arm repeat energies '
                        'and their six signed cross terms. Under independent zero-mean noise about the same per-row '
                        'means the expected cross dot estimates common energy. With only two realizations, systematic '
                        'changes and cross-arm correlations can also enter these empirical quantities.',
                quality='Real matched FIDs per realization and arithmetic average of their two FIDs. Rank each of the '
                        'three tables (midranks for ties, first registered role for a tied minimum). All registered '
                        'factorial contrasts, repeat winner minus first winner, and per-arm differences use eight matched '
                        'deletions; fix both winner labels before deletions. Intervals condition on these prompts/seeds '
                        'and two ordinary realizations, with no independent validation or promotion.')
    path=OUT/'protocol.json'
    if not path.exists():
        require(not any(p.name!='.lock' for p in OUT.iterdir()), 'Register before any repeat evidence')
    fid.publish(path,plan,replay=path.exists())
    return rows,directions,banks,real,labels,impl,plan


def feature_geometry(a,b):
    require(set(a)==set(b)==set(ROLES) and len({v.shape for banks in (a,b) for v in banks.values()})==1,
            'Missing or unpaired feature rows')
    a,b = [{r:np.asarray(x[r],dtype=np.float64) for r in ROLES} for x in (a,b)]
    dot=lambda x,y:float(np.vdot(x,y))
    signs=dict(parent=1,null=-1,positive=-1,both=1)
    def components(x):
        return {'I':sum(signs[r]*x[r] for r in ROLES),'J':x['both']-x['parent']}
    aa,bb=components(a),components(b)
    shift={r:b[r]-a[r] for r in ROLES}
    role_half={r:.5*dot(x,x) for r,x in shift.items()}
    pairs={f'{r}__{s}':signs[r]*signs[s]*dot(shift[r],shift[s]) for r,s in combinations(ROLES,2)}
    out={}
    for k,x in aa.items():
        y=bb[k]
        nx,ny,c=dot(x,x),dot(y,y),dot(x,y)
        half=.5*dot(x-y,x-y)
        require(np.isclose(.5*(nx+ny),c+half,rtol=1e-11,atol=1e-10), 'Repeat energy identity failed')
        out[k]=dict(first_squared_norm=nx,repeat_squared_norm=ny,cross_dot=c,average_energy=.5*(nx+ny),
                    half_squared_difference=half)
        if nx>0 and ny>0:
            out[k]['cosine']=c/np.sqrt(nx*ny)
    require(np.isclose(out['I']['half_squared_difference'],sum(role_half.values())+sum(pairs.values()),rtol=1e-11,atol=1e-10),
            'Signed cross terms do not reconstruct the interaction repeat energy')
    return dict(**out,per_arm_half_squared_difference=role_half,sum_per_arm_repeat_energy=sum(role_half.values()),
                signed_repeat_cross_terms=pairs,sum_signed_repeat_cross_terms=sum(pairs.values()))


def confidence(full,deletes):
    deleted=np.asarray(deletes)
    se=np.sqrt((len(deleted)-1)/len(deleted)*np.square(deleted-deleted.mean()).sum())
    w=t.ppf(.975,len(deleted)-1)*se
    return dict(value=full,deleted=deleted.tolist(),se=se,t95=[full-w,full+w])


def quality(a,b,real,labels):
    require(len(real)==len(labels) and np.bincount(labels).tolist()==[len(real)//8]*8, 'Need eight equal matched groups')
    def score(x,keep):
        return {r:fid.parent.fid_terms(x[r][keep],real[keep])['fid'] for r in ROLES}
    phases=['first','repeat','mean_of_two_fids']
    tables=[]
    for cut in [None,*range(8)]:
        keep=slice(None) if cut is None else labels!=cut
        v,w=score(a,keep),score(b,keep)
        tables.append(dict(zip(phases,[v,w,{r:(v[r]+w[r])/2 for r in ROLES}],strict=True)))
    full=tables[0]
    ranks={phase:dict(zip(ROLES,rankdata([s[r] for r in ROLES]).tolist(),strict=True)) for phase,s in full.items()}
    wins={p:min(ROLES,key=s.__getitem__) for p,s in full.items()}
    coefs=dict(first.CONTRASTS)
    coefs['repeat_winner_minus_first_winner']=[int(r==wins['repeat'])-int(r==wins['first']) for r in ROLES]
    for r in ROLES:
        coefs['arm_'+r]=[int(s==r) for s in ROLES]
    contrasts={}
    for name,coeffs in coefs.items():
        cuts={p:[sum(c*sample[p][r] for c,r in zip(coeffs,ROLES,strict=True)) for sample in tables] for p in phases}
        cuts['repeat_minus_first']=np.subtract(cuts['repeat'],cuts['first']).tolist()
        contrasts[name]={p:confidence(seq[0],seq[1:]) for p,seq in cuts.items()}
    return dict(fid128=full,ranks=ranks,winners=wins,contrasts=contrasts)


class TracedDeployment:
    """Bind every fresh ordinary call to its output pixels; retain attempts across interrupted rows."""
    def __init__(self,deployment,folder,run):
        self.deployment=deployment
        self.path=folder/'sessions'/(uuid4().hex+'.json')
        self.log=dict(run=run,pid=os.getpid(),attempts=[])
        fid.record(self.path,self.log)

    def activate(self,role):
        self.deployment.activate(role)

    def image(self,role,row):
        call=dict(arm=role,id=row['id'],seed=row['seed'])
        self.log['attempts'].append(call)
        fid.record(self.path,self.log)
        image=self.deployment.image(role,row)
        call['rgb_sha256']=sha256(image.tobytes()).hexdigest()
        fid.record(self.path,self.log)
        return image


def check_calls(folder,rows,run):
    expected={(r['id'],r['seed'],a) for r in rows for a in ROLES}
    completed=defaultdict(set)
    calls=0
    hashes={}
    for path in sorted((folder/'sessions').glob('*.json')):
        log=fid.read(path)
        require(log['run']==run and isinstance(log['pid'],int), 'Wrong repeat process trace')
        hashes[path.name]=fid.digest(path)
        for c in log['attempts']:
            key=c['id'],c['seed'],c['arm']
            require(key in expected, 'Unexpected repeat rendering attempt')
            calls+=1
            if 'rgb_sha256' in c:
                completed[key].add(c['rgb_sha256'])
    require(set(completed)==expected, 'There must be an observed fresh ordinary call for every arm and row')
    for row in rows:
        for a in ROLES:
            path=folder/'images'/a/(row['filename']+'.png')
            with Image.open(path) as image:
                require(image.mode=='RGB' and image.size==(1024,1024) and sha256(image.tobytes()).hexdigest() in
                        completed[row['id'],row['seed'],a], 'Saved PNG differs from the fresh ordinary call')
    return dict(new_unique_images=len(expected),attempted_calls=calls,additional_attempts=calls-len(expected),
                session_logs_sha256=hashes)


def execute(stage):
    rows,directions,initial,reference,labels,impl,plan=registers()
    if stage=='prepare':
        return
    complete=OUT/'completion.json'
    replay=complete.exists() or stage=='verify'
    if stage=='verify' and not complete.is_file():
        raise FileNotFoundError(complete)
    path=OUT/'execution.json'
    identity=dict(protocol_sha256=fid.digest(OUT/'protocol.json'),physical=plan['first_sources']['packed_kv_sha256'],
                  order_sha256=fid.objhash(plan['registered_order']),device_binding=plan['device_binding'],n=len(rows))
    if not path.exists():
        require(not replay and all(p.name in {'.lock','protocol.json'} for p in OUT.iterdir()),
                'Refusing unbound data in repeat directory')
        fid.record(path,dict(**identity,realization_id=uuid4().hex),immutable=True)
    ex=fid.read(path)
    require({k:v for k,v in ex.items() if k!='realization_id'}==identity and len(bytes.fromhex(ex['realization_id']))==16,
            'Changed repeat execution identity')
    run=fid.digest(path)
    live=None
    if not replay:
        fid.inherited.device_binding('repeat128',rows,plan['device_binding'])
        proposals=fid.fit.parent.load_proposals()
        packed=fid.weights(proposals,directions)
        require({r:fid.packed._hash_bank(packed[r]) for r in ROLES}==identity['physical'], 'Changed packed repeat arms')
        live=TracedDeployment(fid.Deployment(proposals,impl,packed,list(ROLES)),OUT,run)
    try:
        second,measured=fid.parent.measure(OUT,rows,list(ROLES),run,plan['scorer'],live)
    finally:
        if live is not None:
            live.activate('parent')
    require(measured['n']==128 and measured['order_sha256']==identity['order_sha256'] and
            np.array_equal(second.pop('reference'),reference),'Repeat rows, order or real feature array changed')
    work=check_calls(OUT,rows,run)
    q=quality(initial,second,reference,labels)
    original=fid.read(first.OUT/'results.json')
    verify_numbers(q['fid128']['first'],{r:original['fid128'][r]['fid'] for r in ROLES})
    verify_numbers(q['fid128']['repeat'],{r:measured['scores'][r]['fid'] for r in ROLES})
    geometry=feature_geometry(initial,second)
    verify_numbers(geometry['I']['first_squared_norm'],original['features']['global_total']['squared_norm']['interaction'])
    scorefile=OUT/'results.json'
    result=dict(n=128,roles=list(ROLES),run=run,execution=ex,work=work,feature_sha256=measured['feature_sha256'],
                row_receipts_sha256=measured['ordered_receipts_sha256'],**q,feature_energy=geometry)
    fid.publish(scorefile,result,replay=replay or scorefile.exists(),numeric=('fid128','feature_energy','contrasts'))
    summary=dict(n=128,status='measured',run=run,new_images=work['new_unique_images'],attempted_calls=work['attempted_calls'],
                 source_selection_sha256=fid.digest(fid.OUT/'selection.json'),protocol_sha256=identity['protocol_sha256'],
                 results_sha256=fid.digest(scorefile),role='repeatability diagnostic')
    fid.publish(complete,summary,replay=complete.exists())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','run','verify'])
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.stage)
