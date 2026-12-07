"""Score four fixed SANA step-20 suffixes against an independent mixed-corpus Inception anchor."""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
import sana_cfg_distribution as proxy
import sana_public_nvfp4_eval as stock
import sana_terminal_image_response as render
from search_fid_features import fid_terms

ROOT,OUT=stock.ROOT,render.OUT
read,digest,freeze,require=stock.read,stock.digest,stock.freeze,stock.require
REAL=ROOT/'results/fid_protocol/real_fit2500'
STOCK_ROWS=stock.scope.PARENT/'confirm400.json'
DESIGN='d8df86599b700d335c65201096bd5bad9c500d54dd3c42bc62d2680347a8201d'
ARMS=('stock','repeat','teacher','cfg_fd')


def identities(rows,jpegs=None):
    d=dict(id={r['id'] for r in rows},lexical_prompt={lexical(r['prompt']) for r in rows},
           lexical_seed={(lexical(r['prompt']),r['seed']) for r in rows},filename={r['filename'] for r in rows})
    if jpegs is not None:
        d['reference_jpeg_sha256']=set(jpegs)
    return d


def checked_design():
    p=OUT/'scoring_design.json'
    require(digest(p)==DESIGN,'Different registered scoring design')
    plan=read(p)
    for name,sha in plan['source_sha256'].items():
        require(digest(ROOT/name)==sha,'Registered input changed at '+name)
    design=read(OUT/'design.json')
    require(digest(OUT/'design.json')==plan['render_design_sha256'] and list(ARMS)==plan['arms']==design['arms'] and
            design['fit']+design['heldout']==plan['ids'] and len(set(plan['ids']))==16 and len(design['fit'])==len(design['heldout'])==8 and
            plan['splits']==dict(fit=list(range(8)),heldout=list(range(8,16)),pooled=list(range(16))), 'Wrong renderer arms or split order')
    return plan,design


def input_banks(plan,design):
    rows=read(STOCK_ROWS)
    past=read(stock.OUT/'confirmation.json')
    end=read(stock.OUT/'completion.json')
    protocol=read(stock.OUT/'protocol.json')
    run=digest(stock.OUT/'execution.json')
    mark=stock.OUT/'verified.sha256'
    require(mark.read_text().split()==[digest(stock.OUT/'completion.json'),str((stock.OUT/'completion.json').relative_to(ROOT))]
            and end['status']=='measured' and end['confirmation_sha256']==digest(stock.OUT/'confirmation.json') and
            end['run']==past['run']==run and digest(STOCK_ROWS)==protocol['manifest_sha256']==past['manifest_sha256'] and
            past['physical'][stock.PUBLIC]==protocol['physical'][stock.PUBLIC]==design['captured_native'] and
            past['protocol_sha256']==digest(stock.OUT/'protocol.json') and len(rows)==end['n']==past['n']==400 and
            protocol['scorer']==stock.study.policy(),'Invalid published SANA generated anchor')
    banks,receipt=stock.study.measure(stock.OUT/'ordinary',rows,[stock.PUBLIC],run,protocol['scorer'])
    require(stock.joint.masked.same_report(past['ordinary'],receipt),'Anchor features, ordinary PNGs or row receipts changed')
    anchor=banks[stock.PUBLIC]
    real_rows=read(REAL/'manifest.json')
    rspec=read(REAL/'protocol.json')
    rr=read(REAL/'real_fit2500.json')
    rpath=ROOT/rr['cache']
    jpeg=[digest(Path(r['reference_image'])) for r in real_rows]
    require(rr['count']==len(real_rows)==2500 and rspec['manifest_sha256']==digest(REAL/'manifest.json') and
            rr['source']['protocol_sha256']==digest(REAL/'protocol.json') and rr['image_hashes_sha256']==rspec['ordered_image_hashes_sha256']
            ==hashlib.sha256('\n'.join(jpeg).encode()).hexdigest() and rspec['scoring']['device']=='cpu' and
            rspec['scoring']['weights_sha256']==protocol['scorer']['weights']==design['software']['artifacts/eval_models/inception-2015-12-05.pt'] and
            rspec['scoring']['evaluation_source_sha256']==protocol['scorer']['extractor_sha256']==design['software']['src/blackwell_quant/evaluation.py'],
            'Different MJHQ training reference or Inception')
    real,_=read_feature(rpath,real_rows,rr['sha256'],rr['source']|rspec['scoring']|dict(image_hashes=jpeg))
    require(anchor.shape==(400,2048) and real.shape==(2500,2048) and anchor.dtype==real.dtype==np.float32 and
            np.isfinite(anchor).all() and np.isfinite(real).all(),'Invalid tensor storage or width')
    all_calib={r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    qrows=[all_calib[k] for k in plan['ids']]
    require(all(r['source']=='qdiff-coco' and 'reference_image' not in r for r in qrows),'Wrong calibration corpus')
    sets={'anchor':identities(rows,[digest(Path(r['reference_image'])) for r in rows]),'real_fit':identities(real_rows,jpeg),
          'fit':identities(qrows[:8]),'heldout':identities(qrows[8:])}
    overlap={a+'__'+b:{k:len(sets[a][k]&sets[b][k]) for k in sorted(sets[a].keys()&sets[b].keys())} for a,b in combinations(sets,2)}
    require(all(not any(v.values()) for v in overlap.values()),'Unexpected overlap between corpora or fit/heldout')
    receipt=dict(design_sha256=DESIGN,render_design_sha256=plan['render_design_sha256'],anchor_n=len(anchor),real_fit_n=len(real),
        anchor_features=str((stock.OUT/'ordinary/features'/f'{stock.PUBLIC}.npz').relative_to(ROOT)),
        anchor_features_sha256=receipt['feature_sha256'][stock.PUBLIC],anchor_run=run,anchor_receipts_sha256=receipt['ordered_receipts_sha256'],
        anchor_verification_sha256=digest(mark),anchor_provenance=protocol['scorer'],anchor_manifest=str(STOCK_ROWS.relative_to(ROOT)),
        real_fit_features=str(rpath.relative_to(ROOT)),real_fit_sha256=rr['sha256'],reference_provenance=rspec['scoring'],overlap=overlap,
        source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in (Path(__file__),Path(fid_terms.__code__.co_filename),
             Path(read_feature.__code__.co_filename),Path(proxy.fd.gaussian_fd.__code__.co_filename),Path(stock.study.measure.__code__.co_filename))})
    freeze(OUT/'scoring_inputs.json',receipt)
    return anchor,real,qrows


def hashed(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def replay_data(plan,qrows):
    report=read(OUT/'render.json')
    cache=OUT/'features.npz'
    require(report['design_sha256']==plan['render_design_sha256'] and report['features_sha256']==digest(cache) and
            report['device']=='cpu' and report['decoder']=='BF16 DC-AE' and report['n']==16 and report['arms']==list(ARMS),
            'Wrong CPU renderer, design or measured feature file')
    with np.load(cache,allow_pickle=False) as src:
        require(set(src.files)=={'ids'}|{p+a for p in ('','flow_','latent_','rgb_mse_') for a in ARMS} and
                src['ids'].tolist()==plan['ids'],'Wrong suffix bank schema or prompt order')
        data={k:src[k] for k in src.files if k!='ids'}
    pixels={p:[] for p in ('repeat_vs_stock','cfg_fd_vs_stock','stock_power','teacher_power')}
    for a in ARMS:
        for key,shape,dtype in [(a,(16,2048),np.float32),('flow_'+a,(16,32,32,32),np.float32),
                ('latent_'+a,(16,32,32,32),np.float32),('rgb_mse_'+a,(16,),np.float64)]:
            require(data[key].shape==shape and data[key].dtype==dtype and np.isfinite(data[key]).all(),'Malformed measured '+key)
    receipts=[]
    for i,row in enumerate(qrows):
        path=OUT/'rows'/(row['filename']+'.json')
        receipts.append(digest(path))
        info=read(path)
        require(info['run']==plan['render_design_sha256'] and (info['id'],info['seed'])==(row['id'],row['seed'])
                and len(info['prefix']['steps'])==20 and info['prefix']['terminal_sigma']>0,
                'Changed suffix input trajectory')
        pix={}
        for a in ARMS:
            png=render.CACHE/row['filename']/(a+'.png')
            require(digest(png)==info['png_sha256'][a] and hashed(data['flow_'+a][i])==info['flow'][a]
                    and hashed(data['latent_'+a][i])==info['latent'][a],'Different saved terminal sample')
            with Image.open(png) as im:
                require(im.mode=='RGB' and im.size==(1024,1024),'Wrong decoded RGB')
                pix[a]=np.asarray(im).astype(np.float32)/255.
        for a in ARMS:
            require(np.square(pix[a]-pix['teacher']).mean(dtype=np.float64)==data['rgb_mse_'+a][i],'Different realized pixel MSE')
        for a in ('repeat','cfg_fd'):
            pixels[a+'_vs_stock'].append(float(np.square(pix[a]-pix['stock']).mean(dtype=np.float64)))
        for a in ('stock','teacher'):
            pixels[a+'_power'].append(float(np.square(pix[a]).mean(dtype=np.float64)))
    require(receipts==report['row_sha256'],'Different ordered renderer rows')
    return data,{k:np.asarray(v) for k,v in pixels.items()}


def sq(x,y):
    return np.square(np.asarray(x,np.float64)-np.asarray(y,np.float64)).reshape(len(x),-1).mean(1)


def ratio(a,b):
    return float(a/b) if b>0 else None


def rho(x,y):
    # Spearman ranks with average ties; constant samples have no defined association.
    return None if np.ptp(x)==0 or np.ptp(y)==0 else float(spearmanr(x,y).statistic)


def velocity_fd(x,y):
    def moments(m):
        v=m.transpose(0,2,3,1).reshape(-1,m.shape[1]).astype(np.float64)
        avg=v.mean(0)
        centered=v-avg
        return avg,centered.T@centered/len(v)
    return proxy.fd.gaussian_fd(*moments(x),*moments(y))['fd']


def diagnostics(data,pixels,ids):
    features={a:data[a] for a in ARMS}
    flow={a:data['flow_'+a] for a in ARMS}
    latent={a:data['latent_'+a] for a in ARMS}
    spaces={'flow':flow,'latent':latent,'inception':features}
    ref=features['teacher']
    errors={a:{k:sq(v[a],v['teacher']) for k,v in spaces.items()}|dict(rgb=data['rgb_mse_'+a]) for a in ARMS}
    power={k:sq(v['teacher'],0) for k,v in spaces.items()}|dict(rgb=pixels['teacher_power'])
    movements={a:{k:sq(v[a],v['stock']) for k,v in spaces.items()}|dict(rgb=pixels[a+'_vs_stock']) for a in ('repeat','cfg_fd')}
    flowfd={a:np.asarray([velocity_fd(flow[a][i:i+1],flow['teacher'][i:i+1]) for i in range(len(ids))]) for a in ARMS if a!='teacher'}
    rows=[]
    for i,name in enumerate(ids):
        distance={}
        for a,arm in errors.items():
            distance[a]=dict(mse={k:float(v[i]) for k,v in arm.items()},
                relative_l2={k:ratio(np.sqrt(v[i]),np.sqrt(power[k][i])) for k,v in arm.items()},
                inception_squared_l2=float(arm['inception'][i]*ref.shape[1]))
        move={a:{k:float(v[i]) for k,v in arm.items()} for a,arm in movements.items()}
        rows.append(dict(id=name,to_teacher=distance,from_stock_mse=move,
                repeat_over_teacher_rms={k:ratio(np.sqrt(v[i]),np.sqrt(errors['stock'][k][i])) for k,v in movements['repeat'].items()},
                step20_velocity_fd={a:float(s[i]) for a,s in flowfd.items()}))
    def summary(idx):
        s={}
        for a,arm in errors.items():
            s[a]=dict(mean_squared_to_teacher={k:float(v[idx].mean()) for k,v in arm.items()},
                rms_relative_to_teacher={k:ratio(np.sqrt(v[idx].mean()),np.sqrt(power[k][idx].mean())) for k,v in arm.items()},
                mean_inception_squared_l2=float(ref.shape[1]*arm['inception'][idx].mean()),
                spearman={k+'_vs_'+j:rho(arm[k][idx],arm[j][idx]) for k,j in combinations(arm,2)},
                pooled_step20_velocity_fd=velocity_fd(flow[a][idx],flow['teacher'][idx]))
        delta={k:errors['cfg_fd'][k][idx]-errors['stock'][k][idx] for k in errors['stock']}
        delta['velocity_fd']=flowfd['cfg_fd'][idx]-flowfd['stock'][idx]
        s['cfg_vs_stock']=dict(teacher_error_improved_count={k:int((v<0).sum()) for k,v in delta.items()},
            teacher_error_tied_count={k:int((v==0).sum()) for k,v in delta.items()},
            spearman_improvement={k+'_vs_'+j:rho(v,delta[j]) for k,v in delta.items() for j in ('inception',) if k!=j})
        s['repeat_vs_stock']=dict(displacement_mse={k:float(v[idx].mean()) for k,v in movements['repeat'].items()},
            repeat_over_teacher_rms={k:ratio(np.sqrt(v[idx].mean()),np.sqrt(errors['stock'][k][idx].mean())) for k,v in movements['repeat'].items()})
        return s
    return rows,summary


def mixed_fids(anchor,real,data,idx):
    require(anchor.ndim==real.ndim==2 and anchor.shape[1]==real.shape[1] and len(idx)>0 and
            len(set(idx))==len(idx) and all(data[a].ndim==2 and data[a].shape[1]==anchor.shape[1] for a in ARMS),
            'Invalid mixed-prompt feature dimensions or indices')
    scores={a:fid_terms(np.concatenate([anchor,data[a][idx]]),real) for a in ARMS}
    common={a:{k:float(scores[a][k]-scores['stock'][k]) for k in ('fid','mean_squared_distance','covariance_distance')} for a in ARMS}
    return dict(n_generated=len(anchor)+len(idx),n_real=len(real),fid=scores,minus_stock=common)


def score(plan,design,data,pixels,anchor,real):
    per_prompt,paired=diagnostics(data,pixels,plan['ids'])
    sets={}
    trained=read(proxy.OUT/'fit.json')
    held=read(proxy.OUT/'result.json')
    require(trained['fit']==design['fit'] and held['heldout']==design['heldout'] and
            held['fit_sha256']==digest(proxy.OUT/'fit.json') and trained['schedules']['fd_step'][-1]==design['last_fd_cfg'],
            'Different prior velocity FD target or selection')
    for name,idx in plan['splits'].items():
        local=paired(idx)
        images=mixed_fids(anchor,real,data,idx)
        comparison={}
        for arm,role in [('stock','native/stock'),('cfg_fd','native/fd_step')]:
            v=local[arm]['pooled_step20_velocity_fd']
            if name!='pooled':
                source=trained['realized_train'] if name=='fit' else held['measures']
                old=source[role]['by_step']['fd'][-1]
                require(np.isclose(old,v,rtol=1e-8,atol=1e-10),'Replayed final velocity FD differs from prior')
                require(np.isclose(source[role]['by_step']['mse'][-1],local[arm]['mean_squared_to_teacher']['flow'],
                                   rtol=1e-8,atol=1e-10),'Replayed velocity MSE differs from prior')
                comparison[arm]=dict(prior_step20_velocity_fd=old,recomputed=v)
            else:
                comparison[arm]=dict(recomputed=v)
        comparison['cfg_minus_stock']=dict(velocity_fd=local['cfg_fd']['pooled_step20_velocity_fd']-local['stock']['pooled_step20_velocity_fd'],
            mixed_empirical_fid=images['minus_stock']['cfg_fd']['fid'],
            teacher_feature_squared_l2=local['cfg_fd']['mean_inception_squared_l2']-local['stock']['mean_inception_squared_l2'])
        sets[name]=dict(mixed_fid=images,paired=local,proxy=comparison)
    return dict(per_prompt=per_prompt,cohorts=sets)


def execute(stage):
    plan,design=checked_design()
    anchor,real,rows=input_banks(plan,design)
    if stage=='prepare':
        return
    data,pixels=replay_data(plan,rows)
    result=score(plan,design,data,pixels,anchor,real)
    proof=dict(status='measured_mixed_prompt_terminal_suffix_diagnostic',scoring_design_sha256=DESIGN,
               input_sha256=digest(OUT/'scoring_inputs.json'),render_sha256=digest(OUT/'render.json'),
               features_sha256=digest(OUT/'features.npz'),**result)
    path=OUT/'scoring.json'
    require(stage!='verify' or path.is_file(),'Missing measured diagnostic')
    if path.exists():
        from pixart_poll_winner import store_result
        store_result(path,proof)
    else:
        freeze(path,proof)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','score','verify'))
    execute(p.parse_args().stage)
