"""Calibrate only SANA's conditional difference and evaluate paired and distribution effects on held-out native calls."""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch

import sana_public_velocity_fd as fd
from blackwell_quant.runtime import pipeline_class

ls=fd.ls
OUT=ls.cap.OUT.parent/'public_cfg_distribution_v1'
DESIGN='9f2d5ce81946aacc1ba4dcb0b069312cae57d52f3e5b12e1c29c2ae8061ed3d9'
CAPTURE='d6ec08558de7edd7aec77a656d86bb67e485bbe50b029828314800ab3e26d43c'
PIPELINE='63b5b8317969a70534e04582784ead911237d6d032b2d07c9a71a26117566755'
BASE=4.5
BOUNDS=(2.25,6.75)
CALLS=('native','native_repeat')
require,freeze,read,digest=ls.require,ls.freeze,ls.read,ls.digest


def branches(tensor):
    raw=ls.field_rows(tensor)
    u,c=raw[:,0].float(),raw[:,1].float()
    return u,c-u


def guided(u,d,scale):
    """Diffusers eagerly subtracts, multiplies and adds in FP32 after casting the BF16 head outputs."""
    g=torch.as_tensor(scale,dtype=torch.float32).reshape(-1,1,1)
    require(u.shape==d.shape and u.ndim==3 and u.dtype==d.dtype==torch.float32 and g.shape[0] in (1,len(u)),
            'Different CFG branch layout, scalar schedule or precision')
    return u+g*d


def packed_stats(u,d,y):
    """Per-step first and second moments under equal spatial sampling for one prompt."""
    x=torch.cat((u,d,y),dim=-1).double()
    mean=x.mean(1)
    z=x-mean[:,None]
    return mean.numpy(),(z.transpose(1,2)@z/x.shape[1]).numpy()


class TrainingObjective:
    def __init__(self,records):
        mean,cov=fd.merge_moments(records)
        self.mu,self.md,self.my=np.split(mean,3,axis=-1)
        n=self.mu.shape[-1]
        self.cu,self.cd,self.cy=[cov[:,s:s+n,s:s+n] for s in (0,n,2*n)]
        ud=cov[:,:n,n:2*n]
        self.cross=ud+ud.transpose(0,2,1)
        self.ct=np.stack([fd.covariance_root(c) for c in self.cy])
        self.trace_y=np.trace(self.cy,axis1=1,axis2=2)
        self.d2=(self.md**2).sum(1)+np.trace(self.cd,axis1=1,axis2=2)
        self.dy=(self.md*(self.my-self.mu)).sum(1)+np.trace(cov[:,n:2*n,2*n:]-ud,axis1=1,axis2=2)
        require(np.all(self.d2>0),'Degenerate conditional difference')

    def loss(self,g,s):
        xm=self.mu[s]+g*self.md[s]
        xc=self.cu[s]+g*self.cross[s]+g*g*self.cd[s]
        sq=self.ct[s]@xc@self.ct[s]
        eig=np.linalg.eigvalsh((sq+sq.swapaxes(-1,-2))*.5)
        require(eig.min()>=-1e-8*max(1.,eig.max()),'Indefinite covariance sandwich')
        return float(np.mean(np.square(xm-self.my[s]).mean(-1)+
                 (np.trace(xc,axis1=-2,axis2=-1)+self.trace_y[s]-2*np.sqrt(np.maximum(eig,0.)).sum(-1))/xm.shape[-1]))

    def fd_scale(self,ix):
        res=minimize_scalar(self.loss,args=(ix,),bounds=BOUNDS,method='bounded',options={'xatol':1e-8})
        require(res.success and np.isfinite(res.fun),'Bounded CFG Fréchet fit failed')
        return float(min([BASE,*BOUNDS,res.x],key=lambda g:self.loss(g,ix)))

    def fit(self):
        steps=len(self.d2)
        return dict(stock=[BASE]*steps,
                    mse_global=[float(np.clip(self.dy.sum()/self.d2.sum(),*BOUNDS))]*steps,
                    mse_step=np.clip(self.dy/self.d2,*BOUNDS).tolist(),
                    fd_global=[self.fd_scale(slice(None))]*steps,
                    fd_step=[self.fd_scale(slice(i,i+1)) for i in range(steps)])


def realized_stats(prompts,schedules,*,heldout):
    """Keep prompt moment blocks for pooled FDs and whole-prompt deletions."""
    moments,paired,branches_out={}, {}, []
    def add(key,a,b):
        paired.setdefault(key,[]).append((a.double()-b.double()).square().mean((1,2)).numpy())
    for fields in prompts:
        draws=CALLS if heldout else CALLS[:1]
        inputs={a:branches(fields[a]) for a in ('teacher',*draws)}
        target=guided(*inputs['teacher'],BASE)
        x={}
        for a,(u,d) in inputs.items():
            for k,g in schedules.items():
                x[a+'/'+k]=guided(u,d,g)
            if heldout:
                for name,v in [('difference',d),('uncond',u),('cond',fields[a].permute(0,1,3,4,2).flatten(2,3)[:,1].float())]:
                    x[a+'/'+name]=v
        for key,mat in x.items():
            moments.setdefault(key,[]).append(fd.batch_moments(mat))
        for a in draws:
            for k in schedules:
                key=a+'/'+k
                add(key,x[key],target)
                if heldout and k!='stock':
                    add(key+'/matched',x[key],x['teacher/'+k])
            if heldout:
                for name in ('difference','uncond','cond'):
                    key=a+'/'+name
                    add(key,x[key],x['teacher/'+name])
        if heldout:
            for k in schedules:
                if k!='stock':
                    add('teacher/'+k,x['teacher/'+k],target)
            parts={}
            tu,td=inputs['teacher']
            for a in draws:
                u,d=inputs[a]
                du=u.double()-tu.double()
                dd=d.double()-td.double()
                components=dict(unconditional=du.square(),scaled_difference=(BASE*dd).square(),
                                cross=2*BASE*du*dd)
                parts[a]={k:v.mean((1,2)).numpy() for k,v in components.items()}
            branches_out.append(parts)
    return moments,paired,branches_out


def evaluate_metric(gauss,loss,*,only=None,drop=None):
    if only is not None:
        m,c=gauss[0][only]
        t,y=gauss[1][only]
    else:
        m,c=fd.merge_moments(gauss[0],drop)
        t,y=fd.merge_moments(gauss[1],drop)
    fdvals=np.asarray([[v['fd'],v['mean'],v['covariance']] for v in (fd.gaussian_fd(*args) for args in zip(m,c,t,y,strict=True))])
    if only is not None:
        mse=loss[only]
    else:
        mse=np.mean([a for i,a in enumerate(loss) if i!=drop],0)
    step=dict(fd=fdvals[:,0].tolist(),mean=fdvals[:,1].tolist(),covariance=fdvals[:,2].tolist(),mse=mse.tolist())
    return dict(by_step=step,average={k:float(np.mean(v)) for k,v in step.items()})


def summarize(metrics,*,heldout):
    moments,paired,parts=metrics
    out={}
    for key,mse in paired.items():
        a,k,*matched=key.split('/')
        source=a+'/'+k
        target='teacher/'+(k if matched or k in ('uncond','cond','difference') else 'stock')
        gauss=(moments[source],moments[target])
        full=evaluate_metric(gauss,mse)
        if heldout and a in CALLS and k not in ('uncond','cond','difference') and not matched:
            full['per_prompt']=[evaluate_metric(gauss,mse,only=i)['average'] for i in range(len(mse))]
            full['delete_prompt']=[evaluate_metric(gauss,mse,drop=i)['average'] for i in range(len(mse))]
        if heldout and k=='difference':
            full['native_variance_per_channel']=float(np.trace(fd.merge_moments(moments[source])[1],axis1=-2,axis2=-1).mean()/moments[source][0][0].shape[-1])
            full['teacher_variance_per_channel']=float(np.trace(fd.merge_moments(moments[target])[1],axis1=-2,axis2=-1).mean()/moments[target][0][0].shape[-1])
        out[key]=full
    decomposition={}
    if heldout:
        for a in CALLS:
            d={k:np.stack([p[a][k] for p in parts]).mean(0) for k in parts[0][a]}
            rounded=np.asarray(out[a+'/stock']['by_step']['mse'])
            require(np.allclose(rounded,sum(d.values()),atol=1e-7,rtol=1e-6),'Baseline guided MSE decomposition fails FP32 check')
            decomposition[a]=dict(by_step={k:v.tolist() for k,v in d.items()},average={k:float(v.mean()) for k,v in d.items()},
                                  max_rounding_residual=float(np.max(np.abs(rounded-sum(d.values())))))
    return out,decomposition


def compare(out,schedules):
    effects={}
    for a in CALLS:
        old=out[a+'/stock']
        for k in schedules:
            if k=='stock':
                continue
            now=out[a+'/'+k]
            summary={}
            for metric in ['fd','mse']:
                delta=now['average'][metric]-old['average'][metric]
                steps=np.array(now['by_step'][metric])-old['by_step'][metric]
                prompts=[x[metric]-s[metric] for x,s in zip(now['per_prompt'],old['per_prompt'],strict=True)]
                deleted=[x[metric]-s[metric] for x,s in zip(now['delete_prompt'],old['delete_prompt'],strict=True)]
                summary[metric]=dict(delta=delta,removed_fraction=-delta/old['average'][metric],by_step=steps.tolist(),
                    improved_steps=int((steps<0).sum()),per_prompt=prompts,improved_prompts=sum(z<0 for z in prompts),
                    delete_one_prompt=deleted,negative_deletes=sum(z<0 for z in deleted))
            effects[a+'/'+k]=summary
    return effects


def run(check):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.get_num_threads()<=2 and digest(OUT/'design.json')==DESIGN,
            'Use registered CPU-only CFG experiment')
    require(not check or (OUT/'result.json').is_file(),'Missing completed CFG result')
    cls=pipeline_class('sana')
    require(digest(Path(inspect.getfile(cls)))==PIPELINE,'Different SANA eager guidance implementation')
    rows,_,binding=ls.sources()
    require(binding['capture_sha256']==CAPTURE and read(ls.OUT/'binding.json')==binding,'Different same-input captures')
    train=[ls.load_row(r,binding) for r in rows[:8]]
    inputs=[packed_stats(*branches(f['native']),guided(*branches(f['teacher']),BASE)) for f in train]
    obj=TrainingObjective(inputs)
    schedules=obj.fit()
    training,_=summarize(realized_stats(train,schedules,heldout=False),heldout=False)
    checks={}
    for k,g in schedules.items():
        continuous=np.mean([obj.loss(v,slice(i,i+1)) for i,v in enumerate(g)])
        actual=training['native/'+k]['average']['fd']
        checks[k]=dict(continuous_fd=continuous,realized_fp32_fd=actual,absolute_difference=abs(continuous-actual))
        require(np.isclose(continuous,actual,rtol=1e-5,atol=1e-7),'FP32 deployment and moment fit disagree')
    freeze(OUT/'fit.json',dict(design=DESIGN,driver=digest(Path(__file__)),pipeline=PIPELINE,capture=CAPTURE,fit=binding['fit'],
                               schedules=schedules,bounds=list(BOUNDS),checks=checks,realized_train=training))
    del train
    held=[ls.load_row(r,binding) for r in rows[8:]]
    require([r['id'] for r in rows[8:]]==binding['heldout'],'Wrong CFG validation population')
    full,decomp=summarize(realized_stats(held,schedules,heldout=True),heldout=True)
    effects=compare(full,schedules)
    prev=read(fd.OUT/'result.json')
    historical=prev['full_gaussian']['full_rounded/guided']
    require(prev['capture_sha256']==CAPTURE and prev['heldout']==binding['heldout'] and
            np.isclose(historical['stock']['average']['fd'],full['native/stock']['average']['fd'],rtol=1e-9,atol=1e-10),
            'Different frozen static-head population or FD baseline')
    result=dict(status='measured_cpu',capture=CAPTURE,design=DESIGN,fit_sha256=digest(OUT/'fit.json'),
                heldout=binding['heldout'],timesteps=prev['timesteps'],baseline_decomposition=decomp,measures=full,
                effects=effects,existing_whole_field_rounded_heads={a:historical[a]['average'] for a in ('stock','ls','moment')},
                static_head_source=digest(fd.OUT/'result.json'))
    freeze(OUT/'result.json',result)
    print(json.dumps({k:{m:v['delta'] for m,v in e.items()} for k,e in effects.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.cfg.lock').open('a+b') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(p.parse_args().check)
