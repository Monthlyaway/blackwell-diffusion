"""Fit the deployed SANA terminal-velocity blend with two paired-prefix MJHQ image-FID panels."""
import argparse
import fcntl
from hashlib import sha256
import inspect
from pathlib import Path
from uuid import UUID, uuid4

from diffusers import DPMSolverMultistepScheduler
import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.research.sana_terminal_blend import blend_velocity
from blackwell_quant.runtime import pipeline_class
import sana_blend_image_replay as replay
import sana_midpoint_image_fid as midpoint
import sana_public_velocity_fid as head
from verify_deployment_table import gaussian_fid

ROOT, study = head.ROOT, head.study
OUT = ROOT / 'results/sana/terminal_blend_image_fid_v1'
SOURCE = ROOT / 'results/sana/terminal_velocity_blend_v1/design.json'
SEARCH = ROOT / 'results/fid_protocol/search400.json'
PASSES = ('search-a','search-b')
WEIGHTS = dict(stock=0., minus_half=-.5, quarter=.25, half=.5, one=1.)
ARMS = tuple(WEIGHTS)
read, digest, freeze, require, objhash = head.read, head.digest, head.freeze, head.require, head.objhash


def register():
    baseline = midpoint.OUT/'protocol.json'
    require(digest(baseline) == '2ccbdfe6bd5733d153439ad0d89d9edb6c838f43ca7610abfb80b4453ac58980',
            'Changed native SANA hardware and cohort registration')
    env = read(baseline)
    mechanism = read(SOURCE)['design']
    require(mechanism['grid'] == list(WEIGHTS.values()) and mechanism['native'] == env['stock_transformer'],
            'Different native release or registered grid')
    panels, _, _ = midpoint.panels(env,mechanism)
    search = panels['search']
    require(digest(SEARCH) == env['search']['manifest_sha256'] and env['scorer'] == study.policy()
            and env['settings'] == dict(steps=20,resolution=1024,guidance=4.5,batch_size=1)
            and env['stock_transformer'] == head.stock.release_identity() and env['wheel'] == head.fit.cap.repeat.wheel()
            and env['pipeline_sha256'] == digest(Path(inspect.getfile(pipeline_class('sana'))))
            and all(digest(ROOT/name)==h for name,h in env['bf16_and_shared_assets'].items()), 'Changed physical runtime')
    base = DPMSolverMultistepScheduler.from_pretrained(ROOT/'artifacts/models/sana',subfolder='scheduler')
    base.set_timesteps(20)
    require(base.timesteps.tolist()==env['timesteps'] and base.sigmas.tolist()==env['sigmas'], 'Changed live sigma grid')
    spec = {k:env[k] for k in ('settings','tf32','scorer','wheel','stock_transformer','stock_head_words','encoder',
                                'native_projections','total_projections','pipeline_sha256','bf16_and_shared_assets',
                                'bf16_transformer','timesteps','sigmas','smoke_row','search','confirm')}
    spec.update(weights=WEIGHTS,arms=list(ARMS),search_protocol_source=digest(baseline),mechanism_design=digest(SOURCE),
                pass_order_sha256={p:objhash(head.orders(search,list(ARMS),'masked-kv/'+p)) for p in PASSES},
                selection='Minimum arithmetic mean of pass A and B full 400-generated / 400-matched-reference CleanFID. Exact ties use registered arm order. Also retain best nonstock. All runs use original released native SANA and fixed 4.5 CFG.',
                sampling='Each prompt uses one ordinary 20-step pipeline call per process. Retain the two last guided FP32 velocities, terminal input and solver state until all candidates are written. From the same prefix, change only the final flow. A second zero decode must match both the native stock latent and stock RGB. One complete pass has one native generation process.',
                cost='800 full native trajectories across two processes. Each of the 800 original pipeline images has five additional terminal VAE decodes, including zero for the RGB control. Each pass scores 2000 generated PNGs. No search latency measurements.',
                confirmation='Freeze winner and best nonstock before starting held-out ordinary deployment. The search and confirmation cohorts have disjoint IDs, normalized prompts and JPEGs. QDiff is mechanism data only.')
    path = OUT/'protocol.json'
    if not path.is_file():
        require(not any((OUT/k).exists() for k in (*PASSES,'smoke.json','confirm','selection.json')),
                'Register search before generation')
    freeze(path,spec)
    return search,spec


def bind():
    functions = (blend_velocity, replay.render_row, midpoint.prepare_device, study.measure, study.policy, study.fid_terms,
                 study.generate_one, ImageEvaluator, head.panels.embeddings, head.stock.load_public,
                 head.fit.cap.repeat.wheel, head.store_result, head.orders, head.process_id, gaussian_fid,
                 DPMSolverMultistepScheduler, pipeline_class('sana'))
    files = {Path(__file__).resolve(), *(Path(inspect.getfile(f)).resolve() for f in functions)}
    path = OUT/'implementation.json'
    require(path.exists() or not any((OUT/p).exists() for p in (*PASSES,'smoke.json')),
            'Search code must bind before image generation')
    freeze(path,dict(protocol=digest(OUT/'protocol.json'),source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files}))
    return digest(path)


def native_pipe(spec):
    pipe = head.stock.load_public()
    require(head.word_ids(pipe.transformer.proj_out.state_dict())==spec['stock_head_words']
            and type(pipe) is pipeline_class('sana') and pipe.transformer.config.timestep_scale==1.
            and pipe.transformer.config.in_channels==pipe.transformer.config.out_channels==32,
            'Different native SANA, channel configuration or output head')
    return pipe


class PairedImages:
    def __init__(self, pipe, stage, folder, run, spec, order):
        self.pipe, self.folder, self.run, self.spec, self.order = pipe, folder, run, spec, order
        self.stage, self.id, self.active = stage, None, None
        self.remaining = {}

    def activate(self, arm):
        self.active = arm

    def image(self, arm, row):
        require(arm == self.active, 'Different requested candidate')
        if row['id'] != self.id:
            require(not self.remaining, 'Incomplete prior row')
            order = self.order[row['id']]
            images, trace = replay.render_row(self.pipe,row,order,WEIGHTS,self.spec)
            freeze(self.folder/'observed'/(row['filename']+'.json'),
                   dict(run=self.run,stage=self.stage,id=row['id'],seed=row['seed'],order=order,trace=trace))
            self.id, self.remaining = row['id'], images
        require(arm in self.remaining, 'Repeated output or missing paired suffix')
        return self.remaining.pop(arm)


def validate_trace(trace, spec, *, deployed=False):
    dig = lambda h: isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h)
    require(trace['timesteps']==spec['timesteps'] and trace['sigmas']==spec['sigmas']
            and trace['denoiser_timesteps']==[[t,t] for t in spec['timesteps']] and trace['solver_orders']==[1]+[2]*18+[1]
            and set(trace['inputs'])=={'previous_velocity','current_velocity','terminal_input'}
            and set(trace['latent_sha256'])==set(trace['rgb_sha256'])==set(ARMS)
            and all(dig(h) for field in ('inputs','latent_sha256','rgb_sha256') for h in trace[field].values())
            and trace['stock_latent_sha256']==trace['latent_sha256']['stock']
            and trace['deployed_latent_sha256']==(trace['latent_sha256'] if deployed else {})
            and trace['stock_rgb_sha256']==trace['rgb_sha256']['stock'], 'Wrong trajectory or zero-control observation')


def audit_rows(folder, stage, rows, order, run, spec):
    hashes=[]
    for row in rows:
        p=folder/'observed'/(row['filename']+'.json')
        saved=read(p)
        require(saved['id']==row['id'] and saved['seed']==row['seed'] and saved['run']==run
                and saved['stage']==stage and saved['order']==order[row['id']], 'Unmatched replayed prompt')
        trace=saved['trace']
        validate_trace(trace,spec)
        for arm in ARMS:
            with Image.open(folder/'images'/arm/(row['filename']+'.png')) as im:
                require(im.mode=='RGB' and im.size==(1024,1024) and sha256(im.tobytes()).hexdigest()==trace['rgb_sha256'][arm],
                        'PNG differs from observed suffix')
        hashes.append(digest(p))
    return objhash(hashes)


def smoke(spec):
    path=OUT/'smoke.json'
    row=spec['smoke_row']
    if path.exists():
        rec=read(path)
        require(rec['protocol']==digest(OUT/'protocol.json') and rec['implementation']==bind()
                and rec['row']==row and rec['weights']==WEIGHTS, 'Different smoke run')
        validate_trace(rec['trace'],spec,deployed=True)
        return
    midpoint.prepare_device()
    emb=head.panels.embeddings([row],encode=True)
    _,trace=replay.render_row(native_pipe(spec),row,list(ARMS),WEIGHTS,spec,check_deployment=True)
    validate_trace(trace,spec,deployed=True)
    freeze(path,dict(protocol=digest(OUT/'protocol.json'),implementation=bind(),row=row,embeddings=emb,
                     process=head.process_id(),gpu=torch.cuda.get_device_name(),weights=WEIGHTS,trace=trace))


def measure(stage, rows, spec, *, verify):
    complete = OUT/stage/'completion.json'
    live = not complete.exists()
    require(not verify or not live, 'Missing completed pass')
    require((OUT/'smoke.json').is_file(), 'Verify native stock RGB replay on hardware before search')
    smoke(spec)
    attempt = uuid4().hex if live else read(complete)['attempt']
    require(UUID(attempt).hex==attempt, 'Incorrect attempt identifier')
    folder = OUT/stage/'attempts'/attempt/stage
    if live:
        midpoint.prepare_device()
    embeddings=head.panels.embeddings(rows,encode=live)
    binding=OUT/'search_embeddings.json'
    require(live or binding.exists(), 'Missing binding for search embeddings')
    freeze(binding,dict(ordered_rows=spec['search']['ordered_rows_sha256'],encoder=spec['encoder'],ordered_embeddings_sha256=embeddings))
    execution=folder/'execution.json'
    require(live or execution.exists(), 'Missing generation process record')
    process=head.process_id() if live else read(execution)['process']
    require(isinstance(process,list) and len(process)==3, 'Malformed process identity')
    order=head.orders(rows,list(ARMS),'masked-kv/'+stage)
    require(objhash(order)==spec['pass_order_sha256'][stage], 'Different candidate decode order')
    freeze(execution,dict(protocol=digest(OUT/'protocol.json'),implementation=bind(),stage=stage,attempt=attempt,
           process=process,weights=WEIGHTS,release=spec['stock_transformer'],scorer=spec['scorer'],
           manifest=spec['search']['manifest_sha256'],ordered_rows=spec['search']['ordered_rows_sha256'],
           embeddings=embeddings,order_sha256=objhash(order),smoke_sha256=digest(OUT/'smoke.json')))
    run=digest(execution)
    dep=PairedImages(native_pipe(spec),stage,folder,run,spec,order) if live else None
    banks,ordinary=study.measure(folder,rows,list(ARMS),run,spec['scorer'],dep)
    require(ordinary['order_sha256']==objhash(order) and ordinary['n']==len(rows)==400
            and (dep is None or not dep.remaining), 'Incomplete terminal search')
    observed=audit_rows(folder,stage,rows,order,run,spec)
    independent={a:gaussian_fid(banks[a],banks['reference']) for a in ARMS}
    head.verify_numbers(independent,{a:ordinary['scores'][a]['fid'] for a in ARMS})
    head.store_result(complete,dict(attempt=attempt,run=run,ordinary=ordinary,process=process,observed_sha256=observed,
                                   independent_fid=independent,full_native_trajectories=400,scored_images=2000,
                                   decoder_calls_including_zero_check=2400,embeddings=embeddings))
    return banks,read(complete)


def decisions(pass_fids):
    require(tuple(pass_fids)==PASSES and all(set(s)==set(ARMS) and all(np.isfinite(list(s.values()))) for s in pass_fids.values()),
            'Incomplete or nonfinite search FIDs')
    mean={a:float(np.mean([pass_fids[p][a] for p in PASSES])) for a in ARMS}
    winner=min(ARMS,key=mean.__getitem__)
    nonstock=min(ARMS[1:],key=mean.__getitem__)
    return dict(winner=winner,nonstock=nonstock,winner_alpha=WEIGHTS[winner],nonstock_alpha=WEIGHTS[nonstock],
                fids={**pass_fids,'mean':mean})


def select(rows,spec):
    path=OUT/'selection.json'
    require(path.exists() or not (OUT/'confirm').exists(), 'Choose the schedule before opening the holdout')
    sessions={}
    fids={}
    processes={}
    previous=None
    for p in PASSES:
        banks,rec=measure(p,rows,spec,verify=True)
        sessions[p]=digest(OUT/p/'completion.json')
        fids[p]=rec['independent_fid']
        processes[p]=rec['process']
        if previous is not None:
            prior,real=previous
            require(prior['process']!=rec['process'] and prior['embeddings']==rec['embeddings']
                    and np.array_equal(real,banks['reference']), 'Different reference or shared generation process')
        previous=rec,banks['reference']
    head.store_result(path,dict(**decisions(fids),protocol_sha256=digest(OUT/'protocol.json'),implementation=bind(),
                                sessions=sessions,processes=processes,prompts=len(rows),fresh_images=4000,full_native_trajectories=800))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','smoke',*PASSES,'select','verify'))
    stage=parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.search.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,spec=register()
        bind()
        if stage=='prepare':
            return
        if stage=='smoke':
            smoke(spec)
        elif stage in PASSES:
            if stage==PASSES[1]:
                require((OUT/PASSES[0]/'completion.json').exists(),'Finish the first fresh process before starting the second')
            measure(stage,rows,spec,verify=False)
        else:
            if stage=='verify':
                require((OUT/'selection.json').is_file(),'Expected previously frozen selection')
            select(rows,spec)
            if stage=='verify':
                from atomic_metadata import atomic_write_text
                path=OUT/'selection.json'
                atomic_write_text(OUT/'selection.verified.sha256',digest(path)+'  '+str(path.relative_to(ROOT))+'\n')


if __name__=='__main__':
    main()
