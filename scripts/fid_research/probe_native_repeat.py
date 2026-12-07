"""Isolate first-step variation in the fused SANA NVFP4 path. Diagnostic only."""
import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import importlib.metadata
import json
from pathlib import Path
from unittest.mock import patch

import torch
from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.runtime import ROOT, generate_one, load_pipeline, replace_layers
from run_experiments import state_fingerprint


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sample(t):
    # Span both CFG halves, including first/last logical row and channel.
    x = t.detach().reshape(-1, t.shape[-1])
    def indices(n, count):
        return torch.linspace(0, n-1, min(n,count), device=x.device).long()
    rows, cols = indices(len(x), 32), indices(x.shape[1], 64)
    # Indexing is implemented for byte storage even when the original scale is E4M3.
    if x.dtype == torch.float8_e4m3fn:
        values = x.view(torch.uint8)[rows[:,None], cols].view(torch.float8_e4m3fn)
    else:
        values = x[rows[:,None], cols]
    return values.cpu()


def difference(a,b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError('Attempted comparison of unlike tensors')
    ab, bb = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    x,y = a.double(),b.double()
    finite = x.isfinite() & y.isfinite()
    d = torch.where(finite, x-y, 0.)
    n = int(finite.sum())
    changed = (ab!=bb).reshape(a.numel(), a.element_size()).any(1).sum()
    return dict(shape=list(a.shape), dtype=str(a.dtype), bit_exact=not bool(changed),
                differing_elements=int(changed), nonfinite_pairs=a.numel()-n,
                max_abs_finite=float(d.abs().max()) if n else None,
                rmse_finite=float(d.square().sum().div(n).sqrt()) if n else None)


class Trace:
    def __init__(self, modules, reference=None, replay=False, capture_id=None):
        self.modules, self.reference, self.replay = modules, reference, replay
        self.capture_id, self.fixed_input = capture_id, None
        self.calls, self.hidden = [], []

    def __enter__(self):
        self.stack = ExitStack()
        for name, module in self.modules.items():
            q = module.quantize
            def quantize(x, *args, _name=name, _q=q, **kwargs):
                i = len(self.calls)
                if self.reference is not None and (i >= len(self.reference.calls) or self.reference.calls[i]['name'] != _name):
                    raise ValueError(f'Different native call order at call {i}, {_name}')
                codes, scales, hidden = _q(x, *args, **kwargs)
                self.calls.append(dict(name=_name, input_shape=list(x.shape), input=sample(x), codes=sample(codes),
                                       scales=sample(scales), down=sample(hidden)))
                if self.reference is None:
                    self.hidden.append(hidden.detach().clone())
                if i == self.capture_id:
                    self.fixed_input = x.detach().clone()
                if self.replay:
                    baseline = self.reference.hidden[i]
                    if (baseline.shape != hidden.shape or baseline.dtype != hidden.dtype or baseline.device != hidden.device):
                        raise ValueError(f'Incompatible replay buffer at call {i}')
                    hidden = baseline
                return codes, scales, hidden
            self.stack.enter_context(patch.object(module,'quantize',quantize))
            def output(_m, _args, out, _name=name):
                current = self.calls[-1]
                if current['name'] != _name or 'output' in current:
                    raise RuntimeError('Unexpected nested or repeated native forward')
                current['output'] = sample(out)
            hook = module.register_forward_hook(output)
            self.stack.callback(hook.remove)
        return self

    def __exit__(self,*args):
        return self.stack.__exit__(*args)


def compare_trace(reference,repeat):
    if len(reference.calls) != len(repeat.calls):
        raise ValueError('Different native call count')
    result=[]
    for i,(a,b) in enumerate(zip(reference.calls,repeat.calls)):
        if (a['name'],a['input_shape']) != (b['name'],b['input_shape']):
            raise ValueError('Mismatched native call identity')
        result.append(dict(call=i, module=a['name'], input_shape=a['input_shape'],
                           sampled={k:difference(a[k],b[k]) for k in ('input','codes','scales','down','output')}))
    return result


def identify(changes):
    for c in changes:
        sampled=c['sampled']
        if sampled['input']['bit_exact'] and any(not sampled[k]['bit_exact'] for k in ('down','codes','scales','output')):
            return c['call'], 'earliest sampled equal input with observed stage/output change'
    for c in changes:
        if not c['sampled']['output']['bit_exact']:
            return c['call'], 'earliest sampled output change; input may already differ'
    return 0, 'no sampled output difference; first call used as fixed-input control'


class FirstStepComplete(Exception):
    pass


def first_step(pipe, row, resolution, steps, trace=None):
    result={}
    def raw_prediction(_m,_args,output):
        value=output[0] if isinstance(output,tuple) else output.sample
        result['raw_prediction']=value.detach().clone()
    original=pipe.scheduler.step
    @wraps(original)
    def stop(model_output,timestep,sample,*args,**kwargs):
        result.update(initial=sample.detach().clone(), timestep=float(timestep), prediction=model_output.detach().clone())
        raise FirstStepComplete
    with ExitStack() as stack:
        if trace:stack.enter_context(trace)
        stack.enter_context(patch.object(pipe.scheduler,'step',stop))
        hook=pipe.transformer.register_forward_hook(raw_prediction)
        stack.callback(hook.remove)
        try:
            generate_one(pipe,'sana',row,resolution,steps)
        except FirstStepComplete:
            pass
        else:
            raise RuntimeError('Missing first scheduler invocation')
    return result


def fixed_input(module,x):
    def compute(values):
        out=torch.empty(x.shape[0],module.out_features,dtype=x.dtype,device=x.device)
        return module.forward_quant(*values, output=out)
    baseline=module.quantize(x)
    observed=module.quantize(x)
    y=compute(baseline)
    tests={'fresh_all':compute(observed), 'frozen_all_repeat1':compute(baseline), 'frozen_all_repeat2':compute(baseline),
           'only_lowrank_changed':compute((baseline[0],baseline[1],observed[2])),
           'only_fp4_codes_scales_changed':compute((observed[0],observed[1],baseline[2]))}
    return dict(input_shape=list(x.shape), packed_comparisons={key:difference(a,b) for key,a,b in zip(
        ('codes','scales','lowrank_fp32'),baseline,observed)},
        logical_output_comparisons={key:difference(y,out) for key,out in tests.items()})


def step_diff(a,b):
    if a['timestep'] != b['timestep'] or not difference(a['initial'],b['initial'])['bit_exact']:
        raise ValueError('Initial latent or timestep changed')
    return {k:difference(a[k],b[k]) for k in ('raw_prediction','prediction')}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/sana/native_repeat_first_step.json')
    p.add_argument('--index',type=int,default=0)
    a=p.parse_args();torch.set_num_threads(4);exclusive()
    from nunchaku.models.linear import SVDQW4A4Linear
    config_path=ROOT/'results/sana/search1024/svd_iter_r32/config.json'
    cfg=json.loads(config_path.read_text())
    if cfg['execution_kind']!='native' or state_fingerprint(cfg['state_dir'])!=cfg['state_fingerprint']:
        raise RuntimeError('Native baseline changed')
    for name,digest in cfg['runtime_sha256'].items():
        if sha(ROOT/'src/blackwell_quant'/name)!=digest:raise RuntimeError(f'Runtime changed: {name}')
    manifest=ROOT/'artifacts/data/search.json'
    row=load_manifest(manifest)[a.index]
    pipe=load_pipeline('sana');replace_layers(pipe.transformer,cfg['state_dir'],'native')
    modules={n:m for n,m in pipe.transformer.named_modules() if isinstance(m,SVDQW4A4Linear)}
    if len(modules)!=200 or any(m.precision!='nvfp4' or m.rank!=32 for m in modules.values()):
        raise ValueError('Expected 200 native rank32 SANA layers')
    def run(trace=None):return first_step(pipe,row,cfg['resolution'],cfg['denoising_steps'],trace)
    # Uninstrumented native forwards check whether hooks change the repeat phenomenon.
    untouched_a,untouched_b=run(),run()
    ref=Trace(modules); step_a=run(ref)
    rep=Trace(modules,ref); step_b=run(rep)
    changes=compare_trace(ref,rep); selected,why=identify(changes)
    replay=Trace(modules,ref,replay=True,capture_id=selected); step_c=run(replay)
    replay_changes=compare_trace(ref,replay)
    if len(set(r['name'] for r in ref.calls))!=len(modules) or len(ref.hidden)!=len(ref.calls):
        raise RuntimeError('Incomplete per-call native low-rank cache')
    fixed=fixed_input(modules[ref.calls[selected]['name']],replay.fixed_input)
    result=dict(model='sana', source_config_sha256=sha(config_path), state_fingerprint=cfg['state_fingerprint'],
                script_sha256=sha(Path(__file__)), torch=str(torch.__version__), nunchaku=importlib.metadata.version('nunchaku'),
                gpu=torch.cuda.get_device_name(), search_manifest_sha256=sha(manifest), prompt=row,
                timestep=step_a['timestep'], denoiser_evaluations_per_pass=1,
                initial_latents_exact_across_comparisons=True, native_call_count=len(ref.calls),
                cache_bytes=sum(t.numel()*t.element_size() for t in ref.hidden),
                uninstrumented_repeats=step_diff(untouched_a,untouched_b), instrumented_repeats=step_diff(step_a,step_b),
                frozen_lowrank_replay=step_diff(step_a,step_c), reference_vs_uninstrumented=step_diff(step_a,untouched_a),
                selected_fixed_input_call=selected, selected_module=ref.calls[selected]['name'], selection_reason=why,
                fixed_input=fixed, repeat_call_trace=changes, replay_call_trace=replay_changes,
                scope='every original quantize and FP4 GEMM executes; replay replaces only packed float32 down activation at every native call. Layer traces sample 32 uniformly spaced flattened rows x 64 channels; fixed-input and denoiser comparisons are full tensors.')
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_write_text(a.output,json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('native_call_count','selected_module','uninstrumented_repeats','instrumented_repeats','frozen_lowrank_replay','fixed_input')}),flush=True)


if __name__=='__main__':main()
