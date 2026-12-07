"""Evaluate the terminal-FID winner against three controls in ordinary FLUX.1-schnell inference."""
import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from blackwell_quant.runtime import encode_manifest, encoder_cache_key
from compare_flux_supervisors import label, read
from flux_terminal_panel import BASE, OUT, PARENT, ROLES, register, require
from pixart_kv_fid_search import benchmark, exclusive, measure, policy, timing_order, validate_timing
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from search_fid_features import ROOT, digest
from search_flux_gains import Campaign, optimize, save

FIT = OUT / 'fit'
FOLDER = OUT / 'ordinary'
ARM_ORDER = list(ROLES)


def bind():
    spec, _, rows = register()
    code = [Path(__file__), *(Path(__file__).with_name(n) for n in
            ('flux_terminal_native.py', 'flux_terminal_fit.py', 'flux_terminal_panel.py', 'search_flux_gains.py',
             'pixart_kv_fid_search.py', 'pixart_last_step_paired2000.py', 'confirm_pixart_terminal.py',
             'pixart_scope_baselines400.py')), ROOT/'scripts/search_fid_features.py']
    binding = dict(protocol_sha256=digest(OUT/'protocol.json'), fit_implementation_sha256=digest(FIT/'implementation.json'),
                   source_sha256={str(p.relative_to(ROOT)):digest(p) for p in code},
                   manifest_sha256=spec['manifest_sha256']['confirm'], ordered_rows_sha256=spec['ordered_rows_sha256']['confirm'],
                   reference_sha256=spec['confirm_reference_sha256'], delete_groups=spec['confirm_groups_sha256'],
                   scoring=policy(), roles=list(ROLES))
    file = OUT/'confirm_implementation.json'
    require(file.is_file() or not any((OUT/p).exists() for p in ('ordinary','confirm_selection.json','confirmation.json','completion.json')),
            'Register before rendering the confirmation')
    save(file,binding,immutable=True)
    return spec, rows, binding


def selected_point(result, spec, bindrec):
    require(result['protocol_sha256'] == bindrec['protocol_sha256'] and
            result['implementation_sha256'] == bindrec['fit_implementation_sha256'] and
            result['manifest_sha256'] == spec['manifest_sha256']['search'], 'Different FLUX training execution')
    scores = result['fid']
    visits = []
    def score(p):
        name = label(p)
        fid = scores[name]
        require(np.isfinite(fid), 'Nonfinite terminal training score')
        visits.append(name)
        return dict(fid=fid)
    selected, _ = optimize(score, 2, .0625, lambda *_: None)
    require(selected == result['selected'] and set(visits) == set(scores) == set(result['physical'])
            and len(visits) == len(scores), 'Winner does not follow the two physical FID rounds')
    for sig in result['physical'].values():
        require(isinstance(sig,str) and len(sig) == 64 and all(c in '0123456789abcdef' for c in sig),
                'Invalid training weight fingerprint')
    return selected


class Deployments:
    def __init__(self, selected, static):
        from flux_terminal_native import TerminalFlux
        cfg = read(PARENT/'design.json')
        args = SimpleNamespace(model='schnell', output=OUT)
        self.custom = Campaign(args,cfg,cfg['source'],'custom')
        self.official = Campaign(args,cfg,cfg['source'],'official')
        self.terminal = TerminalFlux(self.custom)
        self.selected, self.static = tuple(selected), tuple(static)
        self.terminal.prepare([BASE,self.selected,self.static])
        self.physical = dict(unit=self.terminal.fingerprint(BASE), terminal=self.terminal.fingerprint(self.selected),
                             static=self.terminal.static_fingerprint(self.static))
        # The released checkpoint has independent residual weights. Bind that file in addition to its rank32 tensors.
        official = TerminalFlux(self.official)
        official.prepare([BASE])
        self.physical['official'] = official.fingerprint(BASE)
        self.current, self.custom_base = None, BASE

    def activate(self, arm):
        require(arm in ROLES, 'Unknown schnell deployment')
        target = self.static if arm == 'static' else BASE
        if arm != 'official' and self.custom_base != target:
            self.custom.apply(target)
            self.custom_base = target
        self.current = arm

    def image(self, arm, row):
        require(self.current == arm, 'Incorrect active FLUX control')
        if arm == 'terminal':
            return self.terminal.ordinary(row,self.selected)
        return (self.official if arm == 'official' else self.custom).image(row)


def qualifies(scores, seconds):
    require(set(scores) == set(seconds) == set(ROLES) and all(np.isfinite(v['fid']) for v in scores.values())
            and all(np.isfinite(s) and s > 0 for s in seconds.values()), 'Invalid ordinary FID/latency')
    return bool(scores['terminal']['fid'] < min(scores[k]['fid'] for k in ('unit','static','official')) and
                seconds['terminal'] <= 1.05 * min(seconds[k] for k in ('unit','official')))


def verify_metadata(ex, identity, rows, decision, model):
    require({k:ex[k] for k in identity} == identity and ex['cuda_capability'] == [12,0] and
            '5090' in ex['gpu'] and ex['physical']['terminal'] == decision['physical'] and
            set(ex['physical']) == set(ROLES) and ex['checkpoint_sha256'] == model['source']['official']['native_checkpoint_sha256']
            and ex['svd_fingerprint'] == model['source']['custom']['state_fingerprint'], 'Wrong FLUX weights or execution')
    directory = ROOT/'artifacts/embeddings/flux'
    require(ex['embeddings_sha256'] == objhash([digest(directory/(encoder_cache_key(r)+'.pt')) for r in rows]),
            'Different FLUX text embedding bank')


def run(stage):
    spec, rows, bindrec = bind()
    if stage == 'prepare':
        return
    parent = read(FIT/'selection.json')
    point = selected_point(parent,spec,bindrec)
    decision = dict(advance=tuple(point) != BASE, selected=point, static=spec['static_winner'],
                    physical=parent['physical'][label(point)], search_fid=parent['fid'][label(point)],
                    fit_selection_sha256=digest(FIT/'selection.json'), implementation_sha256=digest(OUT/'confirm_implementation.json'))
    save(OUT/'confirm_selection.json',decision,immutable=True)
    if not decision['advance']:
        require(not FOLDER.exists(), 'Unexpected ordinary rows for unit selection')
        save(OUT/'completion.json',dict(status='closed_unit', n=0, advance=False,
             confirm_selection_sha256=digest(OUT/'confirm_selection.json')),immutable=True)
        return
    model = read(PARENT/'design.json')
    identity = dict(selection_sha256=digest(OUT/'confirm_selection.json'), protocol_sha256=bindrec['protocol_sha256'],
                    ordered_rows_sha256=spec['ordered_rows_sha256']['confirm'], reference_sha256=spec['confirm_reference_sha256'],
                    manifest_sha256=spec['manifest_sha256']['confirm'], scorer=bindrec['scoring'], generation_tf32=spec['generation_tf32'],
                    arms=ARM_ORDER, calls=dict(unit=[1,1,1,1], terminal=['unit','unit','unit','winner'],
                                              static=['static']*4, official=['official']*4))
    file = FOLDER/'execution.json'
    replay = stage == 'verify' or (OUT/'confirmation.json').is_file()
    live = None
    if not replay:
        exclusive()
        torch.set_num_threads(4)
        require(torch.cuda.get_device_capability() == (12,0), 'Requires SM120')
        torch.backends.cuda.matmul.allow_tf32 = spec['generation_tf32']['matmul']
        torch.backends.cudnn.allow_tf32 = spec['generation_tf32']['cudnn']
        cache = encode_manifest('flux',rows)
        live = Deployments(point,spec['static_winner'])
        ex = dict(**identity, physical=live.physical, checkpoint_sha256=model['source']['official']['native_checkpoint_sha256'],
                  svd_fingerprint=model['source']['custom']['state_fingerprint'], cuda_capability=list(torch.cuda.get_device_capability()),
                  gpu=torch.cuda.get_device_name(), embeddings_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows]))
        verify_metadata(ex,identity,rows,decision,model)
        save(file,ex,immutable=True)
    else:
        verify_metadata(read(file),identity,rows,decision,model)
    run_hash = digest(file)
    banks, quality = measure(FOLDER,rows,ARM_ORDER,run_hash,bindrec['scoring'],live)
    latency = FOLDER/'latency.json'
    if live is not None:
        times = benchmark(FOLDER,live,rows,ARM_ORDER,run_hash)
    else:
        report = read(latency)
        validate_timing(report,ARM_ORDER,rows,run_hash,timing_order(rows,ARM_ORDER))
        times = report['median_seconds']
    labels = groups(rows)
    results = {f'terminal_minus_{a}':paired_estimates(banks['terminal'],banks[a],banks['reference'],labels)
               for a in ROLES if a != 'terminal'}
    output = dict(**quality, stage='ordinary', median_seconds=times, contrasts=results,
                  groups_sha256=objhash(labels.tolist()), physical=read(file)['physical'], roles=decision,
                  latency_sha256=digest(latency), advance=qualifies(quality['scores'],times), new_full_images=len(rows)*len(ROLES))
    # FID roundoff changes slightly with BLAS scheduling. Replay keeps the original complete numerical receipt.
    target = OUT/'confirmation.json'
    if target.exists():
        prior = read(target)
        require({k:v for k,v in prior.items() if k not in ('scores','contrasts')} ==
                {k:v for k,v in output.items() if k not in ('scores','contrasts')}, 'Changed ordinary score lineage')
        for a in ROLES:
            for k,v in prior['scores'][a].items():
                require(abs(v-output['scores'][a][k]) < 1e-7, 'Different empirical FID term')
        import pixart_reround_fid
        pixart_reround_fid.verify_values(prior['contrasts'], results)
    else:
        save(target,output,immutable=True)
    save(OUT/'completion.json',dict(status='measured', n=len(rows), advance=output['advance'],
         fit_selection_sha256=decision['fit_selection_sha256'], confirm_selection_sha256=digest(OUT/'confirm_selection.json'),
         confirmation_sha256=digest(target), latency_sha256=digest(latency)),immutable=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.confirmation.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(parser.parse_args().stage)
