"""Bind the FID-selected static prompt policy to its already measured ordinary native timing."""
from pathlib import Path

import pixart_kv_fid_search as grid
import pixart_prompt_gain_fid as study
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest,record


def static_alias(selection,validation,selection_sha,rows,image_hashes,provenance):
    p=selection['policy']
    alias=p['short']
    if alias not in study.ARMS or p['long']!=alias or p['max_short_words'] is not None:
        raise ValueError('The existing fixed-weight timings require a static selected policy')
    winner=min(selection['queries'],key=lambda q:q['fid'])
    if (selection['n']!=200 or winner['policy']!=p or winner['fid']!=selection['fid']
            or winner['counts']!=selection['counts'] or selection['counts']!={alias:200}
            or selection['protocol']!=provenance['protocol'] or selection['physical']!=provenance['physical']):
        raise ValueError('Published FID200 selection or physical weights differ')
    arms=[study.route(r['prompt'],p) for r in rows]
    if (len(rows)!=800 or set(arms)!={alias} or validation['counts']!={alias:800} or validation['n']!=len(rows)
            or validation['selection_sha256']!=selection_sha or validation['policy']!=p
            or any(validation[k]!=v for k,v in provenance.items()) or validation['assignment']!=objhash(arms)
            or validation['routed_image_hashes']!=objhash(image_hashes[alias])
            or abs(validation['fid']-validation['static_fid'][alias])>1.e-7):
        raise ValueError('Validation does not establish this exact physical policy alias')
    return alias


def static_timing(alias,rows,run,source_clock,arms,published_seconds):
    order=grid.timing_order(rows,arms)
    grid.validate_timing(source_clock,arms,rows,run,order)
    if (source_clock['median_seconds']!=published_seconds or not set(study.ARMS)<=set(arms)
            or alias not in study.ARMS):
        raise ValueError('Ordinary timing medians or matched physical methods differ')
    roles={'policy':alias,**{a:a for a in study.ARMS}}
    return dict(status='measured_static_alias',n=len(rows),roles=roles,
        median_seconds={k:published_seconds[a] for k,a in roles.items()},
        samples={a:source_clock['samples'][a] for a in study.ARMS},source_timing_order=order,
        source_session=run,source_warmup_per_arm=source_clock['warmup'],source_timed_per_arm=source_clock['timed'],
        new_warmup_calls=0,new_timed_calls=0,policy_weight_switches=0,incremental_policy_weight_bytes=0,
        timing_scope='Exact static policy uses the identical packed model for every request. Original 3-warmup/10-timed '
                     'ordinary deployment samples per arm include synchronized image generation. Original benchmark '
                     'activated each benchmark arm outside its timer; cold setup was not timed.')


def main():
    selection_path=study.OUT/'selection.json'
    validation_path=study.OUT/'validation.json'
    validation=read(validation_path)
    rows,_,_,controls,image_hashes,provenance=study.source_inputs('validation')
    alias=static_alias(read(selection_path),validation,digest(selection_path),rows,image_hashes,provenance)
    if any(abs(controls[a]-validation['static_fid'][a])>1.e-7 for a in study.ARMS):
        raise ValueError('Validation and the original FID800 banks differ')
    source=study.SOURCE
    clock=source/'latency.json'
    end=read(source/'completion.json')
    report=read(source/'confirmation.json')
    ex=read(source/'confirm/execution.json')
    if (end['status']!='measured' or end['n']!=len(rows) or end['run']!=report['run'] or end['run']!=provenance['run']
            or end['confirmation_sha256']!=digest(source/'confirmation.json')
            or end['latency_sha256']!=report['latency_sha256'] or end['latency_sha256']!=digest(clock)
            or end['selection_sha256']!=digest(source/'selection.json') or report['selection_sha256']!=end['selection_sha256']
            or ex['arms']!=list(dict.fromkeys(report['roles'].values())) or ex['gpu']!='NVIDIA GeForce RTX 5090'
            or ex['matmul_tf32'] or not ex['cudnn_tf32']):
        raise ValueError('Original ordinary 5090 session or published timing receipt differs')
    timing=static_timing(alias,rows,end['run'],read(clock),ex['arms'],report['median_seconds'])
    rollup=dict(**timing,policy=validation['policy'],physical=provenance['physical'],manifest=provenance['manifest'],
                selection_sha256=digest(selection_path),validation_sha256=digest(validation_path),protocol=provenance['protocol'],
                timing_path=str(clock.relative_to(grid.ROOT)),timing_sha256=digest(clock),
                source_confirmation=digest(source/'confirmation.json'),source_completion=digest(source/'completion.json'),
                implementation=digest(Path(__file__)))
    record(study.OUT/'latency.json',rollup,immutable=True)
    return rollup


if __name__=='__main__':
    result=main()
    print(result['status'],result['median_seconds'],flush=True)
