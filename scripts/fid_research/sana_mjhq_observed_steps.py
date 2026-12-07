"""Replay preregistered SANA studies with the actual JSON type of the floating denoiser input grid."""
import argparse
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from pixart_poll_winner import store_result
import sana_mjhq_channel_holdout as parent
from verify_flux_prompt_gain import digest, read, require

OUT=parent.OUT
HERE=Path(__file__).resolve().parent
TARGETS={'holdout':'sana_mjhq_channel_holdout.py','crossfit':'sana_mjhq_crossfit_confirm.py',
         'final5000':'sana_mjhq_channel_final5000.py'}
legacy_trace=parent.deploy.expected_trace


def physical_trace(spec,role):
    expected=legacy_trace(spec,role)
    return dict(expected,denoiser_timesteps=[[float(t) for t in pair] for pair in expected['denoiser_timesteps']])


def audit():
    rows,spec=parent.register()
    roles=parent.roles_for(read(OUT/'selection.json'))
    folder=OUT/'confirm'
    run=digest(folder/'execution.json')
    logical={k:legacy_trace(spec,role) for k,role in roles.items()}
    physical={k:physical_trace(spec,role) for k,role in roles.items()}
    require(physical==logical and all(parent.observed.objhash(physical[k])!=parent.observed.objhash(logical[k])
                                      for k in roles),'Unexpected numerical grid change')
    changed={k:{'expected_integer_grid':parent.observed.objhash(logical[k]),
                'observed_float_grid':parent.observed.objhash(physical[k])} for k in roles}
    checked=parent.observed.observations(folder,rows,physical,run,[])
    require(checked['n']==len(rows)*len(roles)==1600,'Missing ordinary observations')
    store_result(OUT/'trace_representation.json',dict(original_implementation=digest(OUT/'holdout_implementation.json'),
          decoded_pixel_and_trace_rows=checked['n'],ordered_observations_sha256=checked['observations_sha256'],
          source_execution=run,physical_hashes=changed,implementation=digest(Path(__file__)),
          change='The model receives floating timesteps for both CFG samples. The scheduler grid remains integral. '
                 'Both Python lists compare equal numerically, but their JSON digests differ. The original runtime '
                 'records the observed trace after checking every call. Only stringify the expected denoiser entries '
                 'as floats, preserving all observed RGB, execution, and trace receipts.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',choices=('audit',*TARGETS))
    cli.add_argument('stage',nargs='?')
    args=cli.parse_args()
    if args.study=='audit':
        audit()
    else:
        proof=read(OUT/'trace_representation.json')
        require(proof['implementation']==digest(Path(__file__)) and
                proof['original_implementation']==digest(OUT/'holdout_implementation.json') and
                proof['source_execution']==digest(OUT/'confirm/execution.json'),'Unverified trace repair')
        path=HERE/TARGETS[args.study]
        require(args.stage is not None,'A registered deployment stage is required')
        with patch.object(parent.deploy,'expected_trace',physical_trace),patch.object(sys,'argv',[str(path),args.stage]):
            runpy.run_path(str(path),run_name='__main__')
