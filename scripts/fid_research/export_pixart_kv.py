"""Export the actual FID-selected static K/V as a loadable 280-layer PixArt NVFP4 state."""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from blackwell_quant.runtime import ROOT
from pixart_kv_fid_search import KV, OUT as GRID
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import NunchakuWeightPacker, pack_up
from pixart_text_kv_calibrate import load_calibration
from run_experiments import state_fingerprint


def frozen(role):
    if role=='coordinate':
        import pixart_pooled_coordinate as fit
        path=fit.OUT/'fit.json'
        if not path.is_file():
            raise FileNotFoundError(f'Coordinate FID140 training is pending at {path}')
        sel=fit.verify_fit()
        return path,sel['gains'],sel['selected_physical']
    if role=='reference':
        import pixart_search_reference_choice as study
        path=study.OUT/'selection.json'
        if not path.is_file():
            raise FileNotFoundError(f'Fixed-reference FID100 selection is pending at {path}')
        spec,panels=study.parent.load()
        sel=study.select(spec,panels,study.register(spec,panels['fit']))
        winner=sel['winners'][study.LARGE]
        if (sel['n']!=100 or sel['real_n'][study.LARGE]!=2500 or winner!=study.best(sel['scores'][study.LARGE])
                or sel['physical'][winner]!=sel['selected_physical'][study.LARGE]):
            raise ValueError('Fixed-reference winner differs from measured six-arm FID100')
        return path,sel['points'][winner],sel['physical'][winner]
    if role=='grid':
        path=GRID/'selection.json'
        sel=read(path)
        chosen=sel['winner']
        if chosen != min(sel['scores'], key=lambda k:sel['scores'][k]['fid']):
            raise ValueError('Five-arm search winner differs from measured FID')
        return path,sel['gains'],sel['physical_sha256'][chosen]
    if role=='pooled':
        from pixart_pooled_physical_fid import ELIGIBLE, OUT as root, line
        path=root/'selection.json'
        sel=read(path)
        winner=min(ELIGIBLE,key=lambda a:sel['scores'][a]['fid140_real2500'])
        if (sel['winner']!=winner or sel['ordered_candidates']!=list(ELIGIBLE) or sel['n']!=140
                or sel['fit']!=digest(line.OUT/'fit.json') or sel['query']!=digest(line.OUT/'search/selection.json')
                or sel['gains']!=sel['points'][winner] or sel['selected_physical']!=sel['physical'][winner]):
            raise ValueError('Pooled FID140 winner differs from its frozen physical candidates')
        return path,sel['gains'],sel['selected_physical']
    if role in ('full','terminal'):
        from pixart_trajectory_gain import choose
        root=GRID.parent/'trajectory_gain_fid_v1'
        path=root/'search/selection.json'
        sel=read(path)
        if (sel['fit']!=digest(root/'fit/completion.json')
                or sel['winners']!=choose(sel['points'],sel['aliases'],sel['scores'])):
            raise ValueError('Fitted FID-gradient search selection changed')
        chosen=sel['winners'][role]
    elif role in ('physical','local','poll','line'):
        if role=='physical':
            from pixart_gain_finite_difference import OUT as root, winner
            fit=root/'fit/completion.json'
        elif role=='poll':
            from pixart_poll_winner import OUT as root, query_winner as winner
            fit=root/'fit.json'
        elif role=='line':
            from pixart_physical_line_search import OUT as root, search_winner as winner
            fit=root/'fit.json'
        else:
            from pixart_local_secant_evaluate import OUT as root, winner
            fit=root/'fit.json'
        path=root/'search/selection.json'
        sel=read(path)
        if sel.get('status','measured')!='measured':
            raise ValueError('This FID gradient did not advance to a measured step selection')
        chosen=sel['winner']
        if (sel['fit']!=digest(fit) or sel['n']!=100 or chosen!=winner(sel['scores'])
                or sel['gains']!=sel['points'][chosen]):
            raise ValueError('Physical FID100 winner differs from the frozen search')
    else:
        raise ValueError(f'Unknown PixArt FID selection {role}')
    return path,sel['points'][chosen],sel['physical'][chosen]


def verify_state(folder,layers,expected):
    if {p.stem for p in folder.glob('*.pt')}!=set(layers):
        raise ValueError('Export does not contain the native parent layer set')
    physical={}
    for name in KV:
        state=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
        physical[name]=sha_tensor(pack_up(state['up'].bfloat16()))
    if objhash(physical)!=expected:
        raise ValueError('Export differs from the physical search weights')
    return state_fingerprint(folder)


def export(role,output):
    selection,gains,expected=frozen(role)
    source=read(CONFIG)
    original=state_fingerprint(STATE)
    if original!=source['state_fingerprint']:
        raise ValueError('Wrong native parent checkpoint')
    layers=read(CONFIG.parent/'layer_metadata.json')
    if (len(layers)!=280 or set(layers)!={p.stem for p in STATE.glob('*.pt')}
            or len(set(KV))!=56 or not set(KV)<=set(layers)):
        raise ValueError('Incomplete calibration parent')
    bound=dict(source=original,selection_sha256=digest(selection),gains=gains,packed_kv_sha256=expected,
               layer_count=len(layers),kv_projections=len(KV),selection_path=str(selection.relative_to(ROOT)),
               source_path=str(STATE.relative_to(ROOT)))
    if output.is_dir():
        result=read(output/'export.json')
        if ({k:result.get(k) for k in bound} != bound
                or result['state_fingerprint'] != verify_state(output,layers,expected)):
            raise ValueError('Destination holds a different exported state')
        return result
    packed=None
    if role=='coordinate':
        sel=read(selection)
        path=ROOT/sel['packed_weights']
        if digest(path)!=sel['packed_sha256']:
            raise ValueError('Frozen coordinate weight file changed')
        packed=torch.load(path,map_location='cpu',weights_only=True)
        if set(packed)!=set(KV) or objhash({k:sha_tensor(v) for k,v in packed.items()})!=expected:
            raise ValueError('Coordinate winner does not contain the selected 56 physical ups')
        packer=NunchakuWeightPacker(4)
    else:
        calibrated=load_calibration()
        if set(calibrated)!=set(KV):
            raise ValueError('Incomplete text K/V calibration')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/'state'
        stage.mkdir()
        for name in sorted(layers):
            path=STATE/(name+'.pt')
            target=stage/path.name
            if name not in KV:
                # Copy so edits to the exported model cannot alter the original experiment.
                shutil.copyfile(path,target)
                continue
            state=torch.load(path,map_location='cpu',weights_only=True)
            if packed is not None:
                logical=packer.unpack_lowrank_weight(packed[name],down=False).contiguous()
            else:
                a,b=calibrated[name]
                if not torch.equal(state['up'].bfloat16(),a):
                    raise ValueError('Mismatch in native baseline up at '+name)
                g=gains[int(name.endswith('to_v'))]
                logical=(a.double()+g*(b.double()-a.double())).bfloat16()
            state['up']=logical
            torch.save(state,target)
        result=dict(**bound,state_fingerprint=verify_state(stage,layers,expected),
                    exporter_sha256=digest(Path(__file__)))
        record(stage/'export.json',result,immutable=True)
        os.rename(stage,output)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('grid','full','terminal','physical','local','poll','line','pooled',
                                    'coordinate','reference'),default='grid')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    state=a.output or ROOT/'artifacts/calibration/pixart'/('fid_kv_'+a.role)
    result=export(a.role,state)
    print(state,result['state_fingerprint'])
