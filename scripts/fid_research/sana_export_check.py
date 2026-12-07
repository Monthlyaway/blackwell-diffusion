"""Check each selected static SANA artifact through a fresh ordinary native model load and generation."""
import gc
from pathlib import Path

import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.runtime import generate_one, load_pipeline, replace_layers
from export_sana_kv import chosen, export
from pixart_last_step_fit import read
from sana_masked_kv_deploy import _hash_bank
import sana_masked_kv_proposal as parent
from search_fid_features import digest
from search_gains import record
from single_image_io import atomic_save_png

OUT = parent.OUT.parent/'fid_kv_deployment_check_v1'


@torch.inference_mode()
def main():
    from sana_masked_kv_panel import load_panels
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('The ordinary SANA deployment check requires the RTX 5090')
    torch.set_num_threads(4)
    search,_,_ = load_panels()
    row = search[0]
    out = parent.ROOT/'artifacts/calibration/sana'
    packed_to_receipt = {}
    roles = {}
    for role in ('parent','centered'):
        selection,_,physical,_ = chosen(role)
        if physical in packed_to_receipt:
            roles[role] = dict(packed_to_receipt[physical],selection_sha256=digest(selection))
            continue
        folder = out/('fid_masked_kv_'+role)
        receipt = export(role, folder)
        pipe = load_pipeline('sana')
        meta = replace_layers(pipe.transformer,folder,'native')
        targets = [m for m in pipe.transformer.modules() if isinstance(m,NativeQuantLinear)]
        if len(meta)!=200 or len(targets)!=200 or any(r['execution_kind']!='native_nvfp4' for r in meta.values()):
            raise ValueError('Export did not install all 200 native target projections')
        live = {name:pipe.transformer.get_submodule(name).native.proj_up.detach().cpu() for name in parent.NAMES}
        if _hash_bank(live) != physical:
            raise ValueError('Live Nunchaku up weights differ from the search')
        image = generate_one(pipe,'sana',row,1024,20)
        if image.size!=(1024,1024) or image.mode!='RGB' or any(m.last_execution!='native_nvfp4_baseline' for m in targets):
            raise ValueError('Ordinary generation failed native execution or image checks')
        path = OUT/(role+'.png')
        atomic_save_png(image,path)
        roles[role] = dict(selection_sha256=digest(selection), weights=physical, state_fingerprint=receipt['state_fingerprint'],
                           state_dir=str(folder.relative_to(parent.ROOT)), ordinary_image=str(path.relative_to(parent.ROOT)),
                           image_sha256=digest(path), native_layers_executed=len(targets), rank=32)
        packed_to_receipt[physical] = roles[role]
        del targets,pipe,live
        gc.collect()
        torch.cuda.empty_cache()
    record(OUT/'completion.json',dict(model='SANA-1.6B',id=row['id'],seed=row['seed'],resolution=1024,steps=20,
                                      gpu=torch.cuda.get_device_name(),roles=roles),immutable=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/'completion.json').exists():
        main()
