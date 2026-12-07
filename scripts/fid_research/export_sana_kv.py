"""Materialize a SANA FID-selected state for the ordinary --backend native --state-dir entry point."""
import argparse
import fcntl
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
import torch

import sana_centered_key_fit as centered
import sana_masked_kv_fid as search
import sana_masked_kv_proposal as parent
from sana_masked_kv_deploy import packed_weights, _hash_bank, pack_up
from search_gains import record


def chosen(role):
    parent_file = parent.OUT/'selection.json'
    sel = parent.read(parent_file)
    if sel['winner'] != min(sel['scores'], key=lambda k:sel['scores'][k]['fid']):
        raise ValueError('SANA parent selection disagrees with actual FID')
    proposals = parent.load_proposals()
    if role == 'parent':
        return parent_file, sel['gains'], sel['physical_sha256'], proposals
    file = centered.OUT/'selection.json'
    result = parent.read(file)
    if (result['parent_selection_sha256'] != parent.digest(parent_file) or
            result['winner'] != min(result['scores'],key=lambda a:result['scores'][a]['fid']) or
            result['weights_sha256'] != result['roles'][result['winner']]):
        raise ValueError('Centered K choice disagrees with actual FID')
    if result['winner'] != 'parent':
        proposals = centered.load_proposals()
    return file, result['gains'], result['weights_sha256'], proposals


def fingerprint(directory, names, expected):
    if set(names) != {p.stem for p in directory.glob('*.pt')}:
        raise ValueError('Incomplete SANA state directory')
    bank = {}
    for name in parent.NAMES:
        state = parent.decoder.load(directory/(name+'.pt'))
        bank[name] = pack_up(state['up'].bfloat16())
    if _hash_bank(bank) != expected:
        raise ValueError('Exported packed weights differ from the measured winner')
    return search.state_fingerprint(directory)


def export(role, output):
    selection,gains,physical,proposals = chosen(role)
    cfg = parent.read(search.CONFIG)
    source = parent.ROOT/cfg['state_dir']
    names = parent.read(search.CONFIG.with_name('layer_metadata.json'))
    if len(names) != 200 or search.state_fingerprint(source) != cfg['state_fingerprint']:
        raise ValueError('Changed all-native SANA starting weights')
    bank = packed_weights(proposals,*gains)
    if _hash_bank(bank) != physical:
        raise ValueError('Selected logical and measured physical up factors differ')
    binding = dict(role=role, gains=gains, selection_sha256=parent.digest(selection), source=cfg['state_fingerprint'],
                   source_dir=str(source.relative_to(parent.ROOT)), packed_kv_sha256=physical, layers=len(names))
    output.parent.mkdir(exist_ok=True,parents=True)
    with (output.parent/('.'+output.name+'.lock')).open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if output.exists():
            receipt = parent.read(output/'export.json')
            if (any(receipt[k]!=v for k,v in binding.items()) or
                    receipt['state_fingerprint'] != fingerprint(output,names,physical)):
                raise ValueError('Destination already holds different weights')
            return receipt
        packer = NunchakuWeightPacker(4)
        with TemporaryDirectory(dir=output.parent) as tmp:
            trial = Path(tmp)/'state'
            trial.mkdir()
            for name in names:
                path = source/(name+'.pt')
                target = trial/path.name
                if name not in bank:
                    shutil.copyfile(path,target)
                    continue
                state = parent.decoder.load(path)
                logical = packer.unpack_lowrank_weight(bank[name], down=False)
                if logical.shape != (2304,32) or logical[2240:].count_nonzero():
                    raise ValueError('Unexpected SANA packed padding')
                logical = logical[:2240].contiguous()
                if not torch.equal(state['up'].bfloat16().view(torch.int16), proposals[name][0].view(torch.int16)):
                    raise ValueError('Changed baseline up at '+name)
                if torch.equal(logical.view(torch.int16),state['up'].bfloat16().view(torch.int16)):
                    shutil.copyfile(path,target)
                else:
                    state['up'] = logical
                    torch.save(state,target)
            receipt = dict(**binding, state_fingerprint=fingerprint(trial,names,physical))
            record(trial/'export.json',receipt,immutable=True)
            trial.rename(output)
        return receipt


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=['parent','centered'])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    output=args.output or parent.ROOT/'artifacts/calibration/sana'/('fid_masked_kv_'+args.role)
    print(export(args.role, output),flush=True)
