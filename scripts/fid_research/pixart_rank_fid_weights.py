"""Deploy the frozen PixArt rank map and verify all 280 packed ordinary NVFP4 projections."""
from collections import Counter
from contextlib import nullcontext
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from blackwell_quant.native import NativeQuantLinear
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from native_up_adapter import hash_dict
from nunchaku.models.linear import SVDQW4A4Linear
import pixart_archive_factor_weights as archive
import pixart_archive_physical_identity as physical
from pixart_archive_screen import ROOT, digest, freeze, read, require


OUT = ROOT / 'results/pixart/archive_rank_fid_v1/direct_fid_v1'
RECEIPT = OUT / 'weights.json'
MAP = OUT.parent / 'rank_map.json'
STATES = ROOT / 'artifacts/calibration/pixart'
MIX = STATES / 'rank_fid_r16_mix'
MODEL = ROOT / 'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
INDEX_SHA = '5d6d69782f6cac8ba04798ec4c4343f57cbc06305274dfd87b25e44b7fc59f4b'
MAP_SHA = 'fd1e153612b54c1f5e0621a197afd5d359c681b06787894cda533d3e250b7dfa'
MODEL_SHA = '2fa4dee9229c02b03163f57bdb8e80c7a5ee364b7161796abe9c05e8dd13f239'
METADATA_SHA = {'r16':'f3de0450faab37958cd772a9c15c8c9769555d6566bde8645fb915f425465f7d',
                'r32':'f76066a157a56f90cf996c107a64f4ba435e9978c034ac75e40136392d8befe8'}
DONOR = {'r16':'svd_iter_r16', 'r32':'svd_iter_r32'}


def file_hashes(directory, filenames):
    files = sorted(directory.glob('*.pt'))
    require({p.name for p in files} == set(filenames), f'Wrong checkpoint layer set at {directory}')
    return {p.name: digest(p) for p in files}


def materialize(directory, mapping, sources, verify=False):
    """Create the candidate atomically, or compare every byte of an existing export."""
    expected = {name: layer['layer_sha256'] for name, layer in mapping.items()}
    if os.path.lexists(directory):
        require(directory.is_dir() and not directory.is_symlink() and
                {p.name for p in directory.iterdir()} == set(mapping) and
                file_hashes(directory, mapping) == expected, f'Existing checkpoint differs at {directory}')
        return
    require(not verify, f'Missing registered checkpoint at {directory}')
    with TemporaryDirectory(prefix='.rank-fid-', dir=directory.parent) as tmp:
        staged = Path(tmp) / 'checkpoint'
        staged.mkdir()
        for name, layer in mapping.items():
            require(Path(name).name == name and name.endswith('.pt'), 'Invalid projection filename')
            src, dst = sources[layer['donor']] / name, staged / name
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(src, dst)
        require(file_hashes(staged, mapping) == expected, 'Selected projection bytes differ before publish')
        staged.rename(directory)


def packed_reference(plan, files):
    index = read(archive.INDEX)
    require(digest(archive.INDEX) == INDEX_SHA and digest(archive.PACKED) == index['packed_sha256'] and
            digest(Path(physical.__file__)) == index['packer_sha256'] and
            digest(Path(archive.__file__)) == index['driver_sha256'] and
            all(index['per_arm_state_fingerprint'][a] == v for a, v in plan['donors'].items()),
            'Different complete packed reference')
    with np.load(archive.PACKED, allow_pickle=False) as table:
        cols, methods = table['files'].tolist(), table['methods'].tolist()
        matrix = table['physical_sha256']
        require(matrix.shape == (42, 280) and len(set(methods)) == len(methods) == 42 and
                sorted(cols) == files, 'Wrong physical signature table')
        return {arm: dict(zip(cols, matrix[methods.index(arm)].astype(str).tolist(), strict=True))
                for arm in plan['donors']}


def common_bias(metadata):
    require(digest(MODEL) == MODEL_SHA, 'Changed PixArt base transformer')
    packer = NunchakuWeightPacker(bits=4)
    result = {}
    with safe_open(MODEL, framework='pt', device='cpu') as teacher:
        for name, info in metadata.items():
            bias = teacher.get_tensor(name + '.bias').bfloat16()
            require(bias.shape == (info['out_features'],), 'Wrong base bias shape at ' + name)
            padded = F.pad(bias, (0, info['physical_out'] - len(bias))).reshape(-1, 1)
            packed = packer.pack_scale(packer.pad_scale(padded, group_size=-1), group_size=-1)
            result[name] = physical.raw_digest(packed)['sha256']
    return result


def prepare(verify=False):
    if verify:
        require(RECEIPT.is_file(), 'Missing frozen rank weights receipt')
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    lock = nullcontext() if verify else (OUT / '.weights.lock').open('a+b')
    with lock as handle:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        require(digest(MAP) == MAP_SHA, 'Changed frozen rank map')
        plan = read(MAP)
        mapping = plan['layers']
        files = sorted(mapping)
        sources = {a: STATES/a for a in DONOR.values()}
        require(set(sources) == set(plan['donors']) and len(files) == 280 and
                Counter(layer['donor'] for layer in mapping.values()) == {'svd_iter_r16':253,'svd_iter_r32':27},
                'Wrong donors in frozen map')
        metadata, state_hash = {}, {}
        for role, donor in DONOR.items():
            actual = file_hashes(sources[donor], files)
            state_hash[role] = hash_dict(actual)
            require(state_hash[role] == plan['donors'][donor] and all(
                actual[name] == entry['layer_sha256'] for name, entry in mapping.items() if entry['donor'] == donor),
                'Wrong source bytes in ' + donor)
            source = ROOT/'results/pixart/search1024'/donor/'layer_metadata.json'
            require(digest(source) == METADATA_SHA[role], 'Changed native metadata at ' + donor)
            metadata[donor] = read(source)
        physical_hash = packed_reference(plan, files)
        state_hash['mix'] = hash_dict({n: mapping[n]['layer_sha256'] for n in files})
        require(state_hash['mix'] == plan['state_sha256'], 'Mixed model source fingerprint mismatch')
        bias = common_bias(metadata[DONOR['r16']])
        states = {}
        for role in ('r16', 'r32', 'mix'):
            donors = {f: DONOR[role] if role in DONOR else mapping[f]['donor'] for f in files}
            signatures = {Path(f).stem: physical_hash[donor][f] for f, donor in donors.items()}
            native = {Path(f).stem: metadata[donor][Path(f).stem] for f, donor in donors.items()}
            require(all(v['outer'] == 'unit' and not v['spatial'] and not v['permutation'] and
                        v['execution_kind'] == 'native_nvfp4' and v['rank'] == v['physical_rank'] and
                        v['physical_rank'] in (16, 32) for v in native.values()), 'Unsupported native policy at '+role)
            path = sources[DONOR[role]] if role in DONOR else MIX
            states[role] = dict(path=str(path.relative_to(ROOT)), state_fingerprint=state_hash[role],
                                packed_sha256=signatures, metadata_sha256=hash_dict(native),
                                ranks={name: v['physical_rank'] for name, v in native.items()})
        receipt = dict(states=states, map_sha256=MAP_SHA, model_sha256=MODEL_SHA, packed_bias_sha256=bias,
                       archive_index_sha256=INDEX_SHA, archive_packed_sha256=read(archive.INDEX)['packed_sha256'],
                       metadata_sources=METADATA_SHA, exporter_sha256=digest(Path(__file__)))
        if RECEIPT.exists():
            require(read(RECEIPT) == receipt, 'Changed rank weights or exporter')
        materialize(MIX, mapping, sources, verify)
        if not verify:
            freeze(RECEIPT, receipt)
        return receipt


def layer_signature(module, rank, device_type):
    core = module.native
    require(isinstance(module, NativeQuantLinear) and isinstance(core, SVDQW4A4Linear)
            and module.outer == 'unit' and not module.spatial and module.permutation is None
            and core.precision == 'nvfp4' and core.group_size == 16 and not core.act_unsigned
            and core.rank == module.rank == module.physical_rank == rank, 'Wrong layer policy or native rank')
    fields = {'qweight': torch.int8, 'wscales': torch.float8_e4m3fn, 'proj_down': torch.bfloat16,
              'proj_up': torch.bfloat16, 'smooth_factor': torch.bfloat16, 'bias': torch.bfloat16,
              'wcscales': torch.bfloat16}
    require(all(getattr(core, k).dtype == v and getattr(core, k).device.type == device_type for k, v in fields.items())
            and module.weight_global_scale.dtype == torch.float32 and module.weight_global_scale.device.type == device_type
            and core.wtscale == module.weight_global_scale.item() and bool((core.wcscales == 1).all()),
            'Wrong device, alpha, dtype or channel scales in native core')
    packed = {k: physical.raw_digest(getattr(core, k)) for k in fields if k not in ('bias', 'wcscales')}
    packed['alpha'] = physical.raw_digest(module.weight_global_scale)
    policy = dict(outer='unit', token_group=None, spatial_strength=0.0)
    return hash_dict([packed, policy]), physical.raw_digest(core.bias)['sha256']


def readback(transformer, installed, role, weights):
    """Attest a pipeline immediately after ordinary runtime.replace_layers on a 5090."""
    state = weights['states'][role]
    native = {n: m for n, m in transformer.named_modules() if isinstance(m, NativeQuantLinear)}
    cores = {n for n, m in transformer.named_modules() if isinstance(m, SVDQW4A4Linear)}
    require(set(native) == set(state['ranks']) == set(installed) and cores == {n+'.native' for n in native}
            and hash_dict(installed) == state['metadata_sha256'], 'Unexpected native targets or metadata at '+role)
    signatures, biases = {}, {}
    for name, module in native.items():
        require(module.metadata == installed[name], 'Different live metadata at '+name)
        signatures[name], biases[name] = layer_signature(module, state['ranks'][name], 'cuda')
    proof = dict(role=role, gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                 state_fingerprint=state['state_fingerprint'], packed_sha256=signatures,
                 metadata_sha256=hash_dict(installed), packed_bias_sha256=hash_dict(biases))
    validate_readback(proof, role, weights)
    return proof


def validate_readback(proof, role, weights):
    state = weights['states'][role]
    require(proof['role'] == role and proof['capability'] == [12, 0] and '5090' in proof['gpu']
            and proof['state_fingerprint'] == state['state_fingerprint'] and
            proof['packed_sha256'] == state['packed_sha256'] and proof['metadata_sha256'] == state['metadata_sha256']
            and proof['packed_bias_sha256'] == hash_dict(weights['packed_bias_sha256']),
            'Deployment differs from the registered packed model at '+role)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    torch.set_num_threads(2)
    weights = prepare(verify=parser.parse_args().verify)
    print(json.dumps({k: v['state_fingerprint'] for k, v in weights['states'].items()}, indent=2))
