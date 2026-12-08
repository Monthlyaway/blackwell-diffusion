"""Deploy exact packed smoothing and weight scalar pairs for the two dev text FF2 layers."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save

import flux_dev_dyadic_path as path_proof
import flux_dev_floor_fid as floor
from blackwell_quant.research import flux_dev

ARMS = ('unit', 'm1', 'm3')
POWERS = dict(unit=0, m1=-1, m3=-3)
NAMES = path_proof.NAMES
FIELDS = ('smooth_factor', 'wtscale')
ROOT, require, read, digest = path_proof.ROOT, path_proof.require, path_proof.read, path_proof.digest
OUT = ROOT/'results/flux_dev/text_ff_dyadic_range_v1'


def dispatch():
    tested = read(OUT/'result.json')
    impl_path = OUT/'implementation.json'
    require(digest(impl_path) == tested['sources']['implementation.json'], 'Changed dyadic path evidence')
    proof = read(impl_path)['dispatch']
    require(set(proof['layers']) == set(NAMES) and proof['checkpoint_sha256'] == flux_dev.NATIVE_SHA256,
            'Different diagnosed layers or checkpoint')
    return proof


def fingerprint(bank):
    return floor.objhash({n:{f:floor.tensor_digest(t) for f,t in values.items()} for n,values in bank.items()})


def authenticated(bank, arm, proof):
    require(arm in ARMS and set(bank) == set(NAMES), 'Incomplete dyadic state')
    for name in NAMES:
        row = proof['layers'][name]['settings'][str(POWERS[arm])]
        pair = bank[name]
        require(set(pair) == set(FIELDS), 'Incorrect active fields')
        for field, shape, key in [('smooth_factor',(row['packed_smooth_words'],),'packed_smooth_sha256'),
                                  ('wtscale',(1,),'saved_alpha_bf16_sha256')]:
            t = pair[field]
            require(t.device.type == 'cpu' and t.dtype == torch.bfloat16 and t.shape == shape and t.is_contiguous()
                    and floor.tensor_digest(t) == row[key], f'Incorrect packed {arm} {name}.{field}')
        require(float(pair['wtscale']) == row['alpha'], 'Incorrect native outer scalar')


def packed_states():
    proof = dispatch()
    release = flux_dev.provenance('native')
    require(release['native_checkpoint_sha256'] == proof['checkpoint_sha256'] and
            release['native_checkpoint_revision'] == proof['checkpoint_revision'], 'Different official dev release')
    sources = path_proof.check_sources()
    require(all(sources[k] == proof[k] for k in sources), 'The validated native loader or GEMM path changed')
    original = {}
    with safe_open(str(flux_dev.NATIVE_FILE), framework='pt', device='cpu') as ckpt:
        for key, checksum in proof['original_checkpoint_fields_sha256'].items():
            t = ckpt.get_tensor(key)
            require(floor.tensor_digest(t) == checksum, 'Changed official tensor '+key)
            if '.mlp_context_fc2.' in key and key.endswith(('.smooth','.wtscale')):
                original[key] = t
    converted = path_proof.installed.convert_flux_state_dict(original)
    require(set(converted) == {n+'.'+f for n in NAMES for f in FIELDS}, 'Different layer conversion')
    banks = {}
    for arm,k in POWERS.items():
        bank = {name:{field:path_proof.exact_shift(converted[name+'.'+field],k) for field in FIELDS} for name in NAMES}
        authenticated(bank,arm,proof)
        banks[arm] = bank
    return banks, {arm:fingerprint(bank) for arm,bank in banks.items()}


class NativeStates:
    """Swap already-resident parameter references between images and retain the loader's unit objects."""
    def __init__(self, layers, banks):
        require(set(layers) == set(NAMES) and set(banks) == set(ARMS), 'Incomplete native state map')
        self.layers = dict(layers)
        unit = {name:{f:getattr(layer,f) for f in FIELDS} for name,layer in layers.items()}
        for name,pair in unit.items():
            smooth,alpha = (pair[f] for f in FIELDS)
            require(isinstance(smooth,torch.nn.Parameter) and smooth.ndim == 1 and
                    isinstance(alpha,torch.Tensor) and not isinstance(alpha,torch.nn.Parameter) and
                    alpha.device.type == 'cpu' and alpha.shape == (1,) and
                    smooth.dtype == alpha.dtype == torch.bfloat16, 'Wrong loaded native parameter types')
            require(all(floor.tensor_digest(pair[f]) == floor.tensor_digest(banks['unit'][name][f]) for f in FIELDS),
                    'Loaded unit differs from release')
        self.objects = {'unit':unit}
        for arm in ARMS[1:]:
            resident = {}
            for name,pair in unit.items():
                source = banks[arm][name]
                require(all(source[f].shape == pair[f].shape and source[f].dtype == torch.bfloat16
                            and source[f].device.type == 'cpu' for f in FIELDS), 'Incompatible native candidate')
                smooth = torch.nn.Parameter(source['smooth_factor'].to(pair['smooth_factor'].device,copy=True),
                                            requires_grad=False)
                resident[name] = dict(smooth_factor=smooth, wtscale=source['wtscale'].clone())
            self.objects[arm] = resident
        self.current = 'unit'

    def activate(self, arm):
        require(arm in self.objects, 'Unknown dyadic arm')
        previous = self.objects[self.current]
        for name,layer in self.layers.items():
            require(all(getattr(layer,f) is previous[name][f] for f in FIELDS), 'Active native fields were replaced')
        if arm == self.current:
            return
        try:
            for name,layer in self.layers.items():
                for field in FIELDS:
                    setattr(layer,field,self.objects[arm][name][field])
        except BaseException:
            for name,layer in self.layers.items():
                for field in FIELDS:
                    if getattr(layer,field) is not previous[name][field]:
                        setattr(layer,field,previous[name][field])
            raise
        self.current = arm


class Deployment:
    def __init__(self,spec,banks):
        from nunchaku.models.linear import SVDQW4A4Linear
        floor.common.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),
                'Ordinary native study requires an RTX 5090')
        torch.backends.cuda.matmul.allow_tf32 = spec['generation_tf32']['matmul']
        torch.backends.cudnn.allow_tf32 = spec['generation_tf32']['cudnn']
        self.pipe = flux_dev.load_pipeline('native')
        self.transformer = self.pipe.transformer
        self.groups = {n:m for n,m in self.transformer.named_modules() if isinstance(m,SVDQW4A4Linear)}
        require(set(self.groups) == set(read(floor.SOURCE/'official/group_map.json')) and
                all(m.precision == 'nvfp4' and m.rank == 32 and m.group_size == 16 for m in self.groups.values()),
                'Changed native dev coverage or precision')
        proof = dispatch()
        hashes = path_proof.installed.convert_flux_state_dict(proof['original_checkpoint_fields_sha256'])
        for key,expected in hashes.items():
            name,field = key.rsplit('.',1)
            require(floor.tensor_digest(getattr(self.groups[name],field)) == expected,'Wrong runtime original '+key)
        for name in {k.rsplit('.',1)[0] for k in hashes}:
            layer = self.groups[name]
            require(bool((layer.wcscales.float()==1).all()) and 'wtscale' not in layer.state_dict(),
                    'Different injected channel or weight scale path')
        for arm in ARMS:
            authenticated(banks[arm],arm,proof)
        self.unit_hash = fingerprint(banks['unit'])
        self.states = NativeStates({n:self.groups[n] for n in NAMES},banks)
        self.fixed = self.fixed_fingerprint()
        try:
            for arm in ARMS[1:]:
                self.activate(arm)
                require(fingerprint(self.active_fields()) == fingerprint(banks[arm]), 'Different native arm after install')
        finally:
            self.restore_and_check()
        self.evaluator = floor.common.ImageEvaluator(device='cuda',batch_size=8)

    def active_fields(self):
        return {n:{f:getattr(self.groups[n],f) for f in FIELDS} for n in NAMES}

    def fixed_fingerprint(self):
        skip = {n+'.smooth_factor' for n in NAMES}
        saved = {k:[str(v.dtype),list(v.shape),floor.tensor_digest(v)] for k,v in self.transformer.state_dict().items() if k not in skip}
        outer = {}
        for name,module in self.groups.items():
            if name not in NAMES:
                t = module.wtscale
                outer[name] = [str(t.dtype),list(t.shape),floor.tensor_digest(t)] if isinstance(t,torch.Tensor) else float(t)
        return floor.objhash(dict(state=saved,outer=outer))

    def activate(self,arm):
        self.states.activate(arm)

    def restore_and_check(self):
        self.activate('unit')
        require(fingerprint(self.active_fields()) == self.unit_hash and self.fixed_fingerprint() == self.fixed,
                'Restoration changed a native parameter or outer scalar')

    def image(self,arm,row):
        require(self.states.current == arm, 'Incorrect active dev configuration')
        return flux_dev.generate_one(self.pipe,row,steps=50,resolution=1024)


def export_adapter(folder,arm,banks):
    require(arm in ARMS[1:], 'Unit requires the unchanged released checkpoint')
    proof = dispatch()
    authenticated(banks[arm],arm,proof)
    keys = path_proof.installed.convert_flux_state_dict({k:k for k in proof['original_checkpoint_fields_sha256']})
    tensors = {keys[n+'.'+f]:v for n,pair in banks[arm].items() for f,v in pair.items()}
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/('dyadic_'+arm+'.safetensors')
    if not path.exists():
        with NamedTemporaryFile(dir=folder) as tmp:
            tmp.write(save(tensors))
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp.name,path)
            except FileExistsError:
                pass
    stored = load_file(str(path),device='cpu')
    require(set(stored) == set(tensors) and all(stored[k].dtype == v.dtype and stored[k].shape == v.shape
            and torch.equal(stored[k],v) for k,v in tensors.items()),'Exported dyadic checkpoint overlay changed')
    return dict(file=path.name,sha256=digest(path),bytes=path.stat().st_size,arm=arm,k=POWERS[arm],
                checkpoint_sha256=proof['checkpoint_sha256'],checkpoint_revision=proof['checkpoint_revision'],
                physical=fingerprint(banks[arm]),fields={k:floor.tensor_digest(v) for k,v in tensors.items()})
