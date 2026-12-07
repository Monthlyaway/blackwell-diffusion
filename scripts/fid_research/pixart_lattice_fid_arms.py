"""Reconstruct the five FID200 candidates and deploy either reduction on one PixArt pipeline."""
from pathlib import Path

import torch

import pixart_kv_fid_search as kv
import pixart_lattice_deployment as lattice
import pixart_lattice_gauge as gauge
import pixart_text_kv_calibrate as fit
from pixart_rank32_atomic_lattice import require


ROOT = kv.ROOT
BACKENDS = ('release', 'hybrid')
FIXED = {f'transformer_blocks.{i}.attn2.to_out.0' for i in range(28)}
SEARCH_EXEC = kv.OUT / 'search/execution.json'
HISTORICAL = {
    kv.OUT/'protocol.json': '8172278c37ee451e8a1cf665d0e4e1308db70f364ce7455fefdf3ffbbf2e8db5',
    kv.OUT/'implementation.json': '8aea86eecddb3f0696f6a53d510a501d1a9105c468cd0458e3d8185510a36337',
    SEARCH_EXEC: '13be07a3853f738b8c4eca33005e2770786a29fa02ceeb16be905bfac6bb8497',
    fit.OUT/'completion.json': '36e5f7f38660e0de902afc7232b29690fb6f2c74c051853b33f3b11ee333dfdd',
    gauge.OUT/'gauges.json': '59660c20fac0f0c5907485db4fb1a7e5c60c82205812c663005e7a51e33eadbe',
}


def layer_hashes(bank):
    return {n: kv.sha_tensor(tensor) for n, tensor in bank.items()}


def calibration():
    done, spec = kv.read(fit.OUT/'completion.json'), kv.read(fit.OUT/'protocol.json')
    ex, protocol, implementation = (kv.read(p) for p in (SEARCH_EXEC, kv.OUT/'protocol.json', kv.OUT/'implementation.json'))
    require(all(kv.digest(p) == h for p,h in HISTORICAL.items()) and
            ex['protocol_sha256'] == implementation['protocol_sha256'] == HISTORICAL[kv.OUT/'protocol.json'] and
            ex['implementation_sha256'] == HISTORICAL[kv.OUT/'implementation.json'] and
            ex['fit_sha256'] == HISTORICAL[fit.OUT/'completion.json'] and
            ex['native_config_sha256'] == spec['source_config_sha256'] == kv.digest(kv.CONFIG) and
            implementation['calibration_protocol_sha256'] == done['protocol_sha256'] and
            all(kv.digest(ROOT/p) == h for p,h in {**implementation['sources'],**spec['source']}.items()),
            'Historical FID200 implementation, frozen physical calibration or search execution changed')
    sources = {label: fit.OUT/file for label,file in (
        ('protocol_sha256','protocol.json'), ('fit_sha256','fit.json'),
        ('checkpoint_sha256','weights.safetensors'), ('native_contract_sha256','native_contract.json'))}
    require(done['status'] == 'measured' and done['diagnostic_count'] == spec['diagnostic_count'] == 60 and
            done['native_layer_count'] == len(kv.KV) == 56 and spec['fit_count'] == 250 and
            spec['layer_names'] == kv.KV and set(done['diagnostic_mse']) == set(kv.KV) and
            all(kv.digest(p) == done[k] for k,p in sources.items()) and
            kv.read(sources['fit_sha256'])['contract_sha256'] == done['native_contract_sha256'],
            'Incomplete calibration evidence')
    rows = []
    for name in ('fit','diagnostic'):
        p = fit.OUT/(name+'_manifest.json')
        require(kv.digest(p) == spec[name+'_manifest_sha256'], 'Changed calibration rows')
        rows.extend(kv.read(p))
    require({r['id']:kv.digest(fit.cache_path(r)) for r in rows} == spec['embedding_hashes'] and
            {n:kv.digest(kv.STATE/(n+'.pt')) for n in kv.KV} == spec['state_layer_hashes'],
            'Different calibration embeddings or K/V checkpoint bytes')
    original_proposed = fit.load_calibration()
    release, aliases, physical = kv.candidate_weights({k:p[0] for k,p in original_proposed.items()},
                                                       {k:p[1] for k,p in original_proposed.items()})
    require(protocol['candidates'] == [list(g) for g in kv.POINTS.values()] and
            list(kv.POINTS) == list(release) == ex['arms'] and
            aliases == ex['aliases'] == {a:a for a in kv.POINTS} and physical == ex['packed_weights'],
            'Different candidate gains, order, aliases or physical original-basis matrices')
    return release, aliases, physical, done, protocol


@torch.inference_mode()
def prepare():
    release, aliases, physical, done, protocol = calibration()
    gauges = gauge.load_gauges()
    layers = gauges['layers']
    require(FIXED <= set(layers) and len(layers) == 280 and len(FIXED) == 28 and
            set(kv.KV) <= (set(layers) - FIXED), 'A candidate updates a fixed-order or missing site')
    banks = dict(release=release, hybrid={
        arm:{n:gauge.project_up(n,w,gauges) for n,w in weights.items()} for arm,weights in release.items()})
    hashes = {mode:{a:layer_hashes(w) for a,w in banks[mode].items()} for mode in BACKENDS}
    aggregates = {mode:{a:kv.objhash(h) for a,h in hashes[mode].items()} for mode in BACKENDS}
    counts = {}
    for mode, role in zip(BACKENDS, ('original','folded'), strict=True):
        baseline = hashes[mode][kv.BASE]
        require(baseline == {n:layers[n][role]['up'] for n in kv.KV}, 'Base UP differs from '+role+' gauge')
        counts[mode] = {}
        for a,gains in kv.POINTS.items():
            changed = {n for n in kv.KV if hashes[mode][a][n] != baseline[n]}
            require(changed == {n for n in kv.KV if gains[int(n.endswith('to_v'))] != 0},
                    'Unexpected changed K/V set in '+mode+' '+a)
            counts[mode][a] = len(changed)
        require(len(set(aggregates[mode].values())) == len(kv.POINTS), 'Duplicate packed candidate in '+mode)
    require(aggregates['release'] == physical, 'Different aggregate release identity')
    library = lattice.DEFAULT_LIBRARY
    build = kv.read(library.with_name('build.json'))
    require(kv.digest(library) == build['library_sha256'] and
            kv.digest(ROOT/'src/blackwell_quant/research/cuda/lattice_down.cu') == build['source_sha256'],
            'Different fused hybrid library')
    paths = [*HISTORICAL, Path(__file__), Path(lattice.__file__), Path(gauge.__file__), library,
             library.with_name('build.json'), gauge.OUT/'design.json', gauge.OUT/'results.json',
             fit.OUT/'protocol.json', fit.OUT/'fit.json', fit.OUT/'weights.safetensors', fit.OUT/'native_contract.json']
    evidence = dict(signatures=aggregates, layer_sha256=hashes, changed_layers=counts, aliases=aliases,
                    candidate_order=list(kv.POINTS), fit_sha256=HISTORICAL[fit.OUT/'completion.json'],
                    calibration_protocol_sha256=done['protocol_sha256'], gauge_sha256=HISTORICAL[gauge.OUT/'gauges.json'],
                    library_sha256=build['library_sha256'], settings=protocol['settings'],
                    source_files={str(p.relative_to(ROOT)):kv.digest(p) for p in paths})
    return banks, evidence


class Deployment:
    """Keep all candidate UPs resident and refresh closures after a same-backend weight switch."""

    def __init__(self, banks, choices):
        require(bool(choices) and all(b in BACKENDS and a in kv.POINTS for b,a in choices.values())
                and len(set(map(tuple, choices.values()))) == len(choices), 'Invalid or duplicate deployment choice')
        self.current = None
        self.choices = dict(choices)
        self.engine = lattice.Deployment()
        try:
            self._install(banks)
        except BaseException:
            self.restore()
            raise

    @torch.inference_mode()
    def _install(self, banks):
        e = self.engine
        require(e.fixed_sites == FIXED and len(e.cores) == 280 and set(e.folded) == set(e.cores)-FIXED and
                len(e.folded) == 252 and set(kv.KV) <= set(e.folded), 'Different hybrid routing')
        self.stock = {mode:{n:bank[n]['up'] for n in kv.KV} for mode,bank in (
            ('release',e.release),('hybrid',e.folded))}
        for mode in BACKENDS:
            require(layer_hashes(self.stock[mode]) == layer_hashes(banks[mode][kv.BASE]),
                    'Resident base UPs differ in '+mode)
        self.resident = {}
        checks = {}
        for label,(mode,a) in self.choices.items():
            host = banks[mode][a]
            require(set(host) == set(kv.KV) and all(t.dtype == torch.bfloat16 and t.device.type == 'cpu'
                    and t.is_contiguous() and t.shape == e.cores[n].proj_up.shape for n,t in host.items()),
                    'Invalid packed CPU bank for '+label)
            self.resident[label] = {n:t.to(e.cores[n].proj_up.device,copy=True) for n,t in host.items()}
            self.activate(label)
            readback = {n:kv.sha_tensor(e.cores[n].proj_up) for n in kv.KV}
            require(readback == layer_hashes(host), 'Physical UP readback differs at '+label)
            if mode == 'release':
                require(all(vars(c).get('quantize',lattice.MISSING) is e.methods[n][1] for n,c in e.cores.items()),
                        'Release quantize override remains installed')
            else:
                require(all(c.quantize is e.fixed_calls[n] if n in FIXED else
                            'quantize' in vars(c) and c.quantize is not e.methods[n][0]
                            for n,c in e.cores.items()), 'Wrong hybrid quantize routes')
            checks[label] = dict(backend=mode, candidate=a, up_sha256=kv.objhash(readback), layer_sha256=readback)
        self.validation = dict(single_pipeline=True, engine=e.validation, arms=checks)
        self.restore()

    @torch.inference_mode()
    def activate(self, label):
        require(label in self.choices, 'Unknown deployment label')
        if self.current == label:
            return
        e = self.engine
        mode, a = self.choices[label]
        destination = e.release if mode == 'release' else e.folded
        try:
            for n,up in self.resident[label].items():
                destination[n]['up'] = up
            if e.current != mode:
                e.activate(mode)
            else:
                for n,up in self.resident[label].items():
                    c = e.cores[n]
                    c.proj_up.copy_(up)
                    if mode == 'hybrid':
                        c.quantize = lattice.fused.make_quantize(c, lattice=True, matched_down=c.proj_down,
                                                               matched_up=c.proj_up, library=e.library)
            self.current = label
        except BaseException:
            self.restore()
            raise

    def restore(self):
        self.current = None
        self.engine.restore()
        if hasattr(self, 'stock'):
            for mode,destination in (('release',self.engine.release),('hybrid',self.engine.folded)):
                for n,up in self.stock[mode].items():
                    destination[n]['up'] = up

    def image(self, label, row):
        require(label in self.choices and self.current == label, 'Activate the requested physical arm before generation')
        return self.engine.image(self.choices[label][0],row)
