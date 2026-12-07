"""Register the schnell terminal-gain FID128 fit and its separate ordinary four-step FID400."""
from collections import Counter
from pathlib import Path
from importlib.metadata import version

from audit_next_round_data import lexical
from blackwell_quant.evaluation import DEFAULT_ASSETS, load_manifest
from compare_flux_supervisors import read, row_hash
from pixart_last_step_paired2000 import groups, objhash
from search_fid_features import ROOT, digest
from search_flux_gains import BASE, save, source_metadata

PARENT = ROOT / 'results/flux/direct_fid_gains_v1'
OUT = PARENT.parent / 'terminal_gain_fid_v1'
SEARCH = ROOT / 'artifacts/data/search.json'
CONFIRM = ROOT / 'results/sana/depth_fid_v1/confirm400.json'
FINAL = ROOT / 'results/fid_protocol/final5000.json'
STATIC = PARENT / 'selection.json'
OBSERVATION = PARENT.parent / 'phase_local_error_v1/measurements.json'
ROLES = ('unit', 'terminal', 'static', 'official')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def disjoint(left, right):
    for key, transform in [('id', str), ('filename', str), ('prompt', lexical)]:
        a, b = ({transform(r[key]) for r in x} for x in (left, right))
        require(len(a) == len(left) and len(b) == len(right) and not a.intersection(b),
                'Duplicate or overlapping ' + key)


def register():
    donor = read(PARENT / 'design.json')
    static = read(STATIC)
    require((donor['model'], donor['train_base'], donor['steps'], donor['guidance'], donor['resolution'],
             donor['text_length'], donor['initial_step'], donor['rounds']) == ('schnell','custom',4,0.,1024,256,.0625,2),
            'Unexpected parent FLUX schedule or optimizer')
    require(all(digest(ROOT / p) == h for p, h in donor['source_sha256'].items()) and
            all(digest(ROOT / 'artifacts/models/flux' / p) == h for p, h in donor['base_component_hashes'].items()) and
            all(version(k) == v for k, v in donor['package_versions'].items()) and
            donor['source'] == source_metadata('schnell', Path(donor['source']['custom']['source_config'])) and
            donor['feature_policy']['extractor_sha256'] == digest(DEFAULT_ASSETS / 'inception-2015-12-05.pt'),
            'Different source code, native model or evaluator')
    search = load_manifest(SEARCH)[:128]
    confirm = load_manifest(CONFIRM)
    final = load_manifest(FINAL)
    require(digest(SEARCH) == donor['search']['sha256'] and row_hash(search) == donor['search']['selected_rows_sha256'] and
            [digest(Path(r['reference_image'])) for r in search] == donor['search']['reference_image_sha256'],
            'Different search cohort, seeds or reference images')
    require(digest(CONFIRM) == 'fedbb6e90e7fc29d7c77b683698d11e8bd2a0e2e5a549f827ce0bf22371703ac' and
            digest(FINAL) == '8855ebb89b493ec9279582936b744c522e935e348972731733ea15778c6a6a2f' and
            sorted(Counter(r['category'] for r in confirm).values()) == [40] * 10,
            'Different independent confirmation or reserved terminal rows')
    for other in (search, load_manifest(Path(donor['confirm']['path']))[:256], final):
        disjoint(confirm, other)
    disjoint(search, final)
    path = OUT / 'protocol.json'
    require(path.exists() or not any((OUT / part).exists() for part in ['fit', 'ordinary', 'confirmation.json']),
            'Register the phase study before scoring')
    spec = dict(model='FLUX.1-schnell', source='custom native NVFP4 SVD rank32, 304 fused groups', steps=4,
                resolution=1024, batch_size=1, attention_groups=152, feed_forward_groups=152, unit=list(BASE),
                static_winner=static['chosen'], counts=dict(search=128, confirm=400),
                manifest_sha256=dict(search=digest(SEARCH), confirm=digest(CONFIRM), final=digest(FINAL)),
                ordered_rows_sha256=dict(search=row_hash(search), confirm=row_hash(confirm)),
                confirm_reference_sha256=objhash([digest(Path(r['reference_image'])) for r in confirm]),
                confirm_groups_sha256=objhash(groups(confirm).tolist()), physical_roles=list(ROLES),
                source_files={str(p.relative_to(ROOT)): digest(p) for p in
                              (Path(__file__), OWNING_DESIGN, STATIC, OBSERVATION, PARENT/'rounds/0.json', PARENT/'rounds/1.json')},
                feature_policy=donor['feature_policy'], generation_tf32=donor['generator_tf32'],
                fit='Keep calls 1..3 at unit gains. Use the frozen 128 prompts and shared ordinary-native prefix. Center is the original captured complete pipeline PNG. Use an independent unit suffix solely to measure numerical drift. Compare both signed moves for both gain families, at radii 1/16 then 1/32 about each current incumbent. The lowest actual PNG FID wins in each round, ties retain incumbent. Record prefix/suffix call counts separately from deployment.',
                confirmation='If the FID128 winner is non-unit, measure four ordinary independent deployments on 400 new prompts. Primary terminal winner minus all-step FID128 winner. Secondary contrasts to custom unit and official. Collect the 4x3 warmups and 4x10 timed calls in one randomized interleaved block, with the two phase switches inside the terminal timed call.',
                final_gate='Allow the terminal winner into common 5000 only if its ordinary FID400 is strictly below custom unit, static winner and official, and median time is <=1.05 times both native control medians. Frozen FID128 ties retaining unit close this comparison before fresh confirmation.')
    require(spec['static_winner'] == [.96875, 1.] and donor['generator_tf32'] == dict(cudnn=True, matmul=False),
            'Unexpected all-step control')
    save(path, spec, immutable=True)
    return spec, search, confirm


OWNING_DESIGN = PARENT / 'design.json'

if __name__ == '__main__':
    register()
