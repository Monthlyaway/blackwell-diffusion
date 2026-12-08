"""Freeze the two repeated-image FID selectors before any target scoring."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from atomic_metadata import atomic_write_text

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/reports/repeated_fid_moments_v1'
TARGET=ROOT/'results/sana/public_velocity_fd_fid_v1'
DONOR=ROOT/'results/sana/public_velocity_fid_v1'
ARMS=['stock','static','moment']
PAIRS=[('static','stock'),('moment','stock'),('moment','static')]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def stage_state():
    snapshot={}
    for root in (DONOR,TARGET):
        levels={}
        for stage in ('search-a','search-b','confirm'):
            folder=root/stage
            levels[stage]=dict(exists=folder.exists(),executions=len(list(folder.rglob('execution.json'))),
                               sealed_rows=len(list(folder.glob('rows/*.json'))),features=len(list(folder.rglob('*.npz'))),
                               score=(folder/'completion.json').exists())
        levels.update({name:(root/(name+'.json')).exists() for name in ('selection','confirmation','completion')})
        snapshot[root.name]=levels
    return snapshot


def register():
    spec=read(TARGET/'protocol.json')
    assert spec['arms']==ARMS and sha(DONOR/'protocol.json')==spec['donor_protocol']
    record=dict(primary_source=str(TARGET.relative_to(ROOT)),target_protocol=sha(TARGET/'protocol.json'),
        donor_protocol=spec['donor_protocol'],physical=spec['physical'],panels=spec['panels'],scorer=spec['scorer'],
        ties=ARMS,panels_n=dict(search=400,confirmation=400),search_sessions=['search-a','search-b'],
        selector_a='Per physical head, mean of two ordinary unbiased-sample-covariance CleanFID400 scores against the same real feature matrix.',
        selector_b='Gaussian FID with generated mean (m1+m2)/2 and covariance (C1+C2)/2. Cj uses denominator n-1 about its own pass mean. Real Y is unchanged. Use the nuclear norm of [X1-m1;X2-m2]/sqrt(2(n-1)) times centered Y.T/sqrt(n-1). Select each minimum with exact tie order stock/static/moment.',
        gap='A minus B = ||m1-m2||^2/4 plus covariance Jensen gap; report separately. Identical passes recover one-pass FID. Matched prompts are not 800 IID observations.',
        primary='On the distinct original three-head confirmation panel, report FID400(B choice) minus FID400(A choice) and the registered ten category-balanced paired deletion group t(9) interval. If physical choices coincide report exact structural zero and no independent selector comparison.',
        secondary='For each selector report chosen confirmation FID and regret versus the lowest observed three-arm confirmation FID. For each signed edge (static-stock,moment-stock,moment-static), compare the A or B search difference with the ordinary confirmation difference, report signed and absolute errors and descriptive MAE across the three dependent edges.',
        pairs=PAIRS,pilot='Historical feasibility only: if original SANA public_bias search80 and repeat80 have commensurate features, reference matrix, rows and identical physical arms, report the same scores, decisions and gap components across their shared measured physical arms. No holdout inference or fitted hyperparameters from this pilot.',
        exposure='Capture stage state before scores. Freeze choices before opening any confirmation measurements. Claim prospective selection only when an independently timestamped fit precedes any target confirmation scoring. One study, fixed seeds and arm/process confounding during search.',
        analysis_budget='Zero new images. No fitting, candidate augmentation or parameter tuning. No final5000 inputs.',
        registration_sha256=sha(Path(__file__)))
    # Convert tuples to JSON lists before comparing an existing protocol.
    record=json.loads(json.dumps(record))
    target=OUT/'protocol.json'
    if target.exists():
        saved=read(target)
        if {k:v for k,v in saved.items() if k not in ('utc','stage_state')}!=record:
            raise ValueError('Study registration changed')
        return saved
    state=stage_state()
    if any(info[s]['features'] or info[s]['score'] for info in state.values() for s in ('search-a','search-b','confirm')) or any(
            info[k] for info in state.values() for k in ('selection','confirmation','completion')):
        raise ValueError('Target or donor scoring has already begun')
    record.update(utc=datetime.now(timezone.utc).isoformat(),stage_state=state)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_write_text(target,json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return record


if __name__=='__main__':
    print(json.dumps(register(),indent=2))
