"""Freeze equal-generation-budget prompt and process assignments for two SANA studies."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from atomic_metadata import atomic_write_text
from sana_repeated_fid_register import ROOT, read, sha

OUT = ROOT / 'results/reports/sana_budget_fid_v1'
SANA = ROOT / 'results/sana'
MID = SANA / 'midpoint_history_image_fid_v1'
HEAD = SANA / 'public_velocity_fd_fid_v1'
DONOR = SANA / 'public_velocity_fid_v1'
SEARCH = ROOT / 'results/fid_protocol/search400.json'
TRAIN = ROOT / 'results/fid_protocol/real_fit2500'
SALT = 'sana-equal-budget-fid-v1'
N_HISTORY = 32
PASSES = ('search-a', 'search-b')
MID_ARMS = ('stock', 'fd', 'mse')
HIST_ARMS = ('stock', 'static', 'moment')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def objhash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def category_order(rows, indices, salt):
    parts = defaultdict(list)
    for i in indices:
        parts[rows[i]['category']].append(i)
    return [sorted(parts[c], key=lambda i: hashlib.sha256(f'{SALT}/{salt}/{rows[i]["id"]}'.encode()).digest())
            for c in sorted(parts)]


def split(rows, salt):
    parts = category_order(rows, range(len(rows)), salt)
    require(list(map(len, parts)) == [40]*10, 'Expected 40 distinct prompts in each of 10 categories')
    return [[i for group in parts for i in group[offset:offset+20]] for offset in (0, 20)]


def allocation(rows, fold, salt):
    parts = category_order(rows, fold, salt+'/nested')
    require(list(map(len, parts)) == [20]*10, 'Expected 20 prompts per category in the 200-prompt fold')
    nested = [i for group in parts for i in group[:10]]
    others = [i for group in parts for i in group[10:]]
    groups = category_order(rows, nested, salt+'/pass') + category_order(rows, others, salt+'/pass')
    a, b = ([i for group in groups for i in group[start:start+5]] for start in (0, 5))
    require(len(set(a)) == len(set(b)) == len(set(nested)) == 100 and set(a).isdisjoint(b)
            and set(a+b) == set(fold) and len(set(a) & set(nested)) == 50, 'Unmatched per-pass budgets')
    return dict(unique_a=sorted(a), unique_b=sorted(b), repeated=sorted(nested))


def historical_allocations(rows):
    for j in range(N_HISTORY):
        salt = f'historical/{j:02d}'
        fold = split(rows, salt+'/fold')[0]
        yield allocation(rows, fold, salt)


def register():
    mid, head, pool = (read(p/'protocol.json') for p in (MID, HEAD, TRAIN))
    receipt = read(TRAIN/'real_fit2500.json')
    require(sha(MID/'protocol.json') == '2ccbdfe6bd5733d153439ad0d89d9edb6c838f43ca7610abfb80b4453ac58980'
            and tuple(mid['arms']) == MID_ARMS and tuple(head['arms']) == HIST_ARMS
            and head['donor_protocol'] == sha(DONOR/'protocol.json'), 'Midpoint or historical candidate definitions changed')
    rows = read(SEARCH)
    require(len({r['id'] for r in rows}) == 400 and sha(SEARCH) == mid['search']['manifest_sha256']
            == head['panels']['search']['manifest_sha256'] == pool['excluded']['search400']['manifest_sha256']
            and objhash(rows) == mid['search']['ordered_rows_sha256'], 'Different or overlapping query source')
    require(sha(TRAIN/'manifest.json') == pool['manifest_sha256'] and sha(TRAIN/'protocol.json') == receipt['source']['protocol_sha256']
            and pool['scoring']['weights_sha256'] == mid['scorer']['weights'] == head['scorer']['weights']
            and pool['scoring']['evaluation_source_sha256'] == mid['scorer']['extractor_sha256'] == head['scorer']['extractor_sha256'],
            'Different optimization reference or feature extractor')
    folds = split(rows, 'midpoint/fold')
    require(set(folds[0]).isdisjoint(folds[1]) and set(folds[0]+folds[1]) == set(range(400)), 'Overlapping midpoint folds')
    study = dict(assignment_source_sha256=sha(Path(__file__)), salt=SALT, indices='Zero-based positions of the SHA-256 bound search400 manifest.',
                 search_manifest_sha256=sha(SEARCH), search_rows_sha256=objhash(rows), search_categories=dict(Counter(r['category'] for r in rows)),
                 real_train={f:sha(TRAIN/f) for f in ('protocol.json','manifest.json','real_fit2500.json')}, real_bank_sha256=receipt['sha256'],
                 per_candidate_generation_budget=200, search_passes=list(PASSES),
                 unique='200 distinct prompts, 20 in each MJHQ category. Select one of two same-seed fresh process passes per prompt, exactly 100 from each pass. Compute one ordinary Gaussian FID against the 2500 fixed fitting references.',
                 repeated='100 nested prompts, 10 per category. Compute one ordinary FID per pass of 100 generations against the same 2500 references, then take the arithmetic mean. Each process contributes 100 images per candidate under both rules. Half of the shared 100 prompts use each pass in the unique rule.',
                 decision='Each rule chooses minimum full-precision score, with candidate order as listed for exact ties. Use the same row/pass mapping for every candidate.',
                 historical=dict(arms=list(HIST_ARMS), protocol_sha256=sha(HEAD/'protocol.json'), donor_sha256=sha(DONOR/'protocol.json'),
                     readouts='32 fixed overlapping balanced resamples. For each report choices, selected independent matched FID400, regret from the observed best, and unique minus repeated selected holdout FID. Summarize choice counts, mean regret and observed-best counts without inferential tests.',
                     exposure='The independent three-arm confirmation and earlier small-budget decisions are known. Sampling is retrospective. Moment used separate native search processes from stock/static.',
                     allocations_sha256=[objhash(p) for p in historical_allocations(rows)], holdout_completion_sha256=sha(HEAD/'completion.json')),
                 prospective=dict(arms=list(MID_ARMS), protocol_sha256=sha(MID/'protocol.json'),
                     panels=[dict(fold=sorted(f), **allocation(rows, f, f'midpoint/{i}')) for i,f in enumerate(folds)],
                     readouts='In each direction fit both rules on one preassigned 200-prompt fold. Evaluate all arms on the other fold with its 200 matched real images, computing ordinary FID200 separately for each pass and averaging. Report choices, chosen holdout scores and regret against the observed best. Report both directional differences unique minus repeated separately. Same upstream two processes are reused across disjoint prompts.',
                     upstream='Neither selection nor evaluation from this analysis modifies the upstream study.'),
                 limits='Different generated sample counts per fitted FID have different finite-sample bias. Compare decisions on common holdouts, not levels across rules. Seeds are shared within prompts, and repeated passes and resamples are dependent. No new image generation or inference latency measurement.')
    path = OUT/'protocol.json'
    if path.exists():
        saved = read(path)
        require(saved['design'] == study, 'Changed frozen allocation protocol')
        return saved
    state = {s:(MID/s).exists() for s in (*PASSES, 'selection.json', 'confirm', 'confirmation.json')}
    require(not any(state.values()), 'Midpoint image search already started before assignment release')
    OUT.mkdir(exist_ok=True, parents=True)
    record = dict(utc=datetime.now(timezone.utc).isoformat(), midpoint_pre_search=state, design=study)
    write(path, record)
    return record


if __name__ == '__main__':
    register()
