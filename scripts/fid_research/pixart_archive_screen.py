"""Compare direct FID and ImageReward on the historical 42-configuration PixArt screen."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr, t

from atomic_metadata import atomic_write_text
from search_fid_features import fid_terms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pixart/archive_screen_fid_v1'
ORIGINAL = ROOT / 'results/pixart/selection'
MANIFEST = ROOT / 'artifacts/data/search.json'
ARCHIVE = ROOT / 'results/reports/search128_fid.json'
BASE = 'svd_iter_r32'
BF16 = 'bf16'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        require(read(path) == value, f'Changed inputs or design at {path}')
    else:
        atomic_write_text(path, data)


def prepare():
    screen, rows, archive = read(ORIGINAL/'screen32.json'), read(MANIFEST), read(ARCHIVE)
    arms = [Path(x['run']).name for x in screen['ranking']]
    require(len(arms) == len(set(arms)) == 42 and len(rows) == 128 and
            len({x['prompt'].casefold().strip() for x in rows}) == len({x['id'] for x in rows}) == 128 and
            screen['evaluated_ids'] == [r['id'] for r in rows[:32]] and
            archive['count'] == len(rows) and archive['manifest_sha256'] == digest(MANIFEST),
            'Different historical screen or overlapping rows')
    seconds = {}
    for arm in [*arms, BF16]:
        folder = ORIGINAL/'screen32_metadata'/arm
        samples = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        require(len(samples) == 32 and [x['warmup'] for x in samples] == [True]+[False]*31 and
                [(x['filename'], x['seed']) for x in samples] == [(x['filename'], x['seed']) for x in rows[:32]]
                and all(np.isfinite(x['seconds']) and x['seconds'] > 0 for x in samples), 'Wrong screen timing '+arm)
        seconds[arm] = median(x['seconds'] for x in samples if not x['warmup'])
    cohort = [{k:row[k] for k in ('id','category','seed','filename')} for row in rows]
    donor = {row['method']:row['feature_cache_sha256'] for row in archive['runs'] if row['model'] == 'pixart'}
    primary = sorted(a for a in arms if seconds[a] <= 1.05*seconds[BASE])
    spec = dict(
        question='On the original PixArt-Σ quantization candidate set, what would minimizing measured image FID '
                 'have chosen instead of maximizing ImageReward with the same data and latency budget?',
        scope='Retrospective. The original ImageReward screen selected eight survivors for expansion. Historical '
              'FID128 was published for the expanded set. Some original PNGs may have been rerendered on expansion. '
              'Only the exact image bytes used for ImageReward or authenticated features of those bytes can enter the screen.',
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (ORIGINAL/'screen32.json',
            ORIGINAL/'confirm128.json', ARCHIVE, MANIFEST)},
        methods=sorted(arms), quality_control=BF16, screen_rows=cohort[:32], validation_rows=cohort[32:],
        primary=dict(latency_limit_vs_svd32=1.05, baseline=BASE, eligible=primary,
            timing='Median original generation seconds on the 31 post-warmup rows. The original 42 runs had separate timing sessions.'),
        rule='Minimize exact float64 empirical Clean-FID32 between 32 ordinary generated PNGs and their 32 matched '
             'MJHQ images. Break exact ties by method name. ImageReward maximizes archived mean, then archived CLIP, '
             'then sorts by method name. Report all originally eligible quantized configurations and the fixed time-constrained set. '
             'Show the BF16 control separately. Compare both rank lists, top-eight overlap and physical aliases.',
        validation='Evaluate on the disjoint remaining 96 rows for every arm with a full authenticated bank. '
                   'Retain missing scores for winners without a bank. A restricted comparison picks both winners among '
                   'the eligible arms with complete 96 rows before using 96 scores. Use an identical CPU Clean-FID scorer. '
                   'Report pairwise FID-selector minus IR-selector and SVD32. Eight paired groups of 12 from category/ID '
                   'sort then index modulo eight. Approximate t(7) intervals describe sensitivity to rows at fixed seeds. '
                   'The 96 rows are disjoint from the 32 used for selection. Historical ImageReward conditioned the '
                   'expanded set and the complete FID128 outcomes were previously published. No final5000 changes.',
        expanded_feature_sha256=donor, reference128_sha256=digest(ROOT/'artifacts/fid_features/search128/real.npz'),
        median_seconds=seconds, categories32=dict(Counter(x['category'] for x in rows[:32])))
    freeze(OUT/'protocol.json', spec)
    return spec, screen, rows, archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare'])
    parser.parse_args()
    prepare()
