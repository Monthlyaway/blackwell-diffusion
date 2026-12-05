"""Bind search-only batching measurements to the current inference protocol."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(config):
    keys = ('model', 'resolution', 'denoising_steps', 'execution_kind',
            'execution_system', 'state_fingerprint', 'native_checkpoint_sha256',
            'activation_groups', 'encoder_provenance', 'torch', 'diffusers')
    result = {key: config.get(key) for key in keys}
    result['runtime_sha256'] = {k: v for k, v in config['runtime_sha256'].items()
                                if k != 'batching.py'}
    return result


def validate(report_path, model, size, bf16_run, baseline_run):
    report = json.loads(Path(report_path).read_text())
    if (report.get('model') != model or not report.get('search_only')
            or report.get('manifest_sha256') != sha(ROOT/'artifacts/data/search.json')
            or report.get('batching_sha256') != sha(ROOT/'src/blackwell_quant/batching.py')):
        raise ValueError('Batching report model/data/implementation differs')
    expected = {'bf16': Path(bf16_run).resolve(), 'native': Path(baseline_run).resolve()}
    accepted = []
    for role, source in expected.items():
        candidates = [r for r in report['results'] if r.get('status') == 'ok'
                      and r.get('batch_size') == size and r.get('role') == role
                      and Path(r.get('source_run', '')).resolve() == source]
        if len(candidates) != 1:
            raise ValueError('Require one distinct matching batching result for '+role)
        result = candidates[0]
        current = json.loads((source/'config.json').read_text())
        if identity(current) != identity(result['source_config']):
            raise ValueError('Batching source inference protocol changed')
        target = Path(result['target_run'])
        for filename, digest in result['target_fingerprints'].items():
            if sha(target/filename) != digest:
                raise ValueError('Batched evidence changed: '+filename)
        config = json.loads((target/'config.json').read_text())
        if (identity(config) != identity(current) or config.get('generation_batch_size') != size
                or config['execution_kind'] != role
                or config['runtime_sha256'].get('batching.py') != report['batching_sha256']):
            raise ValueError('Batched result does not match requested control')
        accepted.append(result)
    return accepted
