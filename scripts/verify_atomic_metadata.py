"""CPU interruption checks using temporary metadata only, never research data."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from atomic_metadata import atomic_write_text
import run_experiments as runner


class ReachedPipeline(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = []
    root = Path(__file__).resolve().parents[1]
    frozen_paths = list((root / 'src/blackwell_quant').glob('*.py')) + [root / 'scripts/score_runs.py']
    frozen_before = {str(p.relative_to(root)): runner.sha256_file(p) for p in frozen_paths}
    with tempfile.TemporaryDirectory(prefix='metadata_recovery_checks_') as scratch:
        directory = Path(scratch)
        path = directory / 'metadata.json'
        atomic_write_text(path, '{"stable": true}')
        stat = path.stat()
        atomic_write_text(path, '{"stable": true}')
        assert path.stat().st_ino == stat.st_ino and path.stat().st_mtime_ns == stat.st_mtime_ns
        checks.append('identical metadata preserves inode, modification time and bytes')
        with patch.object(Path, 'replace', side_effect=OSError('interrupted publication')):
            try:
                atomic_write_text(path, '{"new": true}')
            except OSError:
                pass
            else:
                raise AssertionError('injected failure was ignored')
        assert path.read_text() == '{"stable": true}' and not list(directory.glob('*.tmp'))
        checks.append('publication failure preserves previous JSON and cleans temporary file')

        actual_temporary = tempfile.NamedTemporaryFile

        class BrokenWrite:
            def __init__(self, *a, **kw):
                self.stream = actual_temporary(*a, **kw)
                self.name = self.stream.name
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                self.stream.close()
            def write(self, data):
                self.stream.write(data[:4])
                raise OSError('interrupted temporary write')

        with patch('atomic_metadata.tempfile.NamedTemporaryFile', BrokenWrite):
            try:
                atomic_write_text(path, '{"new": true}')
            except OSError:
                pass
            else:
                raise AssertionError('injected write failure was ignored')
        assert path.read_text() == '{"stable": true}' and not list(directory.glob('*.tmp'))
        checks.append('partial temporary write never exposes partial destination')

        manifest = directory / 'input.json'
        rows = [{'id': 'synthetic_a', 'filename': 'synthetic_a', 'prompt': 'synthetic metadata check',
                 'seed': 123, 'split': 'search'}]
        manifest.write_text(json.dumps(rows))
        output = directory / 'generation'
        argv = ['run_experiments.py', 'generate', '--model', 'sana', '--manifest', str(manifest),
                '--output', str(output), '--resolution', '1024']

        def run_to_pipeline():
            with patch.object(sys, 'argv', argv), \
                 patch.object(runner.torch.cuda, 'get_device_name', return_value='CPU fixture only'), \
                 patch.object(runner, 'embedding_provenance', return_value={'fixture': True}), \
                 patch.object(runner, 'load_pipeline', side_effect=ReachedPipeline):
                runner.main()

        actual_replace = Path.replace
        def fail_config(source, destination):
            if Path(destination).name == 'config.json':
                raise OSError('interrupted fresh config publication')
            return actual_replace(source, destination)

        with patch.object(Path, 'replace', fail_config):
            try:
                run_to_pipeline()
            except OSError:
                pass
            else:
                raise AssertionError('config publication did not fail')
        assert json.loads((output / 'manifest.json').read_text()) == rows
        assert not (output / 'config.json').exists()
        try:
            run_to_pipeline()
        except ReachedPipeline:
            pass
        else:
            raise AssertionError('retry did not reach pipeline construction')
        checks.append('fresh manifest-first interruption retries successfully through real generator metadata path')

        original = {name: (output / name).read_bytes() for name in ['config.json', 'manifest.json']}
        for name in original:
            (output / name).write_bytes(b'{truncated')
            try:
                run_to_pipeline()
            except json.JSONDecodeError:
                pass
            else:
                raise AssertionError('damaged scientific provenance was accepted')
            assert (output / name).read_bytes() == b'{truncated'
            (output / name).write_bytes(original[name])
        checks.append('damaged scientific config and manifest fail explicitly without reconstruction')

        weights = directory / 'weights'
        weights.mkdir()
        (weights / 'layer.pt').write_bytes(b'synthetic actual artifact bytes for fingerprint check')
        expected = hashlib.sha256(json.dumps({'layer.pt': runner.sha256_file(weights / 'layer.pt')},
                                             sort_keys=True).encode()).hexdigest()
        with patch.object(runner, 'ROOT', directory):
            assert runner.state_fingerprint(weights) == expected
            cache = next((directory / 'artifacts/fingerprints').glob('*.json'))
            for corrupt in ['{truncated', '[]', '{"layer.pt": {"sha256": "wrong"}}']:
                cache.write_text(corrupt)
                with patch.object(runner, 'sha256_file', wraps=runner.sha256_file) as real_hash:
                    assert runner.state_fingerprint(weights) == expected
                    assert real_hash.call_count == 1
                assert json.loads(cache.read_text())['layer.pt']['sha256'] == runner.sha256_file(weights / 'layer.pt')
            with patch.object(runner, 'sha256_file', wraps=runner.sha256_file) as real_hash:
                assert runner.state_fingerprint(weights) == expected
                assert real_hash.call_count == 0
        checks.append('malformed fingerprint cache rehashes actual artifact, preserves identity and reuses valid cache')
    assert frozen_before == {str(p.relative_to(root)): runner.sha256_file(p) for p in frozen_paths}
    result = {'status': 'ok', 'scope': 'CPU synthetic metadata interruption verification only',
              'checks': checks, 'count': len(checks), 'gpu_used': False,
              'frozen_sources_unchanged': frozen_before,
              'source_sha256': {name: runner.sha256_file(root / name) for name in
                                ['scripts/atomic_metadata.py', 'scripts/run_experiments.py',
                                 'scripts/verify_atomic_metadata.py']}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'checks': len(checks), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
