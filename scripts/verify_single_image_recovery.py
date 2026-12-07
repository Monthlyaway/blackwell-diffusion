"""CPU fault injection for synthetic PNG/JSONL recovery, never research scores."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from PIL import Image

from single_image_io import SingleImageTimings, atomic_save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = []
    root = Path(__file__).resolve().parents[1]
    runtime_names = ('runtime.py', 'quantizer.py', 'native.py', 'flux_fused.py', 'artifacts.py', 'evaluation.py')
    frozen = {name: hashlib.sha256((root / 'src/blackwell_quant' / name).read_bytes()).hexdigest()
              for name in runtime_names}
    with tempfile.TemporaryDirectory(prefix='synthetic_single_image_recovery_') as scratch:
        directory = Path(scratch)
        path = directory / 'samples.jsonl'
        row = {'filename': 'synthetic_a', 'seed': 123}
        other = {'filename': 'synthetic_b', 'seed': 456}
        def result(item, seconds=1.0, capture=False):
            return dict(item, seconds=seconds, warmup=False, includes_capture_hooks=capture,
                        peak_allocated_bytes=0, peak_reserved_bytes=0)
        image = Image.new('RGB', (16, 16), (20, 30, 40))
        destination = directory / 'synthetic_a.png'
        other_image = directory / 'synthetic_b.png'
        raw_a = (json.dumps(result(row), separators=(',', ':')) + '\n').encode()
        raw_b = (json.dumps(result(other), indent=None) + '\n').encode()
        path.write_bytes(raw_a + raw_b)
        atomic_save_png(image, destination)
        atomic_save_png(image, other_image)
        before = {p.name: p.read_bytes() for p in (path, destination, other_image)}
        timings = SingleImageTimings(path)
        assert timings.complete(row, destination)
        assert timings.complete(other, other_image)
        assert all(p.read_bytes() == before[p.name] for p in (path, destination, other_image))
        checks.append('valid PNG and legacy JSONL records are preserved byte-for-byte on skip')

        destination.unlink()
        assert not timings.complete(row, destination)
        checks.append('missing PNG with orphan timing is regenerated')
        destination.write_bytes(b'\x89PNG\r\n\x1a\ntruncated')
        assert not timings.complete(row, destination)
        checks.append('corrupt existing PNG is not skipped')
        atomic_save_png(image, destination)
        assert not timings.complete(dict(row, seed=999), destination)
        checks.append('seed mismatch is not skipped')
        missing = {'filename': 'unrecorded', 'seed': 789}
        assert not timings.complete(missing, destination)
        checks.append('complete PNG without matching timing is not skipped')

        timings.record(result(row, seconds=2.0))
        reread = SingleImageTimings(path)
        assert len(reread.records) == 2
        assert reread.records[row['filename']]['seconds'] == 2.0
        assert path.read_bytes().splitlines(keepends=True)[1] == raw_b
        assert reread.complete(row, destination)
        checks.append('repair atomically replaces the keyed timing once and preserves unrelated record bytes')

        stable = destination.read_bytes()
        with patch.object(Path, 'replace', side_effect=OSError('synthetic interruption before publish')):
            try:
                atomic_save_png(Image.new('RGB', (16, 16), 'red'), destination)
                raise AssertionError('fault was not raised')
            except OSError:
                pass
        assert destination.read_bytes() == stable
        assert not destination.with_suffix('.png.tmp').exists()
        new_image = directory / 'new_image.png'
        with patch.object(Path, 'replace', side_effect=OSError('synthetic interruption before publish')):
            try:
                atomic_save_png(image, new_image)
                raise AssertionError('fault was not raised')
            except OSError:
                pass
        assert not new_image.exists()
        atomic_save_png(image, new_image)
        with Image.open(new_image) as opened:
            opened.load()
            assert opened.format == 'PNG'
        checks.append('interrupted PNG publish preserves old output or leaves new output absent; retry succeeds')

        stable = path.read_bytes()
        with patch.object(Path, 'replace', side_effect=OSError('synthetic timing publish interruption')):
            try:
                reread.record(result(row, seconds=3.0))
                raise AssertionError('fault was not raised')
            except OSError:
                pass
        assert path.read_bytes() == stable
        assert reread.records[row['filename']]['seconds'] == 2.0
        checks.append('interrupted keyed timing replacement preserves old disk and memory state')

        path.write_bytes(raw_a + b'{"filename":"interrupted", "seed":')
        recovered = SingleImageTimings(path)
        assert path.read_bytes() == raw_a and list(recovered.records) == [row['filename']]
        recovered.record(result(other))
        assert len(SingleImageTimings(path).records) == 2
        checks.append('unterminated malformed final JSONL append is discarded without altering complete prefix')
        for bad in (raw_a + b'{broken}\n' + raw_b, raw_a + b'{broken}\n'):
            path.write_bytes(bad)
            try:
                SingleImageTimings(path)
                raise AssertionError('complete malformed record was accepted')
            except ValueError:
                pass
            assert path.read_bytes() == bad
        checks.append('malformed middle and newline-terminated final records fail without rewriting evidence')

        path.write_bytes(raw_a.rstrip(b'\n'))
        recovered = SingleImageTimings(path)
        assert recovered.complete(row, destination)
        assert path.read_bytes() == raw_a.rstrip(b'\n')
        recovered.record(result(other))
        assert len(SingleImageTimings(path).records) == 2
        checks.append('valid legacy final record without newline stays intact on skip and appends safely')

        path.write_bytes(raw_a)
        capture = SingleImageTimings(path)
        capture.record(result(row, capture=True))
        assert not capture.complete(row, destination)
        capture.record(result(row, capture=True))
        assert len(SingleImageTimings(path).records) == 1
        checks.append('capture records are never reused for generation and repeated captures do not duplicate timings')

        # Exercise the normal5000 path without rewriting the growing registry.
        bulk = SingleImageTimings(directory / 'bulk.jsonl')
        with patch('single_image_io._atomic_write', side_effect=AssertionError('unexpected full rewrite')):
            for i in range(5000):
                bulk.record(result({'filename': f'synthetic_{i:04d}', 'seed': i}))
        assert len(SingleImageTimings(bulk.path).records) == 5000
        checks.append('5000 fresh timing records append without repeated whole-registry rewrites')

    assert frozen == {name: hashlib.sha256((root / 'src/blackwell_quant' / name).read_bytes()).hexdigest()
                      for name in runtime_names}
    report = {'status': 'ok', 'scope': 'CPU synthetic fault injection only; no model generation or quality scores',
              'gpu_used': False, 'checks': checks, 'frozen_source_sha256_unchanged': frozen,
              'helper_sha256': hashlib.sha256((root / 'scripts/single_image_io.py').read_bytes()).hexdigest(),
              'runner_sha256': hashlib.sha256((root / 'scripts/run_experiments.py').read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'ok', 'checks': len(checks), 'evidence': str(args.output)}))


if __name__ == '__main__':
    main()
