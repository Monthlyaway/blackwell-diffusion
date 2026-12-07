"""Verify local FLUX.1-dev diffusers runtime files against the pinned official revision."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from atomic_metadata import atomic_write_text
from download_parallel import fetch_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/models/flux_dev'
REPO = 'black-forest-labs/FLUX.1-dev'
REVISION = '45d95c497444bbaebe766e1528792fc9158c0c3a'
MIRROR = 'unsloth/FLUX.1-dev'
MIRROR_REVISION = '3d33c789ae628bfd33c077b5d4c0f2112ab2b033'
PREFIXES = ('transformer/', 'vae/', 'text_encoder/', 'text_encoder_2/', 'tokenizer/', 'tokenizer_2/', 'scheduler/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Fetch missing files from the byte-matched pinned mirror')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    api = HfApi()
    info = api.model_info(REPO, revision=REVISION, files_metadata=True, timeout=45)
    if info.sha != REVISION:
        raise ValueError('Unexpected official revision')
    files = [item for item in info.siblings if item.rfilename == 'model_index.json' or item.rfilename.startswith(PREFIXES)]
    mirror = {}
    if args.fetch:
        snapshot = api.model_info(MIRROR, revision=MIRROR_REVISION, files_metadata=True, timeout=45)
        mirror = {item.rfilename: item for item in snapshot.siblings}
    manifest = {}
    for item in files:
        path = BASE / item.rfilename
        if args.fetch:
            source = mirror[item.rfilename]
            expected = item.lfs.sha256 if item.lfs else item.blob_id
            candidate = source.lfs.sha256 if source.lfs else source.blob_id
            if expected != candidate or source.size != item.size:
                raise ValueError(f'Mirror differs from official source: {item.rfilename}')
            if not path.exists() or path.stat().st_size != item.size:
                if item.lfs and item.size > 32 * 1024 * 1024:
                    fetch_file(MIRROR, MIRROR_REVISION, item.rfilename, item.size, item.lfs.sha256, BASE, args.workers)
                else:
                    hf_hub_download(MIRROR, item.rfilename, revision=MIRROR_REVISION, local_dir=BASE)
        stat = path.stat()
        if stat.st_size != item.size:
            raise ValueError(f'Wrong length: {path}')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if item.lfs:
            matches = digest == item.lfs.sha256
        else:
            header = f'blob {stat.st_size}\0'.encode()
            matches = hashlib.sha1(header + path.read_bytes()).hexdigest() == item.blob_id
        if not matches:
            raise ValueError(f'Digest differs from official source: {path}')
        manifest[item.rfilename] = {'sha256': digest, 'mtime_ns': stat.st_mtime_ns, 'bytes': stat.st_size}
    record = dict(repo=REPO, revision=REVISION, files=manifest, verified=True)
    destination = ROOT / 'results/flux_dev/checkpoints_bf16.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(destination, json.dumps(record, indent=2, sort_keys=True) + '\n')
    print('Verified', len(manifest), 'official FLUX.1-dev runtime files.')


if __name__ == '__main__':
    main()
