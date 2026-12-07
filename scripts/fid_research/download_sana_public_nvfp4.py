"""Fetch only the three pinned public SANA model files, with independent byte verification."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MODELDIR = ROOT / 'artifacts/models/sana_public_nvfp4'
REPO = 'trashlaji/svdq-nvfp4-sana-1600m'
REV = '6ae2af2bbc0ffbb22f8f84dce3d77af71c71e88d'
FILES = {
    'config.json': (496, '41d305ca78eb33f4690573d73cee4d8a138efc8f51a410bad1d051907e1bc7f2'),
    'transformer_blocks.safetensors': (1328808968, '47f1f2a483b38dbfe7bc5a6e3b391e760ac5f02a01066ed5ecf94db0240925f8'),
    'unquantized_layers.safetensors': (184201416, '204e06ddb29c81f01992430b64b94cb2b4320c386966747ff3d139bd3c99039c'),
}


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify(path):
    name = path.name.removesuffix('.partial')
    size, expected = FILES[name]
    if path.stat().st_size != size or digest(path) != expected:
        raise ValueError(f'Wrong released file size or SHA-256 for {path.name}')
    if name == 'config.json':
        git_blob = b'blob ' + str(size).encode('ascii') + b'\0' + path.read_bytes()
        if hashlib.sha1(git_blob).hexdigest() != '49b0d541eef90dde4627604de72e9eee7816608f':
            raise ValueError('Wrong Hugging Face config Git blob')


def fetch(name):
    target = MODELDIR / name
    with (MODELDIR / (name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            verify(target)
        else:
            part = MODELDIR / (name + '.partial')
            url = f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true'
            for attempt in range(2):
                if not part.is_file() or part.stat().st_size < FILES[name][0]:
                    subprocess.run(['curl', '-q', '--proxy', 'http://localhost:7897', '--noproxy', '',
                                    '--proto', '=https', '--proto-redir', '=https', '--fail', '--location',
                                    '--silent', '--show-error', '--retry', '4', '--connect-timeout', '20',
                                    '--speed-limit', '1000', '--speed-time', '60', '--continue-at', '-',
                                    '--output', str(part), url], check=True)
                try:
                    verify(part)
                    break
                except ValueError:
                    part.unlink()
                    if attempt:
                        raise
            part.replace(target)
        print('Verified', name, flush=True)


if __name__ == '__main__':
    MODELDIR.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(fetch, FILES))
