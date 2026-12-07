"""Build a project-local SM120a Nunchaku 1.0.2 with SANA self-attention output biases registered."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

from atomic_metadata import atomic_write_text


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'artifacts/software/sana_attention_bias'
SOURCE = WORK / 'source'
CUDA = WORK / 'cuda'
PATCH = Path(__file__).with_name('sana_exact_output_bias.patch')
RECEIPT = ROOT / 'results/sana/exact_bias_fid_v1/build.json'
COMMIT = 'c01772562ab103d4958349250df626696d763d89'
BASE_URL = 'https://developer.download.nvidia.com/compute/cuda/redist'
PACKAGES = {
    'cuda_nvcc': ('12.8.93', '9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3'),
    'cuda_cccl': ('12.8.90', '0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b'),
    'cuda_cudart': ('12.8.90', '8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68'),
    'cuda_nvtx': ('12.8.90', '7755524026d30e2c211d793392166517e379724d19eb9e8e352693f7d5fa0c95'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE), *args], text=True)


def setup(proxy):
    if not SOURCE.exists():
        subprocess.run(['git', 'clone', '--no-checkout', str(ROOT/'vendor/nunchaku'), str(SOURCE)], check=True)
        if subprocess.run(['git','-C',str(SOURCE),'cat-file','-e',COMMIT], capture_output=True).returncode:
            git('-c','http.proxy='+proxy,'fetch','--depth=1','https://github.com/nunchaku-tech/nunchaku.git','refs/tags/v1.0.2')
        git('checkout', '--detach', COMMIT)
    if git('rev-parse','HEAD').strip() != COMMIT:
        raise ValueError('Different existing Nunchaku checkout')
    git('-c','http.proxy='+proxy,'-c','http.version=HTTP/1.1','submodule','update','--init','--recursive','--depth','1','--jobs','3')
    if not git('diff', 'HEAD'):
        git('apply', str(PATCH))
    if git('diff', '--no-color', 'HEAD') != PATCH.read_text():
        raise ValueError('Unexpected changes in isolated source')

    def fetch(item):
        name, (version, digest) = item
        filename = f'{name}-linux-x86_64-{version}-archive.tar.xz'
        path = WORK / filename
        if not path.exists() or sha(path) != digest:
            temp = path.with_suffix('.part')
            url = f'{BASE_URL}/{name}/linux-x86_64/{filename}'
            subprocess.run(['curl','--proxy',proxy,'--proto','=https','--proto-redir','=https','-fsSL',
                            '--retry','2','--max-time','600',url,'-o',str(temp)], check=True)
            if sha(temp) != digest:
                raise ValueError('CUDA redistribution checksum mismatch: '+name)
            temp.replace(path)
        return path

    CUDA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(fetch, PACKAGES.items()))
    for archive in archives:
        subprocess.run(['tar','xf',str(archive),'-C',str(CUDA),'--strip-components=1'], check=True)


def environment():
    if importlib.metadata.version('torch') != '2.7.0+cu128':
        raise ValueError('Use the study PyTorch 2.7.0+cu128 environment')
    env = os.environ.copy()
    includes = sorted((Path(sysconfig.get_path('purelib'))/'nvidia').glob('*/include'))
    env.update(CUDA_HOME=str(CUDA), CUDA_VISIBLE_DEVICES='', MAX_JOBS=env.get('MAX_JOBS', '2'),
               CPATH=os.pathsep.join(map(str, includes)),
               PATH=os.pathsep.join((str(CUDA/'bin'), str(Path(sys.executable).parent), env['PATH'])),
               PYTHONPATH=str(SOURCE))
    return env


def record(env):
    if git('rev-parse','HEAD').strip() != COMMIT or git('diff','--no-color','HEAD') != PATCH.read_text():
        raise ValueError('Unexpected Nunchaku revision or patch')
    mods = git('submodule','status','--recursive').splitlines()
    if len(mods) != 6 or any(not line.startswith(' ') for line in mods):
        raise ValueError('Missing or changed Nunchaku submodule')
    # Import into a separate, CUDA-disabled interpreter and confirm which module was actually loaded.
    probe = ('import json,torch,nunchaku._C as c;'
             'import nunchaku.models.transformers.transformer_sana as s;'
             'print(json.dumps([c.__file__,s.__file__]))')
    stdout = subprocess.check_output([sys.executable,'-c',probe], cwd=SOURCE, env=env, text=True)
    ext,wrapper = [Path(p).resolve() for p in json.loads(stdout.splitlines()[-1])]
    if ext.parent != SOURCE/'nunchaku' or wrapper != SOURCE/'nunchaku/models/transformers/transformer_sana.py':
        raise ValueError('Python loaded different extension or SANA wrapper')
    nvcc = subprocess.check_output([str(CUDA/'bin/nvcc'),'--version'], text=True)
    if 'V12.8.93' not in nvcc:
        raise ValueError('Wrong CUDA compiler')
    obj = dict(version='1.0.2', source_commit=COMMIT, sm='120a', extension=str(ext.relative_to(ROOT)),
               extension_sha256=sha(ext), transformer=str(wrapper.relative_to(ROOT)), transformer_sha256=sha(wrapper),
               source_sha256=sha(SOURCE/'src/SanaModel.cpp'), setup_sha256=sha(SOURCE/'setup.py'), patch_sha256=sha(PATCH),
               nvcc='12.8.93', torch=importlib.metadata.version('torch'), cuda_redistributions=PACKAGES,
               host_compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
               submodules={line.split()[1]:line.split()[0] for line in mods})
    RECEIPT.parent.mkdir(parents=True,exist_ok=True)
    if RECEIPT.exists():
        if json.loads(RECEIPT.read_bytes()) != json.loads(json.dumps(obj)):
            raise ValueError('An experiment is bound to a different build receipt')
    else:
        atomic_write_text(RECEIPT, json.dumps(obj,indent=2)+'\n')
    print(ext, obj['extension_sha256'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record-only',action='store_true',help='Validate an already built project-local extension')
    cli.add_argument('--proxy',default=os.getenv('HTTPS_PROXY','http://localhost:7897'))
    args=cli.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        env=environment()
        if not args.record_only:
            setup(args.proxy)
            with (WORK/'build.log').open('a') as log:
                subprocess.run([sys.executable,str(SOURCE/'setup.py'),'build_ext','--inplace'],
                               cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        record(env)


if __name__ == '__main__':
    main()
