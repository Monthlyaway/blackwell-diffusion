"""Download the pinned upstream SVDQuant SANA INT4 release and authenticate its Git/LFS objects."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

from search_fid_features import digest, ROOT

REPO='nunchaku-ai/nunchaku-sana'
REV='437e41b979ec875f63c18e67d55373aa5230c308'
DIRECTORY=ROOT/'artifacts/models/sana_official_int4'
WEIGHT='svdq-int4_r32-sana1.6b.safetensors'
FILES={WEIGHT:(1464252024,'320be49f2501c71825b92ab1aeddd2cb589873e73fa1d9a254ca39cd6400b1a4'),
       'README.md':(3493,'8d6c1c3feecc5404e54d91723d6d0f5912c91f1b535395dc22fef7e4772db45f')}
BLOB='6f98bc6c11123a454aa849f8c0b3aa9227a5b75b'
CURL=['curl','-q','--proxy','http://localhost:7897','--noproxy','','--proto','=https','--proto-redir','=https',
      '--location','--fail','--silent','--show-error','--retry','4','--connect-timeout','20','--speed-time','60','--speed-limit','1000']


def verify(path,name):
    size,sha=FILES[name]
    if path.stat().st_size!=size or digest(path)!=sha:
        raise ValueError('Wrong bytes or SHA256 in '+name)
    if name=='README.md' and hashlib.sha1(b'blob '+str(size).encode()+b'\0'+path.read_bytes()).hexdigest()!=BLOB:
        raise ValueError('Wrong upstream card Git blob')


def main():
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    with (DIRECTORY/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        meta={v['path']:v for v in json.loads(subprocess.check_output(CURL+[f'https://huggingface.co/api/models/{REPO}/tree/{REV}']))}
        if ((meta[WEIGHT]['lfs']['size'],meta[WEIGHT]['lfs']['oid'])!=FILES[WEIGHT]
                or meta['README.md']['oid']!=BLOB or meta['README.md']['size']!=FILES['README.md'][0]):
            raise ValueError('Upstream revision does not match pinned release objects')
        for name in ('README.md',WEIGHT):
            path=DIRECTORY/name
            tmp=DIRECTORY/(name+'.partial')
            if not path.exists():
                if not tmp.exists() or tmp.stat().st_size<FILES[name][0]:
                    subprocess.run(CURL+['--continue-at','-','--output',str(tmp),f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true'],check=True)
                verify(tmp,name)
                tmp.replace(path)
            verify(path,name)
            print('Verified',name,flush=True)


if __name__=='__main__':
    main()
