"""Resume original SANA FF-UP debug captures with one missing trajectory per OS process."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

# The supervisor imports the frozen CPU receipt validators, including PyTorch.
# Hide CUDA before those imports so native extension initialization cannot make
# the supervisor a competing GPU process during a worker's exclusivity check.
WORKER_ENV = os.environ.copy()
if __name__=='__main__' and sys.argv[1:2] in (['inspect'],['register'],['capture'],['train']):
    os.environ['CUDA_VISIBLE_DEVICES']=''

from PIL import Image
import torch

import sana_ff_up_fid as study

OUT = study.OUT
PROTOCOL = 'ab9afe6c03778193a681501fa0a1fb527d8214494413a0fd00ef782158ab208b'
EXACT = {'gemm','gate','cfg','solver','rgb'}
require, read, digest = study.require, study.read, study.digest


def inputs():
    require(digest(OUT/'protocol.json')==PROTOCOL, 'Wrong original FF-UP study')
    rows,_,spec = study.protocol()
    require((OUT/'smoke.json').is_file(), 'Original dual-deployment smoke must be complete')
    study.smoke(rows[0],spec)  # Existing-receipt branch, checked above. Does not load a model.
    smoke=read(OUT/'smoke.json')
    require(smoke['protocol']==PROTOCOL and smoke['mode'] in ('separate','fma')
            and set(smoke['positive_trace']['exact'])==EXACT
            and all(v is True for v in smoke['positive_trace']['exact'].values())
            and smoke['positive_trace']['native_calls']==20
            and smoke['positive_same_state_changed_ff_words']>0, 'Invalid frozen positive smoke')
    return rows,spec,smoke['mode']


def validated(row,mode):
    """An uncommitted pair of pixel/state files is not a successful capture."""
    state,png,marker=study.paths(row)
    if not marker.exists():
        return None
    rec=read(marker)
    trace=rec['trace']
    require(rec['protocol']==PROTOCOL and (rec['id'],rec['seed'])==(row['id'],row['seed'])
            and rec['embedding']==study.embedding(row) and trace['mode']==mode and trace['native_calls']==20
            and set(trace['exact'])==EXACT and all(v is True for v in trace['exact'].values()),
            f'Invalid FF capture provenance for {row["id"]}')
    require(state.is_file() and png.is_file() and rec['state']==digest(state) and rec['png']==digest(png),
            f'Changed certified state or stock image for {row["id"]}')
    with Image.open(png) as im:
        require(im.format=='PNG' and trace['stock_rgb']==study.cap.rgb_hash(im),
                f'Changed certified stock pixels for {row["id"]}')
    return digest(marker)


def inventory(rows,mode):
    require(len({r['id'] for r in rows})==len({r['filename'] for r in rows})==len(rows),
            'Duplicate registered FF trajectory')
    return [validated(r,mode) for r in rows]


def preserve_start(rows,records):
    path=OUT/'isolated_start.json'
    certs={r['id']:sha for r,sha in zip(rows,records,strict=True) if sha is not None}
    origin=dict(protocol=PROTOCOL,smoke=digest(OUT/'smoke.json'),source=digest(Path(__file__)),
                manifest=digest(study.cap.OUT/'train120.json'))
    if path.exists():
        saved=read(path)
        require(all(saved[k]==v for k,v in origin.items())
                and all(certs.get(k)==v for k,v in saved['original_rows'].items()),
                'Previously certified FF capture or isolated implementation changed')
    else:
        study.store_result(path,dict(**origin,original_rows=certs))


def complete_missing(rows,mode,records,launch):
    require(len(rows)==len(records),'FF inventory length differs from manifest')
    for index,row in enumerate(rows):
        if records[index] is None:
            launch(index)
            records[index]=validated(row,mode)
            require(records[index] is not None, f'Worker exited without committing row {index}')
            print(f'Isolated FF capture {index+1}/{len(rows)} committed', flush=True)
    return records


def capture_receipt(rows,mode,records):
    require(len(records)==len(rows)==120 and all(records), 'Missing certified FF capture before final scoring')
    return dict(protocol=PROTOCOL, smoke=digest(OUT/'smoke.json'), manifest=digest(study.cap.OUT/'train120.json'),
                source=digest(Path(__file__)), initial=digest(OUT/'isolated_start.json'), n=len(rows), mode=mode, isolation='one debug trajectory per process',
                ordered_ids=[r['id'] for r in rows], ordered_capture_sha256=records)


@torch.inference_mode()
def capture_one(index,rows,spec,mode):
    require(0<=index<len(rows),'FF capture row outside original manifest')
    row=rows[index]
    if validated(row,mode) is not None:
        return
    study.cap.midpoint.prepare_device()
    study.cap.head.panels.embeddings([row],encode=False)
    pipe=study.public_pipeline()
    w=study.probe.native_weights()
    base,_=study.weights()
    study.capture(pipe,row,spec,w,base.to('cuda'),mode)
    require(validated(row,mode) is not None, 'Fresh row lacks its original capture receipt')


def worker(args):
    require(args.lock_fd is not None and os.path.samestat(os.fstat(args.lock_fd),(OUT/'.lock').stat()),
            'Worker requires the inherited original study lock')
    # This FD refers to the supervisor's locked open file description. A child
    # surviving an interrupted supervisor keeps the same exclusion until exit.
    fcntl.flock(args.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows,spec,mode=inputs()
    if args.stage=='capture-one':
        require(args.row is not None,'Missing FF worker row')
        capture_one(args.row,rows,spec,mode)
    else:
        records=inventory(rows,mode)
        preserve_start(rows,records)
        receipt=capture_receipt(rows,mode,records)
        require(read(OUT/'isolated_capture120.json')==receipt,'Capture inventory changed before final scoring')
        # With every original row marker authenticated and this lock held,
        # train() only replays saved stock states and its original FID selection.
        study.train(rows,spec)


def supervisor(stage):
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows,_,mode=inputs()
        records=inventory(rows,mode)
        missing=[i for i,r in enumerate(records) if r is None]
        print(f'Original FF training inventory: {len(rows)-len(missing)}/{len(rows)} certified; '
              f'first missing index {missing[0] if missing else None}',flush=True)
        if stage=='inspect':
            return
        preserve_start(rows,records)
        if stage=='register':
            return
        fd=lock.fileno()
        def launch(kind,*extra):
            command=[sys.executable,str(Path(__file__).resolve()),kind,'--lock-fd',str(fd),*extra]
            subprocess.run(command,check=True,pass_fds=(fd,),env=WORKER_ENV)
        complete_missing(rows,mode,records,lambda i:launch('capture-one','--row',str(i)))
        receipt=capture_receipt(rows,mode,records)
        study.store_result(OUT/'isolated_capture120.json',receipt)
        if stage=='train':
            launch('finish')
            require((OUT/'selection.json').is_file(),'Original FF training did not commit selection')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('inspect','register','capture','train','capture-one','finish'))
    parser.add_argument('--row',type=int)
    parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args()
    if args.stage in ('capture-one','finish'):
        worker(args)
    else:
        supervisor(args.stage)
