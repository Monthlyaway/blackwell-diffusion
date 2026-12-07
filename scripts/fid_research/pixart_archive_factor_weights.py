"""Find exact whole-projection swaps among the 42 archived PixArt deployments on CPU."""
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from pixart_archive_physical_identity import checkpoint, signature
from pixart_archive_screen_features import OUT as ARCHIVE, ROOT, digest, read, rel, require
from search_gains import record

OUT = ARCHIVE / 'factorial'
PACKED = OUT / 'physical_layers.npz'
INDEX = OUT / 'interventions.json'


def write_arrays(names, files, data):
    arrays = dict(methods=np.asarray(names), files=np.asarray(files), physical_sha256=data)
    if PACKED.exists():
        with np.load(PACKED, allow_pickle=False) as saved:
            require(set(saved)==set(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items()),
                    'Different per-projection native identities')
        return
    with NamedTemporaryFile(dir=OUT, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(path, PACKED)
        finally:
            path.unlink(missing_ok=True)


def pack_all(receipt, names):
    sources = {a:checkpoint(receipt['arms'][a]) for a in names}
    files = sorted(sources[names[0]][1])
    require(len(names)==42 and len(files)==280 and all(set(h)==set(files) for _,h in sources.values()),
            'Expected the complete historical 42 by 280 projection table')
    data = np.zeros((len(names),len(files)), dtype='S64')
    count = 0
    for j,name in enumerate(files):
        by_sha = {}
        by_file = {}
        for i,arm in enumerate(names):
            directory, manifest = sources[arm]
            p = directory/name
            expected = manifest[name]
            stat = p.stat()
            inode = (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
            if expected not in by_sha:
                by_sha[expected] = signature(p,expected)['signature']
                by_file[inode] = expected
                count += 1
            elif inode not in by_file:
                by_file[inode] = digest(p)
            require(by_file[inode]==expected, 'Layer file differs from signed checkpoint at '+str(p))
            data[i,j] = by_sha[expected].encode()
        if (j+1)%10==0:
            print(f'{j+1} / {len(files)} projections, {count} distinct source files packed',flush=True)
    write_arrays(names,files,data)
    return files,data,count


def identify(names,files,data):
    """An intermediate uses one of two endpoint states in every projection.
    Two unordered endpoint pairs are rectangle diagonals iff their sorted state
    pairs agree per projection. Distinct table rows exclude degenerate corners.
    """
    require(len({tuple(row) for row in data})==len(names), 'Physically duplicate full models')
    # Map a projection's 256-bit signatures to small integers for exact comparisons.
    cols = [np.unique(col,return_inverse=True)[1] for col in data.T]
    table = np.column_stack(cols).astype(np.int16)
    intervals = []
    diagonals = defaultdict(list)
    for i,j in combinations(range(len(names)),2):
        left,right = table[i],table[j]
        key = np.stack((np.minimum(left,right),np.maximum(left,right))).tobytes()
        diagonals[key].append((names[i],names[j]))
        between = np.all((table==left) | (table==right), axis=1)
        between[[i,j]] = False
        for mid in np.flatnonzero(between):
            selected = np.flatnonzero(table[mid]!=left).tolist()
            remaining = np.flatnonzero(table[mid]!=right).tolist()
            intervals.append(dict(endpoints=[names[i],names[j]], intermediate=names[mid],
                                  changed_from_first=[files[k] for k in selected],
                                  changed_from_second=[files[k] for k in remaining]))
    rectangles = [dict(diagonals=[a,b]) for group in diagonals.values() for a,b in combinations(group,2)]
    return intervals,rectangles


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only procedure')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    src = ARCHIVE/'extraction.json'
    receipt = read(src)
    names = sorted(set(receipt['arms'])-{'bf16'})
    OUT.mkdir(parents=True,exist_ok=True)
    files,data,count = pack_all(receipt,names)
    intervals,rectangles = identify(names,files,data)
    # Layer filenames can be referenced by column number in the accompanying archive.
    file_id = {f:i for i,f in enumerate(files)}
    for row in intervals:
        for member in ('changed_from_first','changed_from_second'):
            row[member] = [file_id[k] for k in row[member]]
    record(INDEX,dict(extraction_sha256=digest(src),driver_sha256=digest(Path(__file__)),
                      packer_sha256=digest(Path(signature.__code__.co_filename)),packed_file=rel(PACKED),
                      packed_sha256=digest(PACKED),per_arm_state_fingerprint={a:receipt['arms'][a]['state_fingerprint'] for a in names},
                      method_count=len(names),layer_count=len(files),source_files_packed=count,
                      distinct_physical_projections=sum(len(set(col)) for col in data.T),
                      scope='Full native projection bytes and active wrapper settings, at each corresponding layer. Common teacher bias '
                            'shared across arms. Equivalence is checked for entire layers and normalized identity permutations. '
                            'This does not test interventions within a layer or establish bitwise image determinism.',
                      interval_count=len(intervals),intervals=intervals,rectangle_count=len(rectangles),rectangles=rectangles),
           immutable=True)
    print(len(rectangles),'rectangles;',len(intervals),'distinct endpoint-pair/intermediate triples',flush=True)


if __name__=='__main__':
    main()
