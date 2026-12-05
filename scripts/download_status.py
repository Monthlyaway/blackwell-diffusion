"""Report verified blocks, never preallocated file lengths, as download progress."""
import json
import time
from pathlib import Path
for path in sorted(Path('artifacts/models').rglob('*.ranged.json')):
    state = json.loads(path.read_text())
    block = 16 * 1024 ** 2
    complete = state['prefix'] + sum(min(block, state['size'] - start) for start in state['done'])
    print(f'{path.parent.parent.name}/{path.parent.name}/{path.name}: {complete/1e9:.2f}/{state["size"]/1e9:.2f} GB; last committed block {time.time()-path.stat().st_mtime:.0f}s ago')
