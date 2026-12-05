"""Publish orchestration metadata without exposing partial JSON files."""
from pathlib import Path
import tempfile


def atomic_write_text(path: Path, payload: str) -> None:
    """Preserve identical files; replace changed contents on the same filesystem."""
    data = payload.encode('utf-8')
    if path.exists() and path.read_bytes() == data:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
