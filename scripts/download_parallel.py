"""Resume HF files with bounded parallel byte ranges and SHA256 verification."""
import argparse
import concurrent.futures as cf
import hashlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import threading
import time
import requests
from huggingface_hub import HfApi, hf_hub_url, hf_hub_download
from download_models import MODELS, ROOT


def fetch_file(repo, revision, filename, size, sha, dest, workers=12):
    """Serialize writers when background prefetch meets the model downloader."""
    lockfile = dest / (filename + ".download.lock")
    lockfile.parent.mkdir(parents=True, exist_ok=True)
    with lockfile.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return _fetch_file(repo, revision, filename, size, sha, dest, workers)


def _fetch_file(repo, revision, filename, size, sha, dest, workers=12):
    target = dest / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size:
        print("EXISTS", filename, flush=True)
        return
    part = target.with_suffix(target.suffix + ".ranged")
    journal = part.with_suffix(part.suffix + ".json")
    if journal.exists():
        state = json.loads(journal.read_text())
        if state["sha256"] != sha or state["size"] != size:
            raise ValueError("Existing partial file belongs to a different revision")
    else:
        prefix = 0
        incomplete = list((dest / ".cache/huggingface/download" / Path(filename).parent).glob(f"*.{sha}.incomplete"))
        if incomplete:
            prefix = incomplete[0].stat().st_size
            shutil.move(incomplete[0], part)
        state = {"sha256": sha, "size": size, "prefix": prefix, "done": []}
        with part.open("ab") as f:
            f.truncate(size)
        journal.write_text(json.dumps(state))
    url = hf_hub_url(repo, filename, revision=revision)
    head = requests.head(url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    resolved = head.url
    block = 16 * 1024 * 1024
    spans = [(start, min(size - 1, start + block - 1)) for start in range(state["prefix"], size, block)]
    lock = threading.Lock()
    fd = os.open(part, os.O_RDWR)
    started = time.monotonic()
    initial_done = len(state["done"])
    def download_span(span):
        start, end = span
        if start in state["done"]:
            return
        offset = start
        for attempt in range(30):
            try:
                while offset <= end:
                    # Small independent HTTP ranges prevent a final slow
                    # connection from stalling the whole multi-GB checkpoint.
                    request_end = min(end, offset + 2 * 1024 * 1024 - 1)
                    expected = f"bytes {offset}-{request_end}/{size}"
                    with requests.get(resolved, headers={"Range": f"bytes={offset}-{request_end}"},
                                      timeout=(15, 20), stream=True) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError(f"Invalid range response: {response.status_code} {response.headers.get('Content-Range')}")
                        for chunk in response.iter_content(chunk_size=256 * 1024):
                            if offset + len(chunk) > request_end + 1:
                                raise ValueError("Server returned excess range bytes")
                            view = memoryview(chunk)
                            while view:
                                written = os.pwrite(fd, view, offset)
                                offset += written
                                view = view[written:]
                    if offset != request_end + 1:
                        raise ValueError(f"Incomplete range, resuming at {offset}")
                # Persist completion only after the whole range has arrived.
                # Interrupted streams keep their valid prefix within this task.
                with lock:
                    state["done"].append(start)
                    tmp = journal.with_suffix(".tmp")
                    tmp.write_text(json.dumps(state))
                    tmp.replace(journal)
                    count = len(state["done"])
                    if count % 8 == 0 or count == len(spans):
                        rate = (count-initial_done)*block/(time.monotonic()-started)/1e6
                        print(filename, count, "/", len(spans), f"{rate:.1f} MB/s", flush=True)
                return
            except Exception as exc:
                print("RETRY", filename, start, "resume", offset, attempt, str(exc)[:100], flush=True)
                if attempt == 29:
                    raise
                time.sleep(min(2 ** attempt, 20))
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(download_span, spans))
        os.fsync(fd)
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with part.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f"SHA256 mismatch for {filename}: {digest.hexdigest()} != {sha}")
    part.replace(target)
    journal.unlink()
    print("VERIFIED", filename, sha, flush=True)


def model(name, workers):
    repo, revision = MODELS[name]
    dest = ROOT / "artifacts/models" / name
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    selected = [f for f in info.siblings if (("/" in f.rfilename and f.rfilename.endswith((".safetensors", ".json", ".model", ".txt"))) or f.rfilename == "model_index.json")]
    if name == "flux_native":
        selected = [f for f in info.siblings if f.rfilename == "svdq-fp4_r32-flux.1-schnell.safetensors"]
    selected.sort(key=lambda f: (not f.rfilename.startswith("transformer/"), not f.rfilename.startswith("vae/"), f.rfilename))
    for f in selected:
        if f.lfs and f.size > 32 * 1024 * 1024:
            fetch_file(repo, revision, f.rfilename, f.size, f.lfs.sha256, dest, workers)
        else:
            target = dest / f.rfilename
            if not target.exists() or target.stat().st_size != f.size:
                hf_hub_download(repo, f.rfilename, revision=revision, local_dir=dest)
    print("MODEL COMPLETE", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=list(MODELS))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    for name in a.models:
        model(name, a.workers)
