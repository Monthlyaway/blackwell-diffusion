"""Prepare pinned, disjoint prompts and optional real evaluation assets (CPU only).

MJHQ test5000 exactly reproduces DeepCompressor's MJHQ builder selection.
All generation seeds reproduce DeepCompressor's hash_str_to_int(filename).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time
import unicodedata
import zipfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
ROOT = Path(__file__).resolve().parents[1]
MJHQ_REPO = "playgroundai/MJHQ-30K"
MJHQ_REVISION = "15b0a659e066e763d0e9a6cd8f00e25f8af5e084"
MODEL_SOURCES = {
    "clip": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41",
             ["config.json", "model.safetensors", "merges.txt", "preprocessor_config.json",
              "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "README.md"]),
    "image_reward": ("THUDM/ImageReward", "5736be03b2652728fb87788c9797b0570450ab72",
                     ["ImageReward.pt", "med_config.json", "README.md"]),
    "bert_tokenizer": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
                       ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "LICENSE"]),
}
URL_SOURCES = {
    "alexnet-owt-7be5be79.pth": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
    "inception-2015-12-05.pt": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def official_seed(filename: str) -> int:
    result = 0
    for char in filename:
        result = (result * 31 + ord(char)) % (10**9 + 7)
    return result


def normalized_prompt(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def pinned_file(repo: str, revision: str, filename: str, dest: Path, repo_type: str = "model") -> Path:
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata
    url = hf_hub_url(repo, filename, revision=revision, repo_type=repo_type)
    metadata = get_hf_file_metadata(url)
    if metadata.size and metadata.size > 32 * 1024 * 1024 and len(metadata.etag or "") == 64:
        return ranged_download(url, dest / filename, metadata.size, metadata.etag, dest)
    return Path(hf_hub_download(repo, filename, repo_type=repo_type, revision=revision, local_dir=dest))


def ranged_download(url: str, target: Path, size: int, expected_sha: str | None, cache_dir: Path) -> Path:
    """Bounded parallel ranges avoid slow single-connection CDN transfers, with SHA verification."""
    import requests
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size and (expected_sha is None or sha256(target).startswith(expected_sha)):
        return target
    partial = target.with_suffix(target.suffix + ".ranged")
    journal = partial.with_suffix(partial.suffix + ".json")
    if journal.exists():
        state = json.loads(journal.read_text())
        if state["sha256"] != expected_sha or state["size"] != size:
            raise ValueError(f"Partial download revision mismatch: {target}")
    else:
        incomplete = list((cache_dir / ".cache/huggingface/download").rglob(f"*.{expected_sha}.incomplete"))
        previous_curl = target.with_suffix(target.suffix + ".partial")
        if previous_curl.exists():
            incomplete.append(previous_curl)
        prefix = 0
        if incomplete:
            prefix = incomplete[0].stat().st_size
            shutil.move(incomplete[0], partial)
        with partial.open("ab") as stream:
            stream.truncate(size)
        state = {"sha256": expected_sha, "size": size, "prefix": prefix, "done": []}
        write_json(journal, state)
    response = requests.head(url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    resolved_url = response.url
    block_size = 16 * 1024 * 1024
    spans = [(offset, min(size - 1, offset + block_size - 1)) for offset in range(state["prefix"], size, block_size)]
    lock = threading.Lock()
    descriptor = os.open(partial, os.O_RDWR)

    def fetch(span):
        start, end = span
        if start in state["done"]:
            return
        for attempt in range(10):
            try:
                began = time.monotonic()
                with requests.get(resolved_url, headers={"Range": f"bytes={start}-{end}"},
                                  timeout=(30, 20), stream=True) as chunk:
                    chunk.raise_for_status()
                    if chunk.status_code != 206 or chunk.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("CDN returned an invalid byte range")
                    payload = bytearray()
                    for block in chunk.iter_content(256 * 1024):
                        payload.extend(block)
                        if time.monotonic() - began > 120:
                            raise TimeoutError("Range transfer exceeded its total 120-second deadline")
                    if len(payload) != end - start + 1:
                        raise ValueError("CDN returned an incomplete byte range")
                data, offset = memoryview(payload), start
                while data:
                    written = os.pwrite(descriptor, data, offset)
                    data, offset = data[written:], offset + written
                with lock:
                    state["done"].append(start)
                    write_json(journal, state)
                    if len(state["done"]) % 16 == 0:
                        print("RANGES", target.name, len(state["done"]), "/", len(spans), flush=True)
                return
            except Exception as error:
                if attempt == 9:
                    raise
                print("RETRY", target.name, start, type(error).__name__, flush=True)
                time.sleep(min(2**attempt, 15))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, spans))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    actual_sha = sha256(partial)
    if expected_sha is not None and not actual_sha.startswith(expected_sha):
        raise ValueError(f"SHA256 mismatch for {target}: {actual_sha} != {expected_sha}")
    partial.replace(target)
    journal.unlink()
    print("VERIFIED" if expected_sha else "HASHED", target.name, actual_sha, flush=True)
    return target


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def record_files(paths: list[Path], source: dict) -> dict:
    return {**source, "files": [{"path": str(p.resolve()), "bytes": p.stat().st_size,
                                "sha256": sha256(p)} for p in paths]}


def prepare_manifests(output: Path, calibration_size: int, search_size: int, search_seed: int) -> dict:
    import yaml
    source_dir = output / "sources" / "mjhq"
    meta_path = pinned_file(MJHQ_REPO, MJHQ_REVISION, "meta_data.json", source_dir, "dataset")
    pinned_file(MJHQ_REPO, MJHQ_REVISION, "README.md", source_dir, "dataset")
    meta = json.loads(meta_path.read_text())
    names = list(meta)
    random.Random(0).shuffle(names)
    test_names = sorted(names[:5000])
    test_prompts = {normalized_prompt(meta[name]["prompt"]) for name in test_names}
    qdiff_path = ROOT / "vendor/deepcompressor/examples/diffusion/prompts/qdiff.yaml"
    qdiff = yaml.safe_load(qdiff_path.read_text())
    calib_names = list(qdiff)
    random.Random(0).shuffle(calib_names)
    # Exclude exact normalized cross-source prompt collisions before sampling.
    calib_names = [name for name in calib_names if normalized_prompt(qdiff[name]) not in test_prompts]
    calib_names = sorted(calib_names[:calibration_size])
    calibration = [{"id": f"qdiff:{name}", "filename": f"{name}-0", "source": "qdiff-coco",
                    "prompt": qdiff[name], "seed": official_seed(f"{name}-0"), "split": "calibration"}
                   for name in calib_names]
    excluded_prompts = test_prompts | {normalized_prompt(row["prompt"]) for row in calibration}
    test_ids = set(test_names)
    remaining = [name for name in meta if name not in test_ids]
    random.Random(search_seed).shuffle(remaining)
    search_names = []
    for name in remaining:
        prompt = normalized_prompt(meta[name]["prompt"])
        if prompt not in excluded_prompts:
            search_names.append(name)
            excluded_prompts.add(prompt)
        if len(search_names) == search_size:
            break
    search_names.sort()

    def mjhq_rows(selected: list[str], split: str) -> list[dict]:
        return [{"id": f"mjhq:{name}", "filename": name, "source": "MJHQ-30K",
                 "prompt": meta[name]["prompt"], "category": meta[name]["category"],
                 "seed": official_seed(name), "split": split,
                 "reference_image": str((output / "mjhq_images" / meta[name]["category"] / f"{name}.jpg").resolve())}
                for name in selected]

    splits = {"calibration": calibration, "search": mjhq_rows(search_names, "search"),
              "test5000": mjhq_rows(test_names, "test5000")}
    if len(calibration) != calibration_size or len(search_names) != search_size:
        raise ValueError("Requested more disjoint prompts than available")
    for first, second in [("calibration", "search"), ("calibration", "test5000"), ("search", "test5000")]:
        assert not ({row["id"] for row in splits[first]} & {row["id"] for row in splits[second]})
        assert not ({normalized_prompt(row["prompt"]) for row in splits[first]} &
                    {normalized_prompt(row["prompt"]) for row in splits[second]})
    for name, rows in splits.items():
        write_json(output / f"{name}.json", rows)
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    commit = subprocess.check_output(["git", "-C", str(ROOT / "vendor/deepcompressor"), "rev-parse", "HEAD"], text=True).strip()
    protocol = {
        "schema_version": 1, "deepcompressor_commit": commit,
        "mjhq": record_files([meta_path], {"repo": MJHQ_REPO, "revision": MJHQ_REVISION,
                  "license": "Playground v2.5 Community License (as identified by the official builder)"}),
        "calibration": {"source": str(qdiff_path), "sha256": sha256(qdiff_path), "count": calibration_size,
                        "sampling": "Random(0).shuffle(original YAML keys), exclude test prompt collisions, take N, sort; repeat=1"},
        "search": {"count": search_size, "seed": search_seed,
                   "sampling": "Random(seed).shuffle(original metadata keys excluding test IDs), exclude normalized prompt collisions, take N, sort"},
        "test5000": {"count": 5000, "sampling": "Random(0).shuffle(original metadata keys), take 5000, sort",
                     "official_builder": "vendor/deepcompressor/deepcompressor/app/diffusion/dataset/data/MJHQ/MJHQ.py"},
        "generation_seed": "DeepCompressor polynomial hash of filename: h=(31*h+ord(c)) % 1000000007",
        "cross_split_id_overlap": 0, "cross_split_normalized_prompt_overlap": 0,
        "manifests": {name: {"count": len(rows), "sha256": sha256(output / f"{name}.jsonl")}
                      for name, rows in splits.items()},
    }
    write_json(output / "protocol.json", protocol)
    print(json.dumps({"manifests": protocol["manifests"], "output": str(output)}, indent=2), flush=True)
    return splits


def download_images(output: Path, splits: dict) -> dict:
    archive = pinned_file(MJHQ_REPO, MJHQ_REVISION, "mjhq30k_imgs.zip", output / "sources/mjhq", "dataset")
    rows = splits["search"] + splits["test5000"]
    with zipfile.ZipFile(archive) as zipped:
        members = {}
        for name in zipped.namelist():
            if not name.endswith("/"):
                relative = "/".join(name.split("/")[-2:])
                if relative in members:
                    raise ValueError(f"Duplicate archive image path: {relative}")
                members[relative] = name
        for row in rows:
            relative = f"{row['category']}/{row['filename']}.jpg"
            if relative not in members:
                raise ValueError(f"Missing archive entry for {relative}")
            member = members[relative]
            target = Path(row["reference_image"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != zipped.getinfo(member).file_size:
                with zipped.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    result = record_files([archive], {"repo": MJHQ_REPO, "revision": MJHQ_REVISION,
                                   "extracted_selected_images": len(rows)})
    write_json(output / "image_assets.json", result)
    print("DONE images", len(rows), flush=True)
    return result


def download_models(output: Path) -> dict:
    destination = output.parent / "eval_models"
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    def download_model(name):
        repo, revision, filenames = MODEL_SOURCES[name]
        print("DOWNLOAD evaluation model", name, flush=True)
        paths = [pinned_file(repo, revision, filename, destination / name) for filename in filenames]
        print("DONE evaluation model", name, flush=True)
        return name, record_files(paths, {"repo": repo, "revision": revision})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(download_model, name) for name in MODEL_SOURCES]
        for job in concurrent.futures.as_completed(jobs):
            name, record = job.result()
            records[name] = record
            write_json(destination / "assets.json", records)
    def download_url(item):
        import requests
        filename, url = item
        target = destination / filename
        if not target.exists():
            response = requests.head(url, allow_redirects=True, timeout=60)
            response.raise_for_status()
            size = int(response.headers["Content-Length"])
            expected = "7be5be79" if filename.startswith("alexnet-") else None
            ranged_download(url, target, size, expected, destination)
        return filename, record_files([target], {"url": url})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in concurrent.futures.as_completed([pool.submit(download_url, item) for item in URL_SOURCES.items()]):
            filename, record = result.result()
            records[filename] = record
            write_json(destination / "assets.json", records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/data")
    parser.add_argument("--calibration-size", type=int, default=128)
    parser.add_argument("--search-size", type=int, default=128)
    parser.add_argument("--search-seed", type=int, default=20261205)
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    args = parser.parse_args()
    if args.calibration_size < 1 or args.search_size < 1:
        parser.error("split sizes must be positive")
    splits = prepare_manifests(args.output.resolve(), args.calibration_size, args.search_size, args.search_seed)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        if args.download_images:
            jobs.append(pool.submit(download_images, args.output.resolve(), splits))
        if args.download_models:
            jobs.append(pool.submit(download_models, args.output.resolve()))
        for job in concurrent.futures.as_completed(jobs):
            job.result()


if __name__ == "__main__":
    main()
