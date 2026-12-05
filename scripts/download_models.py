"""Pinned, resumable Hugging Face downloads for the experiment campaign."""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "pixart": ("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "e102b3591cc82e97071b8b4cb90d834d0c487207"),
    "sana": ("Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632", "ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab"),
    "flux": ("unsloth/FLUX.1-schnell", "9df3faa7ae3b6ddf0b2b69bb78616372897cc65c"),
    "flux_native": ("nunchaku-tech/nunchaku-flux.1-schnell", "b18e8e6333da55835f6ce16c04b13c543c0954b1"),
}


def download(name):
    repo, revision = MODELS[name]
    patterns = ["*/config.json", "*/scheduler_config.json", "model_index.json", "tokenizer/*", "tokenizer_2/*", "*/*.safetensors", "*/*.index.json"]
    if name == "sana":
        patterns += ["*/*.index.bf16.json"]
    if name == "flux_native":
        patterns = ["svdq-fp4_r32-flux.1-schnell.safetensors"]
    dest = ROOT / "artifacts/models" / name
    print("DOWNLOAD", name, repo, flush=True)
    snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=patterns, max_workers=4)
    print("DONE", name, flush=True)
    return {"model": name, "repo": repo, "revision": revision, "path": str(dest)}


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(MODELS)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(download, name): name for name in names}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                result = {"model": name, "error": repr(exc)}
                print("ERROR", name, repr(exc), flush=True)
            with (ROOT / "artifacts/model_downloads.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
