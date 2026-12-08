"""Pin and inspect the published HF kernel used by Diffusers' Nunchaku Lite quantizer."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "artifacts/software/nunchaku_lite_public_v1"
OUT = ROOT / "results/flux/nunchaku_lite_public_v1"
REPO = "rootonchair/nunchaku-lite-kernels"
REV = "3f086dce22600e84ed85979748646edb3ccda059"
BUILD = "torch211-cxx11-cu128-x86_64-linux"
KERNEL = ASSETS / "kernel/build" / BUILD
DIFFUSERS_REV = "e502c0c5da3d25121e17942b795197dcfdb10bad"
FILES = {
    "__init__.py": "f3ba4d39d8be582e13e1f53eb0fd97b84a284d447edb1c5c4deea4080387758a",
    "_ops.py": "a9f2eba6fae82b4922b9f39ba4cb3f82ea37f812ab8da91e3a9048d7634d29bb",
    "interface.py": "e4186681d245b5cce2b46d67ddbc8202f0ae4e64d09a56a2552a72cf6665398b",
    "nunchaku_lite_kernels/__init__.py": "0c560f96b857c188c4a8297ff27d1299619957c3459a5e433e132329fbfdf066",
    "metadata.json": "7e4189ec5c1a8baa4a9722ff38ba3fb93c237853e5e0403b998957b8bce47646",
    "_nunchaku_lite_kernels_cuda_473b39a_dirty.abi3.so": "d37cc1f0e3127196a0cdad77dbb1ee0382bc9709c0627150a84e0d795c1d4237",
}
SOURCES = {
    "quantizers/nunchaku/utils.py": "fd78f09f28181e2a07250b0d09c3806064b4cf16a8e44cfa1efae56971d7691b",
    "quantizers/nunchaku/nunchaku_quantizer.py": "e0cc39f2717dfb9a928eeda54a24a886c1b70d68ca4177af4dd578ff8b1ec115",
    "pipelines/flux/pipeline_flux.py": "d65c2702a30a986632bf07e8ee56bed9c6b1c4763c294696b70ec4a2a3930303",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def check_files(fetch=False):
    for name, expected in FILES.items():
        path = KERNEL / name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/kernels/{REPO}/resolve/{REV}/build/{BUILD}/{name}"
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    with urllib.request.urlopen(url, timeout=100) as src:
                        shutil.copyfileobj(src, out)
                except BaseException:
                    temp.unlink(missing_ok=True)
                    raise
            try:
                require(digest(temp) == expected, f"Invalid downloaded digest for {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        require(digest(path) == expected, f"Changed local HF kernel file {name}")


def native_preflight(fetch=False):
    check_files(fetch)
    tool = shutil.which("cuobjdump")
    if not tool:
        tool = str(ROOT / "artifacts/software/triton34/triton/backends/nvidia/bin/cuobjdump")
    shared = next(KERNEL.glob("*.so"))

    def dump(*args, cwd=None):
        return subprocess.check_output([tool, *args], cwd=cwd, text=True, stderr=subprocess.STDOUT)

    listing = dump("--list-elf", shared)
    cubins = re.findall(r"ELF file\s+\d+: (.+\.sm_120a\.cubin)", listing)
    fp4 = "gemm_w4a4_launch_bf16_fp4.sm_120a.cubin"
    require(fp4 in cubins, "No SM120a BF16/FP4 cubin")
    with tempfile.TemporaryDirectory() as work:
        dump("-xelf", fp4, shared, cwd=work)
        path = Path(work) / fp4
        symbols = dump("--dump-elf-symbols", path)
        function = next(s.split()[-1] for s in symbols.splitlines()
                        if "STO_ENTRY" in s and "gemm_w4a4_fp4_kernel" in s)
        sass = dump("--dump-sass", "--function", function, path)
        instructions = re.findall(r"\b([A-Z0-9_.]*(?:E2M1|F4E2M1)[A-Z0-9_.]*)\b", sass)
        mma = sorted({name for name in instructions if "MMA" in name})
        require(mma, "No native E2M1 matrix instruction in selected SM120a FP4 GEMM")
        evidence = dict(cubin=fp4, sha256=digest(path), function=function,
                        native_fp4_mma_opcodes=mma, static_opcode_occurrences=sum(instructions.count(m) for m in mma))
    result = dict(repo=REPO, revision=REV, version=2, build=BUILD, files=FILES,
                  publisher_archs=read(KERNEL / "metadata.json")["backend"]["archs"],
                  cuobjdump_version=dump("--version").strip(), sm120a_cubins=cubins, example=evidence)
    save(OUT / "kernel_preflight.json", result)
    return result


def offline():
    os.environ.update(LOCAL_KERNELS=f"{REPO}={KERNEL}", HF_HUB_OFFLINE="1",
                      DIFFUSERS_TRUST_REMOTE_KERNELS="true", HF_HUB_DISABLE_TELEMETRY="1")


def lite_abi():
    """Run in the isolated environment; registering torch operators does not dispatch CUDA work."""
    from importlib.metadata import version

    offline()
    check_files()
    import diffusers
    import torch

    require(torch.__version__ == "2.11.0+cu128" and torch.version.cuda == "12.8"
            and torch.compiled_with_cxx11_abi(), "Incorrect binary ABI")
    for name, sha in SOURCES.items():
        require(digest(Path(diffusers.__file__).parent / name) == sha, f"Changed Diffusers source {name}")
    from diffusers.quantizers.nunchaku import utils

    ops = {}
    for name in ("gemm_w4a4", "quantize_w4a4_act_fuse_lora", "awq_gemm_w4a16_g64_int32", "gemv_awq"):
        op = getattr(utils.ops, name).default
        schema = str(op._schema)
        require(schema.startswith("_nunchaku_lite_kernels_cuda_473b39a_dirty::" + name + "("),
                f"Unexpected dispatcher operator {name}")
        ops[name] = schema
    return dict(packages={p: version(p) for p in ("torch", "torchvision", "kernels", "diffusers",
                                                  "huggingface-hub", "transformers", "accelerate")},
                cuda_build=torch.version.cuda, cxx11_abi=True, diffusers_revision=DIFFUSERS_REV,
                diffusers_sources=SOURCES, kernel_revision=REV, local_kernel_build=BUILD,
                operators=ops, kernel_preflight_sha256=digest(OUT / "kernel_preflight.json"))
