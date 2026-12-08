"""Render and clock published FLUX.1-schnell NVFP4 deployments on identical cached BF16 text."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from flux_lite_kernel import ASSETS, OUT, ROOT, digest, lite_abi, native_preflight, offline, read, require, save


BASE = ROOT / "artifacts/models/flux"
ORIGINAL = ROOT / "artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors"
PACKED = ASSETS / "transformer/diffusion_pytorch_model.safetensors"
WEIGHTS = {
    "official": "078014d2529e3c692107df3b4a42035b44bc851d8a48bf528dc4db06f52f1ff0",
    "lite": "7d27f4edb3d5399b5e514d102a577d95e33762e13909b03eedf7edc4ba4b5b5d",
}
BASE_FILES = {
    "vae/diffusion_pytorch_model.safetensors": "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
    "vae/config.json": "bc1e208f414a315365fbecf426838f43b87c9d5c051219e0968a56e2644b2998",
    "scheduler/scheduler_config.json": "b129cebacf8f851867ec5c7c4d3f4bf787e232525a53becf4df5a72278a788d5",
}
CONFIG_SHA = "d6a17b304cec78e5a2b2a66f6af4affb2d3cbf7e278ef71a147bd75cf7d49b23"
ENCODER = "b3c922f2c292e4d732663110269215c1407ab345d28a4983890548b373e7bd9e"


def utc():
    return datetime.now(timezone.utc).isoformat()


def exclusive():
    lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                     "--format=csv,noheader,nounits"], text=True).splitlines()
    others = [pid for line in lines if (pid := line.strip()).isdigit() and int(pid) != os.getpid()]
    require(not others, f"Another GPU process is active: {others}")


def cached_path(row):
    key = hashlib.sha256(row["prompt"].encode()).hexdigest()[:24]
    path = ROOT / "artifacts/embeddings/flux" / (key + ".pt")
    require((ROOT / row["embedding_path"]).resolve() == path.resolve(), "Different prompt cache")
    return path


def read_design(stage):
    clock = stage == "time"
    file = OUT / ("clock_design.json" if clock else "quality_design.json")
    design = read(file)
    require(design["intent_sha256"] == digest(OUT / "intent.json"), "Changed experimental intent")
    shared = dict(resolution=1024, guidance=0., steps=4, batch_size=1, max_sequence_length=256,
                  encoder_provenance_sha256=ENCODER, model_sha256=WEIGHTS["lite"],
                  official_checkpoint_sha256=WEIGHTS["official"], generator_tf32={"matmul": False, "cudnn": True})
    require(all(design.get(k) == v for k, v in shared.items()), "Changed matched generation protocol")
    manifest = ROOT / "artifacts/data" / ("search.json" if clock else "search_confirm256.json")
    require(digest(manifest) == design["manifest_sha256"], "Changed source manifest")
    original = read(manifest)
    expected = original[:13] if clock else original
    rows = design["rows"]
    require(len(rows) == len(expected) == (13 if clock else 256), "Wrong design length")
    for row, src in zip(rows, expected, strict=True):
        require(all(row[k] == src[k] for k in ("id", "filename", "prompt", "seed")), "Changed prompt order")
    if stage == "smoke":
        rows = rows[:4]
    for row in rows:
        require(digest(cached_path(row)) == row["embedding_sha256"], "Changed cached embeddings for " + row["id"])
    return digest(file), rows


def load_pipeline(backend):
    import torch

    torch.set_num_threads(4)
    require(torch.cuda.get_device_capability() == (12, 0) and "5090" in torch.cuda.get_device_name(),
            "Expected RTX 5090, SM120")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    for relative, sha in BASE_FILES.items():
        require(digest(BASE / relative) == sha, f"Changed {relative}")
    require(read(ROOT / "artifacts/embeddings/flux/provenance.json")["sha256"] == ENCODER, "Wrong encoder")
    require(digest(PACKED if backend == "lite" else ORIGINAL) == WEIGHTS[backend], "Changed transformer")
    if backend == "lite":
        abi = lite_abi()
        require(abi == read(OUT / "lite_abi.json"), "Different environment from CPU ABI preflight")
        require(digest(PACKED.parent / "config.json") == CONFIG_SHA, "Changed target list")
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
        from diffusers.quantizers.nunchaku.utils import AWQW4A16Linear, SVDQW4A4Linear
        model = FluxTransformer2DModel.from_pretrained(PACKED.parent, local_files_only=True,
                                                       torch_dtype=torch.bfloat16, device_map="cuda").eval()
        named = dict(model.named_modules())
        config = read(PACKED.parent / "config.json")["quantization_config"]
        svdq = {n for n, m in named.items() if isinstance(m, SVDQW4A4Linear)}
        awq = {n for n, m in named.items() if isinstance(m, AWQW4A16Linear)}
        require(svdq == set(config["svdq_w4a4"]["targets"]) and len(svdq) == 418
                and awq == set(config["awq_w4a16"]["targets"]) and len(awq) == 76, "Wrong native target list")
        require(all(named[n].precision == "nvfp4" and named[n].rank == 64 and named[n].group_size == 16
                    and named[n].wscales.dtype == torch.float8_e4m3fn and named[n].qweight.dtype == torch.int8
                    for n in svdq), "Invalid loaded native FP4 weight layout")
        vae = AutoencoderKL.from_pretrained(BASE / "vae", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE / "scheduler", local_files_only=True)
        pipe = FluxPipeline(vae=vae, transformer=model, scheduler=scheduler, tokenizer=None,
                            tokenizer_2=None, text_encoder=None, text_encoder_2=None)
        provenance = dict(abi_sha256=digest(OUT / "lite_abi.json"), nvfp4_modules=418, awq_modules=76)
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from blackwell_quant.runtime import load_pipeline as official_pipeline
        from nunchaku.models.linear import SVDQW4A4Linear

        require(version("torch") == "2.7.0+cu128" and version("diffusers") == "0.35.1"
                and version("nunchaku") == "1.0.2+torch2.7", "Incorrect original runtime")
        pipe = official_pipeline("flux", native_checkpoint=ORIGINAL)
        packed = [m for m in pipe.transformer.modules() if isinstance(m, SVDQW4A4Linear)]
        require(len(packed) == 304 and all(m.precision == "nvfp4" and m.rank == 32 for m in packed),
                "Incorrect original fused rank-32 transformer")
        provenance = dict(nvfp4_modules=len(packed), nunchaku=version("nunchaku"))
    pipe.set_progress_bar_config(disable=True)
    require(all(p.device.type == "cuda" for p in pipe.transformer.parameters())
            and all(p.device.type == "cuda" for p in pipe.vae.parameters()), "Offloaded pipeline components")
    require(pipe.text_encoder is pipe.text_encoder_2 is None, "Unexpected online text encoder")
    provenance.update(torch=version("torch"), diffusers=version("diffusers"), cuda=torch.version.cuda,
                      device=torch.cuda.get_device_name(), tf32={"matmul": False, "cudnn": True},
                      checkpoint_sha256=WEIGHTS[backend], base_sha256=BASE_FILES, encoder_provenance_sha256=ENCODER)
    return pipe, provenance


def image(pipe, row):
    import torch

    path = cached_path(row)
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["model"] == "flux" and state["prompt"] == row["prompt"]
            and state["encoder_provenance_sha256"] == ENCODER, "Invalid cached conditioning")
    kwargs = state["kwargs"]
    require(set(kwargs) == {"prompt_embeds", "pooled_prompt_embeds"}
            and tuple(kwargs["prompt_embeds"].shape) == (1, 256, 4096)
            and tuple(kwargs["pooled_prompt_embeds"].shape) == (1, 768)
            and all(x.dtype == torch.bfloat16 for x in kwargs.values()), "Invalid embedding sizes/dtypes")
    with torch.inference_mode():
        out = pipe(**{k: v.to("cuda") for k, v in kwargs.items()}, height=1024, width=1024,
                   max_sequence_length=256, guidance_scale=0.0, num_inference_steps=4,
                   generator=torch.Generator(device="cpu").manual_seed(row["seed"])).images[0]
    require(pipe.num_timesteps == 4 and out.size == (1024, 1024) and out.mode == "RGB", "Invalid image")
    return out


def schedule(pipe):
    sigmas = pipe.scheduler.sigmas.detach().cpu().tolist()
    steps = pipe.scheduler.timesteps.detach().cpu().tolist()
    require(steps == [1000., 750., 500., 250.] and sigmas == [1., .75, .5, .25, 0.],
            f"Unexpected four-step schedule: {steps} / {sigmas}")
    return dict(timesteps=steps, sigmas=sigmas)


def latent_preflight(backend):
    """Run the installed pipeline's prepare_latents on CPU for every registered seed."""
    import torch
    from diffusers import FluxPipeline

    torch.set_num_threads(4)
    methods = SimpleNamespace(vae_scale_factor=8, _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
                              _pack_latents=FluxPipeline._pack_latents)
    record = {}
    for stage in ("time", "generate"):
        design_sha, rows = read_design(stage)
        fingerprint = hashlib.sha256()
        for row in rows:
            generator = torch.Generator(device="cpu").manual_seed(row["seed"])
            latents, ids = FluxPipeline.prepare_latents(methods, 1, 16, 1024, 1024, torch.bfloat16,
                                                       torch.device("cpu"), generator)
            require(latents.shape == (1, 4096, 64) and ids.shape == (4096, 3), "Wrong packed latent shapes")
            fingerprint.update(latents.view(torch.uint8).numpy().tobytes())
            fingerprint.update(ids.view(torch.uint8).numpy().tobytes())
        record[stage] = dict(rows=len(rows), design_sha256=design_sha, packed_noise_and_ids_sha256=fingerprint.hexdigest())
    if backend == "lite":
        original = read(OUT / "official_noise.json")
        require(original["panels"] == record, "Initial CPU noise or packing differs between runtimes")
    save(OUT / (backend + "_noise.json"), dict(panels=record, torch=version("torch"), diffusers=version("diffusers")))


def receipt(row, path, sha):
    return dict(id=row["id"], filename=row["filename"], seed=row["seed"],
                path=str(path.relative_to(ROOT)), sha256=sha)


def png_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            value.save(handle, format="PNG")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def render(stage, backend, design_sha, rows, pipe, runtime):
    dest = OUT / backend
    if stage == "smoke":
        dest = dest / "smoke"
    info = dict(backend=backend, design_sha256=design_sha, stage=stage, runtime=runtime,
                driver_sha256=digest(Path(__file__)))
    plan = dest / "execution.json"
    if plan.exists():
        require(read(plan) == info, "A different execution plan wrote this image directory")
    else:
        save(plan, info)
    prior = dest / "render.json"
    schedule_path = dest / "schedule.json"
    expected_paths = [dest / "images" / (r["filename"] + ".png") for r in rows]
    if prior.exists():
        completed = read(prior)
        expected = [receipt(row, path, digest(path)) for row, path in zip(rows, expected_paths, strict=True)]
        require(all(completed.get(k) == v for k, v in info.items()) and expected == completed["rows"]
                and completed["schedule"] == read(schedule_path)
                and set((dest / "images").glob("*.png")) == set(expected_paths),
                "Changed completed native image panel")
        return
    entries = []
    receipts = ASSETS / "render_receipts" / backend / stage / digest(plan)
    for row in rows:
        path = dest / "images" / (row["filename"] + ".png")
        evidence = receipts / (row["filename"] + ".json")
        if evidence.exists():
            item = read(evidence)
            require(item == receipt(row, path, digest(path)), "Cached render does not match its receipt")
        else:
            png_save(image(pipe, row), path)
            observed = schedule(pipe)
            if schedule_path.exists():
                require(read(schedule_path) == observed, "Changed observed scheduler")
            else:
                save(schedule_path, observed)
            item = receipt(row, path, digest(path))
            save(evidence, item)
        entries.append(item)
    require(set((dest / "images").glob("*.png")) == {ROOT / e["path"] for e in entries}, "Unexpected PNG set")
    report = dict(**info, rows=entries)
    report["schedule"] = read(schedule_path)
    save(prior, report)


def clock(backend, design_sha, rows, pipe, runtime):
    import torch

    output = OUT / backend / "latency.json"
    info = dict(backend=backend, design_sha256=design_sha, runtime=runtime, driver_sha256=digest(Path(__file__)))
    if output.exists():
        require(all(read(output).get(k) == v for k, v in info.items()), "Clock belongs to another run")
        return
    samples = []
    started = utc()
    torch.cuda.reset_peak_memory_stats()
    for row in rows:
        exclusive()
        torch.cuda.synchronize()
        start = time.perf_counter()
        image(pipe, row)
        torch.cuda.synchronize()
        samples.append(dict(id=row["id"], seed=row["seed"], seconds=time.perf_counter() - start))
        schedule(pipe)
    raw = [x["seconds"] for x in samples[3:]]
    save(output, dict(**info, started_utc=started, ended_utc=utc(), warmup=3, repeats=10,
                      warmup_samples=samples[:3], samples=samples[3:], mean_seconds=statistics.mean(raw),
                      median_seconds=statistics.median(raw), sample_stdev_seconds=statistics.stdev(raw),
                      peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(), schedule=schedule(pipe),
                      scope="Disk cache read, identity/shape checks, H2D, four denoising steps, VAE, RGB PIL; "
                            "excludes checkpoint load, file digests, warmups and PNG compression."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("kernel", "abi", "noise", "smoke", "generate", "time"))
    p.add_argument("--backend", choices=("lite", "official"), default="lite")
    p.add_argument("--fetch-kernel", action="store_true", help="fetch missing pinned files from the public HF kernel")
    args = p.parse_args()
    if args.stage == "kernel":
        native_preflight(args.fetch_kernel)
        return
    offline()
    if args.stage == "abi":
        save(OUT / "lite_abi.json", lite_abi())
        return
    if args.stage == "noise":
        latent_preflight(args.backend)
        return
    design_sha, rows = read_design(args.stage)
    dest = OUT / args.backend
    dest.mkdir(parents=True, exist_ok=True)
    with (ASSETS / ".physical_execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exclusive()
        noise_path = OUT / (args.backend + "_noise.json")
        noise = read(noise_path)
        panel = "time" if args.stage == "time" else "generate"
        require(noise["panels"][panel]["design_sha256"] == design_sha
                and noise["panels"] == read(OUT / "official_noise.json")["panels"]
                and noise["torch"] == version("torch") and noise["diffusers"] == version("diffusers"),
                "Different packed starting latents from preflight")
        pipe, runtime = load_pipeline(args.backend)
        runtime["noise_preflight_sha256"] = digest(noise_path)
        if args.stage == "time":
            clock(args.backend, design_sha, rows, pipe, runtime)
        else:
            render(args.stage, args.backend, design_sha, rows, pipe, runtime)


if __name__ == "__main__":
    main()
