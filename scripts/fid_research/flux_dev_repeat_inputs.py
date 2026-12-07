"""CPU replay of FLUX.1-dev input noise and unit gain for two existing native runs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from diffusers import FluxPipeline
from diffusers import FlowMatchEulerDiscreteScheduler
from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
from safetensors import safe_open
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.research import flux_dev
from search_fid_features import digest
from search_flux_gains import Campaign


ROOT = flux_dev.ROOT
DEV = ROOT / "results/flux_dev"
SMOKE = DEV / "smoke/native"
SEARCH = DEV / "direct_fid_gains_v1"
CENTER = SEARCH / "official/search/a1.000000000_f1.000000000"
OUT = DEV / "repeat_features4_v1/input_audit.json"


def read(path):
    return json.loads(path.read_bytes())


def tensor_hash(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def check_unit_weights(checkpoint, group_map):
    changed = elements = subnormal = 0
    names = set()
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        channels = json.loads(weights.metadata()["config"])["in_channels"]
        for name in weights.keys():
            if not name.endswith(".lora_up"):
                continue
            (target, original), = convert_flux_state_dict({name: weights.get_tensor(name)}).items()
            group = target.removesuffix(".proj_up")
            if group not in group_map or group in names or original.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected native up-projection: {name}")
            names.add(group)
            copy = torch.empty_like(original)
            Campaign.apply(SimpleNamespace(layers={group: (group_map[group], copy, original)}), (1., 1.))
            bits = original.view(torch.int16)
            changed += (copy.view(torch.int16) != bits).sum().item()
            abs_bits = bits.bitwise_and(0x7fff)
            subnormal += ((abs_bits > 0) & (abs_bits < 0x80)).sum().item()
            if (abs_bits >= 0x7f80).any():
                raise ValueError(f"Nonfinite parameters: {name}")
            elements += bits.numel()
    if names != set(group_map) or len(names) != 304:
        raise ValueError("Mismatched native groups")
    return dict(tensors=len(names), bf16_elements=elements, bitwise_changed_elements=changed,
                subnormal_elements=subnormal, finite=True), channels


def replay_inputs(rows, encoder, vae_scale, channels):
    state = SimpleNamespace(vae_scale_factor=vae_scale, _pack_latents=FluxPipeline._pack_latents,
                            _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids)
    records = []
    for row in rows:
        path = flux_dev.embedding_path(row)
        embeds = flux_dev.read_embeddings(row, encoder)
        latent_hashes = {}
        for threads in (8, 4):
            torch.set_num_threads(threads)
            latents, _ = FluxPipeline.prepare_latents(
                state, batch_size=1, num_channels_latents=channels // 4, height=1024, width=1024,
                dtype=embeds["prompt_embeds"].dtype, device=torch.device("cpu"),
                generator=torch.Generator(device="cpu").manual_seed(row["seed"]),
            )
            latent_hashes[str(threads)] = tensor_hash(latents)
        times = {tag: (folder / "images" / (row["filename"] + ".png")).stat().st_mtime_ns
                 for tag, folder in (("native_smoke", SMOKE), ("native_center", CENTER))}
        records.append(dict(id=row["id"], seed=row["seed"],
                            prompt_utf8_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                            embedding_file=str(path.relative_to(ROOT)), embedding_sha256=digest(path),
                            embedding_mtime_ns=path.stat().st_mtime_ns, image_mtime_ns=times,
                            embedding_predates_both=path.stat().st_mtime_ns < min(times.values()),
                            embedding_shapes={k:list(t.shape) for k,t in embeds.items()},
                            packed_shape=list(latents.shape), packed_bf16_sha256_by_cpu_threads=latent_hashes,
                            noise_equal=len(set(latent_hashes.values())) == 1))
    return records


def main():
    torch.set_num_threads(2)
    design, smoke = read(SEARCH / "design.json"), read(SMOKE / "config.json")
    source = design["source"]["official"]
    if flux_dev.provenance("native") != source or any(smoke[k] != v for k, v in source.items()):
        raise ValueError("Model or package provenance changed")
    runtime_files = dict(design["source_sha256"])
    if runtime_files["src/blackwell_quant/research/flux_dev.py"] != smoke["runtime_sha256"]["flux_dev.py"]:
        raise ValueError("The recorded generation functions differ")
    for name in ("scripts/run_flux_dev.py", "src/blackwell_quant/research/flux_dev.py"):
        runtime_files[name] = smoke["runtime_sha256"][Path(name).name]
    if any(digest(ROOT / name) != sha for name, sha in runtime_files.items()):
        raise ValueError("Runtime source digest differs")
    rows = read(SMOKE / "manifest.json")
    cfg = read(CENTER / "config.json")
    if (len(rows) != 4 or rows != read(CENTER / "manifest.json")[:4] or cfg["gains"] != [1.,1.]
            or cfg["control"] != "official" or design["controls"] != ["official"]
            or design["source"]["custom"] is not None):
        raise ValueError("Expected four matching rows and official unit weights")
    for key, smoke_key in (("resolution", "resolution"), ("steps", "denoising_steps"),
                           ("guidance", "guidance_scale"), ("text_length", "max_sequence_length"),
                           ("batch_size", "generation_batch_size")):
        if design[key] != smoke[smoke_key]:
            raise ValueError(f"Generation settings differ: {key}")
    weight_check, channels = check_unit_weights(flux_dev.NATIVE_FILE, read(SEARCH / "official/group_map.json"))
    vae = read(flux_dev.BASE / "vae/config.json")
    base = read(flux_dev.BASE_RECEIPT)["files"]
    for name, sha in design["base_component_hashes"].items():
        if base[name]["sha256"] != sha:
            raise ValueError(f"Scheduler or VAE differs: {name}")
    rows = replay_inputs(rows, source["encoder_provenance"]["sha256"], 2**(len(vae["block_out_channels"])-1), channels)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(flux_dev.BASE / "scheduler", local_files_only=True)
    report = dict(audit_code_sha256=digest(Path(__file__)), original_repeat_measurement=digest(DEV/"repeat_features4_v1/result.json"),
                  common_generation_sha256=smoke["runtime_sha256"]["flux_dev.py"],
                  two_entrypoints_verified_against_recorded_source=True, official_unit_weights_cpu=weight_check,
                  scheduler=type(scheduler).__name__, stochastic_sampling=scheduler.config.stochastic_sampling,
                  source_component_sha256=design["base_component_hashes"], rows=rows,
                  scope="CPU reconstruction of inputs from the installed software and receipts. Original GPU latents, per-step activations and smoke TF32 flags were not logged.")
    atomic_write_text(OUT, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(weight_check, "verified noise pairs", sum(r["noise_equal"] for r in rows))


if __name__ == "__main__":
    main()
