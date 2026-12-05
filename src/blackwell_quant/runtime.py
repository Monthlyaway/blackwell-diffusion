"""Real pretrained pipelines, bounded calibration capture, and explicit Q/DQ modules."""
from __future__ import annotations

import gc
import hashlib
import inspect
import importlib.metadata
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from .quantizer import nvfp4, spatial_balanced_nvfp4
from .artifacts import load_state

ROOT = Path(__file__).resolve().parents[2]


def pipeline_class(model):
    from diffusers import PixArtSigmaPipeline, SanaPipeline, FluxPipeline
    return {"pixart": PixArtSigmaPipeline, "sana": SanaPipeline, "flux": FluxPipeline}[model]


def model_path(model):
    return ROOT / "artifacts/models" / model


def pipeline_kwargs(model):
    return {"variant": "bf16"} if model == "sana" else {}


def encoder_cache_key(row):
    return hashlib.sha256(row["prompt"].encode()).hexdigest()[:24]


def embedding_provenance(model):
    path = ROOT / "artifacts/embeddings" / model / "provenance.json"
    return json.loads(path.read_text())


def _encoder_provenance(model, encoder_override=None):
    """Fingerprint the actual encoder/tokenizer and preprocessing before caching."""
    folders = {"text_encoder": Path(encoder_override) if encoder_override else model_path(model) / "text_encoder",
               "tokenizer": model_path(model) / "tokenizer"}
    if model == "flux":
        folders.update(text_encoder_2=model_path(model) / "text_encoder_2", tokenizer_2=model_path(model) / "tokenizer_2")
    hash_path = ROOT / "artifacts/fingerprints/encoders.json"
    hash_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(hash_path.read_text()) if hash_path.exists() else {}
    components = {}
    for role, folder in folders.items():
        for index in folder.glob("*index*.json"):
            required = set(json.loads(index.read_text()).get("weight_map", {}).values())
            missing = [name for name in required if not (folder / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Incomplete {role} checkpoint: {missing}")
        files = {}
        for file in sorted(folder.iterdir()):
            if not file.is_file() or file.suffix not in {".json", ".safetensors", ".model", ".txt"}:
                continue
            if file.name.endswith(".ranged.json"):
                continue
            stat = file.stat()
            entry = cache.get(str(file.resolve()), {})
            if entry.get("bytes") != stat.st_size or entry.get("mtime_ns") != stat.st_mtime_ns:
                digest = hashlib.sha256()
                with file.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                entry = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}
                cache[str(file.resolve())] = entry
            files[file.name] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        if role.startswith("text_encoder") and not any(name.endswith(".safetensors") for name in files):
            raise FileNotFoundError(f"No complete encoder checkpoint in {folder}")
        components[role] = {"source": str(folder.resolve()), "files": files}
    hash_path.write_text(json.dumps(cache, indent=2))
    result = {"model": model, "components": components, "dtype": "bfloat16",
              "encoder_override": str(Path(encoder_override).resolve()) if encoder_override else None,
              "preprocessing": "pixart_clean_caption_true_sana_default_complex_instruction_flux_length256_v1",
              "diffusers": importlib.metadata.version("diffusers"),
              "transformers": importlib.metadata.version("transformers")}
    result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


@torch.inference_mode()
def encode_manifest(model, rows, device="cuda", encoder_override=None):
    if encoder_override is not None and model != "pixart":
        raise ValueError("Explicit T5 source override is currently supported only for PixArt")
    cache = ROOT / "artifacts/embeddings" / model
    cache.mkdir(parents=True, exist_ok=True)
    provenance = _encoder_provenance(model, encoder_override)
    provenance_file = cache / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text()) != provenance:
        raise ValueError("Embedding encoder/preprocessing changed; preserve old cache and use a fresh cache directory")
    provenance_file.write_text(json.dumps(provenance, indent=2))
    missing = [row for row in rows if not (cache / (encoder_cache_key(row) + ".pt")).exists()]
    if not missing:
        return cache
    extra = {}
    if encoder_override:
        from transformers import T5EncoderModel
        extra["text_encoder"] = T5EncoderModel.from_pretrained(encoder_override, torch_dtype=torch.bfloat16,
                                                              local_files_only=True)
    pipe = pipeline_class(model).from_pretrained(model_path(model), transformer=None, vae=None,
                                                  torch_dtype=torch.bfloat16, local_files_only=True,
                                                  **pipeline_kwargs(model), **extra).to(device)
    pipe.set_progress_bar_config(disable=True)
    for i, row in enumerate(missing):
        kwargs = dict(prompt=row["prompt"], device=device, num_images_per_prompt=1)
        if model == "flux":
            values = pipe.encode_prompt(**kwargs, max_sequence_length=256)
            state = dict(prompt_embeds=values[0], pooled_prompt_embeds=values[1])
        else:
            if model == "sana":
                kwargs["complex_human_instruction"] = inspect.signature(pipe.__call__).parameters["complex_human_instruction"].default
            elif model == "pixart":
                kwargs["clean_caption"] = True
            values = pipe.encode_prompt(**kwargs, do_classifier_free_guidance=True)
            state = dict(zip(("prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds",
                              "negative_prompt_attention_mask"), values, strict=True))
        state = {k: v.cpu() for k, v in state.items()}
        destination = cache / (encoder_cache_key(row)+".pt")
        temporary = destination.with_suffix(".pt.tmp")
        torch.save({"prompt": row["prompt"], "model": model, "kwargs": state,
                    "encoder_provenance_sha256": provenance["sha256"]}, temporary)
        temporary.replace(destination)
        print(f"ENCODE {model} {i+1}/{len(missing)} {row['filename']}", flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def load_pipeline(model, device="cuda", native_checkpoint=None):
    extra = dict(text_encoder=None, tokenizer=None)
    if model == "flux":
        extra.update(text_encoder_2=None, tokenizer_2=None)
    if native_checkpoint is not None:
        if model != "flux":
            raise ValueError("Fused native checkpoint loading is currently FLUX-specific")
        from nunchaku import NunchakuFluxTransformer2DModelV2
        extra["transformer"] = NunchakuFluxTransformer2DModelV2.from_pretrained(
            str(native_checkpoint), torch_dtype=torch.bfloat16, device=device).eval()
    pipe = pipeline_class(model).from_pretrained(model_path(model), torch_dtype=torch.bfloat16,
                                                local_files_only=True, **extra, **pipeline_kwargs(model)).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def eligible_pointwise(module):
    return (isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1) and module.groups == 1
            and module.stride == (1, 1) and module.padding == (0, 0) and module.dilation == (1, 1))


def target_layers(transformer):
    return {name: mod for name, mod in transformer.named_modules()
            if (isinstance(mod, nn.Linear) or eligible_pointwise(mod))
            and (name.startswith("transformer_blocks.") or name.startswith("single_transformer_blocks."))
            and not any(part.startswith("norm") for part in name.split("."))}


class PointwiseQuant(nn.Module):
    """SANA FFN 1x1 convolution as the exact channel-last linear operation."""
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x):
        batch, _, height, width = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(batch, height * width, x.shape[1])
        y = self.core(tokens)
        return y.reshape(batch, height, width, y.shape[-1]).permute(0, 3, 1, 2).contiguous()


def image_token_layer(name):
    """Only known image-stream layers; square text sequences are never image grids."""
    return (not name.startswith("single_transformer_blocks.")
            and not any(tag in name for tag in (".attn2.to_k", ".attn2.to_v", ".add_", ".to_add_out", ".ff_context")))


def generate_one(pipe, model, row, resolution, steps=None):
    cache = ROOT / "artifacts/embeddings" / model / (encoder_cache_key(row)+".pt")
    saved = torch.load(cache, map_location="cpu", weights_only=True)
    if saved["prompt"] != row["prompt"] or saved["model"] != model:
        raise ValueError("Embedding cache provenance mismatch")
    if saved.get("encoder_provenance_sha256") != embedding_provenance(model)["sha256"]:
        raise ValueError("Embedding encoder/preprocessing provenance mismatch")
    kwargs = {key: value.to("cuda") for key, value in saved["kwargs"].items()}
    kwargs.update(height=resolution, width=resolution, num_inference_steps=steps or (4 if model == "flux" else 20),
                  generator=torch.Generator(device="cpu").manual_seed(row["seed"]))
    if model == "flux":
        kwargs.update(guidance_scale=0., max_sequence_length=256)
    elif model == "pixart":
        kwargs.update(guidance_scale=4.5, use_resolution_binning=False, negative_prompt=None)
    else:
        kwargs.update(guidance_scale=4.5, use_resolution_binning=False, negative_prompt=None)
    with torch.inference_mode():
        return pipe(**kwargs).images[0]


class ActivationCapture:
    """Sample each real denoising call uniformly, preserving per-step channel profiles.

    Bounded samples are copied immediately to CPU. We save the original pretrained
    weight once per target layer so offline calibration needs no entire model load.
    """
    def __init__(self, transformer, output, steps, prompts, token_budget=2048, spatial_budget=8192):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.layers = target_layers(transformer)
        self.steps = steps
        self.total_calls, self.spatial_budget = steps * prompts, spatial_budget
        self.per_call = max(1, math.ceil(token_budget / (steps * prompts)))
        self.rows = {name: [] for name in self.layers}
        self.profiles = {name: [] for name in self.layers}
        self.spatial_rows = {name: [] for name in self.layers}
        self.calls = {name: 0 for name in self.layers}
        self.shapes = {name: set() for name in self.layers}
        self.handles = []
        for name, layer in self.layers.items():
            self.handles.append(layer.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name):
        def capture(module, args):
            x = args[0].detach()
            if eligible_pointwise(module):
                x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])
            flat = x.reshape(-1, x.shape[-1])
            count = min(self.per_call, len(flat))
            index = torch.linspace(0, len(flat)-1, count, device=x.device).long()
            self.rows[name].append(flat[index].cpu())
            self.profiles[name].append(flat.float().square().mean(0).sqrt().cpu())
            self.shapes[name].add(tuple(x.shape))
            if image_token_layer(name) and x.ndim == 3 and math.isqrt(x.shape[1]) ** 2 == x.shape[1]:
                side, tile = math.isqrt(x.shape[1]), 4
                if side >= tile and side % tile == 0:
                    # Retain a bounded number of complete actual frames. This
                    # preserves both 2D I6 neighborhoods and I4 raster groups.
                    count = max(1, self.spatial_budget // (x.shape[0] * x.shape[1]))
                    selected = {round(i * (self.total_calls - 1) / max(1, count - 1)) for i in range(count)}
                    if self.calls[name] in selected:
                        self.spatial_rows[name].append(x.cpu())
            self.calls[name] += 1
        return capture

    def finish(self, metadata):
        for handle in self.handles:
            handle.remove()
        summary = {}
        for name, layer in self.layers.items():
            if not self.rows[name]:
                continue
            samples = torch.cat(self.rows[name])
            profiles = torch.stack(self.profiles[name])
            per_step = torch.stack([profiles[i::self.steps].mean(0) for i in range(self.steps)])
            state = {"x": samples, "profiles": per_step, "weight": layer.weight.detach().reshape(layer.weight.shape[0], -1).cpu(),
                     "bias": None if layer.bias is None else layer.bias.detach().cpu(),
                     "token_info": {"shapes": sorted(self.shapes[name]), "calls": self.calls[name],
                                    "steps": self.steps, "original_weight_shape": list(layer.weight.shape), "sampling": "uniform rows per full denoising call"},
                     "metadata": metadata}
            if self.spatial_rows[name]:
                state["spatial_x"] = torch.cat(self.spatial_rows[name])
                state["token_info"]["spatial_sampling"] = "bounded complete true frames sampled across prompts and denoising steps; all CFG branches"
            torch.save(state, self.output / (name+".pt"))
            summary[name] = {"samples": len(samples), "weight_shape": list(layer.weight.shape),
                             "calls": self.calls[name]}
        (self.output/"manifest.json").write_text(json.dumps({"metadata":metadata,"layers":summary}, indent=2))
        return summary


class ReferenceQuantLinear(nn.Module):
    """Q/DQ reference. Runtime is explicitly excluded from native speed claims."""
    def __init__(self, state, bias=None, image_tokens=False):
        super().__init__()
        for key in ("residual", "down", "up", "smooth", "permutation"):
            value = state.get(key)
            self.register_buffer(key, value.to(device="cuda", dtype=torch.long if key == "permutation" else torch.bfloat16) if value is not None else None)
        self.register_buffer("bias", bias.detach() if bias is not None else None)
        self.config = state.get("config", state.get("metadata", {}))
        self.in_features, self.out_features = self.residual.shape[1], self.residual.shape[0]
        self.execution_kind = "simulated_qdq"
        self.image_tokens = image_tokens

    def forward(self, x):
        dtype = x.dtype
        if self.permutation is not None:
            x = x.index_select(-1, self.permutation)
        if self.smooth is not None:
            x = x / self.smooth.to(dtype)
        outer = self.config.get("activation_outer", self.config.get("outer", "unit"))
        group = self.config.get("token_group", 1)
        round_scale_first = self.config.get("activation_round_scale_first", False)
        if self.image_tokens and self.config.get("spatial", self.config.get("spatial_rounding", False)):
            q = spatial_balanced_nvfp4(x, outer=outer, token_group=group,
                                       strength=self.config.get("spatial_strength", 4.),
                                       tile=self.config.get("spatial_tile", 2), round_scale_first=round_scale_first)
        else:
            q = nvfp4(x, outer=outer, token_group=group, round_scale_first=round_scale_first)
        y = F.linear(q, self.residual.to(dtype))
        if self.down.shape[0]:
            y = y + F.linear(F.linear(x, self.down.to(dtype)), self.up.to(dtype))
        if self.bias is not None:
            y = y + self.bias
        return y


def replace_layers(transformer, state_dir, backend="native"):
    states = Path(state_dir)
    changed = {}
    for name in list(target_layers(transformer)):
        layer = transformer.get_submodule(name)
        file = states / (name+".pt")
        if not file.exists():
            raise FileNotFoundError(f"Missing calibrated target: {file}")
        state = load_state(file)
        if backend == "native":
            from .native import build_native
            config = state.get("config", state.get("metadata", {}))
            if config.get("activation_round_scale_first", False):
                raise ValueError(f"{name}: native activation codes require unrounded max/6 scales")
            if config.get("spatial", config.get("spatial_rounding", False)) and config.get("spatial_tile", 2) != 2:
                raise ValueError(f"{name}: current native spatial quantizer supports tile=2 only")
            params = {key: (state[key].to("cuda") if isinstance(state.get(key),torch.Tensor) else state.get(key))
                      for key in ("residual", "down", "up", "smooth", "permutation", "scales", "global_scale")}
            quantized = build_native(**params, bias=layer.bias, outer=config.get("activation_outer", config.get("outer", "unit")),
                                      token_group=config.get("token_group", 1),
                                      spatial=config.get("spatial", config.get("spatial_rounding", False)),
                                      spatial_strength=config.get("spatial_strength", 4.), image_tokens=image_token_layer(name))
            changed[name] = quantized.metadata
        else:
            quantized = ReferenceQuantLinear(state, bias=layer.bias, image_tokens=image_token_layer(name))
            changed[name] = {"execution_kind": "simulated_qdq"}
        if eligible_pointwise(layer):
            changed[name]["pointwise_conv_as_linear"] = True
            changed[name]["layout_transform_included_in_timing"] = True
            quantized = PointwiseQuant(quantized)
        parent_name, _, leaf = name.rpartition(".")
        parent = transformer.get_submodule(parent_name)
        setattr(parent, leaf, quantized)
        del layer, state
        if backend == "native":
            del params
    gc.collect()
    torch.cuda.empty_cache()
    return changed
