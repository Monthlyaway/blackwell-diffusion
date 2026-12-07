"""Measure the local gated effect of the stock SANA attention output bias on CPU."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sysconfig

from diffusers import DPMSolverMultistepScheduler, SanaTransformer2DModel
from diffusers.pipelines.sana.pipeline_sana import retrieve_timesteps
from safetensors import safe_open
import torch
from torch.nn import functional as F

from atomic_metadata import atomic_write_text
from download_sana_public_nvfp4 import digest, MODELDIR, ROOT
from flux_dev_packed_weight_audit import packed_vector
from verify_sana_public_nvfp4 import LOCAL, LOCAL_MODEL, OUT, require, verify_weights

SCHED = LOCAL.parent / "scheduler"
CPU_RECEIPT = "de6e2fbee42e798ee9ae53c2ea67b02499520672c9c36e638a3800b0e273a08f"
N = 20
CHANNELS = 2240


def time_gates(local, tables, steps):
    scheduler = DPMSolverMultistepScheduler.from_pretrained(str(SCHED), local_files_only=True)
    ts, _ = retrieve_timesteps(scheduler, steps, device="cpu")
    with torch.device("meta"):
        model = SanaTransformer2DModel.from_config(SanaTransformer2DModel.load_config(str(LOCAL)))
    require(not model.config.guidance_embeds, "Registered SANA uses timestep-only modulation")
    emb = model.time_embed
    emb.load_state_dict({k: local.get_tensor("time_embed." + k) for k in emb.state_dict()}, assign=True)
    require(all(p.dtype == torch.bfloat16 for p in emb.parameters()), "Time embed must use BF16 weights")
    gates = []
    for dtype in (torch.bfloat16, torch.float32):
        emb.to(dtype=dtype)
        per_step = []
        for t in ts:
            t = t.expand(2) * model.config.timestep_scale
            modulation, _ = emb(t, batch_size=2, hidden_dtype=dtype)
            require(torch.equal(modulation[0], modulation[1]), "CFG branches should share the gate")
            per_step.append(modulation[0].view(6, CHANNELS)[2])
        gates.append(tables.to(dtype)[:, None] + torch.stack(per_step))
    return ts, gates, float(model.config.timestep_scale)


def capture_inputs(dirname, offset, source_hash):
    folder = ROOT / "artifacts/calibration/sana" / dirname
    run = ROOT / "results/sana" / ("capture_" + dirname + "_1024")
    def read(path):
        source_hash[str(path.relative_to(ROOT))] = digest(path)
        return json.loads(path.read_text())
    archive = read(folder / "manifest.json")
    cfg, rows = read(run / "config.json"), read(run / "manifest.json")
    source = ROOT / cfg["manifest"]
    all_rows = read(source)
    require(len(rows) == 8 and all(r["split"] == "calibration" for r in rows)
            and rows == all_rows[offset:offset + 8] and digest(source) == cfg["manifest_sha256"],
            "Wrong calibration cohort")
    meta = archive["metadata"]
    require(meta == {**cfg, "prompts": rows} and cfg["offset"] == offset and cfg["model"] == "sana"
            and cfg["execution_kind"] == "bf16" and cfg["denoising_steps"] == N and cfg["resolution"] == 1024
            and cfg["tokens"] == 2048 and cfg["spatial_tokens"] == 8192, "Capture metadata changed")
    return folder, archive, rows


def meansq_by_call(x, masks):
    # Same weight for each CFG branch, then each selected position within branch.
    xf = x.float()
    return sum(xf[..., mask, :].double().square().mean((-1, -2)) / 2 for mask in masks)


def projection_rms(sets, block, layer_gate, local, sources, quality):
    key = f"transformer_blocks.{block}."
    W, b = (local.get_tensor(key + "attn1.to_out.0." + s) for s in ("weight", "bias"))
    positions = torch.linspace(0, 2047, 13).long()
    masks = [positions < 1024, positions >= 1024]
    totals = defaultdict(list)
    for folder, archive, rows in sets:
        def load(name):
            full = key + name
            path = folder / (full + ".pt")
            sources[str(path.relative_to(ROOT))] = digest(path)
            d = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
            require(d["metadata"] == archive["metadata"]
                    and d["token_info"]["shapes"] == [(2, 1024, CHANNELS)] and d["token_info"]["calls"] == 160
                    and d["token_info"]["steps"] == N and d["x"].shape == (2080, CHANNELS)
                    and d["x"].dtype == torch.bfloat16 and d["spatial_x"].shape == (8, 1024, CHANNELS)
                    and archive["layers"][full]["samples"] == 2080, full)
            return d
        att, hidden = load("attn1.to_out.0"), load("attn2.to_q")
        require(torch.equal(W, att["weight"]) and torch.equal(b, att["bias"]), "BF16 replay weight mismatch")
        y = F.linear(att["x"], W, b).reshape(8, N, 13, CHANNELS)
        h = hidden["x"].reshape_as(y)
        # gate and b are BF16 parameters; compute ideal additive products before any final BF16 rounding.
        gy = y.float() * layer_gate.float()[None, :, None]
        for name, x in (("projection", y), ("gated_projection", gy), ("post_residual", h)):
            totals[name].append(meansq_by_call(x, masks).mean(0))
        # Four full real CFG calls independently verify indexing and give an estimate of
        # the spatial-sampling error at the same prompt, time, and projection.
        infull = att["spatial_x"].view(4, 2048, CHANNELS)
        hfull = hidden["spatial_x"].view_as(infull)
        call_ids = [round(j * (len(rows) * N - 1) / 3) for j in range(4)]
        require(torch.equal(infull[:, positions], att["x"].view(160, 13, CHANNELS)[call_ids])
                and torch.equal(hfull[:, positions], h.view(160, 13, CHANNELS)[call_ids]),
                "Full frames disagree with capture row order")
        yfull = F.linear(infull, W, b)
        step = [i % N for i in call_ids]
        gfull = layer_gate[step, None].float() * yfull.float()
        for name, full in (("projection", yfull), ("gated_projection", gfull), ("post_residual", hfull)):
            sampled = meansq_by_call(full[:, positions], masks).sqrt()
            complete = full.double().square().mean((-1, -2)).sqrt()
            quality[name].extend((sampled / complete - 1).abs().tolist())
    return {k: torch.stack(v).mean(0).sqrt() for k, v in totals.items()}


def aggregate(effect, fixed_error, denom):
    # All tensors [block, step], each value is a channel RMS.
    energy = effect.square()
    def summarize(dim):
        return {"effect_rms": energy.mean(dim).sqrt().tolist(),
                "energy_share": (energy.sum(dim) / energy.sum()).tolist(),
                "constant_residual_over_effect": (fixed_error.square().sum(dim) / energy.sum(dim)).sqrt().tolist(),
                "effect_over_gated_projection": (energy.sum(dim) / denom["gated_projection"].square().sum(dim)).sqrt().tolist(),
                "effect_over_post_residual": (energy.sum(dim) / denom["post_residual"].square().sum(dim)).sqrt().tolist()}
    return {"by_block": summarize(1), "by_step": summarize(0),
            "constant_residual_over_effect": (fixed_error.norm() / effect.norm()).item(),
            "effect_over_gated_projection": (effect.norm() / denom["gated_projection"].norm()).item(),
            "effect_over_post_residual": (effect.norm() / denom["post_residual"].norm()).item()}


@torch.inference_mode()
def audit():
    torch.set_num_threads(2)
    receipt = verify_weights(CPU_RECEIPT)
    p = OUT / "protocol.json"
    protocol = json.loads(p.read_text())
    require(protocol["weights_sha256"] == CPU_RECEIPT and protocol["settings"] ==
            {"resolution": 1024, "steps": 20, "guidance": 4.5, "batch_size": 1}, "Public protocol changed")
    source_hash = {}
    site = Path(sysconfig.get_path("purelib"))
    for path in (Path(__file__).resolve(), p, OUT / "weights.json", SCHED / "scheduler_config.json", LOCAL / "config.json",
                 ROOT / "src/blackwell_quant/runtime.py", ROOT / "scripts/run_experiments.py", LOCAL_MODEL,
                 MODELDIR / "transformer_blocks.safetensors", site / "diffusers/schedulers/scheduling_dpmsolver_multistep.py",
                 site / "diffusers/models/transformers/sana_transformer.py", site / "diffusers/pipelines/sana/pipeline_sana.py",
                 site / "diffusers/models/normalization.py", site / "diffusers/models/embeddings.py"):
        source_hash[str(path.relative_to(ROOT))] = digest(path)
    require(source_hash[str(LOCAL_MODEL.relative_to(ROOT))] == receipt["local_reference"]["weights_sha256"] and
            source_hash[str((MODELDIR / "transformer_blocks.safetensors").relative_to(ROOT))] ==
            receipt["files"]["transformer_blocks.safetensors"]["sha256"], "Wrong model bytes")
    sets = [capture_inputs(name, offset, source_hash) for name, offset in (("activations", 0), ("heldout_activations", 8))]
    require(len({r["id"] for _, _, rows in sets for r in rows}) == 16, "Duplicate calibration prompts")
    quality = defaultdict(list)
    with safe_open(LOCAL_MODEL, framework="pt", device="cpu") as local, safe_open(
            MODELDIR / "transformer_blocks.safetensors", framework="pt", device="cpu") as public:
        tables, biases = [], []
        for i in range(N):
            k = f"transformer_blocks.{i}."
            full_table = local.get_tensor(k + "scale_shift_table")
            b = local.get_tensor(k + "attn1.to_out.0.bias")
            require(torch.equal(public.get_tensor(k + "scale_shift_table"), full_table) and
                    torch.equal(packed_vector(public.get_tensor(k + "attn.out_proj.bias"))[:CHANNELS], b), k)
            require(k + "ff.conv_point.bias" not in local.keys() and
                    public.get_tensor(k + "ff.point_conv.bias").count_nonzero().item() == 0, "Unexpected point bias")
            tables.append(full_table[2])
            biases.append(b)
        biases = torch.stack(biases)
        ts, (gate, gate_fp32), ts_scale = time_gates(local, torch.stack(tables), N)
        effect = gate.double() * biases.double()[:, None]
        effect_fp32 = gate_fp32.double() * biases.double()[:, None]
        ideal_fixed = effect.mean(dim=1, keepdim=True)
        magnitude = lambda x: x.square().mean(-1).sqrt()
        norms = magnitude(effect)
        residual = magnitude(effect - ideal_fixed)
        refs = [projection_rms(sets, i, gate[i], local, source_hash, quality) for i in range(N)]
    denom = {k: torch.stack([row[k] for row in refs]) for k in refs[0]}
    fpdiff = effect - effect_fp32
    b16_round = effect - effect.bfloat16().double()
    q = torch.tensor([0., .5, .90, .99, 1.], dtype=torch.float64)
    return {
        "protocol_sha256": digest(p), "weights_sha256": CPU_RECEIPT, "source_sha256": source_hash,
        "torch": str(torch.__version__), "ts": ts.tolist(), "timestep_scale": ts_scale,
        "scheduler": "DPMSolverMultistepScheduler", "denoising_step_order": "one-based in report; array axis follows ts",
        "axes": ["block 0-19", "denoising step in execution order"], "channels": CHANNELS,
        "captures": {"split": "calibration", "prompts": 16, "prompt_ids": [r["id"] for _, _, rows in sets for r in rows],
                     "spatial_tokens_per_branch": 1024, "sampled_flat_cfg_positions_each_call": torch.linspace(0,2047,13).long().tolist(),
                     "cfg_branch_weight": [0.5, 0.5], "observed_hidden": "attn2.to_q prehook after self-attn residual addition",
                     "projection_reference": "CPU BF16 linear replay with bias on GPU-captured attn1.to_out.0 input rows",
                     "full_frame_call_indices_per_eight_prompts": [0, 53, 106, 159], "full_frame_comparisons_per_metric": len(quality["projection"]),
                     "sampled_rms_abs_rel_error_vs_full_frame_quantiles": {
                         k: torch.quantile(torch.tensor(v,dtype=q.dtype), q).tolist() for k,v in quality.items()},
                     "quantile_levels": q.tolist()},
        "definition": "effect = (BF16 outer modulation + BF16 block table)[2] times matched FP projection bias before rounding; fixed vector = per-block, per-channel mean across 20 steps",
        "raw_bias_rms_by_block": magnitude(biases.double()).tolist(), "effect_rms": norms.tolist(),
        "optimal_fixed_vector_rms_by_block": magnitude(ideal_fixed.squeeze(1)).tolist(),
        "fixed_residual_rms": residual.tolist(), "reference_rms": {k: v.tolist() for k, v in denom.items()},
        "aggregates": aggregate(norms, residual, denom),
        "numerical_controls": {"fp32_same_bf16_weights_effect_relative_l2": float(fpdiff.norm() / effect_fp32.norm()),
                               "worst_block_step_fp32_relative_l2": float((magnitude(fpdiff) / magnitude(effect_fp32)).max()),
                               "rounding_analytic_effect_to_bf16_relative_l2": float(b16_round.norm() / effect.norm()),
                               "explicit_cfg_branches_match": True},
        "ff_point_bias": {"local_missing_keys": 20, "public_zero_bias_vectors": 20, "elements": 20 * 2304},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = OUT / "bias_gate_audit.json"
    payload = json.dumps(audit(), ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    if args.check:
        require(output.read_text() == payload, "Bias audit did not reproduce")
    else:
        atomic_write_text(output, payload)
    print(digest(output), output)
