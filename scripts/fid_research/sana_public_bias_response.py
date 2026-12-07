"""CPU replay of a single static bias fold on the frozen public SANA NVFP4 checkpoint."""
import argparse
from collections import defaultdict
from importlib import util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from atomic_metadata import atomic_write_text
from blackwell_quant.quantizer import round_e2m1
from download_sana_public_nvfp4 import digest, MODELDIR, ROOT
from flux_dev_packed_weight_audit import PACK, packed_rows, packed_vector
from pixart_terminal_scale import E2M1
from verify_sana_public_nvfp4 import LOCAL_MODEL, OUT as BASE, require

OUT = BASE / "bias_response"
GATE_EVIDENCE = "9568a754ce98efeb8b8e5a07af5e9fe8e0c060d96048cd8203c3a00483a59067"
WIDTH = 2240
BLOCKS = tuple(range(20))


def read_gate_module():
    path = BASE / "bias_gate_audit.py"
    require(digest(BASE / "bias_gate_audit.json") == GATE_EVIDENCE, "Wrong mechanism receipt")
    record = json.loads((BASE / "bias_gate_audit.json").read_text())
    require(digest(path) == record["source_sha256"][str(path.relative_to(ROOT))], "Wrong time-gate source")
    spec = util.spec_from_file_location("sana_public_gate_measurement", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, record


def directions(teacher, gate_module, record):
    biases, scale_tables = [], []
    for i in range(20):
        prefix = f"transformer_blocks.{i}."
        biases.append(teacher.get_tensor(prefix + "attn1.to_out.0.bias"))
        scale_tables.append(teacher.get_tensor(prefix + "scale_shift_table")[2])
    ts, (gates, _), ts_scale = gate_module.time_gates(teacher, torch.stack(scale_tables), 20)
    require(ts.tolist() == record["ts"] and ts_scale == record["timestep_scale"], "Time steps changed")
    shift = gates.double() * torch.stack(biases)[:, None].double()
    saved_norms = torch.tensor(record["effect_rms"], dtype=torch.float64)
    require(torch.equal(shift.square().mean(-1).sqrt(), saved_norms), "Gate/bias term differs")
    data = {}
    for i, dbar in enumerate(shift.mean(1)):
        prefix = f"transformer_blocks.{i}."
        key = prefix + "cross_attn."
        data[key + "q_linear.bias"] = (teacher.get_tensor(prefix + "attn2.to_q.weight").double() @ dbar).float().contiguous()
        data[key + "out_proj.bias"] = dbar.float().contiguous()
    archive = OUT / "directions.safetensors"
    OUT.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        loaded = load_file(archive)
        require(loaded.keys() == data.keys() and all(torch.equal(loaded[k], v) for k, v in data.items()), "Existing directions changed")
    else:
        with TemporaryDirectory(dir=OUT) as tmp:
            pending = Path(tmp) / archive.name
            save_file(data, pending)
            pending.replace(archive)
    return shift, data


class PackedProjection:
    """Decode the public checkpoint. Replay BF16 epilogue boundaries on the CPU."""

    def __init__(self, src, prefix):
        def tensor(name):
            return src.get_tensor(prefix + "." + name)
        require(prefix + ".wtscale" not in src.keys(), "Expected native default alpha=1")
        q, s = tensor("qweight"), tensor("wscales")
        n, half_k = q.shape
        require(n == 2304 and half_k == 1152, "Unexpected packed dimensions")
        codes, micros = packed_rows(q, s, torch.arange(n))
        require(torch.equal(PACK.pack_weight(codes.clone()), q), "FP4 pack mismatch")
        require(torch.equal(PACK.pack_scale(micros.bfloat16(), 16).view(torch.uint8), s.view(torch.uint8)), "FP8 pack mismatch")
        vals = torch.tensor(E2M1)[codes.long()].view(n, -1, 16)
        weight = (vals * micros.float().unsqueeze(-1)).view(n, -1)
        require(weight[:WIDTH, WIDTH:].count_nonzero() == 0, "Padded input influences output")
        self.main_weight = weight[:WIDTH, :WIDTH].bfloat16().contiguous()
        smooth = packed_vector(tensor("smooth"))
        require((smooth[:WIDTH] > 0).all() and (smooth[WIDTH:] == 0).all(), "Unexpected smooth padding")
        self.smooth = smooth[:WIDTH].float()
        self.outer = packed_vector(tensor("wcscales"))[:WIDTH].float()
        self.bias = packed_vector(tensor("bias"))[:WIDTH].clone()
        require((self.outer > 0).all(), "Nonpositive per-channel scale")
        def lowrank(name, down):
            raw = tensor(name)
            w = PACK.unpack_lowrank_weight(raw, down=down)
            require(torch.equal(PACK.pack_lowrank_weight(w, down=down), raw), "Low-rank pack mismatch")
            return w
        d = lowrank("lora_down", True)
        require(d.shape == (32, 2304) and not d[:, WIDTH:].count_nonzero(), "Unexpected rank-down padding")
        self.down = d[:, :WIDTH].contiguous()
        self.up = lowrank("lora_up", False)[:WIDTH].float().contiguous()

    def terms(self, x):
        require(x.dtype == torch.bfloat16 and x.shape[-1] == WIDTH, "Input must be logical BF16")
        flat = x.reshape(-1, WIDTH)
        z = (flat.float() / self.smooth).bfloat16().float().view(-1, WIDTH // 16, 16)
        scale = (z.abs().amax(-1, keepdim=True) * (1. / 6.)).clamp_max(448.)
        # PTX uses rcp.approx.ftz; portable nearest FP32 reciprocal can differ at code transitions.
        inv = torch.where(scale > 0, scale.reciprocal(), 0.)
        norm = z * inv
        codes = round_e2m1(norm)
        values = (codes * scale.to(torch.float8_e4m3fn).float()).reshape_as(flat)
        # E2M1 x E4M3 dequantized values are exactly representable in BF16.
        act = values.bfloat16()
        require(torch.equal(act.float(), values), "Dequantized FP4 input exceeds BF16 exactness")
        main = F.linear(act, self.main_weight).float()
        rank = F.linear(flat, self.down).float()
        return main, rank, x.shape

    def output(self, terms, delta=None):
        main, rank, shape = terms
        b = self.bias if delta is None else (self.bias.float() + delta).bfloat16()
        # BF16 fused scale/bias; double product+sum avoids an intermediate FP32 rounding.
        biased = (main.double() * self.outer.double() + b.double()).bfloat16().float()
        return torch.addmm(biased, rank, self.up.T).bfloat16().reshape(shape)

    def __call__(self, x):
        return self.output(self.terms(x))


def error_cells(a, b, positions):
    # Axes prompt, step, CFG branch. Assign equal mass to each branch despite 7/6 sampled rows.
    err = (a.double() - (b.double() if torch.is_tensor(b) else b)).square()
    return torch.stack([err[..., i, :].mean(dim=(-2, -1)) for i in positions], -1)


def numerical_controls(proj, h, h0, shift, wq, bq, dq):
    # Two real query rows (one per CFG branch), from every step of every prompt;
    # these checks are independent of any test of the proposed static fold.
    x = h[:, :, [0, -1]]
    target = F.linear(x.double(), wq.double(), bq.double())
    mean = shift.mean(1, keepdim=True)
    static = F.linear(x.double() - mean, wq.double(), bq.double())
    ideal = F.linear(mean, wq.double())
    delta_t = F.linear(shift, wq.double())
    varying = F.linear(x.double() - shift, wq.double(), bq.double())
    static_error = (target - static - ideal).abs().max().item()
    varying_error = (target - varying - delta_t).abs().max().item()
    require(max(static_error, varying_error) < 1e-7, "FP64 linear shift identity")
    # A zero shift through the input and a physical zero bias overlay reproduce
    # the original projected BF16 words on these rows (including a second GEMM).
    unshifted = (x.double() - torch.zeros_like(mean)).bfloat16()
    q = proj(x)
    require(torch.equal(q, proj.output(proj.terms(unshifted), torch.zeros_like(dq))), "Nonzero zero-shift query response")
    normalized_count = reciprocal_flips = near_boundary = 0
    for xx in (x, h0[:, :, [0, -1]]):
        z = (xx.float() / proj.smooth).bfloat16().float().reshape(-1, WIDTH // 16, 16)
        sc = (z.abs().amax(-1, keepdim=True) * (1. / 6.)).clamp_max(448.)
        inv = torch.where(sc > 0, sc.reciprocal(), 0.)
        n = z * inv
        alt = z / torch.where(sc > 0, sc, 1.)
        reciprocal_flips += int((round_e2m1(n) != round_e2m1(alt)).sum())
        near_boundary += int((round_e2m1(n * (1. - 2.**-21)) != round_e2m1(n * (1. + 2.**-21))).sum())
        normalized_count += n.numel()
    effective = (h.float() - h0.float()).double()
    return {"fp64_constant_shift_max_abs": static_error, "fp64_time_shift_max_abs": varying_error,
            "fp32_stored_q_direction_max_abs_roundoff": float((ideal.flatten() - dq.double()).abs().max()),
            "bf16_hidden_fraction_unchanged": float((h == h0).double().mean()),
            "analytic_d_t_rms": float(shift.square().mean().sqrt()),
            "hidden_rounding_error_rms": float((effective - shift).square().mean().sqrt()),
            "raw_q_direction_rms": float(dq.double().square().mean().sqrt()),
            "normalized_fp4_values_checked": normalized_count, "fp32_divide_vs_reciprocal_code_flips": reciprocal_flips,
            "codes_sensitive_to_relative_2pow_minus21": near_boundary, "zero_shift_bitwise_equal": True}


def summaries(groups):
    out = {}
    for name, measures in groups.items():
        cell = torch.stack(measures)  # layer, prompt, step, branch
        require(torch.isfinite(cell).all(), "nonfinite local replay")
        out[name] = {"rms": cell.mean().sqrt().item(), "branch_rms": cell.mean((0, 1, 2)).sqrt().tolist(),
                     "block_rms": cell.mean((1, 2, 3)).sqrt().tolist(),
                     "step_rms": cell.mean((0, 1, 3)).sqrt().tolist()}
    for key, baseline in (("native/query_fold", "native/query_stock"), ("bf16/query_fold", "bf16/query_stock"),
                          ("native/post_q_out", "native/post_stock"), ("native/post_out", "native/post_stock"),
                          ("native/post_q_out", "native/post_out")):
        a, b = torch.stack(groups[key]), torch.stack(groups[baseline])
        x, y = a.mean((1,3)), b.mean((1,3))
        out[key + "_vs_" + baseline.split("/")[-1]] = {
            "fraction_of_pooled_rms": (a.mean() / b.mean()).sqrt().item(),
            "improved_block_step_cells": int((x < y).sum()), "total_block_step_cells": x.numel(),
            "improved_prompts": int((a.mean((0,2,3)) < b.mean((0,2,3))).sum()), "total_prompts": a.shape[1]}
    return out


def cpu_audit():
    from sana_masked_attention_replay import branch_rows, captions, sdpa
    from sana_masked_kv_proposal import cache_path

    gate_module, rec = read_gate_module()
    sets, sources = [], {}
    def bind(p):
        sha = digest(p)
        path = str(p.relative_to(ROOT))
        if path in rec["source_sha256"]:
            require(rec["source_sha256"][path] == sha, "Input differs from gate receipt: " + path)
        sources[path] = sha
    for path in (LOCAL_MODEL, MODELDIR / "transformer_blocks.safetensors", BASE / "bias_gate_audit.json",
                 BASE / "bias_gate_audit.py", BASE / "weights.json", Path(__file__).resolve()):
        bind(path)
    for name in ("Linear.cpp", "SanaModel.cpp", "kernels/zgemm/gemm_base.cuh", "kernels/zgemm/gemm_w4a4.cuh",
                 "kernels/zgemm/gemm_w4a4_launch_impl.cuh", "kernels/zgemm/gemm_utils.cuh", "kernels/zgemm/lora.cuh"):
        bind(ROOT / "vendor/nunchaku/src" / name)
    for p in ("scripts/fid_research/flux_dev_packed_weight_audit.py", "scripts/fid_research/sana_masked_attention_replay.py",
              "scripts/fid_research/sana_masked_kv_proposal.py", "src/blackwell_quant/quantizer.py"):
        bind(ROOT / p)
    coverage_p = ROOT / "results/sana/text_kv_mask_diagnostic_v1/coverage.json"
    bind(coverage_p)
    coverage = json.loads(coverage_p.read_text())
    branches = branch_rows()[1]
    groups, controls = defaultdict(list), {}
    with safe_open(LOCAL_MODEL, framework="pt", device="cpu") as teacher, safe_open(
            MODELDIR / "transformer_blocks.safetensors", framework="pt", device="cpu") as public:
        shifts, direction = directions(teacher, gate_module, rec)
        bind(OUT / "directions.safetensors")
        for split, off in (("activations", 0), ("heldout_activations", 8)):
            tmp_hashes = {}
            folder, archive, rows = gate_module.capture_inputs(split, off, tmp_hashes)
            for path, value in tmp_hashes.items():
                require(rec["source_sha256"][path] == value, path)
                sources[path] = value
            for row in rows:
                bind(cache_path(row))
            witness = coverage["results"][split]["rows"]
            require([w["id"] for w in witness] == [r["id"] for r in rows], "Caption ID mismatch")
            cap, offsets = captions(teacher, rows, archive["metadata"], witness)
            sets.append((folder, archive, cap, offsets))
        text = torch.cat([s[2] for s in sets])
        for block in BLOCKS:
            prefix = f"transformer_blocks.{block}."
            native_prefix = prefix + "cross_attn."
            qproj, oproj = (PackedProjection(public, native_prefix + p) for p in ("q_linear", "out_proj"))
            dq, do = (direction[native_prefix + p + ".bias"] for p in ("q_linear", "out_proj"))
            wq, bq = (teacher.get_tensor(prefix + "attn2.to_q." + n) for n in ("weight", "bias"))
            require(torch.equal(bq, qproj.bias) and torch.equal(teacher.get_tensor(prefix + "attn2.to_out.0.bias"), oproj.bias),
                    "Teacher/public cross bias mismatch")
            def load_x(stem):
                parts = []
                for folder, archive, _, _ in sets:
                    path = folder / (prefix + stem + ".pt")
                    bind(path)
                    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                    require(obj["metadata"] == archive["metadata"] and obj["token_info"]["calls"] == 160
                            and obj["x"].shape == (2080, WIDTH) and obj["x"].dtype == torch.bfloat16, stem)
                    parts.append(obj["x"].view(8, 20, 13, WIDTH))
                return torch.cat(parts)
            h = load_x("attn2.to_q")
            recorded_attended = load_x("attn2.to_out.0")
            d = shifts[block][None, :, None]
            h0 = (h.double() - d).bfloat16()
            controls[str(block)] = numerical_controls(qproj, h, h0, d, wq, bq, dq)
            bfq = F.linear(h, wq, bq)
            bfq0 = F.linear(h0, wq, bq)
            bfqc = F.linear(h0, wq, (bq.float() + dq).bfloat16())
            qref = qproj(h)
            qterms = qproj.terms(h0)
            q0, qc = qproj.output(qterms), qproj.output(qterms, dq)
            require(torch.equal(qproj.output(qterms, torch.zeros_like(dq)), q0), "Zero query bias update")
            # Per-input oracle also recovers the realized BF16 query when an analytic time-only correction cannot.
            qideal = (q0.double() + (qref.double() - q0.double())).bfloat16()
            hideal = (h0.double() + (h.double() - h0.double())).bfloat16()
            require(torch.equal(qideal, qref) and torch.equal(hideal, h), "Input-conditioned oracle")
            kvw = public.get_tensor(native_prefix + "kv_linear.weight")
            kvb = public.get_tensor(native_prefix + "kv_linear.bias")
            k, v = F.linear(text, kvw, kvb).chunk(2, dim=-1)
            def attend(q):
                value = torch.empty_like(q)
                start = 0
                for split, (_, _, cap, offsets) in enumerate(sets):
                    for i, loc in enumerate(offsets):
                        prompt = split * len(offsets) + i
                        for ix, span in zip(branches, loc, strict=True):
                            a, b = start + span.start, start + span.stop
                            value[prompt, :, ix] = sdpa(q[prompt, :, ix], k[a:b], v[a:b], 20).bfloat16()
                    start += len(cap)
                return value
            # True masked softmax over this prompt's valid K/V, all 20 heads.
            bfatt, aref, a0, ac = [attend(x) for x in (bfq, qref, q0, qc)]
            require(torch.equal(aref[:, :, branches[0]], a0[:, :, branches[0]])
                    and torch.equal(a0[:, :, branches[0]], ac[:, :, branches[0]]), "Single-token negative CFG must ignore query")
            ref_terms = oproj.terms(aref)
            oref = oproj.output(ref_terms)
            ot0 = oproj.terms(a0)
            o0, oo = oproj.output(ot0), oproj.output(ot0, do)
            require(torch.equal(oproj.output(ot0, torch.zeros_like(do)), o0), "Zero output bias update")
            oc = oproj.output(oproj.terms(ac), do)
            target = h.float() + oref.float()
            stock = h0.float() + o0.float()
            out_only = h0.float() + oo.float()
            both = h0.float() + oc.float()
            oracle_post = hideal.float() + oproj.output(ref_terms).float()
            require(torch.equal(oracle_post, target), "Exact corrected residual does not match reference")
            # The BF16 replay also supplies an observed cross-attention reference.
            target_bf_att = h.float() + F.linear(bfatt, teacher.get_tensor(prefix + "attn2.to_out.0.weight"), oproj.bias).float()
            pairs = {
                "bf16/query_stock": (bfq0, bfq), "bf16/query_fold": (bfqc, bfq),
                "native/query_stock": (q0, qref), "native/query_fold": (qc, qref),
                "native/query_zero_oracle": (qideal, qref), "native/query_vs_bf16_unshifted": (qref, bfq),
                "bf16/attention_replay_vs_gpu": (bfatt, recorded_attended),
                "bf16/recorded_attention_rms": (recorded_attended, 0),
                "native/attention_vs_bf16_unshifted": (aref, bfatt),
                "native/attended_stock": (a0, aref), "native/attended_q_fold": (ac, aref),
                "native/post_reference_vs_bf16": (target.bfloat16(), target_bf_att.bfloat16()),
                "native/post_stock": (stock.bfloat16(), target.bfloat16()),
                "native/post_out": (out_only.bfloat16(), target.bfloat16()),
                "native/post_q_out": (both.bfloat16(), target.bfloat16()),
                "native/pre_store_stock": (stock, target), "native/pre_store_out": (out_only, target),
                "native/pre_store_q_out": (both, target),
                "native/post_input_oracle": (oracle_post.bfloat16(), target.bfloat16()),
                "reference/hidden_shift": (h, h0), "reference/query_rms": (qref, 0),
                "reference/post_rms": (target.bfloat16(), 0),
            }
            for key, (a,b) in pairs.items():
                groups[key].append(error_cells(a,b,branches))
            print("Completed layer", block, flush=True)
    return {"source_sha256": sources, "directions_sha256": digest(OUT / "directions.safetensors"),
            "gate_receipt_sha256": GATE_EVIDENCE,
            "blocks": list(BLOCKS), "ts": rec["ts"], "prompt_ids": rec["captures"]["prompt_ids"],
            "sampled_flat_cfg_positions": rec["captures"]["sampled_flat_cfg_positions_each_call"],
            "axes": ["block", "prompt", "denoising step", "CFG branch"], "cfg_order": ["negative", "positive"],
            "settings": {"resolution": 1024, "prompts": 16, "steps": 20, "query_rows_per_block": 4160,
                         "branch_balance": "equal mass per branch", "direction_amplitude": 1., "fitted_parameters": 0,
                         "numerical_backend": "CPU surrogate of release NVFP4 W4A4 rank32; not a kernel trace"},
            "statistics": summaries(groups), "numerical_controls_by_block": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and compare every numeric result")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        result = cpu_audit()
    path = OUT / "result.json"
    payload = json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.check:
        require(path.read_text() == payload, "Audit did not reproduce")
    else:
        atomic_write_text(path, payload)
    print(digest(path), path)
