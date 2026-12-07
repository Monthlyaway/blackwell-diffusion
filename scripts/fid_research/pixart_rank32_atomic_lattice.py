"""CPU replay of Nunchaku's rank-down tile fan-in on authentic PixArt BF16 input words."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/pixart/rank32_atomic_lattice_v1"
CAL = ROOT / "artifacts/calibration/pixart"
AUDIT = ROOT / "results/pixart/native_trajectory_vjp_v1/projection_cpu_audit.json"
DESIGN = "809c804eb48821c64cec1406d25ec61ebb9aa729137bbb92c16f860b28800ede"
TILE, MMA, GRID_EXP = 128, 16, -12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def words(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path.exists():
        require(path.read_text() == data, f"Frozen result changed at {path}")
    else:
        with path.open("x") as stream:
            stream.write(data)


def load(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def params(name, audit):
    path = CAL / "svd_iter_r32" / (name + ".pt")
    require(sha(path) == audit["state_sha256"], "Different calibrated factors")
    s = load(path)
    require(s["layer"] == name and s["method"] == "svd_iter_r32" and s["permutation"] is None
            and s["config"]["activation_outer"] == "unit" and audit["rank"] == 32
            and audit["input_padding"] == audit["output_padding"] == 0
            and all(s[k].dtype == torch.float32 for k in ("down", "up", "smooth")), "Unexpected layer")
    d = (s["down"].bfloat16().double() / s["smooth"].bfloat16().double()).bfloat16()
    u = s["up"].bfloat16()
    pack = NunchakuWeightPacker(4)
    for logical, key, down in [(d, "proj_down", True), (u, "proj_up", False)]:
        packed = pack.pack_lowrank_weight(logical, down=down)
        require(words(packed) == audit["physical_hashes"][key] and
                torch.equal(pack.unpack_lowrank_weight(packed, down=down), logical), "Wrong packed BF16 words")
    require(d.shape == (32, audit["widths"][0]) and u.shape == (audit["widths"][1], 32), "Wrong rank axes")
    return d.float().numpy(), u.float().numpy(), dict(state_sha256=sha(path),
            down_packed_sha256=audit["physical_hashes"]["proj_down"], up_packed_sha256=audit["physical_hashes"]["proj_up"])


def captured(name, width, design, split):
    kind = "activations" if split == "train" else "heldout_activations"
    directory = CAL / kind
    archive = load(directory / (name + ".pt"))
    meta, info = archive["metadata"], archive["token_info"]
    manifest = read(directory / "manifest.json")
    require(meta == manifest["metadata"] and meta["manifest_sha256"] == design["source_sha256"]["artifacts/data/calibration.json"]
            and meta["runtime_sha256"]["runtime.py"] == design["source_sha256"]["src/blackwell_quant/runtime.py"]
            and meta["execution_kind"] == "bf16" and meta["sample_count"] == 8 and meta["denoising_steps"] == 20
            and [r["id"] for r in meta["prompts"]] == design["ids"][split]
            and (info["calls"], info["steps"]) == (160, 20) and len(info["shapes"]) == 1, "Different input trajectory")
    batch, length, channels = info["shapes"][0]
    require(batch == 2 and channels == width and info["sampling"] == "uniform rows per full denoising call"
            and archive["x"].shape == (2080, width) and archive["x"].dtype == torch.bfloat16, "Wrong BF16 token array")
    sites = design["sampling"]["rows_of_13"]
    positions = torch.linspace(0, batch * length - 1, 13).long()[sites].tolist()
    require([p // length for p in positions] == [0, 0, 1, 1], "Token sample does not balance CFG slots")
    x = archive["x"].reshape(160, 13, width)[:, sites].reshape(-1, width)
    require(torch.isfinite(x).all(), "Nonfinite input")
    return x.float().numpy(), dict(path=str((directory / (name + ".pt")).relative_to(ROOT)),
                                    selected_words_sha256=words(x), shape=list(x.shape), cfg_slot_token_positions=positions)


def partials(x, down):
    # Per output lane a native tile performs eight BF16 k=16 MMAs before one FP32 atomic.
    require(x.ndim == 2 and down.ndim == 2 and x.shape[1] == down.shape[1], "Bad partial dimensions")
    padding = -x.shape[1] % TILE
    x = np.pad(x, ((0, 0), (0, padding))).astype(np.float64)
    d = np.pad(down, ((0, 0), (0, padding))).astype(np.float64)
    output = np.empty((x.shape[1] // TILE, len(x), len(d)), dtype=np.float32)
    for tile, result in enumerate(output):
        result.fill(0)
        for k in range(tile * TILE, (tile + 1) * TILE, MMA):
            dot = x[:, k:k+MMA] @ d[:, k:k+MMA].T
            result[:] = dot + result
    require(np.isfinite(output).all(), "Nonfinite tile")
    return output


def fit(part):
    cap = (1 << 24) // len(part)
    peak = np.abs(part).max(axis=(0, 1)).astype(np.float64)
    exponents = np.zeros(len(peak), dtype=np.int32)
    active = peak > 0
    exponents[active] = np.floor(np.log2((cap / 4) / peak[active])).astype(np.int32) + GRID_EXP
    require(np.all(np.ldexp(peak, exponents - GRID_EXP) <= cap / 4), "No two-bit headroom")
    return exponents


def fold(params, e):
    folded = np.ldexp(params, e)
    require(np.isfinite(folded).all() and np.array_equal(bf16(folded).view(np.uint32), folded.view(np.uint32)) and
            np.array_equal(np.ldexp(folded, -e).view(np.uint32), params.view(np.uint32)), "Inexact BF16 factor fold")
    return folded


def bf16(x):
    return torch.from_numpy(np.ascontiguousarray(x)).bfloat16().float().numpy()


def lattice(part):
    # Cap in FP64 before narrowing to int: even a finite FP32 outlier must obey the uniform bound.
    cap = (1 << 24) // len(part)
    require(cap >= 1 and np.isfinite(part).all(), "Tile inputs exceed finite contract")
    rounded = np.rint(np.ldexp(part.astype(np.float64), -GRID_EXP))
    hits = np.abs(rounded) > cap
    q = np.clip(rounded, -cap, cap).astype(np.int32)
    exact_units = q.sum(axis=0, dtype=np.int64)
    require((np.abs(q.astype(np.int64)).sum(axis=0) <= (1 << 24)).all(), "Potential inexact FP32 partial sum")
    return np.ldexp(q.astype(np.float32), GRID_EXP), np.ldexp(exact_units.astype(np.float32), GRID_EXP), hits


def combine(part, order):
    require(len(order) == len(part) and np.array_equal(np.sort(order), np.arange(len(part))), "Invalid atomic order")
    state = np.zeros(part.shape[1:], dtype=np.float32)
    for tile in order:
        state += part[tile]
    return state


def orders(tiles, options):
    rng = np.random.default_rng(options["seed"])
    asc = np.arange(tiles)
    return [asc, asc[::-1], *(rng.permutation(tiles) for _ in range(options["random_permutations"]))]


def grouped_errors(current, reference):
    diff = current.astype(np.float64) - reference
    square = np.square(diff).reshape(8, -1)
    power = np.square(reference.astype(np.float64)).reshape(8, -1).sum(axis=1)
    require((power > 0).all(), "Zero reference for relative error")
    return np.sqrt(square.sum(axis=1) / power), np.abs(diff).reshape(8, -1).max(axis=1)


def compare(group, design, split, x, part, dp, up, exp):
    folded_d, folded_u = fold(dp, exp[:, None]), fold(up, -exp[None, :])
    actual = partials(x, folded_d)
    require(np.array_equal(actual.view(np.uint32), np.ldexp(part, exp).view(np.uint32)), "Fold altered partials")
    snapped, fixed, hits = lattice(actual)
    indices = orders(len(part), design["orders"])
    base = combine(part, indices[0])
    base_bf = bf16(base)
    high = x.astype(np.float64) @ dp.astype(np.float64).T
    u64 = up.astype(np.float64).T
    post = base_bf.astype(np.float64) @ u64
    high_post = high @ u64
    hfix = np.ldexp(fixed, -exp)
    fbf = np.ldexp(bf16(fixed), -exp)
    require(np.array_equal(fbf, bf16(hfix)), "Fold changed BF16 rounding semantics")
    fpost = bf16(fixed).astype(np.float64) @ folded_u.astype(np.float64).T
    require(np.array_equal(fpost, fbf.astype(np.float64) @ u64), "Fold altered BF16 UP projection")
    moved, movedbf = np.zeros_like(base, bool), np.zeros_like(base, bool)
    metrics = {}
    def add(key, a, b):
        vals = np.array(grouped_errors(a, b))
        metrics[key] = np.maximum(metrics.get(key, vals), vals)

    for perm in indices:
        ordinary = combine(part, perm)
        require(np.array_equal(combine(snapped, perm).view(np.uint32), fixed.view(np.uint32)), "Lattice order dependence")
        obf = bf16(ordinary)
        moved |= ordinary.view(np.uint32) != base.view(np.uint32)
        movedbf |= obf.view(np.uint32) != base_bf.view(np.uint32)
        opost = obf.astype(np.float64) @ u64
        add("ordinary_order_vs_ascending_down", ordinary, base)
        add("ordinary_order_vs_ascending_post", opost, post)
        add("ordinary_vs_fp64_down", ordinary, high)
        add("ordinary_vs_fp64_post", opost, high_post)
    add("lattice_vs_ascending_down", hfix, base)
    add("lattice_vs_ascending_post", fpost, post)
    add("lattice_vs_fp64_down", hfix, high)
    add("lattice_vs_fp64_post", fpost, high_post)
    hit = hits.transpose(1, 0, 2).reshape(8, -1)
    mf = fbf.view(np.uint32) != base_bf.view(np.uint32)
    peak_units = np.abs(np.ldexp(actual, -GRID_EXP)).max(axis=(0, 2)).reshape(8, -1).max(axis=1)
    def counted(mask, i):
        return int(mask.reshape(8, -1)[i].sum())
    prompts = {}
    for i, pid in enumerate(design["ids"][split]):
        prompts[pid] = dict(
            layer=group, hidden_elements=base.size//8, tile_elements=hits.size//8, clipped=int(hit[i].sum()),
            max_unsnapped_cap_fraction=float(peak_units[i] / ((1 << 24) // len(part))),
            ordinary_order_fp32_changed=counted(moved, i), ordinary_order_bf16_changed=counted(movedbf, i),
            lattice_vs_ascending_bf16_changed=counted(mf, i),
            error={k:dict(relative_rms=float(v[0, i]), max_abs=float(v[1, i])) for k,v in metrics.items()})
    return prompts


def worstgroups(groups):
    rows = [dict(id=i, **row) for group in groups for i,row in group.items()]
    count_keys = ["tile_elements", "hidden_elements", "clipped", "ordinary_order_fp32_changed",
                  "ordinary_order_bf16_changed", "lattice_vs_ascending_bf16_changed"]
    total = {key:sum(r[key] for r in rows) for key in count_keys}
    extrema = {}
    for key in rows[0]["error"]:
        extrema[key] = {}
        for axis in ("relative_rms","max_abs"):
            high = max(rows, key=lambda r:r["error"][key][axis])
            extrema[key][axis] = dict(value=high["error"][key][axis], id=high["id"], layer=high["layer"])
    max_cap = max(rows,key=lambda r:r["max_unsnapped_cap_fraction"])
    return dict(totals=total, worst_layer_prompt=extrema,
                peak_cap_fraction={k:max_cap[k] for k in ("layer","id","max_unsnapped_cap_fraction")})


def boundary_fixture():
    # The native model's BF16 conversion straddles the midpoint between 1 and 1+2^-7.
    p = np.asarray([1+2.**-8, 2., -2., 2.**-23], dtype=np.float32).reshape(4, 1)
    perms = [np.array([0,1,2,3]), np.array([0,3,1,2])]
    ordinary = [combine(p, order) for order in perms]
    rounded = [float(bf16(a)[0]) for a in ordinary]
    q, fixed, _ = lattice(p)
    require(rounded == [1+2.**-7,1.] and all(np.array_equal(combine(q,k),fixed) for k in perms), "Boundary fixture failed")
    return dict(partials=p[:,0].tolist(), orders=[v.tolist() for v in perms], ordinary_fp32=[float(v[0]) for v in ordinary],
                ordinary_bf16=rounded, lattice_fp32=float(fixed[0]), lattice_bf16=float(bf16(fixed)[0]))


def execute(stage):
    design = read(OUT/"design.json")
    require(sha(OUT/"design.json") == DESIGN and all(sha(ROOT/k) == v for k,v in design["source_sha256"].items()), "Different design or sources")
    audit = read(AUDIT)["layers"]
    inputs, results = {}, {}
    source = sha(Path(__file__))
    for name in design["layers"]:
        dp, up, factors = params(name, audit[name])
        x, proof = {}, {}
        for split in design["ids"]:
            x[split], proof[split] = captured(name, dp.shape[1], design, split)
        inputs[name] = dict(factors=factors, activations=proof)
        if stage == "prepare":
            continue
        expected = read(OUT/"inputs.json")
        require(expected["study_sha256"] == source and expected["design_sha256"] == DESIGN
                and inputs[name] == expected["layers"][name], "Unbound input rows, factors or study code")
        tr = partials(x["train"], dp)
        exp = fit(tr)
        results[name] = dict(tiles=len(tr), cap=(1<<24)//len(tr), exponents=exp.tolist(),
                             train_peak_by_rank=np.abs(tr).max(axis=(0,1)).tolist())
        for split in design["ids"]:
            p = tr if split == "train" else partials(x[split], dp)
            results[name][split] = compare(name,design,split,x[split],p,dp,up,exp)
    freeze(OUT/"inputs.json", dict(design_sha256=DESIGN, study_sha256=source, layers=inputs))
    if stage != "prepare":
        dest = OUT/"results.json"
        require(stage != "verify" or dest.is_file(), "Missing results")
        summary = {s:worstgroups([v[s] for v in results.values()]) for s in design["ids"]}
        freeze(dest, dict(design_sha256=DESIGN, inputs_sha256=sha(OUT/"inputs.json"),
                          fixture=boundary_fixture(), layers=results, cohorts=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare","score","verify"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    execute(parser.parse_args().stage)
