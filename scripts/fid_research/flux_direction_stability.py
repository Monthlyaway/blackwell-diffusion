"""Recompute central FID slopes over paired, category-stratified halves of FLUX round 0.

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:scripts .venv/bin/python scripts/fid_research/flux_direction_stability.py schnell
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from atomic_metadata import atomic_write_text
from search_fid_features import ROOT, digest, fid_terms, load_manifest

OUT = ROOT / "results/flux_dev/round0_direction_stability_v1"
PROTOCOL_SHA = "cbb5501bc1a3ea93c4ecdcaf792cbb9c95219a738daee9b225822cce952ae762"
POINTS = ((1., 1.), (.9375, 1.), (1.0625, 1.), (1., .9375), (1., 1.0625))
NAMES = ("center", "attention_minus", "attention_plus", "ffn_minus", "ffn_plus")
AXES = ("attention", "feedforward")


def read(path):
    return json.loads(path.read_text())


def freeze(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Changed frozen output {path}")
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def hash_rows(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def feature_bank(path, expected, ids, provenance):
    if digest(path) != expected:
        raise ValueError(f"Feature archive checksum mismatch at {path}")
    with np.load(path, allow_pickle=False) as archive:
        x = archive["features"]
        if (archive["ids"].tolist() != ids or json.loads(str(archive["provenance"])) != provenance
                or x.dtype != np.float32 or x.shape != (len(ids), 2048) or not np.isfinite(x).all()):
            raise ValueError(f"Feature provenance or row content mismatch at {path}")
    return x.astype(np.float64)


def load_inputs(model, protocol):
    source = protocol["source_designs"][model]
    origin = ROOT / source["path"]
    design_file = origin / "design.json"
    design = read(design_file)
    control, steps, guidance = ("official", 50, 3.5) if model == "dev" else ("custom", 4, 0.)
    if (source["design_sha256"] != digest(design_file) or design["model"] != model
            or (design["train_base"], design["steps"], design["guidance"]) != (control, steps, guidance)
            or design["resolution"] != 1024 or design["initial_step"] != protocol["half_width"]):
        raise ValueError("Source campaign differs from the registered design")
    spec = design["search"]
    manifest = Path(spec["path"])
    rows = load_manifest(manifest)[:128]
    ids = [r["id"] for r in rows]
    if (digest(manifest) != spec["sha256"] or len(rows) != spec["count"] or len(set(ids)) != 128
            or hash_rows(rows) != spec["selected_rows_sha256"]):
        raise ValueError("Candidate search manifest changed")
    real_hashes = [digest(Path(r["reference_image"])) for r in rows]
    if real_hashes != spec["reference_image_sha256"]:
        raise ValueError("Real reference bytes changed")
    round_file = origin / "rounds/0.json"
    recorded = read(round_file)
    scores = recorded["realized_search_scores"]
    if (recorded["iteration"] != 0 or recorded["radius"] != protocol["half_width"]
            or tuple(recorded["incumbent"]) != POINTS[0] or tuple(tuple(s["gains"]) for s in scores) != POINTS
            or recorded["selected"] != min(scores, key=lambda s: s["fid"])["gains"]):
        raise ValueError("Unexpected first-round design or selection")
    policy = design["feature_policy"]
    real_file = origin / "search/real.npz"
    real_hash = scores[0]["ref_features_sha256"]
    real = feature_bank(real_file, real_hash, ids, dict(policy, source="real MJHQ", image_hashes=real_hashes))
    audits = {}
    banks = []
    for name, point, score in zip(NAMES, POINTS, scores, strict=True):
        folder = origin / control / "search" / ("a%.9f_f%.9f" % point)
        cfg_file = folder / "config.json"
        cfg = read(cfg_file)
        if (cfg["design_sha256"] != source["design_sha256"] or cfg["gains"] != list(point)
                or cfg["control"] != control or cfg["sample_count"] != 128 or score["count"] != 128
                or read(folder/"manifest.json") != rows or read(folder/"fid.json") != score
                or score["control"] != control or score["ref_features_sha256"] != real_hash):
            raise ValueError(f"Unmatched physical arm {name}")
        pngs = [digest(folder/"images"/(r["filename"]+".png")) for r in rows]
        mat = feature_bank(folder/"features.npz", score["features_sha256"], ids,
                           dict(policy, config_sha256=digest(cfg_file), image_hashes=pngs))
        error = abs(fid_terms(mat, real)["fid"] - score["fid"])
        if error > 1.e-7:
            raise ValueError(f"Full score disagrees with source at {name}")
        audits[name] = dict(feature=score["features_sha256"], config=digest(cfg_file), images=hash_rows(pngs),
                            reported_fid=score["fid"], absolute_reproduction_error=error)
        banks.append(mat)
    audit = dict(design=source["design_sha256"], round=digest(round_file), selected_rows_sha256=hash_rows(rows),
                 ordered_real_image_hashes=hash_rows(real_hashes), real_feature_sha256=real_hash, generated=audits)
    return banks, real, rows, audit


def category_splits(categories, draws, seed):
    cats = np.asarray(categories)
    levels = np.unique(cats)
    members = [np.flatnonzero(cats == level) for level in levels]
    odd = [i for i, group in enumerate(members) if len(group) % 2]
    if len(cats) % 2:
        raise ValueError("Complementary equal halves require an even panel")
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(draws):
        left_extra = set(rng.permutation(odd)[:len(odd)//2])
        left, right = [], []
        for i, group in enumerate(members):
            permuted = rng.permutation(group)
            n = len(group)//2 + int(i in left_extra)
            left.extend(permuted[:n])
            right.extend(permuted[n:])
        yield np.sort(left), np.sort(right)


def central(scores, h):
    return np.array([scores[2] - scores[1], scores[4] - scores[3]], dtype=float) / (2*h)


def quantiles(x):
    x = np.asarray(x)
    if not len(x):
        return None
    qs = [0, 5, 25, 50, 75, 95, 100]
    return dict(zip(map(str, qs), np.percentile(x, qs).tolist(), strict=True))


def summarize(terms, full_gradient):
    derivatives = np.asarray(terms, dtype=np.float64)
    a, b = derivatives[:,0], derivatives[:,1]
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = den > 0
    cos = np.clip(np.einsum("ij,ij->i", a[valid], b[valid])/den[valid], -1., 1.)
    axis = {}
    for j, name in enumerate(AXES):
        signs = np.sign(derivatives[:,:,j])
        axis[name] = dict(same_sign_between_halves=float(np.mean(signs[:,0] == signs[:,1])),
                          sign_agreement_with_full_128=float(np.mean(signs == np.sign(full_gradient[j]))),
                          zero_halves=int((signs == 0).sum()), half_slopes=quantiles(derivatives[:,:,j].ravel()))
    return dict(cosine_percentiles=quantiles(cos), cosine_positive_fraction=float(np.mean(cos > 0)) if cos.size else None,
                undefined_cosines=int(sum(~valid)), num_pairs=len(derivatives), axes=axis)


def analyze(model):
    protocol_path = OUT/"protocol.json"
    if digest(protocol_path) != PROTOCOL_SHA:
        raise ValueError("Frozen split plan changed")
    protocol = read(protocol_path)
    banks, real, rows, sources = load_inputs(model, protocol)
    h = protocol["half_width"]
    scores = [fid_terms(bank, real)["fid"] for bank in banks]
    grad = central(scores, h)
    resampling = protocol["resampling"]
    categories = [row["category"] for row in rows]
    splits = category_splits(categories, resampling["draws"], resampling["seed"])
    terms, records = [], []
    for left, right in splits:
        if (len(left) != len(right) or len(left) != 64 or np.intersect1d(left, right).size
                or np.union1d(left, right).size != len(rows)):
            raise ValueError("Incomplete split")
        slopes = []
        for indices in (left, right):
            r = real[indices]
            half_scores = [fid_terms(bank[indices], r)["fid"] for bank in banks]
            slopes.append(central(half_scores, h).tolist())
        terms.append(slopes)
        records.append(dict(left=left.tolist(), ordered_slopes=slopes))
    split_file = OUT/(model+"_splits.json")
    freeze(split_file, records)
    output = dict(model=model, protocol_sha256=PROTOCOL_SHA, script_sha256=digest(Path(__file__)),
                  sources=sources, splits_sha256=digest(split_file), split_indices_sha256=hash_rows([s["left"] for s in records]),
                  full_128=dict(fids=dict(zip(NAMES, scores, strict=True)), central_gradient=grad.tolist(),
                                one_sided={a:dict(left=(scores[0]-scores[2*i+1])/h, right=(scores[2*i+2]-scores[0])/h)
                                           for i, a in enumerate(AXES)}), paired_halves=summarize(terms, grad))
    freeze(OUT/(model+".json"), output)
    print(json.dumps({"full_128":output["full_128"],"paired_halves":output["paired_halves"]},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["schnell", "dev"])
    analyze(parser.parse_args().model)
