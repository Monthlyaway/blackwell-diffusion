"""Recompute paired rank contrasts only on the original 32-image PixArt screen."""
import json
from pathlib import Path
import numpy as np

from atomic_metadata import atomic_write_text
from pixart_archive_screen import OUT as SCREEN, ROOT, digest, read, require
from search_fid_features import fid_terms

OUT = ROOT / "results/pixart/archive_rank_fid_v1"
ARMS = ["svd_iter_r8", "svd_iter_r16", "svd_iter_r32", "bf16"]
N = 32
DRAWS = 4096


def gram_fid(gg, gr, rr, gi, ri):
    a, b, cross = gg[np.ix_(gi, gi)], rr[np.ix_(ri, ri)], gr[np.ix_(gi, ri)]
    mean = a.mean() + b.mean() - 2 * cross.mean()
    covtrace = ((np.trace(a) - len(a) * a.mean()) / (len(a) - 1) +
                (np.trace(b) - len(b) * b.mean()) / (len(b) - 1))
    centered = cross - cross.mean(0) - cross.mean(1)[:, None] + cross.mean()
    return float(mean + covtrace - 2*np.linalg.svd(centered, compute_uv=False).sum() /
                 np.sqrt((len(a) - 1) * (len(b) - 1)))


def paired(a, b, real):
    x = np.concatenate((a, b)).astype(np.float64)
    rr = real @ real.T
    gg, gr = x @ x.T, x @ real.T
    all_rows = np.arange(N)
    def diff(first, second, ref):
        return gram_fid(gg, gr, rr, first, ref) - gram_fid(gg, gr, rr, second, ref)
    observed = diff(all_rows, all_rows + N, all_rows)
    require(abs(observed - (fid_terms(a, real)["fid"] - fid_terms(b, real)["fid"])) < 1e-9, "Gram FID mismatch")
    delete = [diff(z, z+N, z) for z in (np.delete(all_rows, j) for j in all_rows)]
    # Conditional sharp-null diagnostic: swap method labels within each prompt-seed pair.
    rng = np.random.default_rng(20261207)
    null = []
    boot = []
    for _ in range(DRAWS):
        swap = rng.integers(2, size=N)
        null.append(diff(all_rows + N * swap, all_rows + N * (1-swap), all_rows))
        z = rng.integers(N, size=N)
        boot.append(diff(z, z+N, z))
    return {"a_minus_b_fid": observed, "leave_one_out_range": [min(delete), max(delete)],
            "leave_one_out_sign_agreement": int(np.sum(np.sign(delete) == np.sign(observed))),
            "paired_bootstrap_percentiles_2p5_50_97p5": np.percentile(boot, [2.5, 50, 97.5]).tolist(),
            "paired_two_sided_swap_p": (1 + np.sum(np.abs(null) >= abs(observed))) / (DRAWS+1)}


def run():
    register = read(SCREEN / "extraction.json")
    sel = read(SCREEN / "selection.json")
    require(sel["extraction_sha256"] == digest(SCREEN/"extraction.json"), "Different feature extraction")
    rows = read(ROOT / register["manifest"])
    require(len(rows) == N and digest(ROOT / register["manifest"]) == register["manifest_sha256"], "Wrong historical rows")
    banks, shas = {}, {}
    for method in ARMS + ["reference"]:
        binding = register["reference"] if method == "reference" else register["arms"][method]
        path = ROOT / binding["feature"]
        require(digest(path) == binding["feature_sha256"], "Wrong archived features")
        with np.load(path, allow_pickle=False) as stream:
            x = stream["features"]
            require(stream["ids"].tolist() == [r["id"] for r in rows] and x.shape == (N, 2048)
                    and x.dtype == np.float32 and np.isfinite(x).all(), "Feature identity changed")
            banks[method] = x.astype(np.float64)
        shas[method] = digest(path)
    target = banks["reference"]
    out = {m: fid_terms(banks[m], target) for m in ARMS}
    for method in ARMS[:-1]:
        require(abs(out[method]["fid"] - sel["measured"][method]["fid32"]) < 1e-8, "FID32 reproduction")
        out[method]["archived_median_s"] = sel["measured"][method]["median_seconds"]
        displacement = banks[method] - banks["bf16"]
        out[method]["paired_feature_l2_to_bf16_rms"] = float(np.linalg.norm(displacement) / np.sqrt(N))
        out[method]["fid_to_generated_bf16"] = fid_terms(banks[method], banks["bf16"])["fid"]
    pairs = {f"r{a}_vs_r{b}": paired(banks[f"svd_iter_r{a}"], banks[f"svd_iter_r{b}"], target)
             for a, b in ((16, 32), (16, 8))}
    report = {"n": N, "rows_sha256": register["manifest_sha256"], "feature_sha256": shas,
              "driver_sha256": digest(Path(__file__)), "selection_sha256": digest(SCREEN / "selection.json"),
              "extraction_sha256": sel["extraction_sha256"], "scores": out, "pairs": pairs,
              "draws": DRAWS, "seed": 20261207,
              "scope": "Archived 32 prompt/seed matches with their 32 real features; two selected contrasts unadjusted. No new images."}
    OUT.mkdir(exist_ok=True, parents=True)
    atomic_write_text(OUT / "image32.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    run()
