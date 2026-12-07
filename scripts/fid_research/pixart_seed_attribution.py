"""Check whether the same PixArt prompts move FID in the same direction across noise seeds."""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pixart_gain_fid_context import array_sha
from pixart_gain_slope_error import row_secants
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest, record
from pixart_trajectory_metric import training_reference
from search_fid_features import ROOT, fid_terms


OUT = ROOT / "results/pixart/trajectory_seed_fid_v1"
TRAJECTORY = OUT.parent / "trajectory_gain_fid_v1"
DESIGN = "5fcc1ee9a9e0b75a23e28fb8d14ebd8966d06e20b13b39f90c8914e7e8b6f31e"
PERMUTATIONS = 9999


def association(original, alternate, categories):
    x = np.asarray(original, dtype=np.float64)
    y = np.asarray(alternate, dtype=np.float64)
    categories = np.asarray(categories)
    if x.ndim != 1 or x.shape != y.shape or x.shape != categories.shape or not np.isfinite([x,y]).all():
        raise ValueError("Expected aligned finite per-prompt FID contributions")
    groups = [np.flatnonzero(categories == c) for c in np.unique(categories)]
    if any(len(ix) < 2 for ix in groups):
        raise ValueError("Within-category permutations require multiple prompts per group")
    xc, yc = x.copy(), y.copy()
    for ix in groups:
        xc[ix] -= x[ix].mean()
        yc[ix] -= y[ix].mean()
    denom = np.linalg.norm(xc) * np.linalg.norm(yc)
    if denom == 0:
        return dict(within_category_r=None, upper_tail_p=None, exceedances=None,
                    reason="A seed has no within-category variation")
    observed = float(xc @ yc)
    null = np.zeros(PERMUTATIONS)
    rng = np.random.Generator(np.random.PCG64(291108))
    for ix in groups:
        order = rng.permuted(np.broadcast_to(yc[ix], (PERMUTATIONS,len(ix))), axis=1)
        null += order @ xc[ix]
    # Include numerical ties when the same scalar product uses a different summation order.
    exceed = int(np.count_nonzero(null >= observed - 32*np.finfo(float).eps*denom))
    return dict(within_category_r=float(observed / denom), upper_tail_p=(exceed+1)/(PERMUTATIONS+1),
                exceedances=exceed, permutations=PERMUTATIONS, pooled_r=float(np.corrcoef(x,y)[0,1]),
                pooled_spearman=float(spearmanr(x,y).statistic))


def analyze():
    design = read(OUT/"attribution_design.json")
    old_path = OUT.parent/"trajectory_v_perturbation_v1/result.json"
    selected = OUT/"fit/selection.json"
    if (digest(OUT/"attribution_design.json") != DESIGN or digest(OUT/"design.json") != design["seed_design"]
            or digest(old_path) != design["prior"]):
        raise ValueError("Seed attribution inputs changed")
    choice, old = read(selected), read(old_path)
    rows = read(TRAJECTORY/"fit.json")
    ids = [r["id"] for r in rows]
    real = training_reference(rows)
    real_sha = array_sha(real)
    if (len(ids) != 40 or len(set(ids)) != 40 or old["source"]["fit_manifest"] != digest(TRAJECTORY/"fit.json")
            or [r["id"] for r in choice["rows"]] != ids or real_sha != old["source"]["real_features"]
            or real_sha != choice["real_array_sha256"]):
        raise ValueError("Seed comparison requires the original prompt order and training reference")
    physical = {p["v"]:p["physical"] for p in old["points"]}
    if choice["physical"] != {"center":physical[.5], "endpoint":physical[.375]}:
        raise ValueError("Expected the two original physical V gains at K=.5")
    outputs = {}
    for seed in ("original","alternate"):
        banks, scores = {}, {}
        for arm in ("center","endpoint"):
            source = choice["archives"][seed][arm]
            path = ROOT/source["path"]
            if digest(path) != source["sha256"]:
                raise ValueError(f"Changed feature archive {path}")
            with np.load(path,allow_pickle=False) as data:
                bank = data["features"]
                if (data["ids"].tolist() != ids or bank.shape != (40,2048)
                        or bank.dtype != np.float32 or not np.isfinite(bank).all()):
                    raise ValueError("Feature rows do not match the registered prompts")
            banks[arm] = bank
            scores[arm] = fid_terms(bank,real)["fid"]
            if abs(scores[arm] - choice["scores"][seed][arm]["fid"]) > 1e-7:
                raise ValueError("Source FID does not reproduce")
        delta = scores["endpoint"] - scores["center"]
        contributions, nodes, err = row_secants(banks["center"],banks["endpoint"],real,.5,delta)
        outputs[seed] = dict(delta=delta, contributions=contributions.tolist(), nodes=nodes, sum_error=err)
    historical = next(v for v in old["pairs"] if (v["v_from"],v["v_to"]) == (.375,.5))
    expected = [-r["signed_fid_contribution"] for r in historical["prompts"]]
    if [r["id"] for r in historical["prompts"]] != ids or not np.allclose(
            outputs["original"]["contributions"],expected,atol=1e-6,rtol=0):
        raise ArithmeticError("Original row-wise FID decomposition disagrees with prior study")
    statistics = association(outputs["original"]["contributions"],outputs["alternate"]["contributions"],
                             [r["category"] for r in rows])
    receipt = dict(design=DESIGN, selection=digest(selected), code=digest(Path(__file__)), ids=ids,
                   categories=[r["category"] for r in rows], physical=choice["physical"],
                   real=real_sha, seeds=outputs, statistics=statistics, new_images=0)
    record(OUT/"attribution.json",receipt,immutable=True)
    print(statistics,flush=True)


if __name__ == "__main__":
    analyze()
