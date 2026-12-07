"""Fit a prompt-dependent native K/V gain by exact FID on previously generated images."""
import argparse
from collections import Counter

import numpy as np

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
from pixart_kv_fid_search import BASE, OUT as SOURCE
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_poll_winner import store_result
from pixart_terminal_gradient import digest
from search_fid_features import fid_terms


OUT = SOURCE.parent / "prompt_gain_fid_v1"
HALF = "half_keys_values"
ARMS = (HALF, BASE)


def route(prompt, policy):
    if policy["short"] == policy["long"]:
        return policy["short"]
    return policy["short"] if len(prompt.split()) <= policy["max_short_words"] else policy["long"]


def policies(rows):
    lengths = [len(r["prompt"].split()) for r in rows]
    thresholds = np.quantile(lengths, [.25, .5, .75], method="lower")
    yield from (dict(short=a, long=a, max_short_words=None) for a in ARMS)
    for threshold in np.unique(thresholds):
        for short, long in (ARMS, ARMS[::-1]):
            yield dict(short=short, long=long, max_short_words=int(threshold))


def assemble(assignments, banks):
    """Select one complete observed row from precisely the deployed physical arm."""
    if not set(assignments) <= set(ARMS):
        raise ValueError("Unknown packed arm")
    n = len(assignments)
    a, b = (banks[arm] for arm in ARMS)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != n:
        raise ValueError("Misaligned paired banks")
    return np.where((np.asarray(assignments) == HALF)[:, None], a, b)


def source_inputs(stage):
    train = stage == "fit"
    n = 200 if train else 800
    split = "search" if train else "confirm"
    proto = read(OUT / "protocol.json")
    for name, expected in proto["sources"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Previously recorded source changed at {name}")
    manifest = SOURCE / f"{split}{n}.json"
    rows = read(manifest)
    summary = read(SOURCE / ("selection.json" if train else "confirmation.json"))
    folder = SOURCE / split
    execution = read(folder / "execution.json")
    if (summary["n"] != len(rows) or len(rows) != n or execution["manifest_sha256"] != digest(manifest)
            or summary["run"] != digest(folder / "execution.json") or execution["stage"] != split):
        raise ValueError("Mismatch in manifest or native generation")
    old = read(SOURCE / "selection.json")
    if old["winner"] != HALF or any(execution["packed_weights"][a] != old["physical_sha256"][a] for a in ARMS):
        raise ValueError("Gain setting differs from frozen original or half")
    matrices, image_hashes = {}, {}
    scorer = read(SOURCE / "protocol.json")["scorer"]
    sources = {}
    for arm in (*ARMS, "reference"):
        path = folder / "features" / f"{arm}.npz"
        sources[arm] = summary["feature_sha256"][arm]
        matrices[arm], info = read_feature(
            path, rows, sources[arm], dict(scorer, source=arm, run=summary["run"],
                                           ordered_receipts_sha256=summary["ordered_receipts_sha256"]))
        image_hashes[arm] = info["image_hashes"]
        if (matrices[arm].shape != (n, 2048) or matrices[arm].dtype != np.float32
                or not np.isfinite(matrices[arm]).all() or len(image_hashes[arm]) != n):
            raise ValueError(f"Invalid image features for {arm}")
    ref = matrices.pop("reference")
    controls = {a: fid_terms(matrices[a], ref)["fid"] for a in ARMS}
    if any(abs(controls[a] - summary["scores"][a]["fid"]) > 1e-7 for a in ARMS):
        raise ValueError("Failed to reproduce original static FID")
    provenance = dict(manifest=digest(manifest), archives=sources, run=summary["run"],
                      physical={a: execution["packed_weights"][a] for a in ARMS},
                      protocol=digest(OUT / "protocol.json"))
    return rows, matrices, ref, controls, image_hashes, provenance


def fit():
    rows, banks, ref, controls, _, provenance = source_inputs("fit")
    queries = []
    for policy in policies(rows):
        arms = [route(r["prompt"], policy) for r in rows]
        fid = fid_terms(assemble(arms, banks), ref)["fid"]
        queries.append(dict(policy=policy, fid=fid, counts=dict(Counter(arms)), assignment=objhash(arms)))
    best = min(queries, key=lambda q: q["fid"])
    result = dict(**provenance, n=len(rows), static_fid=controls, queries=queries, policy=best["policy"],
                  fid=best["fid"], counts=best["counts"], new_images=0, reused_native_images=2*len(rows))
    store_result(OUT / "selection.json", result)
    return result


def validate():
    path = OUT / "selection.json"
    selection = read(path)
    if selection["protocol"] != digest(OUT / "protocol.json") or min(selection["queries"], key=lambda q: q["fid"])["policy"] != selection["policy"]:
        raise ValueError("Frozen training policy mismatch")
    rows, banks, ref, controls, image_hashes, provenance = source_inputs("validation")
    train = read(SOURCE / "search200.json")
    for key, fn in (("id", str), ("prompt", lexical)):
        if {fn(r[key]) for r in train} & {fn(r[key]) for r in rows}:
            raise ValueError("Training and evaluation overlap")
    arms = [route(r["prompt"], selection["policy"]) for r in rows]
    deployed = assemble(arms, banks)
    labels = groups(rows)
    contrasts = {a: paired_estimates(deployed, banks[a], ref, labels) for a in ARMS}
    fid = contrasts[HALF]["full"]["candidate"]["fid"]
    sham = None
    if selection["policy"]["short"] != selection["policy"]["long"]:
        rng = np.random.default_rng(48017)
        sampled = [fid_terms(assemble(rng.permutation(arms), banks), ref)["fid"] for _ in range(32)]
        sham = dict(assignment_seed=48017, n=32, fid=sampled, mean=float(np.mean(sampled)),
                    quantiles_05_50_95=np.quantile(sampled, [.05, .5, .95]).tolist(),
                    fraction_at_or_below_policy=float(np.mean(np.asarray(sampled) <= fid)))
    result = dict(**provenance, n=len(rows), selection_sha256=digest(path), policy=selection["policy"],
                  fid=fid, static_fid=controls, counts=dict(Counter(arms)), assignment=objhash(arms),
                  routed_image_hashes=objhash([image_hashes[a][i] for i,a in enumerate(arms)]),
                  contrasts=contrasts, same_fraction_shuffle=sham, new_images=0, reused_native_images=2*len(rows),
                  scope="Disjoint 800 prompts, scored from complete native images in existing ordinary arm banks; static panel previously published.")
    store_result(OUT / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "validate"))
    stage = parser.parse_args().stage
    result = fit() if stage == "fit" else validate()
    print(stage, result["n"], result["policy"], result["fid"], result["counts"], flush=True)
