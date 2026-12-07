"""Offline repeat noise and randomized execution order in the frozen PixArt 400-panel."""
import itertools
from pathlib import Path

import numpy as np

from paired_fid_sensitivity import feature_data
from pixart_fid_kid_panel400 import OUT, orders
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record
from search_fid_features import fid_terms


def heldout_order_effect(target, design, labels):
    target = target.reshape(len(target), -1)
    simple, extended = np.empty_like(target), np.empty_like(target)
    for group in np.unique(labels):
        test = labels == group
        simple[test] = target[~test].mean(0)
        coeff = np.linalg.lstsq(design[~test], target[~test], rcond=None)[0]
        extended[test] = design[test] @ coeff
    def mse(prediction):
        return float(np.mean((target - prediction)**2))
    intercept, slot = mse(simple), mse(extended)
    return dict(intercept_only_mse=intercept, with_positions_mse=slot, relative_mse_reduction=1-slot/intercept)


def fid_row_costs(generated, real):
    # For equal row counts, empirical covariance FID is the squared norm
    # of the residual after an orthogonal Procrustes fit in sample space.
    x,y = generated,real
    if x.shape != y.shape:
        raise ValueError("This row allocation uses equal sample counts")
    mx,my = x.mean(0),y.mean(0)
    x = (x-mx) / np.sqrt(len(x)-1)
    y = (y-my) / np.sqrt(len(y)-1)
    u,_,vh = np.linalg.svd(x @ y.T, full_matrices=False)
    residual = x - u @ (vh @ y)
    return np.einsum("ij,ij->i",residual,residual) + np.vdot(mx-my,mx-my)/len(x)


def run():
    completion = read(OUT/"completion.json")
    quality = read(OUT/"fid.json")
    protocol = read(OUT/"protocol.json")["design"]
    rows = read(OUT/"manifest.json")
    labels = groups(rows)
    arms = list(quality["role_to_arm"].values())
    if (completion["status"] != "measured" or completion["fid_sha256"] != digest(OUT/"fid.json")
            or protocol["manifest_sha256"] != digest(OUT/"manifest.json") or sorted(arms) != ["fid","kid","svd32"]
            or objhash(labels.tolist()) != protocol["delete_labels_sha256"]):
        raise ValueError("Completed ordinary/shared-prefix protocol mismatch")
    schedule = orders(rows, arms+["capture"], "generation")
    receipts = []
    for row in rows:
        path = OUT/"rows"/(row["filename"]+".json")
        receipt = read(path)
        if (receipt["run"] != completion["run"] or receipt["id"] != row["id"]
                or receipt["order"] != schedule[row["id"]] or not receipt["original_replay_exact_rgb"]):
            raise ValueError("Invalid realized order or equality check")
        receipts.append(digest(path))
    if objhash(receipts) != quality["ordered_receipts_sha256"]:
        raise ValueError("Per-row receipts have changed")
    def bank(key):
        path = OUT/"features"/(key+".npz")
        ids, mat, source = feature_data(path)
        if (digest(path) != quality["feature_sha256"][key] or ids.tolist() != [r["id"] for r in rows]
                or source["run"] != quality["run"] or source["source"] != key):
            raise ValueError("Frozen feature bank mismatch")
        return mat.astype(np.float64)
    real = bank("reference")
    ordinary = {arm:bank("ordinary/"+arm) for arm in arms}
    paired = {arm:bank("paired/"+arm) for arm in arms}
    cats = sorted({r["category"] for r in rows})
    arm_results = {}
    for arm in arms:
        a,b = paired[arm], ordinary[arm]
        slots = np.array([[schedule[r["id"]].index(k) for k in (arm,"capture")] for r in rows])
        # Separate categorical effects for ordinary trajectory slot and captured
        # trajectory slot; one reference level per four-position factor.
        design = np.column_stack((np.ones(len(a)),np.eye(4)[slots[:,0],1:],np.eye(4)[slots[:,1],1:]))
        for cat, j in itertools.product(cats, range(2)):
            mask = np.array([r["category"] == cat for r in rows])
            if not np.array_equal(np.bincount(slots[mask,j], minlength=4), [10]*4):
                raise ValueError("Ordinal slots are unbalanced inside a prompt category")
        contrib = fid_row_costs(b,real) - fid_row_costs(a,real)
        expected = quality["physical_fid"]["ordinary/"+arm]["fid"] - quality["physical_fid"]["paired/"+arm]["fid"]
        if abs(contrib.sum()-expected) > 1e-8:
            raise ArithmeticError("Procrustes row costs do not reproduce the exact FID contrast")
        norm = np.linalg.norm(b-a,axis=1)
        arm_results[arm] = dict(
            ordinary_minus_same_weight_paired_fid=expected, row_cost_delta_sum=float(contrib.sum()),
            repeat_feature_l2_median=float(np.median(norm)),
            weight_change_shared_prefix_l2_median=float(np.median(np.linalg.norm(a-paired["svd32"],axis=1))),
            predict_feature_displacement=heldout_order_effect(b-a,design,labels),
            predict_feature_distance=heldout_order_effect(norm,design,labels),
            predict_fid_contribution=heldout_order_effect(contrib,design,labels))
    # Swap two actual baseline outputs independently within prompts, fixing the
    # original panel, the real bank and the two observed executions per prompt.
    # Each complementary comparison measures exact FID, without a linear proxy.
    rng = np.random.default_rng(805187)
    null = []
    for _ in range(128):
        flip = rng.random((len(rows),1)) < .5
        x,y = paired["svd32"], ordinary["svd32"]
        null.append(fid_terms(np.where(flip,x,y),real)["fid"] - fid_terms(np.where(flip,y,x),real)["fid"])
    null = np.array(null)
    symmetric = np.concatenate((null,-null))
    result = dict(panel_sha256=digest(OUT/"completion.json"),source_sha256=digest(Path(__file__)),
        roles=arm_results, baseline_relabeling=dict(draws=128, reflected_values=256, seed=805187,
        centered_interval_p025_p975=np.quantile(symmetric,[.025,.975]).tolist(), rms=float(np.sqrt(np.mean(null**2)))),
        scope="Retrospective within-panel diagnostic. No new trajectories. All four ordinal positions have ten observations "
              "per category per arm. The two models for each target fit the other nine prompt groups; positive relative MSE "
              "reduction favors execution-position effects. FID contributions are the change in each row’s squared residual after orthogonal "
              "sample-space Procrustes alignment of centered features, plus an equal share of the mean term. They depend on the full panel. Complementary relabeling is descriptive conditional on the observed "
              "native SVD32 trajectory pair for each prompt and a common fixed reference. It assumes exchangeable baseline "
              "realizations; it does not estimate the standard error of a new full experiment with new prompts.")
    record(OUT/"native_order_noise.json",result,immutable=True)
    return result


if __name__=="__main__":
    print(run(),flush=True)
