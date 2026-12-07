"""Retrospective FID decomposition on five measured fixed-K PixArt gains (CPU)."""
import json
from pathlib import Path

import numpy as np

import pixart_physical_line_search as line
from plot_pixart_line import archived
from reference_bank_fid import FixedRealBank
from search_fid_features import fid_terms

OUT = line.OUT.parent / "trajectory_physical_line_midpoint_v1"
ROOT = line.parent.ROOT
LEFT, MID, RIGHT = 0.25, 0.3125, 0.375
ATOL = 1e-8


def close(a, b, tol=ATOL):
    if not np.isfinite([a, b]).all() or abs(a - b) > tol:
        raise ArithmeticError(f"Values disagree: {a} vs {b} at tolerance {tol}")


def source_banks():
    spec, panels = line.load()
    rows = panels["fit"]
    with archived():
        impl = line.bind(line.register(spec))
        line.fit(spec, rows, impl)
        info = line.validated_fit(impl)
    real = line.data.training_reference(rows)
    if ((len(rows), real.shape) != (40, (2500, 2048)) or not np.isfinite(real).all()
            or line.data.array_sha(real) != info["real_features"]):
        raise ValueError("Reference bank differs from the original FID objective")
    prior = line.read(line.poll.OUT / "fit.json")
    center, probes, _ = line.data.physical_banks(line.read(line.data.OUT / "design.json"), rows)
    source = {}
    banks = {}

    def add(kv, matrix, point):
        k, v = kv
        if (k != 0.5 or v in banks or not np.isfinite(matrix).all()
                or matrix.shape != (40, 2048) or matrix.dtype != np.float32
                or line.digest(ROOT / point["archive"]) != point["archive_sha256"]
                or line.data.array_sha(matrix) != point["features_sha256"]):
            raise ValueError(f"Unexpected physical point or feature archive at V={v}")
        source[v] = point
        banks[v] = np.asarray(matrix, dtype=np.float64)

    for key, matrix in ((line.CENTER, center), ("v_minus", probes["v_minus"]), ("v_plus", probes["v_plus"])):
        path = (line.parent.OUT / "fit_center_features.npz" if key == line.CENTER else
                line.fd.OUT / "fit" / "features" / (key + ".npz"))
        archive_sha = (prior["center_feature_archive"] if key == line.CENTER else
                       prior["endpoint_feature_archives"][key])
        add(prior["points"][key], matrix, dict(role=key, physical=prior["physical"][key], archive=str(path.relative_to(ROOT)),
            archive_sha256=archive_sha, features_sha256=line.data.array_sha(matrix), recorded_fid=prior["scores"][key]))
    for proposal, observation in zip(info["proposals"], info["observations"], strict=True):
        path = ROOT / observation["archive"]
        mat, _ = line.read_feature(path, rows, observation["archive_sha256"], {"physical_sha256": observation["physical"]})
        add(proposal["point"], mat, dict(role=proposal["kind"], physical=observation["physical"], archive=observation["archive"],
            archive_sha256=observation["archive_sha256"], features_sha256=observation["features_sha256"],
            recorded_fid=observation["fid"], score_receipt_sha256=observation["trial"]))
    if sorted(banks) != [LEFT, MID, RIGHT, 0.5, 0.625]:
        raise ValueError("Expected exactly five previously measured fixed-K gains")
    receipts = [line.OUT / "fit.json", line.OUT / "fit" / "execution.json", line.poll.OUT / "fit.json",
                line.OUT / "protocol.json", line.OUT / "implementation.json", line.parent.OUT / "fit.json",
                line.data.REAL / "manifest.json", Path(__file__).resolve()]
    context = dict(fit_manifest=spec["panels"]["fit"]["manifest"], real_features=info["real_features"],
                   real2500=spec["real2500"], scorer=spec["scorer"], base_fingerprint=info["base_fingerprint"],
                   registered_line_new_images=info["new_images"], analysis_new_images=0,
                   sha256={str(p.relative_to(ROOT)): line.digest(p) for p in receipts})
    return rows, real, banks, source, context


def summary(values):
    finite = np.array([v for v in values if v is not None], dtype=np.float64)
    if not np.isfinite(finite).all():
        raise ValueError("Unexpected nonfinite statistic")
    result = dict(n=len(values), defined=len(finite), undefined=len(values) - len(finite))
    if len(finite):
        q = np.quantile(finite, [0, 0.25, 0.5, 0.75, 1])
        result.update(zip(("min", "q25", "median", "q75", "max"), q.tolist(), strict=True))
        result.update(mean=float(finite.mean()), negative=int((finite < 0).sum()), positive=int((finite > 0).sum()))
    return result


def row_geometry(left, mid, right, rows):
    reports = []
    for l, t, u, row in zip(left, mid, right, rows, strict=True):
        du, dt, ut = u - l, t - l, u - t
        residual = t - 0.5 * (l + u)
        dl, a, b, e = map(float, map(np.linalg.norm, (du, dt, ut, residual)))
        # Guard norms relative to the scale of source coordinates before a subtraction.
        tol = 64 * np.finfo(np.float64).eps * max(1, *map(np.linalg.norm, (l, t, u)))

        def cosine(x, y, nx, ny):
            if min(nx, ny) <= tol:
                return None
            return float(np.clip(np.dot(x / nx, y / ny), -1, 1))

        reports.append(dict(id=row["id"], category=row["category"], seed=row["seed"], endpoint_l2=dl,
            left_to_mid_l2=a, mid_to_right_l2=b, midpoint_residual_l2=e,
            residual_over_half_chord=(e / (dl / 2) if dl > 2 * tol else None),
            cosine_consecutive=cosine(dt, ut, a, b), cosine_first_to_chord=cosine(dt, du, a, dl),
            cosine_second_to_chord=cosine(ut, du, b, dl)))
    keys = [k for k in reports[0] if k not in ("id", "category", "seed")]
    return dict(rows=reports, summary={k:summary([r[k] for r in reports]) for k in keys},
                denominator_guard="Each displacement norm must exceed 64*eps64*max(1, row norms of left, midpoint, right); null otherwise. For normalized residual, guard the half-chord itself.")


def term_difference(a, b):
    return {k: a[k] - b[k] for k in a}


def trace(matrix):
    return float(np.square(matrix - matrix.mean(0)).sum() / (len(matrix) - 1))


def cross_trace(a, b):
    return float(np.vdot(a - a.mean(0), b - b.mean(0)) / (len(a) - 1))


def midpoint_terms(scores, banks, real):
    left, true, right = (banks[v] for v in (LEFT, MID, RIGHT))
    interpolated = (left + right) / 2
    paired = fid_terms(interpolated, real)
    scalar = {k:(scores[LEFT][k] + scores[RIGHT][k]) / 2 for k in paired}
    total = scores[MID]
    best = min((LEFT, RIGHT), key=lambda v:scores[v]["fid"])
    residual = true - interpolated
    coordinate_trace_loss = scalar["generated_trace"] - paired["generated_trace"]
    coordinate_mean_loss = scalar["mean_squared_distance"] - paired["mean_squared_distance"]
    trace_identity_rhs = 0.25 * trace(right - left)
    mean_identity_rhs = 0.25 * float(np.square(right.mean(0) - left.mean(0)).sum())
    trace_residual = trace(residual)
    covariance_cross = cross_trace(interpolated, residual)
    recovered_trace = total["generated_trace"] - paired["generated_trace"]
    close(coordinate_trace_loss, trace_identity_rhs)
    close(coordinate_mean_loss, mean_identity_rhs)
    close(recovered_trace, trace_residual + 2 * covariance_cross)
    for s in [*scores.values(), paired, scalar]:
        close(s["fid"], s["mean_squared_distance"] + s["covariance_distance"])
        close(s["covariance_distance"], s["generated_trace"] + s["reference_trace"] - 2*s["cross_root_trace"])
    info = dict(v=MID, endpoints=[LEFT, RIGHT], scalar_interpolation=scalar, feature_interpolation=paired,
        true_minus_scalar=term_difference(total, scalar), true_minus_feature=term_difference(total, paired),
        best_endpoint_v=best, true_minus_best_endpoint=term_difference(total, scores[best]),
        scalar_minus_feature=term_difference(scalar, paired),
        identities=dict(avg_endpoint_trace_minus_feature_trace=coordinate_trace_loss,
                        quarter_trace_of_paired_endpoint_difference=trace_identity_rhs,
                        avg_endpoint_mean_term_minus_feature_mean_term=coordinate_mean_loss,
                        quarter_squared_endpoint_mean_difference=mean_identity_rhs,
                        true_minus_feature_trace=recovered_trace, midpoint_residual_trace=trace_residual,
                        twice_trace_of_covariance_between_feature_interpolation_and_residual=2*covariance_cross))
    return info, interpolated


def leave_one_out(banks, real, rows, full):
    sampled = {k:FixedRealBank(x, real) for k,x in banks.items()}
    indices = np.arange(len(rows))
    for k, bank in sampled.items():
        for term, value in bank.terms(indices).items():
            close(value, full[k][term], 1e-6)
    results = []
    for i, row in enumerate(rows):
        ix = indices[indices != i]
        scores = {k:bank.terms(ix)["fid"] for k,bank in sampled.items()}
        scalar = 0.5 * (scores["left"] + scores["right"])
        results.append(dict(id=row["id"], category=row["category"], seed=row["seed"], fid=scores,
            true_minus_scalar=scores["actual"]-scalar, true_minus_feature=scores["actual"]-scores["feature"],
            true_minus_best_endpoint=scores["actual"]-min(scores["left"], scores["right"])))
    keys = ("true_minus_scalar", "true_minus_feature", "true_minus_best_endpoint")
    return dict(generated_n=39, fixed_real_n=len(real), rows=results,
                summary={k:summary([r[k] for r in results]) for k in keys})


def analyze():
    rows, real, banks, source, provenance = source_banks()
    scores = {v:fid_terms(x, real) for v,x in banks.items()}
    for v in scores:
        close(scores[v]["fid"], source[v]["recorded_fid"], 1e-7)
    mid, paired = midpoint_terms(scores, banks, real)
    loo_banks = dict(left=banks[LEFT], right=banks[RIGHT], actual=banks[MID], feature=paired)
    full = dict(left=scores[LEFT], right=scores[RIGHT], actual=scores[MID], feature=mid["feature_interpolation"])
    return dict(analysis="Retrospective. No prospective midpoint forecast was frozen before the measured FID was known.",
        fixed_k=0.5, generated_n=len(rows), real_n=len(real), provenance=provenance,
        points=[dict(v=v, terms=scores[v], source=source[v]) for v in sorted(banks)], midpoint=mid,
        prompt_geometry=row_geometry(banks[LEFT], banks[MID], banks[RIGHT], rows),
        leave_one_generated_prompt_out=leave_one_out(loo_banks, real, rows, full))


if __name__ == "__main__":
    result = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print("Measured-minus-scalar and measured-minus-paired-feature FID:",
          result["midpoint"]["true_minus_scalar"]["fid"], result["midpoint"]["true_minus_feature"]["fid"])
