"""Choose one second-round FLUX gain query from first-round scalar FIDs and audit its retained FID."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import flux_direction_stability as panel
from search_fid_features import ROOT, digest, fid_terms

OUT = ROOT / "results/flux_dev/round2_fid_forecast_v1"
PROTOCOL_SHA = "de5dcc4f3aac766f2cc0e7555a5f74432038245c8da360c21e132581c99a824c"


def plan(model):
    path = OUT/"protocol.json"
    if digest(path) != PROTOCOL_SHA or digest(panel.OUT/"protocol.json") != panel.PROTOCOL_SHA:
        raise ValueError("Forecast or source authentication protocol changed")
    spec = panel.read(path)
    source = spec["source_designs"][model]
    origin = ROOT/source["path"]
    if digest(origin/"design.json") != source["sha256"]:
        raise ValueError("Campaign source changed")
    return spec, origin


def stencil(spec, incumbent):
    return (np.asarray(incumbent) + spec["h"]*np.array(spec["target_stencil"])).tolist()


def arm_folder(origin, control, gains):
    return origin/control/"search"/("a%.9f_f%.9f" % tuple(gains))


def estimates(spec, measured, points):
    center, a_minus, a_plus, f_minus, f_plus = measured
    linear = np.array([a_plus-a_minus, f_plus-f_minus])/2
    quadratic = np.array([a_plus+a_minus, f_plus+f_minus])/2 - center
    u = (np.array(points)-np.asarray(spec["original_center"]))/spec["h"]
    first = center + u @ linear
    second = first + (u*u) @ quadratic
    curves = {}
    for name, scores in zip(spec["fits"], (first, second), strict=True):
        ranked = np.argsort(scores, kind="stable").tolist()
        curves[name] = dict(predictions=scores.tolist(), rank_order=ranked, top_index=ranked[0],
                            chosen_gains=points[ranked[0]])
    return dict(center_fid=center, beta=linear.tolist(), gamma=quadratic.tolist(), curves=curves,
                flags=[dict(point=p, h_units=v.tolist(), outside_axis_bounds=bool(max(abs(v))>1),
                            outside_convex_hull=bool(sum(abs(v))>1), unsupported_cross_term=bool(v[0]*v[1]))
                       for p, v in zip(points,u,strict=True)])


def forecast(model):
    spec, origin = plan(model)
    design = panel.read(origin/"design.json")
    control = design["train_base"]
    _, _, _, audit = panel.load_inputs(model, panel.read(panel.OUT/"protocol.json"))
    first = panel.read(origin/"rounds/0.json")
    incumbent = first["selected"]
    scores = [s["fid"] for s in first["realized_search_scores"]]
    candidates = stencil(spec, incumbent)
    if len({tuple(p) for p in candidates} - set(panel.POINTS)) != 4:
        raise ValueError("Expected four novel second-round gains")
    report = dict(model=model, prospective=(model=="dev"), protocol=PROTOCOL_SHA, source=audit,
                  forecast_code=digest(Path(__file__)), verification_code=digest(Path(panel.__file__)),
                  first_round_gains=list(map(list,panel.POINTS)), first_round_fid=scores, incumbent=incumbent,
                  incumbent_fid=min(scores), new_gains=candidates, **estimates(spec, scores, candidates))
    path = OUT/(model+"_forecast.json")
    if path.exists():
        old = panel.read(path)
        if {k:old[k] for k in report} != report or old["novel_fid_receipts_absent_at_freeze"] != (model=="dev"):
            raise ValueError("Frozen forecast changed")
        return path
    absent = not (origin/"rounds/1.json").exists() and all(not (arm_folder(origin,control,p)/"fid.json").exists() for p in candidates)
    if model == "dev" and not absent:
        raise ValueError("Prospective dev forecast missed the first novel FID receipt")
    report.update(frozen_utc=datetime.now(timezone.utc).isoformat(), novel_fid_receipts_absent_at_freeze=absent)
    panel.freeze(path, report)
    return path


def decisions(incumbent, scores, curves):
    scores = np.asarray(scores)
    retained = np.minimum(incumbent, scores)
    oracle = float(retained.min())
    uniform = float(np.mean(retained))
    actual = {}
    for name, curve in curves.items():
        idx = curve["top_index"]
        diff = np.asarray(curve["predictions"])-scores
        actual[name] = dict(top_index=idx, chosen_gains=curve["chosen_gains"], measured_query_fid=float(scores[idx]),
                            retained_fid=float(retained[idx]), regret_fid=float(retained[idx]-oracle),
                            retained_minus_uniform=float(retained[idx]-uniform), forecast_minus_measured=diff.tolist(),
                            mean_absolute_error=float(abs(diff).mean()))
    return dict(incumbent_fid=incumbent, best_new_index=int(np.argmin(scores)), best_new_fid=float(scores.min()),
                oracle_retained_fid=oracle, uniform_one_query_expected_retained_fid=uniform,
                uniform_one_query_expected_regret=uniform-oracle, methods=actual)


def evaluate(model):
    spec, origin = plan(model)
    path = OUT/(model+"_forecast.json")
    if not path.is_file():
        raise ValueError("Store the dated forecast before evaluating the target round")
    pred = panel.read(forecast(model))
    _, real, rows, audit = panel.load_inputs(model, panel.read(panel.OUT/"protocol.json"))
    if audit != pred["source"]:
        raise ValueError("First-round evidence changed")
    record = panel.read(origin/"rounds/1.json")
    second = record["realized_search_scores"]
    points = pred["new_gains"]
    if (record["iteration"] != 1 or record["radius"] != spec["h"]/2 or record["incumbent"] != pred["incumbent"]
            or [s["gains"] for s in second] != [pred["incumbent"], *points]
            or abs(second[0]["fid"] - pred["incumbent_fid"]) > 1e-7
            or record["selected"] != min(second,key=lambda s:s["fid"])["gains"]):
        raise ValueError("Second-round points differ from the frozen forecast")
    design = panel.read(origin/"design.json")
    ids = [r["id"] for r in rows]
    receipts = []
    for arm in second:
        folder = arm_folder(origin, design["train_base"], arm["gains"])
        cfg_path = folder/"config.json"
        cfg = panel.read(cfg_path)
        if (panel.read(folder/"fid.json") != arm or cfg["design_sha256"] != audit["design"]
                or cfg["gains"] != arm["gains"] or cfg["control"] != design["train_base"]
                or panel.read(folder/"manifest.json") != rows or arm["count"] != 128
                or cfg["sample_count"] != 128 or arm["ref_features_sha256"] != audit["real_feature_sha256"]):
            raise ValueError("Second-round provenance differs from source")
        imgs = [digest(folder/"images"/(r["filename"]+".png")) for r in rows]
        prov = dict(design["feature_policy"], config_sha256=digest(cfg_path), image_hashes=imgs)
        matrix = panel.feature_bank(folder/"features.npz", arm["features_sha256"], ids, prov)
        error = abs(fid_terms(matrix,real)["fid"]-arm["fid"])
        if error > 1e-7:
            raise ValueError("Second-round FID reproduction failed")
        receipts.append(dict(gains=arm["gains"], fid_receipt_sha256=digest(folder/"fid.json"),
                             feature_sha256=arm["features_sha256"], image_hashes_sha256=panel.hash_rows(imgs),
                             exact_fid_absolute_error=error))
    new_scores = [s["fid"] for s in second[1:]]
    result = dict(model=model, prospective=pred["prospective"], protocol=PROTOCOL_SHA, forecast_sha256=digest(path),
                  round2_sha256=digest(origin/"rounds/1.json"), score_receipts=receipts, new_gains=points,
                  new_fid=new_scores, **decisions(pred["incumbent_fid"], new_scores, pred["curves"]))
    panel.freeze(OUT/(model+"_outcome.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("dev","schnell"))
    parser.add_argument("stage", choices=("forecast","evaluate"))
    args = parser.parse_args()
    if args.stage=="forecast":
        print(forecast(args.model))
    else:
        result = evaluate(args.model)
        print(args.model, "oracle", result["oracle_retained_fid"], "uniform", result["uniform_one_query_expected_retained_fid"])
        for name, summary in result["methods"].items():
            print(name, summary)
