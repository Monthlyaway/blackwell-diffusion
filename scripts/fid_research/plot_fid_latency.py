"""Refresh the single-5090 FID–latency figure from completed, matched measurements.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/fid_research/plot_fid_latency.py
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "vendor/deepcompressor")]
from atomic_metadata import atomic_write_text
from paired_fid_sensitivity import feature_data, paired_sensitivity
from plot_final_summary import load_validated_report, METHOD_NAMES
from search_fid_features import digest, fid_terms

RESULTS = ROOT / "results"
MODEL_NAMES = {"sana": "SANA-1.6B", "pixart": "PixArt-Σ", "flux": "FLUX.1-schnell", "flux_dev": "FLUX.1-dev"}
CAMPAIGNS = {"sana": "direct_fid_v1", "pixart": "fid_bias_v2", "flux": "direct_fid_gains_v1", "flux_dev": "direct_fid_gains_v1"}
BASE = [1., 1.]
STYLE = {
    "bf16": ("#485461", "s"), "svd": ("#126887", "o"), "official": ("#7858a6", "D"),
    "local": ("#c46b18", "^"), "gain": ("#ad3c5a", "*"), "bias": ("#ad3c5a", "*"),
    "radius": ("#974830", "h"), "terminal": ("#007c6d", "P"), "stable": ("#007c6d", "X"), "kid": ("#007c6d", "P"),
    "naive": ("#699b7b", "v"), "gptq": ("#5357a1", "P"), "other": ("#935841", "X"),
}


def read(path):
    return json.loads(path.read_text())


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def require(condition, message):
    if not condition:
        raise ValueError(message)


class FeatureMetrics:
    """Content-addressed results avoid repeating 2000-row SVDs on every refresh."""
    def __init__(self, output):
        self.path = output / "feature_metrics.json"
        self.version = {name:digest(ROOT / "scripts" / name) for name in ("paired_fid_sensitivity.py", "search_fid_features.py")}
        saved = read(self.path) if self.path.exists() else {}
        self.values = saved.get("values", {}) if saved.get("version") == self.version else {}

    def fid(self, gen, real):
        key = "/".join(("fid", gen[0], real[0]))
        if key not in self.values:
            self.values[key] = fid_terms(gen[1], real[1])["fid"]
        return self.values[key]

    def contrast(self, a, b, real, groups, seed):
        key = "/".join(("pair", a[0], b[0], real[0], str(groups), str(seed)))
        if key not in self.values:
            res = paired_sensitivity(a[1], b[1], real[1], groups, seed)
            self.values[key] = dict(difference=res["full"]["difference"], approximate_t95=res["approximate_t95"],
                                    groups=groups, seed=seed)
        return self.values[key]

    def save(self):
        atomic_write_text(self.path, json.dumps(dict(version=self.version, values=self.values), indent=2, allow_nan=False) + "\n")


def timing_values(times):
    sec = times.get("seconds") or [p["seconds"] for p in times["samples"]]
    require(len(sec) == 10 and all(math.isfinite(x) and x > 0 for x in sec)
            and statistics.median(sec) == times["median_seconds"], "Invalid ten-call latency measurements")
    return sec


def official_data():
    report_path = RESULTS / "reports/final5000/report.json"
    plans, _ = load_validated_report(report_path)
    rows, sensitivity = [], []
    for model, plan in plans.items():
        for r in plan["records"]:
            method = r["label"]
            style = {"bf16": "bf16", "naive": "naive", "official_native_v2": "official"}.get(method, "other")
            if "gptq" in method:
                style = "gptq"
            elif method.endswith("svd_iter_r32"):
                style = "svd"
            elif "i3_output" in method:
                style = "local"
            label = METHOD_NAMES.get(method, method).replace("Smoothed NVFP4 (logical r0)", "Smoothed rank 0")
            if style == "local":
                label = "I3 output-MSE scales"
            rows.append(dict(protocol="official", model=model, method=method, label=label, style=style,
                             count=r["quality_count"], fid=r["fid"], seconds=r["latency_median_seconds"],
                             min_seconds=r["latency_min_seconds"], max_seconds=r["latency_max_seconds"], calls=r["timed_samples"],
                             steps=r["steps"], resolution=r["resolution"], ids_sha256=r["sample_ids_sha256"],
                             quality_manifest_sha256=read(Path(plan["path"]))["test_manifest_sha256"], parameters_json="",
                             score_source=rel(Path(r["run"]) / "metrics.json"), score_sha256=r["metrics_sha256"],
                             timing_source=rel(r["latency_benchmark"]), timing_sha256=r["latency_benchmark_sha256"],
                             selection_source=rel(plan["path"]), selection_sha256=plan["sha256"]))
        evidence = RESULTS / "reports/historical5000_fid_sensitivity" / (model + "_paired.json")
        if evidence.exists():
            s = read(evidence)
            cand, ctrl = s["method_order"]
            match = {r["method"]:r for r in rows if r["model"] == model}
            if s["count"] != 5000 or not all(math.isclose(s["gpu_historical"][k], match[m]["fid"], abs_tol=1e-7)
                                               for k, m in (("candidate", cand), ("control", ctrl))):
                raise ValueError(f"Stale historical sensitivity at {evidence}")
            sensitivity.append(dict(protocol="official", model=model, candidate=cand, baseline=ctrl,
                                    difference=s["full"]["difference"], approximate_t95=s["approximate_t95"],
                                    groups=s["groups"], source=rel(evidence), source_sha256=digest(evidence)))
    return rows, sensitivity


def measured_configurations(model, root, design, selection, confirm, timing):
    """Yield only matched configuration, confirmation score, native timing and feature file."""
    if model == "sana":
        chosen = selection["chosen"]
        if digest(root / "selection.json") != confirm["selection_sha256"]:
            raise ValueError("SANA selection changed")
        for s in confirm["scores"]:
            g = s["gains"]
            if g not in [BASE, chosen]:
                raise ValueError(f"Unexpected gain {g}")
            is_base = g == BASE
            key = "svd" if is_base else "gain"
            label = "SVD rank 32" if is_base else "FID-fitted gains"
            if is_base and chosen == BASE:
                label += " (selected)"
            d = root / "confirm" / ("a%.6f_f%.6f" % tuple(g))
            yield key, label, key, s, timing["base" if is_base else "chosen"], d
    elif model == "pixart":
        chosen = float(selection["winner"])
        if chosen != confirm["selected"]:
            raise ValueError("PixArt selection changed")
        for value in dict.fromkeys((0., chosen)):
            is_base = value == 0.
            label = "SVD rank 32" if is_base else "FID-fitted FF bias"
            if is_base and chosen == 0.:
                label += " (selected)"
            key = "svd" if is_base else "bias"
            yield key, label, key, confirm["scores"][str(value)], timing["svd" if is_base else "selected"], root / "confirm" / f"bias_{value:+.4f}"
    else:
        if confirm["selection_sha256"] != digest(root / "selection.json") or confirm["chosen"]["gains"] != selection["chosen"]:
            raise ValueError("FLUX selection changed")
        for tag in design["controls"]:
            s = confirm["controls"][tag]
            if s["control"] != tag or s["gains"] != BASE:
                raise ValueError("Unmatched FLUX control")
            key = "svd" if tag == "custom" else "official"
            label = "Custom SVD rank 32" if tag == "custom" else "Official NVFP4"
            if selection["chosen"] == BASE and tag == design["train_base"]:
                label += " (selected)"
            yield key, label, key, s, timing["measurements"][tag]["baseline"], root / tag / "confirm" / ("a%.9f_f%.9f" % tuple(BASE))
        s = confirm["chosen"]
        if selection["chosen"] != BASE:
            tag = design["train_base"]
            if s["control"] != tag:
                raise ValueError("Unmatched FLUX chosen checkpoint")
            yield "gain", "FID-fitted gains", "gain", s, timing["measurements"][tag]["chosen"], root / tag / "confirm" / ("a%.9f_f%.9f" % tuple(s["gains"]))


def confirmation_data(metrics):
    rows, sensitivity, pending, untimed = [], [], [], []
    for model, folder in CAMPAIGNS.items():
        root = RESULTS / model / folder
        score_path, time_path, sel_path = (root / (n + ".json") for n in ("confirmation", "latency", "selection"))
        missing = [rel(p) for p in (score_path, time_path) if not p.exists()]
        if missing:
            pending.append({"model": model, "missing": missing})
            continue
        design, selection, confirm, timing = (read(p) for p in (root/"design.json", sel_path, score_path, time_path))
        if model == "pixart":
            manifest = RESULTS / "fid_protocol/search400.json"
            expected_hash = design["reference_manifests"]["search400"]
            source = read(RESULTS / "pixart/search1024/svd_iter_r32/config.json")
            n, steps, resolution = design["confirm_size"], source["denoising_steps"], source["resolution"]
            if selection["winner"] != 1.:
                untimed.append(dict(model=model, label="Unit-strength FF bias", fid=confirm["scores"]["1.0"]["fid"],
                                    count=n, reason="No dedicated latency for this configuration"))
        elif model == "sana":
            manifest = ROOT / "artifacts/data/search_confirm256.json"
            expected_hash = design["confirmation_sha256"]
            source = read(root / "source.json")
            n, steps, resolution = design["confirm_count"], source["steps"], source["resolution"]
        else:
            manifest = Path(design["confirm"]["path"])
            expected_hash = design["confirm"]["sha256"]
            n, steps, resolution = design["confirm"]["count"], design["steps"], design["resolution"]
        if digest(manifest) != expected_hash or n != (400 if model == "pixart" else 256):
            raise ValueError(f"Unexpected confirmation panel in {root}")
        expected_ids = [r["id"] for r in read(manifest)[:n]]
        ids, real, _ = feature_data(root / "confirm/real.npz")
        if ids.tolist() != expected_ids or len(ids) != n:
            raise ValueError(f"Real features do not match {manifest}")
        reference = digest(root / "confirm/real.npz"), real
        feature_sets = {}
        for method, label, style, score, times, directory in measured_configurations(model, root, design, selection, confirm, timing):
            path = directory / "features.npz"
            generated_ids, features, metadata = feature_data(path)
            if (generated_ids.tolist() != expected_ids or [r["id"] for r in read(directory / "manifest.json")] != expected_ids
                    or ("features_sha256" in score and digest(path) != score["features_sha256"])
                    or ("config_sha256" in metadata and digest(directory / "config.json") != metadata["config_sha256"])):
                raise ValueError(f"Generated features do not match source at {path}")
            gen = digest(path), features
            fit_fid = metrics.fid(gen, reference)
            if not math.isclose(fit_fid, score["fid"], abs_tol=1e-7):
                raise ValueError(f"Recorded FID differs from measured features at {path}")
            sec = timing_values(times)
            if "gains" in times and times["gains"] != score["gains"]:
                raise ValueError("Timing gains differ from scoring gains")
            feature_sets[method] = gen
            rows.append(dict(protocol="confirmation", model=model, method=method, label=label, style=style,
                             count=n, fid=score["fid"], seconds=statistics.median(sec), min_seconds=min(sec), max_seconds=max(sec),
                             calls=len(sec), steps=steps, resolution=resolution,
                             ids_sha256=hashlib.sha256(json.dumps(sorted(expected_ids)).encode()).hexdigest(),
                             quality_manifest_sha256=expected_hash,
                             parameters_json=json.dumps({"bias_strength": float(read(directory/"config.json")["strength"])}
                                                        if model == "pixart" else {"gains": score["gains"]}),
                             score_source=rel(score_path), score_sha256=digest(score_path),
                             timing_source=rel(time_path), timing_sha256=digest(time_path),
                             selection_source=rel(sel_path), selection_sha256=digest(sel_path)))
        baseline = "official" if design.get("train_base") == "official" else "svd"
        for key, f in feature_sets.items():
            if key == baseline:
                continue
            s = metrics.contrast(f, feature_sets[baseline], reference, groups=8, seed=20261206)
            sensitivity.append(dict(protocol="confirmation", model=model, candidate=key, baseline=baseline,
                                    **s, source=rel(score_path), source_sha256=digest(score_path)))
    return rows, sensitivity, pending, untimed


@dataclass
class Arm:
    path: Path
    feature_hash: str
    fid: float
    timing: dict
    parameters: dict
    roles: list
    method: str
    label: str
    style: str


def pixart_terminal(root, design, selection, report, timing):
    roles, physical = design['roles'], design['physical_identity']
    features = report['features']
    require(set(roles) in ({'original','terminal'},{'original','terminal','scalar'}) and
            set(roles.values()) == set(physical) == set(report['fid_by_physical_config']) == set(timing['physical_configurations']) and
            report['n'] == design['count'] == 400 and timing['roles'] == roles and timing['warmup'] == 3 and
            timing['timed'] == 10 and timing['batch_size'] == 1 and '5090' in timing['gpu'] and
            report['design_sha256'] == timing['design_sha256'] == digest(root/'design.json') and
            timing['verification_sha256'] == digest(root/'verification.json'), 'Unmatched PixArt joint verification')
    scalar = RESULTS/'pixart/fid_bias_v2'; terminal = RESULTS/'pixart/terminal_gradient_cpu_scorer'
    require(digest(terminal/'selection.json') == design['terminal_selection_sha256'] and
            read(terminal/'selection.json')['winner_fraction'] == design['terminal_fraction'], 'Terminal selection changed')
    if 'scalar' in roles:
        require(digest(scalar/'selection.json') == design['scalar_selection_sha256'] and
                read(scalar/'selection.json')['winner'] == design['scalar_strength'], 'Scalar selection changed')
    real = features['reference']
    arms = {}
    for key, values in physical.items():
        names = [r for r,k in roles.items() if k == key]
        packed = {'shared_state_fingerprint':design['shared_state_fingerprint'], 'all_28_packed_bf16_biases':values['packed_sha256_by_layer']}
        require(hashlib.sha256(json.dumps(packed, sort_keys=True).encode()).hexdigest() == key and values['roles'] == names,
                'PixArt packed bias identity differs')
        f = report['fid_by_physical_config'][key]['fid']; t = timing['physical_configurations'][key]
        require(all(report['fid400'][r] == f and timing['median_seconds_by_role'][r] == t['median_seconds'] for r in names),
                'PixArt role alias has inconsistent score or latency')
        if 'original' in names:
            method, lbl, style = 'svd', 'SVD32', 'svd'
            extra = [r for r in names if r != 'original']
            if extra:
                lbl += ' = ' + ('both' if len(extra)==2 else ('grad.' if extra[0]=='terminal' else 'scalar'))
        elif 'scalar' in names:
            method, lbl, style = 'bias', ('Scalar = grad.' if 'terminal' in names else 'FID scalar bias'), 'bias'
        else:
            method, lbl, style = 'terminal','FID gradient bias','terminal'
        meta = {'physical_sha256':key}
        if 'terminal' in names: meta['terminal_rms_fraction'] = design['terminal_fraction']
        if 'scalar' in names: meta['bias_strength'] = design['scalar_strength']
        path = Path(features[key]['path'])
        if key in design['archives']:
            require(features[key] == design['archives'][key], 'Archived PixArt cache changed')
        else:
            require(path == root/'generated'/key/'features.npz', 'Unregistered terminal feature location')
        arms[key] = Arm(path,features[key]['sha256'],f,t,meta,names,method,lbl,style)
    refpath = Path(real['path'])
    require(real == design['archives']['reference'] if 'reference' in design['archives'] else refpath == root/'real.npz',
            'Unregistered PixArt reference cache')
    contrasts = [(roles[r],roles['original'],None) for r in ('terminal','scalar') if r in roles]
    return arms, (refpath,real['sha256']), contrasts, design['panel_sha256']


def gain_tag(gains, precision):
    return f'a{gains[0]:.{precision}f}_f{gains[1]:.{precision}f}'


def selector_style(names, model):
    base = 'custom_svd' if model == 'flux' else 'svd'
    selectors = ['query_FID','anchored_KID_U'] if model == 'flux' else ['native','deterministic']
    short = ['FID','KID'] if model == 'flux' else ['native','fixed']
    selected = [i for i, role in enumerate(selectors) if role in names]
    if base in names:
        extra = ' = ' + ('both' if len(selected)==2 else short[selected[0]]) if selected else ''
        return 'svd', 'SVD32'+extra, 'svd'
    if 'official' in names: return 'official','Official NVFP4','official'
    if 'i3' in names: return 'local','I3 output MSE','local'
    if len(selected)==2: return 'shared_gain', 'Both selectors', 'gain'
    if model == 'flux': return ('gain','FID-selected','gain') if selected == [0] else ('kid','KID-selected','kid')
    return ('gain','Native-selected','gain') if selected == [0] else ('stable','Fixed-selected','stable')


def flux_supervisors(root, design, selection, report, timing):
    spec = read(root/'protocol.json'); selected = selection['winners']
    roles = dict(custom_svd=gain_tag(BASE,9),official='official',**{k:gain_tag(p,9) for k,p in selected.items()})
    require(set(selected)=={'query_FID','anchored_KID_U'} and roles == report['roles'] == timing['roles'] and
            set(report['scores'])==set(roles.values()) and report['count'] == spec['verification_count'] == 2000 and
            selection['protocol_sha256'] == design['protocol_sha256'] == digest(root/'protocol.json') and
            design['selection_sha256'] == report['selection_sha256'] == digest(root/'selection.json') and
            timing['design_sha256'] == digest(root/'design.json') and timing['count']==10 and timing['warmup']==3,
            'FLUX verification differs from frozen selectors')
    real_hashes = {r['ref_features_sha256'] for r in report['scores'].values()}
    require(len(real_hashes)==1, 'FLUX configurations reference different features')
    measurements = timing['measurements']; default = roles['custom_svd']
    custom_blocks = list(dict.fromkeys(roles[r] for r in spec['selectors'] if roles[r] != default)) or [default]
    require(set(measurements) == {'official', *custom_blocks}, 'Unexpected FLUX timing blocks')
    arms = {}
    for key,s in report['scores'].items():
        names = [r for r,k in roles.items() if k == key]
        ctrl = 'official' if key == 'official' else 'custom'
        gains = s['gains']; tag = gain_tag(gains,9)
        require(s['count']==2000 and s['control']==ctrl and (key==tag if ctrl=='custom' else gains==BASE), 'Unmatched FLUX score')
        path = root/ctrl/'verification2000'/tag/'features.npz'
        require(read(path.parent/'config.json')['design_sha256']==digest(root/'design.json') and
                read(path.parent/'fid.json') == s, 'Changed verification run')
        block = custom_blocks[0] if key == default else key
        t = measurements[block]['baseline' if key in (default,'official') else 'chosen']
        require(t['gains']==gains and t['warmup']==3 and t['repeats']==10, 'FLUX benchmark gains/count changed')
        arms[key] = Arm(path,s['features_sha256'],s['fid'],t,{'gains':gains,'timing_block':block},names,*selector_style(names,'flux'))
    contrasts = []
    for l,r in [('anchored_KID_U','query_FID'), *((w,c) for w in spec['selectors'] for c in ('custom_svd','official'))]:
        a,b = roles[l], roles[r]
        delta = report['contrasts'][f'{l}_minus_{r}']
        if a == b:
            require(delta.get('identical_configuration') and delta['difference']==0.,'FLUX alias difference differs')
            continue
        require(delta['groups']==10 and delta['seed']==20261207 and delta['count']==2000 and
                math.isclose(delta['full']['difference'],arms[a].fid-arms[b].fid,abs_tol=1e-7), 'FLUX paired contrast changed')
        contrasts.append((a,b,dict(difference=delta['full']['difference'],approximate_t95=delta['approximate_t95'],
                                   groups=delta['groups'],seed=delta['seed'])))
    return arms,(root/'verification2000/real.npz',real_hashes.pop()),contrasts,spec['verification_manifest_sha256']


def sana_supervisors(root, design, selection, report, timing):
    aliases = {k:gain_tag(v['chosen'],6) for k,v in selection['supervisors'].items()}
    roles = dict(svd=gain_tag(BASE,6),i3='i3_output_mse',**aliases)
    require(set(aliases)=={'native','deterministic'} and aliases == report['winner_aliases'] and
            set(roles.values()) == set(report['scores']) == set(timing['measurements']) and
            report['deployment_backend']=='native' and report['count_per_deployed_configuration']==2000 and
            timing['design_sha256']==selection['design_sha256']==report['design_sha256']==digest(root/'design.json') and
            timing['selection_sha256']==report['selection_sha256']==digest(root/'selection.json') and
            timing['samples_per_configuration']==10 and timing['warmup_per_configuration']==3, 'Unmatched SANA supervisor verification')
    arms = {}
    for key,s in report['scores'].items():
        names = [r for r,k in roles.items() if k == key]
        origin = 'i3' if 'i3' in names else 'svd'; tag = gain_tag(s['gains'],6)
        require(s['count']==2000 and (key==tag if origin=='svd' else s['gains']==BASE), 'Unmatched SANA deployed gains')
        path = root/origin/'verification2000/native'/tag/'features.npz'
        receipt = read(path.parent/'deployment.json')
        require(read(path.parent/'fid.json')==s and receipt==dict(gains=s['gains'],count=2000,source=origin,
                design_sha256=selection['design_sha256'],down_backend='native',selection_sha256=report['selection_sha256']),
                'Unexpected SANA deployed backend, checkpoint or gains')
        arms[key] = Arm(path,s['features_sha256'],s['fid'],timing['measurements'][key],{'gains':s['gains'],'down_backend':'native','source':origin,'features_sha256':s['features_sha256']},
                        names,*selector_style(names,'sana'))
    contrasts = [(roles['deterministic'],roles['native'],None)]
    contrasts += [(roles[w],roles[c],None) for w in aliases for c in ('svd','i3')]
    return arms,(root/'svd/reference/verification2000/real.npz',None),contrasts,design['data']['panels']['verification2000']['sha256']


def flux_extended(root, design, selection, report, timing):
    from flux_final5000 import SELECTORS, validate_gate
    shared = RESULTS/'flux/prospective_supervisors_v1'
    verify = RESULTS/'fid_protocol/verification2000.json'
    source = read(shared/'confirmation.json')
    ext = design['extension']; role_gains=selection['roles']; roles=report['roles']
    require(report==timing and ext['verification_count']==2000 and ext['selectors']==SELECTORS and
            ext['verification_ids_sha256']==hashlib.sha256(json.dumps([r['id'] for r in read(verify)],sort_keys=True,ensure_ascii=False).encode()).hexdigest() and
            report['selection_sha256']==digest(root/'selection.json') and
            all(digest(ROOT/k)==sha for k,sha in selection['input_sha256'].items()), 'Changed expanded FLUX holdout')
    validate_gate(report,selection,ext['selectors'])
    raw_times=report['timing']; default=roles['custom_unit']; baseline_timing=next(v['baseline'] for k,v in raw_times.items() if k!='official')
    arms={}; ref_sha=source['scores']['official']['ref_features_sha256']
    labels={'query_FID_round1':'FID round 1','anchored_KID':'KID','radius_adjusted':'Radius-adjusted','query_FID_round2':'FID round 2'}
    for key,terms in report['terms'].items():
        names=[r for r,k in roles.items() if k==key]; win=[r for r in SELECTORS if r in names]
        ctrl='official' if key=='official' else 'custom'; origin=shared if key in source['scores'] else root
        gains=BASE if key in {default,'official'} else role_gains[win[0]]
        folder=origin/ctrl/'verification2000'/gain_tag(gains,9)
        score,cfg=read(folder/'fid.json'),read(folder/'config.json')
        require(cfg['design_sha256']==digest(origin/'design.json') and score['gains']==gains and score['control']==ctrl and
                cfg['gains']==gains and score['count']==2000 and abs(score['fid']-terms['fid'])<1e-7 and score['ref_features_sha256']==ref_sha,
                'Unmatched expanded FLUX measurement')
        if key==default:
            method,style,lbl='svd','svd','SVD32'; selected=baseline_timing
            if win: lbl+=' = '+(labels[win[0]] if len(win)==1 else f'{len(win)} fits')
        elif key=='official':
            method,style,lbl='official','official','Official NVFP4';selected=raw_times[key]['baseline']
        else:
            method=win[0];style='kid' if method=='anchored_KID' else ('radius' if method=='radius_adjusted' else 'gain')
            lbl=labels[method] if len(win)==1 else f'{len(win)} selectors';selected=raw_times[key]['chosen']
        require(selected['gains']==gains and report['median_seconds'][key]==selected['median_seconds'], 'Expanded FLUX timing differs')
        arms[key]=Arm(folder/'features.npz',score['features_sha256'],terms['fid'],selected,{'gains':gains},names,method,lbl,style)
    contrasts=[]
    for k,res in report['paired'].items():
        a,b=(roles[r] for r in k.split(' minus '))
        if a==b:
            require(res.get('identical') and res['delta']==0., 'Identical FLUX roles have a nonzero effect')
            continue
        require(len(res['delete_group_deltas'])==10 and math.isclose(res['delta'],arms[a].fid-arms[b].fid,abs_tol=1e-7),
                'Expanded FLUX paired scores disagree')
        contrasts.append((a,b,dict(difference=res['delta'],approximate_t95=res['approximate_t95'],groups=10,seed=20261207)))
    return arms,(shared/'verification2000/real.npz',ref_sha),contrasts,digest(verify)


def flux_final_panel(root, design, selection, report, timing):
    protocol=read(root/'protocol.json'); end=read(root/'completion.json'); holdout=RESULTS/'flux/extended_supervisor_holdout'
    require(end['status']=='measured' and end['n']==report['n']==protocol['n']==5000 and
            end['confirmation_sha256']==digest(root/'confirmation.json') and end['latency_sha256']==digest(root/'latency.json') and
            end['selection_sha256']==design['selection_sha256']==report['selection_sha256']==timing['selection_sha256']==digest(root/'selection.json') and
            design['protocol_sha256']==selection['protocol_sha256']==digest(root/'protocol.json') and
            selection['holdout_sha256']==digest(holdout/'confirmation.json') and read(holdout/'confirmation.json')['final5000_role']==selection['selected_role'] and
            end['selected_role']==report['selected_role']==selection['selected_role'] and report['gains']==selection['gains'] and
            report['design_sha256']==timing['design_sha256']==digest(root/'design.json'), 'Unmatched final5000 promotion or measurement')
    require(set(report['scores'])==set(timing['measurements'])=={'bf16','official','custom_unit','selected'},'Missing final control')
    display={'bf16':('bf16','BF16','bf16'),'official':('official','Official NVFP4','official'),
             'custom_unit':('svd','Custom SVD32','svd'),'selected':('gain','Frozen winner','gain')}
    arms={}; timeinfo=timing['measurements']
    for role,score in report['scores'].items():
        folder=root/report['arm_directories'][role];cfg=read(folder/'config.json')
        expected_ctrl='custom' if role in ('custom_unit','selected') else role
        require(cfg['design_sha256']==digest(root/'design.json') and cfg['execution_kind']==('bf16' if role=='bf16' else 'native') and
                score==read(folder/'fid.json') and score['count']==5000 and score['ref_features_sha256']==report['reference_sha256'] and
                score['control']==expected_ctrl,'Final FID config or features differ')
        params={'checkpoint':expected_ctrl}
        if role!='bf16':
            g=selection['gains'] if role=='selected' else BASE
            require(cfg['gains']==score['gains']==timeinfo[role]['gains']==g,'Final gains or benchmark changed');params['gains']=g
        if role=='selected':params['selector']=selection['selected_role']
        method,lbl,style=display[role]; arms[role]=Arm(folder/'features.npz',score['features_sha256'],score['fid'],timeinfo[role],params,[role],method,lbl,style)
    contrasts=[]
    for ctrl,delta in report['paired_selected_minus'].items():
        require(delta['groups']==10 and delta['count']==5000 and delta['seed']==20261207 and
                math.isclose(delta['full']['difference'],arms['selected'].fid-arms[ctrl].fid,abs_tol=1e-7), 'Invalid final paired FID')
        contrasts.append(('selected',ctrl,dict(difference=delta['full']['difference'], approximate_t95=delta['approximate_t95'],groups=10,seed=delta['seed'])))
    require({c for _,c,_ in contrasts}==set(protocol['controls']),'Missing final paired control')
    return arms,(root/'final5000/real.npz',report['reference_sha256']),contrasts,protocol['panel_sha256']


def joint_panels(metrics, rows, intervals, pending):
    studies = [('pixart','terminal_gradient_confirm400',pixart_terminal,'verification','search400',20),
               ('flux','prospective_supervisors_v1',flux_supervisors,'confirmation','verification2000',4),
               ('sana','stable_search400',sana_supervisors,'verification','verification2000',20)]
    skipped=[]
    extended=RESULTS/'flux/extended_supervisor_holdout'
    if (extended/'confirmation.json').is_file():
        studies[1]=('flux','extended_supervisor_holdout',flux_extended,'confirmation','verification2000',4)
    else:
        pending.append(dict(model='flux',study='extended_supervisor_holdout',missing=[rel(extended/'confirmation.json')]))
    final=RESULTS/'flux/extended_final5000'; marker=final/'completion.json'
    if not marker.is_file():
        pending.append(dict(model='flux',study='extended_final5000',missing=[rel(marker)]))
    elif read(marker)['status']=='not_advanced':
        outcome=read(marker);sel=read(final/'selection.json')
        require(outcome['n']==0 and outcome['selected_role'] is None and sel['selected_role'] is None and
                outcome['selection_sha256']==digest(final/'selection.json') and
                outcome['holdout_sha256']==sel['holdout_sha256']==digest(extended/'confirmation.json') and
                read(extended/'confirmation.json')['final5000_role'] is None, 'Changed FLUX nonadvance receipt')
        skipped.append(dict(model='flux',study='extended_final5000',status='not_advanced',source=rel(marker),sha256=digest(marker)))
    else:
        studies.append(('flux','extended_final5000',flux_final_panel,'confirmation','final5000',4))
    for model, folder, reader, filename, panel, steps in studies:
        root = RESULTS/model/folder
        quality, timing_path = root/(filename+'.json'), root/'latency.json'
        if reader==flux_extended: timing_path=quality
        missing = [rel(p) for p in (quality,timing_path) if not p.exists()]
        if missing:
            pending.append(dict(model=model,study=folder,missing=missing))
            continue
        design_path = root/'design.json'
        sel_path = design_path if model=='pixart' else root/'selection.json'
        study = {'search400':'confirmation','verification2000':'verification','final5000':'fresh_final5000'}[panel]
        design = read(design_path)
        arms, ref, contrasts, manifest_hash = reader(root,design,read(sel_path),read(quality),read(timing_path))
        manifest = RESULTS/'fid_protocol'/(panel+'.json'); expected = read(manifest); ids = [r['id'] for r in expected]
        require(len(ids)=={'search400':400,'verification2000':2000,'final5000':5000}[panel] and len(set(ids))==len(ids) and
                digest(manifest)==manifest_hash, 'Joint panel manifest differs')
        require(read(manifest.parent/'protocol.json')['panels'][panel] == {'n':len(ids),'sha256':manifest_hash},
                'Panel differs from registered protocol')
        actual_ids, matrix, ref_meta = feature_data(ref[0]); real = digest(ref[0]), matrix
        if model=='sana':
            hashes = hashlib.sha256(json.dumps(ref_meta['image_hashes'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            require(hashes == design['data']['panels'][panel]['ordered_reference_content_sha256'] and
                    design['resolution']==1024 and design['denoising_steps']==steps,'SANA reference bytes or generation settings changed')
        elif model=='flux':
            gpu=(read(RESULTS/'flux/direct_fid_gains_v1/device.json')['gpu'] if reader==flux_extended else
                 design['device'] if reader==flux_final_panel else read(root/'device.json')['gpu'])
            require(design['resolution']==1024 and design['steps']==steps and '5090' in gpu,
                    'FLUX generation settings or hardware differ')
        else:
            require(design['source_sha256']==digest(RESULTS/'pixart/search1024/svd_iter_r32/config.json'),
                    'PixArt source weights/configuration differ')
        require(actual_ids.tolist()==ids and (not ref[1] or ref[1]==real[0]), 'Reference feature rows or hash differ')
        generated = {}; replaced = {a.method for a in arms.values()}
        if model == 'pixart':
            includes_scalar = any('scalar' in a.roles for a in arms.values())
            if includes_scalar:
                replaced.add('bias')
            # A joint measurement has the same native physical baseline and an interleaved timing for all arms.
            rows[:] = [r for r in rows if not (r['protocol']==study and r['model']==model and r['method'] in replaced)]
            intervals[:] = [s for s in intervals if not (s['protocol']==study and s['model']==model and (s['candidate'] in replaced or s['baseline']=='svd'))]
        for key,a in arms.items():
            actual, x, meta = feature_data(a.path)
            gen = digest(a.path), x
            require(gen[0]==a.feature_hash and actual.tolist()==ids and read(a.path.parent/'manifest.json')==expected,
                    f'Generated features differ from manifest or checksum at {a.path}')
            if model=='sana':
                origin = 'i3' if 'i3' in a.roles else 'svd'
                require(meta['source']==digest(root/origin/'source.json') and meta['gains']==a.parameters['gains'],
                        'SANA feature cache has different deployed weights or gains')
            else:
                require(meta['config_sha256']==digest(a.path.parent/'config.json'),'Generated feature/config mismatch')
            require(math.isclose(metrics.fid(gen,real),a.fid,rel_tol=0,abs_tol=1e-7),f'FID differs at {a.path}')
            generated[key] = gen
            sec = timing_values(a.timing)
            rows.append(dict(protocol=study,model=model,method=a.method,label=a.label,style=a.style,count=len(ids),fid=a.fid,
                seconds=statistics.median(sec),min_seconds=min(sec),max_seconds=max(sec),calls=len(sec),steps=steps,resolution=1024,
                ids_sha256=hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),quality_manifest_sha256=manifest_hash,
                **(dict(feature_path=rel(a.path),feature_sha256=a.feature_hash) if len(ids)==5000 else {}),
                parameters_json=json.dumps(dict(a.parameters,roles=a.roles)),score_source=rel(quality),score_sha256=digest(quality),
                timing_source=rel(timing_path),timing_sha256=digest(timing_path),selection_source=rel(sel_path),selection_sha256=digest(sel_path)))
        if model == 'pixart' and not includes_scalar:
            # An older joint registration can omit the scalar arm. Compare its already
            # measured scalar features with the same baseline plotted on this panel.
            for row in rows:
                if (row['protocol'],row['model'],row['method']) != (study,model,'bias'):
                    continue
                strength = json.loads(row['parameters_json'])['bias_strength']
                path = RESULTS/model/'fid_bias_v2/confirm'/f'bias_{strength:+.4f}'/'features.npz'
                actual,x,_ = feature_data(path); gen = digest(path),x
                require(actual.tolist()==ids and math.isclose(metrics.fid(gen,real),row['fid'],abs_tol=1e-7),
                        'Scalar and terminal confirmations use different prompt/reference rows')
                basekey = next(key for key,a in arms.items() if 'original' in a.roles)
                diff = metrics.contrast(gen,generated[basekey],real,groups=8,seed=20261206)
                intervals.append(dict(protocol=study,model=model,candidate='bias',baseline='svd',**diff,
                                      source=rel(quality),source_sha256=digest(quality),scalar_source=row['score_source'],
                                      scalar_source_sha256=row['score_sha256']))
        seen = set()
        for a,b,known in contrasts:
            if a==b or (a,b) in seen: continue
            seen.add((a,b))
            where = known or metrics.contrast(generated[a],generated[b],real,groups=8 if model=='pixart' else 10,
                                               seed=20261206 if model=='pixart' else 20261207)
            require(math.isclose(where['difference'],arms[a].fid-arms[b].fid,abs_tol=1e-7),'Inconsistent cached contrast')
            intervals.append(dict(protocol=study,model=model,candidate=arms[a].method,baseline=arms[b].method,
                                  **where,source=rel(quality),source_sha256=digest(quality)))

    return skipped


def compact_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def last_step_fit(fit):
    plan, sel = read(fit/'design.json'), read(fit/'selection.json')
    require(plan['source_sha256']==digest(RESULTS/'pixart/search1024/svd_iter_r32/config.json') and
            sel['design_sha256']==digest(fit/'design.json') and sel['training_sha256']==digest(fit/'training.json') and
            sel['checkpoint_sha256']==digest(fit/'frozen_bias.pt') and sel['train_count']==len(plan['fit_ids'])==40 and
            sel['rerank_count']==len(plan['rerank_ids'])==40 and not (set(plan['fit_ids']) & set(plan['rerank_ids'])),
            'Changed 40-prompt PixArt fit, rerank or deployed checkpoint')
    ranked = sel['ranked']; i = min(range(len(ranked)),key=lambda k:ranked[k]['fid1000'])
    allow = ranked[i]['fid1000']-ranked[0]['fid1000'] < -1e-6 and sum(v<0 for v in ranked[i]['fold_deltas'])>=3
    require(i == sel['winner'] and allow == sel['run_independent'],'Gate differs from realized rerank')
    return plan, sel


def last_step_panel(metrics, rows, intervals, pending):
    """Read separately the ordinary full trajectories and coupled-prefix intervention."""
    fit = RESULTS/'pixart/last_step_replay_v2'
    completed = []
    for protocol, root, count in [('last_step80', fit/'independent',80),
                                  ('paired_last_step2000', RESULTS/'pixart/paired_last_step_verification2000',2000)]:
        done = root/'completion.json'
        if not done.is_file():
            pending.append(dict(model='pixart',study=protocol,missing=[rel(done)]))
            continue
        plan, sel = last_step_fit(fit)
        end = read(done); selection_hash = digest(fit/'selection.json'); checkpoint = sel['checkpoint_sha256']
        if end['status'] != 'measured':
            require(not sel['run_independent'] and end['selection_sha256']==selection_hash and
                    end['checkpoint_sha256']==checkpoint and end.get('rendered_pairs',end.get('independent_images_rendered'))==0,
                    'Unexpected incomplete or rejected PixArt experiment')
            completed.append(dict(model='pixart',study=protocol,status=end['status'],source=rel(done),sha256=digest(done)))
            continue
        require(sel['run_independent'] and end['fid_sha256']==digest(root/'fid.json') and
                end['latency_sha256']==digest(root/'latency.json'), 'Incomplete PixArt scores or timing')
        scores, timing = read(root/'fid.json'), read(root/'latency.json')
        require(scores['n']==count and '5090' in timing['device'], 'Unexpected PixArt device or count')
        paired = count==2000
        manifest = RESULTS/'fid_protocol'/('verification2000.json' if paired else 'search400.json')
        source_rows = read(manifest); parent_hash = digest(manifest)
        require(read(manifest.parent/'protocol.json')['panels'][manifest.stem] == {'n':len(source_rows),'sha256':parent_hash},
                'Unregistered PixArt reference panel')
        if paired:
            pre = read(root/'preregistration.json'); reg = pre['design']; ex = read(root/'execution.json'); run = digest(root/'execution.json')
            impl = read(root/'implementation.json'); arm_keys = ('original','candidate'); ref_key = 'reference'
            require(not pre['v2_selection_existed'] and ex['preregistration_sha256']==impl['preregistration_sha256']==digest(root/'preregistration.json') and
                    ex['implementation_sha256']==digest(root/'implementation.json') and ex['selection_sha256']==selection_hash and
                    ex['checkpoint_sha256']==checkpoint and reg['fit_design_sha256']==sel['design_sha256'] and
                    reg['parent_state_fingerprint']==plan['state_fingerprint'] and reg['panel_sha256']==parent_hash and
                    (reg['n'],reg['groups'],reg['steps'],reg['resolution'],reg['batch'])==(2000,10,20,1024,1) and
                    end['run']==scores['run']==timing['run']==run and end['rendered_pairs']==count and
                    end['displacement_sha256']==digest(root/'feature_displacement.json') and
                    reg['timing']['warmup']==timing['warmup']==3 and reg['timing']['timed']==timing['timed']==10 and timing['batch']==1,
                    'Paired terminal evaluation differs from its preregistration or completion receipt')
            experiment_rows = source_rows; ids = [r['id'] for r in experiment_rows]
            require(len(ids)==count and compact_hash(ids)==reg['ordered_ids_sha256'] and
                    not set(ids).intersection(plan['fit_ids']+plan['rerank_ids']+plan['independent_ids']),
                    'Held-out paired prefix panel mismatch')
            receipts = []; hashes = {k:[] for k in arm_keys}
            for row in experiment_rows:
                path = root/'pairs'/(row['filename']+'.json'); pair=read(path)
                require(pair['run']==run and pair['id']==row['id'] and pair['seed']==row['seed'] and
                        pair['ordinary_baseline_replayed_exactly'] is True, 'Invalid shared-prefix pair receipt')
                receipts.append(digest(path))
                for k,h in zip(arm_keys,pair['png_sha256'],strict=True): hashes[k].append(h)
            receipt = compact_hash(receipts)
            require(receipt==end['ordered_pair_receipts_sha256']==scores['ordered_pair_receipts_sha256'], 'Pair receipts changed')
            scoring = reg['score_policy']; binding=dict(run=run,ordered_pair_receipts_sha256=receipt)
            paths = {k:root/'features'/(k+'.npz') for k in (*arm_keys,ref_key)}
            observed = {k:scores['full'][k]['fid'] for k in arm_keys}
            by_arm = {k:('last_step' if k=='candidate' else k) for k in arm_keys}
            durations = timing['seconds']; manifest_hash = parent_hash
        else:
            reg = read(root/'design.json'); arm_keys=('original','last_step','all_steps'); ref_key='MJHQ'
            require(end['selection_sha256']==scores['selection_sha256']==reg['selection_sha256']==selection_hash and
                    end['checkpoint_sha256']==scores['checkpoint_sha256']==reg['checkpoint_sha256']==checkpoint and
                    end['independent_images_rendered']==3*count and plan['heldout_manifest_sha256']==reg['dataset_sha256']==parent_hash and
                    reg['arms']==list(arm_keys) and reg['dedicated_timing']=={'warmups':3,'timed':10} and
                    reg['row_ids']==plan['independent_ids'] and set(scores['scores'])==set(arm_keys), 'Ordinary terminal protocol changed')
            by_id = {r['id']:r for r in source_rows}; ids = reg['row_ids']; experiment_rows=[by_id[i] for i in ids]
            require(len(set(ids))==len(ids)==count and not set(ids).intersection(plan['fit_ids']+plan['rerank_ids']),
                    'Held-out full trajectories overlap tuning prompts')
            scoring = reg['scoring']; binding = dict(design_sha256=digest(root/'design.json'))
            paths = {k:root/k/'features.npz' for k in arm_keys}; paths[ref_key]=root/'real80.npz'
            hashes = {k:[digest(root/k/'images'/(r['filename']+'.png')) for r in experiment_rows] for k in arm_keys}
            hashes[ref_key] = [plan['independent_reference_sha256'][r['id']] for r in experiment_rows]
            observed={k:scores['scores'][k]['actual_fid80'] for k in arm_keys}; by_arm={k:k for k in arm_keys}
            durations=timing['samples_seconds']; manifest_hash=compact_hash(experiment_rows)
        require(scoring['mode']=='clean' and scoring['tf32'] is False and scoring['device']=='cuda' and scoring['batch_size']==8,
                'Unexpected PixArt clean feature precision')
        data = {}
        for key,path in paths.items():
            actual,x,meta = feature_data(path); sha = digest(path)
            expected = {**scoring,'source':key}
            if paired or key!=ref_key: expected.update(binding)
            valid_hashes = (compact_hash(meta['image_hashes'])==reg['ordered_reference_sha256']
                            if paired and key==ref_key else meta['image_hashes']==hashes[key])
            require(actual.tolist()==ids and all(meta.get(k)==v for k,v in expected.items()) and valid_hashes and
                    (not paired or sha==scores['feature_sha256'][key]),f'Changed PixArt feature cache {path}')
            data[key]=sha,x
        display={'original':('svd','SVD rank 32','svd'), 'last_step':('last_step','Bias on step 20','terminal'),
                 'all_steps':('all_steps','Bias on all steps','bias')}
        for key,arm in by_arm.items():
            method,label,style=display[arm]; fid=observed[key]
            require(math.isclose(metrics.fid(data[key],data[ref_key]),fid,rel_tol=0,abs_tol=1e-7), 'PixArt recorded FID mismatch')
            sec = timing_values(dict(seconds=durations[arm],median_seconds=timing['median_seconds'][arm]))
            params=dict(step_policy=arm,fit_count=40,rerank_count=40,fit=rel(fit/'design.json'),checkpoint_sha256=checkpoint,
                        applied_update=0 if arm=='original' else sel['winner'],shared_prefix=paired,
                        reference_features_sha256=data[ref_key][0],generated_features_sha256=data[key][0],completion_sha256=digest(done),
                        source_manifest_sha256=parent_hash,score_policy=scoring)
            rows.append(dict(protocol=protocol,model='pixart',method=method,label=label,style=style,count=count,fid=fid,
                seconds=statistics.median(sec),min_seconds=min(sec),max_seconds=max(sec),calls=len(sec),steps=20,resolution=1024,
                ids_sha256=hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),quality_manifest_sha256=manifest_hash,
                parameters_json=json.dumps(params),score_source=rel(root/'fid.json'),score_sha256=end['fid_sha256'],
                timing_source=rel(root/'latency.json'),timing_sha256=end['latency_sha256'],
                selection_source=rel(fit/'selection.json'),selection_sha256=selection_hash))
            if arm=='original': continue
            if paired:
                jack = [v['delta']['fid'] for v in scores['leave_group_out']]; center = scores['full']['delta']['fid']
                se = float(np.std(jack,ddof=0)*math.sqrt(9)); interval=scores['intervals']['fid']
                from scipy.stats import t
                width = t.ppf(.975,9)*se
                require(len(jack)==10 and math.isclose(se,interval['delete_group_se'],rel_tol=0,abs_tol=1e-8) and
                        np.allclose(interval['approximate_t95'],[center-width,center+width],rtol=0,atol=1e-8), 'Invalid paired 2000 interval')
                diff=dict(difference=center,approximate_t95=interval['approximate_t95'],groups=10,group_hash=reg['group_indices_sha256'])
            else:
                diff=metrics.contrast(data[key],data['original'],data[ref_key],groups=8,seed=20261206)
            require(math.isclose(diff['difference'],fid-observed['original'],abs_tol=1e-7), 'PixArt contrast mismatch')
            intervals.append(dict(protocol=protocol,model='pixart',candidate=method,baseline='svd',**diff,
                                  source=rel(root/'fid.json'),source_sha256=end['fid_sha256']))
    return completed


def development_row(model, protocol, arm, n, ids, panel_hash, steps, score_path, timing_path, sel_path):
    sec=timing_values(arm.timing)
    return dict(protocol=protocol,model=model,method=arm.method,label=arm.label,style=arm.style,count=n,fid=arm.fid,
        seconds=statistics.median(sec),min_seconds=min(sec),max_seconds=max(sec),calls=len(sec),steps=steps,resolution=1024,
        ids_sha256=hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),quality_manifest_sha256=panel_hash,
        **(dict(feature_path=rel(arm.path),feature_sha256=arm.feature_hash) if n==5000 else {}),
        parameters_json=json.dumps(dict(arm.parameters,roles=arm.roles,features_sha256=arm.feature_hash)),
        score_source=rel(score_path),score_sha256=digest(score_path),timing_source=rel(timing_path),
        timing_sha256=digest(timing_path),selection_source=rel(sel_path),selection_sha256=digest(sel_path))


def sana_radius2000(metrics, rows, intervals, pending):
    from scipy.stats import t

    root = RESULTS/'sana/radius_supervisor_verification2000_v1'
    score_path = root/'confirmation.json'
    if not score_path.is_file():
        pending.append(dict(model='sana',study=root.name,missing=[rel(score_path)]))
        return
    stable = root.parent/'stable_search400'
    selection = root.parent/'radius_supervisor_v1/selection.json'
    plan, result = read(root/'protocol.json'), read(score_path)
    route = read(root/'inputs_at_execution.json')
    protocol_hash = digest(root/'protocol.json')
    physical = plan['configurations']
    winners = read(selection)['winners']
    roles = dict(svd=gain_tag(BASE,6),i3='i3_output_mse',**{k:gain_tag(v,6) for k,v in winners.items()})
    require(result['complete'] and result['roles']==roles==plan['roles'] and
            set(winners)=={'query_FID','anchored_KID_U','radius_corrected_FID'} and
            set(physical)==set(roles.values())==set(result['scores'])==set(result['deployed_latency'])==set(result['evidence'])==set(route['arms']) and
            result['protocol_sha256']==route['protocol_sha256']==protocol_hash and
            plan['parent_design_sha256']==digest(stable/'design.json') and plan['selection_sha256']==digest(selection) and
            result['inputs_at_execution_sha256']==digest(root/'inputs_at_execution.json') and
            result['embedding_receipt_sha256']==route['embeddings_sha256']==digest(root/'embeddings.json') and
            result['stable_selection_sha256']==route['stable_selection_sha256'] and
            (result['count'],result['groups'],result['seed'],plan['steps'],plan['resolution'],plan['batch_size'])==(2000,10,20261207,20,1024,1),
            'Changed SANA verification design, roles or execution receipts')
    if route['stable_selection_sha256']:
        require(route['stable_selection_sha256']==digest(stable/'selection.json'), 'Changed reused SANA selection')
    manifest = RESULTS/'fid_protocol/verification2000.json'
    panel, timing_panel = read(manifest), RESULTS/'fid_protocol/search400.json'
    ids = [r['id'] for r in panel]
    timing_rows = [(r['id'],r['seed']) for r in read(timing_panel)[3:13]]
    panel_hash = digest(manifest)
    refpath = stable/'svd/reference/verification2000/real.npz' if route['real_sha256'] else root/'reference/real.npz'
    ref_ids, reference, meta = feature_data(refpath)
    real = digest(refpath), reference
    def contents_hash(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    require(len(ids)==2000 and ref_ids.tolist()==ids and contents_hash(panel)==plan['verification_rows_sha256'] and
            panel_hash==plan['verification_sha256'] and read(manifest.parent/'protocol.json')['panels']['verification2000']==dict(n=2000,sha256=panel_hash) and
            digest(timing_panel)==plan['timing_manifest_sha256'] and refpath==ROOT/result['reference'] and
            result['reference_sha256']==real[0] and (not route['real_sha256'] or real[0]==route['real_sha256']) and
            contents_hash(meta['image_hashes'])==plan['reference_ordered_sha256'] and meta['source']=='real MJHQ' and
            all(meta.get(k)==v for k,v in plan['feature_policy'].items()), 'Changed SANA reference features or prompt order')
    group_labels = np.empty(2000, dtype=int)
    group_labels[np.random.default_rng(result['seed']).permutation(2000)] = np.repeat(np.arange(10),200)
    group_hash = contents_hash(group_labels.tolist())
    arms, deleted, measured = {}, {}, []
    for key,config in physical.items():
        source, gains = config['source'], config['gains']
        evidence, routing = result['evidence'][key], route['arms'][key]
        reused = routing['stable_full']
        origin = (stable if reused else root)/source
        tag = gain_tag(gains,6)
        directory = origin/'verification2000/native'/tag
        path = directory/'features.npz'
        deploy = read(directory/'deployment.json')
        native = read(origin/'source.json')
        scored = read(directory/'fid.json')
        terms = result['scores'][key]
        require(key==(tag if source=='svd' else roles['i3']) and (source=='svd' or source=='i3' and gains==BASE) and
                evidence['source']==source and evidence['gains']==gains and evidence['reuse']==('stable' if reused else 'local') and
                path==ROOT/evidence['features'] and evidence['deployment_sha256']==digest(directory/'deployment.json') and
                deploy==dict(gains=gains,count=2000,source=source,down_backend='native',design_sha256=plan['parent_design_sha256'] if reused else protocol_hash,
                             selection_sha256=route['stable_selection_sha256'] if reused else plan['selection_sha256']) and
                evidence['source_sha256']==digest(origin/'source.json') and native['config_sha256']==plan['source_configurations'][source]['config_sha256'] and
                native['state_fingerprint']==plan['source_configurations'][source]['state_fingerprint'] and
                read(directory/'gains.json')==scored['gains']==gains and read(directory/'manifest.json')==panel and scored['count']==len(ids) and
                (not reused or routing['stable_score_sha256']==digest(directory/'fid.json')), 'Unmatched SANA2000 physical arm')
        gen_ids, features, generator = feature_data(path)
        generated = digest(path), features
        require(evidence['features_sha256']==scored['features_sha256']==generated[0] and gen_ids.tolist()==ids and
                generator['source']==evidence['source_sha256'] and generator['gains']==gains and
                all(generator.get(k)==v for k,v in plan['feature_policy'].items()) and
                abs(metrics.fid(generated,real)-terms['fid'])<1e-7 and all(abs(scored[k]-v)<1e-7 for k,v in terms.items()),
                'SANA2000 FID disagrees with the scored feature bank')
        moments_path = root/'moments'/(key+'.json')
        moments = read(moments_path)
        deleted[key] = np.asarray(moments['delete_group_fid'])
        require(evidence['moments_sha256']==digest(moments_path) and moments['features_sha256']==generated[0] and
                moments['protocol_sha256']==protocol_hash and moments['reference_sha256']==real[0] and moments['groups_sha256']==group_hash and
                deleted[key].shape==(10,) and np.isfinite(deleted[key]).all(), 'Changed SANA paired delete-group FIDs')
        timing = result['deployed_latency'][key]
        tp = stable/'latency.json' if routing['stable_timing'] else root/'timings'/(source+'.json')
        timing_record = read(tp)
        samples = timing_record['measurements'][key if routing['stable_timing'] else tag]
        require(tp==ROOT/timing['source'] and digest(tp)==timing['source_sha256'] and
                (timing_record['selection_sha256']==route['stable_selection_sha256'] if routing['stable_timing'] else timing_record['protocol_sha256']==protocol_hash) and
                timing['samples']==samples['samples'] and timing['median_seconds']==samples['median_seconds'] and
                [(r['id'],r['seed']) for r in timing['samples']]==timing_rows, 'Changed SANA native latency source or rows')
        names = [name for name,arm_key in roles.items() if arm_key==key]
        labels = {'svd':'SVD32','i3':'I3 output MSE','query_FID':'FID','anchored_KID_U':'KID','radius_corrected_FID':'Radius'}
        style = {'svd':'svd','i3':'local','query_FID':'gain','anchored_KID_U':'kid','radius_corrected_FID':'radius'}[names[0]]
        label = '/'.join(labels[r] for r in names) + ('' if source=='i3' or 'svd' in names else ' pick')
        arm = Arm(path,generated[0],terms['fid'],timing,dict(gains=gains,source=source),names,style,label,style)
        arms[key] = arm
        measured.append(development_row('sana','sana_radius2000',arm,len(ids),ids,panel_hash,20,score_path,tp,selection))
    pairs = [('anchored_KID_U','query_FID'),('radius_corrected_FID','query_FID'),('svd','i3'),
             *((k,c) for k in winners for c in ('svd','i3'))]
    require(set(result['contrasts'])=={l+'_minus_'+r for l,r in pairs} and
            result['primary']==result['contrasts']['anchored_KID_U_minus_query_FID'], 'Changed SANA primary contrast')
    seen, sensitivity = set(), []
    for left,right in pairs:
        a,b = roles[left],roles[right]
        value = result['contrasts'][left+'_minus_'+right]
        delta, values = arms[a].fid-arms[b].fid, deleted[a]-deleted[b]
        se = np.sqrt(.9*np.square(values-values.mean()).sum())
        ci = delta + np.array([-1.,1.])*t.ppf(.975,9)*se
        require((value['left'],value['right'],value['identical_configuration'])==(a,b,a==b) and
                abs(value['difference']-delta)<1e-7 and abs(value['delete_group_se']-se)<1e-7 and
                np.allclose(values,value['delete_group_delta'],rtol=0,atol=1e-7) and np.allclose(ci,value['approximate_t95'],rtol=0,atol=1e-7),
                'Changed SANA paired contrast labels, difference or interval')
        if a!=b and (a,b) not in seen:
            seen.add((a,b))
            sensitivity.append(dict(protocol='sana_radius2000',model='sana',candidate=arms[a].method,baseline=arms[b].method,
                candidate_roles=arms[a].roles,baseline_roles=arms[b].roles,difference=delta,approximate_t95=ci.tolist(),groups=10,
                seed=result['seed'],source=rel(score_path),source_sha256=digest(score_path)))
    rows.extend(measured)
    intervals.extend(sensitivity)


def sana_confirmation256(metrics, rows, intervals, pending):
    root = RESULTS / 'sana/radius_supervisor_v1'
    original = RESULTS / 'sana/direct_fid_v1'
    selection = root / 'selection.json'
    score_path = root / 'confirmation.json'
    complete = score_path.is_file()
    if not complete:
        pending.append(dict(model='sana', study=root.name, missing=[rel(score_path)]))
        score_path = root / 'existing_confirmation.json'
        if not score_path.is_file():
            return
    spec, result = read(selection), read(score_path)
    manifest = ROOT / 'artifacts/data/search_confirm256.json'
    cohort = read(manifest)
    ids = [r['id'] for r in cohort]
    roles = {'baseline': gain_tag(BASE, 6), **{k:gain_tag(p, 6) for k,p in spec['winners'].items()}}
    missing = {gain_tag(p, 6) for p in result['missing']}
    measured = set(result['scores'])
    require(result['complete'] is complete and result['selection_sha256'] == digest(selection)
            and result['original_latency_sha256'] == digest(original/'latency.json')
            and result['original_confirmation_sha256'] == digest(original/'confirmation.json')
            and roles == result['roles'] and set(roles) == {'baseline','query_FID','anchored_KID_U','radius_corrected_FID'}
            and measured == set(roles.values()) - missing == set(result['synchronized_latency'])
            and missing <= set(roles.values()) and complete == (not missing)
            and result['count'] == len(set(ids)) == len(ids) == 256
            and digest(manifest) == spec['source_proofs'][rel(manifest)]
            and result['rows_sha256'] == hashlib.sha256(json.dumps(cohort, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            'Unmatched SANA selector confirmation')
    ref = original/'confirm/real.npz'
    source = read(original/'source.json')
    policy = source['feature_policy']
    rid, real, ref_meta = feature_data(ref)
    reference = digest(ref), real
    require(rid.tolist() == ids and reference[0] == result['real_features_sha256']
            and all(ref_meta.get(k)==v for k,v in dict(policy,source='real MJHQ').items())
            and source['steps'] == 20 and source['resolution'] == 1024, 'SANA confirmation references differ')
    old_points = {gain_tag(s['gains'],6):s for s in read(original/'confirmation.json')['scores']}
    require(old_points.keys() <= measured and spec['winners']['query_FID'] == read(original/'selection.json')['chosen'],
            'SANA original FID selection differs')
    names = {'baseline':'SVD32','query_FID':'FID','radius_corrected_FID':'radius','anchored_KID_U':'KID'}
    methods = {'baseline':'svd','query_FID':'gain','radius_corrected_FID':'radius','anchored_KID_U':'kid'}
    physical, rendered, features = {}, [], {}
    for key, score in result['scores'].items():
        group = [r for r in names if roles[r] == key]
        origin = original if key in old_points else root
        folder = origin/'confirm'/key
        path = folder/'features.npz'
        local = read(folder/'fid.json')
        gains = score['gains']
        if key in old_points:
            tp = original/'latency.json'
            t = read(tp)['base' if key == roles['baseline'] else 'chosen']
            require(old_points[key] == local, 'SANA original scores changed')
        else:
            tp = root/'timings'/(key+'.json')
            item = read(tp)
            require(item['selection_sha256'] == digest(selection) and item['gains'] == gains, 'SANA timing gains changed')
            t = item['measurements']['chosen']
        aid, matrix, meta = feature_data(path)
        features[key] = digest(path), matrix
        fields = dict(policy, source=digest(original/'source.json'), gains=gains)
        require(gain_tag(gains,6)==key and score['source']==rel(origin)
                and digest(origin/'source.json')==fields['source'] and read(folder/'gains.json')==local['gains']==gains
                and t==result['synchronized_latency'][key] and read(folder/'manifest.json')==cohort and aid.tolist()==ids
                and local['count']==len(ids) and features[key][0]==local['features_sha256']==score['features_sha256']
                and all(meta.get(k)==v for k,v in fields.items())
                and all(abs(v-score['fid'])<1e-7 for v in (metrics.fid(features[key],reference), local['fid'])),
                'SANA confirmation configuration, source or FID differs')
        method = methods[group[0]]
        label = '/'.join(names[r] for r in group)
        if 'baseline' not in group:
            label += ' pick'
        arm = Arm(path,features[key][0],local['fid'],t,dict(gains=gains),group,method,label,method)
        physical[key] = arm
        rendered.append(development_row('sana','confirmation',arm,len(ids),ids,digest(manifest),20,score_path,tp,selection))
    rows[:] = [r for r in rows if (r['model'],r['protocol']) != ('sana','confirmation')] + rendered
    intervals[:] = [r for r in intervals if (r['model'],r['protocol']) != ('sana','confirmation')]
    expected = {key+'_minus_'+roles['baseline'] for key in measured}
    expected.update(key+'_minus_'+roles['query_FID'] for role,key in roles.items() if role!='baseline' and key in measured)
    require(expected == set(result['paired_contrasts']), 'Missing SANA paired selector contrasts')
    for pair, value in result['paired_contrasts'].items():
        left, right = pair.split('_minus_')
        if left == right:
            require(value == dict(difference=0., identical_configuration=True), 'Invalid SANA shared-arm contrast')
            continue
        diff = metrics.contrast(features[left],features[right],reference,groups=8,seed=20261206)
        require(value['count']==256 and value['groups']==diff['groups'] and value['seed']==diff['seed']
                and abs(value['full']['difference']-diff['difference'])<1e-7
                and np.allclose(value['approximate_t95'],diff['approximate_t95'],rtol=0,atol=1e-7),
                'SANA paired interval differs from aligned features')
        intervals.append(dict(protocol='confirmation',model='sana',candidate=physical[left].method,baseline=physical[right].method,
                              **diff,source=rel(score_path),source_sha256=digest(score_path)))


def flux_confirmation256(metrics, rows, intervals, pending):
    root=RESULTS/'flux/supervisor_comparison256'; score_path=root/'confirmation.json'
    if not score_path.is_file():
        pending.append(dict(model='flux',study=root.name,missing=[rel(score_path)]));return
    origin=RESULTS/'flux/direct_fid_gains_v1'; lock=RESULTS/'flux/extended_supervisor_holdout/selection.json'
    design,report,selection=read(root/'design.json'),read(score_path),read(lock)
    search_design=read(origin/'design.json'); base=read(origin/'confirmation.json'); orig_timing=origin/'latency.json'
    old_t=read(orig_timing)['measurements']; gains=selection['roles']; realized=report['roles']
    require(report['design_sha256']==digest(root/'design.json') and design['extension']['selection_sha256']==report['selection_sha256']==digest(lock) and
            all(search_design[k]==v for k,v in design.items() if k!='extension') and base['selection_sha256']==digest(origin/'selection.json') and
            set(realized)=={'custom_unit','official',*gains} and set(gains)=={'query_FID_round1','anchored_KID','radius_adjusted','query_FID_round2'} and report['n']==256,
            'Unmatched FLUX selector confirmation')
    panel=Path(design['confirm']['path']); manifest=read(panel)[:256]; ids=[r['id'] for r in manifest]; policy=design['feature_policy']
    require(len(set(ids))==256 and digest(panel)==design['confirm']['sha256'] and design['confirm']['count']==256 and
            design['steps']==4 and design['resolution']==1024 and '5090' in read(origin/'device.json')['gpu'], 'Changed native FID256 panel')
    ref=origin/'confirm/real.npz'; rid,real,rmeta=feature_data(ref);real=(digest(ref),real)
    require(rid.tolist()==ids and real[0]==report['reference_sha256'] and all(rmeta.get(k)==v for k,v in policy.items()), 'FLUX FID256 reference mismatch')
    old_scores={(s['control'],tuple(s['gains'])):s for s in [*base['controls'].values(),base['chosen']]}
    role_keys={k:('official' if k=='official' else 'custom',tuple(gains.get(k,BASE))) for k in realized}
    names={'query_FID_round1':'FID round 1','query_FID_round2':'FID round 2','anchored_KID':'KID','radius_adjusted':'Radius-adjusted'}
    physical={}; rendered=[]
    for key in dict.fromkeys(role_keys.values()):
        ctrl,point=key; group=[r for r,k in role_keys.items() if k==key]; win=[r for r in gains if r in group]
        copy=key in old_scores; folder=(origin if copy else root)/ctrl/'confirm'/gain_tag(point,9); source=read(folder/'fid.json'); value=realized[group[0]]['fid']
        require((not copy or (source==old_scores[key] and source['ref_features_sha256']==real[0])) and source['count']==256 and
                source['control']==ctrl and tuple(source['gains'])==point and read(folder/'manifest.json')==manifest and
                read(folder/'config.json')['design_sha256']==digest((origin if copy else root)/'design.json'), 'Changed FLUX FID256 physical source')
        feature=folder/'features.npz'; aid,x,meta=feature_data(feature); sha=digest(feature)
        require(aid.tolist()==ids and all(meta.get(k)==v for k,v in policy.items()) and meta['config_sha256']==digest(folder/'config.json') and
                source['features_sha256']==sha and math.isclose(metrics.fid((sha,x),real),value,abs_tol=1e-7),'Invalid FLUX FID256 native features')
        if copy:
            tp=orig_timing;t=old_t[ctrl]['baseline' if list(point)==BASE else 'chosen']
        else:
            tp=root/'timings'/(gain_tag(point,9)+'.json');t=read(tp)['chosen']
        require(tuple(t['gains'])==point and t['warmup']==3 and t['repeats']==10 and all(realized[r]['feature_sha256']==sha and
                tuple(realized[r]['gains'])==point and realized[r]['control']==ctrl and math.isclose(realized[r]['fid'],value,abs_tol=1e-7) and
                realized[r]['median_seconds']==t['median_seconds'] for r in group),'FID256 timing or alias mismatch')
        if ctrl=='official': method,style,title='official','official','Official NVFP4'
        elif list(point)==BASE: method,style,title='svd','svd','SVD32'+('' if not win else ' = '+(names[win[0]] if len(win)==1 else f'{len(win)} fits'))
        else:
            method=win[0];style={'radius_adjusted':'radius','anchored_KID':'kid'}.get(method,'gain');title=names[method] if len(win)==1 else f'{len(win)} selectors'
        arm=Arm(feature,sha,value,t,{'gains':list(point),'checkpoint':ctrl,'source_directory':rel(folder)},group,method,title,style)
        physical[key]=arm;rendered.append(development_row('flux','confirmation',arm,256,ids,digest(panel),4,score_path,tp,lock))
    # The four-role campaign repeats the previous baseline, official model, and two-round choice using the exact same cached images.
    rows[:]=[r for r in rows if (r['protocol'],r['model'])!=('confirmation','flux')]+rendered
    intervals[:]=[a for a in intervals if (a['protocol'],a['model'])!=('confirmation','flux')]
    seen=set()
    for name,v in report['paired'].items():
        l,r=(role_keys[k] for k in name.split(' minus ')); a,b=physical[l],physical[r]
        require(math.isclose(v['delta'],a.fid-b.fid,abs_tol=1e-7),'Unmatched FID256 paired contrast')
        if l==r:
            require(v.get('identical') and v['delta']==0.,'Nonzero physical alias');continue
        if (l,r) in seen:continue
        seen.add((l,r));intervals.append(dict(protocol='confirmation',model='flux',candidate=a.method,baseline=b.method,difference=v['delta'],
            approximate_t95=v['t95'],groups=v['groups'],seed=v['seed'],source=rel(score_path),source_sha256=digest(score_path)))


def up_development320(metrics, rows, intervals, pending, rejected):
    parent=RESULTS/'pixart'; previous=parent/'last_step_replay_v2/independent/design.json'; allrows=RESULTS/'fid_protocol/search400.json'
    for supervisor, dirname in [('fid','terminal_up_confirm'),('kid','terminal_up_kid_confirm')]:
        root=parent/dirname; fit=parent/f'terminal_up_{supervisor}_v1'; marker=root/'completion.json'
        if not marker.is_file():
            pending.append(dict(model='pixart',study=dirname,missing=[rel(marker)]));continue
        selection=fit/'selection.json'; selected=read(selection); end=read(marker); pre=root/'preregistration.json'; spec=read(pre)['design']
        require(end['preregistration_sha256']==digest(pre) and end['selection_sha256']==digest(selection) and
                end['checkpoint_sha256']==selected['checkpoint_sha256']==digest(fit/'frozen_up.safetensors') and
                end['fit_design_sha256']==selected['design_sha256']==spec['fit_design_sha256']==digest(fit/'design.json') and
                not read(pre)['selection_existed'],'Unmatched terminal-up fit or gate')
        if end['status']=='not_advanced':
            require(not selected['run_independent'] and end['rendered_triples']==0,'Unmatched up rejection')
            rejected.append(dict(model='pixart',study=dirname,status=end['status'],source=rel(marker),sha256=digest(marker)));continue
        sp,tp=root/'fid.json',root/'latency.json'; q,t=read(sp),read(tp);run=read(root/'execution.json')
        require(end['status']=='measured' and selected['run_independent'] and end['rendered_triples']==q['n']==320 and
                q['developmental_search400_reuse'] and end['fid_sha256']==digest(sp) and end['latency_sha256']==digest(tp) and
                end['run']==q['run']==t['run']==digest(root/'execution.json') and all(run[k]==end[k] for k in ('preregistration_sha256','selection_sha256','checkpoint_sha256','fit_design_sha256')) and
                spec['native_parent_sha256']==digest(parent/'search1024/svd_iter_r32/config.json') and spec['excluded_independent80_sha256']==digest(previous) and
                spec['source_search400_sha256']==digest(allrows) and spec['manifest_sha256']==digest(root/'manifest.json') and
                spec['steps']==20 and spec['resolution']==1024 and t['warmup']==3 and t['timed']==10 and t['batch']==1 and '5090' in t['device'], 'Unmatched measured terminal-up experiment')
        cohort=read(root/'manifest.json'); ids=[r['id'] for r in cohort]; removed=set(read(previous)['row_ids'])
        require(cohort==[r for r in read(allrows) if r['id'] not in removed] and len(set(ids))==320 and len(removed)==80,'Changed up-320 subset')
        roles=('original','paired_last_step','ordinary_last_step');receipts=[];hashes={k:[] for k in roles}
        for r in cohort:
            path=root/'rows'/(r['filename']+'.json');item=read(path)
            require(item['run']==end['run'] and item['id']==r['id'] and item['seed']==r['seed'] and item['original_replay_bit_exact'], 'Invalid native up replay')
            receipts.append(digest(path))
            for k,h in zip(roles,item['png_sha256'],strict=True):hashes[k].append(h)
        receipt=compact_hash(receipts);require(receipt==q['ordered_receipts_sha256'],'Changed up triple receipts')
        feature={}; policy=spec['scoring']
        for k in ('reference',*roles):
            path=root/'features'/(k+'.npz');rid,x,meta=feature_data(path);sha=digest(path)
            matched=(compact_hash(meta['image_hashes'])==spec['ordered_reference_sha256'] if k=='reference' else meta['image_hashes']==hashes[k])
            require(rid.tolist()==ids and sha==q['feature_sha256'][k] and meta['run']==end['run'] and meta['source']==k and matched and
                    meta['ordered_receipts_sha256']==receipt and all(meta.get(name)==v for name,v in policy.items()),'Invalid terminal-up features')
            feature[k]=sha,x
        protocol='up320_'+supervisor
        for k in roles:
            deployed='original' if k=='original' else 'ordinary_last_step'; samples=t['samples'][deployed]
            require([(v['id'],v['seed']) for v in samples]==[(r['id'],r['seed']) for r in cohort[3:13]],'Unmatched deployed timing prompts')
            value=q['scores'][k]['fid']; require(math.isclose(metrics.fid(feature[k],feature['reference']),value,abs_tol=1e-7),'FID320 differs')
            method,lbl,style={'original':('svd','SVD32 control','svd'),'paired_last_step':('paired_up','Up · paired prefix','terminal'),
                'ordinary_last_step':('ordinary_up','Up · ordinary run','gain')}[k]
            arm=Arm(root/'features'/(k+'.npz'),feature[k][0],value,dict(samples=samples,median_seconds=t['median_seconds'][deployed]),
                {'supervisor':supervisor,'shared_prefix':k=='paired_last_step','deployed_timing':deployed,'control_source':rel(root),
                 'parent_is_development_set':True,'checkpoint_sha256':end['checkpoint_sha256']},[k],method,lbl,style)
            rows.append(development_row('pixart',protocol,arm,320,ids,spec['manifest_sha256'],20,sp,tp,selection))
            if k!='original':
                d=q['contrasts'][k+'_minus_original'];require(q['groups']==8 and len(d['delete_group_delta'])==8 and
                    math.isclose(d['delta_fid'],value-q['scores']['original']['fid'],abs_tol=1e-7),'Invalid FID320 contrast')
                intervals.append(dict(protocol=protocol,model='pixart',candidate=method,baseline='svd',difference=d['delta_fid'],groups=8,
                    approximate_t95=d['approximate_t95'],source=rel(sp),source_sha256=digest(sp),group_hash=spec['deletion_labels_sha256']))


# (protocol, confirmation, fitted state, plot label)
PIXART800 = (
    ('up800', 'fullpanel_up_confirm800_v1', 'fullpanel_up_fid400_v1', 'FID400 up projection'),
    ('scale800', 'terminal_scale_confirm800_v1', 'terminal_scale_fid100_v1', 'FID100 microscales'),
    ('shrunk800', 'shrunk_up_confirm800_v1', 'fullpanel_shrunk_fid400_v1', 'Shrinkage FID400 up projection'),
    ('validated800', 'validated_fid_step_confirm800_v1', 'validated_fid_step_v1', 'Validation-selected FID step'),
)


def pixart_confirmation800(metrics, rows, intervals, pending, rejected):
    from scipy.stats import t
    from pixart_last_step_paired2000 import groups
    shared = []
    parent = RESULTS/'pixart'
    parent_reg = parent/PIXART800[0][1]/'preregistration.json'
    config_path = parent/'search1024/svd_iter_r32/config.json'
    for protocol, folder, fit_name, title in PIXART800:
        root, fit = parent/folder, parent/fit_name
        done = root/'completion.json'
        if not done.is_file():
            pending.append(dict(model='pixart', study=folder, missing=[rel(done)]))
            continue
        spec_path, selection = root/'preregistration.json', fit/'selection.json'
        spec, sel, end = read(spec_path)['design'], read(selection), read(done)
        scale = protocol=='scale800'
        state = 'scales' if scale else 'up'
        fit_info = read(fit/'design.json')['design']
        fraction_grid = fit_info['budgets' if scale else 'fractions']
        if protocol=='validated800':
            from pixart_validated_step import winner as validated_winner
            verified, _ = validated_winner()
            require(verified==sel, 'Validation-selected checkpoint changed')
            trials = sel['validation']
            winner_field = 'winner_index'
        else:
            train = read(fit/'fit_selection.json')
            require(all(sel[k]==v for k,v in train.items()) and (protocol=='shrunk800' or
                    sel['fit_selection_sha256']==digest(fit/'fit_selection.json')), 'Changed FID800 fit record')
            trials = sel['training']
            winner_field = 'fit_winner_index'
        winner = min(range(len(trials)),key=lambda i: trials[i]['fid'])
        advance = sel['rerank_fid'] < sel['rerank_baseline_fid'] - 1e-6
        require(sel['design_sha256']==spec['fit_design_sha256']==digest(fit/'design.json')
                and end['preregistration_sha256']==digest(spec_path) and end['selection_sha256']==digest(selection)
                and sel['checkpoint_sha256']==end['checkpoint_sha256']==digest(fit/f'frozen_{state}.safetensors')
                and [r['fraction'] for r in trials]==fraction_grid
                and sel[winner_field]==winner and sel['fraction']==fraction_grid[winner]
                and np.isfinite([r['fid'] for r in trials]+[sel['rerank_fid'],sel['rerank_baseline_fid']]).all()
                and sel['run_independent']==advance, f'Unmatched FID800 selection at {fit}')
        if not advance:
            require(end['status']=='not_advanced' and end['rendered_triples']==0, 'Invalid FID800 non-advancement')
            rejected.append(dict(model='pixart',study=folder,status=end['status'],source=rel(done),sha256=digest(done)))
            continue
        sp, tp = root/'fid.json', root/'latency.json'
        q, timing, run, config = read(sp), read(tp), read(root/'execution.json'), read(config_path)
        run_hash = digest(root/'execution.json')
        base_spec = read(parent_reg)['design']
        cohort = read(root/'manifest.json')
        ids = [r['id'] for r in cohort]
        labels = groups(cohort)
        require(end['status']=='measured' and end['rendered_triples']==q['n']==spec['rows']==len(set(ids))==len(ids)==800
                and end['fid_sha256']==digest(sp) and end['latency_sha256']==digest(tp)
                and end['run']==q['run']==timing['run']==run_hash
                and all(end[k]==run[k] for k in ('checkpoint_sha256','selection_sha256','preregistration_sha256'))
                and run[f'packed_{state}_sha256']==digest(root/f'deployed_{state}.safetensors')
                and run['gpu']==timing['device'] and '5090' in run['gpu']
                and (timing['warmup'],timing['timed'],timing['batch'])==(3,10,1)
                and spec['manifest_sha256']==base_spec['manifest_sha256']==digest(root/'manifest.json')
                and spec['native_config_sha256']==digest(config_path) and spec['native_state_fingerprint']==config['state_fingerprint']
                and (config['execution_kind'],config['resolution'],config['denoising_steps'])==('native',1024,20)
                and compact_hash(labels.tolist())==spec['deletion_groups_sha256']==base_spec['deletion_groups_sha256']
                and spec['scoring']==base_spec['scoring'] and spec['reference_ordered_sha256']==base_spec['reference_ordered_sha256']
                and (protocol=='up800' or (protocol=='validated800' and all(spec[k]==base_spec[k] for k in
                    ('verification_pool_sha256','reference_ordered_sha256','model_files','scoring','code'))) or
                    spec.get('parent_preregistration_sha256' if scale else 'source_preregistration_sha256')==digest(parent_reg)),
                f'Unmatched FID800 endpoint at {root}')
        eq_path = root/'deployment_equivalence.json'
        eq = read(eq_path)
        require(end['deployment_equivalence_sha256']==digest(eq_path) and eq['run']==run_hash and eq['checked']==ids[:8]
                and 'RGB' in eq['exact'], 'Missing ordinary endpoint equivalence')
        arms = ['original','paired_last_step','ordinary_last_step']
        if scale:
            peer_fit = parent/PIXART800[0][2]
            peer_sel = read(peer_fit/'selection.json')
            require(run['peer_selection_sha256']==digest(peer_fit/'selection.json')
                    and run['peer_checkpoint_sha256']==peer_sel['checkpoint_sha256']==digest(peer_fit/'frozen_up.safetensors')
                    and end['peer_arm']==peer_sel['run_independent'], 'Changed scale-versus-up peer identity')
            if end['peer_arm']:
                arms.append('paired_up')
            require(run['arms']==arms,'Scale study arms differ')
        require(set(q['scores'])==set(arms) and set(q['feature_sha256'])==set(arms)|{'reference'}, 'Incomplete FID800 scores')
        receipts, hashes = [], {k:[] for k in arms}
        for r in cohort:
            path = root/'rows'/(r['filename']+'.json')
            item = read(path)
            require(item['run']==run_hash and item['id']==r['id'] and item['seed']==r['seed'] and item['original_replay_bit_exact']
                    and (not scale or item['arms']==arms), 'Wrong FID800 row realization')
            receipts.append(digest(path))
            for k,h in zip(arms,item['png_sha256'],strict=True):
                hashes[k].append(h)
        receipt = compact_hash(receipts)
        require(receipt==q['ordered_receipts_sha256'], 'Changed ordered FID800 row receipts')
        mat = {}
        for k in ['reference',*arms]:
            path = root/'features'/(k+'.npz')
            aid,x,meta = feature_data(path)
            sha = digest(path)
            expected = dict(spec['scoring'],run=run_hash,source=k,ordered_receipts_sha256=receipt)
            valid_images = (compact_hash(meta['image_hashes'])==spec['reference_ordered_sha256']
                            if k=='reference' else meta['image_hashes']==hashes[k])
            require(aid.tolist()==ids and sha==q['feature_sha256'][k] and valid_images
                    and all(meta.get(name)==v for name,v in expected.items()), 'Changed FID800 feature identity')
            mat[k] = sha,x
        values, deleted = {}, {}
        for k in arms:
            values[k] = metrics.fid(mat[k],mat['reference'])
            require(abs(values[k]-q['scores'][k]['fid'])<1e-7,'FID800 differs from full feature matrix')
            cache_key = '/'.join(('balanced-delete',mat[k][0],mat['reference'][0],spec['deletion_groups_sha256']))
            if cache_key not in metrics.values:
                metrics.values[cache_key] = [fid_terms(mat[k][1][labels!=g],mat['reference'][1][labels!=g])['fid'] for g in range(10)]
            deleted[k] = np.array(metrics.values[cache_key])
        # Only ordinary generation supplies both the quality sample and its corresponding deployed latency.
        for k, method, text in [('original','svd','SVD32 control'),('ordinary_last_step','deployed','Step-20 update')]:
            if protocol=='shrunk800' and k=='ordinary_last_step':
                text = '400-real fit'
            samples = timing['samples'][k]
            require([(s['id'],s['seed']) for s in samples]==[(r['id'],r['seed']) for r in cohort[3:13]], 'Changed FID800 timed rows')
            arm = Arm(root/'features'/(k+'.npz'),mat[k][0],values[k],dict(samples=samples,median_seconds=timing['median_seconds'][k]),
                      dict(trajectory='ordinary',control_source=rel(root),checkpoint_sha256=sel['checkpoint_sha256'],
                           update=(None if k=='original' else state)),[k],method,text,'svd' if k=='original' else 'gain')
            rows.append(development_row('pixart',protocol,arm,800,ids,spec['manifest_sha256'],20,sp,tp,selection))
        pairs = {k:(k,'original') for k in arms[1:]}
        if 'paired_up' in arms:
            pairs['scale_minus_up_on_shared_prefix'] = 'paired_last_step','paired_up'
        require(set(q['contrasts'])==set(pairs), 'Missing FID800 contrasts')
        for key,(a,b) in pairs.items():
            contrast = q['contrasts'][key]
            delta = values[a]-values[b]
            deltas = deleted[a]-deleted[b]
            se = np.sqrt(.9*np.square(deltas-deltas.mean()).sum())
            ci = delta+np.array([-1,1])*t.ppf(.975,9)*se
            require(abs(contrast['full']['delta']['fid']-delta)<1e-7 and
                    np.allclose([e['delta']['fid'] for e in contrast['leave_group_out']],deltas,rtol=0,atol=1e-7)
                    and np.allclose(contrast['intervals']['fid']['approximate_t95'],ci,rtol=0,atol=1e-7), 'Changed FID800 paired interval')
            info = dict(model='pixart',protocol=protocol,difference=delta,groups=10,group_hash=spec['deletion_groups_sha256'],
                        approximate_t95=ci.tolist(),source=rel(sp),source_sha256=digest(sp))
            if a=='ordinary_last_step':
                intervals.append(dict(**info,candidate='deployed',baseline='svd'))
            else:
                shared.append(dict(**info,study=title,comparison=key,trajectory='shared native prefix',
                                   candidate=a,baseline=b,fid=values[a],control_fid=values[b],count=800,
                                   candidate_features_sha256=mat[a][0],control_features_sha256=mat[b][0]))
    return shared


def pixart_reference800(metrics, rows, intervals, pending, rejected):
    from pixart_last_step_paired2000 import groups
    from pixart_reference_confirm import FIT, OUT, PRIOR, winner
    from scipy.stats import t

    marker = OUT/'completion.json'
    if not marker.exists():
        pending.append(dict(model='pixart', study=OUT.name, missing=[rel(marker)]))
        return
    end = read(marker)
    selection, _ = winner()
    sp, tp = OUT/'fid.json', OUT/'latency.json'
    sel_path = FIT/'selection.json'
    pre = OUT/'preregistration.json'
    spec = read(pre)['design']
    require(end['preregistration_sha256']==digest(pre) and end['selection_sha256']==digest(sel_path) and
            end['checkpoint_sha256']==selection['checkpoint_sha256'] and
            end['implementation_sha256']==digest(OUT/'implementation.json') and
            spec['prior_protocol_sha256']==digest(PRIOR/'preregistration.json'), 'Changed fixed-real evaluation')
    if not selection['run_independent']:
        require(end['status']=='not_advanced' and end['rendered']==0, 'Inconsistent fixed-real validation gate')
        rejected.append(dict(model='pixart', study=OUT.name, status=end['status'], source=rel(marker), sha256=digest(marker)))
        return

    q, timing, run = read(sp), read(tp), read(OUT/'execution.json')
    controls = {r['method']:r for r in rows if (r['model'],r['protocol'])==('pixart','shrunk800')}
    require(set(controls)=={'svd','deployed'}, 'Missing original measured PixArt shrinkage arms')
    cohort = read(OUT/'manifest.json')
    ids = [r['id'] for r in cohort]
    labels = groups(cohort)
    run_hash = digest(OUT/'execution.json')
    required = ('preregistration_sha256','selection_sha256','implementation_sha256','checkpoint_sha256')
    require(end['status']=='measured' and end['rendered']==q['n']==len(set(ids))==len(ids)==800 and
            end['run']==q['run']==timing['run']==run_hash and all(end[k]==run[k] for k in required) and
            run['prior_completion_sha256']==digest(PRIOR/'completion.json') and
            run['gpu']==timing['device'] and '5090' in run['gpu'] and (timing['batch'],timing['warmup'],timing['timed'])==(1,3,10) and
            end['fid_sha256']==digest(sp) and end['latency_sha256']==digest(tp) and
            spec['manifest_sha256']==digest(OUT/'manifest.json')==digest(PRIOR/'manifest.json') and
            spec['deletion_groups_sha256']==compact_hash(labels.tolist()), 'Unmatched fixed-real FID800 sources')
    mat = {}
    for role, feature_name in [('original','original'), ('prior_shrink','ordinary_last_step'), ('reference','reference')]:
        path = PRIOR/'features'/(feature_name+'.npz')
        rid, feats, _ = feature_data(path)
        sha = digest(path)
        require(sha==q['controls_sha256'][feature_name]==run['controls_sha256'][feature_name] and rid.tolist()==ids,
                'Reused FID800 control feature bank changed')
        mat[role] = sha,feats
    receipts, image_hashes = [], []
    for i,r in enumerate(cohort):
        path = OUT/'rows'/(r['filename']+'.json')
        item = read(path)
        require(item['run']==run_hash and item['id']==r['id'] and item['seed']==r['seed'] and
                item['same_trajectory_replay_checked'] is (i<2), 'Changed fixed-real candidate receipt')
        receipts.append(digest(path))
        image_hashes.append(item['png_sha256'])
    feature_file = OUT/'features/ordinary_last_step.npz'
    rid, feats, provenance = feature_data(feature_file)
    feature_hash = digest(feature_file)
    require(rid.tolist()==ids and feature_hash==q['candidate_sha256'] and
            provenance['ordered_receipts_sha256']==q['ordered_receipts_sha256']==compact_hash(receipts) and
            provenance['source']=='ordinary_last_step' and provenance['run']==run_hash and provenance['image_hashes']==image_hashes and
            all(provenance.get(k)==v for k,v in spec['scoring'].items()), 'Changed fixed-real feature bank')
    mat['ordinary_last_step'] = feature_hash, feats
    value = metrics.fid(mat['ordinary_last_step'],mat['reference'])
    require(abs(value-q['scores']['ordinary_last_step']['fid']) < 1e-7, 'Fixed-real FID800 changed')
    for role in ('ordinary_last_step','original'):
        samples = timing['samples'][role]
        require([(s['id'],s['seed']) for s in samples]==[(r['id'],r['seed']) for r in cohort[3:13]], 'Changed timing prompts')
        timing_values(dict(samples=samples, median_seconds=timing['median_seconds'][role]))
    ratio = timing['median_seconds']['ordinary_last_step']/timing['median_seconds']['original']
    arm = Arm(feature_file,feature_hash,value,dict(samples=timing['samples']['ordinary_last_step'],
              median_seconds=timing['median_seconds']['ordinary_last_step']),dict(trajectory='ordinary',real_training_n=2500,
              checkpoint_sha256=selection['checkpoint_sha256'],control_source=rel(PRIOR),paired_svd_seconds=timing['median_seconds']['original']),
              ['ordinary_last_step'],'large_real','2,500-real fit','terminal')
    rows.append(development_row('pixart','shrunk800',arm,800,ids,spec['manifest_sha256'],20,sp,tp,sel_path))
    for role, baseline in [('original','svd'),('prior_shrink','deployed')]:
        ctrl = controls[baseline]
        require(ctrl['quality_manifest_sha256']==spec['manifest_sha256'] and
                json.loads(ctrl['parameters_json'])['features_sha256']==mat[role][0] and
                abs(ctrl['fid']-q['scores'][role]['fid']) < 1e-7, 'Shared figure control has different FID or sample')
        contrast = q['contrasts'][role]
        delta = value-ctrl['fid']
        omitted = np.array([d['delta']['fid'] for d in contrast['leave_group_out']])
        require(len(omitted)==10 and np.isfinite(omitted).all(), 'Missing fixed-real delete groups')
        width = t.ppf(.975,9)*np.sqrt(.9*np.square(omitted-omitted.mean()).sum())
        ci = contrast['intervals']['fid']['approximate_t95']
        require(abs(contrast['full']['delta']['fid']-delta)<1e-7 and abs(end['ordinary_deltas'][role]-delta)<1e-7
                and np.allclose(ci,[delta-width,delta+width],rtol=0,atol=1e-7), 'Changed fixed-real paired interval')
        intervals.append(dict(model='pixart',protocol='shrunk800',candidate=arm.method,baseline=baseline,
                              difference=delta, approximate_t95=ci,groups=10,group_hash=spec['deletion_groups_sha256'],
                              source=rel(sp),source_sha256=digest(sp)))
    require(abs(ratio-end['candidate_over_svd32_latency'])<1e-10 and end['eligible_for_larger_final']==(
            all(value<r['fid'] for r in controls.values()) and ratio<=1.05), 'Changed fixed-real final promotion')


def merge_sana_display(rows, sensitivity):
    """Show common native SANA measurements once when both studies used the same draws and timings."""
    parent = [r for r in rows if (r['model'],r['protocol'])==('sana','verification')]
    radius = [r for r in rows if (r['model'],r['protocol'])==('sana','sana_radius2000')]
    if not parent or not radius:
        return rows,sensitivity

    def config(r):
        p = json.loads(r['parameters_json'])
        return p['source'], tuple(p['gains'])

    by_config = {config(r):r for r in radius}
    shared = [(r,by_config[config(r)]) for r in parent if config(r) in by_config]
    if not shared:
        return rows,sensitivity
    for a,b in shared:
        if (json.loads(a['parameters_json'])['features_sha256']!=json.loads(b['parameters_json'])['features_sha256']
                or any(a[k]!=b[k] for k in ('quality_manifest_sha256','timing_sha256','fid','seconds','min_seconds','max_seconds'))):
            return rows,sensitivity

    shown = {config(r):dict(r,protocol='verification') for r in radius}
    for r in parent:
        key = config(r)
        if key not in shown:
            shown[key] = dict(r,method='stable_'+r['method'])
            continue
        names = json.loads(r['parameters_json'])['roles']
        overlap = '/'.join(v for k,v in [('native','native'),('deterministic','fixed')] if k in names)
        if overlap:
            shown[key]['label'] = shown[key]['label'].removesuffix(' pick')+' + '+overlap
    studies = {('sana','verification'),('sana','sana_radius2000')}
    other_rows = [r for r in rows if (r['model'],r['protocol']) not in studies]
    other_deltas = [r for r in sensitivity if (r['model'],r['protocol']) not in studies]
    mapped = {(r['protocol'],r['method']):shown[config(r)]['method'] for r in [*radius,*parent]}
    seen = set()
    for protocol in ('sana_radius2000','verification'):
        for d in sensitivity:
            if (d['model'],d['protocol'])!=('sana',protocol):
                continue
            pair = (mapped[protocol,d['candidate']],mapped[protocol,d['baseline']])
            if pair not in seen:
                seen.add(pair)
                other_deltas.append(dict(d,protocol='verification',candidate=pair[0],baseline=pair[1]))
    return other_rows+list(shown.values()),other_deltas


def render(rows, sensitivity, output, timing_only=()):
    from plot_sana_scope400 import PANEL as sana_scope400, TITLE as sana_scope_title
    from plot_sana_public_heads import TITLES as sana_head_titles
    from plot_sana_head_final import PANEL as sana_head5000, TITLE as sana_head_final_title
    from plot_sana_cfg_image import PANEL as sana_cfg400, TITLE as sana_cfg_title
    from plot_sana_official_int4 import PANEL as sana_int4_400, TITLE as sana_int4_title
    from plot_sana_fused_final import TITLES as sana_fused_titles, PUBLIC as sana_stock_final, REBUILT as sana_rebuilt_final
    from plot_sana_exact_bias import PANEL as sana_exact400, TITLE as sana_exact_title
    from plot_sana_public import PANEL as sana_public400, TITLE as sana_public_title
    from plot_sana_joint400 import PANEL as sana_joint400, TITLE as sana_joint_title
    from plot_sana_null_value import PANEL as sana_null400, TITLE as sana_null_title
    from plot_flux_dev_physical import TRIALS as dev_physical_titles
    import plot_flux_vae_contrast as vae
    import plot_sana_ff_up as ff_up
    from plot_flux_policy_native2000 import PANEL as rb_panel, TITLE as rb_title
    from plot_flux_context2000 import PANEL as flux_context2000, TITLE as flux_context_title
    from plot_flux_lite_public import PANEL as lite_panel, TITLE as lite_title
    from plot_flux_context_final5000 import PANEL as flux_context_final, TITLE as flux_context_final_title
    from plot_flux_terminal400 import PANEL as flux_terminal400, TITLE as flux_terminal_title
    from plot_flux_terminal_final5000 import PANEL as flux_terminal5000, TITLE as flux_final_title
    from plot_sana_masked_kv import TITLES as sana_kv_titles
    from plot_sana_depth import TITLES as sana_depth_titles
    from plot_pixart_joint400 import PANEL as joint_panel, TITLE as joint_title
    from plot_pixart_fid_kid import PANELS as fid_kid_panels
    from plot_pixart_gated400 import TITLES as gated_titles, TIED_PANEL, LOCAL_PANEL
    from plot_pixart_oof400 import PANEL as oof_panel, TITLE as oof_title
    from plot_pixart_masked_kv import PANEL as kv_panel, TITLE as kv_title
    from plot_pixart_kv_final import PANEL as kv_final_panel, TITLE as kv_final_title
    from plot_pixart_trajectory import PANEL as trajectory_panel, TITLE as trajectory_title
    from plot_pixart_trajectory_final import PANEL as trajectory_final_panel, TITLE as trajectory_final_title
    from plot_pixart_physical_final import PANEL as physical_final_panel, TITLE as physical_final_title
    from plot_flux_dev_pooled_final import PANEL as dev_pool_final, TITLE as dev_pool_final_title
    from plot_pooled_fid import TITLES as pooled_titles, PIXART as pooled_pixart
    from plot_flux_dev_bf16_256 import shared_rows as shared_dev_bf16
    from plot_pixart_line import TITLES as line_titles
    from plot_pixart_secant import PANEL as secant_panel, TITLE as secant_title
    from plot_pixart_local_secant import PANEL as local_secant_panel, TITLE as local_secant_title
    from plot_pixart_coordinate_results import TITLES as coordinate_titles
    from plot_pixart_reference_choice import PANEL as ref_panel, TITLE as ref_title
    from plot_pixart_poll import PANEL as poll_panel, TITLE as poll_title
    import plot_pixart_recode as recode
    import plot_flux_dev_dyadic as dyadic

    rows,sensitivity = merge_sana_display(rows,sensitivity)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#aeb6bd", "text.color": "#192b39",
                         "axes.labelcolor": "#273b4b", "xtick.color": "#465562", "ytick.color": "#465562"})
    sections = []
    for protocol in ("official", "confirmation", "sana_large_real256", "last_step80", "up320_fid", "up320_kid", "paired_last_step2000", "verification", "sana_radius2000", *sana_kv_titles, *sana_depth_titles, sana_scope400, sana_joint400, sana_public400, sana_exact400, *sana_head_titles, ff_up.PANEL, sana_cfg400, sana_int4_400, *sana_fused_titles, sana_head5000, sana_null400, flux_terminal400, flux_terminal5000, flux_context2000, rb_panel, vae.PANEL, flux_context_final, lite_panel, *dev_physical_titles, "fresh_final5000", "pixart_scope_baselines400", *gated_titles, oof_panel, kv_panel, trajectory_panel, secant_panel, local_secant_panel, poll_panel, kv_final_panel, trajectory_final_panel, physical_final_panel, *line_titles, *pooled_titles, ref_panel, *coordinate_titles, joint_panel, dev_pool_final, "unified_native5000"):
        group = []
        for model in MODEL_NAMES:
            points = [r for r in rows if r["model"] == model and r["protocol"] == protocol]
            points = shared_dev_bf16(rows, model, protocol, points)
            if points:
                require(len({(r['count'],r['quality_manifest_sha256'],r['steps'],r['resolution']) for r in points})==1,
                        'Figure panel mixes different prompts or generation protocols')
                group.append((model, points))
        if group:
            sections.append((protocol, group))
    deployed = [('pixart',[r for r in rows if r['model']=='pixart' and r['protocol']==protocol])
                for protocol,_,_,_ in PIXART800]
    if any(points for _,points in deployed):
        sections.append(('deployed800',[(model,points) for model,points in deployed if points]))
    comparison = [('pixart',[r for r in rows if r['model']=='pixart' and r['protocol']==p])
                  for p in fid_kid_panels.values()]
    if any(points for _,points in comparison):
        require(all(points for _,points in comparison) and
                len({(r['count'],r['quality_manifest_sha256'],r['steps'],r['resolution'])
                     for _,points in comparison for r in points})==1, 'Unmatched FID/KID comparison')
        sections.append(('fid_kid400',comparison))
    import plot_pixart_lattice as lattice
    import plot_sana_midpoint as midpoint
    import plot_sana_terminal_blend as blend
    import plot_sana_midpoint_final as midpoint_final
    import plot_sana_blend_final as blend_final
    import plot_sana_mjhq_channel_final as channel_final
    import plot_sana_physical_head_final as physical_head_final
    retimed_finals = (midpoint_final.PANEL, blend_final.PANEL, channel_final.PANEL, physical_head_final.PANEL)
    for model,protocol in [('pixart',recode.PANEL),('flux_dev',dyadic.PANEL),('pixart',lattice.PANEL),('sana',midpoint.PANEL),('sana',blend.PANEL),
                           *[('sana',p) for p in retimed_finals]]:
        points=[r for r in rows if (r['model'],r['protocol'])==(model,protocol)]
        if points:
            require(len({(r['count'],r['quality_manifest_sha256'],r['timing_sha256']) for r in points})==1,
                    'Deployment panel mixes prompts or clocks')
            sections.append((protocol,[(model,points)]))
    def panel_height(section):
        return {joint_panel:3.76,flux_terminal400:3.28,flux_terminal5000:3.28,'sana_large_real256':3.28,'pixart_scope_baselines400':3.48}.get(section,2.85)
    section_height = .45
    height = 1.10 + sum(section_height + panel_height(section) * math.ceil(len(g)/2) for section,g in sections) + .45
    fig = plt.figure(figsize=(13.25, height), facecolor="white")
    def at(y):
        return 1 - y/height

    fig.text(.055, at(.24), "FID and single-image latency on RTX 5090", va="top", size=22, weight="bold")
    fig.text(.055, at(.70), "1024 × 1024 synthesis  ·  batch size 1  ·  cached text embeddings  ·  lower FID and latency are better",
             va="top", size=11, color="#485967")
    y = 1.06
    for section, panels in sections:
        row_height = panel_height(section)
        heading = {ff_up.PANEL:ff_up.TITLE,vae.PANEL:vae.TITLE,rb_panel:rb_title,lite_panel:lite_title,flux_context_final:flux_context_final_title,flux_context2000:flux_context_title,"official":"Official MJHQ evaluation", "confirmation":"Held-out MJHQ confirmation",
                   recode.PANEL:recode.TITLE, dyadic.PANEL:dyadic.TITLE, lattice.PANEL:lattice.TITLE, midpoint.PANEL:midpoint.TITLE, blend.PANEL:blend.TITLE, midpoint_final.PANEL:midpoint_final.TITLE, blend_final.PANEL:blend_final.TITLE, channel_final.PANEL:channel_final.TITLE, physical_head_final.PANEL:physical_head_final.TITLE,
                   "sana_large_real256":"SANA · 2,500-reference FID selection · four configurations timed together",
                   "last_step80":"PixArt final-step bias · ordinary full trajectories",
                   "up320_fid":"PixArt step-20 up projection · FID-selected · reused development cohort",
                   "up320_kid":"PixArt step-20 up projection · KID-selected · reused development cohort",
                   "paired_last_step2000":"PixArt final-step bias · shared native prefix",
                   "verification":"Matched deployment after supervisor selection",
                   "sana_radius2000":"SANA · frozen FID, KID and radius-adjusted selections",
                   "fresh_final5000":"Fresh final MJHQ evaluation after FID2000 selection",
                   "unified_native5000":"Native incumbents · common final MJHQ5000",
                   "deployed800":"PixArt-Σ · ordinary deployments on 800 held-out prompts",
                   "pixart_scope_baselines400":"PixArt-Σ · BF16, custom SVD32 and FID/KID fits · common deployment benchmark",
                   **sana_kv_titles, **sana_depth_titles, **sana_fused_titles, **sana_head_titles, sana_cfg400:sana_cfg_title, sana_int4_400:sana_int4_title, sana_head5000:sana_head_final_title, sana_scope400:sana_scope_title, sana_joint400:sana_joint_title, sana_public400:sana_public_title, sana_exact400:sana_exact_title, sana_null400:sana_null_title, flux_terminal400:flux_terminal_title, flux_terminal5000:flux_final_title, **dev_physical_titles, **gated_titles, oof_panel:oof_title, kv_panel:kv_title, kv_final_panel:kv_final_title, trajectory_panel:trajectory_title, trajectory_final_panel:trajectory_final_title, physical_final_panel:physical_final_title, **line_titles, **pooled_titles, ref_panel:ref_title, **coordinate_titles, joint_panel:joint_title, dev_pool_final:dev_pool_final_title, secant_panel:secant_title, local_secant_panel:local_secant_title, poll_panel:poll_title,
                   "fid_kid400":"PixArt-Σ · FID and KID training with 2,500 real references · fresh 400-prompt comparison"}[section]
        fig.text(.055, at(y), heading, size=13, weight="bold", va="top")
        fig.add_artist(plt.Line2D([.055, .975], [at(y+.29)]*2, transform=fig.transFigure, color="#b7c1c6", linewidth=.8))
        y += section_height
        for j, (model, points) in enumerate(panels):
            left = .065 + .477*(j % 2)
            solo = j == len(panels)-1 and len(panels)%2
            if solo:
                left = .165
            top = y + row_height*(j // 2)
            protocol = points[0]['protocol']
            panel_title = next((title for p,_,_,title in PIXART800 if p==protocol),MODEL_NAMES[model])
            if section=='fid_kid400':
                panel_title = 'Shared prefix · primary comparison' if protocol==fid_kid_panels['paired'] else 'Ordinary deployment'
            if protocol=='pixart_scope_baselines400':
                panel_title = 'Ordinary deployment · matched projection-scope controls'
            fig.text(left, at(top), panel_title, size=13, weight="bold", va="top")
            subtitle = f"{points[0]['steps']} denoising steps  ·  {points[0]['count']:,} images per method"
            if protocol==sana_cfg400:
                subtitle += "  ·  matched MJHQ references and a shared four-arm clock"
            if protocol==ff_up.PANEL:
                subtitle += '  ·  two resident native modules during timing  ·  peak VRAM unmeasured'
            if protocol==vae.PANEL:
                subtitle += '  ·  held-out MJHQ prompts  ·  stock and selected decoder timed within each precision'
            if protocol==rb_panel:
                subtitle += "  ·  four custom arms timed together; official checkpoint timed separately"
            if protocol in (midpoint.PANEL,blend.PANEL):
                subtitle += "  ·  constant CFG 4.5  ·  shared four-arm clock"
            if protocol in (recode.PANEL,lattice.PANEL,midpoint.PANEL,blend.PANEL):
                subtitle += '  ·  vertical bars show 95% prompt-deletion intervals'
            if protocol in retimed_finals:
                subtitle += '  ·  stock images reused  ·  fresh paired timing  ·  vertical bars show 95% prompt-deletion intervals'
            if protocol==sana_head5000:
                subtitle += "  ·  common MJHQ references  ·  vertical bars show 95% group-deletion intervals"
            if protocol==sana_int4_400:
                subtitle += "  ·  matched MJHQ references and a shared two-arm clock"
            if protocol=="sana_large_real256":
                subtitle += "  ·  three FID controls reused from the 256-image confirmation"
            if protocol==TIED_PANEL:
                subtitle += "  ·  distinct native scale checkpoints timed together"
            if protocol==LOCAL_PANEL:
                subtitle += "  ·  constrained and SVD32 timed together; FID/KID fits retain their original timing block"
            if protocol==fid_kid_panels['paired']:
                subtitle += "  ·  ordinary deployment timing"
            if protocol=='pixart_scope_baselines400':
                subtitle += "  ·  custom SVD32 with BF16 text K/V quantizes 224 of 280 target projections"
            fig.text(left, at(top+.28), subtitle,
                     size=9.2, color="#536674", va="top")
            bbox = [left, at(top+2.12), .347 if solo else .214, 1.53/height]
            ax = fig.add_axes(bbox)
            ax.grid(axis="both", which="major", color="#e3e8eb", linewidth=.7)
            ax.set_axisbelow(True)
            for r in points:
                x, f = r["seconds"], r["fid"]
                color, marker = STYLE[r["style"]]
                yerr=[[f-r["fid_t95_lo"]],[r["fid_t95_hi"]-f]] if protocol in (sana_head5000,recode.PANEL,lattice.PANEL,midpoint.PANEL,blend.PANEL,*retimed_finals) else None
                ax.errorbar(x, f, yerr=yerr, xerr=[[x-r["min_seconds"]], [r["max_seconds"]-x]],
                            fmt=marker, ms=11 if marker=="*" else 7.5, color=color, mfc=color,
                            mec="white", mew=.8, capsize=3.4, elinewidth=1.5, zorder=4)
            ax.margins(x=.12, y=.20)
            ax.set_xlabel("Latency (s / image)", fontsize=9, labelpad=3)
            ax.set_ylabel("FID", fontsize=9.5, labelpad=2)
            ax.tick_params(labelsize=8, length=3)
            ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            for axis in (ax.xaxis,ax.yaxis):
                axis.set_major_formatter(ScalarFormatter(useOffset=False))
            table_left, end = (left+.383, left+.66) if solo else (left+.230, left+.432)
            fig.text(table_left, at(top+.58), "Configuration", size=8.5, color="#637380", va="top")
            fig.text(end-.05, at(top+.58), "FID", size=8.5, color="#637380", va="top", ha="right")
            fig.text(end, at(top+.58), "s / image", size=8.5, color="#637380", va="top", ha="right")
            for i, r in enumerate(sorted(points, key=lambda v: v["fid"])):
                baseline_y = at(top+.91+i*.285)
                color, marker = STYLE[r["style"]]
                fig.add_artist(plt.Line2D([table_left+.0035], [baseline_y], transform=fig.transFigure, linestyle="None",
                                          marker=marker, markersize=7, color=color))
                fig.text(table_left+.013, baseline_y, r["label"], size=8.4, va="center")
                digits = 4 if protocol in (ff_up.PANEL,midpoint.PANEL,blend.PANEL,*retimed_finals) else 3
                fig.text(end-.05, baseline_y, f"{r['fid']:.{digits}f}", size=8.4, ha="right", va="center")
                fig.text(end, baseline_y, f"{r['seconds']:.{digits}f}", size=8.4, ha="right", va="center")
            differences = [s for s in sensitivity if (s["protocol"],s["model"]) == (protocol,model)]
            extended256 = model=='flux' and protocol=='confirmation' and any('supervisor_comparison256' in r['score_source'] for r in points)
            select = (differences[0] if differences and (extended256 or section=="deployed800" or protocol in ("verification","sana_radius2000","last_step80","up320_fid","up320_kid","paired_last_step2000","fresh_final5000")) else
                      next((s for s in differences if s["candidate"] in ("terminal","gain","bias") or "i3_output" in s["candidate"]), None))
            if extended256:
                select = next((s for s in differences if s["candidate"] == "radius_adjusted"
                               and s["baseline"] == "query_FID_round1"), select)
            displayed = [select] if select else []
            if protocol in (ff_up.PANEL,vae.PANEL,rb_panel,recode.PANEL,dyadic.PANEL,lattice.PANEL,midpoint.PANEL,blend.PANEL,*retimed_finals):
                displayed = [s for s in differences if s['primary']]
            if (model,protocol)==('flux_dev','confirmation') and not displayed:
                displayed = [s for s in differences if (s['candidate'],s['baseline'])==('official','bf16')]
            if protocol in (sana_scope400,sana_joint400,sana_null400,sana_public400,sana_exact400,sana_cfg400,sana_int4_400,sana_head5000,*sana_fused_titles,*sana_head_titles) or protocol in sana_depth_titles or protocol in sana_kv_titles or protocol in gated_titles or protocol in (oof_panel, kv_panel, trajectory_panel, secant_panel, local_secant_panel, poll_panel, kv_final_panel, trajectory_final_panel, physical_final_panel, *line_titles, *pooled_titles, ref_panel, *coordinate_titles, dev_pool_final):
                displayed = [s for s in differences if s['primary']]
            if protocol==joint_panel:
                displayed = [s for s in differences if s['contrast']=='full_minus_svd32']
                for ref in timing_only:
                    if (ref['model'],ref['protocol'])==(model,protocol):
                        fig.text(table_left, at(top+3.18), f"BF16 timing only · {ref['seconds']:.3f} s/image",
                                 size=8.5, va='center', color='#475965')
            if protocol==poll_panel:
                displayed = [s for s in differences if s['contrast']=='poll_minus_finite_difference']
            if protocol==local_secant_panel:
                displayed = [s for s in differences if s['contrast']=='local_minus_full']
            if protocol==secant_panel:
                displayed = [s for s in differences if s['contrast']=='secant_minus_full']
            if protocol==trajectory_final_panel:
                displayed = [s for s in differences if s['contrast']=='full_minus_grid_center']
            if section=='fid_kid400':
                displayed = [s for s in differences if s['contrast'].endswith('/kid_minus_fid')]
            if protocol=='pixart_scope_baselines400':
                displayed = [s for s in differences if s['contrast'] in ('fid_minus_bf16','kid_minus_bf16',
                             'fid_minus_svd32_kv_bf16','kid_minus_svd32_kv_bf16')]
            if protocol in ('sana_large_real256',flux_terminal400,flux_terminal5000) or protocol in dev_physical_titles:
                displayed = differences
            if protocol=='shrunk800' and any(s['candidate']=='large_real' for s in differences):
                displayed = [s for s in differences if s['candidate']=='large_real']
            if (model,protocol)==('sana','confirmation'):
                displayed.extend(s for s in differences if (s['candidate'],s['baseline'])==('kid','gain'))
            for i, contrast in enumerate(displayed):
                lo, hi = contrast["approximate_t95"]
                if protocol == "official":
                    target = "I3 − SVD"
                elif protocol==ff_up.PANEL:
                    target = 'Final-call FF-UP − released stock'
                elif protocol==vae.PANEL:
                    target = 'NVFP4 decoder change − BF16 decoder change'
                elif protocol==rb_panel:
                    target = "Expected-FID policy − projected-T5 policy"
                elif protocol==recode.PANEL:
                    target = 'FID choice − ' + ('released encoder' if contrast['contrast']=='selected_minus_wheel' else 'all-site recoding')
                elif protocol==lattice.PANEL:
                    target = 'Hybrid FID choice − released SVD32'
                elif protocol==physical_head_final.PANEL:
                    target = 'FID-trained terminal matrix − released stock'
                elif protocol==channel_final.PANEL:
                    target = 'FID120 channel update − released stock'
                elif protocol==blend_final.PANEL:
                    target = 'Selected terminal velocity blend − released stock'
                elif protocol==midpoint_final.PANEL:
                    target = 'Selected midpoint history − released stock'
                elif protocol==blend.PANEL:
                    target = 'NVFP4 terminal blend change − BF16 terminal blend change'
                elif protocol==midpoint.PANEL:
                    target = 'NVFP4 damping change − BF16 damping change'
                elif protocol==dyadic.PANEL:
                    target = 'FID choice − fresh official unit'
                elif protocol==sana_stock_final:
                    target = "Selected overlay − released SVDQ"
                elif protocol in (sana_exact400,sana_rebuilt_final):
                    target = "Half bias − rebuilt zero"
                elif protocol==sana_head5000:
                    target = "FID-selected output head − released stock"
                elif protocol==sana_cfg400:
                    target = "NVFP4 schedule change − BF16 schedule change"
                elif protocol==sana_int4_400:
                    target = "Public NVFP4 − official INT4"
                elif protocol==sana_public400:
                    target = "FID-selected K − released SVDQ"
                elif protocol==sana_joint400:
                    target = "Image FID choice − local MSE choice"
                elif protocol==sana_scope400:
                    target = "FID pick − BF16 text K/V"
                elif protocol in sana_kv_titles:
                    target = "FID selection − SVD32"
                elif protocol==poll_panel:
                    target = "Observed endpoint − FID secant"
                elif protocol==local_secant_panel:
                    target = "Local K/V secant − full STE"
                elif protocol==secant_panel:
                    target = "FID secant − full STE"
                elif protocol in line_titles:
                    target = "FID line search − "+("prior poll" if contrast["baseline"]=="prior_poll" else "grid center")
                elif protocol in pooled_titles:
                    target = "Pooled FID pick − "+("FID line search" if protocol==pooled_pixart else "official NVFP4")
                elif protocol==physical_final_panel:
                    target = "Selected physical update − "+("grid center" if contrast["baseline"]=="grid_center" else "SVD32")
                elif protocol in (trajectory_panel,trajectory_final_panel):
                    target = "Full trajectory − grid center"
                elif protocol in (kv_panel, kv_final_panel):
                    target = "FID pick − SVD32"
                else:
                    names = {r["method"]:r["label"] for r in points}
                    target = names[contrast["candidate"]] + " − " + names[contrast["baseline"]]
                line_y = 2.63+i*.20 if protocol in ('sana_large_real256','pixart_scope_baselines400',flux_terminal400,flux_terminal5000) else (2.61 if len(displayed)==1 else 2.55+i*.19)
                if protocol==joint_panel:
                    line_y=3.49+i*.20
                rate = f"   ·   speedup {contrast['speedup_vs_control']:.2f}×" if protocol=='pixart_scope_baselines400' else ''
                digits = 4 if protocol in (ff_up.PANEL,recode.PANEL,dyadic.PANEL,lattice.PANEL,midpoint.PANEL,blend.PANEL,*retimed_finals) else 2
                fig.text(left, at(top+line_y), f"{target}  ΔFID {contrast['difference']:+.{digits}f}   ·   paired 95% sensitivity interval [{lo:+.{digits}f}, {hi:+.{digits}f}]{rate}",
                         size=8.4, color="#495b68", va="center")
        y += row_height*math.ceil(len(panels)/2)
    fig.text(.055, at(y+.05), "Markers show point FID and median latency. Whiskers span ten measured calls after three warmups. "
             "Compare FID within each panel.", size=9.1, color="#465562", va="top")
    for extension in ("png", "pdf"):
        with tempfile.NamedTemporaryFile(dir=output, suffix="."+extension, delete=False) as stream:
            target = Path(stream.name)
        try:
            metadata = {"CreationDate": None} if extension == "pdf" else None
            fig.savefig(target, format=extension, dpi=180 if extension == "png" else None, metadata=metadata)
            target.replace(output / ("fid_latency."+extension))
        finally:
            target.unlink(missing_ok=True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RESULTS/"reports/direct_fid")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    official, sensitivity = official_data()
    metrics = FeatureMetrics(args.output)
    fresh, paired, pending, untimed = confirmation_data(metrics)
    rejected = joint_panels(metrics, fresh, paired, pending)
    rejected.extend(last_step_panel(metrics, fresh, paired, pending))
    import plot_flux_dev_physical as dev_physical_plot
    dev_physical=dev_physical_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_pixart_recode as recode
    import plot_flux_dev_dyadic as dyadic
    recode_report = recode.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    dyadic_report = dyadic.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_pixart_lattice as lattice
    lattice_report = lattice.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_flux_terminal400 as flux_terminal_plot
    flux_terminal = flux_terminal_plot.collect(sys.modules[__name__],fresh,paired,pending,rejected)
    import plot_flux_context2000 as context_plot
    context_plot.collect(sys.modules[__name__],fresh,paired)
    import plot_flux_vae_contrast as vae
    vae_report = vae.collect(sys.modules[__name__],fresh,paired)
    import plot_sana_ff_up as ff_up
    ff_up_report = ff_up.collect(sys.modules[__name__],fresh,paired)
    import plot_flux_policy_native2000 as policy_plot
    policy_plot.collect(sys.modules[__name__],metrics,fresh,paired)
    import plot_flux_lite_public as lite_plot
    lite_plot.collect(sys.modules[__name__],fresh,paired)
    import plot_flux_context_final5000 as context_final_plot
    context_final = context_final_plot.collect(sys.modules[__name__],fresh,paired,pending,rejected)
    import plot_flux_terminal_final5000 as flux_final_plot
    flux_terminal_final = flux_final_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_sana_depth as sana_depth_plot
    sana_depth_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_sana_null_value as sana_null_plot
    sana_null_search = sana_null_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_sana_fused_final as sana_fused_plot
    sana_fused_final = sana_fused_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_sana_head_final as head_final
    head_final_report = head_final.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_sana_midpoint_final as midpoint_final
    import plot_sana_blend_final as blend_final
    blend_final_report = blend_final.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_sana_mjhq_channel_final as channel_final
    import plot_sana_physical_head_final as physical_head_final
    physical_head_report = physical_head_final.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    channel_final_report = channel_final.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    midpoint_final_report = midpoint_final.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_sana_public_heads as heads
    head_reports = heads.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_sana_cfg_image as cfg_plot
    cfg_report = cfg_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_sana_midpoint as midpoint
    import plot_sana_terminal_blend as blend
    blend_report = blend.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    midpoint_report = midpoint.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_sana_official_int4 as int4_plot
    int4_report = int4_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_sana_exact_bias as sana_exact_plot
    sana_exact_delta = sana_exact_plot.collect(sys.modules[__name__],fresh,paired)
    import plot_sana_public as sana_public_plot
    sana_public_contrasts = sana_public_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_sana_joint400 as sana_joint_plot
    sana_joint_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_sana_scope400 as sana_scope_plot
    sana_scope_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_sana_masked_kv as sana_kv_plot
    sana_kv_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    from plot_sana_large_real import collect as collect_sana_large_real
    collect_sana_large_real(sys.modules[__name__], metrics, fresh, paired, pending)
    sana_radius2000(metrics, fresh, paired, pending)
    from plot_sana_final import collect as collect_sana_final
    collect_sana_final(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    import plot_flux_dev_final as dev_final
    dev_bf16 = dev_final.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    sana_confirmation256(metrics, fresh, paired, pending)
    flux_confirmation256(metrics, fresh, paired, pending)
    up_development320(metrics, fresh, paired, pending, rejected)
    shared800 = pixart_confirmation800(metrics, fresh, paired, pending, rejected)
    pixart_reference800(metrics, fresh, paired, pending, rejected)
    import plot_pixart_fid_kid as fid_kid
    fid_kid.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_scope_baselines as scope_plot
    scope_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_gated400 as gated
    gated.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    import plot_pixart_oof400 as oof_plot
    oof_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_masked_kv as kv_plot
    kv_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_trajectory as trajectory_plot
    trajectory_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_secant as fd_plot
    fd_costs=fd_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending)
    import plot_pixart_local_secant as local_secant_plot
    local_secant=local_secant_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    import plot_pixart_poll as poll_plot
    poll_evidence=poll_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending)
    import plot_pixart_kv_final as kv_final_plot
    kv_final_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    import plot_pixart_trajectory_final as tr_final
    tr_final.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    import plot_pixart_physical_final as physical_final_plot
    physical_final=physical_final_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_pixart_joint400 as joint_plot
    joint_result=joint_plot.collect(sys.modules[__name__],fresh,paired,pending)
    exported_full=joint_plot.exported_checkpoint(sys.modules[__name__])
    import plot_pixart_coordinate_results as coordinate_plot
    coordinate_results=coordinate_plot.collect(sys.modules[__name__],metrics,fresh,paired,pending,rejected)
    import plot_pixart_reference_choice as ref_plot
    reference_choice=ref_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_pixart_line as line_plot
    line_evidence=line_plot.collect400(sys.modules[__name__],fresh,paired,pending)
    line_terminal=line_plot.collect5000(sys.modules[__name__],metrics,line_evidence,fresh,paired,pending,rejected)
    prompt_length=line_plot.prompt_length_note(sys.modules[__name__],fresh)
    import plot_pooled_fid as pooled_plot
    pooled_pixart=pooled_plot.collect_pixart(sys.modules[__name__],fresh,paired,pending)
    pooled_dev=pooled_plot.collect_dev(sys.modules[__name__],fresh,paired,pending)
    import plot_flux_dev_bf16_256 as bf16_256_plot
    dev_bf16_confirmation=bf16_256_plot.collect(sys.modules[__name__],fresh,paired,pending)
    import plot_flux_dev_pooled_final as pooled_final_plot
    dev_pooled_final = pooled_final_plot.collect(sys.modules[__name__], metrics, fresh, paired, pending, rejected)
    timing_only = [r for r in (dev_bf16, (dev_pooled_final or {}).get('timing_only'), (joint_result or {}).get('timing_only')) if r]
    import plot_common_native_final as common_plot
    common_final = common_plot.collect(sys.modules[__name__],metrics,fresh)
    rows = official + fresh
    sensitivity += paired
    render(rows, sensitivity, args.output, timing_only=timing_only)
    from plot_deployment_summary import draw
    common_ready = common_plot.publish(sys.modules[__name__],metrics,rows,common_final,args.output,STYLE,timing_only,paired=paired)
    if common_ready:
        for suffix in ("png","pdf","csv"):
            path = args.output / f"fid_latency_main.{suffix}"
            source = args.output / "common_final5000" / path.name
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(source.read_bytes())
            Path(tmp.name).replace(path)
    else:
        draw(rows, args.output, STYLE, timing_only=timing_only, paired=paired)
    if head_reports:
        heads.render(head_reports,args.output)
    if lattice_report:
        from plot_pixart_lattice_figure import render as render_lattice
        render_lattice(lattice_report,args.output)
    metrics.save()
    buf = io.StringIO()
    fields = [k for k in rows[0] if k != "style"]
    if any(r['protocol'] in (*sana_fused_plot.TITLES,*sana_depth_plot.TITLES,sana_null_plot.PANEL,sana_joint_plot.PANEL,sana_public_plot.PANEL,sana_scope_plot.PANEL,cfg_plot.PANEL,midpoint.PANEL,blend.PANEL,midpoint_final.PANEL,blend_final.PANEL,int4_plot.PANEL,'pixart_scope_baselines400',kv_plot.PANEL,trajectory_plot.PANEL,tr_final.PANEL,fd_plot.PANEL,local_secant_plot.PANEL,poll_plot.PANEL,physical_final_plot.PANEL,*line_plot.TITLES,pooled_plot.PIXART,ref_plot.PANEL,*coordinate_plot.TITLES,joint_plot.PANEL,pooled_final_plot.PANEL) for r in rows):
        fields.extend(['speedup_vs_bf16','native_projection_count','total_projection_count'])
    fields.extend(k for k in ('feature_path','feature_sha256') if k not in fields and any(k in r for r in rows))
    if dev_physical or (dyadic_report and dyadic_report['status']=='measured'):
        fields.extend(k for k in ('trial_kind','state_sha256','checkpoint_sha256','reference_array_sha256','feature_array_sha256',
                                  'ordered_reference_images_sha256','encoder_sha256') if k not in fields)
    if head_final_report is not None or recode_report is not None or lattice_report is not None or midpoint_report is not None or blend_report is not None or any(
            result and result['status']=='measured' for result in (midpoint_final_report,blend_final_report,channel_final_report,physical_head_report)):
        fields.extend(k for k in ('fid_t95_lo','fid_t95_hi') if k not in fields)
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(args.output/"fid_latency.csv", buf.getvalue())
    evidence = {"rows": rows, "paired_fid_sensitivity": sensitivity, "pending": pending, "quality_only": untimed, "shared_prefix_fid800": shared800, "not_advanced": rejected,
                "measurement": "Dedicated synchronized batch-one generator wall time in seconds, three warmups then ten calls. Includes cached embeddings, denoising, VAE and PIL, excludes text encoding, model loading and PNG output.",
                "uncertainty": "Horizontal ranges are minima and maxima, not confidence limits. FID markers are full-panel point estimates. Intervals use paired group deletions with a t critical value. The CFG factorial study also reports absolute FID sensitivity and the difference of two schedule effects. Official intervals use CPU re-extracted features, new panels reuse their scored features. Both omit diffusion-seed replication and finite-sample bias correction.",
                "code_sha256": digest(Path(__file__)), "source_report": rel(RESULTS/"reports/final5000/report.json"),
                "source_report_sha256": digest(RESULTS/"reports/final5000/report.json")}
    evidence['dev_physical_reader_sha256']=digest(Path(dev_physical_plot.__file__))
    evidence['dev_physical_studies']=dev_physical
    evidence["flux_schnell_context5000_reader_sha256"] = digest(Path(context_final_plot.__file__))
    if context_final is not None:
        evidence["flux_schnell_context5000"] = context_final
    evidence["flux_terminal5000_reader_sha256"] = digest(Path(flux_final_plot.__file__))
    if flux_terminal_final is not None:
        evidence["flux_terminal5000"] = flux_terminal_final
    evidence["flux_terminal400_reader_sha256"] = digest(Path(flux_terminal_plot.__file__))
    if flux_terminal is not None:
        evidence["flux_terminal400"] = flux_terminal
    evidence["sana_depth_reader_sha256"] = digest(Path(sana_depth_plot.__file__))
    evidence["sana_null_value_reader_sha256"] = digest(Path(sana_null_plot.__file__))
    if sana_null_search is not None:
        evidence["sana_null_value_search128"] = sana_null_search
    if sana_fused_final:
        evidence["sana_fused_final5000"] = sana_fused_final
        evidence["sana_fused_final5000_reader_sha256"] = digest(Path(sana_fused_plot.__file__))
    evidence["sana_public400_reader_sha256"] = digest(Path(sana_public_plot.__file__))
    evidence["sana_joint400_reader_sha256"] = digest(Path(sana_joint_plot.__file__))
    evidence["sana_scope400_reader_sha256"] = digest(Path(sana_scope_plot.__file__))
    evidence["sana_masked_kv_reader_sha256"] = digest(Path(sana_kv_plot.__file__))
    evidence["gated_pixart400_reader_sha256"] = digest(Path(gated.__file__))
    evidence["masked_kv_final_reader_sha256"] = digest(Path(kv_final_plot.__file__))
    evidence["masked_kv_reader_sha256"] = digest(Path(kv_plot.__file__))
    evidence["pixart_coordinate_and_reference_final"] = coordinate_results
    if exported_full is not None:
        evidence["pixart_full_export_check"] = exported_full
    evidence["joint_pixart400_reader_sha256"] = digest(Path(joint_plot.__file__))
    if joint_result is not None:
        evidence["pixart_joint400"] = joint_result
    evidence["coordinate_results_reader_sha256"] = digest(Path(coordinate_plot.__file__))
    evidence["reference_choice_reader_sha256"] = digest(Path(ref_plot.__file__))
    if reference_choice is not None:
        evidence["pixart_reference_choice"] = reference_choice
    evidence["pooled_fid_reader_sha256"] = digest(Path(pooled_plot.__file__))
    evidence["pooled_fid"] = {k:v for k,v in (("pixart",pooled_pixart),("flux_dev",pooled_dev)) if v is not None}
    evidence["physical_line_reader_sha256"] = digest(Path(line_plot.__file__))
    if line_evidence is not None:
        evidence["physical_line_fit_and_validation"] = line_evidence
    if line_terminal is not None:
        evidence["physical_line_final"] = line_terminal
    evidence["physical_final_reader_sha256"] = digest(Path(physical_final_plot.__file__))
    if physical_final is not None:
        evidence["physical_final_selection_and_measurement"] = physical_final
    evidence["poll_reader_sha256"] = digest(Path(poll_plot.__file__))
    if poll_evidence is not None:
        evidence["observed_endpoint_policy"] = poll_evidence
    evidence["local_secant_reader_sha256"] = digest(Path(local_secant_plot.__file__))
    if local_secant is not None:
        evidence["local_secant_training_and_evaluation"] = local_secant
    evidence["secant_reader_sha256"] = digest(Path(fd_plot.__file__))
    if fd_costs is not None:
        evidence["secant_training_and_search"] = fd_costs
    evidence["trajectory_final_reader_sha256"] = digest(Path(tr_final.__file__))
    evidence["trajectory_gain_reader_sha256"] = digest(Path(trajectory_plot.__file__))
    evidence["timing_only"] = timing_only
    if dev_bf16_confirmation is not None:
        evidence["dev_bf16_confirmation"] = dev_bf16_confirmation
    if head_reports:
        evidence["sana_public_heads"] = head_reports
        evidence["sana_public_heads_reader_sha256"] = digest(Path(heads.__file__))
    for reader, report in ((cfg_plot,cfg_report),(midpoint,midpoint_report),(midpoint_final,midpoint_final_report),
                           (blend,blend_report),(blend_final,blend_final_report),(channel_final,channel_final_report),(physical_head_final,physical_head_report),
                           (int4_plot,int4_report),(head_final,head_final_report),
                           (ff_up,ff_up_report),(vae,vae_report),(recode,recode_report),(dyadic,dyadic_report),(lattice,lattice_report)):
        if report is not None:
            evidence[reader.PANEL] = report
            evidence[reader.PANEL+"_reader_sha256"] = digest(Path(reader.__file__))
    evidence["common_native_final5000"] = dict(sources=common_final, complete=common_ready)
    evidence["pooled_dev_final_reader_sha256"] = digest(Path(pooled_final_plot.__file__))
    if dev_pooled_final is not None:
        evidence["pooled_dev_final"] = dev_pooled_final
    atomic_write_text(args.output/"fid_latency.json", json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    notes = ["# FID and single-image latency", "", "![FID and latency in ordinary deployment](fid_latency_main.png)", "",
             "[Main figure PDF](fid_latency_main.pdf) · [Main figure data](fid_latency_main.csv)", "",
             ("All four models use the same 5,000 prompts, seeds and MJHQ reference features. "
              "[Per-point quality and timing sources](common_final5000/sources.json)" if common_ready else
              "Each model shows a completed development or final deployment protocol. "
              "Panel sizes and samplers appear in the figure. "
              "[Plotting script](../../../scripts/fid_research/plot_deployment_summary.py)"), "",
             "[All experiments](fid_latency.png) · [Full vector figure](fid_latency.pdf) · [All measurement rows](fid_latency.csv) · [Sources and paired sensitivity](fid_latency.json)", "",
             evidence["measurement"], "", evidence["uncertainty"], "",
             "All FID values use 2048-dimensional clean-resized Inception features and matched MJHQ reference images. Absolute FID values depend on image count and prompt distribution. Each panel uses one checkpoint family, resolution, step count and prompt set. SANA smoothed rank 0 retains a zero low-rank branch padded to physical rank 16 in the measured kernel.", ""]
    notes.extend(sana_public_plot.markdown(sys.modules[__name__],sana_public_contrasts))
    notes.extend(cfg_plot.markdown(cfg_report))
    notes.extend(midpoint.markdown(midpoint_report))
    notes.extend(blend.markdown(blend_report))
    notes.extend(midpoint_final.markdown(midpoint_final_report))
    notes.extend(blend_final.markdown(blend_final_report))
    if channel_final_report:
        outcome = ('The final allocation closed with zero additional images.' if channel_final_report['status']=='closed'
                   else 'The final comparison reuses the released stock images and times both methods together.')
        channel_dir = channel_final.source.OUT.relative_to(RESULTS)
        notes.extend(['### SANA terminal channels fitted with MJHQ image FID120', '',
                      f"{outcome} "
                      f"[Selection, holdout and final measurement](../../{channel_dir}/README.md)", ''])
    notes.extend(recode.markdown(recode_report))
    notes.extend(lattice.markdown(lattice_report))
    notes.extend(dyadic.markdown(dyadic_report))
    notes.extend(ff_up.markdown(ff_up_report))
    notes.extend(int4_plot.markdown(int4_report))
    notes.extend(head_final.markdown(head_final_report))
    notes.extend(heads.markdown(head_reports))
    if head_reports:
        notes.extend(["[Output-head FID and latency figure](sana_public_heads_fid_latency.pdf)", ""])
    notes.extend(sana_exact_plot.markdown(sana_exact_delta))
    notes.extend(sana_fused_plot.markdown(sana_fused_final))
    notes.extend(sana_null_plot.markdown(sana_null_search))
    if any(r['protocol'] in ('last_step80','paired_last_step2000') for r in fresh):
        notes += ['The step-conditioned PixArt bias was fitted on 40 training prompts and frozen after a separate 40-prompt rerank. The 80-image panel measures three ordinary full-trajectory deployments. The 2000-image paired panel scores a shared native prefix, with an exact original-suffix reconstruction check per pair. Its latency comes from ordinary end-to-end deployed generation. The separate 400-image gradient-bias panel uses its own checkpoint.', '']
    if any(r['protocol']==kv_final_plot.PANEL for r in fresh):
        notes += ['The mask-aware PixArt K/V winner passed the native FID800 and 5% latency gates. All three deployments use new generations on the registered MJHQ5000 panel, exact 2048-D feature-space FID and paired category-balanced deletions.', '']
    if any(x.get('model')=='sana' and x.get('study')=='masked_kv_final5000_v1' for x in rejected):
        notes += ['The mask-aware SANA K/V checkpoint missed its FID400 or latency promotion rule. Its conditional FID5000 study recorded zero final images.', '']
    if any(x.get('model')=='pixart' and x.get('study')=='masked_kv_final5000_v1' for x in rejected):
        notes += ['The mask-aware PixArt K/V winner did not pass its FID800 promotion rule. This final study generated zero images.', '']
    if any(r['protocol']==kv_plot.PANEL for r in fresh):
        notes += ['PixArt selected static native text K/V up-projection gains by matched FID200. The selected native weights, baseline SVD32 and BF16 text K/V control were evaluated on the same 800 fresh paired prompts with a common latency benchmark. Identical physical roles share one point. The BF16 text K/V control retains 224 native projections out of 280.', '']
    if any(r['protocol'] in sana_kv_plot.TITLES for r in fresh):
        notes += ["SANA masked K/V and within-prompt-centered K use the same FID400 cohort. The centered study reuses matching image features and times its distinct physical checkpoints together in a fresh interleaved benchmark. Each study retains its own timing panel. The conditional FID5000 compares two fresh ordinary deployments.", ""]
    if any(r['protocol']=='sana_large_real256' for r in fresh):
        notes += ['The SANA 2,500-reference panel adds one new 256-image realization for the frozen feed-forward gain 1.0625. The unit SVD32, ordinary FID and paired KID controls reuse the same three feature banks and scores shown in the earlier 256-image confirmation. All four latency series were collected together in one new interleaved benchmark.', '']
    if any(r['protocol'] in fid_kid.PANELS.values() for r in fresh):
        notes += ['PixArt FID and KID each fit the native step-20 up projection on the same 400 generated trajectories '
                  'and 2,500 training references. Both used five training step sizes. The 400-prompt comparison was fixed '
                  'before selection, with 40 prompts per category outside training, development and the earlier FID800 panel. '
                  'Its primary endpoint is shared-prefix ΔFID400 (KID fit minus FID fit). The ordinary panel measures separately '
                  'generated trajectories. Both panels show the same interleaved ordinary deployment timings.', '']
    if any(r['protocol']==oof_plot.PANEL for r in fresh):
        notes += ['The out-of-fold step used validation FID200 on opposite folds to select one step size for the full '
                  'FID400 direction. Its independent panel uses the remaining 400 verification prompts. All distinct frozen '
                  'weights run regardless of development FID. The primary paired contrast is out-of-fold minus training minimum.', '']
    if any(r['protocol']==gated.TIED_PANEL for r in fresh):
        notes += ['The tied-scale confirmation uses 400 prompts outside the prior 800 and FID/KID 400 panels. Its primary '
                  'contrast is row-tied E4M3 scales versus SVD32 at ordinary deployment. All distinct scale arms share one timing block.', '']
    if any(r['protocol']==gated.LOCAL_PANEL for r in fresh):
        notes += ['The reconstruction-constrained FID update uses the FID/KID confirmation prompts and their original ordinary '
                  'control images. Constrained and SVD32 were timed together. The FID-fit and KID-fit controls retain their '
                  'separate timing measurements from the original comparison.', '']
    if fd_costs is not None:
        diff = next(r for r in paired if r['protocol']==fd_plot.PANEL and r['contrast']=='secant_minus_full')
        lo,hi = diff['approximate_t95']
        physical = fd_costs['components']['fid_secant']
        ste = fd_costs['components']['full']
        cosine = fd_costs['secant_vs_full_cosine']
        alignment = 'undefined for a zero vector' if cosine is None else f'{cosine:.4f}'
        notes += ['The physical finite-difference and full-trajectory straight-through updates used the same 40 center images '
                  'and the same 2,500 real training features. The finite difference used K and V gain probes at ±0.125. '
                  'Each optimizer chose a step on 100 fixed-reduction prompts. Ordinary FID400 used a common reference, '
                  'reused identical physical arms where available and timed all distinct weights together.', '',
                  f"The center training FID was {fd_costs['center_fid']:.4f}. For K and V respectively, "
                  f"the physical FID slopes were ({physical[0]:+.4f}, {physical[1]:+.4f}) and full STE gave "
                  f"({ste[0]:+.4f}, {ste[1]:+.4f}). Their cosine was {alignment}.", '',
                  f"The secant choice minus the full STE choice was {diff['difference']:+.4f} FID400 "
                  f"with paired 95% sensitivity interval [{lo:+.4f}, {hi:+.4f}]. "
                  f"The secant fit generated {fd_costs['probe_images']} probe images. The search and ordinary confirmation "
                  f"generated {fd_costs['unique_search_images']} and {fd_costs['unique_confirm_images']} additional images.", '',
                  f"The recorded STE fit session took {fd_costs['ste_fit_session_seconds']:.1f} s after model construction. "
                  f"The recorded secant fit attempt took {fd_costs['fit_attempt_seconds']['fit_wall_seconds_this_attempt']:.1f} s "
                  f"and spent {fd_costs['fit_attempt_seconds']['synthesis_seconds_this_attempt']:.1f} s in probe generation. "
                  "These observations cover different operations. Stage totals below sum recorded closed attempts.", '']
        for stage,cost in fd_costs['stages'].items():
            if cost['seconds'] is not None:
                notes.append(f"- Secant {stage} took {cost['seconds']:.1f} s over {len(cost['attempts'])} recorded attempts.")
        notes.append('')
    trajectory_final = [r for r in fresh if r['protocol']==tr_final.PANEL]
    if trajectory_final:
        borrowed = sum(json.loads(r['parameters_json'])['borrowed_control'] for r in trajectory_final)
        origin = ('Three controls reuse verified images and feature banks from the earlier grid FID5000 session. '
                  if borrowed else 'All four arms generated fresh images in this session. ')
        notes += [origin + 'The trajectory final compares four frozen configurations on the same 5,000 prompts. '
                  'All four ran together for the separate ordinary-deployment timing block. The full plot displays '
                  'the paired full-gradient minus grid-center contrast. The data include all five registered comparisons.', '']
    for item in rejected:
        if item['study']=='public_velocity_final5000_v1':
            notes += [f"The SANA output-head decision allocated zero FID5000 images after the independent FID400 and latency comparison. [Frozen allocation](../../{item['source'].removeprefix('results/')})", '']
        if item['study']=='trajectory_gain_final5000_v1':
            notes += [f"The trajectory update did not advance to FID5000. At FID400, its differences from SVD32 and "
                      f"the grid center were {item['delta_vs_svd32']:+.4f} and {item['delta_vs_center']:+.4f}. "
                      f"Its median latency was {item['latency_ratio']:.4f}× SVD32. "
                      f"The selected weights {'differed from both controls' if item['distinct_weights'] else 'matched a control'}. "
                      "The final generated zero images.", '']
    if any(r['protocol']==trajectory_plot.PANEL for r in fresh):
        tr = next(r for r in paired if r['protocol']==trajectory_plot.PANEL and r['primary'])
        lo, hi = tr['approximate_t95']
        notes += ['PixArt full-trajectory and terminal-step gradients used the same 40 generated images and 2,500 real training features. '
                  'Each chose between the grid center and two step sizes on 100 new prompts with fixed low-rank reduction. '
                  'The plotted FID400 and all ten timed calls per physical configuration use ordinary native reduction. '
                  f"The full-trajectory choice minus the grid center was {tr['difference']:+.4f} FID400 "
                  f"with paired 95% sensitivity interval [{lo:+.4f}, {hi:+.4f}].", '']
    scope_rows = [r for r in fresh if r['protocol']=='pixart_scope_baselines400']
    if scope_rows:
        notes += ['The PixArt scope comparison adds two fixed controls on the same 400 prompts. The BF16 model preserves '
                  'all target projections in BF16. The custom SVD32 control protects the same text K/V projections as '
                  'the paper and quantizes 224 of 280 targets. The other custom SVD32 configurations quantize all 280. '
                  'Their three ordinary FIDs come from the earlier comparison. All five median latencies were measured '
                  'together in a new interleaved block. Speedup is BF16 median latency divided by each arm’s median latency.', '',
                  '| Deployment | Native projections | FID400 | Median seconds/image | Speedup vs BF16 |',
                  '| --- | ---: | ---: | ---: | ---: |']
        notes.extend(f"| {r['label']} | {r['native_projection_count']}/280 | {r['fid']:.4f} | {r['seconds']:.4f} | {r['speedup_vs_bf16']:.3f}× |"
                     for r in scope_rows)
        notes.append('')
    if any(r['protocol']=='sana_radius2000' for r in fresh):
        notes += ['SANA FID2000 compares frozen 128-image FID, KID and radius-adjusted selections on the same native verification prompts. The primary contrast is the KID choice minus the ordinary FID choice. The figure shares markers across the two SANA verification studies only when their feature banks and timing measurements match. Each study retains its own scores, intervals and source receipts in the data files.', '']
    if any(r['protocol'].startswith('up320_') for r in fresh):
        notes += ['Each 320-image up-projection study rerenders its own ordinary control. The paired-prefix and separately generated winner share the same measured latency of the ordinary step-20 deployment. These prompts appeared in the earlier static-bias FID400.', '']
    if shared800:
        notes += ['PixArt FID800 plot markers use ordinary trajectories and deployment timings. Shared-prefix replay keeps the original native prefix fixed for both arms. Its FID measurements appear below.', '',
                  '| Shared-prefix FID800 study | Candidate vs control | Candidate FID | Control FID | ΔFID | Paired 95% sensitivity interval |',
                  '| --- | --- | ---: | ---: | ---: | ---: |']
        for x in shared800:
            methods = {'paired_last_step':'selected step-20 update', 'original':'SVD32', 'paired_up':'FID400 up projection'}
            lo,hi = x['approximate_t95']
            notes.append(f"| {x['study']} | {methods[x['candidate']]} vs {methods[x['baseline']]} | {x['fid']:.4f} | {x['control_fid']:.4f} | {x['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        notes.append('')
    if sensitivity:
        notes += ["| Panel | Candidate against control | ΔFID | Approximate paired 95% sensitivity interval |",
                  "| --- | --- | ---: | ---: |"]
        for s in sensitivity:
            lo, hi = s["approximate_t95"]
            notes.append(f"| {MODEL_NAMES[s['model']]} · {s['protocol']} | {s['candidate']} against {s['baseline']} | {s['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        notes.append("")
    role_text = {'original':'SVD32', 'scalar':'FID scalar bias', 'terminal':'FID gradient bias', 'custom_svd':'custom SVD32',
                 'svd':'SVD32', 'baseline':'SVD32', 'query_FID':'FID selection', 'anchored_KID_U':'KID selection',
                 'radius_corrected_FID':'radius-corrected FID selection',
                 'native':'native search winner', 'deterministic':'fixed-order search winner', 'custom_unit':'custom SVD32',
                 'query_FID_round1':'first-round FID', 'anchored_KID':'paired KID', 'radius_adjusted':'radius-adjusted selector',
                 'query_FID_round2':'two-round FID'}
    for row in fresh:
        roles = json.loads(row['parameters_json']).get('roles', [])
        if len(roles)>1:
            notes += [f"{MODEL_NAMES[row['model']]} on {row['count']} images shares one deployed configuration across " +
                      ', '.join(({trajectory_plot.PANEL:trajectory_plot.NAMES,fd_plot.PANEL:fd_plot.NAMES,local_secant_plot.PANEL:local_secant_plot.NAMES,poll_plot.PANEL:poll_plot.NAMES,line_plot.PANEL:line_plot.NAMES,ref_plot.PANEL:ref_plot.NAMES,**coordinate_plot.NAMES,joint_plot.PANEL:joint_plot.NAMES,**pooled_plot.NAMES}.get(row['protocol'],role_text)).get(k,k) for k in roles) + ".", ""]
    notes.extend(joint_plot.notes(joint_result))
    notes.extend(joint_plot.export_notes(sys.modules[__name__],args.output,exported_full))
    notes.extend(coordinate_plot.notes(coordinate_results))
    notes.extend(ref_plot.notes(reference_choice))
    notes.extend(pooled_plot.notes(pooled_pixart,pooled_dev))
    notes.extend(bf16_256_plot.notes(dev_bf16_confirmation))
    notes.extend(line_plot.notes(line_evidence,line_terminal,prompt_length))
    notes.extend(physical_final_plot.notes(physical_final))
    notes.extend(poll_plot.notes(poll_evidence))
    notes.extend(local_secant_plot.notes(local_secant))
    notes.extend(dev_final.notes(dev_bf16, rejected))
    notes.extend(pooled_final_plot.notes(dev_pooled_final))
    if pending:
        study_names = {'terminal_gradient_confirm400':'joint gradient and scalar bias', 'prospective_supervisors_v1':'FID and KID selection',
                       'stable_search400':'native and fixed-order search','last_step80':'ordinary 80-image final-step bias',
                       'paired_last_step2000':'paired 2000-image final-step bias','extended_supervisor_holdout':'extended selector verification',
                       'extended_final5000':'conditional fresh FID5000','supervisor_comparison256':'frozen selectors on the existing 256 prompts',
                       'terminal_up_confirm':'FID-selected up, development 320','terminal_up_kid_confirm':'KID-selected up, development 320',
                       'radius_supervisor_v1':'paired KID selection on the existing 256 prompts',
                       'radius_supervisor_verification2000_v1':'frozen FID, KID and radius selections on 2000 prompts'}
        study_names.update({folder:title+' on 800 prompts' for _,folder,_,title in PIXART800})
        study_names['large_real_shrunk_confirm800_v1'] = '2,500-real-reference training on 800 prompts'
        study_names[oof_plot.study.OUT.name] = 'out-of-fold versus training-minimum steps at ordinary FID400'
        study_names[gated.TIED] = 'conditional ordinary deployment of row-tied scales on 400 fresh prompts'
        study_names[gated.LOCAL] = 'conditional ordinary deployment of the reconstruction-constrained FID fit on 400 prompts'
        study_names[fid_kid.STUDY] = 'equal-budget FID/KID training on 400 fresh prompts'
        study_names[scope_plot.scope.OUT.name] = 'supplementary BF16 and custom SVD32 text K/V controls on the same 400 prompts'
        study_names['large_real_supervisor_confirm256_v1'] = '2,500-reference FID selector on 256 prompts with interleaved timing'
        study_names['matched_scope_confirm400_v1'] = 'full BF16, text K/V protection and jointly timed FID winners on 400 prompts'
        study_names['masked_kv_fid_transfer_v1'] = 'mask-aware rank32 K/V, ordinary FID400'
        study_names['centered_key_fid_v1'] = 'within-prompt-centered K, ordinary FID400'
        study_names.update({folder:sana_fused_plot.TITLES[k] for k,folder in sana_fused_plot.FOLDERS.items()})
        study_names[sana_public_plot.stock.OUT.name] = 'released Nunchaku SVDQ and matched controls on 400 prompts'
        study_names['frozen_supervisor_final5000_v1'] = 'conditional SANA FID5000'
        study_names.update(public_cfg_image_fid_v1='CFG schedule and precision at MJHQ400',
                           midpoint_history_image_fid_v1='midpoint history damping and precision at MJHQ400',
                           terminal_blend_image_fid_v1='terminal velocity blend and precision at MJHQ400',
                           terminal_blend_final5000_v1='conditional terminal velocity blend at common MJHQ5000',
                           mjhq_channel_gradient_final5000_v1='terminal channels fitted by image FID120, conditional common MJHQ5000',
                           midpoint_history_final5000_v1='conditional midpoint history damping at common MJHQ5000',
                           official_int4_comparator_v1='official INT4 versus public NVFP4 at MJHQ400',
                           public_velocity_fid_v1='physical output-head schedules at MJHQ400',
                           public_velocity_fd_fid_v1='physical static output heads at MJHQ400',
                           public_velocity_final5000_v1='conditional output-head comparison at MJHQ5000')
        study_names['masked_kv_final5000_v1'] = 'conditional mask-aware text K/V FID5000'
        study_names[joint_plot.STUDY] = 'eight direct-FID policies at ordinary FID400 with jointly timed BF16'
        study_names.update(coordinate_plot.TITLES)
        study_names[ref_plot.study.OUT.name] = "matched versus fixed-reference FID selection at ordinary FID400"
        study_names[pooled_plot.pix.OUT.name] = "pooled FID140 selection and ordinary FID400"
        study_names[pooled_final_plot.STUDY] = "conditional independent FID5000 for the pooled dev choice"
        study_names[pooled_plot.dev.OUT.name] = "pooled FID256 selection and separate ordinary FID256"
        study_names[bf16_256_plot.bf.OUT.name] = "ordinary BF16 FID256 and matched ten-call latency"
        study_names[line_plot.line.OUT.name] = "adaptive FID40 line and ordinary FID400"
        study_names[line_plot.final.OUT.name] = "conditional independent FID5000 for the adaptive line"
        study_names[physical_final_plot.final.OUT.name] = "conditional FID5000 of the best eligible physical update"
        study_names[poll_plot.poll.OUT.name] = 'prospective validation of the best observed FID40 endpoint'
        study_names[local_secant_plot.ev.OUT.name] = 'conditional local K/V secant at ordinary FID400'
        study_names['trajectory_gain_finite_difference_v1'] = 'physical FID secant versus full-trajectory STE at ordinary FID400'
        study_names['trajectory_gain_final5000_v1'] = 'conditional FID5000 for the full-trajectory gradient'
        study_names['rank32_lattice_direct_fid_v1'] = 'rank-down backend and K/V selection on independent FID400'
        study_names['activation_recode_fid_v1'] = 'stored-scale activation encoding on independent FID400'
        study_names['text_ff_dyadic_fid_v1'] = 'compensated text FF2 scales on conditional FID256'
        study_names['trajectory_gain_fid_v1'] = 'full-trajectory and terminal FID-gradient choices at ordinary FID400'
        study_names['masked_kv_fid_v1'] = 'mask-aware text K/V FID800 after FID200 search'
        study_names['direct_fid_final5000'] = 'conditional FLUX.1-dev FID5000'
        labels = [MODEL_NAMES[x['model']] + ' (' + study_names.get(x.get('study'), 'scalar bias' if x['model']=='pixart' else 'gain search') + ')' for x in pending]
        notes += ['Confirmation measurements pending for ' + ', '.join(labels) + '.', '']
    for _,folder,_,title in PIXART800:
        if any(x['study']==folder for x in rejected):
            notes += [f'PixArt {title} did not pass the FID160 gate. The study rendered zero FID800 validation triples.', '']
    if any(x['study']==gated.TIED for x in rejected):
        notes += ['The tied candidate missed its development requirement of lower FID160 than both SVD32 and the raw scale fit. The independent run generated zero images.', '']
    if any(x['study']==gated.LOCAL for x in rejected):
        notes += ['The reconstruction-constrained update missed its joint training and development FID requirement. The independent run generated zero new images.', '']
    if any(x['study']=='large_real_shrunk_confirm800_v1' for x in rejected):
        notes += ['The PixArt 2,500-real-reference fit did not pass the FID160 gate. It generated zero FID800 images.', '']
    if any(r['model']=='pixart' and r['method']=='large_real' for r in fresh):
        notes += ['The PixArt 2,500-real-reference fit shares the original and matched-reference shrinkage control feature banks '
                  'with the shrinkage FID800 panel. Each ordinary configuration appears once. The new timing benchmark repeats '
                  'the SVD32 control alongside the candidate for the registered latency gate.', '']
    if any(x['study']=='extended_final5000' for x in rejected):
        notes += ['No eligible FLUX configuration advanced from the extended holdout to fresh FID5000.', '']
    if untimed:
        for x in untimed:
            notes += [f"{MODEL_NAMES[x['model']]} {x['label']} measured FID {x['fid']:.4f} on {x['count']} images. Dedicated timing remains unavailable.", ""]
    notes += ["Refresh from the repository root.", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/fid_research/plot_fid_latency.py", "```", ""]
    atomic_write_text(args.output/"README.md", "\n".join(notes))
    print(f"{len(rows)} measured configurations; {len(pending)} pending confirmation panels. {args.output/'fid_latency.png'}")


if __name__ == "__main__":
    main()
