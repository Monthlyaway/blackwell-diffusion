"""Expose comparable absolute native FIDs, including incumbents after a closed search."""
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from atomic_metadata import atomic_write_text
from compare_flux_supervisors import row_hash

PANEL = "unified_native5000"
TITLE = "Native incumbents · common final MJHQ5000"
STEPS = {"sana":20, "flux":4, "flux_dev":50}
REQUIRED = {"sana":{"svd","i3"}, "flux":{"official","custom_unit"}, "flux_dev":{"official"}}
STYLES = {"svd":"svd", "custom_unit":"svd", "official":"official", "i3":"local", "selected":"gain", "bf16":"bf16"}
BF16_PANEL = "common_bf16_5000"
PROMOTED = {
    "pixart": ("trajectory_gain_final5000_v1", "pixart_trajectory5000", "full", "svd32", "PixArt 20-step FID gradient"),
    "sana": ("masked_kv_final5000_v1", "sana_masked_kv5000", "selected", "baseline", "SANA text K/V update"),
}


def promoted_sources(plot, rows):
    """Follow the frozen decisions independently, without opening unfinished final measurements."""
    updates = {}
    for model, (folder, protocol, winner_role, control_role, label) in PROMOTED.items():
        root = plot.RESULTS/model/folder
        choice, end = root/'selection.json', root/'completion.json'
        study_rows = [r for r in rows if (r['model'],r['protocol']) == (model,protocol)]
        if not choice.is_file():
            plot.require(not study_rows and not end.is_file(), 'Final measurement without its frozen decision')
            continue
        decision = plot.read(choice)
        candidate, control = (decision['roles'][k] for k in (winner_role,control_role))
        gains = decision.get('gain' if model=='pixart' else 'gains')
        if model=='sana' and gains==[1.,0.]:
            label='SANA FID-selected text K'
        status = dict(label=label,protocol=protocol,selection_source=plot.rel(choice),selection_sha256=plot.digest(choice),
                      candidate=candidate,control=control,gains=gains)
        if not decision['advance'] or not end.is_file():
            plot.require(not study_rows, 'Incomplete or closed final study has plotted measurements')
            updates[model] = dict(status,status='pending' if decision['advance'] else 'not_advanced')
            continue
        done = plot.read(end)
        score, clock = root/'confirmation.json', root/'latency.json'
        report = plot.read(score)
        methods = {r['method'] for r in study_rows}
        plot.require(done['status']=='measured' and done['n']==5000 and candidate!=control
                     and methods==set(decision['roles'].values()) and len(methods)==len(study_rows)
                     and done['selection_sha256']==status['selection_sha256']
                     and done['confirmation_sha256']==plot.digest(score) and done['latency_sha256']==plot.digest(clock),
                     'Missing promoted winner or controls in its completed common final study')
        for r in study_rows:
            a = r['method']
            plot.require((r['timing_source'],r['timing_sha256'])==(plot.rel(clock),done['latency_sha256'])
                         and (r['score_source'],r['score_sha256'])==(plot.rel(score),done['confirmation_sha256'])
                         and (r['selection_source'],r['selection_sha256'])==(plot.rel(choice),status['selection_sha256'])
                         and r['feature_sha256']==report['feature_sha256'][a] and r['seconds']==report['median_seconds'][a],
                         'Promoted candidate or control has another quality source or timing session')
        updates[model] = dict(status,status='measured',completion_sha256=plot.digest(end),timing_sha256=done['latency_sha256'])
    return updates


def bank(plot, name, sha, ids, *, images=None):
    p = plot.ROOT / name
    if plot.digest(p) != sha:
        raise ValueError(f"Changed final features {p}")
    with np.load(p,allow_pickle=False) as f:
        x = f["features"]
        if f["ids"].tolist() != ids or x.shape != (len(ids),2048) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Wrong final feature population {p}")
        if images is not None:
            meta = json.loads(str(f["provenance"]))
            if (meta.get("image_hashes") != images or meta.get("mode") != "clean" or meta.get("tf32") is not False
                    or meta.get("device") != "cuda" or meta.get("batch_size") != 8):
                raise ValueError(f"Different final reference images or extractor settings {p}")
    return sha, x


def matrix_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def bf16_anchors(plot, cohort, manifest_sha, canonical, canonical_sha, metrics, rows):
    """Add a verified full-transformer control once per feature bank and timing session."""
    ids = [r["id"] for r in cohort]
    proofs = {}
    for model, steps in {"pixart":20, **STEPS}.items():
        root = plot.RESULTS/model/"common_bf16_final5000_v1"
        marker, protocol = root/"completion.json", root/"protocol.json"
        verified = root/"verified.sha256"
        if not verified.is_file():
            continue
        sha = plot.digest(marker)
        plot.require(verified.read_text().split() == [sha, plot.rel(marker)], "Changed verified BF16 completion")
        end = plot.read(marker)
        plot.require((end["model"],end["method"],end["n"],end["steps"],end["resolution"]) ==
                     (model,"bf16",5000,steps,1024) and end["n"] == len(ids)
                     and end["status"] in ("measured","inherited") and end["panel_sha256"] == manifest_sha
                     and end["protocol_sha256"] == plot.digest(protocol) and end["real_matrix_dtype"] == "float32"
                     and isinstance(end["timing_session"],str) and end["timing_session"].strip()
                     and np.isfinite(end["fid"]) and end["fid"] >= 0, "Different full BF16 endpoint")
        features = bank(plot,end["feature_path"],end["features_sha256"],ids)
        score = metrics.fid(features, canonical)
        if end["real_matrix_sha256"] == canonical_sha:
            plot.require(np.isclose(score,end["fid"],atol=1e-6,rtol=0), "BF16 FID disagrees with canonical reference")
        clock = plot.ROOT/end["timing_source"]
        plot.require(plot.digest(clock) == end["timing_sha256"], "Changed BF16 timing source")
        samples = end["seconds"]
        plot.require(len(samples)==10 and all(np.isfinite(s) and s>0 for s in samples), "Invalid BF16 ten-call timing")
        arm = plot.Arm(plot.ROOT/end["feature_path"], features[0], end["fid"],
                       dict(seconds=samples,median_seconds=median(samples)),
                       dict(precision="bf16",source_status=end["status"],timing_session=end["timing_session"]),
                       ["bf16"],"bf16","BF16","bf16")
        row = plot.development_row(model,BF16_PANEL,arm,len(ids),ids,manifest_sha,steps,marker,clock,protocol)
        existing = [r for r in rows if (r["model"],r["feature_sha256"],r["timing_sha256"]) ==
                    (model,row["feature_sha256"],row["timing_sha256"])]
        if existing:
            plot.require(all(r["style"]=="bf16" and r["seconds"]==row["seconds"] for r in existing),
                         "Conflicting inherited BF16 role or latency")
        else:
            rows.append(row)
        proofs[model] = dict(completion=plot.rel(marker),sha256=sha,status=end["status"],
                             protocol_sha256=end["protocol_sha256"], feature_sha256=features[0],
                             timing_session=end["timing_session"],timing_sha256=end["timing_sha256"],
                             source_reference_array_sha256=end["real_matrix_sha256"],source_fid=end["fid"],
                             common_reference_fid=score)
    return proofs


def collect(plot, metrics, rows):
    root = plot.RESULTS / "fid_protocol/unified_native_final5000"
    design = plot.read(root/"protocol.json")
    manifest = plot.ROOT / design["files"]["final_manifest"]["path"]
    checksum = plot.digest(manifest)
    if checksum != design["files"]["final_manifest"]["sha256"]:
        raise ValueError("Different common final manifest")
    cohort = plot.read(manifest)
    ids = [r["id"] for r in cohort]
    jpeg_hashes = None
    markers = {}
    for model, steps in STEPS.items():
        folder = plot.RESULTS/model/"unified_native_final5000_v1"
        marker = folder/"completion.json"
        if not marker.exists():
            continue
        result = plot.read(marker)
        if model == "flux_dev":
            from flux_dev_unified_final5000 import verify
            authenticated = verify()
        else:
            from unified_sana_flux_final5000 import verify
            authenticated = verify(model)
        if authenticated != result:
            raise ValueError(f"Changed producer role or source assignment for {model}")
        roles = result["roles"]
        if (result["model"] != model or result["n"] != len(ids) or result["n"] != 5000
                or (result["steps"],result["resolution"]) != (steps,1024)
                or result["ordered_ids_sha256"] != row_hash(ids) or result["common_manifest_sha256"] != checksum
                or result["status"] not in ("measured","inherited") or not REQUIRED[model] <= set(roles)):
            raise ValueError(f"Unmatched final control manifest or weights for {model}")
        if jpeg_hashes is None:
            jpeg_hashes = [plot.digest(Path(r["reference_image"])) for r in cohort]
        reference = bank(plot, result["reference_feature_path"], result["reference_archive_sha256"], ids, images=jpeg_hashes)
        if matrix_sha(reference[1]) != result["reference_array_sha256"]:
            raise ValueError("Changed final reference matrix")
        markers[model] = dict(path=plot.rel(marker),sha256=plot.digest(marker),status=result["status"],
                              reference_path=result["reference_feature_path"], reference_sha256=reference[0],
                              reference_array_sha256=result["reference_array_sha256"],
                              role_features={a:v["feature_sha256"] for a,v in roles.items()})
        for name, role in roles.items():
            features = bank(plot,role["feature_path"],role["feature_sha256"],ids)
            if not np.isclose(metrics.fid(features,reference), role["fid"], rtol=0, atol=1e-6):
                raise ValueError(f"Published final FID differs for {model}/{name}")
            timing = plot.ROOT / role["timing_source"]
            if (plot.digest(timing) != role["timing_sha256"] or len(role["samples"]) != 10
                    or plot.digest(plot.ROOT/role["source"]["path"]) != role["source"]["sha256"]):
                raise ValueError("Changed common native score or latency evidence")
            if result["status"] == "inherited":
                continue
            clock=dict(samples=role["samples"],median_seconds=role["median_seconds"])
            arm=plot.Arm(plot.ROOT/role["feature_path"],features[0],role["fid"],clock,
                         dict(gains=role["gains"],physical=role["physical"]),[name],
                         name,role["label"],STYLES.get(name,"other"))
            row=plot.development_row(model,PANEL,arm,len(ids),ids,checksum,steps,
                                     plot.ROOT/role["source"]["path"],timing,root/"protocol.json")
            rows.append(row)
    return markers


def publish(plot, metrics, rows, markers, output, styles, timing_only, paired=()):
    """Publish the four-panel endpoint only when all families have the same final population."""
    from plot_deployment_summary import STUDIES, draw

    if set(markers) != set(STEPS):
        return False
    pixart = plot.RESULTS/"pixart/masked_kv_final5000_v1"
    if not (pixart/"completion.json").is_file():
        return False
    end = plot.read(pixart/"completion.json")
    score = pixart/"confirmation.json"
    if end["status"] != "measured" or end["n"] != 5000 or end["confirmation_sha256"] != plot.digest(score):
        raise ValueError("Missing mandatory measured PixArt incumbents")
    manifest = plot.RESULTS/"fid_protocol/final5000.json"
    checksum = plot.digest(manifest)
    cohort = plot.read(manifest)
    ids = [r["id"] for r in cohort]
    pixart_scores = plot.read(score)
    jpeg_hashes = [plot.digest(Path(r["reference_image"])) for r in cohort]
    canonical = bank(plot, pixart/"ordinary/features/reference.npz", pixart_scores["feature_sha256"]["reference"], ids,
                     images=jpeg_hashes)
    canonical_sha = matrix_sha(canonical[1])
    # The K/V study supplies this exact reference bank, including its deletion groups for the interval.
    pixart_pairs = [d for d in paired if (d['model'],d['protocol'])==('pixart','pixart_masked_kv5000') and d['primary']]
    if (len(pixart_pairs)!=1 or pixart_pairs[0]['source_sha256']!=end['confirmation_sha256']
            or any(pixart_pairs[0][key]!=pixart_scores['feature_sha256'][pixart_scores['roles'][role]]
                   for role,key in [('fid','candidate_feature_sha256'),('svd32','control_feature_sha256')])):
        raise ValueError('Missing verified primary PixArt K/V contrast for the canonical reference')
    comparable = [r for r in rows if r["count"]==5000 and r["quality_manifest_sha256"]==checksum]
    anchors = bf16_anchors(plot,cohort,checksum,canonical,canonical_sha,metrics,comparable)
    import plot_sana_fused_final as fused
    import plot_sana_head_common as head
    fused.published_rows(plot,comparable)
    head.published_rows(plot,comparable)
    blend_closed = head.published_rows(plot,comparable,head.BLEND,paired,metrics)
    physical_head_closed = head.published_rows(plot,comparable,head.PHYSICAL,paired,metrics)
    channel_closed = head.published_rows(plot,comparable,head.CHANNEL,paired,metrics)
    midpoint_closed = head.published_rows(plot,comparable,head.MIDPOINT,paired)
    promotions = promoted_sources(plot, comparable)
    proofs = {m:{v for k,v in d["role_features"].items() if k in REQUIRED[m]} for m,d in markers.items()}
    proofs["pixart"] = {pixart_scores["feature_sha256"][pixart_scores["roles"][role]] for role in ("svd32","fid")}
    if any(not checks <= {r["feature_sha256"] for r in comparable if r["model"]==model}
           for model,checks in proofs.items()):
        raise ValueError("A declared native control is absent from the final table")
    chosen, sources = [], {}
    for r in comparable:
        x = bank(plot,r["feature_path"],r["feature_sha256"],ids)
        value = metrics.fid(x,canonical)
        chosen.append(dict(r,fid=value))
        key = "/".join([r["model"],r["protocol"],r["method"]])
        if key in sources:
            raise ValueError(f"Duplicate common final measurement {key}")
        sources[key]=dict(feature_path=r["feature_path"],feature_sha256=x[0],steps=r["steps"],
                          label=r["label"],median_seconds=r["seconds"],ordinary_fid=r["fid"],
                          common_reference_fid=value,timing_path=r["timing_source"],timing_sha256=r["timing_sha256"],
                          score_source=r["score_source"],score_sha256=r["score_sha256"])
    display = []
    canonical_paired = []
    context_paired = []
    sana_paired = []
    promoted_sana = {}
    dev_paired = []
    for model, priority in STUDIES.items():
        entries = [r for r in chosen if r["model"] == model]
        bf16 = [r for r in entries if r["style"]=="bf16"]
        if not entries:
            raise ValueError(f"Incomplete common final comparison for {model}")
        if model=='sana':
            sana_paired = fused.common_contrasts(plot,metrics,entries,paired,cohort,canonical[1],canonical_sha,bank)
            for protocol in head.SERIES:
                stats = head.common_stats(plot,metrics,entries,paired,cohort,canonical[1],canonical_sha,bank,protocol)
                if stats:
                    promoted_sana[protocol] = stats
            for r in entries:
                if r['protocol'] in promoted_sana:
                    low,high=promoted_sana[r['protocol']]['absolute'][r['method']]
                    r.update(fid_t95_lo=low,fid_t95_hi=high)
                    sources['/'.join([model,r['protocol'],r['method']])].update(fid_t95_lo=low,fid_t95_hi=high)
                if r['protocol'] in (*fused.TITLES,*head.SERIES):
                    source = sources['/'.join([model,r['protocol'],r['method']])]
                    source.update(selection_source=r['selection_source'], selection_sha256=r['selection_sha256'],
                                  parameters=json.loads(r['parameters_json']))
        if model=='flux_dev':
            import plot_flux_dev_physical as dev
            pairs=dev.physical_panels(entries,5000)
            if pairs:
                dev_paired=dev.common_contrasts(plot,metrics,pairs,paired,cohort,canonical[1],canonical_sha,bank)
                if not bf16:
                    display.extend(pairs)
                    continue
                entries = [*pairs,*bf16]
        if model=='flux':
            import plot_flux_terminal_final5000 as terminal
            import plot_flux_context_final5000 as context
            routed = [r for r in entries if r['protocol']==context.PANEL]
            if routed:
                context_paired = context.common_contrasts(plot,metrics,routed,paired,cohort,canonical[1],canonical_sha,bank)
                for r in routed:
                    item=sources['/'.join([model,r['protocol'],r['method']])]
                    item.update(selection_source=r['selection_source'],selection_sha256=r['selection_sha256'],
                                parameters=json.loads(r['parameters_json']))
            quartet = [r for r in entries if r['protocol']==terminal.PANEL]
            if quartet:
                canonical_paired = terminal.common_contrasts(plot,metrics,quartet,paired,cohort,canonical[1],
                                                             canonical_sha,bank)
                # Show all four from the same latency session. Every preceding result is still in sources.
                if not routed:
                    if not bf16:
                        display.extend(quartet)
                        continue
                    entries = [*quartet,*bf16]
        ranks = {k:i for i,k in enumerate(priority)}
        focus = promotions.get(model,{}).get('protocol')
        entries.sort(key=lambda r:(r["protocol"]!=focus,ranks.get(r["protocol"],len(ranks)),r["protocol"],r["method"]))
        if model=='sana':
            # Append new timing sessions after incumbents so earlier clocks retain their labels.
            entries.sort(key=lambda r: (r['protocol'] in fused.TITLES, r['protocol']==fused.REBUILT))
        entries.sort(key=lambda r:r['protocol']==BF16_PANEL)
        if model=='sana':
            session_order = {name:i for i,name in enumerate(head.SERIES,1)}
            entries.sort(key=lambda r:session_order.get(r['protocol'],0))
        seen = set()
        sessions = {}
        for r in entries:
            item = r["feature_sha256"]
            metadata = {}
            if model in PROMOTED or bf16 or model=='flux' and context_paired:
                # The same scored images may have a separate, freshly timed control in each study.
                clock = (r["timing_source"],r["timing_sha256"])
                item = (item,clock)
                tag = sessions.setdefault(clock, f"T{len(sessions)+1}")
                metadata = dict(common_timing_session=tag,source_protocol=r["protocol"])
                if model == "flux_dev" and r.get("trial_kind"):
                    metadata["label"] = r["trial_kind"] + " · " + r["label"]
                if (model=='sana' and r["protocol"]==focus and r["method"]==promotions[model]["candidate"]
                        and promotions[model]["gains"]==[1.,0.]):
                    metadata["label"]="FID-selected text K"
                sources["/".join([model,r["protocol"],r["method"]])].update(metadata)
            if item not in seen:
                seen.add(item)
                display.append(dict(r,protocol=PANEL,method=r["protocol"]+"/"+r["method"],**metadata))
    target=Path(output)/"common_final5000"
    target.mkdir(exist_ok=True)
    annotations = []
    for model,priority in STUDIES.items():
        if any(r["model"]==model and r["style"]=="bf16" for r in display):
            continue
        available = {r["protocol"] for r in comparable if r["model"]==model}
        annotation = next((v for protocol in priority for v in timing_only
                           if v["model"]==model and v["protocol"]==protocol and protocol in available), None)
        if annotation is None and model == "flux_dev":
            # The dev BF16 study times precisely the same 50-step recipe on the common timing prompts.
            observed = next((r for r in rows if (r["model"],r["method"],r["protocol"])==
                             ("flux_dev","bf16","confirmation") and r["count"]==256), None)
            if observed is not None:
                annotation = dict(model=model,protocol="confirmation",label="BF16 (256-image study)",
                                  calls=observed["calls"],seconds=observed["seconds"],source=observed["timing_source"],
                                  sha256=observed["timing_sha256"])
        if annotation is not None:
            annotations.append(dict(annotation,source_protocol=annotation["protocol"],protocol=PANEL))
    sana_schedule_pairs=[stats['paired'] for stats in promoted_sana.values()]
    draw(display,target,styles,timing_only=annotations,paired=pixart_pairs+canonical_paired+context_paired+dev_paired+sana_paired+sana_schedule_pairs,
         common_updates=promotions)
    result=dict(n=len(ids),manifest_sha256=checksum,ordered_ids_sha256=row_hash(ids),
                canonical_reference_path=plot.rel(pixart/"ordinary/features/reference.npz"),
                canonical_reference_archive_sha256=canonical[0],canonical_reference_array_sha256=canonical_sha,
                pixart_kv5000_primary=pixart_pairs[0],native_studies=markers,promoted_selections=promotions,points=sources,
                timing_only=annotations)
    if anchors:
        result["full_bf16_endpoints"] = anchors
    result.update(promoted_sana)
    if blend_closed:
        result[head.BLEND] = blend_closed
    if physical_head_closed:
        result[head.PHYSICAL] = physical_head_closed
    if channel_closed:
        result[head.CHANNEL] = channel_closed
    if midpoint_closed:
        result[head.MIDPOINT] = midpoint_closed
    if sana_paired:
        result["sana_fused5000_paired"] = sana_paired
    if dev_paired:
        result["dev_physical5000_paired"]=dev_paired
    if context_paired:
        result["flux_schnell_context5000_paired"] = context_paired
    if canonical_paired:
        result["flux_terminal5000_paired"] = canonical_paired
    atomic_write_text(target/"sources.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    return True
