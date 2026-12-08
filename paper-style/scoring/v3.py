"""Score the editable numbered body-object profile, retaining v1 and v2 results."""

import collections
import json
import re
import statistics
from pathlib import Path

import pymupdf

from scoring.extract import callout_ids, extract
from scoring.score import sha
from scoring.v3_geometry import audit_objects, source_objects

DEFAULT_PROFILE = Path(__file__).with_name("v3_profile.json")
GROUPS = ("rhetoric", "visuals", "structure", "language", "backmatter")


def read_profile(path):
    cfg = json.loads(Path(path).read_text())
    weights = cfg["axis_weights"]
    visual = cfg["visual_points"]
    layout = cfg["layout_points"]
    if (
        set(weights) != set(GROUPS)
        or sum(weights.values()) != 100
        or sum(visual.values()) != weights["visuals"]
        or sum(layout.values()) != visual["layout"]
        or any(v <= 0 for d in (weights, visual, layout) for v in d.values())
    ):
        raise ValueError(
            "All axis/subgroup weights must be positive and sum to their parent."
        )
    seen = set()
    for slot in cfg["slots"]:
        key = slot["id"]
        kind = slot["kind"]
        n = slot["number"]
        if (
            kind not in ("figure", "table")
            or n <= 0
            or key != ("F" if kind == "figure" else "T") + str(n)
            or key in seen
            or slot["span"] not in ("single", "double")
            or not slot["checks"]
        ):
            raise ValueError(f"Invalid slot {key}")
        seen.add(key)
        for check in slot["checks"]:
            keys = check["keys"]
            if not keys or check["mode"] not in ("shape", "all"):
                raise ValueError(f"Invalid check in {key}")
            if check["mode"] == "all":
                for k in keys:
                    re.compile(cfg["purpose_terms"][k], re.I)
    return cfg


def gate(statuses):
    statuses = list(statuses)
    if "fail" in statuses:
        return "fail"
    return "pass" if statuses and all(s == "pass" for s in statuses) else "unresolved"


def grade(statuses):
    statuses = list(statuses)
    return {
        "fraction": statuses.count("pass") / len(statuses),
        "coverage": 1 - statuses.count("unresolved") / len(statuses),
        "status": gate(statuses),
        "checks": len(statuses),
    }


def layout_audit(cfg, objects, reliable, declared):
    indexed = collections.defaultdict(list)
    for obj in objects:
        indexed[obj["kind"], obj["number"]].append(obj)
    counts = []
    quotas = []
    slots = []
    extras = []
    for kind in ("figure", "table"):
        required = [r for r in cfg["slots"] if r["kind"] == kind]
        obs = [r for r in objects if r["kind"] == kind]
        missing_from_pdf = sorted(
            n
            for (k, n), src in declared.items()
            if k == kind and src.get("reliable_number") and (k, n) not in indexed
        )
        unpaired = sum(
            k == kind and not src.get("reliable_number")
            for (k, _), src in declared.items()
        )
        source_count = sum(k == kind for k, _ in declared)
        basis = (
            reliable
            and not missing_from_pdf
            and not (unpaired and source_count > len(obs))
        )
        status = (
            ("pass" if len(obs) == len(required) else "fail") if basis else "unresolved"
        )
        counts.append(
            {
                "kind": kind,
                "target": len(required),
                "observed": len(obs),
                "source_only_numbers": missing_from_pdf,
                "unpaired_source_floats": unpaired,
                "status": status,
            }
        )
        for span in ("single", "double"):
            target = sum(s["span"] == span for s in required)
            known = sum(o["span"] == span for o in obs)
            unknown = sum(o["span"] is None for o in obs)
            if not basis:
                status = "unresolved"
            elif known > target or known + unknown < target:
                status = "fail"
            elif unknown:
                status = "unresolved"
            else:
                status = "pass"
            quotas.append(
                {
                    "kind": kind,
                    "span": span,
                    "target": target,
                    "verified": known,
                    "unresolved_objects": unknown,
                    "status": status,
                }
            )
        valid = {r["number"] for r in required}
        extras.extend([o for o in obs if o["number"] not in valid])
    for s in cfg["slots"]:
        key = (s["kind"], s["number"])
        pool = indexed[key]
        obj = pool[0] if len(pool) == 1 else None
        if not pool:
            state = (
                "source_only"
                if declared.get(key, {}).get("reliable_number")
                else ("missing" if reliable else "unresolved")
            )
        elif len(pool) > 1:
            state = "duplicate_number"
        elif obj.get("conflict"):
            state = "source_pdf_conflict"
        elif obj["span"] is None:
            state = "unresolved"
        else:
            state = "correct" if obj["span"] == s["span"] else "wrong_span"
        st = (
            "pass"
            if state == "correct"
            else (
                "fail"
                if state in ("missing", "duplicate_number", "wrong_span")
                else "unresolved"
            )
        )
        slots.append(
            {
                "id": s["id"],
                "kind": s["kind"],
                "number": s["number"],
                "expected_span": s["span"],
                "observed_span": obj["span"] if obj else None,
                "layout_state": state,
                "layout_status": st,
                "object": obj,
                "occurrences": pool if len(pool) > 1 else [],
            }
        )
    groups = {
        "counts": grade(r["status"] for r in counts),
        "width_totals": grade(r["status"] for r in quotas),
        "numbered_slots": grade(r["layout_status"] for r in slots),
    }
    status = gate(d["status"] for d in groups.values())
    weights = cfg["layout_points"]
    denom = sum(weights.values())
    return {
        "status": status,
        "counts": counts,
        "width_totals": quotas,
        "components": groups,
        "slots": slots,
        "unexpected_objects": extras,
        "fraction": sum(weights[k] * v["fraction"] for k, v in groups.items()) / denom,
        "coverage": sum(weights[k] * v["coverage"] for k, v in groups.items()) / denom,
    }


def mentions(ex):
    by_object = {}
    for p in ex["section_rhetoric"]:
        if p["scope"] not in ("body", "abs", "abstract", "front"):
            continue
        for s in p["sentences"]:
            for kind, n in callout_ids(s["text"]):
                k = (kind, int(n))
                candidate = {
                    "page": s["location"]["page"],
                    "box": s["location"].get("box"),
                    "text": s["text"],
                }
                if k not in by_object:
                    by_object[k] = candidate
    return by_object


NUM = re.compile(r"^[-+−]?\d+(?:[.,]\d+)?%?$")


def monotone_x(words, box):
    # Look near the plotting baseline. Zero and decimal labels share the same
    # extraction line on common vector plotters even when every tick is a block.
    lines = collections.defaultdict(list)
    x0, y0, x1, y1 = box
    for w in words:
        token = w[4].strip()
        x = (w[0] + w[2]) / 2
        y = (w[1] + w[3]) / 2
        if y < y0 + 0.57 * (y1 - y0) or not NUM.fullmatch(token):
            continue
        lines[round(y / 3)].append(
            (x, float(token.replace("−", "-").replace(",", ".").strip("%")), token)
        )
    for values in lines.values():
        values.sort()
        seq = []
        for v in values:
            if seq and (v[1] <= seq[-1][1] or v[0] - seq[-1][0] < 3):
                seq = []
            seq.append(v)
            if len(seq) >= 3 and seq[-1][0] - seq[0][0] > 0.18 * (x1 - x0):
                return [s[2] for s in seq]
    return None


def panel_pair(words, box):
    x0, y0, x1, y1 = box
    marks = collections.defaultdict(list)
    for w in words:
        if re.fullmatch(r"\([a-d]\)", w[4], re.I):
            marks[w[4].lower()].append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    for a in marks["(a)"]:
        for b in marks["(b)"]:
            # Either aligned row or aligned column. Physical scale refers to
            # this figure, never prose or another figure on the same page.
            if (
                b[0] - a[0] > 0.22 * (x1 - x0) and abs(b[1] - a[1]) < 0.13 * (y1 - y0)
            ) or (
                b[1] - a[1] > 0.22 * (y1 - y0) and abs(b[0] - a[0]) < 0.13 * (x1 - x0)
            ):
                return {
                    "markers": ["(a)", "(b)"],
                    "centers_pt": [[round(z, 2) for z in m] for m in (a, b)],
                }
    return None


def shape_signals(pg, obj, interior, f):
    box = obj.get("bbox")
    signal = {}
    if not box:
        return "", signal
    region = pymupdf.Rect(box)
    words = pg.get_text("words", clip=region)
    text = " ".join(w[4] for w in words)
    if obj["kind"] == "figure":
        strokes = f.get("strokes", {})
        nums = f.get("numeric_labels", 0)
        axis = strokes.get("axis_pair_detected")
        lines = strokes.get("qualifying_open_paths", 0)
        if (axis or f.get("family") == "quantitative") and nums >= 3:
            signal["quantitative"] = {
                "numeric_labels": nums,
                "paired_axes": axis,
                "family": f.get("family"),
            }
        if f.get("family") == "mechanism" and lines >= 2 and len(words) >= 4:
            signal["connected_mechanism"] = {
                "candidate_vector_paths": lines,
                "native_label_words": len(words),
            }
        for k, v in [
            ("ordered_horizontal_levels", monotone_x(words, box)),
            ("aligned_panels", panel_pair(words, box)),
        ]:
            if v:
                signal[k] = v
    else:
        rows = interior.get("first_column_entries") or []
        named = sorted({r for r in rows if re.search(r"[A-Za-z]{2}", r)})
        n = interior.get("data_rows_with_digits") or 0
        cols = interior.get("leaf_columns_consensus") or 0
        head = interior.get("header_lines") or []
        if n >= 2:
            signal["multiple_rows"] = {
                "digit_bearing_rows": n,
                "first_column_entries": rows[:8],
            }
        if len(named) >= 2:
            signal["named_rows"] = {"distinct_first_column_entries": named[:8]}
        if cols >= 3:
            signal["numeric_columns"] = {"leaf_columns_inferred": cols, "header": head}
        if len(named) >= 2:
            signal["named_settings"] = {"distinct_first_column_entries": named[:8]}
        elif (
            len(head) > 0
            and cols >= 3
            and re.search(
                r"\b(?:stable|shifted|clean|perturbed|natural|synthetic|train|test)\b",
                str(head),
                re.I,
            )
        ):
            signal["named_settings"] = {"header": head, "leaf_columns_inferred": cols}
        nums = [
            float(r.strip().rstrip("%"))
            for r in rows
            if NUM.fullmatch(r.strip()) and "," not in r and "−" not in r
        ]
        if len(nums) >= 3 and (
            all(a < b for a, b in zip(nums, nums[1:]))
            or all(a > b for a, b in zip(nums, nums[1:]))
        ):
            signal["ordered_row_levels"] = nums
        vals = re.findall(
            r"(?:[±]|\+/-)\s*\d+(?:\.\d+)?|\(\s*\d+(?:\.\d+)?\s*\)|\[\s*[-−\d.]+\s*[,;–]\s*[-−\d.]+\s*\]",
            text,
        )
        if n >= 2 and len(vals) >= 2:
            signal["uncertainty_values"] = {
                "values_printed": vals[:5],
                "digit_bearing_rows": n,
            }
    return text, signal


def feature_evidence(check, sources, physical, regexes):
    witnesses = []
    keys = check["keys"]
    if check["mode"] == "shape":
        for k in keys:
            if k in physical:
                witnesses.append(
                    {"feature": k, "source": "printed_artwork", "detail": physical[k]}
                )
    else:
        for k in keys:
            for label, text in sources.items():
                if m := regexes[k].search(text):
                    lo = max(0, m.start() - 28)
                    hi = min(len(text), m.end() + 31)
                    witnesses.append(
                        {"feature": k, "source": label, "quote": text[lo:hi]}
                    )
                    break
    return {
        "label": check["label"],
        "mode": check["mode"],
        "supported": len(witnesses) == len(keys),
        "observed_features": len(witnesses),
        "expected_features": len(keys),
        "evidence": witnesses,
    }


def purposes(pdf, cfg, layout, ex, figures):
    raw = {(o["type"], o["num"]): o for o in ex["objects"]}
    fm = {str(f["number"]): f for f in figures["figures"]}
    refs = mentions(ex)
    patterns = {k: re.compile(v, re.I) for k, v in cfg["purpose_terms"].items()}
    slots = []
    with pymupdf.open(pdf) as doc:
        for spec, actual in zip(cfg["slots"], layout["slots"]):
            obj = actual["object"]
            checks = []
            cap = ""
            art = ""
            first = None
            if obj:
                interior = (
                    raw.get((spec["kind"], str(spec["number"])), {}).get("interior")
                    or {}
                )
                first = refs.get((spec["kind"], spec["number"])) or obj.get(
                    "first_mention"
                )
                cap = obj.get("caption") or ""
                art, physical = shape_signals(
                    doc[obj["page"] - 1], obj, interior, fm.get(str(spec["number"]), {})
                )
                sources = {
                    "caption": cap,
                    "first_mention": (first or {}).get("text", ""),
                    "artwork_text": art,
                }
                checks = [
                    feature_evidence(c, sources, physical, patterns)
                    for c in spec["checks"]
                ]
            hits = sum(c["supported"] for c in checks)
            fraction = hits / len(spec["checks"])
            state = (
                "supported"
                if checks and hits == len(checks)
                else "partial"
                if hits
                else "missing"
                if actual["layout_state"] == "missing"
                else "unresolved"
            )
            slots.append(
                {
                    "id": spec["id"],
                    "page": obj["page"] if obj else None,
                    "role": spec["role"],
                    "instruction": spec["instruction"],
                    "support_status": state,
                    "support_fraction": fraction,
                    "role_semantically_verified": False,
                    "caption": cap,
                    "first_mention": first,
                    "artwork_text": art[:500],
                    "checks": checks,
                    "unsupported_checks": [
                        c["label"] for c in checks if not c["supported"]
                    ]
                    if checks
                    else [c["label"] for c in spec["checks"]],
                }
            )
    return slots


def presentation(old, cfg):
    excluded = set(cfg["replaced_legacy_terms"])
    rows = [
        r
        for r in old["measurements"]
        if r["axis"] == "visuals" and r["id"] not in excluded
    ]
    possible = sum(r["within_axis_mass"] for r in rows)
    observed = [r for r in rows if r["score"] is not None]
    mass = sum(r["within_axis_mass"] for r in observed)
    return {
        "score": sum(r["score"] * r["within_axis_mass"] for r in observed) / mass
        if mass
        else None,
        "coverage": mass / possible if possible else 0,
        "applied_ids": [r["id"] for r in rows],
        "replaced_legacy_terms": sorted(excluded),
    }


def compile_report(pdf, profile_path, old, fig, tex=None):
    cfg = read_profile(profile_path)
    ex = extract(pdf)
    objs = audit_objects(pdf, tex=tex, extracted=ex)
    reliable = old["body_words_detected"] >= 300 and len(ex["sections"]) >= 2
    doc_layout = layout_audit(cfg, objs, reliable, source_objects(tex))
    pu = purposes(pdf, cfg, doc_layout, ex, fig)
    pres = presentation(old, cfg)
    wp = cfg["visual_points"]
    weights = cfg["axis_weights"]
    pc = sum(r["support_fraction"] for r in pu) / len(pu)
    parts = {
        "layout": {
            "score": doc_layout["fraction"] * 100,
            "coverage": doc_layout["coverage"],
        },
        "purpose": {
            "score": pc * 100,
            "coverage": sum(r["support_status"] in ("supported", "partial") for r in pu)
            / len(pu),
        },
        "published_presentation": pres,
        "appearance": {
            "score": fig["appearance_score"]
            if fig["v2_coverage_gate_passed"]
            else None,
            "coverage": statistics.mean(fig["per_group_coverage"].values())
            if fig["v2_coverage_gate_passed"]
            else 0,
            "reference": "figures.json",
        },
    }
    mass = sum(v for k, v in wp.items() if parts[k]["score"] is not None)
    visual_score = (
        sum(wp[k] * r["score"] for k, r in parts.items() if r["score"] is not None)
        / mass
    )
    vc = sum(wp[k] * r["coverage"] for k, r in parts.items()) / sum(wp.values())
    axes = {
        key: {"score": v["score"], "coverage": v["coverage"], "weight": weights[key]}
        for key, v in old["axes"].items()
    }
    axes["visuals"] = {
        "score": round(visual_score, 4),
        "coverage": round(vc, 5),
        "weight": weights["visuals"],
    }
    av = sum(v["weight"] for v in axes.values() if v["score"] is not None)
    coverage = sum(v["coverage"] * v["weight"] for v in axes.values()) / 100
    score = (
        round(
            sum(
                v["score"] * v["weight"]
                for v in axes.values()
                if v["score"] is not None
            )
            / av,
            2,
        )
        if av and old["body_words_detected"] >= 300 and coverage >= 0.55
        else None
    )
    return {
        "version": 3,
        "profile": cfg["id"],
        "profile_sha256": sha(profile_path),
        "pdf_sha256": old["pdf_sha256"],
        "baseline_rules_sha256": old["frozen_sha256"],
        "figure_profile_sha256": fig["appearance_profile_sha256"],
        "score": score,
        "coverage": round(coverage, 5),
        "axes": axes,
        "layout_status": doc_layout["status"],
        "purpose_status_counts": dict(
            collections.Counter(r["support_status"] for r in pu)
        ),
        "semantic_status": "evidence proxies only; inspect the cited PDF objects to confirm scientific meaning",
        "visual_components": parts,
        "visual_component_points": wp,
        "layout": doc_layout,
        "purposes": pu,
    }


def markdown(report):
    def fmt(n):
        return "—" if n is None else f"{n:.2f}"

    span = {"single": "单栏", "double": "通栏", None: "未确认"}
    labels = {
        "correct": "符合",
        "wrong_span": "栏宽不符",
        "missing": "缺对象",
        "duplicate_number": "重复编号",
        "source_only": "仅源文件找到",
        "source_pdf_conflict": "版面与源文件冲突",
        "unresolved": "证据不足",
    }
    roles = {
        "supported": "线索完整",
        "partial": "部分线索",
        "unresolved": "未辨清",
        "missing": "缺对象",
    }
    li = [
        "# v3 固定图表模板评分",
        "",
        f"**{fmt(report['score'])} / 100**，有效覆盖 {report['coverage']:.1%}。正文图表硬约束为 **{report['layout_status']}**。分数衡量编辑匹配度，硬约束单列。",
        "",
        "| 正文对象 | 目标 | 实际定位 | 核验 |",
        "|---|---:|---:|---|",
    ]
    for r in report["layout"]["counts"]:
        li.append(f"| {r['kind']} | {r['target']} | {r['observed']} | {r['status']} |")
    for r in report["layout"]["width_totals"]:
        li.append(
            f"| {r['kind']} · {span[r['span']]} | {r['target']} | {r['verified']} | {r['status']} |"
        )
    li += [
        "",
        "| 槽位 | 物理页 | 要求 → 实测 | 几何核验 | 用途证据 | 还需核对 |",
        "|---|---:|---|---|---|---|",
    ]
    for slot, purpose in zip(report["layout"]["slots"], report["purposes"]):
        missing = "，".join(purpose["unsupported_checks"]) or "对照原图区确认科学含义"
        li.append(
            f"| {slot['id']} · {purpose['role']} | {purpose['page'] or '—'} | {span[slot['expected_span']]} → {span[slot['observed_span']]} | {labels[slot['layout_state']]} | {roles[purpose['support_status']]} | {missing} |"
        )
    li += [
        "",
        "用途栏核对题注、第一次正文引用和图表内的信号。图面与内容的证据片段及坐标在同名 JSON 中。完整的自动线索仍需结合坐标轴、结果及实验条件阅读。",
        "",
        "| 图表维度项目 | 满额权重 | 此稿得分 |",
        "|---|---:|---:|",
    ]
    for k, name in [
        ("layout", "数目与实际栏宽"),
        ("purpose", "逐号用途的证据"),
        ("published_presentation", "兼容的原页面与题注指标"),
        ("appearance", "图内字色线条"),
    ]:
        li.append(
            f"| {name} | {report['visual_component_points'][k]} | {fmt(report['visual_components'][k]['score'])} |"
        )
    return "\n".join(li) + "\n"
