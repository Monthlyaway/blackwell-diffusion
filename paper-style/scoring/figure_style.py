"""Calibrate / score printed diagram and chart appearance with the prior score intact."""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scoring.figure_measure import manuscript, measure  # noqa: E402
from scoring.score import (  # noqa: E402
    DEFAULT_FREEZE,
    score as original_score,
    save,
    sha,
    short_ref,
    read,
)

OUT = ROOT / "scoring/figure-style"
DEFAULT = OUT / "profile.json"
EVIDENCE = ROOT / "template/evidence"
GROUPS = {
    "palette": ("chromatic_share", "color_count"),
    "typography": ("font_size_pt", "dominant_family"),
    "strokes": ("axis_rule_pt", "series_stroke_pt", "diagram_line_pt"),
}
FLOORS = {
    "chromatic_share": 0.1,
    "color_count": 1,
    "font_size_pt": 1.0,
    "axis_rule_pt": 0.14,
    "series_stroke_pt": 0.22,
    "diagram_line_pt": 0.18,
}
LABELS = {
    "chromatic_share": "有彩色墨迹占比",
    "color_count": "主要有彩色色相组数",
    "font_size_pt": "图中文字中位字号 (pt)",
    "dominant_family": "主要西文字体类别",
    "axis_rule_pt": "轴／网格等长直导线中位宽 (pt)",
    "series_stroke_pt": "候选数据笔画中位宽 (pt)",
    "diagram_line_pt": "机制图开放笔画中位宽 (pt)",
}
FAMILIES = ("quantitative", "mechanism")
SPLIT_MIN = 5


def resolve_family(s):
    t = str(s or "").lower()
    if "mixed" in t:
        return "mixed"
    if any(
        w in t
        for w in (
            "mechanism",
            "architec",
            "diagram",
            "schematic",
            "workflow",
            "method schematic",
            "流程",
            "机制",
            "架构",
        )
    ):
        return "mechanism"
    if any(
        w in t
        for w in (
            "quantit",
            "plot",
            "chart",
            "line",
            "scatter",
            "histogram",
            "bar",
            "curve",
            "heatmap",
            "定量",
        )
    ):
        return "quantitative"
    if any(
        w in t
        for w in (
            "qualitative",
            "sample images",
            "example image",
            "qualitative image",
            "定性",
        )
    ):
        return "qualitative"
    return None


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def labels_from_files(paths):
    labels = {}
    for path in paths:
        if not path.is_file():
            continue
        for r in table(path):
            key = r.get("id") or r.get("slug") or r.get("paper")
            num = r.get("figure") or r.get("number") or r.get("figure_number")
            cat = resolve_family(
                r.get("visual_family")
                or r.get("family")
                or r.get("type_family")
                or r.get("form")
                or r.get("visual_type")
            )
            if key and num and cat:
                labels[key, str(num)] = cat
    return labels


def bounds(layout, labels):
    cases = collections.defaultdict(list)
    for r in table(layout):
        if r["type"] != "figure" or r.get("part", "body") != "body":
            continue
        key = r["id"], r["number"]
        method = r["method"]
        box = json.loads(r["body_bbox"]) if r["body_bbox"] else None
        # A prose-bounded window can contain an earlier chart or notes. Keep the
        # figure in the denominator and use native placed artwork when possible.
        if not box or (method == "neighboring printed prose" and not r.get("check")):
            box = None
        cases[key[0]].append(
            {
                "number": key[1],
                "page": int(r["page"]),
                "box": box,
                "span": r["span"],
                "family": labels.get(key),
                "origin": method,
            }
        )
    return cases


def code_hashes():
    return {
        p.name: sha(p) for p in [Path(__file__), ROOT / "scoring/figure_measure.py"]
    }


def weighted_quantile(entries, q):
    # Each contributing paper receives equal total mass. Points within each
    # paper share its mass, including figures with multiple colocated panels.
    entries = sorted(entries, key=lambda e: e[0])
    total = sum(w for _, w in entries)
    cum = 0
    for v, w in entries:
        cum += w
        if cum + 1e-12 >= total * q:
            return round(float(v), 5)
    return round(float(entries[-1][0]), 5)


def learn(by_paper):
    out = {}
    for family in FAMILIES:
        family_cases = {
            k: [row for row in rows if row.get("family") == family]
            for k, rows in by_paper.items()
        }
        stats = {}
        for key in (k for grp in GROUPS.values() for k in grp):
            observed = {
                p: [f["values"][key] for f in cases if f["values"].get(key) is not None]
                for p, cases in family_cases.items()
            }
            observed = {p: v for p, v in observed.items() if v}
            n = sum(map(len, observed.values()))
            n_paper = len(observed)
            r = {"n_figures": n, "n_papers": n_paper, "eligible": n_paper >= SPLIT_MIN}
            if observed:
                entries = [
                    (v, 1 / len(vals)) for vals in observed.values() for v in vals
                ]
                if key == "dominant_family":
                    cat = collections.Counter()
                    for val, weight in entries:
                        cat[val] += weight / n_paper
                    r["paper_weighted_prevalence"] = {
                        k: round(v, 5) for k, v in cat.most_common()
                    }
                    r["eligible"] = n_paper >= 10 and max(cat.values()) >= 0.75
                else:
                    r["q10"], r["q25"], r["median"], r["q75"], r["q90"] = [
                        weighted_quantile(entries, q)
                        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                    ]
            stats[key] = r
        out[family] = stats
    return out


def calibrate(manifest, layout, extra_labels, path):
    ref = read(manifest)
    papers = [p for p in ref["papers"] if p["split"] == "train"]
    refs = [
        EVIDENCE / "figure-metrics.csv",
        EVIDENCE / "figure-family-audit.csv",
        *extra_labels,
    ]
    evidence_paths = [manifest, layout, *[p for p in refs if p.is_file()]]
    evidence_sha = {short_ref(p): sha(p) for p in evidence_paths}
    labs = labels_from_files(refs)
    boxes = bounds(layout, labs)
    by_paper = {}
    pdfs = {}
    counts = {}
    for p in papers:
        fn = ROOT / p["pdf"]
        numeric = manuscript(fn, boxes.get(p["id"], []))
        pdfs[p["id"]] = sha(fn)
        # Membership of the independent inventory sets the training denominator.
        # Reject stray captions, even if the anonymous-paper parser noticed them.
        members = {str(r["number"]) for r in boxes.get(p["id"], [])}
        rows = [x for x in numeric["figures"] if x["number"] in members]
        counts[p["id"]] = {
            "inventory": len(members),
            "measured": sum(bool(x.get("values")) for x in rows),
        }
        by_paper[p["id"]] = rows
    if {short_ref(p): sha(p) for p in evidence_paths} != evidence_sha:
        raise ValueError("Reference evidence changed during calibration")
    review = collections.Counter(
        (f["family"], f["auto_family"])
        for rows in by_paper.values()
        for f in rows
        if f.get("class_evidence") == "reviewed visual family"
    )
    auto_support = {}
    for family in FAMILIES:
        predicted = [
            (key, f)
            for key, rows in by_paper.items()
            for f in rows
            if f.get("class_evidence") == "reviewed visual family"
            and f["auto_family"] == family
        ]
        correct = sum(f["family"] == family for _, f in predicted)
        n = len(predicted)
        docs = len({key for key, _ in predicted})
        auto_support[family] = {
            "reviewed_predictions": n,
            "correct": correct,
            "n_papers": docs,
            "eligible": docs >= 5 and n > 0 and correct / n >= 0.75,
        }
    training = {
        "auto_class_gate": auto_support,
        "reference_files": evidence_sha,
        "checked_classification": [
            {"reviewed": k[0], "inferred": k[1], "n_figures": v}
            for k, v in sorted(review.items())
        ],
        "protocol": "30 locked train papers; empirical print measurements stratified by visual family; equal weight per paper then per eligible figure. No outcome, version, or blind preference labels.",
        "cohort": list(pdfs),
        "pdf_sha256": pdfs,
        "inventory_coverage": counts,
        "fit": learn(by_paper),
        "source_hashes": code_hashes(),
        "inventory_sha256": sha(layout),
        "label_sources": {short_ref(p): sha(p) for p in refs if p.exists()},
        "calibration_manifest_sha256": sha(manifest),
        "minimum_papers": SPLIT_MIN,
        "target_band": "empirical central 80%, paper weighted. Numerical score outside band = 100/(1+distance/max(training IQR, metric resolution)). A rare font family is penalized only with >=10 supporting papers and >=75% cross-paper consensus.",
        "sampling": "Each numbered figure contributes one object. Insets, axes and panels can each carry multiple semantics. Caption class is only a fallback.",
    }
    save(path, training)
    # A concise training record provides actual values, coordinates and native
    # provenance without redistributing repeated manuscript paragraphs.
    record = {
        k: [
            {
                n: f[n]
                for n in (
                    "number",
                    "page",
                    "span",
                    "bbox_source",
                    "family",
                    "class_evidence",
                    "auto_family",
                    "body_box",
                    "values",
                    "font",
                    "palette",
                    "strokes",
                )
                if n in f
            }
            for f in rows
        ]
        for k, rows in by_paper.items()
    }
    save(path.parent / "reference-figures.json", record)
    return training


def score_field(k, value, rs):
    if value is None:
        return None, "unobserved"
    if not rs["eligible"]:
        return None, "too_few_reference_papers_or_no_consensus"
    if k == "dominant_family":
        # <10% support carries a soft penalty only in cohorts with consensus.
        support = rs["paper_weighted_prevalence"].get(value, 0)
        return round(50 + 50 * min(1, support / 0.10), 2), "class_prevalence"
    outside = max(0, rs["q10"] - value, value - rs["q90"])
    return round(
        100 / (1 + outside / max(rs["q75"] - rs["q25"], FLOORS[k])), 2
    ), "empirical_range"


def rate_figure(fig, profile):
    family = fig.get("family", "unknown")
    if family not in FAMILIES or not fig.get("values"):
        return {
            **fig,
            "score": None,
            "reason": "unresolved artwork bounds or non-comparable family",
            "coverage": 0,
            "components": {},
        }
    if (
        fig.get("class_evidence") != "reviewed visual family"
        and not profile["auto_class_gate"][family]["eligible"]
    ):
        return {
            **fig,
            "score": None,
            "reason": "automatic family assignment has insufficient reviewed support; with a verified category use --bounds or --family",
            "coverage": 0,
            "components": {},
        }
    fields = {}
    group_scores = {}
    raw = fig["values"]
    for grp, keys in GROUPS.items():
        if grp == "strokes":
            keys = (
                ("axis_rule_pt", "series_stroke_pt")
                if family == "quantitative"
                else ("diagram_line_pt",)
            )
        scores = []
        for k in keys:
            rs = profile["fit"][family][k]
            obs = raw.get(k)
            points, stat = score_field(k, obs, rs)
            fields[k] = {
                "value": obs,
                "score": points,
                "status": stat,
                "n_reference_papers": rs["n_papers"],
                "n_reference_figures": rs["n_figures"],
                "reference": rs.get("paper_weighted_prevalence")
                if k == "dominant_family"
                else [rs.get("q10"), rs.get("q90")],
                "label": LABELS[k],
            }
            if points is not None:
                scores.append(points)
        if scores:
            group_scores[grp] = round(statistics.mean(scores), 3)
    return {
        **fig,
        "components": fields,
        "group_scores": group_scores,
        "coverage": round(len(group_scores) / 3, 4),
        "score": round(statistics.mean(group_scores.values()), 2)
        if len(group_scores) >= 2
        else None,
        "reason": None
        if len(group_scores) >= 2
        else "fewer than two independently observable style groups",
    }


def load_profile(path):
    p = read(path)
    if p["source_hashes"] != code_hashes():
        raise ValueError(
            "New visual scorer differs from calibrated code; rerun calibrate or restore the exact source."
        )
    return p


def within_paper(figures):
    comparable = [
        item
        for item in figures
        if item.get("family") == "quantitative" and item.get("values")
    ]
    vals = collections.defaultdict(list)
    gray_pairs = 0
    for a, b in itertools.combinations(comparable, 2):
        x, y = a["values"], b["values"]
        if x.get("dominant_family") and y.get("dominant_family"):
            vals["same_font_family_fraction"].append(
                float(x["dominant_family"] == y["dominant_family"])
            )
        if x.get("font_size_pt") is not None and y.get("font_size_pt") is not None:
            vals["label_size_absolute_difference_pt"].append(
                abs(x["font_size_pt"] - y["font_size_pt"])
            )
        if x.get("axis_rule_pt") is not None and y.get("axis_rule_pt") is not None:
            vals["guide_width_absolute_difference_pt"].append(
                abs(x["axis_rule_pt"] - y["axis_rule_pt"])
            )
        if (
            a["palette"].get("ink_pixels", 0) >= 75
            and b["palette"].get("ink_pixels", 0) >= 75
        ):
            h1 = {row["hue"] for row in a["palette"].get("dominant_hues", [])}
            h2 = {row["hue"] for row in b["palette"].get("dominant_hues", [])}
            if h1 or h2:
                vals["dominant_hues_jaccard"].append(len(h1 & h2) / len(h1 | h2))
            else:
                gray_pairs += 1
    summary = {}
    for key in [
        "same_font_family_fraction",
        "label_size_absolute_difference_pt",
        "guide_width_absolute_difference_pt",
        "dominant_hues_jaccard",
    ]:
        seq = vals[key]
        summary[key] = {
            "n_pairs": len(seq),
            "mean": round(statistics.mean(seq), 4) if seq else None,
        }
    return {
        "quantitative_figures": len(comparable),
        "n_all_pairs": len(comparable) * (len(comparable) - 1) // 2,
        "both_achromatic_pairs_excluded_from_jaccard": gray_pairs,
        "descriptive_only": True,
        "pair_metrics": summary,
    }


def paper_report(pdf, profile_path, legacy=None, overrides=None):
    profile = load_profile(profile_path)
    orig = read(legacy) if legacy else original_score(pdf, DEFAULT_FREEZE)
    if orig["pdf_sha256"] != sha(pdf) or orig["frozen_sha256"] != sha(DEFAULT_FREEZE):
        raise ValueError("Legacy report does not match the PDF and its freeze")
    props = manuscript(pdf, overrides)
    figs = [rate_figure(f, profile) for f in props["figures"]]
    valid = [f for f in figs if f["score"] is not None]
    cover = len(valid) / len(figs) if figs else 0
    appearance = (
        round(statistics.mean(r["score"] for r in valid), 2)
        if cover >= 0.5 and valid
        else None
    )
    group_coverage = {
        g: round(sum(g in f.get("group_scores", {}) for f in figs) / len(figs), 4)
        if figs
        else 0
        for g in GROUPS
    }
    reliable = (
        cover >= 0.60
        and min(group_coverage.values(), default=0) >= 0.5
        and statistics.mean(group_coverage.values()) >= 2 / 3
    )
    prev = orig["axes"]["visuals"]["score"]
    new = (
        round((prev + appearance) / 2, 2)
        if appearance is not None and prev is not None and reliable
        else None
    )
    # The v1 score renormalizes only when an entire axis is missing. Carry the
    # same denominator into this optional v2 calculation.
    denom = sum(a["weight"] for a in orig["axes"].values() if a["score"] is not None)
    total = (
        round(
            orig["score"] + orig["axes"]["visuals"]["weight"] * (new - prev) / denom, 2
        )
        if orig["score"] is not None and new is not None and denom
        else None
    )
    return {
        "pdf": short_ref(pdf),
        "pdf_sha256": orig["pdf_sha256"],
        "original_profile_sha256": orig["frozen_sha256"],
        "appearance_profile_sha256": sha(profile_path),
        "figure_count": len(figs),
        "double_count": sum(f["span"] == "double" for f in figs),
        "family_counts": dict(
            collections.Counter(f.get("family", "unknown") for f in figs)
        ),
        "scored_figures": len(valid),
        "per_group_coverage": group_coverage,
        "v2_coverage_gate_passed": reliable,
        "within_paper_consistency": within_paper(figs),
        "v2_weighting": "editorial default: 50% of the original 25% visual axis retained, 50% of that axis for appearance; overall total withheld if <60% figures scoreable, any style group covers <50% of all figures, or average group coverage <2/3.",
        "coverage": round(cover, 4),
        "v1_original_total": orig["score"],
        "v1_original_visual": prev,
        "appearance_score": appearance,
        "v2_visual": new,
        "v2_optional_total": total,
        "figures": figs,
    }


def print_report(report, path):
    save(path, report)
    rows = [
        "# 图面风格评分",
        "",
        f"可量 {report['scored_figures']}/{report['figure_count']} 张；原综合分 {report['v1_original_total']}，新增图面分 {report['appearance_score']}，采用新版视觉权重后的综合分 {report['v2_optional_total']}。",
        "",
        "| 图号 | 原页 | 类别 | 图面分 | 调色 | 字体 | 线条 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for f in report["figures"]:
        g = f.get("group_scores", {})
        rows.append(
            f"| {f['number']} | {f['page']} | {f.get('family', 'unknown')} | {f.get('score') if f.get('score') is not None else '—'} | {g.get('palette', '—')} | {g.get('typography', '—')} | {g.get('strokes', '—')} |"
        )
    rows += [
        "",
        "对应图框、字库名、物理字号、屏蔽项、HEX 示例、实际线宽、训练分母和百分位带见同名 JSON。",
    ]
    consistency = report["within_paper_consistency"]["pair_metrics"]
    face = consistency["same_font_family_fraction"]
    size = consistency["label_size_absolute_difference_pt"]
    pal = consistency["dominant_hues_jaccard"]

    def shown(x):
        return "—" if x is None else str(round(x, 3))

    rows += [
        "",
        f"定量图两两比较的描述值：同一主要字体族的比例 {shown(face['mean'])}（{face['n_pairs']} 对），标签字号平均绝对差 {shown(size['mean'])} pt（{size['n_pairs']} 对），主要色相集合平均 Jaccard 重合率 {shown(pal['mean'])}（{pal['n_pairs']} 对）。两图均无彩色时跳过该对的色相重合率。",
    ]
    Path(path).with_suffix(".md").write_text("\n".join(rows) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--manifest", type=Path, default=ROOT / "corpus/manifest.json")
    cal.add_argument(
        "--layout", type=Path, default=EVIDENCE / "figure-layout-objects.csv"
    )
    cal.add_argument("--labels", type=Path, action="append", default=[])
    cal.add_argument("--out", type=Path, default=DEFAULT)
    ps = sub.add_parser("paper")
    ps.add_argument("pdf", type=Path)
    ps.add_argument("--profile", type=Path, default=DEFAULT)
    ps.add_argument("--legacy-report", type=Path)
    ps.add_argument(
        "--bounds",
        type=Path,
        help="Optional JSON list of {number,page,box:[x0,y0,x1,y1],span,family} for the input PDF",
    )
    ps.add_argument("--out", type=Path, required=True)
    fs = sub.add_parser("figure")
    fs.add_argument("pdf", type=Path)
    fs.add_argument("--page", type=int, default=1)
    fs.add_argument("--box", type=float, nargs=4)
    fs.add_argument("--family", choices=FAMILIES)
    fs.add_argument("--caption", default="")
    fs.add_argument("--profile", type=Path, default=DEFAULT)
    fs.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "calibrate":
        f = calibrate(args.manifest, args.layout, args.labels, args.out)
        print("calibrated", len(f["cohort"]), "training papers", sha(args.out))
        return
    if args.cmd == "paper":
        r = paper_report(
            args.pdf,
            args.profile,
            args.legacy_report,
            read(args.bounds) if args.bounds else None,
        )
        print_report(r, args.out)
        print(
            r["appearance_score"],
            r["v2_optional_total"],
            r["scored_figures"],
            "/",
            r["figure_count"],
        )
        return
    with pymupdf.open(args.pdf) as doc:
        pg = doc[args.page - 1]
        measurement = measure(pg, args.box or pg.rect, args.caption, args.family)
    if not measurement:
        raise ValueError("Empty artwork")
    r = rate_figure(measurement, load_profile(args.profile))
    r["page"] = args.page
    r["pdf_sha256"] = sha(args.pdf)
    r["appearance_profile_sha256"] = sha(args.profile)
    save(args.out, r)
    print(r["score"], r["coverage"])


if __name__ == "__main__":
    main()
