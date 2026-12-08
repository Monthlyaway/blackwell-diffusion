"""Freeze train-only references, then score a new PDF with page-level evidence."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scoring.extract import extract, section_role  # noqa: E402
from template.references import audit_references  # noqa: E402

WEIGHTS = {
    "rhetoric": 30,
    "visuals": 25,
    "structure": 20,
    "language": 15,
    "backmatter": 10,
}
# A metric's maximum within-axis mass. Empirical compactness never amplifies its
# weight. The last column is a minimum distance scale in the metric's own units.
GROUPS = {
    "rhetoric": [
        ("aligned_role_fit", 5, 0.15),
        ("practice_gap_order", 3, 0.2),
        ("abstract_approach", 1, 0.12),
        ("abstract_result", 1, 0.12),
        ("method_definition", 1, 0.12),
        ("experiments_setup", 1, 0.12),
        ("experiments_result", 1, 0.12),
        ("conclusion_scope", 1, 0.12),
        ("related_citation_rate", 1, 0.8),
        ("narrative_citation_share", 1, 0.15),
    ],
    "visuals": [
        ("first_figure_gap", 3, 1),
        ("main_table_condition", 3, 0.25),
        ("first_figure_page", 1, 1),
        ("figure_count", 1, 2),
        ("table_count", 1, 2),
        ("algorithm_count", 0.5, 1),
        ("single_column_figures", 1, 0.2),
        ("single_column_tables", 1, 0.2),
        ("figure_caption_words", 1, 8),
        ("table_caption_words", 1, 8),
        ("diagram_colored_ink", 0.5, 0.15),
        ("quant_figure_labels", 1, 5),
        ("mechanism_figure_labels", 0.5, 5),
        ("main_table_leaf_columns", 1, 2),
        ("main_table_row_bands", 1, 2),
        ("main_table_header_question", 0.5, 0.25),
    ],
    "structure": [
        ("h1_order_fit", 3, 0.15),
        ("aligned_paragraph_count", 3, 0.15),
        ("h1_count", 2, 1),
        ("h2_count", 1, 2),
        ("heading_words", 1, 1),
        ("body_pages", 1, 1),
        ("intro_section_share", 1, 0.04),
        ("title_words", 1, 2),
        ("abstract_sentences", 1, 1),
    ],
    "language": [
        ("aligned_sentence_length", 3, 0.15),
        ("sentence_words", 2, 3),
        ("paragraph_words", 1, 12),
        ("and_headings", 1, 0.12),
        ("question_headings", 0.5, 0.08),
        ("parentheses", 1, 2),
        ("dashes", 0.5, 1),
        ("colons", 0.5, 1),
        ("semicolons", 0.5, 1),
        ("commas", 0.5, 5),
        ("questions", 0.5, 1),
        ("periods", 0.5, 5),
        ("recurring_entity_share", 1, 0.15),
    ],
    "backmatter": [
        ("reference_year_lines", 2, 8),
        ("appendix_pages", 1, 2),
        ("refs_before_appendix", 1, 0.25),
        ("appendix_callouts", 2, 2),
    ],
}
# Explicit prototype/editorial targets. Corpus statistics for these are always
# shipped alongside the preference; zero observations never imply a prohibition.
PREFERENCES = {
    "h1_order_fit": (
        [1, 1],
        "与固定一级标题序列对齐，方法专名槽允许采用稿件的方法名称。",
    ),
    "practice_gap_order": (
        [1, 1],
        "同段已有做法与限制相邻时，先给已有做法，再指出限制。",
    ),
    "first_figure_gap": ([0, 1], "首图与它的首次显式提及相距至多一页。"),
    "main_table_condition": (
        [1, 1],
        "主文中首个可辨比较表的题注或表头给出可识别的条件。",
    ),
    "aligned_role_fit": ([1, 1], "按模板句位核对已识别的修辞信号。"),
    "aligned_sentence_length": ([1, 1], "按对应句位检查字数是否落在模板区间。"),
    "aligned_paragraph_count": ([1, 1], "按对应章节检查段数是否贴近模板。"),
}
LABELS = {
    "h1_order_fit": "一级标题名称和顺序",
    "aligned_role_fit": "模板句位修辞匹配",
    "practice_gap_order": "已有做法到缺口的次序",
    "abstract_approach": "摘要方法句占比",
    "abstract_result": "摘要结果句占比",
    "method_definition": "方法节定义信号",
    "experiments_setup": "实验条件或设计句占比",
    "experiments_result": "实验结果句占比",
    "conclusion_scope": "结论中的范围限定",
    "related_citation_rate": "相关工作引证密度",
    "narrative_citation_share": "叙述式作者引证占比",
    "first_figure_gap": "首图与首提距离",
    "main_table_condition": "主比较表条件",
    "first_figure_page": "首图物理页",
    "figure_count": "主文图数",
    "table_count": "主文表数",
    "algorithm_count": "主文算法数",
    "single_column_figures": "单栏图比例",
    "single_column_tables": "单栏表比例",
    "figure_caption_words": "图注词数",
    "table_caption_words": "表注词数",
    "quant_figure_labels": "定量图图面英文词数",
    "mechanism_figure_labels": "机制图图面英文词数",
    "main_table_leaf_columns": "主比较表叶列数",
    "main_table_row_bands": "主比较表含数值的行数",
    "main_table_header_question": "主比较表题头内出现问号",
    "diagram_colored_ink": "候选机制图有色墨迹比例",
    "aligned_paragraph_count": "章节段数与模板对齐",
    "h1_count": "正文一级标题数",
    "h2_count": "正文二级标题数",
    "heading_words": "一级标题词数",
    "body_pages": "主文末页",
    "intro_section_share": "引言篇幅占比",
    "title_words": "标题词数",
    "abstract_sentences": "摘要句数",
    "aligned_sentence_length": "句位长度与模板对齐",
    "sentence_words": "正文句长",
    "paragraph_words": "正文段长",
    "and_headings": "含 and 的标题占比",
    "question_headings": "含问号的标题占比",
    "parentheses": "正文非引证左括号",
    "dashes": "正文破折号",
    "colons": "正文冒号",
    "semicolons": "正文分号",
    "commas": "正文逗号",
    "questions": "正文问号",
    "periods": "正文句点",
    "recurring_entity_share": "专名与缩写候选的复用率",
    "reference_year_lines": "含年份的参考文献行数",
    "appendix_pages": "附录文本物理页数",
    "refs_before_appendix": "参考文献位于附录之前",
    "appendix_callouts": "主文指向附录的句数",
}
AXIS_ZH = {
    "rhetoric": "段落与句子功能",
    "visuals": "图表与页面",
    "structure": "篇章结构",
    "language": "句式、术语与标点",
    "backmatter": "参考文献与附录",
}
DEFAULT_FREEZE = ROOT / "scoring/frozen.json"


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def quant(vals, f):
    vs = sorted(vals)
    pos = f * (len(vs) - 1)
    a = int(pos)
    return vs[a] + (vs[min(a + 1, len(vs) - 1)] - vs[a]) * (pos - a)


def short_ref(path):
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def metrics(ex, template, strict=False):
    if template is None:
        return None
    try:
        from template.alignment import align_paper
    except ImportError:
        if strict:
            raise
        return None
    headings = template.get("headings") or []
    observed = [h for h in ex.get("sections", []) if h["level"] == 1]

    def normalized(s):
        return " ".join(re.findall(r"[a-z0-9]+", s.lower()))

    if headings and observed:
        desired = [
            h.get("title", h.get("name", "")) if isinstance(h, dict) else str(h)
            for h in headings
        ]
        dynamic = [
            section_role(h) == "topic"
            or bool(re.search(r"\[.*method.*\]|\{.*method.*\}|<.*method.*>", h, re.I))
            for h in desired
        ]
        acc = [[0] * (len(observed) + 1) for _ in range(len(desired) + 1)]
        for i, e in enumerate(desired, 1):
            for j, o in enumerate(observed, 1):
                eq = normalized(e) == normalized(o["name"]) or (
                    dynamic[i - 1] and o["role"] in {"topic", "method"}
                )
                acc[i][j] = max(
                    acc[i - 1][j], acc[i][j - 1], acc[i - 1][j - 1] + int(eq)
                )
        ex["measures"]["h1_order_fit"] = {
            "value": acc[-1][-1] / max(len(desired), len(observed)),
            "unit": "ordered matched headings / longer sequence",
            "location": observed[0]["location"],
            "detail": {
                "target": desired,
                "observed": [h["name"] for h in observed],
                "method_template_slots": [d for d, k in zip(desired, dynamic) if k],
            },
        }
    aligned = align_paper(template, ex)
    summary = aligned["summary"]
    for key, name in [
        ("aligned_role_fit", "role_fit"),
        ("aligned_paragraph_count", "paragraph_count_fit"),
        ("aligned_sentence_length", "sentence_length_fit"),
    ]:
        if summary.get(name) is not None:
            ex["measures"][key] = {
                "value": summary[name],
                "unit": "matched fraction",
                "location": ex["sections"][0]["location"] if ex["sections"] else None,
                "detail": "alignment.sections",
                "observable_fraction": summary.get("role_evidence_coverage")
                if key == "aligned_role_fit"
                else 1,
            }
    return aligned


def supplement_for(p):
    candidate = p.get("supplement_pdf") or p.get("supplement") or p.get("appendix_pdf")
    if isinstance(candidate, dict):
        candidate = candidate.get("pdf") or candidate.get("path")
    if not isinstance(candidate, str) or not candidate.lower().endswith(".pdf"):
        return None
    path = ROOT / candidate
    return path if path.is_file() else None


def add_supplement(ex, path):
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("Supplement PDF is encrypted")
        visible = [p.number + 1 for p in doc if len(p.get_text().strip()) >= 40]
        if not visible:
            return
        ex["measures"]["appendix_pages"] = {
            "value": len(visible),
            "unit": "physical pages in separately supplied supplement",
            "location": {
                "page": visible[0],
                "box": None,
                "text": "单独补充材料",
                "file": "supplement",
            },
        }
        ex["supplement"] = {
            "file": short_ref(path),
            "sha256": sha(path),
            "pages": len(doc),
        }
        if (
            "appendix_callouts" not in ex["measures"]
            and ex["body_words_detected"] >= 100
        ):
            found = [
                s
                for p in ex["section_rhetoric"]
                if p["scope"] == "body"
                for s in p["sentences"]
                if re.search(r"\b(?:appendix|supplement\w*)\b", s["text"], re.I)
            ]
            ex["measures"]["appendix_callouts"] = {
                "value": len(found),
                "unit": "body sentences linking supplementary material",
                "location": found[0]["location"]
                if found
                else ex["sections"][0]["location"],
            }

    supp_records = extract(path, as_supplement=True)["section_rhetoric"]
    for p in supp_records:
        p["scope"] = "supplement"
        p["file"] = "supplement"
        p["section_role"] = "appendix"
        for sentence in p["sentences"]:
            sentence["location"]["file"] = "supplement"
    ex["section_rhetoric"].extend(supp_records)


def frozen_inputs(template_path):
    candidates = [
        Path(__file__),
        ROOT / "scoring/extract.py",
        ROOT / "scoring/visuals.py",
        ROOT / "template/alignment.py",
        ROOT / "template/references.py",
        Path(template_path),
    ]
    return {short_ref(p): sha(p) for p in candidates if p.is_file()}


def freeze(manifest_path, template_path, out):
    manifest = read(manifest_path)
    template = read(template_path)
    weights = template.get("scoring_weights", WEIGHTS)
    if weights != WEIGHTS:
        raise ValueError(f"template scoring_weights must equal {WEIGHTS}")
    train = [p for p in manifest["papers"] if p["split"] == "train"]
    if not train:
        raise ValueError("Manifest needs at least one train paper")
    values = collections.defaultdict(list)
    papers = []
    features = {}
    for p in train:
        path = ROOT / p["pdf"]
        ex = extract(path)
        sup = supplement_for(p)
        if sup:
            add_supplement(ex, sup)
        metrics(ex, template, strict=True)
        papers.append(
            {
                "id": p["id"],
                "pdf_sha256": sha(path),
                "supplement_sha256": sha(sup) if sup else None,
            }
        )
        features[p["id"]] = {
            k: v["value"]
            for k, v in ex["measures"].items()
            if v.get("value") is not None
        }
        for k, v in features[p["id"]].items():
            values[k].append(v)
    rules = {}
    for group, group_rules in GROUPS.items():
        for k, mass, floor in group_rules:
            vs = values[k]
            n = len(vs)
            stats = {
                f: round(quant(vs, x), 5) if n else None
                for f, x in [("q25", 0.25), ("median", 0.5), ("q75", 0.75)]
            }
            stats["mean"] = round(statistics.mean(vs), 5) if n else None
            override = template.get("score_targets", {}).get(k)
            derivation = (
                "user_template"
                if override is not None
                else "fixed_preference"
                if k in PREFERENCES
                else "train_quartiles"
            )
            interval = (
                override
                if override is not None
                else PREFERENCES[k][0]
                if k in PREFERENCES
                else [stats["q25"], stats["q75"]]
                if n >= 5
                else None
            )
            if interval is not None and (
                len(interval) != 2 or interval[0] > interval[1]
            ):
                raise ValueError(f"Invalid score target {k}: {interval}")
            rules[k] = {
                "axis": group,
                "mass": mass,
                "floor": floor,
                "train_papers": n,
                **stats,
                "interval": interval,
                "source": derivation,
                "preference": PREFERENCES[k][1] if k in PREFERENCES else None,
            }
    data = {
        "version": 1,
        "paper_count": len(papers),
        "manifest_sha256": sha(manifest_path),
        "analysis_engine": {
            "pymupdf": str(pymupdf.VersionBind),
            "python": ".".join(map(str, sys.version_info[:3])),
        },
        "weights": weights,
        "train": papers,
        "rules": rules,
        "train_values": features,
        "files": frozen_inputs(template_path),
        "template": short_ref(template_path),
        "formula": "quartile range full credit; outside score=100/(1+distance/max(IQR,floor)); proportion preference and aligned slots use 100*observed; first-figure distance full credit at 0–1 page, 100/(1+excess) after that. Report sum of covered axis-weighted means and coverage separately. Groups with no measurements excluded. Withhold total below 55% coverage or 300 detected main-text words.",
    }
    save(out, data)
    return data


def preference_score(k, v, stats):
    if stats["source"] == "fixed_preference" and k in {
        "h1_order_fit",
        "main_table_condition",
        "practice_gap_order",
        "aligned_role_fit",
        "aligned_sentence_length",
        "aligned_paragraph_count",
    }:
        return 100 * max(0, min(1, v))
    lo, hi = stats["interval"]
    dist = max(0, lo - v, v - hi)
    scale = (
        1
        if k == "first_figure_gap"
        else max(stats["floor"], (stats["q75"] or 0) - (stats["q25"] or 0))
    )
    return 100 / (1 + dist / scale)


def tex_outline(tex):
    path = Path(tex)
    entry = path / "main.tex" if path.is_dir() else path
    if not entry.is_file():
        raise ValueError("Provide a TeX entry file or a directory with main.tex")
    root = entry.parent.resolve()
    seen = set()
    parts = []

    def expand(p):
        p = p.resolve()
        if p in seen or not p.is_relative_to(root) or not p.is_file():
            return
        seen.add(p)
        raw = re.sub(r"(?<!\\)%[^\n]*", "", p.read_text(errors="replace"))
        parts.append(raw)
        for name in re.findall(r"\\(?:input|include)\s*\{([^}]+)\}", raw):
            other = p.parent / name
            if not other.suffix:
                other = other.with_suffix(".tex")
            expand(other)

    expand(entry)
    text = "\n".join(parts)
    c = collections.Counter(
        re.findall(r"\\begin\{(figure\*?|table\*?|algorithm)\}", text)
    )
    return {
        "entry": short_ref(entry),
        "files_inspected": len(seen),
        "figure_environments": c["figure"] + c["figure*"],
        "table_environments": c["table"] + c["table*"],
        "explicit_double_column_objects": c["figure*"] + c["table*"],
        "section_commands": len(re.findall(r"\\section\*?\s*\{", text)),
        "scope": "源文件数字包含附录及条件编译分支，仅用于交叉检查。",
    }


def score(pdf, freeze_file, tex=None, supplement=None, strict=True):
    freeze_file = Path(freeze_file)
    cfg = read(freeze_file)
    template_path = ROOT / cfg["template"]
    if strict and (current := frozen_inputs(template_path)) != cfg["files"]:
        changed = sorted(set(current) | set(cfg["files"]))
        raise ValueError(
            "Frozen inputs changed: "
            + ", ".join(k for k in changed if current.get(k) != cfg["files"].get(k))
        )
    ex = extract(pdf)
    if supplement:
        add_supplement(ex, supplement)
    aligned = metrics(ex, read(template_path), strict=strict)
    rows = []
    axes = {}
    available_w = 0.0
    total = 0.0
    covered_mass = 0.0
    for group, weight in cfg["weights"].items():
        earned = mass = possible = 0
        for k, r in cfg["rules"].items():
            if r["axis"] != group:
                continue
            raw = ex["measures"].get(k, {})
            v = raw.get("value")
            possible += r["mass"]
            points = (
                preference_score(k, v, r)
                if v is not None and r["interval"] is not None
                else None
            )
            live_mass = r["mass"] * (
                raw.get("observable_fraction")
                if raw.get("observable_fraction") is not None
                else 1
            )
            if points is not None:
                earned += points * live_mass
                mass += live_mass
            rows.append(
                {
                    "id": k,
                    "label": LABELS.get(k, k),
                    "axis": group,
                    "observed": v,
                    "target": r["interval"],
                    "source": r["source"],
                    "train_n": r["train_papers"],
                    "train_median": r["median"],
                    "score": round(points, 2) if points is not None else None,
                    "within_axis_mass": r["mass"],
                    "observable_fraction": raw.get("observable_fraction"),
                    "location": raw.get("location"),
                    "unit": raw.get("unit"),
                    "first_mention": raw.get("first_mention"),
                    "paired_sentence": raw.get("paired_sentence"),
                    "detail": raw.get("detail"),
                    "missing_reason": None
                    if points is not None
                    else "训练同类观测少于 5 篇"
                    if r["interval"] is None
                    else "未识别／不适用，须查原版",
                }
            )
        axis_score = earned / mass if mass else None
        coverage = mass / possible if possible else 0
        axes[group] = {
            "score": round(axis_score, 2) if mass else None,
            "coverage": round(coverage, 4),
            "weight": weight,
            "covered_mass": mass,
            "possible_mass": possible,
        }
        covered_mass += weight * coverage
        if mass:
            total += weight * axis_score
            available_w += weight
    publish = (
        covered_mass >= 55 and ex["body_words_detected"] >= 300 and available_w > 0
    )
    result = {
        "pdf": short_ref(pdf),
        "pdf_sha256": sha(pdf),
        "frozen_sha256": sha(freeze_file),
        "title": ex["title"],
        "pages": ex["pages"],
        "body_words_detected": ex["body_words_detected"],
        "score": round(total / available_w, 2) if publish else None,
        "coverage": round(covered_mass / 100, 4),
        "axes": axes,
        "measurements": rows,
        "alignment": aligned,
        "objects": ex["objects"],
        "visual_role_candidates": ex["visual_role_candidates"],
        "sections": ex["sections"],
        "supplement": ex.get("supplement"),
        "tex_audit": tex_outline(tex) if tex else None,
    }
    srcpath = Path(tex) if tex else None
    audit = audit_references(
        pdf, (srcpath if srcpath.is_dir() else srcpath.parent) if srcpath else None
    )
    audit["pdf"] = short_ref(pdf)
    result["references_audit"] = audit
    return result


def pretty(v):
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def markdown(report):
    total = pretty(report["score"])
    out = [
        f"# {report['title'] or Path(report['pdf']).name}",
        f"风格匹配度 **{total} / 100**，有效权重覆盖 **{report['coverage']:.0%}**。共 {report['pages']} 页，识别 {report['body_words_detected']} 个正文英文词。",
        "| 维度 | 权重 | 分数 | 覆盖 |",
        "|---|---:|---:|---:|",
    ]
    for k, a in report["axes"].items():
        out.append(
            f"| {AXIS_ZH[k]} | {a['weight']}% | {pretty(a['score'])} | {a['coverage']:.0%} |"
        )
    out.extend(
        [
            "",
            "## 可复核的差异",
            "",
            "先列各维度实际扣分的项目，页码均为 PDF 物理页。完整观测、区间、训练样本数与缺测原因见同名 JSON。",
            "",
        ]
    )
    for group in WEIGHTS:
        data = sorted(
            [
                r
                for r in report["measurements"]
                if r["axis"] == group and r["score"] is not None and r["score"] < 99.999
            ],
            key=lambda r: (r["score"] - 100) * r["within_axis_mass"],
        )
        for r in data[:3]:
            line = r["location"] or {}
            page = (
                f"补充材料 p.{line['page']}"
                if line.get("file") == "supplement"
                else f"p.{line['page']}"
                if line.get("page")
                else "见逐句对齐"
            )
            extra = (
                f"；首提 p.{r['first_mention']['page']}"
                if r.get("first_mention")
                else ""
            )
            out.append(
                f"- **{r['label']}** · {page}{extra} · 实测 {pretty(r['observed'])}，目标 {pretty(r['target'][0])}–{pretty(r['target'][1])}，单项 {pretty(r['score'])} 分。"
            )
    out.extend(
        [
            "",
            "修辞角色由句式证据推断，图中墨迹由估计裁切区测量。完整段句对齐和候选图位置随 JSON 提供。未解析项不计入分子或分母，其影响在覆盖中保留。",
            f"冻结规则 SHA-256 `{report['frozen_sha256']}`。",
        ]
    )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("freeze")
    fr.add_argument("--manifest", type=Path, default=ROOT / "corpus/manifest.json")
    fr.add_argument("--template", type=Path, default=ROOT / "template/template.json")
    fr.add_argument("--out", type=Path, default=DEFAULT_FREEZE)
    sc = sub.add_parser("score")
    sc.add_argument("pdf", type=Path)
    sc.add_argument("--tex", type=Path)
    sc.add_argument("--supplement", type=Path)
    sc.add_argument("--frozen", type=Path, default=DEFAULT_FREEZE)
    sc.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "freeze":
        data = freeze(args.manifest, args.template, args.out)
        print(
            f"Frozen {len(data['rules'])} rules, {data['paper_count']} training papers: {args.out}"
        )
    else:
        r = score(args.pdf, args.frozen, args.tex, args.supplement)
        save(args.out, r)
        args.out.with_suffix(".md").write_text(markdown(r))
        print(f"{r['score']} / 100 | coverage {r['coverage']:.1%} | {args.out}")


if __name__ == "__main__":
    main()
