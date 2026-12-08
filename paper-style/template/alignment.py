"""Monotone alignment of rhetorical paragraphs and sentences without draft-specific IDs."""

import math
import re
from collections import OrderedDict, defaultdict

WORDS = re.compile(r"\b[A-Za-z]+(?:[-’'][A-Za-z]+)*\b")
# The first entry identifies writing instructions and the second detects observable
# English wording. Labels can overlap; missing lexical evidence remains unreviewed.
MOVES = {
    "prior": (
        r"已有|既有|基线做法|常见做法|前人|现有|prior|practice|baseline practice|previous",
        r"\b(?:existing|prior|previous|conventional|common|standard|traditionally|typically|representative|widely used|earlier|often uses?)\b",
    ),
    "gap": (
        r"局限|缺口|困难|失效|障碍|反例|限制|gap|obstacle|limitation|failure|boundar",
        r"\b(?:but|however|yet|cannot|fail\w*|mismatch|difficulty|difficult|unable|limit\w*|missing|overlook\w*|breaks? down|insufficient|does not|do not)\b",
    ),
    "scope": (
        r"适用|范围|边界|外推|scope|caveat|qualif",
        r"\b(?:only|under|scope|bounded|restricted|assum\w*|cannot|beyond|applies? to|remains?|limitation|unmeasured|untested|when)\b",
    ),
    "proposal": (
        r"方案|命名|提出|引入方法|贡献|proposal|contribution|introduce|approach|naming",
        r"\b(?:we (?:propose|introduce|present|develop|call|choose|use|apply|design)|we name|our (?:method|contribution|approach)|this paper|in this work)\b",
    ),
    "operation": (
        r"操作|机制|变换|计算|分配|更新|构造|算法|步骤|procedure|mechanism|operation|update|construct|algorithm|step|implement",
        r"\b(?:assign\w*|comput\w*|transform\w*|project\w*|quantiz\w*|updat\w*|map\w*|subtract\w*|divid\w*|store\w*|round\w*|select\w*|apply|scale\w*|calculate\w*|encode\w*|aggregate\w*|estimate\w*)\b",
    ),
    "definition": (
        r"符号|定义|记号|notation|defin|formal|variable",
        r"\b(?:define\w*|denote\w*|means?|refers? to|where|let|called|is given by|consists? of|stands? for|written as)\b",
    ),
    "setup": (
        r"设置|协议|样本|固定|测量方法|评价流程|数据生成|setup|protocol|condition|measurement|reproduc|configur|control|dataset",
        r"\b(?:batch|seed|samples?|dataset|calibrat\w*|split|held.out|evaluat\w*|measur\w*|at fixed|matched|control\w*|repeat\w*|budget|bits?|metric)\b",
    ),
    "comparison": (
        r"比较|对照|参照|基线|compar|baseline",
        r"\b(?:baseline|versus|compared?|comparison|whereas|than|relative to|against|reference|counterpart|both|under the same)\b",
    ),
    "result": (
        r"数值|结果|发现|证据|收益|趋势|result|finding|evidence|outcome|observ|quantitative|measurement result",
        r"\b(?:find|found|observ\w*|achiev\w*|show\w*|improv\w*|reduc\w*|increase\w*|lower|higher|gain\w*|remain\w*|drop\w*)\b|\d\s*(?:%|×|points|times)",
    ),
    "interpretation": (
        r"解释|原因|意义|推论|回扣|interpret|implication|explain|conclud|reason|insight",
        r"\b(?:because|explain\w*|suggest\w*|indicat\w*|therefore|consequently|implies|means that|consistent with|reflects?|accounts? for|arises? from)\b",
    ),
    "citation": (
        r"引用|归属|引文|文献|前人|cite|citation|attribution|literature",
        r"\b(?:19|20)\d{2}[a-z]?\b|\[\d+(?:[,–-]\s*\d+)*\]",
    ),
    "crossref": (
        r"指向|回指|图表|附录入口|cross.?ref|pointer|refer reader",
        r"\b(?:fig(?:ure)?\.?|table|appendix|equation|section|algorithm|supplement)\s+[A-Z0-9]",
    ),
}
MOVES = {k: (re.compile(a, re.I), re.compile(b, re.I)) for k, (a, b) in MOVES.items()}


def family(label):
    t = label.lower()
    for k, rx in [
        ("appendix", "appendix|附录|^app"),
        ("references", "reference|bibliograph|文献表"),
        ("abstract", "abstract|摘要|^abs"),
        ("intro", "intro|引言"),
        ("related", "related|prior work|survey|相关工作"),
        ("conclusion", "conclu|discuss|limitations|总结|结论"),
        (
            "experiments",
            "experiment|result|evaluat|ablation|benchmark|empiric|^analysis|实验|^exp",
        ),
        (
            "background",
            "backgr|preliminar|motivat|problem formulation|problem setup|problem setting|^setting|^bg|背景|问题定义",
        ),
    ]:
        if re.search(rx, t):
            return k
    return "method"


def targets(label, purpose=""):
    direct = [key for key, (rx, _) in MOVES.items() if rx.search(label)]
    if direct:
        return direct
    return [key for key, (rx, _) in MOVES.items() if rx.search(purpose)][:2]


def alignment(expected, observed, distance, skip_cost=0.70):
    n, m = len(expected), len(observed)
    costs = [[0.0] * (m + 1) for _ in range(n + 1)]
    directions = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0] = i * skip_cost
        directions[i][0] = 1
    for j in range(1, m + 1):
        costs[0][j] = j * skip_cost
        directions[0][j] = 2
    for i, e in enumerate(expected, 1):
        for j, o in enumerate(observed, 1):
            opts = (
                costs[i - 1][j - 1] + distance(e, o),
                costs[i - 1][j] + skip_cost,
                costs[i][j - 1] + skip_cost,
            )
            directions[i][j] = min(range(3), key=opts.__getitem__)
            costs[i][j] = opts[directions[i][j]]
    i, j = n, m
    path = []
    while i or j:
        d = directions[i][j]
        path.append((i - 1 if d != 2 else None, j - 1 if d != 1 else None))
        i -= int(d != 2)
        j -= int(d != 1)
    return path[::-1]


def clean_target(r):
    goals = r.get("word_range") or r.get("word_range_en") or []
    words = r.get("target_words")
    if isinstance(words, list):
        goals = words
        words = round(sum(words) / len(words)) if words else 0
    if not words:
        words = len(WORDS.findall(r.get("text", "")))
    if len(goals) != 2:
        goals = [max(1, round(0.72 * words)), max(1, round(1.28 * words))]
    return {
        "id": r["id"],
        "target": words,
        "range": goals,
        "moves": targets(str(r.get("role", "")), r.get("purpose_zh", "")),
    }


def fit_range(x, limits):
    lo, hi = limits
    if lo <= x <= hi:
        return 1.0
    return round((x / max(lo, 1)) if x < lo else (hi / max(x, 1)), 3)


def sent_gap(e, o):
    length = 1 - fit_range(o["words"], e["range"])
    if not o["moves"] or not e["moves"]:
        return 0.7 * length + 0.15
    return 0.6 * length + 0.60 * (not bool(set(e["moves"]) & set(o["moves"])))


def para_gap(e, o):
    return min(
        1.6,
        0.2 * abs(len(e) - len(o))
        + 0.40
        * min(
            1,
            abs(
                math.log(
                    (sum(x["target"] for x in e) + 1) / (sum(x["words"] for x in o) + 1)
                )
            ),
        )
        + 0.25 * sent_gap(e[0], o[0]),
    )


def align_paper(template, extracted):
    desired = defaultdict(OrderedDict)
    observed = defaultdict(list)
    for r in template.get("slots", []):
        if r.get("kind") not in ("sentence", "sentence_slot", "prose_sentence"):
            continue
        role = family(str(r.get("section", "")))
        if role == "references":
            continue
        pid = str(r.get("paragraph") or r["id"].rsplit(".", 1)[0])
        desired[role].setdefault((str(r.get("section", "")), pid), []).append(
            clean_target(r)
        )
    for r in extracted.get("section_rhetoric", []):
        role = family(str(r.get("section_role", "")))
        if role == "references":
            continue
        ss = []
        for s in r["sentences"]:
            text = s["text"]
            n = len(WORDS.findall(text))
            if n < 4:
                continue
            moves = [k for k, (_, rx) in MOVES.items() if rx.search(text)]
            location = s.get("location") or {}
            ss.append(
                {
                    "text": text,
                    "words": n,
                    "page": location.get("page", r["page"]),
                    "file": location.get("file", r.get("file", "main")),
                    "box": location.get("box"),
                    "moves": moves,
                }
            )
        if ss:
            observed[role].append(ss)
    rows = []
    good = den = 0
    role_observed = eligible = 0
    length_sum = length_n = 0
    structure = []
    for role, paras in desired.items():
        es = list(paras.values())
        os = observed.get(role, [])
        matches = []
        if role == "appendix" and not os:
            rows.append(
                {
                    "module": role,
                    "expected_paragraphs": len(es),
                    "observed_paragraphs": None,
                    "alignment": [],
                    "status": "appendix_text_not_located",
                }
            )
            continue
        structure.append(min(len(es), len(os)) / max(len(es), len(os), 1))
        for ei, oi in alignment(es, os, para_gap):
            if ei is None:
                matches.append(
                    {
                        "status": "extra_paragraph",
                        "page": os[oi][0]["page"],
                        "observed_sentences": len(os[oi]),
                    }
                )
                continue
            if oi is None:
                matches.append(
                    {
                        "status": "unmatched_paragraph",
                        "slots": [s["id"] for s in es[ei]],
                    }
                )
                continue
            e, o = es[ei], os[oi]
            for si, sj in alignment(e, o, sent_gap, skip_cost=0.55):
                if si is None:
                    matches.append(
                        {
                            "status": "extra_sentence",
                            "page": o[sj]["page"],
                            "quote": o[sj]["text"][:180],
                        }
                    )
                    continue
                if sj is None:
                    matches.append(
                        {"status": "unmatched_sentence", "slot": e[si]["id"]}
                    )
                    continue
                a, b = e[si], o[sj]
                fit = fit_range(b["words"], a["range"])
                length_sum += fit
                length_n += 1
                expected = set(a["moves"])
                detected = set(b["moves"])
                if expected:
                    eligible += 1
                state = "unresolved"
                if expected and detected:
                    role_observed += 1
                    den += 1
                    if expected & detected:
                        good += 1
                        state = "cue_support"
                    else:
                        state = "different_cue_review"
                matches.append(
                    {
                        "slot": a["id"],
                        "page": b["page"],
                        "file": b["file"],
                        "box": b["box"],
                        "words": b["words"],
                        "target": a["target"],
                        "range": a["range"],
                        "length_fit": fit,
                        "role_status": state,
                        "role_target": a["moves"],
                        "cue_found": b["moves"],
                        "quote": b["text"][:180],
                    }
                )
        rows.append(
            {
                "module": role,
                "expected_paragraphs": len(es),
                "observed_paragraphs": len(os),
                "alignment": matches,
            }
        )

    def avg(x, n):
        return round(x / n, 4) if n else None

    return {
        "summary": {
            "sentence_length_fit": avg(length_sum, length_n),
            "role_fit": avg(good, den),
            "role_evidence_coverage": avg(role_observed, eligible),
            "paragraph_count_fit": avg(sum(structure), len(structure)),
            "matched_sentences": length_n,
            "assessed_role_pairs": den,
        },
        "sections": rows,
    }
