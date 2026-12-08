"""Auditable, PDF-only measurements. Coordinates refer to physical pages (one based)."""

from __future__ import annotations

import collections
import re
import statistics as st
import unicodedata

import pymupdf

if __package__:
    from .visuals import measure_interiors
else:
    from visuals import measure_interiors

WORDS = re.compile(r"[A-Za-z]+(?:[-’'][A-Za-z]+)*")
NUMBERED = re.compile(r"^(\d{1,2}|[A-Z])\.(?:(\d+(?:\.\d+)*)\.?)?\s+(.{2,130})$")
CAPTION = re.compile(
    r"^(Figure|Fig\.|Table|Algorithm)\s*([A-Z]?\d+(?:\.\d+)?)[.:](?=\s|[A-Z]|$)", re.I
)
CALLOUT = re.compile(
    r"\b(Figures?|Figs?\.?|Tables?|Algorithms?)\s+([A-Z]?\d+)(?:[a-z](?![A-Za-z0-9]))?\b",
    re.I,
)
YEAR_CITE = re.compile(r"\((?=[^()]{0,240}\b(?:19|20)\d{2}[a-z]?\b)[^()]{1,240}\)")
BRACKET_CITE = re.compile(r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]")
NARRATIVE = re.compile(
    r"\b[A-Z][a-zA-Z’'-]+(?:\s+(?:et al\.|and [A-Z][a-z]+))?\s*\(((?:19|20)\d{2}[a-z]?)\)"
)
CONDITION = re.compile(
    r"\b(?:at (?:a |an |the )?(?:fixed|matched|equal|same)|(?:fixed|matched|same|equal|shared) (?:[a-z-]+ ){0,2}(?:budget|setting|length|precision|resolution|cost|number|compute|seed|batch|split|hardware|rate)|(?:batch(?: size)?|budget|resolution|cache length)(?: of| =|=)?\s*\d+|trained (?:on|with|for)|evaluated (?:on|at|using)|(?:test|validation|training) (?:set|split)|zero[- ]shot|few[- ]shot|(?:\d+|two|three|four|six|eight|sixteen)[- ](?:shot|bit|step|token)|ImageNet(?:-\d+)?|COCO|CIFAR(?:-\d+)?|WikiText(?:-?\d*)?|GLUE|SQuAD|MNIST|MJHQ|FID[- ]?50K|RTX(?:\s+\d+)?|A100|H100|BF16|FP(?:16|32)|INT(?:4|8)|W\d+A\d+)\b",
    re.I,
)
COMPARISON_TABLE = re.compile(
    r"\b(?:compar\w*|benchmark|methods?|baselines?|results?|accurac\w*|performance|error|perplexity|quality|latency|test|evaluat\w*|score|different|ranking|ablations?)\b",
    re.I,
)
PRACTICE = re.compile(
    r"\b(?:existing|current|previous|prior|common|usual|typical|standard|conventional|traditional|popular|widely used|most (?:methods|approaches|systems)|many (?:methods|approaches|systems)|earlier work|recent (?:work|methods|approaches)|in practice|usually|often (?:uses?|employ))\b",
    re.I,
)
GAP = re.compile(
    r"\b(?:however|nonetheless|nevertheless|yet|unfortunately|but|fail(?:s|ed)?|cannot|unable|limited|limitation|difficult|challenge|overlook|unclear|open question|lack(?:s|ing)?|does not|do not|rarely|remain(?:s)? (?:unclear|unknown|open|difficult)|breaks? down|underexplored|expensive|prohibitive|struggle|costly)\b",
    re.I,
)
ROLES = {
    "approach": re.compile(
        r"\b(?:we (?:propose|introduce|design|present|develop|construct|use)|our (?:approach|method|model)|this (?:method|paper|work)|consists of)\b",
        re.I,
    ),
    "result": re.compile(
        r"\b(?:outperform\w*|improv(?:es?|ed|ement)|reduc(?:es?|ed|tion)|demonstrat\w*|achiev\w*|we (?:find|show|observe)|compared (?:to|with)|higher|lower|outcomes?)\b",
        re.I,
    ),
    "definition": re.compile(
        r"\b(?:denot\w*|let|define|defined|where|formally|consists of|is given by|we call|refer to)\b",
        re.I,
    ),
    "setup": re.compile(
        r"\b(?:train(?:ed)?|evaluat(?:e|ed|ion)|benchmark|dataset|baselines?|measure|protocol)\b",
        re.I,
    ),
    "scope": re.compile(
        r"\b(?:limitation|restricted|limited|future work|only|under (?:these|this)|does not|cannot|beyond|leave)\b",
        re.I,
    ),
}
ENTITY = re.compile(
    r"\b(?:[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]+)+|[A-Z]{2,}[0-9]*(?:[-/][A-Za-z0-9]+)*)\b"
)
STOP_ENTITIES = {"FIG", "TABLE", "URL", "PDF", "ICML", "IEEE", "ACM", "AI", "ML"}
ABBREV = re.compile(
    r"\b(?:e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|Sec|Secs|Tab|vs|Dr|Prof|approx|resp)\.", re.I
)


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("\u00ad", "").split())


def join_text(lines):
    return re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", " ".join(lines))


def sentences(text):
    protected = ABBREV.sub(lambda m: m[0].replace(".", "\u2024"), text)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", protected)
    return [
        s.replace("\u2024", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(“\[])", protected)
        if s.strip()
    ]


def kind(raw):
    return (
        "figure"
        if raw.lower().startswith("fig")
        else "table"
        if raw.lower().startswith("tab")
        else "algorithm"
    )


def callout_ids(text):
    ids = set()
    for match in CALLOUT.finditer(text):
        refkind = kind(match[1])
        ids.add((refkind, match[2]))
        tail = text[match.end() :]
        # Covers “Tables 1 and 2”, “Table 8 and 9”, and “Figures 1
        # (first page) and 4”. Stop as soon as narrative text resumes.
        while m := re.match(
            r"^\s*(?:\([^()]{1,24}\)\s*)?(?:(?:,\s*(?:and\s*)?|and\s+|&\s*|[––-]\s*))(\d+)\b",
            tail,
            re.I,
        ):
            ids.add((refkind, m[1]))
            tail = tail[m.end() :]
    return ids


def section_role(title):
    t = title.lower()
    for role, rx in [
        ("intro", r"introduc"),
        ("related", r"related|prior work|previous work|literature"),
        ("experiments", r"experim|evaluation|results|ablations?|empirical|benchmark"),
        ("conclusion", r"conclu|discussion|limitations?|future work"),
        (
            "background",
            r"backgroun|preliminar|motivatio|problem (?:setup|formulation)|notation",
        ),
        (
            "method",
            r"method|approach|framework|algorithm|architecture|design|model|proposed",
        ),
    ]:
        if re.search(rx, t):
            return role
    return "topic"


def read_lines(doc):
    pages = []
    for page in doc:
        items = []
        width = page.rect.width
        height = page.rect.height
        for block_no, block in enumerate(
            page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
        ):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                # Include whitespace-only spans in reconstructed text.
                t = norm("".join(s["text"] for s in line["spans"]))
                x, y, r, b = line["bbox"]
                ink = " ".join(s["font"].lower() for s in spans[:2])
                items.append(
                    dict(
                        t=t,
                        p=page.number + 1,
                        x=x,
                        y=y,
                        r=r,
                        b=b,
                        blk=block_no,
                        w=width,
                        h=height,
                        size=round(spans[0]["size"], 1),
                        bold=any(a in ink for a in ("bold", "medi", "cmb", "bx")),
                        italic=any(a in ink for a in ("ital", "slant", "cmti")),
                        col=int(x >= width * 0.493),
                    )
                )
        # Some publishers split a heading number and title into separate lines.
        for a in items:
            if (
                not a["bold"]
                or a["size"] < 9
                or not re.fullmatch(r"(?:[A-Z]|\d{1,2})(?:\.\d+)?\.?", a["t"])
            ):
                continue
            near = [
                b
                for b in items
                if b is not a
                and b["bold"]
                and abs(a["size"] - b["size"]) < 0.3
                and abs(a["y"] - b["y"]) < 0.8
                and 0 < b["x"] - a["r"] < 26
                and re.match("[A-Z]", b["t"])
            ]
            if near:
                b = min(near, key=lambda x: x["x"])
                b["t"] = (a["t"] + ("." if "." not in a["t"] else "")) + " " + b["t"]
                b["x"] = a["x"]
        pages.append(items)
    return pages


def heading(a, body_size=10):
    t = a["t"].strip()
    if len(t) > 135:
        return None
    if a["y"] < 0.065 * a["h"] or a["y"] > 0.94 * a["h"]:
        return None
    bare = t.lower().strip(" .:")
    if bare in {
        "references",
        "bibliography",
        "list of references",
        "references cited",
    } and (a["bold"] or len(t) < 15):
        return ("refs", 0, t)
    if re.match(
        r"^(?:appendi(?:x|ces)|supplement(?:ary|al)? (?:materials?|information))(?:$|\s+[A-Z](?:\s|[.:]|$)|\s*[:.])",
        t,
        re.I,
    ) and (a["bold"] or a["size"] >= 11):
        return ("appendix", 1, t)
    if a["bold"] and bare == "abstract":
        return ("abs", 0, t)
    m = NUMBERED.match(t)
    if (
        m
        and a["bold"]
        and (m[2] or a["size"] > 1.07 * body_size)
        and re.search(r"[A-Za-z]", m[3])
        and not re.match(r"^[()\[\d]", m[3])
    ):
        return (
            "appendix" if m[1].isalpha() else "heading",
            len(m[2].split(".")) + 1 if m[2] else 1,
            m[3],
        )
    if (
        a["bold"]
        and a["size"] >= 10.8
        and bare
        in {
            "introduction",
            "methods",
            "method",
            "experiments",
            "results",
            "discussion",
            "related work",
            "conclusion",
            "conclusions",
            "background",
            "limitations",
        }
    ):
        return ("heading", 1, t)
    return None


def loc(a, quote=None):
    return dict(
        page=a["p"],
        box=[round(a[k], 1) for k in ("x", "y", "r", "b")],
        text=(quote if quote is not None else a["t"])[:250],
    )


def med(xs):
    return st.median(xs) if xs else None


def ratio(a, b):
    return a / b if b else None


def classify(s):
    return [
        name
        for name, pat in [("gap", GAP), ("practice", PRACTICE), *ROLES.items()]
        if pat.search(s)
    ]


def evidence_sent(p, s):
    line = p["lines"][0]
    lead = norm(s).split()[:4]
    for ln in p["lines"]:
        if len(lead) > 1 and " ".join(lead[:2]).lower() in ln["t"].lower():
            line = ln
            break
    return loc(line, s)


def extract(path, as_supplement=False):
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("PDF is encrypted; provide an unlocked copy")
        pages = read_lines(doc)
        title = norm(doc.metadata.get("title") or "")
    all_lines = [ln for page in pages for ln in page]
    font_sizes = collections.Counter()
    for a in all_lines:
        if len(a["t"]) >= 30 and 0.10 * a["h"] < a["y"] < 0.9 * a["h"]:
            font_sizes[a["size"]] += len(a["t"])
    body_size = font_sizes.most_common(1)[0][0] if font_sizes else 10
    sections = []
    caps = []
    paragraphs = []
    first_ref = None
    first_app = None
    scope = "appendix" if as_supplement else "front"
    role = "appendix" if as_supplement else "front"
    section_name = ""
    page_count = len(pages)
    title_anchor = None
    front_usable = 0
    if pages and pages[0]:
        first = [
            a
            for a in pages[0]
            if 0.05 * a["h"] < a["y"] < 0.35 * a["h"]
            and a["size"] >= body_size + 1.7
            and len(WORDS.findall(a["t"])) >= 2
            and a["t"] != "Abstract"
        ]
        if first:
            mx = max(a["size"] for a in first)
            lines = sorted(
                (a for a in first if a["size"] >= mx - 0.3), key=lambda line: line["y"]
            )
            title_anchor = loc(lines[0], join_text(a["t"] for a in lines))
            title = title_anchor["text"]
    if as_supplement and all_lines:
        first_app = all_lines[0]
    for items in pages:
        ordered = sorted(items, key=lambda a: (a["col"], round(a["y"], 1), a["x"]))
        # Main LaTeX generally emits each prose line separately, but its text block
        # remains a useful fallback boundary where hanging indents and floats meet.
        cur = None
        last = None
        for a in ordered:
            if a["y"] < 0.065 * a["h"] or a["b"] > 0.945 * a["h"]:
                continue
            t = a["t"]
            h = heading(a, body_size)
            if h:
                typ, level, name = h
                if typ in {"heading", "appendix"} and a["bold"]:
                    continuation = [
                        b
                        for b in items
                        if b is not a
                        and b["bold"]
                        and b["col"] == a["col"]
                        and abs(b["size"] - a["size"]) < 0.3
                        and 4 < b["y"] - a["y"] <= 1.5 * a["size"]
                        and abs(b["x"] - a["x"]) < 36
                        and not b["t"].endswith(".")
                        and not heading(b, body_size)
                    ]
                    if continuation:
                        line = min(continuation, key=lambda b: b["y"])
                        if len(WORDS.findall(line["t"])) > 0:
                            name = join_text([name, line["t"]])
                if typ == "abs":
                    scope = "abs"
                    role = "abstract"
                elif typ == "refs":
                    scope = "refs"
                    role = "refs"
                    first_ref = first_ref or a
                elif typ == "appendix":
                    scope = "appendix"
                    role = "appendix"
                    first_app = first_app or a
                elif typ == "heading" and re.match(
                    r"(?:acknowledg|broader impacts?|impact statement|author contributions?|disclosures?)",
                    name,
                    re.I,
                ):
                    scope = "back"
                    role = "back"
                elif typ == "heading" and scope not in {"appendix", "refs", "back"}:
                    scope = "body"
                    if level == 1:
                        role = section_role(name)
                        section_name = name
                    sections.append(
                        dict(name=name, level=level, role=role, location=loc(a))
                    )
                cur = None
                last = None
                continue
            m = CAPTION.match(t)
            if m is None and a["bold"]:
                m = re.match(r"^(Algorithm)\s+(\d+)\s+(?=[A-Z])", t)
            if m and (
                a["italic"]
                or a["bold"]
                or a["size"] < body_size - 0.2
                or t[m.end() - 1] == ":"
            ):
                # Captions occasionally span multiple native blocks; assume own
                # block where it continues in the original column and at same size.
                other = sorted(
                    [
                        b
                        for b in items
                        if b["blk"] == a["blk"]
                        and b["y"] >= a["y"] - 1
                        and b["y"] < a["y"] + 72
                        and (b["col"] == a["col"] or a["r"] - a["x"] > 0.55 * a["w"])
                        and abs(b["size"] - a["size"]) < 0.8
                    ],
                    key=lambda b: (round(b["y"]), b["x"]),
                )
                ct = join_text(b["t"] for b in other) or t
                cols = max([b["r"] - a["x"] for b in other] + [a["r"] - a["x"]])
                caps.append(
                    dict(
                        type=kind(m[1]),
                        num=m[2],
                        scope=scope,
                        location=loc(a, ct),
                        words=len(WORDS.findall(ct)),
                        single=cols < 0.57 * a["w"]
                        and not (
                            a["x"] < 0.48 * a["w"] and a["x"] + cols > 0.52 * a["w"]
                        ),
                        caption_bottom=max([b["b"] for b in other] + [a["b"]]),
                        text=ct,
                    )
                )
                cur = None
                last = None
                continue
            if scope not in {"body", "abs", "appendix", "refs"}:
                continue
            if scope in {"body", "abs"}:
                front_usable += 1
            if (
                not (0.90 * body_size <= a["size"] <= 1.10 * body_size)
                and scope != "refs"
            ):
                continue
            if a["r"] - a["x"] < 32 or (a["bold"] and len(WORDS.findall(t)) < 4):
                continue
            if not WORDS.search(t):
                continue
            if (
                not last
                or a["col"] != last["col"]
                or a["y"] - last["y"] > 1.65 * body_size
                or a["y"] <= last["y"] - 0.5
                or (
                    a["x"] > last["x"] + 7
                    and (a["blk"] != last["blk"] or re.search(r"[.!?)]$", last["t"]))
                )
            ):
                cur = {
                    "lines": [],
                    "scope": scope,
                    "role": role,
                    "section_name": section_name,
                }
                paragraphs.append(cur)
            if cur is None:
                cur = {
                    "lines": [],
                    "scope": scope,
                    "role": role,
                    "section_name": section_name,
                }
                paragraphs.append(cur)
            cur["lines"].append(a)
            last = a
    # Relocate full-width captions by the actual point at which body matter ends,
    # excluding all references / appendix objects irrespective of reset numbering.
    caps = [c for c in caps if c["scope"] not in {"appendix", "refs"}]
    cs = []
    seen = set()
    for c in caps:
        key = (c["type"], c["num"])
        if key not in seen:
            cs.append(c)
            seen.add(key)
    caps = cs
    body = []
    ab = []
    refs = []
    app = []
    for p in paragraphs:
        p["text"] = join_text(line["t"] for line in p["lines"])
        p["sentences"] = sentences(p["text"])
        if len(WORDS.findall(p["text"])) < 3:
            continue
        {"body": body, "abs": ab, "refs": refs, "appendix": app}[p["scope"]].append(p)
    base = " ".join(p["text"] for p in body)
    word_count = len(WORDS.findall(base))
    last_body = max([p["lines"][-1]["p"] for p in body] + [1])

    def pgroup(key):
        return [p for p in body if p["role"] == key]

    def get_sent(ps):
        return [
            (s, p) for p in ps for s in p["sentences"] if len(WORDS.findall(s)) >= 4
        ]

    def p_loc(ps):
        return loc(ps[0]["lines"][0], ps[0]["text"]) if ps else None

    def feature(identifier, value, location=None, unit=""):
        measures[identifier] = {
            "value": round(value, 5)
            if isinstance(value, (float, int)) and value is not None
            else value,
            "location": location,
            "unit": unit,
        }

    measures = {}
    h1 = [h for h in sections if h["level"] == 1]
    h2 = [h for h in sections if h["level"] == 2]
    secloc = h1[0]["location"] if h1 else None
    if h1:
        feature("h1_count", len(h1), secloc, "headings")
        feature("h2_count", len(h2), secloc, "headings")
        feature(
            "heading_words",
            med([len(WORDS.findall(h["name"])) for h in h1]),
            secloc,
            "words / H1",
        )
        feature(
            "and_headings",
            ratio(
                sum(bool(re.search(r"\band\b", h["name"], re.I)) for h in sections),
                len(sections),
            ),
            next(
                (
                    h["location"]
                    for h in sections
                    if re.search(r"\band\b", h["name"], re.I)
                ),
                secloc,
            ),
            "fraction",
        )
        feature(
            "question_headings",
            ratio(sum("?" in h["name"] for h in sections), len(sections)),
            next((h["location"] for h in sections if "?" in h["name"]), secloc),
            "fraction",
        )
        feature("body_pages", last_body, secloc, "physical pages")
        feature(
            "intro_section_share",
            ratio(
                sum(len(WORDS.findall(p["text"])) for p in pgroup("intro")), word_count
            ),
            p_loc(pgroup("intro")),
            "fraction of body words",
        )
    feature(
        "title_words",
        len(WORDS.findall(title)) if title_anchor else None,
        title_anchor,
        "words",
    )
    abst = get_sent(ab)
    feature("abstract_sentences", len(abst) if ab else None, p_loc(ab), "sentences")
    bsent = get_sent(body)
    if word_count >= 100 and bsent:
        lens = [len(WORDS.findall(s)) for s, p in bsent]
        i = max(range(len(lens)), key=lens.__getitem__)
        feature(
            "sentence_words",
            med(lens),
            evidence_sent(bsent[i][1], bsent[i][0]),
            "median words",
        )
        feature(
            "paragraph_words",
            med([len(WORDS.findall(p["text"])) for p in body]),
            p_loc(body),
            "median words",
        )
        unquoted = BRACKET_CITE.sub("", YEAR_CITE.sub("", base))
        for name, rx in [
            ("parentheses", r"\("),
            ("dashes", r"—"),
            ("colons", r":"),
            ("semicolons", r";"),
            ("commas", r","),
            ("questions", r"\?"),
            ("periods", r"\."),
        ]:
            pm = next(
                (
                    p
                    for p in body
                    if re.search(rx, BRACKET_CITE.sub("", YEAR_CITE.sub("", p["text"])))
                ),
                None,
            )
            feature(
                name,
                1000 * len(re.findall(rx, unquoted)) / word_count,
                p_loc([pm]) if pm else p_loc(body),
                "per 1,000 body words",
            )
        entity_counts = collections.Counter(
            k for k in ENTITY.findall(base) if k not in STOP_ENTITIES
        )
        feature(
            "recurring_entity_share",
            ratio(sum(v >= 2 for v in entity_counts.values()), len(entity_counts)),
            p_loc(body),
            "fraction of distinct candidate terms",
        )
    for key, ps, checks in [
        ("abstract", ab, ["approach", "result"]),
        ("experiments", pgroup("experiments"), ["setup", "result"]),
        ("method", pgroup("method"), ["definition"]),
        ("conclusion", pgroup("conclusion"), ["scope"]),
    ]:
        ss = get_sent(ps)
        if len(ss) < 2:
            continue
        for move in checks:
            matches = [(s, p) for s, p in ss if ROLES[move].search(s)]
            feature(
                key + "_" + move,
                ratio(len(matches), len(ss)),
                evidence_sent(matches[0][1], matches[0][0]) if matches else p_loc(ps),
                "fraction with lexical evidence",
            )
    # Prefer a local, interpretable two-sentence transition. Gap cues take
    # precedence in mixed sentences: “However, existing methods fail …”.
    pairs = []
    intro_sents = get_sent(pgroup("intro"))
    for (a, pa), (b, pb) in zip(intro_sents, intro_sents[1:]):
        if pa is not pb:
            continue
        prev = "gap" if GAP.search(a) else "practice" if PRACTICE.search(a) else None
        nxt = "gap" if GAP.search(b) else "practice" if PRACTICE.search(b) else None
        if {prev, nxt} == {"practice", "gap"}:
            pairs.append(
                {
                    "forward": prev == "practice",
                    "lead": evidence_sent(pa, a),
                    "next": evidence_sent(pb, b),
                }
            )
    if pairs:
        w = next((x for x in pairs if not x["forward"]), pairs[0])
        feature(
            "practice_gap_order",
            sum(x["forward"] for x in pairs) / len(pairs),
            w["lead"],
            "fraction of adjacent practice/gap pairs in forward order",
        )
        measures["practice_gap_order"]["paired_sentence"] = w["next"]
    related = pgroup("related")
    if related:
        rt = " ".join(p["text"] for p in related)
        rw = len(WORDS.findall(rt))
        narrative = len(NARRATIVE.findall(rt))
        total = len(YEAR_CITE.findall(rt)) + len(BRACKET_CITE.findall(rt))
        feature(
            "related_citation_rate",
            ratio(100 * total, rw),
            p_loc(related),
            "groups / 100 words",
        )
        feature(
            "narrative_citation_share",
            ratio(narrative, total),
            p_loc(related),
            "fraction of citation groups",
        )
    refs_n = 0
    if first_ref:
        reference_lines = [line for p in refs for line in p["lines"]]
        # For author–year proceedings entries, a year generally follows publication
        # metadata, but entries can mention several years. This is an explicit proxy.
        year_lines = [
            line
            for line in reference_lines
            if re.search(r"(?<!\d)(?:19|20)\d{2}[a-z]?(?!\d)", line["t"])
        ]
        refs_n = len(year_lines)
        feature(
            "reference_year_lines",
            refs_n if refs_n else None,
            loc(first_ref),
            "reference lines containing a year",
        )
    if first_app:
        feature(
            "appendix_pages",
            len({line["p"] for p in app for line in p["lines"]}) or None,
            loc(first_app),
            "physical pages with appendix text",
        )
        if first_ref:
            feature(
                "refs_before_appendix",
                float(
                    (first_app["p"], first_app["col"], first_app["y"])
                    > (first_ref["p"], first_ref["col"], first_ref["y"])
                ),
                loc(first_app),
                "yes=1",
            )
        anchors = [
            (s, p)
            for s, p in bsent
            if re.search(r"\b(?:appendix|supplement\w*)\b", s, re.I)
        ]
        feature(
            "appendix_callouts",
            len(anchors),
            evidence_sent(anchors[0][1], anchors[0][0]) if anchors else loc(first_app),
            "body sentences linking supplementary material",
        )
    mentions = {}
    for para in body + ab:
        for sentence in para["sentences"]:
            for key in callout_ids(sentence):
                line = next(
                    (row for row in para["lines"] if key in callout_ids(row["t"])), None
                )
                cited = loc(line) if line else evidence_sent(para, sentence)

                def reading_order(x):
                    return (x["page"], x["box"][0] >= 300, x["box"][1])

                if key not in mentions or reading_order(cited) < reading_order(
                    mentions[key]
                ):
                    mentions[key] = cited
    for c in caps:
        c["callout"] = mentions.get((c["type"], c["num"]))
        if c["callout"]:
            c["page_gap"] = abs(c["location"]["page"] - c["callout"]["page"])
    bykind = {
        k: [c for c in caps if c["type"] == k] for k in ("figure", "table", "algorithm")
    }
    if h1 and word_count >= 100:
        for k in bykind:
            feature(
                k + "_count",
                len(bykind[k]),
                bykind[k][0]["location"] if bykind[k] else secloc,
                "main-text objects",
            )
    figs = bykind["figure"]
    tables = bykind["table"]
    if figs:
        fig1 = next((c for c in figs if c["num"] == "1"), figs[0])
        feature(
            "first_figure_page",
            fig1["location"]["page"],
            fig1["location"],
            "physical page",
        )
        feature(
            "first_figure_gap",
            fig1.get("page_gap"),
            fig1["location"],
            "pages from first explicit mention",
        )
        measures["first_figure_gap"]["first_mention"] = fig1["callout"]
        feature(
            "single_column_figures",
            ratio(sum(c["single"] for c in figs), len(figs)),
            figs[0]["location"],
            "fraction by caption span",
        )
        feature(
            "figure_caption_words",
            med([c["words"] for c in figs]),
            figs[0]["location"],
            "median caption words",
        )
    measure_interiors(path, caps)
    visual_roles = []
    for c in figs:
        detail = c.get("interior")
        if detail:
            visual_roles.append(
                {
                    "type": detail["caption_class"],
                    "location": c["location"],
                    "first_mention": c["callout"],
                    **detail,
                }
            )
    for metric, category, attr, unit in [
        (
            "diagram_colored_ink",
            "mechanism",
            "colored_ink_fraction",
            "colored fraction of nonwhite pixels in figure interior",
        ),
        (
            "quant_figure_labels",
            "quantitative",
            "native_label_words",
            "native alphabetic words per quantitative figure",
        ),
        (
            "mechanism_figure_labels",
            "mechanism",
            "native_label_words",
            "native alphabetic words per mechanism figure",
        ),
    ]:
        measured = [
            v for v in visual_roles if v["type"] == category and v.get(attr) is not None
        ]
        if measured:
            anchor = measured[0]
            feature(
                metric,
                med([v[attr] for v in measured]),
                {
                    "page": anchor["location"]["page"],
                    "box": anchor["bbox"],
                    "text": anchor["location"]["text"],
                },
                unit,
            )
    if tables:

        def nearby_headers(c):
            line = c["location"]
            p = pages[line["page"] - 1]
            x, y, r, _ = line["box"]
            top = c["caption_bottom"]
            candidates = [
                a
                for a in p
                if top - 0.3 < a["y"] < top + 55
                and a["size"] <= body_size
                and len(WORDS.findall(a["t"])) <= 8
                and not a["t"].endswith((".", "?", "!"))
                and ((a["col"] == int(x >= 0.493 * a["w"])) or not c["single"])
            ]
            ys = []
            for a in sorted(candidates, key=lambda row: row["y"]):
                if not ys or a["y"] > ys[-1] + 2:
                    ys.append(a["y"])
            return [
                a["t"]
                for a in candidates
                if any(abs(a["y"] - yy) < 2.5 for yy in ys[:2])
            ]

        for c in tables:
            # Retain the matched phrase and any header used as evidence.
            cond = CONDITION.search(c["text"])
            c["condition"] = cond[0] if cond else None
            interior = c.get("interior")
            c["header_region_candidates"] = (
                interior["header_lines"] if interior else nearby_headers(c)[:20]
            )
            if not c["condition"]:
                for short in c["header_region_candidates"]:
                    if len(WORDS.findall(short)) <= 8 and (
                        found := CONDITION.search(short)
                    ):
                        c["condition"] = found[0]
                        c["condition_header"] = short
                        break
        selected = [
            c
            for c in tables
            if COMPARISON_TABLE.search(c["text"])
            or any(
                re.search(r"\b(method|baseline|model)\b", t, re.I)
                for t in c["header_region_candidates"]
            )
        ]
        chosen = (
            min(selected, key=lambda c: int(c["num"]) if c["num"].isdigit() else 10000)
            if selected
            else None
        )
        if chosen:
            chosen["selected_comparison_table"] = True
            detail = chosen.get("interior")
            if detail:
                for name, key, unit in [
                    (
                        "main_table_leaf_columns",
                        "leaf_columns_consensus",
                        "inferred leaf columns, numeric body cells with consensus",
                    ),
                    (
                        "main_table_row_bands",
                        "data_rows_with_digits",
                        "native numeric row bands in comparison table",
                    ),
                    (
                        "main_table_header_question",
                        "header_has_question",
                        "has literal question mark within extracted header",
                    ),
                ]:
                    val = detail.get(key)
                    location = {
                        "page": chosen["location"]["page"],
                        "box": detail["bbox"],
                        "text": " | ".join(detail["header_lines"]),
                    }
                    feature(
                        name, float(val) if val is not None else None, location, unit
                    )
        feature(
            "main_table_condition",
            float(bool(chosen["condition"])) if chosen else None,
            chosen["location"] if chosen else None,
            "recognizable condition in first identifiable comparison table caption or header",
        )
        feature(
            "table_caption_words",
            med([c["words"] for c in tables]),
            tables[0]["location"],
            "median caption words",
        )
        feature(
            "single_column_tables",
            ratio(sum(c["single"] for c in tables), len(tables)),
            tables[0]["location"],
            "fraction by caption span",
        )
    return {
        "title": title,
        "pages": page_count,
        "body_words_detected": word_count,
        "body_font_pt": body_size,
        "sections": sections,
        "measures": measures,
        "objects": caps,
        "visual_role_candidates": visual_roles,
        "rhetorical_pairs": pairs,
        "section_rhetoric": [
            {
                "page": p["lines"][0]["p"],
                "scope": p["scope"],
                "section_role": p["role"],
                "section_name": p["section_name"],
                "sentences": [
                    {
                        "text": s,
                        "words": len(WORDS.findall(s)),
                        "location": evidence_sent(p, s),
                        "cue_roles": classify(s),
                    }
                    for s in p["sentences"]
                ],
            }
            for p in ab + body + app
        ],
        "references_location": loc(first_ref) if first_ref else None,
        "appendix_location": loc(first_app) if first_app else None,
    }
