"""Audit numbered main-text floats against their printed geometry and optional TeX.

Use audit_objects(pdf, tex=None, extracted=None). All boxes use unrotated PDF
points from the upper left. A source mismatch yields span=None, conflict=True.
"""

from collections import defaultdict
from pathlib import Path
import re

import pymupdf as fitz


def _tex_text(tex):
    if tex is None:
        return ""
    entry = None
    if isinstance(tex, Path) or (
        isinstance(tex, str)
        and "\n" not in tex
        and len(tex) < 1000
        and "\\" not in tex
        and Path(tex).exists()
    ):
        entry = Path(tex).resolve()
        if entry.is_dir():
            standard = entry / "main.tex"
            if standard.is_file():
                entry = standard
            else:
                opt = [
                    v
                    for v in sorted(entry.glob("*.tex"))
                    if "\\documentclass" in v.read_text(errors="replace")
                ]
                if len(opt) != 1:
                    raise ValueError("Provide a unique TeX entry file.")
                entry = opt[0]
        if not entry.is_file():
            raise FileNotFoundError(entry)
    root = entry.parent if entry else None

    def expand(text, folder, parents):
        text = re.sub(r"(?<!\\)%[^\n]*", "", text)
        text = re.sub(
            r"\\begin\{(verbatim\*?|lstlisting|comment)\}.*?\\end\{\1\}",
            "",
            text,
            flags=re.S,
        )

        def inc(m):
            if root is None:
                return ""
            value = (m[1] or m[2]).strip()
            if "\\" in value or Path(value).is_absolute():
                return ""
            name = Path(value)
            if not name.suffix:
                name = name.with_suffix(".tex")
            for candidate in (root / name, folder / name):
                path = candidate.resolve()
                if root not in path.parents or path in parents:
                    continue
                if path.is_file():
                    return (
                        "\n"
                        + expand(
                            path.read_text(errors="replace"),
                            path.parent,
                            parents | {path},
                        )
                        + "\n"
                    )
            return ""

        return re.sub(r"\\(?:input|include)\s*(?:\{([^{}]+)\}|([^\s{}%]+))", inc, text)

    return expand(
        entry.read_text(errors="replace") if entry else str(tex),
        root,
        {entry} if entry else set(),
    )


def source_objects(tex):
    """Return (kind, source ordinal) records including source-only floats.

    number is None when numbering might differ from lexical order. In that case
    the dictionary key remains the source ordinal and must not be used for PDF pairing.
    """
    source = _tex_text(tex)
    source = re.split(
        r"\\(?:appendix\b|begin\s*\{appendices\}|bibliography\s*\{|printbibliography\b)",
        source,
        maxsplit=1,
    )[0]
    observed = {}
    serial = defaultdict(int)
    adjustments = defaultdict(list)
    for cmd in re.finditer(
        r"\\(?:setcounter|addtocounter|counterwithin|counterwithout|numberwithin)\*?\s*\{(figure|table)\}|\\(?:renewcommand|def)\s*\{?\\the(figure|table)\b|\\captionof\s*\{(figure|table)\}",
        source,
    ):
        adjustments[next(v for v in cmd.groups() if v)].append(cmd.start())
    for m in re.finditer(
        r"\\begin\s*\{(figure|table)(\*?)\}(.*?)\\end\s*\{\1\2\}", source, re.S
    ):
        captures = list(re.finditer(r"\\caption\s*(?:\[|\{)", m[3]))
        if not captures:
            continue
        kind = m[1]
        serial[kind] += 1
        if len(captures) != 1 or re.search(
            r"\\ContinuedFloat\b|\\captionlistentry\b", m[3]
        ):
            adjustments[kind].append(m.start())
        label = re.search(r"\\label\s*\{([^{}]+)\}", m[3])
        reliable = not any(loc < m.end() for loc in adjustments[kind])
        observed[kind, serial[kind]] = {
            "kind": kind,
            "number": serial[kind] if reliable else None,
            "ordinal": serial[kind],
            "reliable_number": reliable,
            "span": "double" if m[2] else "single",
            "label": label[1] if label else None,
            "source_offset": m.start(),
        }
    return observed


def _rules(page):
    result = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                x, X = sorted((a.x, b.x))
                y = a.y
                if abs(a.y - b.y) > 1:
                    continue
            elif item[0] == "re":
                box = item[1]
                x, X, y = box.x0, box.x1, box.y0
                if box.height > 1.7:
                    continue
            else:
                continue
            if (
                X - x > page.rect.width * 0.16
                and page.rect.height * 0.078 < y < page.rect.height * 0.94
            ):
                result.append((y, x, X))
    return sorted(set((round(y, 2), round(x, 2), round(X, 2)) for y, x, X in result))


def _table(page, obj, all_caps):
    cap = obj["location"]["box"]
    bottom = obj.get("caption_bottom") or cap[3]
    # Find the closest rules above or below, requiring a shared horizontal
    # center with the caption. Reject partial lines at the page-wide header.
    midpoint = (cap[0] + cap[2]) / 2
    pairs = []
    for direction in (1, -1):
        anchor = bottom if direction == 1 else cap[1]
        eligible = [
            r
            for r in _rules(page)
            if r[1] - 9 < midpoint < r[2] + 9 and (r[0] - anchor) * direction >= -1
        ]
        eligible.sort(key=lambda z: (z[0] - anchor) * direction)
        if not eligible:
            continue
        y, x, X = eligible[0]
        if (y - anchor) * direction > 35:
            continue
        anchors = [
            q["location"]["box"]
            for q in all_caps
            if q is not obj and q["location"]["page"] == obj["location"]["page"]
        ]
        bounds = [
            (b[1] - anchor) * direction
            if direction == 1
            else (b[3] - anchor) * direction
            for b in anchors
            if min(X, b[2]) - max(x, b[0]) > min(60, 0.32 * (X - x))
        ]
        limit = min(
            [z for z in bounds if z > 4]
            + [
                min(
                    450,
                    (page.rect.height * 0.92 - anchor)
                    if direction == 1
                    else (anchor - page.rect.height * 0.078),
                )
            ]
        )
        edges = [eligible[0]]
        for r in eligible[1:]:
            if (r[0] - anchor) * direction > limit:
                break
            if abs(edges[-1][0] - r[0]) > 110:
                break
            if abs(x - r[1]) < 6 and abs(X - r[2]) < 6:
                edges.append(r)
        if len(edges) < 2:
            continue
        top, end = sorted((edges[0][0], edges[-1][0]))
        if end - top < 12:
            continue
        score = (
            min(4, len(edges))
            - 0.10 * max(0, (y - anchor) * direction)
            + (0.2 if direction == 1 else 0)
        )
        pairs.append((score, [x, top, X, end], direction, len(edges)))
    if not pairs:
        return None, "No sufficiently supported table boundaries in the PDF."
    _, box, dr, n = max(pairs, key=lambda z: z[0])
    return box, f"{n} aligned horizontal table rules " + (
        "below" if dr == 1 else "above"
    ) + " caption."


def _occupancy(box, W):
    if not box:
        return None
    x, _, X, _ = box
    w = X - x
    if x < W * 0.45 and X > W * 0.55 and w >= 0.47 * W:
        return "double"
    if (X <= W * 0.505 or x >= W * 0.475) and w <= W * 0.44:
        return "single"
    return None


def _repeated_captions(doc, objects, extracted):
    """Recover distinct caption positions collapsed by the historical v1 extractor."""
    anchor = {(o["type"], str(o["num"])): o["location"] for o in objects}
    stops = [
        extracted.get(k)
        for k in ("references_location", "appendix_location")
        if extracted.get(k)
    ]
    stop = min(stops, key=lambda r: r["page"]) if stops else None
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    prefix = re.compile(r"^\s*(Figure|Fig\.|Table)\s+(\d+)\s*[.:]\s*", re.I)
    candidates = defaultdict(list)
    for page in doc:
        n = page.number + 1
        if stop and n > stop["page"]:
            break
        for block in page.get_text("dict", flags=flags)["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()
                m = prefix.match(text)
                if not m:
                    continue
                key = ("table" if m[1].lower() == "table" else "figure", m[2])
                box = line["bbox"]
                if key not in anchor:
                    continue
                if stop and n == stop["page"] and stop.get("box"):
                    boundary = stop["box"]
                    mid = page.rect.width / 2
                    if (box[0] >= mid, box[1]) >= (boundary[0] >= mid, boundary[1] - 1):
                        continue
                # Restrict candidates to matching styled caption prefixes. A
                # free-standing prose reference 'Figure 1 shows ...' has no
                # caption punctuation and never enters this list.
                style = (
                    spans[0]["font"],
                    int(spans[0]["flags"]),
                    float(spans[0]["size"]),
                )
                candidates[key].append((n, box, style, text))
    duplicates = []
    for (kind, num), lines in candidates.items():
        loc = anchor[kind, num]
        p = loc["page"]
        box = loc["box"]
        original = next(
            (
                line
                for line in lines
                if line[0] == p
                and abs(line[1][0] - box[0]) <= 4
                and abs(line[1][1] - box[1]) <= 4
            ),
            None,
        )
        if not original:
            continue
        font, flags, size = original[2]
        for n, b, style, text in lines:
            if n == p and abs(b[0] - box[0]) <= 4 and abs(b[1] - box[1]) <= 4:
                continue
            if style[:2] != (font, flags) or abs(style[2] - size) > 0.35:
                continue
            duplicates.append(
                {
                    "type": kind,
                    "num": num,
                    "scope": "body",
                    "location": {"page": n, "box": list(b), "text": text},
                    "text": text,
                    "caption_bottom": b[3],
                }
            )
    return duplicates


def audit_objects(pdf, tex=None, extracted=None):
    from scoring.extract import extract

    pdf = Path(pdf)
    data = extract(pdf) if extracted is None else extracted
    source = source_objects(tex)
    objs = [
        o
        for o in data["objects"]
        if o.get("scope") in ("front", "body") and o.get("type") in ("figure", "table")
    ]
    out = []
    seen = set()
    with fitz.open(pdf) as doc:
        objs += _repeated_captions(doc, objs, data)
        for obj in objs:
            kind = obj["type"]
            num = str(obj["num"])
            if not num.isdigit():
                continue
            key = (kind, int(num))
            phys = obj["location"]["page"]
            loc = obj["location"].get("box") or (0, 0, 0, 0)
            signature = (key, phys, round(loc[0]), round(loc[1]), obj.get("text"))
            if signature in seen:
                continue
            seen.add(signature)
            page = doc[phys - 1]
            method = ""
            if kind == "table":
                box, method = _table(page, obj, objs)
            else:
                it = obj.get("interior") or {}
                box = it.get("bbox")
                method = it.get("evidence") or "No independent figure bounds."
            actual = _occupancy(box, page.rect.width)
            src = source.get(key, {})
            declared = src.get("span") if src.get("reliable_number") else None
            label = src.get("label") if src.get("reliable_number") else None
            conflict = bool(actual and declared and actual != declared)
            span = None if conflict else actual
            out.append(
                {
                    "kind": kind,
                    "number": int(num),
                    "page": phys,
                    "span": span,
                    "bbox": [round(v, 2) for v in box] if box else None,
                    "caption": obj.get("text"),
                    "caption_bbox": obj["location"].get("box"),
                    "first_mention": obj.get("callout"),
                    "geometry_evidence": {
                        "method": method,
                        "physical_span": actual,
                        "body_width_pt": round(box[2] - box[0], 2) if box else None,
                        "page_width_pt": round(page.rect.width, 2),
                        "uncertain": actual is None,
                        "source_pdf_conflict": conflict,
                    },
                    "tex_span": declared,
                    "tex_label": label,
                    "source_number_reliable": src.get("reliable_number"),
                    "conflict": conflict,
                }
            )
    multiplicity = defaultdict(int)
    for r in out:
        multiplicity[r["kind"], r["number"]] += 1
    for r in out:
        duplicate = multiplicity[r["kind"], r["number"]] > 1
        r["duplicate_number"] = duplicate
        if duplicate:
            r["tex_label"] = None
            r["tex_span"] = None
            r["span"] = None
            r["conflict"] = True
            r["geometry_evidence"]["source_pdf_conflict"] = True
            r["geometry_evidence"]["note"] = (
                "Distinct PDF captions share one number; source pairing is ambiguous."
            )
    return out
