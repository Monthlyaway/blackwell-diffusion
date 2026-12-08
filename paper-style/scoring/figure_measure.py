"""Physical print measurements from a figure's interior, excluding its caption."""

from __future__ import annotations

import collections
import colorsys
import re
import statistics

import numpy as np
import pymupdf

from scoring.extract import extract

QUANT = re.compile(
    r"\b(?:axis|axes|error bars?|curve[s]?|bars?|scatter|accuracy|perplexity|performance|comparison|agreement|error|trade.?off|histogram|latency|baseline|results?|standard deviation|standard error|versus|vs\.?|distribution|top[- ]one|speedup|pareto|rate|loss|scores?)\b",
    re.I,
)
MECH = re.compile(
    r"\b(?:pipeline|architecture|workflow|schematic|block diagram|encoder|decoder|flowchart|illustration of the|overview of|algorithm overview|the overall framework|mechanism|procedure|operator|computational graph)\b",
    re.I,
)
QUAL = re.compile(
    r"\b(?:generated images|qualitative results|sample images|example images|visual examples|image samples|sample generations|reconstructed images)\b",
    re.I,
)
NUM = re.compile(r"^[+−-]?(?:[0-9]+(?:[.,][0-9]+)?|[.][0-9]+)(?:%|[kKMGT])?$")
HUES = [
    "red",
    "orange",
    "yellow",
    "yellow-green",
    "green",
    "spring green",
    "cyan",
    "azure",
    "blue",
    "violet",
    "magenta",
    "rose",
]


def median(vals):
    return float(statistics.median(vals)) if vals else None


def small(v):
    return None if v is None else round(float(v), 5)


def quant(v, q):
    return float(np.quantile(v, q)) if len(v) else None


def norm_face(name):
    return re.sub(r"^[A-Z]{6}\+", "", name or "").strip()


def broad_face(face, flags):
    name = face.lower()
    if re.search(r"cm(mi|sy|ex)|math|symbol|dingbat|stix.*(?:math|size)", name):
        return "math/symbol"
    if re.search(r"mono|courier|cmtt|typewriter|menlo|consolas", name):
        return "mono"
    if re.search(
        r"helvet|arial|sans|cmss|lmss|liberationsans|calibri|frutiger|dejavu.*sans|verdana|nimbussan|nimbus.*sans|myriad|tahoma|roboto|lato",
        name,
    ):
        return "sans"
    if re.search(
        r"times|roman|serif|cmr\d|cmbx|cmti|lmr\d|palatino|georgia|cambria|stix|libertine|nimbusrom|minion|utopia",
        name,
    ):
        return "serif"
    if flags & 8:
        return "mono"
    if flags & 4:
        return "serif"
    return "unknown"


def get_fonts(pg, box):
    glyphs = []
    faces = collections.Counter()
    families = collections.Counter()
    data = pg.get_text("dict", clip=box, flags=pymupdf.TEXTFLAGS_TEXT)
    native_spans = 0
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span["text"]
                # Embedded math/Greek, units and lone sub/superscripts are reported
                # in the face inventory; only real text/numeric labels set the size.
                count = sum(ch.isalnum() for ch in text)
                if not count:
                    continue
                sz = span["size"]
                face = norm_face(span["font"])
                family = broad_face(face, span.get("flags", 0))
                faces[face] += count
                families[family] += count
                if family != "math/symbol" and 1 <= sz <= 80:
                    native_spans += 1
                    glyphs.extend([sz] * count)
    total = sum(families.values())
    known = {k: v for k, v in families.items() if k in {"serif", "sans", "mono"}}
    dominant = (
        max(known, key=known.get)
        if known and sum(known.values()) >= 0.65 * max(total, 1)
        else None
    )
    return {
        "font_size_pt": small(quant(glyphs, 0.5))
        if len(glyphs) >= 8 and native_spans >= 3
        else None,
        "font_p10_pt": small(quant(glyphs, 0.1))
        if len(glyphs) >= 8 and native_spans >= 3
        else None,
        "dominant_family": dominant if native_spans >= 3 else None,
        "native_label_glyphs": len(glyphs),
        "native_label_spans": native_spans,
        "families": dict(families.most_common()),
        "faces": dict(faces.most_common(12)),
    }


def chroma(pg, box):
    # At 1.5 samples/printed pt most embedded curves are represented by ink.
    # Quantiles / per-bin median colors prevent anti-alias shades becoming colors.
    pix = pg.get_pixmap(
        matrix=pymupdf.Matrix(1.5, 1.5),
        colorspace=pymupdf.csRGB,
        clip=box,
        alpha=False,
        annots=False,
    )
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(-1, 3)
    if len(arr) == 0:
        return {}
    values = arr.astype(np.float32) / 255.0
    mx = values.max(axis=1)
    mn = values.min(axis=1)
    ink = mn < 0.89
    chromatic = (
        ink
        & ((mx - mn) >= 0.12)
        & ((mx - mn) / np.maximum(mx, 0.00001) >= 0.23)
        & (mx > 0.18)
    )
    nink = int(ink.sum())
    ncol = int(chromatic.sum())
    if nink < 75:
        return {"ink_pixels": nink}
    palette = []
    if ncol >= 12:
        col = arr[chromatic]
        un, ct = np.unique(col, axis=0, return_counts=True)
        by_hue = collections.defaultdict(list)
        for rgb, count in zip(un, ct):
            h, _, _ = colorsys.rgb_to_hsv(*(rgb / 255))
            bucket = int((12 * h + 0.5) % 12)
            by_hue[bucket].append((int(count), rgb))
        for key, sp in by_hue.items():
            cnt = sum(q for q, _ in sp)
            if cnt < max(8, 0.065 * ncol):
                continue
            rgb = max(sp, key=lambda x: x[0])[1]
            palette.append(
                {
                    "hue": HUES[key],
                    "representative_hex": "#" + "".join(f"{int(v):02X}" for v in rgb),
                    "fraction_of_chromatic_ink": small(cnt / ncol),
                }
            )
        palette.sort(key=lambda x: -x["fraction_of_chromatic_ink"])
    return {
        "chromatic_share": small(ncol / nink),
        "color_count": len(palette),
        "dominant_hues": palette,
        "ink_pixels": nink,
        "background_near_white_share": small(float((mn > 0.93).mean())),
    }


def get_strokes(pg, box, drawings):
    rule = []
    series = []
    connectors = []
    dashes = []
    axis_h = axis_v = False
    for d in drawings:
        if (
            d.get("type") not in {"s", "fs"}
            or d.get("width") is None
            or d.get("color") is None
            or d.get("stroke_opacity", 1) < 0.12
        ):
            continue
        r = d["rect"]
        w = float(d["width"])
        if w <= 0 or not (
            box.x0 - 1.5 <= r.x0
            and r.x1 <= box.x1 + 1.5
            and box.y0 - 1.5 <= r.y0
            and r.y1 <= box.y1 + 1.5
        ):
            continue
        if not 0.01 <= w <= 40:
            continue
        rw, rh = r.width, r.height
        if max(rw, rh) < max(5, min(box.width, box.height) * 0.065):
            continue
        color = d["color"]
        if len(color) != 3:
            continue
        if min(color) > 0.95:
            continue
        segment = d["items"]
        horizontal = rh <= max(0.6, 0.012 * rw) and rw >= 0.20 * box.width
        vertical = rw <= max(0.6, 0.012 * rh) and rh >= 0.20 * box.height
        neutral = (max(color) - min(color)) < 0.13
        if neutral and (horizontal or vertical):
            rule.append(w)
            axis_h |= horizontal
            axis_v |= vertical
        no_fill = d.get("fill") is None
        if (
            no_fill
            and (not (horizontal or vertical) or not neutral)
            and (rw >= 0.20 * box.width or rh >= 0.18 * box.height)
            and len(segment) >= 1
        ):
            series.append(w)
        if no_fill and not (rw >= 0.92 * box.width and rh >= 0.92 * box.height):
            connectors.append(w)
            dashes.append(bool(re.search(r"\[\s*[-+.0-9]", d.get("dashes") or "")))
    return {
        "axis_rule_pt": small(median(rule)) if len(rule) >= 2 else None,
        "series_stroke_pt": small(median(series)) if len(series) >= 2 else None,
        "diagram_line_pt": small(median(connectors)) if len(connectors) >= 3 else None,
        "dash_fraction": small(statistics.mean(dashes)) if len(dashes) >= 3 else None,
        "qualifying_axis_paths": len(rule),
        "qualifying_data_paths": len(series),
        "qualifying_open_paths": len(connectors),
        "axis_pair_detected": axis_h and axis_v,
    }


def infer(caption, numeric, strokes):
    if QUAL.search(caption):
        return "qualitative", "caption: image examples"
    axis_evidence = strokes.get("axis_pair_detected") and numeric >= 3
    if axis_evidence and not MECH.search(caption):
        return "quantitative", "numeric ticks and orthogonal guide candidates"
    if MECH.search(caption) and not axis_evidence:
        return "mechanism", "caption: method/architecture terms; no paired numeric axes"
    if QUANT.search(caption) and numeric >= 3:
        return "quantitative", "caption: metric/plot terms plus numeric labels"
    if axis_evidence and QUANT.search(caption):
        return "quantitative", "caption and paired numeric axes"
    return "unknown", "visual family ambiguous"


def measure(pg, box, caption, known=None, drawings=None):
    box = pymupdf.Rect(box) & pg.rect
    if box.is_empty or min(box.width, box.height) < 10:
        return None
    fonts = get_fonts(pg, box)
    palette = chroma(pg, box)
    strokes = get_strokes(pg, box, pg.get_drawings() if drawings is None else drawings)
    words = pg.get_text("words", clip=box)
    numeric = sum(bool(NUM.match(w[4])) for w in words)
    category, method = infer(caption, numeric, strokes)
    inferred = category
    if known and known in {
        "quantitative",
        "mechanism",
        "qualitative",
        "mixed",
        "other",
    }:
        category = known
        method = "reviewed visual family"
    # A candidate class is only used to choose its own reference. Text, photos and
    # unrecognized forms do not inherit a quantitative chart's stroke preferences.
    return {
        "family": category,
        "class_evidence": method,
        "auto_family": inferred,
        "body_box": [round(float(n), 2) for n in box],
        "width_pt": small(box.width),
        "height_pt": small(box.height),
        "numeric_labels": numeric,
        "font": fonts,
        "palette": palette,
        "strokes": strokes,
        "values": {
            "font_size_pt": fonts["font_size_pt"],
            "dominant_family": fonts["dominant_family"],
            "chromatic_share": palette.get("chromatic_share"),
            "color_count": palette.get("color_count"),
            "axis_rule_pt": strokes["axis_rule_pt"]
            if category == "quantitative"
            else None,
            "series_stroke_pt": strokes["series_stroke_pt"]
            if category == "quantitative"
            else None,
            "diagram_line_pt": strokes["diagram_line_pt"]
            if category == "mechanism"
            else None,
        },
    }


def manuscript(path, overrides=None):
    profile = extract(path)
    caps = [c for c in profile["objects"] if c["type"] == "figure"]
    by_key = {str(o["number"]): o for o in (overrides or [])}
    output = []
    with pymupdf.open(path) as doc:
        bypage = {}
        seen = set()
        for c in caps:
            n = c["num"]
            over = by_key.get(n, {})
            if over.get("page") and int(over["page"]) != c["location"]["page"]:
                over = {}
            auto = c.get("interior") or {}
            box = over.get("box") or auto.get("bbox")
            p = c["location"]["page"]
            seen.add(n)
            case = {
                "number": n,
                "page": p,
                "span": over.get("span") or ("single" if c["single"] else "double"),
                "caption": c["text"],
                "bbox_source": over.get("origin")
                if over.get("box")
                else auto.get("evidence"),
            }
            if box:
                if p not in bypage:
                    bypage[p] = doc[p - 1].get_drawings()
                item = measure(
                    doc[p - 1], box, c["text"], over.get("family"), bypage[p]
                )
                if item:
                    case.update(item)
            output.append(case)
        # Independently reviewed boxes can restore a figure missed by a parser.
        for n, over in by_key.items():
            if n in seen or not over.get("box"):
                continue
            p = int(over["page"])
            pg = doc[p - 1]
            caption = over.get("caption", "")
            item = measure(pg, over["box"], caption, over.get("family"))
            if item:
                output.append(
                    {
                        "number": n,
                        "page": p,
                        "span": over.get("span"),
                        "caption": caption,
                        "bbox_source": over.get("origin"),
                        **item,
                    }
                )
    return {"pages": profile["pages"], "title": profile["title"], "figures": output}
