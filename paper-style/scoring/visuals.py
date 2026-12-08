"""Measure printed figure interiors and ruled table interiors, with traceable crops."""

import collections
import colorsys
import re
import statistics
import pymupdf

WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
PDF_OP = re.compile(
    rb"(?<!\S)(q|Q)(?!\S)|((?:[-+.\d]+\s+){6})cm\b|/([^\s/<>()]+)\s+Do\b"
)


def form_boxes(pg):
    objects = {name: bb for _, name, parent, bb in pg.get_xobjects() if not parent}
    if not objects:
        return []
    data = re.sub(rb"(?s)(?<!\S)BT\b.*?\bET(?!\S)|%[^\r\n]*", b" ", pg.read_contents())
    matrix = pymupdf.Identity
    stack = []
    regions = []
    for match in PDF_OP.finditer(data):
        if match[1] == b"q":
            stack.append(matrix)
        elif match[1] == b"Q":
            matrix = stack.pop() if stack else pymupdf.Identity
        elif match[2]:
            matrix = pymupdf.Matrix(*map(float, match[2].split())) * matrix
        else:
            key = match[3].decode(errors="ignore")
            if key not in objects:
                continue
            r = pymupdf.Rect(objects[key]) * matrix * pg.transformation_matrix
            if r.width > 18 and r.height > 12 and pg.rect.intersects(r):
                regions.append(r)
    return regions


def rounded(r):
    return [round(v, 1) for v in r]


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def bands(words):
    result = []
    for w in sorted(words, key=lambda z: (z[3], z[0])):
        if not result or abs(w[3] - statistics.median(x[3] for x in result[-1])) > 2.2:
            result.append([])
        result[-1].append(w)
    return [sorted(rs, key=lambda z: z[0]) for rs in result]


def cell_chunks(row):
    chunks = []
    for w in row:
        if not chunks or w[0] - chunks[-1][-1][2] > max(5, (w[3] - w[1]) * 0.56):
            chunks.append([])
        chunks[-1].append(w)
    return [" ".join(v[4] for v in chunk) for chunk in chunks]


def table_region(pg, c, objs, rects, words):
    cap = c["location"]["box"]
    cw = pg.rect.width
    rules = [
        r
        for r in rects
        if r.width > 60
        and r.height < 1.75
        and overlap(r, cap) > min(32, (cap[2] - cap[0]) * 0.4)
    ]
    if c["single"]:
        rules = [r for r in rules if r.width < 0.57 * cw]
    else:
        rules = [r for r in rules if r.width > 0.5 * cw]
    if len(rules) < 3:
        return None
    # Try both directions: some proceedings put the caption below the table.
    top, bottom = cap[1], c["caption_bottom"]
    candidates = []
    for below in (True, False):
        viable = sorted(
            [r for r in rules if (r.y0 >= bottom - 4 if below else r.y1 <= top + 3)],
            key=lambda r: r.y0,
            reverse=not below,
        )
        if not viable:
            continue
        edge = viable[0]
        dist = edge.y0 - bottom if below else top - edge.y1
        if dist > 34:
            continue
        same = [
            r for r in viable if abs(r.x0 - edge.x0) < 3 and abs(r.x1 - edge.x1) < 3
        ]
        group = []
        prev = None
        for r in same:
            if prev:
                if abs(prev.y0 - r.y0) > 75:
                    break
                if any(
                    min(prev.y0, r.y0) < o["location"]["box"][1] < max(prev.y0, r.y0)
                    and overlap(r, o["location"]["box"]) > 28
                    for o in objs
                    if o is not c
                ):
                    break
                if abs(r.y0 - prev.y0) < 1:
                    continue
            group.append(r)
            prev = r
        if len(group) < 3:
            continue
        group.sort(key=lambda r: r.y0)
        first, head, last = group[0], group[1], group[-1]
        if head.y0 - first.y0 < 5 or head.y0 - first.y0 > 48:
            continue
        region = pymupdf.Rect(first.x0 - 1, first.y0 - 1, last.x1 + 1, last.y1 + 1)
        header = [
            w
            for w in words
            if region.x0 <= ((w[0] + w[2]) / 2) <= region.x1
            and first.y0 < (w[1] + w[3]) / 2 < head.y0
        ]
        body = [
            w
            for w in words
            if region.x0 <= ((w[0] + w[2]) / 2) <= region.x1
            and head.y0 < (w[1] + w[3]) / 2 < last.y1
        ]
        if not header or not body:
            continue
        hdrs = bands(header)
        data_rows = [
            row for row in bands(body) if any(re.search(r"\d", w[4]) for w in row)
        ]
        chunks = [cell_chunks(row) for row in data_rows]
        lengths = [len(row) for row in chunks if len(row) >= 2]
        if len(lengths) < 2:
            continue
        columns, num = collections.Counter(lengths).most_common(1)[0]
        # A page of tightly printed figures or 2 independent panels can contain
        # several ruled regions. Only emit a column count at majority consensus.
        consensus = num / len(lengths)
        leaves = columns if consensus >= 0.65 else None
        hdr_words = [" ".join(w[4] for w in row) for row in hdrs]
        text = " ".join(hdr_words)
        sample_first_cells = [row[0] for row in chunks if len(row) >= 2]
        output = {
            "bbox": rounded(region),
            "evidence": "parallel table rules + header delimiter + digit-bearing native baselines",
            "caption_position": "above" if below else "below",
            "header_lines": hdr_words,
            "header_levels_inferred": len(hdrs),
            "header_has_question": ("?" in text),
            "data_rows_with_digits": len(data_rows),
            "leaf_columns_consensus": leaves,
            "column_consensus": round(consensus, 3),
            "first_column_entries": sample_first_cells,
            "multiple_panel_warning": False,
        }
        if sum(len(s.split()) for s in hdr_words) > 60:
            continue
        candidates.append((dist, output))
    if not candidates:
        return None
    return min(candidates, key=lambda x: x[0])[1]


def figure_region(pg, c, forms, clusters, words):
    cap = c["location"]["box"]
    y = cap[1]
    width = pg.rect.width

    def useful(rect, limit):
        return (
            rect.width > 24
            and rect.height > 13
            and rect.y1 <= y + 1.5
            and -1.5 <= y - rect.y1 < limit
            and overlap(rect, cap) > min((cap[2] - cap[0]) * 0.30, 20)
            and (not c["single"] or rect.width < 0.58 * width)
        )

    near = [r for r in forms if useful(r, 60)]
    origin = "placed PDF form/image"
    if not near:
        near = [r for r in clusters if useful(r, 42)]
        origin = "vector drawing cluster"
    if not near:
        return None
    d = min(abs(y - r.y1) for r in near)
    level = [r for r in near if abs(y - r.y1) < d + 6]
    bbox = pymupdf.Rect(level[0])
    for r in level[1:]:
        bbox.include_rect(r)
    if bbox.y0 < 32 or bbox.height > 350:
        return None
    bbox = bbox & pg.rect
    bbox.y1 = min(bbox.y1, y - 0.5)
    if bbox.is_empty:
        return None
    fw = [
        w
        for w in words
        if bbox.x0 - 1 <= (w[0] + w[2]) / 2 <= bbox.x1 + 1
        and bbox.y0 - 1 <= (w[1] + w[3]) / 2 <= bbox.y1 + 1
    ]
    tokens = [
        item
        for w in fw
        for item in WORD.findall(w[4])
        if len(item) > 1 and not re.fullmatch(r"[a-z]", item)
    ]
    markers = sorted(
        {m[1].lower() for w in fw if (m := re.fullmatch(r"\(([a-hA-H])\)", w[4]))}
    )
    pix = pg.get_pixmap(
        matrix=pymupdf.Matrix(0.7, 0.7),
        clip=bbox,
        colorspace=pymupdf.csRGB,
        annots=False,
    )
    bins = collections.Counter()
    ink = 0
    raw = pix.samples
    for red, green, blue in zip(raw[::3], raw[1::3], raw[2::3]):
        if min(red, green, blue) > 228:
            continue
        ink += 1
        hue, sat, val = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
        if sat > 0.20 and val > 0.18:
            bins[int(hue * 12) % 12] += 1
    if ink < 45:
        return None
    title = c["text"]
    fam = (
        "mechanism"
        if re.search(
            r"\b(?:architecture|pipeline|workflow|mechanism|diagram|schematic|overview)\b",
            title,
            re.I,
        )
        else "quantitative"
        if re.search(
            r"\b(?:performance|curve|error|accuracy|perplexity|trade.?off|ablation|latency|speed|scores?|distribution|loss|rate|measurements?|results?|comparison)\b",
            title,
            re.I,
        )
        else "other"
    )
    return {
        "bbox": rounded(bbox),
        "evidence": origin,
        "caption_class": fam,
        "native_label_words": len(tokens) if tokens else None,
        "label_sample": tokens[:36],
        "panel_markers": markers or None,
        "colored_ink_fraction": round(sum(bins.values()) / ink, 4),
        "dominant_hue_bins": sum(
            v >= max(4, 0.07 * sum(bins.values())) for v in bins.values()
        )
        if bins
        else 0,
        "component_regions": len(level),
        "units": "colored pixels among nonwhite ink; native word count omits outlines and imagery",
    }


def measure_interiors(path, objects):
    by_page = collections.defaultdict(list)
    for c in objects:
        if c["type"] in ("figure", "table"):
            by_page[c["location"]["page"]].append(c)
    with pymupdf.open(path) as doc:
        for num, group in by_page.items():
            pg = doc[num - 1]
            words = pg.get_text("words")
            drawings = pg.get_drawings()
            rects = [d["rect"] for d in drawings]
            figs = any(c["type"] == "figure" for c in group)
            forms = (
                (
                    form_boxes(pg)
                    + [pymupdf.Rect(d["bbox"]) for d in pg.get_image_info()]
                )
                if figs
                else []
            )
            clusters = (
                pg.cluster_drawings(drawings=drawings)
                if figs and hasattr(pg, "cluster_drawings") and drawings
                else []
            )
            for c in group:
                detail = (
                    figure_region(pg, c, forms, clusters, words)
                    if c["type"] == "figure"
                    else table_region(pg, c, group, rects, words)
                )
                c["interior"] = detail
