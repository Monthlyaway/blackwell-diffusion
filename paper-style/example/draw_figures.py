"""Draw self-contained vector figures from the numerical experiment."""

from pathlib import Path
import json
import math
import argparse
import shutil
import tempfile

import fitz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--data", type=Path, default=Path("results"), help="Directory from reproduce.py"
)
parser.add_argument("--output", type=Path, default=Path("figures"))
options = parser.parse_args()
DATA = options.data
ROWS = json.loads((DATA / "summary.json").read_text())
COLORS = {
    "one": (0.38, 0.43, 0.48),
    "fixed": (0.71, 0.36, 0.12),
    "split": (0.06, 0.38, 0.50),
    "oracle": (0.47, 0.38, 0.56),
}
LABELS = {
    "one": "One group",
    "fixed": "Fixed halves",
    "split": "Calibrated",
    "oracle": "Oracle",
}
INK = (0.15, 0.16, 0.17)
GRID = (0.82, 0.84, 0.85)


def subset(method, **kw):
    args = dict(ratio=8, drift=False, bits=4, cal_n=256, method=method)
    args.update(kw)
    return next(r for r in ROWS if all(r[k] == v for k, v in args.items()))


def line(page, a, b, color=INK, width=1):
    page.draw_line(a, b, color=color, width=width)


def label(p, x, y, s, size=9, color=INK, align="left", bold=False):
    font = "hebo" if bold else "helv"
    w = fitz.get_text_length(s, fontname=font, fontsize=size)
    off = {"left": 0, "right": w, "center": w / 2}[align]
    p.insert_text((x - off, y), s, fontsize=size, fontname=font, color=color)


def keys(p, x, y, color, mode, label_text):
    line(p, (x, y), (x + 12, y), color, 1.8)
    marker(p, x + 6, y, color, mode, 2.5)
    label(p, x + 16, y + 3, label_text, 8.5)


def marker(p, x, y, color, mode, rad=3):
    if mode == "one":
        p.draw_circle((x, y), rad, color=color, fill=(1, 1, 1), width=1.1)
    elif mode == "fixed":
        p.draw_rect(
            (x - rad, y - rad, x + rad, y + rad), color=color, fill=(1, 1, 1), width=1.1
        )
    else:
        p.draw_polyline(
            [
                (x, y - rad - 0.5),
                (x - rad - 0.4, y + rad),
                (x + rad + 0.4, y + rad),
                (x, y - rad - 0.5),
            ],
            color=color,
            fill=color,
            width=0.8,
        )


def schematic(p):
    groups = [
        ("Calibration keys", "Column RMS", "Four largest"),
        ("New key", "Gather groups", "Round & pack"),
    ]
    for row, (a, b, c) in enumerate(groups):
        y = 16 + row * 74
        for i, t in enumerate((a, b, c)):
            x = 6 + i * 101
            p.draw_rect(
                (x, y, x + 83, y + 24),
                color=INK,
                width=0.8,
                fill=(0.72, 0.87, 0.91) if row == 0 else (0.94, 0.94, 0.94),
            )
            label(p, x + 41.5, y + 15, t, 9, align="center", bold=True)
            if i < 2:
                arrow(p, (x + 85, y + 12), (x + 98, y + 12))
    line(p, (249, 40), (249, 61), INK, 0.8)
    line(p, (249, 61), (149, 61), INK, 0.8)
    arrow(p, (149, 61), (149, 86))
    label(p, 160, 56, "shared indices", 8)
    label(p, 8, 61, "once per cache", 8.3, COLORS["split"])
    label(p, 8, 129, "once per key", 8.3, COLORS["fixed"])
    label(p, 296, 129, "32 codes + 2 scales", 8.3, align="right")


def arrow(p, a, b):
    line(p, a, b)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for diff in (-0.52, 0.52):
        line(
            p,
            b,
            (b[0] - 4 * math.cos(ang + diff), b[1] - 4 * math.sin(ang + diff)),
            width=0.9,
        )


def chart(p, mode):
    x0, x1, y0, y1 = 35, 288, 38, 145
    xticks = (
        ([1, 2, 4, 8, 16], "Channel scale ratio")
        if mode == "separation"
        else ([3, 4, 6, 8], "Signed code width (bits)")
    )
    xs, title = xticks

    def xfun(i):
        return x0 + (x1 - x0) * i / (len(xs) - 1)

    def yfun(y):
        return y1 - y * (y1 - y0) / 100

    label(p, x0, 24, "Top-one agreement (%)", 9)
    for y in (0, 25, 50, 75, 100):
        yp = yfun(y)
        line(p, (x0, yp), (x1, yp), GRID, 0.55)
        label(p, x0 - 5, yp + 3, str(y), 8, align="right")
    line(p, (x0, y0), (x0, y1), width=0.75)
    line(p, (x0, y1), (x1, y1), width=0.75)
    for i, m in enumerate(("one", "fixed", "split")):
        color = COLORS[m]
        coords = []
        for j, v in enumerate(xs):
            row = subset(m, **({"ratio": v} if mode == "separation" else {"bits": v}))
            x = xfun(j)
            y = yfun(100 * row["agreement"])
            err = row["agreement_se"] * (y1 - y0)
            line(p, (x, y - err), (x, y + err), color, 0.75)
            coords.append((x, y))
        p.draw_polyline(coords, color=color, width=1.55)
        for x, y in coords:
            marker(p, x, y, color, m)
        keys(p, 37 + i * 88, 7, color, m, LABELS[m])
    for j, v in enumerate(xs):
        label(p, xfun(j), 158, str(v), 8.5, align="center")
    label(p, (x1 + x0) / 2, 174, title, 9, align="center")


def shift(p):
    x0, x1 = 90, 286
    y0, y1 = 40, 139

    def xpos(v):
        return x0 + v * (x1 - x0)

    for x in (0, 0.25, 0.5, 0.75, 1):
        line(p, (xpos(x), y0 - 12), (xpos(x), y1 + 5), GRID, 0.6)
        label(p, xpos(x), 159, str(int(x * 100)), 8, align="center")
    label(p, (x0 + x1) / 2, 175, "Top-one agreement (%)", 9, align="center")
    for i, m in enumerate(("one", "fixed", "split", "oracle")):
        y = y0 + i * 32
        label(p, x0 - 7, y + 2, LABELS[m], 9, align="right")
        a = xpos(subset(m)["agreement"])
        b = xpos(subset(m, drift=True)["agreement"])
        line(p, (a, y - 3), (b, y + 3), COLORS[m], 1)
        p.draw_circle((a, y - 3), 3.6, color=COLORS[m], fill=COLORS[m], width=1.1)
        p.draw_circle((b, y + 3), 3.6, color=COLORS[m], fill=(1, 1, 1), width=1.1)
    for x, t, fill in [(92, "Stable", INK), (172, "Shifted", (1, 1, 1))]:
        p.draw_circle((x, 12), 3.2, color=INK, fill=fill, width=1)
        label(p, x + 8, 15, t, 8.5)


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, h in (
        ("overview", 139),
        ("separation", 183),
        ("shift", 183),
        ("precision", 183),
        ("margin", 183),
        ("turnover", 183),
    ):
        doc = fitz.open()
        p = doc.new_page(width=300, height=h)
        if name == "overview":
            schematic(p)
        elif name == "shift":
            shift(p)
        elif name in ("margin", "turnover"):
            diagnostic_chart(p, name)
        else:
            chart(p, name)
        doc.save(directory / (name + ".pdf"))
        doc.close()


def diagnostic(shift=0, query="matched", method="split"):
    import csv

    with (DATA / "diagnostic-summary.csv").open() as f:
        return next(
            {k: (float(v) if k not in ("query", "method") else v) for k, v in r.items()}
            for r in csv.DictReader(f)
            if int(r["shift"]) == shift
            and r["query"] == query
            and r["method"] == method
        )


def diagnostic_chart(p, mode):
    x0, x1, y0, y1 = 36, 287, 39, 145
    xs = [1, 2, 3, 4] if mode == "margin" else [0, 1, 2, 3, 4]
    methods = ["fixed", "split"] if mode == "margin" else ["fixed", "split", "oracle"]

    def yfun(y):
        return y1 - (y1 - y0) * y

    def xfun(i):
        return x0 + (x1 - x0) * i / (len(xs) - 1)

    for y in [0, 0.25, 0.5, 0.75, 1]:
        yp = yfun(y)
        line(p, (x0, yp), (x1, yp), GRID, 0.55)
        label(p, x0 - 5, yp + 3, str(int(y * 100)), 8, align="right")
    line(p, (x0, y0), (x0, y1), width=0.75)
    line(p, (x0, y1), (x1, y1), width=0.75)
    label(p, x0, 25, "Top-one agreement (%)", 9)
    for i, m in enumerate(methods):
        pts = []
        for j, x in enumerate(xs):
            r = diagnostic(0 if mode == "margin" else x, method=m)
            target = "bin" + str(x) if mode == "margin" else "agreement"
            xp = xfun(j)
            yp = yfun(r[target])
            er = r[target + "_se"] * (y1 - y0)
            line(p, (xp, yp - er), (xp, yp + er), COLORS[m], 0.7)
            pts.append((xp, yp))
        p.draw_polyline(pts, color=COLORS[m], width=1.4)
        for xp, yp in pts:
            marker(p, xp, yp, COLORS[m], m if m != "oracle" else "one")
        keys(p, 38 + i * 85, 8, COLORS[m], m if m != "oracle" else "one", LABELS[m])
    for j, x in enumerate(xs):
        label(p, xfun(j), 159, str(x), 8.5, align="center")
    xlabel = (
        "Reference margin quartile"
        if mode == "margin"
        else "Replaced exceptional coordinates"
    )
    label(p, (x0 + x1) / 2, 174, xlabel, 9, align="center")


def double_chart(name, assets):
    src = fitz.open(assets / f"{name}.pdf")
    dest = fitz.open()
    p = dest.new_page(width=614, height=198)
    p.insert_font(fontname="helv")
    p.insert_font(fontname="hebo")
    p.show_pdf_page((fitz.Rect(0, 15, 300, 198)), src, 0)
    label(p, 8, 10, "(a) Ranking", 9, bold=True)
    label(p, 320, 10, "(b) Score reconstruction", 9, bold=True)
    xs = [1, 2, 4, 8, 16] if name == "separation" else [3, 4, 6, 8]
    x0, x1, y0, y1 = 351, 599, 56, 160
    for v in [0, 0.2, 0.4, 0.6, 0.8]:
        y = y1 - ((y1 - y0) / 0.85) * v
        line(p, (x0, y), (x1, y), GRID, 0.55)
        label(p, x0 - 4, y + 3, f"{v:.1f}", 8, align="right")
    line(p, (x0, y0), (x0, y1), width=0.7)
    line(p, (x0, y1), (x1, y1), width=0.7)
    label(p, x0, 41, "Logit RMSE", 9)
    for j, m in enumerate(["one", "fixed", "split"]):
        pts = []
        for i, v in enumerate(xs):
            row = subset(m, **({"ratio": v} if name == "separation" else {"bits": v}))
            x = x0 + i * (x1 - x0) / (len(xs) - 1)
            y = y1 - row["rmse"] / 0.85 * (y1 - y0)
            e = row["rmse_se"] / 0.85 * (y1 - y0)
            pts.append((x, y))
            line(p, (x, y - e), (x, y + e), COLORS[m], 0.7)
        p.draw_polyline(pts, color=COLORS[m], width=1.55)
        for x, y in pts:
            marker(p, x, y, COLORS[m], m)
        keys(p, 346 + j * 84, 22, COLORS[m], m, LABELS[m])
    for i, v in enumerate(xs):
        label(p, x0 + i * (x1 - x0) / (len(xs) - 1), 174, str(v), 8, align="center")
    label(
        p,
        (x1 + x0) / 2,
        190,
        "Channel scale ratio" if name == "separation" else "Signed code width (bits)",
        9,
        align="center",
    )
    dest.save(assets / f"wide-{name}.pdf")


if __name__ == "__main__":
    options.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        assets = Path(temporary)
        generate(assets)
        for chart_name in ["separation", "precision"]:
            double_chart(chart_name, assets)
        diagram = fitz.open()
        pg = diagram.new_page(width=300, height=160)
        schematic(pg)
        label(pg, 7, 146, "Input: 256 calibration keys", 8)
        label(pg, 295, 146, "Output: 20 bytes per packed key", 8, align="right")
        diagram.save(options.output / "overview.pdf")
        diagram.close()
        for name in [
            "wide-separation",
            "margin",
            "shift",
            "turnover",
            "wide-precision",
        ]:
            shutil.copyfile(assets / (name + ".pdf"), options.output / (name + ".pdf"))
