"""Run v3 rule checks, optionally compiling four visual regression controls."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from scoring import v3  # noqa: E402


def rule_checks():
    cfg = v3.read_profile(v3.DEFAULT_PROFILE)
    objs = [
        dict(kind=s["kind"], number=s["number"], span=s["span"]) for s in cfg["slots"]
    ]
    clean = v3.layout_audit(cfg, objs, True, {})
    assert clean["status"] == "pass" and clean["fraction"] == 1
    swapped = [dict(o) for o in objs]
    swapped[1]["span"], swapped[2]["span"] = swapped[2]["span"], swapped[1]["span"]
    wrong = v3.layout_audit(cfg, swapped, True, {})
    assert (
        all(c["status"] == "pass" for c in wrong["width_totals"])
        and wrong["status"] == "fail"
    )
    assert [s["id"] for s in wrong["slots"] if s["layout_state"] == "wrong_span"] == [
        "F2",
        "F3",
    ]
    conflicts = [dict(o) for o in objs]
    conflicts[1].update(span=None, conflict=True)
    unknown = v3.layout_audit(cfg, conflicts, True, {})
    assert unknown["status"] == "unresolved" and unknown["fraction"] < 1
    missing = v3.layout_audit(cfg, objs[:-1], True, {})
    assert (
        missing["status"] == "fail"
        and missing["slots"][-1]["layout_state"] == "missing"
    )
    fake = v3.layout_audit(
        cfg, objs[:-1], True, {("table", 5): {"reliable_number": True}}
    )
    assert (
        fake["status"] != "pass" and fake["slots"][-1]["layout_state"] == "source_only"
    )
    dup = v3.layout_audit(cfg, objs + [objs[0]], True, {})
    assert (
        dup["status"] == "fail"
        and dup["slots"][0]["layout_state"] == "duplicate_number"
    )
    unknown_num = v3.layout_audit(
        cfg, objs, True, {("table", i): {"reliable_number": False} for i in range(1, 7)}
    )
    assert unknown_num["status"] == "unresolved"
    # A caption that declares its own purpose cannot create physical panel or
    # numeric evidence. Semantic matching is always marked as heuristic.
    cue = v3.feature_evidence(
        {"label": "panels", "mode": "shape", "keys": ["aligned_panels"]},
        {"caption": "Two aligned panels show all outcomes."},
        {},
        {},
    )
    assert not cue["supported"]
    print(
        "Passed 8 regression checks for counts, geometry, source-only items and semantic evidence."
    )


def controls(raw):
    figs = list(re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", raw, re.S))
    tables = list(re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", raw, re.S))
    if len(figs) < 6 or len(tables) < 5:
        raise ValueError(
            "The regression fixture must be the included edition with six body figures and five body tables in main.tex."
        )

    def replace_two(a, b, repl_a, repl_b):
        return (
            raw[: a.start()]
            + repl_a
            + raw[a.end() : b.start()]
            + repl_b
            + raw[b.end() :]
        )

    f2, f3 = figs[1:3]
    width = replace_two(
        f2,
        f3,
        f2[0].replace("{figure*}", "{figure}").replace("\\textwidth", "\\columnwidth"),
        f3[0].replace("{figure}", "{figure*}").replace("\\columnwidth", "\\textwidth"),
    )
    t2, t5 = tables[1], tables[4]
    purposes = replace_two(t2, t5, t5[0], t2[0])
    moved = raw[: t5.start()] + raw[t5.end() :]
    app = re.search(r"\\appendix\b", moved)
    if not app:
        raise ValueError("Regression fixture needs an appendix")
    first = moved.index("\\section", app.end())
    end = moved.index("\n", first) + 1
    moved = moved[:end] + "\n" + t5[0] + "\n" + moved[end:]
    return {
        "original": raw,
        "swapped-widths": width,
        "swapped-purposes": purposes,
        "appendix-table": moved,
    }


def score_fixture(executable, edition, dest, case, tex):
    target = dest / case
    shutil.copytree(
        edition,
        target,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            "__pycache__",
            "*.fdb_latexmk",
            "*.fls",
            "*.aux",
            "*.blg",
            "*.bbl",
            "*.out",
            "*.log",
            "main.pdf",
        ),
    )
    (target / "main.tex").write_text(tex, encoding="utf-8")
    result = subprocess.run(
        [executable, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        cwd=target,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(
            f"{case}: LaTeX compilation failed\n"
            + result.stdout[-2000:].decode(errors="replace")
        )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(BASE / "score_paper.py"),
            "main.pdf",
            "--tex",
            "main.tex",
            "--out",
            "result",
        ],
        cwd=target,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads((target / "result/profile.json").read_text())


def compare(edition):
    latex = shutil.which("latexmk")
    if not latex:
        raise ValueError("latexmk is required only for the optional compiled controls")
    raw = (edition / "main.tex").read_text()
    cases = controls(raw)
    with tempfile.TemporaryDirectory(prefix="paper-style-v3-") as work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as jobs:
            futures = {
                k: jobs.submit(score_fixture, latex, edition, Path(work), k, v)
                for k, v in cases.items()
            }
            reports = {k: f.result() for k, f in futures.items()}
    base = reports["original"]
    widths = reports["swapped-widths"]
    app = reports["appendix-table"]
    purposes = reports["swapped-purposes"]
    assert base["layout_status"] == "pass" and len(base["layout"]["slots"]) == 11
    assert widths["layout_status"] == "fail" and all(
        q["status"] == "pass" for q in widths["layout"]["width_totals"]
    )
    assert {
        s["id"] for s in widths["layout"]["slots"] if s["layout_state"] == "wrong_span"
    } == {"F2", "F3"}
    assert (
        app["layout_status"] == "fail"
        and app["layout"]["counts"][1]["observed"] == 4
        and app["layout"]["slots"][-1]["layout_state"] == "missing"
    )
    assert purposes["layout_status"] == "pass"
    for key in ("T2", "T5"):
        source = next(t for t in base["purposes"] if t["id"] == key)
        target = next(t for t in purposes["purposes"] if t["id"] == key)
        assert target["support_fraction"] < source["support_fraction"]
    for report in (widths, app, purposes):
        assert report["score"] < base["score"]
    print(
        json.dumps(
            {
                k: {
                    "score": r["score"],
                    "geometry": r["layout_status"],
                    "purpose_evidence": r["purpose_status_counts"],
                }
                for k, r in reports.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--edition",
        type=Path,
        help="Directory of the included optimized main.tex example",
    )
    args = parser.parse_args()
    rule_checks()
    if args.edition:
        compare(args.edition.resolve())
