"""Score a manuscript with the frozen ICML writing and figure references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


BASE = Path(__file__).resolve().parent


def verify():
    for line in (BASE / "runtime.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        file = BASE / name
        if (
            not file.is_file()
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            raise SystemExit(f"Frozen scoring bundle failed verification: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?")
    parser.add_argument(
        "--profile",
        "--v3-profile",
        type=Path,
        help="Use an alternate editable v3 JSON profile",
    )
    parser.add_argument("--out", type=Path, help="Directory for one revision's reports")
    parser.add_argument(
        "--tex",
        type=Path,
        help="Optional TeX entry file or directory containing main.tex",
    )
    parser.add_argument(
        "--supplement", type=Path, help="Optional separately published appendix PDF"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Only verify the bundled files"
    )
    args = parser.parse_args()
    if not args.verify and (not args.pdf or not args.out):
        parser.error("pass the paper PDF and --out DIRECTORY, or use --verify")
    verify()
    if args.verify:
        print("Verified frozen scoring bundle")
        return

    # The scorer's imports and profile paths are anchored at this installation.
    sys.path.insert(0, str(BASE))
    import numpy
    import pymupdf
    from scoring import figure_style, score, v3

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper-style-", dir=out) as staging:
        work = Path(staging)
        text_report = score.score(
            args.pdf, score.DEFAULT_FREEZE, args.tex, args.supplement
        )
        score.save(work / "paper.json", text_report)
        (work / "paper.md").write_text(score.markdown(text_report), encoding="utf-8")
        figures = figure_style.paper_report(
            args.pdf, figure_style.DEFAULT, work / "paper.json"
        )
        figure_style.print_report(figures, work / "figures.json")
        current = v3.compile_report(
            args.pdf, args.profile or v3.DEFAULT_PROFILE, text_report, figures, args.tex
        )
        score.save(work / "profile.json", current)
        (work / "profile.md").write_text(v3.markdown(current), encoding="utf-8")
        summary = {
            "default_profile": current["profile"],
            "v3_profile_sha256": current["profile_sha256"],
            "score": current["score"],
            "v3_score": current["score"],
            "v3_coverage": current["coverage"],
            "v3_axes": current["axes"],
            "layout_status": current["layout_status"],
            "purpose_status_counts": current["purpose_status_counts"],
            "pdf_sha256": text_report["pdf_sha256"],
            "frozen_rules_sha256": text_report["frozen_sha256"],
            "figure_profile_sha256": figures["appearance_profile_sha256"],
            "runtime": {
                "python": sys.version.split()[0],
                "pymupdf": pymupdf.VersionBind,
                "numpy": numpy.__version__,
            },
            "v1_score": text_report["score"],
            "v1_coverage": text_report["coverage"],
            "v1_axes": text_report["axes"],
            "figure_score": figures["appearance_score"],
            "figures_measured": figures["scored_figures"],
            "figures_detected": figures["figure_count"],
            "figure_group_coverage": figures["per_group_coverage"],
            "v2_coverage_passed": figures["v2_coverage_gate_passed"],
            "v2_optional_score": figures["v2_optional_total"],
        }
        score.save(work / "summary.json", summary)
        # Publish the summary only after all evidence files have been produced.
        for name in (
            "paper.json",
            "paper.md",
            "figures.json",
            "figures.md",
            "profile.json",
            "profile.md",
            "summary.json",
        ):
            os.replace(work / name, out / name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
