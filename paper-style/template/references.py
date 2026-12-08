"""Trace printed bibliography destinations and in-text citations in an ICML PDF."""

import argparse
import collections
import json
import re
from pathlib import Path

import pymupdf


def source_keys(texroot):
    base = Path(texroot)
    if base.is_file():
        base = base.parent
    if not base.exists():
        raise FileNotFoundError(base)
    # Follow the manuscript input graph. Stale versions or standalone examples
    # sitting next to the linked manuscript must not generate cited keys.
    roots = (
        [base / "main.tex"]
        if (base / "main.tex").exists()
        else sorted(
            p
            for p in base.glob("*.tex")
            if r"\documentclass" in p.read_text(errors="replace")
        )
    )
    seen = set()
    cited = set()
    all_entries = set()
    all_bibs = set()
    wildcard = False
    queue = list(roots)
    while queue:
        path = queue.pop().resolve()
        if (
            path in seen
            or not path.is_file()
            or not path.is_relative_to(base.resolve())
        ):
            continue
        seen.add(path)
        src = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(errors="replace"))
        for m in re.finditer(
            r"\\(?:[Cc]ite(?:p|t|alp|alt|author|yearpar|year)?|[Pp]arencite|[Tt]extcite|nocite)\*?(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]+)\}",
            src,
        ):
            for k in m[1].split(","):
                k = k.strip()
                if k == "*":
                    wildcard = True
                elif k:
                    cited.add(k)
        for m in re.finditer(r"\\(?:input|include)\s*\{([^}]+)\}", src):
            rel = Path(m[1])
            rel = rel if rel.suffix else rel.with_suffix(".tex")
            queue.append(
                path.parent / rel if (path.parent / rel).exists() else base / rel
            )
        for m in re.finditer(r"\\(?:bibliography|addbibresource)\s*\{([^}]+)\}", src):
            for rel in m[1].split(","):
                b = Path(rel.strip())
                b = b if b.suffix else b.with_suffix(".bib")
                resolved = (
                    path.parent / b if (path.parent / b).is_file() else base / b
                ).resolve()
                if resolved.is_relative_to(base.resolve()) and resolved.exists():
                    all_bibs.add(resolved)
    for b in all_bibs:
        src = b.read_text(errors="replace")
        all_entries.update(
            re.findall(
                r"@(?!(?:string|preamble|comment)\b)\w+\s*[{(]\s*([^,\s]+)\s*,",
                src,
                re.I,
            )
        )
    return {
        "documents_read": len(seen),
        "bibliography_files_read": len(all_bibs),
        "cited_keys": sorted(cited),
        "bibliography_keys": sorted(all_entries),
        "wildcard_nocite": wildcard,
        "cited_absent_from_database": sorted(cited - all_entries) if all_bibs else None,
        "unused_database_entries": sorted(all_entries - cited)
        if all_bibs and not wildcard
        else None,
    }


def audit_references(pdf, texroot=None):
    with pymupdf.open(pdf) as doc:
        try:
            names = doc.resolve_names()
        except (RuntimeError, ValueError):
            names = {}
        printed = {
            key[5:]: v["page"] + 1
            for key, v in names.items()
            if key.startswith("cite.") and v.get("page", -1) >= 0
        }
        calls = collections.defaultdict(set)
        appendix_calls = []
        broken = []
        for i, page in enumerate(doc, 1):
            for link in page.get_links():
                k = link.get("nameddest", "")
                if not k and link.get("xref"):
                    action = doc.xref_get_key(link["xref"], "A")[1]
                    match = re.search(r"/D\s*\((cite\.[^()]+)\)", action)
                    if match:
                        k = match[1]
                if k.startswith("cite."):
                    calls[k[5:]].add(i)
                    if link.get("page", -1) < 0 and k[5:] not in printed:
                        broken.append({"page": i, "key": k[5:]})
                elif re.match(r"appendix\.|section\.[A-Z](?:\.|$)", k):
                    target = link.get("page", -1) + 1
                    if target and target > i:
                        appendix_calls.append(
                            {"from": i, "to": target, "destination": k}
                        )
        # Count unique cited works and pages. Multiple boxes can denote one citation.
        support = bool(printed)
        result = {
            "pdf": str(pdf),
            "named_bibliography_available": support,
            "printed_entry_count": len(printed) if support else None,
            "unique_linked_works": len(calls) if calls or support else None,
            "linked_keys_missing_printed_destination": sorted(
                calls.keys() - printed.keys()
            )
            if support
            else None,
            "printed_keys_without_incoming_citation": sorted(
                printed.keys() - calls.keys()
            )
            if support and calls
            else None,
            "broken_targets": broken,
            "printed_pages": printed,
            "citation_pages": {k: sorted(p) for k, p in calls.items()},
            "appendix_links": [
                dict(t) for t in sorted({tuple(a.items()) for a in appendix_calls})
            ],
        }
    if texroot:
        result["tex"] = source_keys(texroot)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf")
    ap.add_argument("--texroot")
    args = ap.parse_args()
    print(
        json.dumps(
            audit_references(args.pdf, args.texroot), ensure_ascii=False, indent=2
        )
    )
