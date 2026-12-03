#!/usr/bin/env python3
"""Content guard for the FI5131 class-work book. Exit 1 on any failure.

For every article .md (not index.md / Kontributor.md) under
<content-root>/Areas/Research/Electronic Materials FI5131 Class Work/ :

 a. HASH: sha256 of the body bytes (everything after the line `---` that closes the
    frontmatter, byte-exact, no stripping/newline normalisation) must equal body_sha256.
 b. FIDELITY (conversion != authored): the sequence of prose tokens of the article body must
    equal that of original/<file>, difflib-compared, except for the declared removals:
      - cover page (frontmatter cover_pages = 0|1, page 1 only, <= 250 words)
      - bare page-number lines and running headers/footers (cwlib.strip_layout)
      - PDF equation lines (cwlib.math_flags) are removed from the PDF side
      - PDF-only tokens that are math-like AND directly adjacent to a $...$/$$...$$ span
        in the article (the span is a sentinel token); sentinels with nothing opposite are fine
    Any other inserted / deleted / substituted word fails, with diff context.
    Also: sha256(original) must equal source_sha256; embedded images must exist.
 c. conversion: authored -> hash check only.
    EQ-PLACEHOLDER in a non-draft article fails. Non-draft articles must be sealed, have
    chapter/section and must not live in _unsorted/.
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cwlib as C  # noqa: E402

CTX = 6


def fidelity(orig: list[str], body: list[str], is_pdf: bool) -> list[str]:
    S = C.SENTINEL
    sm = difflib.SequenceMatcher(None, orig, body, autojunk=False)
    errs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a, b = orig[i1:i2], body[j1:j2]
        if all(t == S for t in b):
            if not a:
                continue  # math span with nothing opposite (equation lines were excluded)
            if is_pdf and all(C.math_like(t) for t in a):
                nb = (j1 > 0 and body[j1 - 1] == S) or (j2 < len(body) and body[j2] == S)
                if b or nb:
                    continue
        ctx_l = " ".join(body[max(0, j1 - CTX):j1])
        ctx_r = " ".join(body[j2:j2 + CTX])
        errs.append(f"    {tag}: original has {a[:25]!r} / article has {b[:25]!r}"
                    f"\n      context: ...{ctx_l} [[here]] {ctx_r}...")
        if len(errs) >= 8:
            errs.append("    ... (more differences omitted)")
            break
    return errs


def check(path: Path, root: Path) -> tuple[bool, str]:
    data = path.read_bytes()
    parts = C.split_frontmatter(data)
    if parts is None:
        return False, "no frontmatter"
    fm = C.parse_frontmatter(parts[0])
    body = parts[1]
    text = body.decode("utf-8", "replace")
    conv = fm.get("conversion")
    draft = bool(fm.get("draft"))
    errs: list[str] = []
    rel = path.relative_to(root).parts

    if not conv:
        return False, "missing `conversion` field"
    if conv not in ("authored", "docx-pandoc", "pdf-pending", "pdf-reviewed"):
        return False, f"unknown conversion {conv!r}"
    if C.PLACEHOLDER in text and not draft:
        errs.append("EQ-PLACEHOLDER left in a non-draft article")
    if conv == "pdf-pending" and not draft:
        errs.append("pdf-pending article must be draft: true")
    if not draft:
        if rel[0] == C.UNSORTED:
            errs.append("non-draft article sits in _unsorted/")
        ch = fm.get("chapter")
        if conv != "authored" or ch:
            if ch not in C.CHAPTERS or not fm.get("section"):
                errs.append("chapter (pvd|cvd) and section are required")
            elif len(rel) != 3 or rel[0] != C.CHAPTERS[ch]:
                errs.append(f"path {'/'.join(rel)} does not match chapter {ch}")
    sealed = fm.get("body_sha256")
    if sealed:
        got = C.sha256_bytes(body)
        if got != sealed:
            errs.append(f"body hash mismatch (frontmatter {str(sealed)[:12]}.., body {got[:12]}..)")
    elif not draft:
        errs.append("non-draft article has no body_sha256 (run ingest.py seal)")

    ntok = 0
    if conv != "authored":
        sf = fm.get("source_file")
        orig = path.parent / str(sf) if sf else None
        if not orig or not orig.is_file():
            errs.append(f"original missing: {sf}")
        else:
            if C.sha256_file(orig) != fm.get("source_sha256"):
                errs.append("source_sha256 does not match original file")
            is_pdf = orig.suffix.lower() == ".pdf"
            try:
                if is_pdf:
                    cp = int(fm.get("cover_pages", 0))
                    pages = C.pdf_pages(orig)
                    if cp not in (0, 1):
                        errs.append("cover_pages must be 0 or 1")
                        cp = 0
                    if cp and len(re.findall(r"\w+", "\n".join(pages[0]))) > C.COVER_WORD_LIMIT:
                        errs.append(f"page 1 has > {C.COVER_WORD_LIMIT} words; not a cover page")
                    otoks = C.pdf_tokens(orig, cp)
                else:
                    otoks = C.docx_tokens(orig)
                btoks = C.body_tokens(text)
                ntok = len(btoks)
                errs += fidelity(otoks, btoks, is_pdf)
            except Exception as e:  # extraction failure is a failure
                errs.append(f"could not extract original text: {e}")
    for img in re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text):
        if not img.startswith(("http", "/")) and not (path.parent / img).is_file():
            errs.append(f"missing image {img}")
    if errs:
        return False, f"[{conv}]\n" + "\n".join("  " + e if not e.startswith("    ") else e
                                                  for e in errs)
    return True, f"[{conv}{' draft' if draft else ''}] {ntok} tokens" if conv != "authored" \
        else "[authored] hash ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content-root", type=Path, default=C.DEFAULT_CONTENT_ROOT)
    ap.add_argument("files", nargs="*", type=Path, help="restrict to these articles")
    a = ap.parse_args(argv)
    root = C.article_root(a.content_root)
    if not root.is_dir():
        print(f"verify: {root} not present; nothing to check")
        return 0
    files = [f.resolve() for f in a.files] or [
        p for p in sorted(root.rglob("*.md"))
        if p.name not in ("index.md", "Kontributor.md") and "attachments" not in p.parts
        and "original" not in p.parts]
    root = root.resolve()
    bad = 0
    for p in files:
        ok, msg = check(p, root)
        print(f"{'OK  ' if ok else 'FAIL'} {p.relative_to(root)} {msg}")
        bad += not ok
    print(f"verify: {len(files) - bad}/{len(files)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
