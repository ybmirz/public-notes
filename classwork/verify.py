#!/usr/bin/env python3
"""Content guard for the FI5131 class-work book. Exit 1 on any failure.

For every article .md (not index.md / Kontributor.md / root guide pages) under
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
    PDF: each contiguous block of equation lines is ONE EQBLOCK token; each math span in the
    article is a MATH token. MATH needs an opposite EQBLOCK (any counts) or math-like PDF tokens;
    MATH opposite nothing and EQBLOCK opposite nothing both FAIL. \\text{..}-style commands in a
    math span may not contain a >= 4-letter Latin word absent from the original.
    DOCX: punctuation is compared too (sequence must be identical).
    --base REF: body bytes/body_sha256 of an existing article must be unchanged unless its
    original (source_sha256) changed.
    Also: sha256(original) must equal source_sha256; embedded images must exist.
 c. conversion: authored -> hash check only.
    EQ-PLACEHOLDER in a non-draft article fails. Non-draft articles must be sealed, have
    chapter/section and must not live in _unsorted/.
"""
from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cwlib as C  # noqa: E402

CTX = 6
# Hand-written guide pages at the book root (not class articles, so not hash-locked).
# Only these exact names, only at the root: an article can never opt out of the checks.
GUIDE_PAGES = {"00 Pengantar Deposisi.md"}
# Interactive lab pages written by Mirza (not class articles). They are not hash-locked, but a
# page there must not look like an article, so an article can never hide in this folder.
LAB_DIR = "04 Lab Interaktif"
ARTICLE_KEYS = ("conversion", "authors", "body_sha256", "source_file", "source_sha256")


def _glue_split(a: list[str], b: list[str]) -> list[str]:
    """PDF side: a math run set in the math font glues to the next word in pdftotext ("10 ns" +
    "memiliki" -> "nsmemiliki"). When the article has a math span here followed by that word, split
    the original token off its (<= 6 char) prefix so the word can align."""
    words = {t for t in b if t != C.SENTINEL and len(t) >= 3}
    out = []
    for t in a:
        for w in words:
            if t.endswith(w) and 0 < len(t) - len(w) <= 6 and t != w:
                out += [C.MATH_MARK + t[:-len(w)], w]
                break
        else:
            out.append(t)
    return out


def fidelity(orig: list[str], body: list[str], is_pdf: bool) -> list[str]:
    S, E = C.SENTINEL, C.EQBLOCK
    sm = difflib.SequenceMatcher(None, orig, body, autojunk=False)
    errs = []

    def judge(a, b, ctx_body, j1, j2, tag, nb_left, nb_right) -> str | None:
        if is_pdf and a and b and "".join(a) == "".join(b):
            return None  # same letters, only the token boundaries differ (e.g. a real hyphen)
        if any(t != S for t in b):
            return "prose differs"
        if not is_pdf:
            return "prose differs"
        rest = [t for t in a if t != E]
        nb = nb_left or nb_right
        if b:  # article has math span(s) here
            if not a:
                return "math span with no equation in the original (possible smuggled text)"
            if not C.tolerated_pdf_only(rest):
                return "prose differs"
        else:  # article has nothing here
            if E in a:
                return "equation of the original is missing from the article"
            if not (nb and C.tolerated_pdf_only(rest)):
                return "prose deleted"
        return None

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a, b = orig[i1:i2], body[j1:j2]
        nbl = j1 > 0 and body[j1 - 1] == S
        nbr = j2 < len(body) and body[j2] == S
        why = judge(a, b, body, j1, j2, tag, nbl, nbr)
        if why and is_pdf and S in b and a:
            # retry with glued math+word tokens split, aligned by the article's words
            a2 = _glue_split(a, b)
            if a2 != a:
                sub = difflib.SequenceMatcher(None, a2, b, autojunk=False)
                bad = None
                for t2, k1, k2, m1, m2 in sub.get_opcodes():
                    if t2 == "equal":
                        continue
                    w = judge(a2[k1:k2], b[m1:m2], body, j1 + m1, j1 + m2, t2,
                              (j1 + m1 > 0 and body[j1 + m1 - 1] == S),
                              (j1 + m2 < len(body) and body[j1 + m2] == S))
                    if w:
                        bad = w
                        break
                if bad is None:
                    continue
        if why is None:
            continue
        ctx_l = " ".join(body[max(0, j1 - CTX):j1])
        ctx_r = " ".join(body[j2:j2 + CTX])
        errs.append(f"    {tag} ({why}): original has {a[:25]!r} / article has {b[:25]!r}"
                    f"\n      context: ...{ctx_l} [[here]] {ctx_r}...")
        if len(errs) >= 8:
            errs.append("    ... (more differences omitted)")
            break
    return errs


def base_check(path: Path, data: bytes, fm: dict, ref: str) -> list[str]:
    """Against git <ref>: an article whose original is unchanged must keep identical body bytes
    and body_sha256 (no re-seal of an existing article)."""
    top = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode:
        return ["--base: not inside a git repository"]
    top = Path(top.stdout.strip())
    rel = path.resolve().relative_to(top.resolve()).as_posix()
    r = subprocess.run(["git", "-C", str(top), "show", f"{ref}:{rel}"], capture_output=True)
    if r.returncode:
        return []  # new article
    old = C.split_frontmatter(r.stdout)
    if old is None:
        return []
    ofm = C.parse_frontmatter(old[0])
    if fm.get("conversion") == "authored" or ofm.get("conversion") == "authored":
        return []  # the author's own post: editable by its author (hash still checked in check())
    if not ofm.get("body_sha256") or ofm.get("source_sha256") != fm.get("source_sha256"):
        return []  # was unsealed, or the original changed (re-submission)
    errs = []
    new_body = C.split_frontmatter(data)[1]
    if new_body != old[1]:
        errs.append(f"body bytes differ from {ref} although the original is unchanged")
    if fm.get("body_sha256") != ofm.get("body_sha256"):
        errs.append(f"body_sha256 changed vs {ref} although the original is unchanged (re-seal)")
    return errs


def slides_fidelity(orig, text: str) -> list[str]:
    """pdf-slides: the body is, per slide, `<!-- slide N -->`, the slide image and the slide's text.
    Word order inside a slide is free (cards and columns have no single reading order), but each
    slide's words must equal that PDF page's words exactly (same multiset), and every page must
    appear once, in order. No math tolerance: slides carry no LaTeX."""
    from collections import Counter
    errs = []
    pages = C.pdf_pages(orig)
    chunks = re.split(r"<!-- slide (\d+) -->", text)
    if chunks[0].strip():
        errs.append("    text before the first slide marker")
    nums = [int(n) for n in chunks[1::2]]
    if nums != list(range(1, len(pages) + 1)):
        errs.append(f"    slide markers {nums} do not match the {len(pages)} PDF pages")
        return errs
    for n, chunk in zip(nums, chunks[2::2]):
        if "$" in re.sub(r"\\\$", "", chunk):
            errs.append(f"    slide {n}: math spans are not allowed in slide text")
        chunk = re.sub(r"<summary>.*?</summary>", " ", chunk, flags=re.S)
        a = Counter(C.tokens("\n".join(pages[n - 1])))
        b = Counter(C.tokens(C.md_to_text(chunk)))
        if a != b:
            miss, extra = a - b, b - a
            errs.append(f"    slide {n}: words differ from the PDF page; missing {list(miss.elements())[:12]!r}, "
                        f"extra {list(extra.elements())[:12]!r}")
    return errs



def check(path: Path, root: Path, base: str | None = None) -> tuple[bool, str]:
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
    if conv not in ("authored", "docx-pandoc", "pdf-pending", "pdf-reviewed", "pdf-slides"):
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
                errs.append("chapter (pvd|cvd|ecd) and section are required")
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
                if conv == "pdf-slides":
                    errs += slides_fidelity(orig, text)
                    ntok = len(C.tokens(C.md_to_text(text)))
                elif is_pdf:
                    cp = int(fm.get("cover_pages", 0))
                    pages = C.pdf_pages(orig)
                    if cp not in (0, 1):
                        errs.append("cover_pages must be 0 or 1")
                        cp = 0
                    if cp and len(re.findall(r"\w+", "\n".join(pages[0]))) > C.COVER_WORD_LIMIT:
                        errs.append(f"page 1 has > {C.COVER_WORD_LIMIT} words; not a cover page")
                    otoks = C.pdf_tokens(orig, cp)
                    known = C.pdf_all_words(orig)
                else:
                    otoks = C.docx_tokens(orig)
                    known = {w.lower() for w in C.tokens(C.docx_markdown(orig))}
                if conv != "pdf-slides":
                    btoks = C.body_tokens(text, punct=not is_pdf)
                    ntok = len(btoks)
                    errs += fidelity(otoks, btoks, is_pdf)
                for w in (C.smuggled_words(text, known) if conv != "pdf-slides" else []):
                    errs.append(f"    word {w!r} inside \\text/\\mathrm in a math span is not in the original")
            except Exception as e:  # extraction failure is a failure
                errs.append(f"could not extract original text: {e}")
    if base:
        errs += base_check(path, data, fm, base)
    for img in re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text):
        # Quartz ("shortest" resolution) finds an embedded image by its unique file name;
        # the files live in attachments/ (or figures/ for authored posts)
        if (not img.startswith(("http", "/")) and not (path.parent / img).is_file()
                and not (path.parent / "attachments" / img).is_file()):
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
    ap.add_argument("--base", metavar="REF", help="git ref (e.g. origin/v4): articles whose original "
                    "is unchanged since REF must have byte-identical bodies and body_sha256")
    ap.add_argument("files", nargs="*", type=Path, help="restrict to these articles")
    a = ap.parse_args(argv)
    root = C.article_root(a.content_root)
    if not root.is_dir():
        print(f"verify: {root} not present; nothing to check")
        return 0
    files = [f.resolve() for f in a.files] or [
        p for p in sorted(root.rglob("*.md"))
        if p.name not in ("index.md", "Kontributor.md") and "attachments" not in p.parts
        and "original" not in p.parts
        and not (p.parent == root and p.name in GUIDE_PAGES)]
    root = root.resolve()
    bad = 0
    if not a.files:
        lab = [p for p in files if p.resolve().relative_to(root).parts[0] == LAB_DIR]
        files = [p for p in files if p not in lab]
        for p in lab:
            parts = C.split_frontmatter(p.read_bytes())
            fm = C.parse_frontmatter(parts[0]) if parts else {}
            keys = [k for k in ARTICLE_KEYS if k in fm]
            ok = parts is not None and not keys
            print(f"{'OK  ' if ok else 'FAIL'} {p.resolve().relative_to(root)} "
                  + ("[lab page]" if ok else f"[lab page] article fields not allowed here: {keys}"))
            bad += not ok
    for p in files:
        ok, msg = check(p, root, a.base)
        print(f"{'OK  ' if ok else 'FAIL'} {p.relative_to(root)} {msg}")
        bad += not ok
    total = len(files) + (len(lab) if not a.files else 0)
    print(f"verify: {total - bad}/{total} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
