"""Shared helpers for classwork/ingest.py and classwork/verify.py.

Everything that decides what counts as "layout decoration" or "math" lives here,
so the ingester and the verifier can never disagree about it.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SECTION_REL = Path("Areas/Research/Electronic Materials FI5131 Class Work")
DEFAULT_CONTENT_ROOT = REPO / "content"

COURSE = "FI5131 Material Elektronik"
LECTURER = "Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si."

TABLE_START = "<!-- classwork:table:start -->"
TABLE_END = "<!-- classwork:table:end -->"
CHAPTERS = {"pvd": "01 Deposisi Fisis (PVD)", "cvd": "02 Deposisi Kimia (CVD)",
            "ecd": "03 Deposisi Elektrokimia (ECD)"}
UNSORTED = "_unsorted"
NEEDS_METADATA = 3
PLACEHOLDER = "EQ-PLACEHOLDER"
SENTINEL = "‹MATH›"
EQBLOCK = "‹EQBLOCK›"  # one per contiguous block of PDF equation lines


# --------------------------------------------------------------------------- #
# hashing / frontmatter
# --------------------------------------------------------------------------- #
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def split_frontmatter(data: bytes) -> tuple[str, bytes] | None:
    """Return (frontmatter_text, body_bytes) or None when there is no frontmatter.

    Body definition (the hashed region): every byte after the newline that ends
    the first line that is exactly `---` following the opening `---` line.
    No stripping, no newline normalisation.
    """
    if not data.startswith(b"---\n"):
        return None
    pos = 4
    while pos <= len(data):
        nl = data.find(b"\n", pos)
        line = data[pos:] if nl == -1 else data[pos:nl]
        if line == b"---":
            fm = data[4:pos].decode("utf-8")
            body = b"" if nl == -1 else data[nl + 1:]
            return fm, body
        if nl == -1:
            return None
        pos = nl + 1
    return None


def set_field(fm_text: str, key: str, value) -> str:
    """Textually set a top-level scalar field, preserving the rest of the frontmatter."""
    import json
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    else:
        rendered = json.dumps(value, ensure_ascii=False)
    line = f"{key}: {rendered}"
    pat = re.compile(rf"^{re.escape(key)}:.*$", re.M)
    if pat.search(fm_text):
        return pat.sub(lambda _m: line, fm_text, count=1)
    return fm_text.rstrip("\n") + "\n" + line + "\n" if fm_text.strip() else line + "\n"


def parse_frontmatter(fm_text: str) -> dict:
    import yaml
    d = yaml.safe_load(fm_text) or {}
    return d if isinstance(d, dict) else {}


# --------------------------------------------------------------------------- #
# PDF text, layout decoration, math lines
# --------------------------------------------------------------------------- #
def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def pdf_pages(pdf: Path) -> list[list[str]]:
    out = run(["pdftotext", "-layout", str(pdf), "-"]).stdout.decode("utf-8", "replace")
    pages = out.split("\f")
    while pages and not pages[-1].strip():
        pages.pop()
    return [[ln.rstrip() for ln in p.split("\n")] for p in pages]


COVER_WORD_LIMIT = 250
COVER_HINT = re.compile(
    r"\b(NIM|Nama|Program Studi|Dosen|Institut Teknologi Bandung|Student ID|Name)\b", re.I)


def detect_cover(pages: list[list[str]]) -> int:
    """1 if page 1 is a cover page, else 0.
    Rule: page 1 has <= 250 words AND contains an 8-digit number (NIM) or a cover keyword."""
    if not pages:
        return 0
    text = "\n".join(pages[0])
    if len(re.findall(r"\w+", text)) > COVER_WORD_LIMIT:
        return 0
    return 1 if (re.search(r"\b\d{8}\b", text) or COVER_HINT.search(text)) else 0


PAGENUM = re.compile(
    r"^(?:(?:page|hal(?:aman)?)\s*)?\d{1,4}(?:\s*(?:/|of|dari)\s*\d{1,4})?$"
    r"|^[-–]\s*\d{1,4}\s*[-–]$|^[ivxl]{1,6}$", re.I)


def _key(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip())).lower()


REMOVED: list[tuple[int, str]] = []  # (page, line) dropped by the last strip_layout call


def layout_drops(pages: list[list[str]], cover_pages: int) -> list[tuple[int, set[int]]]:
    """Indices of the layout-decoration lines of each kept page (see strip_layout)."""
    kept = [(i + 1, list(p)) for i, p in enumerate(pages) if i >= cover_pages]

    def edges(lines, n):
        idx = [i for i, l in enumerate(lines) if l.strip()]
        return idx[:n] + idx[-n:] if idx else []

    def candidate(l: str) -> bool:
        # a running line is short, and a long line ending a sentence is prose, not a header
        t = l.strip()
        return len(t) <= 100 and not (len(t) > 60 and t[-1] in ".!?")

    REMOVED.clear()
    counts: dict[str, int] = {}
    for _, lines in kept:
        for k in {_key(lines[i]) for i in edges(lines, 2) if candidate(lines[i])}:
            counts[k] = counts.get(k, 0) + 1
    out = []
    for no, lines in kept:
        drop = set()
        idx = [i for i, l in enumerate(lines) if l.strip()]
        for i in idx[:1] + idx[-1:]:
            if PAGENUM.match(lines[i].strip()):
                drop.add(i)
        for i in edges(lines, 2):
            if candidate(lines[i]) and counts.get(_key(lines[i]), 0) >= 3:
                drop.add(i)
        REMOVED.extend((no, lines[i].strip()) for i in sorted(drop))
        out.append((no, drop))
    return out


def strip_layout(pages: list[list[str]], cover_pages: int) -> list[tuple[int, list[str]]]:
    """Drop the cover page(s), page-number lines and running headers/footers.

    Declared removals (and nothing else):
      * pages 1..cover_pages
      * the first/last non-empty line of a page when it is a bare page number
      * any of the first 2 / last 2 non-empty lines of a page whose digit-normalised
        text appears among such edge lines on >= 3 pages (running header/footer);
        only lines <= 100 chars, and not > 60 chars ending in . ! ? (that is prose)
    Returns [(1-based page number, lines)].
    """
    return [(no, [l for i, l in enumerate(pages[no - 1]) if i not in drop])
            for no, drop in layout_drops(pages, cover_pages)]


FUNCS = {"exp", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh", "lim", "max", "min",
         "det", "erf", "erfc", "ln", "arg", "sup", "inf", "mod", "ker", "dim"}
_MATH_OP = re.compile("[∀-⋿←-⇿±×÷√∑∫]")
_EQNUM = re.compile(r"^\(\d+(?:\.\d+)?\)$")


_MATH_SUB = re.compile("[\U0001D400-\U0001D7FFℎ][A-Za-z0-9,]+")  # math-italic letter + glued subscript (𝐸foton)


def _prose_words(line: str, minlen: int) -> int:
    line = _MATH_SUB.sub(" ", line)
    return sum(1 for w in re.findall(r"[A-Za-z]+", line)
               if len(w) >= minlen and w.lower() not in FUNCS)


def is_math_core(line: str) -> bool:
    """Equation line: contains '=' or a math-operator glyph and NO latin word of >= 4 letters
    (function names exp/log/sin/... excepted)."""
    s = line.strip()
    if not s:
        return False
    if "=" in s:
        return _prose_words(s, 4) == 0
    # a bare operator glyph (e.g. the "x" in "3.000x, (b) 10.000x, dan (c)" of a caption)
    # only makes an equation line when there is no 3-letter prose word either
    return _MATH_OP.search(s) is not None and _prose_words(s, 3) == 0


def is_math_cont(line: str) -> bool:
    """Continuation (fraction parts, equation number): short, no latin word >= 3 letters."""
    s = line.strip()
    return bool(s) and len(s) <= 40 and _prose_words(s, 3) == 0


def math_flags(lines: list[str]) -> list[bool]:
    """Flag equation lines. Core lines first, then contiguous (no blank line between)
    continuation lines grow the block until stable."""
    f = [is_math_core(l) for l in lines]
    changed = True
    while changed:
        changed = False
        for i, l in enumerate(lines):
            if f[i] or not is_math_cont(l):
                continue
            if (i > 0 and f[i - 1]) or (i + 1 < len(lines) and f[i + 1]):
                f[i] = True
                changed = True
    return f


# --------------------------------------------------------------------------- #
# text normalisation + tokens
# --------------------------------------------------------------------------- #
_HYPH = re.compile(r"(?<=\w)[-‐‑­]\s*\n\s*(?=[a-zß-ÿ])")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "­": None, "​": None, "‌": None, "‍": None,
                         "﻿": None})


def normalise(text: str) -> str:
    """NFKC (folds ligatures), curly->straight quotes, drop soft hyphens/zero-width chars,
    join words hyphenated across a line break when the next line starts lowercase.
    Case is kept."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    return _HYPH.sub("", text)


_TOKEN = re.compile(re.escape(SENTINEL) + "|" + re.escape(EQBLOCK) + r"|[^\W_]+")
_TOKEN_P = re.compile(re.escape(SENTINEL) + "|" + re.escape(EQBLOCK) + r"|[^\W_]+|[^\w\s]|_")


def tokens(text: str, punct: bool = False) -> list[str]:
    """Prose tokens: maximal runs of letters/digits (Unicode), case preserved.
    Punctuation and markup are not tokens."""
    return (_TOKEN_P if punct else _TOKEN).findall(normalise(text))


# --- markdown -> prose text (math spans become SENTINEL) ------------------- #
_RX = [
    (re.compile(r"<!--(?:(?!-->).)*EQ-PLACEHOLDER.*?-->", re.S), f" {SENTINEL} "),
    (re.compile(r"<!--.*?-->", re.S), " "),
    (re.compile(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?"), " "),
    (re.compile(r"(?<!\\)<img\b[^>]*>", re.I), " "),
    (re.compile(r"(?<!\\)\$\$.+?(?<!\\)\$\$", re.S), f" {SENTINEL} "),
    (re.compile(r"(?<!\\)\$(?!\s)[^$\n]+?(?<!\\)\$"), f" {SENTINEL} "),
    (re.compile(r"(?<!\\)\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"(?<!\\)\[([^\]]*)\]\{[^}]*\}"), r"\1"),
    (re.compile(r"(?<!\\)<[A-Za-z/!][^>]*>"), " "),
    (re.compile(r"(?m)^\s*:{3,}.*$"), " "),
    (re.compile(r"(?m)^\s*(?:```|~~~).*$"), " "),
    (re.compile(r"(?m)^[ \t]*>[ \t>]*"), ""),
    (re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+"), ""),
    (re.compile(r"(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]+"), ""),
    (re.compile(r"(?m)^[\s|:+=-]+$"), " "),
    (re.compile(r"(?<!\\)[*_`~]+"), ""),
    (re.compile(r"\\(.)", re.S), r"\1"),
]


def md_to_text(md: str) -> str:
    for rx, rep in _RX:
        md = rx.sub(rep, md)
    return md


MATHLIKE_CHARS = re.compile("[Ͱ-Ͽ∀-⋿←-⇿±×µ]")


def math_like(tok: str) -> bool:
    return (len(tok) <= 3 or tok.isdigit() or tok.lower() in FUNCS
            or MATHLIKE_CHARS.search(tok) is not None
            or re.fullmatch(r"[A-Za-z]{1,3}\d+|\d+[A-Za-z]{1,2}", tok) is not None)


def pdf_tokens(pdf: Path, cover_pages: int) -> list[str]:
    """Prose tokens of the PDF. Each contiguous block of equation lines becomes ONE EQBLOCK token."""
    pages = strip_layout(pdf_pages(pdf), cover_pages)
    keep: list[str] = []
    for _, lines in pages:
        prev = False
        for l, m in zip(lines, math_flags(lines)):
            if m:
                if not prev:
                    keep.append(EQBLOCK)
            else:
                keep.append(l)
            prev = m
        keep.append("")
    return tokens(mark_ops(mark_math_alnum("\n".join(keep))))


MATH_ALNUM = "[\U0001D400-\U0001D7FF\u210E]"
MATH_MARK = "Ͱ"  # Greek => math_like(); prefixes a run of Mathematical Alphanumeric chars
_MATH_RUN = re.compile(f"{MATH_ALNUM}+")


def mark_math_alnum(text: str) -> str:
    """PDF side only, BEFORE NFKC: a run of Mathematical Alphanumeric symbols (Cambria Math
    italic letters) is an inline equation symbol. Mark it (so it counts as math-like) and
    separate it from glued text ("𝑅merupakan" -> "ϑ𝑅 merupakan")."""
    return _MATH_RUN.sub(lambda m: f" {MATH_MARK}{m.group(0)} ", text)


_OPS = re.compile("[×±÷∓⋅∀-⋿←-⇿]")


def mark_ops(text: str) -> str:
    """Math operator glyphs (x, +-, <=, ->, ...) count as one math-like token, on BOTH sides
    (PDF text and article prose outside math spans), so wrapping a lone operator in a math span
    is accepted while plain-text operators still match."""
    return _OPS.sub(f" {MATH_MARK}op ", text)


def tolerated_pdf_only(toks: list[str]) -> bool:
    """PDF-only tokens next to an article math span: math-like ones, plus up to 2 short
    (<= 8 letters) words following a marked math symbol (subscripts such as Q_laser, F_th,lapisan)."""
    after = 0
    for t in toks:
        if t.startswith(MATH_MARK):
            after = 2
        elif math_like(t):
            pass
        elif after and t.isalpha() and len(t) <= 8:
            after -= 1
        else:
            return False
    return True


def pdf_all_words(pdf: Path) -> set[str]:
    """Every word anywhere in the PDF (cover, equations, headers included), lower-cased."""
    return {w.lower() for pg in pdf_pages(pdf) for l in pg for w in tokens(l)}


_MATH_SPAN = re.compile(r"(?<!\\)\$\$.+?(?<!\\)\$\$|(?<!\\)\$(?!\s)[^$\n]+?(?<!\\)\$", re.S)
_TEXTCMD = re.compile(r"\\(?:text|textrm|textit|textbf|textsf|mathrm|mathit|mathbf|mbox|operatorname)\s*\{([^}]*)\}")


def smuggled_words(body: str, known: set[str]) -> list[str]:
    """Latin words (>= 4 letters) inside \\text{..}-like commands of math spans that do not occur
    anywhere in the original: prose hidden inside math."""
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    out = []
    for span in _MATH_SPAN.findall(body):
        for arg in _TEXTCMD.findall(span):
            for w in re.findall(r"[A-Za-z]{4,}", arg):
                if w.lower() not in known and w not in out:
                    out.append(w)
    return out


def docx_markdown(docx: Path, media_dir: Path | None = None) -> str:
    import pypandoc
    args = ["--wrap=none", "--markdown-headings=atx"]
    if media_dir is not None:
        args += ["--extract-media", str(media_dir)]
    md = pypandoc.convert_file(str(docx), "markdown+tex_math_dollars-smart",
                               format="docx", extra_args=args)
    return _fix_trailing_space_math(md)


# Pandoc writes an OMML equation that ends in a space as `$x\$` (a dangling `\` before the closing
# dollar), which KaTeX rejects and which glues the next word on. Turn it into `$x$ ` (the space the
# author typed). Applied to both the article and verify.py's view of the original, so fidelity holds.
_TRAILING_BS_MATH = re.compile(r"(?<![\\$])\$([^$\n]+?)\\\$(?=(\S?))")


def _fix_trailing_space_math(md: str) -> str:
    def rep(m: re.Match) -> str:
        nxt = m.group(2)
        return f"${m.group(1)}$" + (" " if nxt and nxt.isalnum() else "")
    return _TRAILING_BS_MATH.sub(rep, md)


def docx_tokens(docx: Path) -> list[str]:
    """DOCX tokens INCLUDING punctuation (both sides come from pandoc, so must be identical)."""
    return tokens(md_to_text(docx_markdown(docx)), punct=True)


def body_tokens(body: str, punct: bool = False) -> list[str]:
    text = md_to_text(body)
    return tokens(text, punct=punct) if punct else tokens(mark_ops(text))


def article_root(content_root: Path) -> Path:
    return Path(content_root) / SECTION_REL
