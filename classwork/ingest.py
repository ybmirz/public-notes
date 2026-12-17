#!/usr/bin/env python3
"""Ingest FI5131 class papers (PDF/DOCX) into the class-work "book".

  ingest.py FILE... [--nim N --name X ...]     convert files
  ingest.py --inbox classwork/inbox/           convert every <dir>/{source, submission.json}
  ingest.py seal ARTICLE.md                    write body_sha256 (and finish pdf-pending -> pdf-reviewed)
  ingest.py place ARTICLE.md                   move an _unsorted article to its chapter/section folder
  ingest.py refresh                            regenerate chapter index.md + Kontributor.md tables

Exit codes: 0 ok, 2 error (missing name/NIM, bad input), 3 = needs agent metadata
(no topic matched: chapter is "" and the article sits in _unsorted/).

See classwork/README.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml  # noqa: E402

import cwlib as C  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.csv"
MANIFEST_COLS = ["file", "nim", "name", "program", "title", "chapter", "section",
                 "topic", "lang", "note"]
TOPICS = HERE / "topics.yml"
REVIEW_DIR = HERE / ".review"


class IngestError(Exception):
    pass


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def slugify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "untitled"


def safe_name(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|#^\[\],;%&]+', " ", s)  # , ; % & break Quartz slugs
    return re.sub(r"\s+", " ", s).strip(" .") or "Untitled"


def esc_chars(text: str) -> str:
    """Escape markdown-special characters in extracted PDF prose."""
    return re.sub(r"([\\*_\[\]<>$`|~{}])", r"\\\1", text)


def esc_start(text: str) -> str:
    text = re.sub(r"^(\s*)(\d+)([.)])", r"\1\2\\\3", text)  # "1." -> "1\." (no list)
    return re.sub(r"^(\s*)([#+\-])", r"\1\\\2", text)


def esc(text: str) -> str:
    return esc_start(esc_chars(text))


STOP = {
    "id": {"yang", "dan", "di", "dengan", "untuk", "pada", "adalah", "dari", "dalam", "ini",
           "itu", "atau", "dapat", "oleh", "tidak", "sebagai", "akan", "karena", "juga"},
    "en": {"the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "by", "this",
           "are", "from", "which", "be", "on", "an"},
}


def guess_lang(text: str) -> str:
    toks = [t.lower() for t in C.tokens(text)[:4000]]
    sc = {k: sum(1 for t in toks if t in v) for k, v in STOP.items()}
    return "id" if sc["id"] >= sc["en"] else "en"


def load_rules() -> list[dict]:
    return yaml.safe_load(TOPICS.read_text())["rules"] if TOPICS.exists() else []


def match_topic(title: str, text: str) -> dict | None:
    def hits(rule, hay):
        return sum(len(re.findall(rf"(?<!\w){re.escape(k)}(?!\w)", hay, re.I))
                   for k in rule["keywords"])
    rules = load_rules()
    for r in rules:
        if hits(r, title):
            return r
    best = max(rules, key=lambda r: hits(r, text[:3000]), default=None)
    return best if best and hits(best, text[:3000]) else None


def read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def upsert_manifest(path: Path, row: dict) -> None:
    rows = read_manifest(path)
    for r in rows:
        if r.get("file") == row["file"] and r.get("nim") == row["nim"]:
            r.update({k: v for k, v in row.items() if v not in (None, "")})
            break
    else:
        rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, extrasaction="ignore", restval="",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# PDF -> markdown
# --------------------------------------------------------------------------- #
CAPTION = re.compile(r"^(Gambar|Figure|Fig\.?)\s*\d", re.I)
NUMHEAD = re.compile(r"^(\d+(\.\d+)*\.?|[IVX]+\.|BAB\s+[IVXL\d]+)\s+\S.{0,88}$")


def is_heading(line: str) -> bool:
    s = line.strip()
    if len(s) > 90 or s.endswith((".", ",", ";")) and not re.fullmatch(r"[\dIVX.]+", s):
        return False
    if NUMHEAD.match(s) and not s.endswith(":"):
        return True
    if re.fullmatch(r"[a-z]\.\s+[A-Z0-9][A-Z0-9 ()/,&-]+", s):  # "a. FUNDAMENTAL LASER ABLATION"
        return True
    letters = re.sub(r"[^A-Za-z]", "", s)
    return s.isupper() and len(letters) >= 3 and len(s.split()) <= 8


def pdf_figures(pdf: Path, cover_pages: int, tmp: Path) -> dict[int, list[Path]]:
    """pdfimages -png; drop soft masks, cover-page images and any image whose content hash
    occurs on >= 3 distinct pages (repeated logo). Returns {page: [png,...]}."""
    listing = C.run(["pdfimages", "-list", str(pdf)]).stdout.decode().splitlines()[2:]
    rows = []
    for ln in listing:
        p = ln.split()
        if len(p) >= 3:
            rows.append((int(p[0]), p[2]))
    C.run(["pdfimages", "-png", str(pdf), str(tmp / "img")])
    files = sorted(tmp.glob("img-*.png"))
    by_page: dict[int, list[tuple[str, Path]]] = {}
    for (page, typ), f in zip(rows, files):
        if typ in ("smask", "mask"):
            continue
        by_page.setdefault(page, []).append((C.sha256_file(f), f))
    pages_of: dict[str, set[int]] = {}
    for page, lst in by_page.items():
        for h, _ in lst:
            pages_of.setdefault(h, set()).add(page)
    out: dict[int, list[Path]] = {}
    for page, lst in sorted(by_page.items()):
        if page <= cover_pages:
            continue
        for h, f in lst:
            if len(pages_of[h]) >= 3:
                continue
            out.setdefault(page, []).append(f)
    return out


# --------------------------------------------------------------------------- #
# font-aware PDF extraction (PyMuPDF). verify.py stays on pdftotext (independent extractor).
# --------------------------------------------------------------------------- #
_ENUM = re.compile(r"^((?:\d+\.|[a-z]\.|\([a-z0-9]\)|(?:Tahap|Langkah|Step)\s+\d+\.))\s+[A-Z]")
_SENT_END = re.compile(r"[.!?:;)]$")
_REFSTART = re.compile(r"^[A-Z][\w'’-]+(?: [A-Z][\w'’-]+)?, [A-Z]\.")
_MATHFONT = re.compile(r"cambria\s*math|stix|latin\s*modern\s*math|mathematica", re.I)
_MA = re.compile(C.MATH_ALNUM)
_EQNUM_PLAIN = re.compile(r"[\s\d().,;:\[\]-]*")


def _span_kind(s: dict) -> str:
    if _MATHFONT.search(s["font"]) or _MA.search(s["text"]):
        return "math"
    f = s["font"].lower()
    bold = bool(s["flags"] & 16) or "bold" in f
    ital = bool(s["flags"] & 2) or "italic" in f or "oblique" in f
    kind = ("b" if bold else "") + ("i" if ital else "") or "t"
    return kind + ("s" if s["flags"] & 1 else "")  # s = superscript (10<sup>-8</sup>, note marks)


def _segments(spans: list[tuple[str, str]]) -> list[list[str]]:
    """[(kind, text)] -> merged [[kind, text]]; whitespace between two math spans is math."""
    segs: list[list[str]] = []
    for k, t in spans:
        if not t:
            continue
        segs.append([k, t])
    for i in range(1, len(segs) - 1):  # whitespace-only between math runs
        if (not segs[i][1].strip() and segs[i - 1][0] == "math" and segs[i + 1][0] == "math"):
            segs[i][0] = "math"
    out: list[list[str]] = []
    for k, t in segs:
        if out and out[-1][0] == k:
            out[-1][1] += t
        else:
            out.append([k, t])
    return out


def pdf_rows(pdf: Path) -> list[list[dict]]:
    """Per page, reading-order rows: {x0,y0,y1,segs,plain}. Lines sharing a baseline (justified
    text is emitted word by word) are merged into one row."""
    import pymupdf
    pages = []
    for page in pymupdf.open(str(pdf)):
        lines = []
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for l in b["lines"]:
                if l["spans"]:
                    x0, y0, x1, y1 = l["bbox"]
                    lines.append(((y0 + y1) / 2, x0, y0, y1, x1, l["spans"]))
        lines.sort(key=lambda t: (t[0], t[1]))
        rows: list[dict] = []
        for cy, x0, y0, y1, x1, spans in lines:
            if rows and abs(cy - rows[-1]["cy"]) <= 3.5:
                r = rows[-1]
                r["size"] = max(r["size"], max(s["size"] for s in spans))
                r["lines"].append((x0, spans))
                r["y0"], r["y1"] = min(r["y0"], y0), max(r["y1"], y1)
                r["x1"] = max(r["x1"], x1)
            else:
                rows.append({"cy": cy, "y0": y0, "y1": y1, "x1": x1, "lines": [(x0, spans)],
                             "size": max(s["size"] for s in spans)})
        for r in rows:
            r["lines"].sort(key=lambda t: t[0])
            flat: list[tuple[str, str]] = []
            for _, spans in r["lines"]:
                if flat and not flat[-1][1][-1:].isspace() and not spans[0]["text"][:1].isspace():
                    flat.append(("t", " "))
                flat += [(_span_kind(s), s["text"]) for s in spans]
            r["x0"] = r["lines"][0][0]
            r["segs"] = _segments(flat)
            r["plain"] = "".join(t for _, t in r["segs"])
            del r["lines"]
        pages.append(rows)
    return pages


def _join_emphasis(text: str) -> str:
    """An italic/bold run wrapped over two rows ("*two-*\\n*temperature*") is one run; a hyphen at
    the end of a row is the author's hyphen (Word does not auto-hyphenate): keep it, join without
    a space ("two-temperature", and URLs wrapped after a hyphen)."""
    text = re.sub(r"(\*{1,3})\n\1(?!\*)", "\n", text)
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "-", text)
    return re.sub(r"(?<=\S/\S)-\n(?=\S)|(?<=//\S\S)\S*-\n(?=\S)", lambda m: m.group(0).replace("\n", ""), text)


def _is_display(row: dict, mode: float) -> bool:
    if row["x0"] < mode + 20 or not any(k == "math" and t.strip() for k, t in row["segs"]):
        return False
    return bool(_EQNUM_PLAIN.fullmatch("".join(t for k, t in row["segs"] if k != "math")))


def _heading_level(t: str) -> int:
    return 3 if re.match(r"^([a-z]\.\d|\d+\.\d|Tahap\b)", t) else 2


def pdf_to_markdown(pdf: Path, cover_pages: int, tmp: Path, slug: str):
    """Return (markdown, [(src_png, attachment_name)], n_placeholders).
    Math-font runs become EQ-PLACEHOLDER comments (display: eq-P-K, inline: ieq-P-K)."""
    from collections import Counter
    prows = pdf_rows(pdf)
    drops = dict(C.layout_drops([[r["plain"] for r in rows] for rows in prows], cover_pages))
    figs = pdf_figures(pdf, cover_pages, tmp)
    fig_out: list[tuple[Path, str]] = []
    blocks: list[list] = []  # [kind, payload, open]
    # justified text: most long rows end at the right margin; then a row that ends well before
    # it is the last row of a paragraph
    longrows = [r for rows in prows for r in rows if len(r["plain"].strip()) >= 60]
    rmax = max((r["x1"] for r in longrows), default=0)
    justified = bool(longrows) and sum(r["x1"] >= rmax - 3 for r in longrows) / len(longrows) >= 0.5
    n_ph = 0
    inline: dict[str, tuple[int, str]] = {}

    def row_md(row: dict, no: int) -> str:
        out = []
        for k, t in row["segs"]:
            if k == "math":
                raw = t.strip()
                if not raw:
                    out.append(" ")
                    continue
                if re.fullmatch(r"[,.;:]+", raw):
                    out.append(esc_chars(raw))
                    continue
                tail = re.search(r"[,.;:]+$", raw)
                if tail and len(raw) > len(tail.group(0)):
                    raw, punct = raw[:tail.start()], tail.group(0)
                else:
                    punct = ""
                key = f"\x00I{len(inline)}\x00"
                inline[key] = (no, raw)
                out.append(key + esc_chars(punct))
                continue
            lead, core, trail = re.match(r"^(\s*)(.*?)(\s*)$", t, re.S).groups()
            core = esc_chars(core)
            if core and "s" in k:
                core = f"<sup>{core}</sup>"
            if core and "b" in k and "i" in k:
                core = f"***{core}***"
            elif core and "b" in k:
                core = f"**{core}**"
            elif core and "i" in k:
                core = f"*{core}*"
            out.append(lead + core + trail)
        s = "".join(out)
        s = re.sub(r"(?<=[\w)\]])(\x00I\d+\x00)", r" \1", s)
        return re.sub(r"(\x00I\d+\x00)(?=[\w(\[])", r"\1 ", s)

    for pi, rows in enumerate(prows):
        no = pi + 1
        if pi < cover_pages:
            continue
        rows = [r for i, r in enumerate(rows) if i not in drops.get(no, set())]
        body = [r for r in rows if len(r["plain"].strip()) >= 30 and not _is_display(r, 0)]
        mode = Counter(round(r["x0"]) for r in body).most_common(1)[0][0] if body else 0
        bsize = Counter(round(r["size"], 1) for r in body).most_common(1)[0][0] if body else 0
        imgs = list(figs.get(no, []))
        items: list[list] = []   # [kind, payload]
        buf: list[str] = []
        first_x = None
        buf_full, buf_first = False, ""
        prev = None
        k_eq = 0

        def flush():
            nonlocal buf, first_x
            if buf:
                items.append(["para", list(buf), first_x])
            buf, first_x = [], None

        for r in rows:
            txt = r["plain"].strip()
            h = max(r["y1"] - r["y0"], 1)
            gap = (r["y0"] - prev["y1"]) if prev else 0
            if not txt:
                flush()
                prev = r
                continue
            if _is_display(r, mode):
                flush()
                if items and items[-1][0] == "eq" and gap <= 30:
                    items[-1][1].append(txt)
                else:
                    k_eq += 1
                    items.append(["eq", [txt], k_eq])
            elif ((all(k in ("b", "bi") or not t.strip() or re.fullmatch(r"[\s,.:;]+", t)
                       for k, t in r["segs"]) and any(k in ("b", "bi") for k, _ in r["segs"])
                   or (bsize and r["size"] >= 1.25 * bsize and not CAPTION.match(txt)))
                  and len(txt) <= 100):  # a bold title line, maybe with trailing "," in plain
                flush()
                if (items and items[-1][0] == "head" and gap <= 1.8 * h and not _ENUM.match(txt)
                        and not txt.startswith("Tahap")):
                    items[-1][1] += " " + txt
                else:
                    items.append(["head", txt, None])
            else:
                is_li = txt.startswith("•") or bool(re.match(r"^[-–]\s", txt))
                ends = bool(prev) and bool(_SENT_END.search(prev["plain"].strip()))
                new = bool(buf) and not prev["plain"].rstrip().endswith("-") and (
                    is_li or gap > 1.2 * h
                    or (justified and prev["x1"] < rmax - 25 and buf_full
                        and not CAPTION.match(buf_first))
                    or (_REFSTART.match(txt) and not prev["plain"].rstrip().endswith("-"))
                    or (not CAPTION.match(buf_first)
                        and (ends or prev["x1"] < rmax - 25) and r["x0"] - prev["x0"] >= 10)
                    or (ends and bool(_ENUM.match(txt)))
                    or (CAPTION.match(buf_first) and (
                        re.search(r"[.!?]$", prev["plain"].strip())
                        or (prev["x1"] < rmax - 25 and r["x0"] <= prev["x0"] - 10))))
                if (not buf and not is_li and items and items[-1][0] == "li" and prev is not None
                        and r["x0"] >= prev["x0"] + 5 and gap <= 1.2 * h):
                    items[-1][1][0] += " " + row_md(r, no).strip()   # wrapped bullet text
                    prev = r
                    continue
                if buf and not is_li:
                    hang = (r["x0"] >= prev["x0"] + 10 and len(buf) == 1 and first_x is not None
                            and abs(first_x - mode) < 5 and re.search(r"\(\d{4}[a-z]?[,)]", buf_first))
                    label = (prev["x1"] < rmax - 25 and len(txt) <= 40 and re.search(r"[,:]$", txt)
                             and r["x1"] < rmax - 25)
                    outdent = r["x0"] <= prev["x0"] - 10 and len(buf) >= 2
                    nextref = (re.search(r"\.$", prev["plain"].strip()) is not None
                               and re.match(r"^[A-Z][\w.&'’ ,-]{1,80}?\(\d{4}", txt) is not None
                               and re.search(r"\(\d{4}", buf_first) is not None)
                    if hang:
                        new = False      # second line of a reference with a hanging indent
                    elif label or outdent or nextref:
                        new = True       # "Kelebihan," on its own line / next hanging-indent entry
                if new or is_li or not buf:
                    flush()
                    if is_li:
                        items.append(["li", [re.sub(r"^\s*(?:•|\\?[-–])\s*", "", row_md(r, no))], None])
                        prev = r
                        continue
                if not buf:
                    first_x = r["x0"]
                    buf_full, buf_first = False, txt
                buf_full = buf_full or r["x1"] >= rmax - 3
                buf.append(row_md(r, no))
            prev = r
        flush()

        # cross-page continuation of an open paragraph
        if (items and items[0][0] == "para" and blocks and blocks[-1][2]
                and (abs((items[0][2] or mode) - mode) < 10 or CAPTION.match(
                    re.sub(r"^[*\s]+", "", blocks[-1][1][0])))
                and not CAPTION.match(re.sub(r"[*\x00]|I\d+", "", items[0][1][0]).strip())):
            prev_b = blocks.pop()
            items[0][1] = prev_b[1] + items[0][1]
        placed = []
        for it in items:
            if it[0] == "para" and imgs and CAPTION.match(re.sub(r"^[*\s]+", "", it[1][0])):
                f = imgs.pop(0)
                name = f"{slug}-fig-{len(fig_out) + 1:02d}.png"
                fig_out.append((f, name))
                placed.append(["img", name, False])
            placed.append(it if it[0] != "para" else ["para", it[1], False])
        for f in imgs:
            name = f"{slug}-fig-{len(fig_out) + 1:02d}.png"
            fig_out.append((f, name))
            placed.append(["img", name, False])
        if placed and placed[-1][0] == "para":
            lastline = re.sub(r"[*\s]+$", "", placed[-1][1][-1])
            placed[-1][2] = not re.search(r"[.!?:;]$", lastline)
        for kind, payload, extra in placed:
            if kind == "eq":
                blocks.append(["eq", (no, extra, payload), False])
            else:
                blocks.append([kind, payload, extra if kind == "para" else False])
        # eq numbering and placeholder ids are per page; inline ids assigned at render time

    out: list[str] = []
    ik: dict[int, int] = {}
    li_run: list[str] = []

    def put_inline(m):
        nonlocal n_ph
        pno, raw = inline[m.group(0)]
        ik[pno] = ik.get(pno, 0) + 1
        n_ph += 1
        raw = raw.replace("--", "- -").replace("\n", " ")
        return f"<!-- {C.PLACEHOLDER} page={pno} id=ieq-{pno}-{ik[pno]} raw: {raw} -->"

    def flush_li():
        if li_run:
            out.append("\n".join(li_run))
            li_run.clear()

    for kind, payload, _ in blocks:
        if kind != "li":
            flush_li()
        if kind == "para":
            text = C.normalise(_join_emphasis("\n".join(payload))).replace("\n", " ")
            text = re.sub(r"[ \t]{2,}", " ", text).strip()
            text = esc_start(text)
            out.append(re.sub(r"\x00I\d+\x00", put_inline, text))
        elif kind == "li":
            text = re.sub(r"[ \t]{2,}", " ", C.normalise("\n".join(payload)).replace("\n", " ")).strip()
            li_run.append("- " + re.sub(r"\x00I\d+\x00", put_inline, text))
        elif kind == "head":
            out.append("#" * _heading_level(payload) + " " + esc(payload.strip()))
        elif kind == "eq":
            no, k, raws = payload
            n_ph += 1
            rawtxt = "\n".join("    " + r.replace("--", "- -") for r in raws)
            out.append(f"<!-- {C.PLACEHOLDER} page={no} id=eq-{no}-{k}\nraw-pdftext:\n{rawtxt}\n-->")
        elif kind == "img":
            out.append(f"![Figure {payload.rsplit('-', 1)[1][:2]}]({payload})")
    flush_li()
    return "\n\n".join(out) + "\n", fig_out, n_ph


def cover_fields(pages: list[list[str]]) -> dict:
    lines = [l.strip() for l in pages[0] if l.strip()]
    text = "\n".join(lines)
    f: dict = {}
    m = re.search(r"\b(\d{8})\b", text)
    if m:
        f["nim"] = m.group(1)
    for key, pat in (("name", r"(?:Nama|Name|Oleh|By)\b\s*[:\-]?\s*(.*)"),
                     ("program", r"Program\s+Studi\s*[:\-]?\s*(.*)"),
                     ("title", r"Judul\s*[:\-]?\s*(.*)")):
        for i, l in enumerate(lines):
            mm = re.match(pat, l, re.I)
            if mm:
                v = mm.group(1).strip()
                if not v and i + 1 < len(lines):
                    v = lines[i + 1]
                v = re.sub(r"\b\d{8}\b", "", v).strip(" :-")
                if v:
                    f[key] = v
                    break
    if "title" not in f:
        skip = re.compile(r"^(tugas|makalah|mata kuliah|institut|program|fakultas|disusun|dosen|"
                          r"oleh|nama|nim|fi\d{4})\b|:", re.I)
        t = []
        for l in lines[:10]:
            if skip.search(l):
                if t:
                    break
                continue
            t.append(l)
            if len(t) == 3:
                break
        t = [x for x in t if not re.fullmatch(r"[\d\s./-]+", x)]  # a lone year / number is no title
        if t:
            f["title"] = " ".join(t)
    return f


COVER_LINE = re.compile(r"(?i)^\W*(nama|nim|mata ?kuliah|matakuliah|dosen|program studi|prodi|kelas|"
                        r"tugas( besar| akhir)?|laporan|makalah|paper|institut|fakultas|tahun)\b")


def docx_title(md: str) -> str:
    """Title of a Word paper: first heading; else a quoted cover line (“...”); else the first short
    bold-only paragraph that is not a cover field (Nama/NIM/Mata Kuliah/TUGAS AKHIR ...)."""
    h = re.search(r"(?m)^#{1,6}\s+(.+?)\s*#*$", md)
    if h:
        return h.group(1).strip()
    paras = [p.strip() for p in md.split("\n\n") if p.strip()][:15]
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"[*_]|\\(?=.)", "", t)).strip()
    for p in paras:
        t = clean(p)
        if len(t) > 8 and t[0] in "\"“" and t[-1] in "\"”“":
            return t.strip("\"“” ")
    for p in paras:
        if re.fullmatch(r"\*\*[^*].*\*\*", p, flags=re.S):
            t = clean(p)
            if not COVER_LINE.match(t) and 2 <= len(t.split()) <= 25:
                return t
    return ""


def first_title_line(pages: list[tuple[int, list[str]]]) -> str:
    """First non-empty line, plus directly following ALL-CAPS / "(...)" continuation lines
    (a heading wrapped over several lines, e.g. "... DEPOSITION" / "(PECVD)")."""
    for _, lines in pages:
        lines = [l.strip() for l in lines if l.strip()]
        if not lines:
            continue
        parts = [lines[0]]
        if lines[0].isupper():
            for l in lines[1:3]:
                if (l.isupper() or l.startswith("(")) and len(" ".join(parts + [l])) <= 120:
                    parts.append(l)
                else:
                    break
        return " ".join(parts)
    return ""



# --------------------------------------------------------------------------- #
# PDF slide decks (Canva / PowerPoint exports): one image + verbatim text per slide
# --------------------------------------------------------------------------- #
SLIDE_TOOLS = re.compile(r"(?i)canva|powerpoint|keynote|google slides|impress")


def is_slide_deck(pdf: Path) -> bool:
    """Landscape pages from a presentation tool. Multi-column cards on slides cannot be rebuilt
    as prose without reordering the author's text, so decks are published slide by slide."""
    info = C.run(["pdfinfo", str(pdf)]).stdout.decode("utf-8", "replace")
    tool = " ".join(re.findall(r"(?m)^(?:Creator|Producer):\s*(.*)$", info))
    m = re.search(r"Page size:\s*([\d.]+) x ([\d.]+)", info)
    return bool(SLIDE_TOOLS.search(tool) and m and float(m.group(1)) > 1.2 * float(m.group(2)))


def _md_escape_line(line: str) -> str:
    line = re.sub(r"([\\`*_$<>\[\]|])", r"\\\1", line)
    return re.sub(r"^(\s*)(#|>|[-+]\s|\d+[.)]\s)", lambda m: m.group(1) + "\\" + m.group(2), line)


def slides_to_markdown(pdf: Path, tmp: Path, slug: str):
    C.run(["pdftoppm", "-r", "120", "-png", str(pdf), str(tmp / "slide")])
    imgs = sorted(tmp.glob("slide-*.png"))
    out, figs = [], []
    for i, img in enumerate(imgs, 1):
        name = f"{slug}-fig-{i:02d}.png"
        figs.append((img, name))
        txt = C.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"]).stdout.decode("utf-8", "replace")
        paras = [" ".join(_md_escape_line(l.strip()) for l in b.splitlines() if l.strip())
                 for b in re.split(r"\n\s*\n", txt.replace("\f", ""))]
        paras = [p for p in paras if p]
        out.append(f"<!-- slide {i} -->\n![Slide {i}]({name})\n\n<details>\n<summary>Teks slide {i}</summary>\n\n"
                   + "\n\n".join(paras) + "\n\n</details>\n")
    return "\n".join(out), figs

# --------------------------------------------------------------------------- #
# DOCX -> markdown
# --------------------------------------------------------------------------- #
def docx_to_markdown(docx: Path, tmp: Path, slug: str):
    md = C.docx_markdown(docx, tmp)
    figs: list[tuple[Path, str]] = []
    seen: dict[str, str] = {}
    rx = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)(\{[^}]*\})?")

    def sub(m):
        p = Path(m.group(2))
        if not p.is_absolute():
            p = Path.cwd() / p
        if not p.exists():
            return m.group(0)
        key = str(p)
        if key not in seen:
            name = f"{slug}-fig-{len(figs) + 1:02d}{p.suffix.lower()}"
            figs.append((p, name))
            seen[key] = name
        return f"![{m.group(1)}]({seen[key]})"

    return rx.sub(sub, md), figs


# --------------------------------------------------------------------------- #
# placement
# --------------------------------------------------------------------------- #
def find_section_dir(chapter_dir: Path, section: str) -> Path:
    if chapter_dir.is_dir():
        nums = [0]
        for d in sorted(chapter_dir.iterdir()):
            m = re.match(r"^(\d\d) (.+)$", d.name)
            if d.is_dir() and m:
                nums.append(int(m.group(1)))
                if m.group(2).casefold() == section.casefold():
                    return d
        n = max(nums) + 1
    else:
        n = 1
    return chapter_dir / f"{n:02d} {safe_name(section)}"


def read_article(p: Path):
    parts = C.split_frontmatter(p.read_bytes())
    if parts is None:
        return None
    return parts[0], C.parse_frontmatter(parts[0]), parts[1]


def all_articles(root: Path):
    for p in sorted(root.rglob("*.md")) if root.exists() else []:
        if p.name in ("index.md", "Kontributor.md") or "attachments" in p.parts:
            continue
        r = read_article(p)
        if r and r[1].get("authors"):
            yield p, r[1]


def norm_title(t: str) -> str:
    return re.sub(r"\W+", " ", t, flags=re.U).strip().casefold()


# --------------------------------------------------------------------------- #
# ingest one file
# --------------------------------------------------------------------------- #
def ingest_file(src: Path, meta: dict, content_root: Path, manifest: Path,
                year: int, review_dir: Path) -> tuple[Path, int]:
    src = Path(src)
    ext = src.suffix.lower()
    if ext not in (".pdf", ".docx"):
        raise IngestError(f"{src.name}: only PDF and DOCX are accepted")
    root = C.article_root(content_root)
    sha = C.sha256_file(src)
    row = next((r for r in read_manifest(manifest) if r["file"] == src.name), {})
    cover = {}
    cover_pages = 0
    pages_raw = None
    slides = False
    if ext == ".pdf":
        pages_raw = C.pdf_pages(src)
        slides = is_slide_deck(src)
        cover_pages = 0 if slides else C.detect_cover(pages_raw)
        if cover_pages:
            cover = cover_fields(pages_raw)

    def pick(key):  # CLI/submission > manifest > cover
        for d in (meta, row, cover):
            if d.get(key):
                return str(d[key]).strip()
        return ""

    name, nim, program = pick("name"), pick("nim"), pick("program")
    if not (name and nim):
        raise IngestError(f"{src.name}: missing author fields ({'name ' if not name else ''}"
                          f"{'nim' if not nim else ''}); give submission.json, a manifest.csv row "
                          f"or a cover page")
    if not re.fullmatch(r"\d{8}", nim):
        raise IngestError(f"{src.name}: NIM must be 8 digits, got {nim!r}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        slug0 = "tmp"
        if ext == ".docx":
            md, figs = docx_to_markdown(src, tmp, slug0)
            inferred_title = docx_title(md) or src.stem
            n_ph = 0
        elif slides:
            md, figs = slides_to_markdown(src, tmp, slug0)
            inferred_title = first_title_line(C.strip_layout(pages_raw, 0)) or src.stem
            n_ph = 0
        else:
            md, figs, n_ph = pdf_to_markdown(src, cover_pages, tmp, slug0)
            pg = C.strip_layout(pages_raw, cover_pages)
            for pno, ln in C.REMOVED:
                print(f"  layout removed (p{pno}): {ln}", file=sys.stderr)
            inferred_title = first_title_line(pg) or src.stem
        title = pick("title") or inferred_title
        title = re.sub(r"\\(.)", r"\1", title).strip()
        slug = slugify(title)
        # re-slug attachment names
        md = md.replace(f"({slug0}-fig-", f"({slug}-fig-")
        figs = [(p, n.replace(f"{slug0}-fig-", f"{slug}-fig-", 1)) for p, n in figs]

        plain = C.md_to_text(md)
        lang = pick("lang") or guess_lang(plain)
        chapter, section, topic = pick("chapter"), pick("section"), pick("topic")
        if not chapter:
            r = match_topic(title, plain)
            if r:
                chapter, section = r["chapter"], r["section"]
                topic = topic or r["topic"]
        if chapter and chapter not in C.CHAPTERS:
            raise IngestError(f"{src.name}: chapter must be pvd, cvd or ecd, got {chapter!r}")
        needs_meta = not (chapter and section)

        # resubmission: same NIM + same title -> replace in place
        existing = next((p for p, fm in all_articles(root)
                         if fm["authors"][0].get("nim") == nim
                         and norm_title(str(fm.get("title", ""))) == norm_title(title)), None)
        order = None
        if existing:
            sec_dir = existing.parent
            old = read_article(existing)[1]
            order = old.get("order")
            chapter = old.get("chapter") or chapter
            section = old.get("section") or section
            needs_meta = not (chapter and section)
            old_src = old.get("source_file")
            if old_src and (sec_dir / old_src).exists():
                (sec_dir / old_src).unlink()
            for f in sec_dir.glob(f"attachments/{slug}-fig-*"):
                f.unlink()
            existing.unlink()
        elif needs_meta:
            sec_dir = root / C.UNSORTED
        else:
            sec_dir = find_section_dir(root / C.CHAPTERS[chapter], section)
        if order is None and not needs_meta:
            peers = [fm.get("order", 0) for p, fm in all_articles(sec_dir.parent)
                     if p.parent == sec_dir] if sec_dir.parent.exists() else []
            order = max([o for o in peers if isinstance(o, int)] + [0]) + 1

        sec_dir.mkdir(parents=True, exist_ok=True)
        (sec_dir / "original").mkdir(exist_ok=True)
        shutil.copyfile(src, sec_dir / "original" / src.name)
        if figs:
            (sec_dir / "attachments").mkdir(exist_ok=True)
            for p, n in figs:
                shutil.copyfile(p, sec_dir / "attachments" / n)

        # description: first full sentence of the body's prose (no headings, lists, figures)
        prose = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
        first = next((re.sub(r"\s+", " ", re.sub(r"\\(.)", r"\1", ln.replace("*", ""))).strip()
                      for ln in prose.split("\n\n")
                      if ln.strip() and not ln.lstrip().startswith(("#", "!", "<", ">", "|", "$", "- "))
                      and len(ln.split()) >= 6 and not COVER_LINE.match(ln.replace("*", "").strip())), "")
        desc = re.split(r"(?<=[.!?])\s+(?=[A-Z])", first, maxsplit=1)[0][:300]

        pending = ext == ".pdf" and not slides
        fm = {
            "title": title,
            "description": desc,
            "authors": [{"name": name, "nim": nim, **({"program": program} if program else {})}],
            "course": C.COURSE,
            "lecturer": C.LECTURER,
            "year": year,
            "lang": lang,
            "chapter": chapter or "",
            "section": section or "",
            "order": order or 0,
            "tags": ["fi5131-classwork", f"author/{nim}"] + ([topic] if topic else []),
            "source_file": f"original/{src.name}",
            "source_sha256": sha,
            "conversion": "pdf-pending" if pending else ("pdf-slides" if slides else "docx-pandoc"),
            **({"cover_pages": cover_pages} if pending else {}),
            "aliases": [],
            "draft": bool(pending or needs_meta),
            "publish": True,
        }
        out = sec_dir / f"{safe_name(title)}.md"
        fmtxt = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, width=10000)
        out.write_bytes(f"---\n{fmtxt}---\n".encode() + md.encode())
        if not pending and not needs_meta:
            seal(out)
        if ext == ".pdf":
            rd = review_dir / slug
            rd.mkdir(parents=True, exist_ok=True)
            C.run(["pdftoppm", "-r", "110", "-png", str(src), str(rd / "page")])

    upsert_manifest(manifest, {"file": src.name, "nim": nim, "name": name, "program": program,
                               "title": title, "chapter": chapter or "", "section": section or "",
                               "topic": topic or "", "lang": lang})
    return out, (C.NEEDS_METADATA if needs_meta else 0)


# --------------------------------------------------------------------------- #
# seal / place / refresh
# --------------------------------------------------------------------------- #
def seal(article: Path) -> None:
    article = Path(article)
    parts = C.split_frontmatter(article.read_bytes())
    if parts is None:
        raise IngestError(f"{article}: no frontmatter")
    fm_text, body = parts
    fm = C.parse_frontmatter(fm_text)
    if fm.get("conversion") == "pdf-pending":
        if C.PLACEHOLDER in body.decode("utf-8", "replace"):
            print(f"{article.name}: placeholders remain; stays pdf-pending (draft)", file=sys.stderr)
        elif fm.get("chapter") and fm.get("section"):
            fm_text = C.set_field(fm_text, "conversion", "pdf-reviewed")
            fm_text = C.set_field(fm_text, "draft", False)
        else:
            fm_text = C.set_field(fm_text, "conversion", "pdf-reviewed")
    fm_text = C.set_field(fm_text, "body_sha256", C.sha256_bytes(body))
    if not fm_text.endswith("\n"):
        fm_text += "\n"
    article.write_bytes(b"---\n" + fm_text.encode() + b"---\n" + body)
    print(f"sealed {article.name}: {C.sha256_bytes(body)}")


def place(article: Path, content_root: Path) -> Path:
    article = Path(article)
    _, fm, _ = read_article(article)
    chapter, section = fm.get("chapter"), fm.get("section")
    if chapter not in C.CHAPTERS or not section:
        raise IngestError("set chapter (pvd|cvd|ecd) and section in the frontmatter first")
    root = C.article_root(content_root)
    dest = find_section_dir(root / C.CHAPTERS[chapter], section)
    dest.mkdir(parents=True, exist_ok=True)
    src_dir = article.parent
    (dest / "original").mkdir(exist_ok=True)
    shutil.move(str(src_dir / fm["source_file"]), dest / fm["source_file"])
    body = article.read_text(encoding="utf-8")
    for a in set(re.findall(r"!\[[^\]]*\]\((?:\./)?(?:attachments/)?([^)/]+)\)", body)):
        if not (src_dir / "attachments" / a).exists():
            continue
        (dest / "attachments").mkdir(exist_ok=True)
        shutil.move(str(src_dir / "attachments" / a), dest / "attachments" / a)
    new = dest / article.name
    shutil.move(str(article), new)
    peers = [f.get("order", 0) for p, f in all_articles(root) if p.parent == dest and p != new]
    txt = new.read_bytes()
    fmt, bd = C.split_frontmatter(txt)
    fmt = C.set_field(fmt, "order", max([o for o in peers if isinstance(o, int)] + [0]) + 1)
    new.write_bytes(b"---\n" + fmt.encode() + b"---\n" + bd)
    return new


def _replace_table(path: Path, table: str, stub: str) -> None:
    block = f"{C.TABLE_START}\n{table}\n{C.TABLE_END}"
    if path.exists():
        t = path.read_text(encoding="utf-8")
        if C.TABLE_START in t and C.TABLE_END in t:
            a, b = t.index(C.TABLE_START), t.index(C.TABLE_END) + len(C.TABLE_END)
            t = t[:a] + block + t[b:]
        else:
            t = t.rstrip("\n") + "\n\n" + block + "\n"
    else:
        t = stub + "\n" + block + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(t, encoding="utf-8")


def refresh(content_root: Path) -> None:
    """Regenerate (between markers) each chapter index.md section list and Kontributor.md.
    The top-level index.md is hand-written and never touched."""
    root = C.article_root(content_root)
    arts = [(p, fm) for p, fm in all_articles(root) if not fm.get("draft")]
    # full path from the content root: with markdownLinkResolution "shortest" Quartz resolves
    # "./x" and bare folder-relative links wrongly; a root-anchored path always resolves
    link = lambda p: quote(p.relative_to(root.parents[2]).as_posix().removesuffix(".md"))  # noqa: E731
    cell = lambda s: str(s).replace("|", "\\|")  # noqa: E731
    nimtxt = lambda n: "NIM menyusul" if str(n) in ("00000000", "TBD", "") else str(n)  # noqa: E731
    for code, cdir in C.CHAPTERS.items():
        cpath = root / cdir
        if not cpath.is_dir():
            continue
        lines = []
        sdirs = sorted(d for d in cpath.iterdir() if d.is_dir() and re.match(r"^\d\d ", d.name))
        bab = list(C.CHAPTERS).index(code) + 1
        for si, sd in enumerate(sdirs):
            items = sorted(((fm.get("order", 0), p, fm) for p, fm in arts if p.parent == sd),
                           key=lambda x: (x[0], x[1].name))
            lines.append(f"- **[{sd.name[3:]}]({link(sd / 'index.md')})**")
            sec = []
            for _, p, fm in items:
                a = fm["authors"][0]
                lines.append(f"  - [{fm['title']}]({link(p)})"
                             f" — {a['name']} ({nimtxt(a['nim'])})")
                sec.append(f"- **[{fm['title']}]({link(p)})** — {a['name']} ({nimtxt(a['nim'])})"
                           + (f"\n  {fm['description']}" if fm.get("description") else ""))
            # section page: hand-written intro (kept) + generated article list and navigation
            nav = [f"[↑ Bab {bab} · {cdir[3:]}]({link(cpath / 'index.md')})"]
            if si > 0:
                nav.insert(0, f"[← {sdirs[si - 1].name[3:]}]({link(sdirs[si - 1] / 'index.md')})")
            if si + 1 < len(sdirs):
                nav.append(f"[{sdirs[si + 1].name[3:]} →]({link(sdirs[si + 1] / 'index.md')})")
            sstub = (f"---\ntitle: \"{sd.name[3:]}\"\ntags: [fi5131-classwork]\npublish: true\n---\n"
                     "<!-- hand-written section intro goes here -->\n")
            _replace_table(sd / "index.md", "### Artikel\n\n" + ("\n".join(sec) or "_(belum ada artikel)_")
                           + "\n\n" + " · ".join(nav), sstub)
        stub = (f"---\ntitle: \"{cdir[3:]}\"\ntags: [fi5131-classwork]\npublish: true\n---\n"
                "<!-- hand-written chapter intro goes here -->\n")
        _replace_table(cpath / "index.md", "\n".join(lines) or "_(belum ada artikel)_", stub)
    by: dict[tuple, list] = {}
    for p, fm in arts:
        a = fm["authors"][0]
        by.setdefault((a["nim"], a["name"], a.get("program", "")), []).append((p, fm))
    rows = ["| Nama | NIM | Program | Artikel |", "|---|---|---|---|"]
    for (nim, name, prog), lst in sorted(by.items()):
        links = "; ".join(f"[{cell(fm['title'])}]({link(p)})"
                          for p, fm in sorted(lst, key=lambda x: x[1]["title"]))
        rows.append(f"| {cell(name)} | {nimtxt(nim)} | {cell(prog)} | {links} |")
    stub = "---\ntitle: \"Kontributor\"\ntags: [fi5131-classwork]\npublish: true\n---\n"
    _replace_table(root / "Kontributor.md", "\n".join(rows), stub)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap_common = argparse.ArgumentParser(add_help=False)
    ap_common.add_argument("--content-root", type=Path, default=C.DEFAULT_CONTENT_ROOT)
    try:
        if argv and argv[0] == "seal":
            ap = argparse.ArgumentParser(parents=[ap_common])
            ap.add_argument("cmd")
            ap.add_argument("articles", nargs="+")
            a = ap.parse_args(argv)
            for x in a.articles:
                seal(Path(x))
            refresh(a.content_root)
            return 0
        if argv and argv[0] in ("place", "refresh"):
            ap = argparse.ArgumentParser(parents=[ap_common])
            ap.add_argument("cmd")
            ap.add_argument("article", nargs="?")
            a = ap.parse_args(argv)
            if a.cmd == "place":
                print(place(Path(a.article), a.content_root))
            refresh(a.content_root)
            return 0
        ap = argparse.ArgumentParser(description=__doc__, parents=[ap_common],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("files", nargs="*", type=Path)
        ap.add_argument("--inbox", type=Path)
        ap.add_argument("--manifest", type=Path, default=MANIFEST)
        ap.add_argument("--review-dir", type=Path, default=REVIEW_DIR)
        ap.add_argument("--year", type=int, default=dt.date.today().year)
        for k in ("nim", "name", "program", "title", "chapter", "section", "topic", "lang"):
            ap.add_argument(f"--{k}")
        a = ap.parse_args(argv)
        jobs: list[tuple[Path, dict]] = []
        cli = {k: getattr(a, k) for k in ("nim", "name", "program", "title", "chapter",
                                          "section", "topic", "lang") if getattr(a, k)}
        for f in a.files:
            jobs.append((f, dict(cli)))
        if a.inbox:
            for d in sorted(p for p in a.inbox.iterdir() if p.is_dir()):
                sub = d / "submission.json"
                s = json.loads(sub.read_text()) if sub.exists() else {}
                m = {"name": s.get("nama"), "nim": s.get("nim"), "program": s.get("program"),
                     "title": s.get("judul"), "topic": s.get("topik"), "lang": s.get("bahasa")}
                jd = (s.get("jenis_deposisi") or "").lower()
                if jd.startswith("fis"):
                    m["chapter"] = "pvd"
                elif jd.startswith("elektro") or jd.startswith("electro"):
                    m["chapter"] = "ecd"
                elif jd.startswith("kim"):
                    m["chapter"] = "cvd"
                m = {k: v for k, v in m.items() if v}
                srcs = [p for p in d.iterdir() if p.suffix.lower() in (".pdf", ".docx")]
                if len(srcs) != 1:
                    raise IngestError(f"{d}: expected exactly one PDF/DOCX, found {len(srcs)}")
                jobs.append((srcs[0], {**m, **cli}))
        if not jobs:
            ap.error("give files or --inbox")
        code = 0
        for f, meta in jobs:
            out, rc = ingest_file(f, meta, a.content_root, a.manifest, a.year, a.review_dir)
            print(f"{'NEEDS-METADATA ' if rc else ''}{out}")
            code = max(code, rc)
        refresh(a.content_root)
        return code
    except (IngestError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
