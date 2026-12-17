# FI5131 class-work tooling

Publishes classmates' papers (PDF/DOCX) as a topic-organised book, verbatim, and guards the text.

## Layout (content is under `content/Areas/Research/Electronic Materials FI5131 Class Work/`)
```
index.md                      hand-written "about" prose (never generated or hashed)
Kontributor.md                generated table name | NIM | program | articles (between classwork:table markers)
01 Deposisi Fisis (PVD)/      chapter pvd;  index.md = hand intro + generated section list
  01 Sputtering/              section: index.md (hand intro + generated article list and prev/up/next nav), <Title>.md, attachments/<slug>-fig-NN.png, original/<file>
02 Deposisi Kimia (CVD)/      chapter cvd
03 Deposisi Elektrokimia (ECD)/ chapter ecd (electrodeposition, liquid phase)
04 Lab Interaktif/            hand-written interactive pages (not class work)
_unsorted/                    only for drafts whose topic is not known yet (never published)
```
Frontmatter: title, description, authors[{name,nim,program}], course, lecturer, year, lang, chapter, section, order, tags, source_file, source_sha256, body_sha256, conversion (`docx-pandoc` | `pdf-pending` | `pdf-reviewed` | `authored`), cover_pages (pdf), aliases, draft. The body is only the author's text; author/NIM/download link are rendered from frontmatter by a Quartz component.

## Commands (always via the venv)
```
python classwork/ingest.py FILE.pdf|docx [--nim --name --program --title --chapter --section --topic --lang]
python classwork/ingest.py --inbox classwork/inbox/      # dirs with source file + submission.json {nama, nim, ...}
python classwork/ingest.py seal ARTICLE.md               # write body_sha256; pdf-pending -> pdf-reviewed if no placeholders
python classwork/ingest.py place ARTICLE.md              # move an _unsorted article once chapter/section are set
python classwork/ingest.py refresh                       # regenerate chapter lists + Kontributor
python classwork/verify.py [--content-root DIR] [ARTICLE.md ...]
git diff --name-only origin/v4...HEAD | python classwork/changed_paths_ok.py   # auto-merge guard
```
Options: `--content-root` (default `content/`), `--manifest`, `--review-dir` (page PNGs at 110 dpi, default `classwork/.review/`, git-ignored).
Exit codes of ingest: 0 ok, 2 error, 3 = no topic matched: article is a draft in `_unsorted/` with `chapter: ""`; an agent sets chapter/section (frontmatter only) and runs `place`.

## Adding a paper you received (e.g. on WhatsApp)
Save the file, then from the repo root (after `gh auth login` once):
```
classwork/add-paper.sh ~/Downloads/<file>.pdf --name "Nama Lengkap" --nim 2022xxxx [--program "Magister Fisika"]
```
It branches from `origin/v4`, converts, runs Claude Code headless only when a PDF has equations or the topic is unknown
(frontmatter + equation placeholders only), seals, runs `verify.py --base origin/v4`, the path guard and a Quartz build
with KaTeX scan, commits, asks "Publish?", then pushes, opens a PR and squash-merges it (`deploy.yml` publishes).
`--pr-only` leaves the PR open for review; `--no-agent` stops instead of calling Claude. Unknown NIM: `--nim 00000000`.

Fixing an author's NIM later: edit only the frontmatter (`authors[].nim`, the `author/<nim>` tag) and the
`classwork/manifest.csv` row, run `classwork/.venv/bin/python classwork/ingest.py refresh`, commit. The body hash is unaffected.

## Pipeline
1. Author fields: CLI > `submission.json` (nama, nim; optionally judul, topik, bahasa, program, jenis_deposisi) > `manifest.csv` row (matched by file name) > PDF cover page. Title: given, else cover "Judul", else the document's first heading / first line. Language: id/en stopword heuristic. Chapter/section/topic: `topics.yml` (keyword in title wins, else most hits in the first 3000 chars).
2. DOCX: pandoc (`pypandoc_binary`) `--extract-media --wrap=none`, OMML to `$..$`/`$$..$$`; sealed immediately.
3. PDF: `pdftotext -layout`, `pdfimages -png`; drops only the cover page (<= 250 words with NIM/cover keywords), page numbers, running headers/footers (edge lines repeated on >= 3 pages, <= 100 chars, not a long sentence) and images whose hash occurs on >= 3 pages. Equation blocks become `<!-- EQ-PLACEHOLDER page=P id=eq-P-K ... -->` with the raw pdftotext kept; article is `pdf-pending`, `draft: true`. An agent replaces each placeholder with LaTeX after checking the page PNG, then runs `seal`.
4. PDF slide decks (landscape pages from Canva/PowerPoint/Keynote/Google Slides/Impress, detected by `pdfinfo`): `conversion: pdf-slides`. Each slide becomes `<!-- slide N -->`, the slide rendered as an image, and the slide's text (pdftotext reading order) in a `<details>` block. Sealed immediately. verify checks that slide markers are 1..N in order and that each slide's words equal that PDF page's words as a multiset (order inside a slide is free; no math allowed).
5. Re-submission with the same NIM + title replaces the article, original and figures in place.
5. `verify.py` (CI in `deploy.yml`/`ci.yaml`, pre-commit hook) is the guard; see its docstring for the exact fidelity rules.

## Fidelity rules (verify.py / cwlib.py)
- Hash = sha256 of all bytes after the line `---` closing the frontmatter, no normalisation.
- Tokens = runs of Unicode letters/digits, case kept, after NFKC, quote unification, soft-hyphen removal, and joining `word-\nlower`. Punctuation/markup are not compared. Markdown syntax, comments, images and links' URLs are removed; `$..$`/`$$..$$` spans become one `<MATH>` token.
- PDF side only: equation lines (contain `=` or a math glyph and no Latin word of >= 4 letters, plus contiguous short continuation lines) are removed; leftover PDF-only math-like tokens (<= 3 chars, digits, Greek/math glyphs, exp/log/...) are tolerated only directly next to a math span in the article.
- Each contiguous block of PDF equation lines is one EQBLOCK token and each article math span one MATH token. A MATH run must sit opposite an EQBLOCK (any counts) or math-like PDF tokens; MATH opposite nothing, or an EQBLOCK opposite nothing (equation dropped), fails. `\text{}`/`\mathrm{}`/`\mbox{}`/`\operatorname{}` in a math span may not contain a Latin word of >= 4 letters that is absent from the original.
- DOCX: punctuation is compared as well (sequence must be identical); PDF stays punctuation-insensitive.
- `verify.py --base REF` (PR check `.github/workflows/classwork-verify.yml` uses `origin/<base_ref>`): an article that exists at REF with the same `source_sha256` must have byte-identical body and unchanged `body_sha256` (no re-seal unless the original changed).
- Anything else inserted, deleted or substituted fails.

## Setup
`python -m venv classwork/.venv && classwork/.venv/bin/pip install -r classwork/requirements.txt && classwork/install-hooks.sh`; poppler-utils must be installed.
