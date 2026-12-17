# Reusable prompt: add class papers to the FI5131 book

> Attach the classmates' files (PDF or DOCX) to this prompt.
>
> Add the attached FI5131 class papers to my public-notes site (`~/dev/public-notes`) under `content/Areas/Research/Electronic Materials FI5131 Class Work/`, following `classwork/README.md`. Use the venv: `classwork/.venv/bin/python`.
>
> **Authors.** Fill in for every file; leave a cell blank only if the cover page / submission shows it:
> | file | name | NIM | chapter (pvd/cvd) | section | language |
> |---|---|---|---|---|---|
>
> **Steps**
> 1. `classwork/.venv/bin/python classwork/ingest.py <file> [--nim .. --name ..]` (or `--inbox classwork/inbox/`). Exit code 3 means no topic matched: set `chapter` (pvd|cvd|ecd), `section` and `topic` tag in the frontmatter only, then `ingest.py place <article.md>`.
> 2. DOCX is converted and sealed automatically. For a PDF, replace every `EQ-PLACEHOLDER` block with LaTeX (`$$...$$`, `\tag{n}` for equation numbers), checking each against its page image in `classwork/.review/<slug>/page-NN.png` (batches of ~5 pages per subagent). Then `ingest.py seal <article.md>`.
> 3. Update `classwork/manifest.csv` if a field was filled by hand; run `ingest.py refresh`.
> 4. Run `classwork/.venv/bin/python classwork/verify.py` and a local `npx quartz build`; show screenshots of each article next to its first page; open a PR into `v4`. Do not merge until told (auto-merge only if `changed_paths_ok.py` passes).
>
> **Rules**
> 1. The article body must be the author's text exactly: same words, typos, headings, equations, captions and references. Only page numbers, running headers/footers, the repeated logo and the cover page (its fields go into metadata) may be dropped.
> 2. Every figure goes into the section's `attachments/` and is embedded where it appears, caption verbatim. The original goes into `original/`.
> 3. You may write and update frontmatter only, plus replace equation placeholders before sealing. After `verify.py` passes never touch the body again; never edit `original/` or `attachments/`.
