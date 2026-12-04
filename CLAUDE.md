# public-notes

Quartz 4 site (default branch `v4`).

## FI5131 class-work book (`content/Areas/Research/Electronic Materials FI5131 Class Work/`)

This folder holds classmates' papers published verbatim. Rules for agents:

- NEVER edit the text below the frontmatter of any `.md` under that folder. Bodies are hash-locked (`body_sha256`) and compared word by word with `original/`.
- NEVER edit anything in `original/` or `attachments/`.
- You may edit frontmatter only (metadata such as `chapter`, `section`, `title`, `lang`), and, for `conversion: pdf-pending` articles before sealing, replace `EQ-PLACEHOLDER` blocks with LaTeX per `classwork/INGEST_PROMPT.md`.
- Run `classwork/verify.py` before every commit touching `classwork/` or that folder (the pre-commit hook does it; install with `classwork/install-hooks.sh`).
- Use the venv: `classwork/.venv/bin/python classwork/verify.py` (create it with `python -m venv classwork/.venv && classwork/.venv/bin/pip install -r classwork/requirements.txt`). System needs `poppler` (pdftotext, pdfimages, pdftoppm).
- Pipeline and commands: `classwork/README.md`.
