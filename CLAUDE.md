# public-notes

Quartz 5 site (default branch `v4`, kept as the deploy branch name).

- Config: `quartz.config.yaml` (extends `quartz.config.default.yaml`); TS-only overrides (explorer sort) in `quartz.ts`.
- Site plugin `plugins/miru` (local, symlinked into `.quartz/plugins/`): `Miru` component (home "now" block from `content/now.md`, FI5131 chapter bar), sidenotes, old-URL `redirects`. See its README.
  After editing it: `cd plugins/miru && npm install && npm run build`, commit `dist/` (CI uses the committed build).
- Small core patch: `quartz/components/Head.tsx` (class-work authors in `<title>`, author meta, JSON-LD from `quartz/util/seo.ts`).
- Build: `npx quartz plugin install && npx quartz build`. URLs are lowercase-hyphenated; case redirects are only written on case-sensitive file systems (CI).

## FI5131 class-work book (`content/Areas/Research/Electronic Materials FI5131 Class Work/`)

This folder holds classmates' papers published verbatim. Rules for agents:

- NEVER edit the text below the frontmatter of any `.md` under that folder. Bodies are hash-locked (`body_sha256`) and compared word by word with `original/`.
- NEVER edit anything in `original/` or `attachments/`.
- You may edit frontmatter only (metadata such as `chapter`, `section`, `title`, `lang`), and, for `conversion: pdf-pending` articles before sealing, replace `EQ-PLACEHOLDER` blocks with LaTeX per `classwork/INGEST_PROMPT.md`.
- Run `classwork/verify.py` before every commit touching `classwork/` or that folder (the pre-commit hook does it; install with `classwork/install-hooks.sh`).
- Use the venv: `classwork/.venv/bin/python classwork/verify.py` (create it with `python -m venv classwork/.venv && classwork/.venv/bin/pip install -r classwork/requirements.txt`). System needs `poppler` (pdftotext, pdfimages, pdftoppm).
- Pipeline and commands: `classwork/README.md`.
