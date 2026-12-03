#!/usr/bin/env python3
"""Auto-merge guard. Reads changed repo-relative paths (args, or stdin one per line) and exits 0
only if they all lie in:
  * exactly ONE section folder  content/<SECTION_REL>/<NN Chapter>/<NN Section>/**
  * classwork/manifest.csv
  * classwork/inbox/**                       (the intake submission itself)
  * the generated index.md of that same chapter, and <SECTION_REL>/Kontributor.md
At least one path must be in a section folder. Anything else (including _unsorted/, other
chapters' indexes, the hand-written top-level index.md, code) -> exit 1 with the offenders.
Usage: git diff --name-only origin/v4...HEAD | python classwork/changed_paths_ok.py
"""
import posixpath
import re
import sys

BASE = "content/Areas/Research/Electronic Materials FI5131 Class Work"


def main() -> int:
    raw = sys.argv[1:] or [l for l in sys.stdin.read().splitlines()]
    paths = [posixpath.normpath(p.strip()) for p in raw if p.strip()]
    sections, bad, chapter_idx = set(), [], set()
    for p in paths:
        if p.startswith("../") or p.startswith("/"):
            bad.append(p)
        elif p == "classwork/manifest.csv" or p.startswith("classwork/inbox/") \
                or p == f"{BASE}/Kontributor.md":
            continue
        elif (m := re.fullmatch(re.escape(BASE) + r"/(\d\d [^/]+)/index\.md", p)):
            chapter_idx.add(m.group(1))
        elif (m := re.fullmatch(re.escape(BASE) + r"/(\d\d [^/]+)/(\d\d [^/]+)/.+", p)):
            sections.add((m.group(1), m.group(2)))
        else:
            bad.append(p)
    if len(sections) != 1:
        print(f"changed_paths_ok: expected exactly 1 section folder, found {len(sections)}: "
              f"{sorted(sections)}", file=sys.stderr)
        return 1
    chapter = next(iter(sections))[0]
    bad += [f"{BASE}/{c}/index.md" for c in chapter_idx if c != chapter]
    if bad:
        print("changed_paths_ok: paths outside the allowed set:\n  " + "\n  ".join(bad),
              file=sys.stderr)
        return 1
    print(f"changed_paths_ok: ok ({chapter} / {next(iter(sections))[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
