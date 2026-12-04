#!/usr/bin/env bash
# FI5131 intake pipeline, called by .github/workflows/classwork-ingest.yml.
#
#   run_ingest.sh [--local] validate   exactly one inbox dir, pdf/docx, <=25 MB, good submission.json
#   run_ingest.sh [--local] convert    apt + venv + ingest.py --inbox; writes state, GITHUB_OUTPUT
#   run_ingest.sh [--local] finish     place/seal, git rm inbox, verify, quartz build, PR, merge gate
#   run_ingest.sh [--local] all        validate + convert + finish (agent step skipped locally)
#
# The agent step lives in the workflow (between convert and finish).
# --local: no apt, no agent, no git push, no gh calls (prints what it would do).
# Env: PY (python, default "python"), INBOX (classwork/inbox), BASE_REF (origin/v4),
#      BASE_BRANCH (v4), STATE_DIR, SKIP_BUILD=1 to skip npm/quartz locally.
set -euo pipefail

LOCAL=0
ARGS=()
for a in "$@"; do
  if [ "$a" = "--local" ]; then LOCAL=1; else ARGS+=("$a"); fi
done
CMD="${ARGS[0]:-all}"

PY="${PY:-python}"
INBOX="${INBOX:-classwork/inbox}"
BASE_BRANCH="${BASE_BRANCH:-v4}"
BASE_REF="${BASE_REF:-origin/$BASE_BRANCH}"
MAX_BYTES=$((25 * 1024 * 1024))
STATE_DIR="${STATE_DIR:-${RUNNER_TEMP:-/tmp}/intake-state}"
mkdir -p "$STATE_DIR"
STATE="$STATE_DIR/state.env"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}"

say() { echo "[intake] $*"; }
fail() { # PR-comment-ready message
  local msg="**Intake rejected.** $*"
  echo "::error::$*"
  echo "$msg" | tee -a "$SUMMARY" >&2
  exit 1
}
run_or_print() { # network/side-effect commands
  if [ "$LOCAL" = 1 ]; then say "(local) would run: $*"; else "$@"; fi
}
out() { [ -n "${GITHUB_OUTPUT:-}" ] && echo "$1=$2" >> "$GITHUB_OUTPUT" || true; }
save() { printf '%s=%q\n' "$1" "$2" >> "$STATE"; }
fm() { # fm FILE KEY -> frontmatter value (empty if missing)
  "$PY" - "$1" "$2" <<'PYEOF'
import sys, re, yaml
t = open(sys.argv[1], encoding="utf-8").read()
m = re.match(r"---\n(.*?)\n---\n", t, re.S)
v = (yaml.safe_load(m.group(1)) or {}).get(sys.argv[2], "") if m else ""
print("" if v is None else v)
PYEOF
}

# ------------------------------------------------------------------ validate
validate() {
  [ -d "$INBOX" ] || fail "No \`$INBOX\` directory on this branch."
  mapfile -t dirs < <(find "$INBOX" -mindepth 1 -maxdepth 1 -type d | sort)
  [ "${#dirs[@]}" -eq 1 ] || fail "Expected exactly 1 inbox directory, found ${#dirs[@]}."
  local d="${dirs[0]}"
  mapfile -t files < <(find "$d" -mindepth 1 -type f ! -name submission.json)
  [ "${#files[@]}" -eq 1 ] || fail "Expected exactly 1 document in \`$d\`, found ${#files[@]}."
  local f="${files[0]}" lc
  lc="$(printf '%s' "$f" | tr '[:upper:]' '[:lower:]')"
  case "$lc" in *.pdf | *.docx) ;; *) fail "\`$(basename "$f")\` is not a PDF or DOCX file." ;; esac
  [ "$(stat -c %s "$f")" -le "$MAX_BYTES" ] || fail "\`$(basename "$f")\` is larger than 25 MB."
  local magic; magic="$(head -c 4 "$f" | od -An -c | tr -d ' ')"
  case "$lc" in
    *.pdf) [ "$magic" = "%PDF" ] || fail "Content of \`$(basename "$f")\` is not a PDF." ;;
    *.docx) [ "${magic:0:2}" = "PK" ] || fail "Content of \`$(basename "$f")\` is not a DOCX." ;;
  esac
  [ -f "$d/submission.json" ] || fail "\`$d/submission.json\` is missing."
  "$PY" - "$d/submission.json" "$(basename "$d")" <<'PYEOF' || fail "submission.json is invalid (need nama, 8-digit nim matching the folder name, consent true)."
import json, re, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
assert isinstance(s.get("nama"), str) and s["nama"].strip()
assert re.fullmatch(r"\d{8}", str(s.get("nim", "")))
assert s.get("consent") is True
assert sys.argv[2].startswith(str(s["nim"]) + "-")
for bad in ("email", "e-mail"):
    assert bad not in s
PYEOF
  : > "$STATE"
  save INBOX_DIR "$d"
  save SRC_NAME "$(basename "$f")"
  save AUTHOR "$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["nama"])' "$d/submission.json")"
  save NIM "$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["nim"])' "$d/submission.json")"
  save SUBMITTED_AT "$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("submitted_at",""))' "$d/submission.json")"
  say "validate ok: $d / $(basename "$f")"
}

# ------------------------------------------------------------------ convert
convert() {
  # shellcheck disable=SC1090
  source "$STATE"
  if [ "$LOCAL" = 0 ]; then
    sudo apt-get update -qq && sudo apt-get install -y -qq poppler-utils
    python -m venv classwork/.venv
    classwork/.venv/bin/pip install -q -r classwork/requirements.txt
    PY="$PWD/classwork/.venv/bin/python"
  else
    say "(local) skip apt/venv; PY=$PY"
  fi
  local log="$STATE_DIR/ingest.out" rc=0
  "$PY" classwork/ingest.py --inbox "$INBOX/" > "$log" || rc=$?
  cat "$log"
  [ "$rc" = 0 ] || [ "$rc" = 3 ] || fail "ingest.py failed with exit code $rc (see log)."
  local last article
  last="$(grep -v '^$' "$log" | tail -n1)"
  article="${last#NEEDS-METADATA }"
  [ -f "$article" ] || fail "ingest.py did not report an article path (got: $last)."
  local pages; pages="$(grep -o 'EQ-PLACEHOLDER page=[0-9]*' "$article" | sed 's/.*=//' | sort -nu | paste -sd, - || true)"
  local needs=false
  if [ "$rc" = 3 ] || [ -n "$pages" ]; then needs=true; fi
  # no title found in the document -> ingest fell back to the file name; let the agent set `title`
  if [ "$(basename "$article" .md)" = "$(basename "${SRC_NAME%.*}")" ]; then needs=true; fi
  local review=""
  if [ -d classwork/.review ]; then review="$(ls -dt classwork/.review/*/ 2>/dev/null | head -n1 || true)"; review="${review%/}"; fi
  save ARTICLE "$article"; save INGEST_RC "$rc"; save NEEDS_AGENT "$needs"
  save PLACEHOLDER_PAGES "$pages"; save REVIEW_DIR "$review"
  out article "$article"; out needs_agent "$needs"; out review_dir "$review"; out ingest_rc "$rc"
  out placeholder_pages "$pages"
  say "converted: $article (exit $rc, needs_agent=$needs, placeholder pages: ${pages:-none})"
}

# ------------------------------------------------------------------ finish
finish() {
  # shellcheck disable=SC1090
  source "$STATE"
  local article="$ARTICLE" problems=() checks=()
  [ "$LOCAL" = 1 ] || PY="$PWD/classwork/.venv/bin/python"

  # place + seal after the agent (frontmatter / equations)
  if [ "$NEEDS_AGENT" = true ]; then
    if [ -n "$(fm "$article" chapter)" ] && [[ "$article" == *"/_unsorted/"* ]]; then
      article="$("$PY" classwork/ingest.py place "$article" | grep -v '^$' | head -n1)"
      say "placed: $article"
    fi
    "$PY" classwork/ingest.py seal "$article"
    [ -f "$article" ] || fail "article vanished after seal: $article"
  fi
  if grep -q 'EQ-PLACEHOLDER' "$article"; then problems+=("equation placeholders remain in the article"); fi
  [[ "$article" == *"/_unsorted/"* ]] && problems+=("article is still in _unsorted/ (no chapter/section)")
  [ "$(fm "$article" draft)" = "True" ] && problems+=("article is still marked draft")

  # the inbox must not reach v4
  git rm -rq --ignore-unmatch -- "$INBOX_DIR"
  rm -rf "$INBOX_DIR"

  # verify + build
  local verify_out="$STATE_DIR/verify.out" vok=0
  "$PY" classwork/verify.py --base "$BASE_REF" > "$verify_out" 2>&1 || vok=1
  cat "$verify_out"
  [ "$vok" = 0 ] && checks+=("verify.py --base $BASE_REF: pass") || problems+=("verify.py failed")

  local bok=skipped
  if [ "$LOCAL" = 1 ] && [ "${SKIP_BUILD:-0}" = 1 ]; then
    say "(local) build skipped"
  else
    [ "$LOCAL" = 1 ] || npm ci --silent
    if npx quartz build > "$STATE_DIR/build.out" 2>&1; then
      if grep -rl 'class="katex-error"' public | head -n5 | grep -q .; then
        bok=katex; problems+=("KaTeX errors in built pages: $(grep -rl 'class="katex-error"' public | head -n5 | tr '\n' ' ')")
      else bok=pass; fi
    else
      bok=fail; tail -n 30 "$STATE_DIR/build.out" || true; problems+=("npx quartz build failed")
    fi
    checks+=("quartz build + katex-error scan: $bok")
  fi

  # commit
  local branch="${GITHUB_REF_NAME:-$(git rev-parse --abbrev-ref HEAD)}"
  git config user.name >/dev/null 2>&1 || git config user.name "github-actions[bot]"
  git config user.email >/dev/null 2>&1 || git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  git add -A
  git commit -q --no-verify -m "Ingest FI5131 submission: $NIM $(basename "$article" .md)" \
    -m "Submitted-at: ${SUBMITTED_AT:-unknown}" -m "Consent: published with name and NIM (Form checkbox, submission.json consent=true)" || true
  say "committed on $branch"
  run_or_print git push origin "HEAD:refs/heads/$branch"

  # path guard
  local guard_out="$STATE_DIR/guard.out" gok=0
  git diff --name-only "$BASE_REF"...HEAD | "$PY" classwork/changed_paths_ok.py > "$guard_out" 2>&1 || gok=1
  cat "$guard_out"
  [ "$gok" = 0 ] && checks+=("changed_paths_ok.py: pass") || problems+=("path guard refused: $(tr '\n' ' ' < "$guard_out")")

  # PR
  local title chapter section conv body
  title="$(fm "$article" title)"; chapter="$(fm "$article" chapter)"; section="$(fm "$article" section)"
  conv="$(fm "$article" conversion)"
  body="$STATE_DIR/pr-body.md"
  {
    echo "**Author:** $AUTHOR (NIM $NIM)"
    echo "**Title:** $title"
    echo "**Chapter / section:** ${chapter:-?} / ${section:-?}"
    echo "**Conversion:** $conv"
    echo "**Submitted at:** ${SUBMITTED_AT:-unknown}; consent to publish name and NIM given on the Form."
    echo "**Agent step:** $([ "$NEEDS_AGENT" = true ] && echo "ran (placeholder pages: ${PLACEHOLDER_PAGES:-none}; metadata exit code $INGEST_RC)" || echo "not needed")"
    echo
    echo "### Checks"
    for c in "${checks[@]}"; do echo "- $c"; done
    if [ "${#problems[@]}" -gt 0 ]; then
      echo; echo "### Not auto-merged"
      for p in "${problems[@]}"; do echo "- $p"; done
    fi
  } > "$body"
  run_or_print gh pr create --base "$BASE_BRANCH" --head "$branch" --title "FI5131: $title ($NIM)" --body-file "$body"

  # merge gate
  if [ "${#problems[@]}" -eq 0 ]; then
    say "MERGE DECISION: auto-merge (verify, build, path guard all passed)"
    run_or_print gh pr merge "$branch" --squash --delete-branch
    # merges by GITHUB_TOKEN do not trigger on:push, so start the deploy explicitly
    run_or_print gh workflow run deploy.yml --ref "$BASE_BRANCH"
  else
    say "MERGE DECISION: leave PR open"
    printf '  - %s\n' "${problems[@]}"
    { echo "Auto-merge skipped:"; printf -- '- %s\n' "${problems[@]}"; } > "$STATE_DIR/comment.md"
    run_or_print gh pr comment "$branch" --body-file "$STATE_DIR/comment.md"
  fi
  { echo "### Intake result"; cat "$body"; } >> "$SUMMARY"
}

case "$CMD" in
  validate) validate ;;
  convert) convert ;;
  finish) finish ;;
  all) validate; convert; finish ;;
  *) echo "usage: $0 [--local] validate|convert|finish|all" >&2; exit 2 ;;
esac
