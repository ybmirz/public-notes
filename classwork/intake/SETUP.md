# Setup: FI5131 class-work intake (Form to Apps Script to GitHub Actions)

Flow: classmate submits the Form, `Code.gs` pushes branch `intake/<nim>-<ts>` (the file plus `submission.json`), `classwork-ingest.yml` converts, verifies, builds, opens a PR into `v4` and merges it if every check and the path guard pass, then starts `deploy.yml`.

## 1. Create the Form
Build it exactly as in `classwork/intake/FORM.md` (titles must match). In Responses, link a Google Sheet.

## 2. Add the script
In the Form: three-dot menu, Script editor (or in the linked Sheet: Extensions, Apps Script; the script must be bound to the Form so `e.response` has item responses, so use the Form's own editor). Replace the default code with `classwork/intake/Code.gs`.

## 3. Script properties
Project Settings, Script properties, add:
- `GITHUB_TOKEN`: a fine-grained personal access token. Create at github.com, Settings, Developer settings, Fine-grained tokens. Resource owner `ybmirz`, "Only select repositories": `ybmirz/public-notes`. Permission: Repository, **Contents: Read and write** (Metadata read is added automatically). Nothing else. It expires (max 1 year): put a reminder in your calendar and rotate it; when it expires the Sheet's `Status` column shows `ERROR: ... 401`.
- `GITHUB_REPO`: `ybmirz/public-notes` (optional, this is the default).
Never paste the token into the code, the Form, or chat.

## 4. Trigger
Triggers (clock icon), Add Trigger: function `onFormSubmit`, deployment Head, event source **From form**, event type **On form submit**. Approve the Drive/Forms/external-request permissions (once).

## 5. Check the token
In the editor pick `testSetup` and Run. Execution log must show `OK: ybmirz/public-notes ... v4 @ <sha>`.

## 6. GitHub settings
- Repo secret (Settings, Secrets and variables, Actions): `ANTHROPIC_API_KEY`. Only used for PDFs with equations or unknown topics.
- Settings, Actions, General, Workflow permissions: **Read and write permissions**, and tick **Allow GitHub Actions to create and approve pull requests**.
- Branch protection on `v4`: the workflow merges with `GITHUB_TOKEN` (`gh pr merge --squash`). If you protect `v4`, either leave "Require a pull request" without required approvals and without required status checks, or add GitHub Actions as a bypass actor. PRs created by `GITHUB_TOKEN` do not trigger `classwork-verify.yml`, so a required check from it would never report; the ingest job runs the same `verify.py --base` itself. If the merge is refused, the PR stays open with a comment, and you merge by hand.
- Merges made by `GITHUB_TOKEN` do not fire `on: push`, so the workflow runs `gh workflow run deploy.yml --ref v4` after merging (`deploy.yml` has `workflow_dispatch`). If you merge a PR by hand, the normal push trigger deploys.

## 7. Test with one submission
1. Submit the Form yourself with a short DOCX (a real NIM-looking 8 digits, e.g. your own).
2. Sheet: `Status` should read `OK` and `Branch` `intake/<nim>-<ts>` within seconds.
3. GitHub, Actions, "Ingest class-work submission": a DOCX with no placeholders skips the agent step.
4. A PR "FI5131: <title> (<nim>)" appears. If checks pass it is merged and the deploy starts; otherwise the PR comment says why.
5. Also try one bad submission (a .zip renamed, or a file over 25 MB): the Sheet shows `REJECTED` and nothing reaches GitHub.

## What gets rejected or held back
- Rejected in Apps Script (never pushed): bad NIM, no consent, not exactly one file, extension, MIME or magic bytes wrong, over 25 MB.
- Workflow fails (branch stays, nothing published): more or fewer than one inbox folder, bad `submission.json`.
- PR stays open: verify/build/KaTeX failure, placeholders left, article still draft or `_unsorted`, or changed paths outside that submission's section folder (see `classwork/changed_paths_ok.py`).

## Re-submission
Same NIM and same title replaces the article, original and figures in place (done by `ingest.py`); it is auto-merged only if verify passes against the new original.

## Revert or take down an article
Normal git: open the merged PR on GitHub, press "Revert" (creates a revert PR), merge it; `deploy.yml` redeploys. Or `git revert <squash-commit>` on `v4` and push. To remove only one author's work after a request, delete the article, its `attachments/` and `original/` files and its row in `classwork/manifest.csv`, run `python classwork/ingest.py refresh`, and merge. The submission file is never kept on `v4` (the workflow deletes `classwork/inbox/<dir>`); the git history of the closed `intake/*` branch is deleted with the branch.
The Form's Drive folder still holds the upload; delete it there too if needed.
