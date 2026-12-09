# Google Form spec: pengumpulan karya FI5131

Build this by hand at forms.google.com. Labels are in Indonesian and must stay exactly as written, because `Code.gs` reads the answers by question title.

## Description (shown at the top)
"Unggah makalah/tugas FI5131 dalam format PDF atau DOCX (maks. 25 MB). Karya akan dipublikasikan apa adanya di notes.mirzahiday.at beserta nama dan NIM penulis."

## Questions (in this order, all required)
| # | Title (exact) | Type | Validation |
|---|---|---|---|
| 1 | `Nama lengkap` | Short answer | none |
| 2 | `NIM` | Short answer | Response validation, Text, Regular expression, Matches, `^\d{8}$`, message "NIM harus 8 digit angka" |
| 3 | `File karya (PDF atau DOCX)` | File upload | Allow only specific file types: PDF and Document (Document also admits .doc/.gdoc; the script rejects anything but .pdf/.docx). Maximum number of files: 1. Maximum file size: 100 MB |
| 4 | `Persetujuan publikasi` | Checkboxes, one option | Option text: `Saya setuju karya ini beserta nama dan NIM saya dipublikasikan di notes.mirzahiday.at`. Question marked Required |

No other questions. `Code.gs` looks up all four titles literally.

## File size note
Forms only offers 1 MB, 10 MB, 100 MB, 1 GB and 10 GB limits (not 25 MB). Pick 100 MB in the Form and let `Code.gs` enforce 25 MB; larger files are marked `REJECTED` in the sheet and never reach GitHub.

## Settings
- Responses: **Collect email addresses = Off** (neither the sheet nor the repo should hold emails). Only turn it on if you want emails in the sheet; the script never sends them to GitHub.
- Responses: Allow response editing = Off. Limit to 1 response = Off (a corrected re-submission must be possible).
- Sign-in: a File upload question forces respondents to sign in with Google. This is expected and needed for uploads.
- Confirmation message: "Terima kasih. Karya Anda diproses otomatis; jika lolos pemeriksaan akan terbit dalam beberapa menit."
- Uploads land in a Drive folder created by the Form ("<Form name> (File responses)") in the owner's Drive. Keep it private.
- Responses tab: link to a Google Sheet. `Code.gs` adds two columns, `Status` and `Branch`, on first use.
- The Form must be owned by the account whose Apps Script holds the token.
