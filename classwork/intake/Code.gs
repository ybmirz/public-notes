/**
 * FI5131 class-work intake. Bound to the response Form (Extensions > Apps Script).
 * Installable trigger: From form > On form submit > onFormSubmit.
 *
 * Script properties (Project Settings > Script properties), never in code:
 *   GITHUB_TOKEN  fine-grained PAT, only the repo, Contents: read & write
 *   GITHUB_REPO   optional, default ybmirz/public-notes
 */
var CFG = {
  DEFAULT_REPO: 'ybmirz/public-notes',
  BASE_BRANCH: 'v4',
  MAX_BYTES: 25 * 1024 * 1024,
  Q_NAME: 'Nama lengkap',
  Q_NIM: 'NIM',
  Q_FILE: 'File karya (PDF atau DOCX)',
  Q_CONSENT: 'Persetujuan publikasi',
  MIME_OK: {
    '.pdf': ['application/pdf'],
    '.docx': ['application/vnd.openxmlformats-officedocument.wordprocessingml.document']
  },
  STATUS_COL: 'Status',
  BRANCH_COL: 'Branch'
};

function onFormSubmit(e) {
  var sheet = e.range.getSheet();
  var row = e.range.getRow();
  try {
    var a = readAnswers_(e.response);
    var nim = String(a[CFG.Q_NIM] || '').trim();
    var nama = String(a[CFG.Q_NAME] || '').trim();

    var err = validate_(a, nama, nim);
    if (err) return logStatus_(sheet, row, 'REJECTED: ' + err, '');

    var file = DriveApp.getFileById(a.fileId);
    var original = file.getName();
    var ext = extOf_(original);
    var size = file.getSize();
    if (CFG.MIME_OK[ext] === undefined) return logStatus_(sheet, row, 'REJECTED: ekstensi harus .pdf atau .docx', '');
    if (size > CFG.MAX_BYTES) return logStatus_(sheet, row, 'REJECTED: file > 25 MB (' + size + ' bytes)', '');
    if (CFG.MIME_OK[ext].indexOf(file.getMimeType()) < 0) {
      return logStatus_(sheet, row, 'REJECTED: MIME ' + file.getMimeType() + ' tidak cocok dengan ' + ext, '');
    }
    var bytes = file.getBlob().getBytes();
    if (!magicOk_(bytes, ext)) return logStatus_(sheet, row, 'REJECTED: isi file bukan ' + ext, '');

    var now = new Date();
    var ts = Utilities.formatDate(now, 'UTC', 'yyyyMMddHHmm');
    var safe = sanitise_(original, ext);
    var sub = {
      nama: nama,
      nim: nim,
      consent: true,
      drive_file_id: a.fileId,
      sha256: hex_(Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, bytes)),
      submitted_at: now.toISOString(),
      original_filename: original
    };
    var branch = pushToGitHub_(nim, ts, safe, bytes, sub);
    logStatus_(sheet, row, 'OK', branch);
  } catch (ex) {
    logStatus_(sheet, row, 'ERROR: ' + String(ex.message || ex).slice(0, 400), '');
    throw ex; // so Apps Script emails the failure notice to the owner
  }
}

/** Run once from the editor after pasting the token: checks the token can read the repo. */
function testSetup() {
  var repo = repo_();
  var r = gh_('get', '/repos/' + repo);
  var ref = gh_('get', '/repos/' + repo + '/git/ref/heads/' + CFG.BASE_BRANCH);
  Logger.log('OK: ' + r.full_name + ', private=' + r.private + ', ' + CFG.BASE_BRANCH + ' @ ' + ref.object.sha +
    ', permissions=' + JSON.stringify(r.permissions || '(not reported)'));
}

// ---------------------------------------------------------------- answers
function readAnswers_(response) {
  var out = {};
  response.getItemResponses().forEach(function (ir) {
    var title = ir.getItem().getTitle();
    var v = ir.getResponse();
    if (title === CFG.Q_FILE) {
      out.fileIds = Array.isArray(v) ? v : [v];
      out.fileId = out.fileIds[0];
    } else {
      out[title] = v;
    }
  });
  return out;
}

function validate_(a, nama, nim) {
  if (!nama) return 'nama kosong';
  if (!/^\d{8}$/.test(nim)) return 'NIM harus 8 digit angka';
  var c = a[CFG.Q_CONSENT];
  var consented = Array.isArray(c) ? c.length > 0 : !!c;
  if (!consented) return 'persetujuan publikasi tidak dicentang';
  if (!a.fileIds || a.fileIds.length !== 1) return 'harus tepat satu file';
  return '';
}

function extOf_(name) {
  var m = /\.[^.]+$/.exec(name);
  return m ? m[0].toLowerCase() : '';
}

function sanitise_(name, ext) {
  var base = name.replace(/\.[^.]+$/, '');
  base = base.normalize ? base.normalize('NFKD').replace(/[̀-ͯ]/g, '') : base;
  base = base.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._-]+|[._-]+$/g, '').slice(0, 80);
  return (base || 'karya') + ext;
}

function magicOk_(bytes, ext) {
  if (ext === '.pdf') return bytes.length > 4 && bytes[0] === 0x25 && bytes[1] === 0x50 && bytes[2] === 0x44 && bytes[3] === 0x46;
  return bytes.length > 4 && bytes[0] === 0x50 && bytes[1] === 0x4b; // docx is a zip ("PK")
}

function hex_(digest) {
  return digest.map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

// ---------------------------------------------------------------- sheet log
function logStatus_(sheet, row, status, branch) {
  sheet.getRange(row, col_(sheet, CFG.STATUS_COL)).setValue(status);
  if (branch) sheet.getRange(row, col_(sheet, CFG.BRANCH_COL)).setValue(branch);
}

function col_(sheet, header) {
  var last = Math.max(sheet.getLastColumn(), 1);
  var heads = sheet.getRange(1, 1, 1, last).getValues()[0];
  var i = heads.indexOf(header);
  if (i >= 0) return i + 1;
  sheet.getRange(1, last + 1).setValue(header);
  return last + 1;
}

// ---------------------------------------------------------------- GitHub (Git Data API)
function repo_() {
  return PropertiesService.getScriptProperties().getProperty('GITHUB_REPO') || CFG.DEFAULT_REPO;
}

function gh_(method, path, body) {
  var token = PropertiesService.getScriptProperties().getProperty('GITHUB_TOKEN');
  if (!token) throw new Error('Script property GITHUB_TOKEN belum diisi');
  var opts = {
    method: method,
    headers: {
      Authorization: 'Bearer ' + token,
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28'
    },
    muteHttpExceptions: true
  };
  if (body !== undefined) {
    opts.contentType = 'application/json';
    opts.payload = JSON.stringify(body);
  }
  var res;
  for (var attempt = 0; attempt < 4; attempt++) {
    res = UrlFetchApp.fetch('https://api.github.com' + path, opts);
    var code = res.getResponseCode();
    if (code < 500 && code !== 429) break;
    Utilities.sleep(1000 * Math.pow(2, attempt));
  }
  var status = res.getResponseCode();
  var text = res.getContentText();
  if (status < 200 || status >= 300) {
    var err = new Error('GitHub ' + method + ' ' + path + ' -> ' + status + ' ' + text.slice(0, 200));
    err.status = status;
    throw err;
  }
  return text ? JSON.parse(text) : {};
}

function pushToGitHub_(nim, ts, safeName, fileBytes, submission) {
  var repo = repo_();
  var base = gh_('get', '/repos/' + repo + '/git/ref/heads/' + CFG.BASE_BRANCH).object.sha;
  var baseCommit = gh_('get', '/repos/' + repo + '/git/commits/' + base);

  var branch = 'intake/' + nim + '-' + ts;
  try {
    gh_('post', '/repos/' + repo + '/git/refs', { ref: 'refs/heads/' + branch, sha: base });
  } catch (ex) {
    if (ex.status !== 422) throw ex; // branch name taken (same NIM, same minute): add a suffix
    branch += '-' + Utilities.getUuid().slice(0, 4);
    gh_('post', '/repos/' + repo + '/git/refs', { ref: 'refs/heads/' + branch, sha: base });
  }
  var dir = 'classwork/inbox/' + branch.replace(/^intake\//, '');

  var fileBlob = gh_('post', '/repos/' + repo + '/git/blobs',
    { content: Utilities.base64Encode(fileBytes), encoding: 'base64' });
  var subBlob = gh_('post', '/repos/' + repo + '/git/blobs',
    { content: JSON.stringify(submission, null, 2) + '\n', encoding: 'utf-8' });

  var tree = gh_('post', '/repos/' + repo + '/git/trees', {
    base_tree: baseCommit.tree.sha,
    tree: [
      { path: dir + '/' + safeName, mode: '100644', type: 'blob', sha: fileBlob.sha },
      { path: dir + '/submission.json', mode: '100644', type: 'blob', sha: subBlob.sha }
    ]
  });
  var commit = gh_('post', '/repos/' + repo + '/git/commits', {
    message: 'Intake: ' + submission.nim + ' ' + safeName,
    tree: tree.sha,
    parents: [base]
  });
  gh_('patch', '/repos/' + repo + '/git/refs/heads/' + branch, { sha: commit.sha, force: false });
  return branch;
}
