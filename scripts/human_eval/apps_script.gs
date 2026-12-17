/**
 * Child Talk Study -- collection backend for the standalone web build of the rating page (build_page.py --web-endpoint).
 *
 * Setup (once, ~5 minutes, any Google account):
 *   1. Create a Google Sheet (e.g. "child_talk_study_responses"). Extensions > Apps Script. Replace the editor's code with
 *      this file. Save.
 *   2. Deploy > New deployment > type "Web app". Execute as: Me. Who has access: Anyone. Deploy, authorize, and copy the
 *      web app URL (https://script.google.com/macros/s/.../exec).
 *   3. python scripts/human_eval/build_page.py <out.html> --web-endpoint <that URL> [--completion-code <Prolific code>]
 *
 * The page POSTs one JSON object per event (a CORS "simple request": text/plain body, no preflight). Three tabs fill up:
 *   profiles  one row per rater who consented (role, English level, UI language, Prolific ids)
 *   answers   one row per answer; a revised answer is a NEW row, so score.py keeps the latest row per (rater, item)
 *   slots     one row per rater who asked for an item list (build_plans.py slot); "finished" turns 1 when they reach the end.
 *             A new rater gets the slot with the least load (finished raters + raters who started in the last ACTIVE_MS and
 *             have not finished), then the fewest claims, then the lowest number: slots fill in order, two people working at
 *             once get different slots, and a session abandoned for over ACTIVE_MS stops holding its slot. Clear this tab after a pilot.
 * Updating this code: Deploy > Manage deployments > (pencil) > Version: New version > Deploy keeps the same URL;
 * "New deployment" would make a new URL and the page would need rebuilding.
 * Nothing here can read rows back: the sheet is visible only to its owner. The answer key never leaves the lab server.
 * Export: File > Download > CSV for each tab, then
 *   python scripts/human_eval/score.py --sheets answers.csv profiles.csv
 */
const PROFILE_COLS = ["received", "rater", "source", "study", "session", "consent", "role", "english", "ui", "started", "slot", "slot_from",
                      "degree", "field"];   // role: every ticked box, "; "-joined (2026-11-23; before that one choice)
const ANSWER_COLS = ["received", "rater", "source", "study", "session", "item", "choice", "first_choice", "changes", "rt_ms", "ui", "at"];
const SLOT_COLS = ["received", "rater", "slot", "finished"];
const ACTIVE_MS = 2 * 3600 * 1000;      // an unfinished claim holds its slot this long (the study takes ~40 minutes)
// Slots finished before this backend assigned slots (2026-11-21: the deployed script had no slot route, so the page fell back
// to a hash of the rater id). Counted as one finished rater each, so new raters fill the other plans first.
const PRIOR_SLOTS = [];   // plan slots already used by an earlier collection, if any

function tab_(name, cols) {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  let s = ss.getSheetByName(name);
  if (!s) { s = ss.insertSheet(name); s.appendRow(cols); s.setFrozenRows(1); }
  else if (s.getRange(1, cols.length).getValue() !== cols[cols.length - 1]) s.getRange(1, 1, 1, cols.length).setValues([cols]);   // columns added later
  return s;
}

function clip_(v) {                     // a public endpoint: keep every cell short and plain
  if (v === undefined || v === null) return "";
  return String(v).slice(0, 200);
}

// -> the rater's slot (the same one again if they already have one)
function slot_(rater, n) {
  const s = tab_("slots", SLOT_COLS), rows = s.getLastRow() > 1 ? s.getRange(2, 1, s.getLastRow() - 1, 4).getValues() : [];
  for (const r of rows) if (String(r[1]) === rater) return Number(r[2]);
  const load = new Array(n).fill(0), claims = new Array(n).fill(0), now = Date.now();
  for (const k of PRIOR_SLOTS) if (k >= 0 && k < n) { load[k]++; claims[k]++; }
  for (const r of rows) {
    const k = Number(r[2]);
    if (!(k >= 0 && k < n)) continue;
    claims[k]++;
    if (Number(r[3]) === 1 || now - new Date(r[0]).getTime() < ACTIVE_MS) load[k]++;
  }
  let best = 0;
  for (let k = 1; k < n; k++) if (load[k] < load[best] || (load[k] === load[best] && claims[k] < claims[best])) best = k;
  s.appendRow([new Date(), rater, best, 0]);
  return best;
}

function finished_(rater) {
  const s = tab_("slots", SLOT_COLS);
  if (s.getLastRow() < 2) return;
  const raters = s.getRange(2, 2, s.getLastRow() - 1, 1).getValues();
  for (let i = 0; i < raters.length; i++) if (String(raters[i][0]) === rater) { s.getRange(i + 2, 4).setValue(1); return; }
}

function doPost(e) {
  let ok = false, out = {};
  const lock = LockService.getScriptLock();
  try {
    const d = JSON.parse(e.postData.contents);
    lock.waitLock(10000);
    if (d.kind === "profile") {
      tab_("profiles", PROFILE_COLS).appendRow(PROFILE_COLS.map(c => c === "received" ? new Date() : clip_(d[c])));
      ok = true;
    } else if (d.kind === "answer" && d.item && d.rater) {
      tab_("answers", ANSWER_COLS).appendRow(ANSWER_COLS.map(c => c === "received" ? new Date() : clip_(d[c])));
      if (d.item === "__finish__") finished_(clip_(d.rater));
      ok = true;
    } else if (d.kind === "slot" && d.rater && Number.isInteger(d.n) && d.n > 0 && d.n <= 1000) {
      out.slot = slot_(clip_(d.rater), d.n);
      ok = true;
    }
  } catch (err) {
    ok = false;
  } finally {
    try { lock.releaseLock(); } catch (err) {}
  }
  return ContentService.createTextOutput(JSON.stringify(Object.assign({ok: ok}, out))).setMimeType(ContentService.MimeType.JSON);
}

function doGet() {
  return ContentService.createTextOutput(JSON.stringify({ok: true, service: "child talk study"})).setMimeType(ContentService.MimeType.JSON);
}
