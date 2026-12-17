#!/usr/bin/env python3
"""Human evaluation, step 3: inline data/human_eval/items.json (+ plans.json, build_plans.py) into the rating page (page_template.html).
The answer key never enters the page; the punctuation and Korean translation (polish_items.py) ride inside the items.

  python scripts/human_eval/build_page.py [OUT]                         claude.ai build (claude.ai db, signed-in account id)
  python scripts/human_eval/build_page.py OUT --web-endpoint URL [--completion-code CODE]
        standalone web build: no account needed; answers go to a Google Apps Script web app (apps_script.gs) that appends
        rows to a sheet; rater id = Prolific's PROLIFIC_PID when present, else a random id kept in the browser.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", nargs="?", default=str(ROOT / "data/human_eval/rating_page.html"))
ap.add_argument("--web-endpoint", default=None)
ap.add_argument("--completion-code", default=None, help="Prolific completion code shown at the end (and used for the return link)")
a = ap.parse_args()
items = json.loads((ROOT / "data/human_eval/items.json").read_text())
esc = lambda o: json.dumps(o, ensure_ascii=False).replace("</", "<\\/")
web = {"endpoint": a.web_endpoint, "code": a.completion_code} if a.web_endpoint else None
out = Path(a.out)
pp = ROOT / "data/human_eval/plans.json"             # build_plans.py: fixed per-rater lists (absent -> the page draws per rater)
plans = json.loads(pp.read_text()) if pp.exists() else None
if plans:
    ids = {it["id"] for v in items.values() for it in v}
    assert all(i in ids for p in plans["plans"] for i in p), "plans.json is stale: rerun build_plans.py after build_items/polish"
    plans = {"raters": plans["raters"], "plans": plans["plans"]}
html = (ROOT / "scripts/human_eval/page_template.html").read_text().replace("__ITEMS__", esc(items)).replace("__WEB__", esc(web)) \
    .replace("__PLANS__", esc(plans))
if web:                                                  # a public host: keep the page out of search engines (the link is the access)
    html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' \
           '<meta name="robots" content="noindex,nofollow"></head><body>' + html + '</body></html>'
out.write_text(html)
n = {k: len(v) for k, v in items.items()}
print(f"{out}: {'web' if web else 'claude.ai'} build, items {n}, {plans['raters'] if plans else 'no'} fixed rater slots, {out.stat().st_size / 1024:.0f} KB")
