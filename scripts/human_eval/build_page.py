#!/usr/bin/env python3
"""Human evaluation, step 3: inline data/human_eval/items.json and plans.json (build_plans.py) into the rating page
(page_template.html). The answer key never enters the page. Answers go to a Google Apps Script web app (apps_script.gs) that
appends rows to a sheet; rater id = Prolific's PROLIFIC_PID when present, else a random id kept in the browser.

  python scripts/human_eval/build_page.py OUT --web-endpoint URL [--completion-code CODE]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", nargs="?", default=str(ROOT / "data/human_eval/rating_page.html"))
ap.add_argument("--web-endpoint", required=True, help="the Apps Script web app URL")
ap.add_argument("--completion-code", default=None, help="Prolific completion code shown at the end (and used for the return link)")
a = ap.parse_args()
items = json.loads((ROOT / "data/human_eval/items.json").read_text())
esc = lambda o: json.dumps(o, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
web = {"endpoint": a.web_endpoint, "code": a.completion_code}
plans = json.loads((ROOT / "data/human_eval/plans.json").read_text())
ids = {it["id"] for v in items.values() for it in v}
assert all(i in ids for p in plans["plans"] for i in p), "plans.json names items that items.json lacks: rebuild the items or the plans"
plans = {"raters": plans["raters"], "plans": plans["plans"]}
html = (ROOT / "scripts/human_eval/page_template.html").read_text().replace("__ITEMS__", esc(items)).replace("__WEB__", esc(web)) \
    .replace("__PLANS__", esc(plans))
# a public host: keep the page out of search engines (the link is the access)
html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' \
       '<meta name="robots" content="noindex,nofollow"></head><body>' + html + '</body></html>'
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html)
n = {k: len(v) for k, v in items.items()}
print(f"{out}: items {n}, {plans['raters']} fixed rater slots, {out.stat().st_size / 1024:.0f} KB")
