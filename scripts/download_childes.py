"""Download CHILDES corpora from TalkBank -- NORM (evaluation) and TRAIN (SFT/discriminator) sets.

TalkBank gates every `talkbank.org/data/{Area}/{Corpus}.zip` behind a login; without a valid
session it answers HTTP 200 with a 319-byte HTML stub (so `200` never means "got the file" --
the body is checked for a zip signature before anything is written).

Two ways to authenticate, tried in this order:

  1. LOGIN (preferred, verified 2026-09-03): put TALKBANK_EMAIL / TALKBANK_PASSWORD in a
     gitignored `.env` at repo root. The script POSTs to sla2.talkbank.org/logInUser and uses the
     `talkbank=...` session cookie the server sets. The session is then bound to THIS host, which
     is why this works when a relayed browser cookie does not.
  2. RELAYED COOKIE (fallback): a browser `Cookie:` header line in `.tb_session.txt`. The
     session cookie is named `talkbank` (NOT `connect.sid`). Relayed cookies returned
     `auth:false` on 2026-09-03 even when fresh -- sessions appear to be IP-bound -- so
     treat this path as unreliable.

  python scripts/download_childes.py --list
  python scripts/download_childes.py --split train --unpack
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


DATA_BASE = "https://talkbank.org/data"
AUTH_HOST = "https://sla2.talkbank.org"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/128.0 Safari/537.36")


def _read_env(path: Path = Path(".env")) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _session_ok(cookie: str) -> bool:
    req = urllib.request.Request(f"{AUTH_HOST}/sessionHasAuth", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json", "Cookie": cookie,
                                          "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return b'"auth":true' in r.read()
    except (urllib.error.URLError, OSError):
        return False


def login(email: str, password: str) -> str | None:
    """POST credentials to logInUser; return the `talkbank=...` cookie on success."""
    import json as _json
    body = _json.dumps({"email": email, "password": password}).encode()
    req = urllib.request.Request(f"{AUTH_HOST}/logInUser", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": UA,
                                          "Origin": "https://sla.talkbank.org",
                                          "Referer": "https://sla.talkbank.org/"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = _json.loads(r.read() or b"{}")
            set_cookie = r.headers.get_all("Set-Cookie") or []
    except (urllib.error.URLError, OSError) as e:
        print(f"login: request failed: {e}", file=sys.stderr)
        return None
    if not payload.get("success"):
        print(f"login: rejected ({payload.get('respMsg')})", file=sys.stderr)
        return None
    for sc in set_cookie:
        if sc.startswith("talkbank="):
            return sc.split(";", 1)[0]
    print("login: success but no talkbank cookie in response", file=sys.stderr)
    return None


def obtain_cookie(cookie_file: Path) -> str | None:
    """Login via .env first; fall back to the relayed cookie file. Verifies either."""
    env = _read_env()
    if env.get("TALKBANK_EMAIL") and env.get("TALKBANK_PASSWORD"):
        ck = login(env["TALKBANK_EMAIL"], env["TALKBANK_PASSWORD"])
        if ck and _session_ok(ck):
            print("auth: logged in via .env credentials")
            return ck
        print("auth: .env login did not yield an authorized session", file=sys.stderr)
    if cookie_file.exists() and cookie_file.read_text().strip():
        ck = cookie_file.read_text().strip()
        if _session_ok(ck):
            print(f"auth: relayed cookie from {cookie_file} is valid")
            return ck
        print(f"auth: relayed cookie from {cookie_file} is NOT authorized (auth:false)", file=sys.stderr)
    return None


@dataclass
class CorpusSpec:
    name: str
    path: str  # path under DATA_BASE
    age_range: str
    notes: str
    split: str = "train"   # "norm" = evaluation bands (frozen v1 set) | "train" = SFT / discriminator only
    verify: str = ""       # non-empty = inspect folder names after unpack (clinical subgroup / register)


# Two disjoint corpus sets (2026-09-03). The NORM set is the frozen v1 evaluation set: every
# Mode A/B band and every replay slot comes from these 7 and nothing else. The TRAIN set is
# everything else in English CHILDES that is (a) child-PRODUCED spontaneous conversation,
# (b) typically developing, (c) reaches >= 2;0. It feeds SFT and the M0 age-discriminator only.
# Keeping the two corpus-disjoint is what makes "trained on CHILDES, evaluated on CHILDES"
# non-circular, and it doubles as the leave-corpus-out check that the bands are age bands and
# not corpus bands. See docs/data/sources.md "Train / norm corpus split".
#
# Zip names are the TalkBank folder names; a wrong guess returns a real 404 once authenticated
# and is reported, not silently written. `verify` flags corpora whose folder layout must be
# inspected after unpack before child_identity.py can exclude a clinical subgroup or a
# non-conversational register.
CORPORA: dict[str, list[CorpusSpec]] = {
    "eng": [
        # ---------------- NORM (v1 evaluation set, frozen) ----------------
        CorpusSpec("Nippold", "Eng-NA/Nippold.zip", "6-11", "Chess players (34 kids)", split="norm"),
        CorpusSpec("Gillam", "Clinical-Eng/Gillam.zip", "5-12",
                   "Narrative; mix of TD controls (520) + DLD (250)", split="norm"),
        CorpusSpec("OCSC", "Eng-NA/OCSC.zip", "4-9", "Interview tasks (303 kids)", split="norm"),
        CorpusSpec("POLER-Controls", "Eng-NA/POLER-Controls.zip", "5-12",
                   "Epilepsy-study TD controls (26 kids)", split="norm"),
        CorpusSpec("HSLLD", "Eng-NA/HSLLD.zip", "2-6",
                   "Home-School Study (covers low end of 5-12 range)", split="norm"),
        CorpusSpec("Gleason", "Eng-NA/Gleason.zip", "2-5",
                   "Parent-child interaction (covers 4-bin)", split="norm"),
        CorpusSpec("Sachs", "Eng-NA/Sachs.zip", "1-5",
                   "Longitudinal; covers 2-3 and 4 bins", split="norm"),

        # ---------------- TRAIN: Eng-NA, dense longitudinal (many tokens, few children) ----------------
        CorpusSpec("Brown", "Eng-NA/Brown.zip", "1;6-5;1", "Adam/Eve/Sarah; classic longitudinal home conversation"),
        CorpusSpec("MacWhinney", "Eng-NA/MacWhinney.zip", "0;7-8;0",
                   "Ross (to 8;0) + Mark (to 5;6), natural home; ONLY natural conversation reaching 8y"),
        CorpusSpec("Kuczaj", "Eng-NA/Kuczaj.zip", "2;4-4;1", "Abe; longitudinal naturalistic"),
        CorpusSpec("Braunwald", "Eng-NA/Braunwald.zip", "1;0-6;0", "Laura; longitudinal audio + diary"),
        CorpusSpec("Weist", "Eng-NA/Weist.zip", "2;1-5;0", "6 children; naturalistic (aspect study)"),
        CorpusSpec("Warren", "Eng-NA/Warren.zip", "1;6-6;2", "Warren-Leubecker; parent-child interaction"),
        # Bloom70 + Bloom73 are served as one Bloom corpus; Bates (Free/Snack/Story sessions at 20 and 28 months) is
        # part of the training split of the paper
        CorpusSpec("Bloom", "Eng-NA/Bloom.zip", "1;4-3;2", "Bloom 1970 + 1973 longitudinal (Peter, Allison)"),
        CorpusSpec("Bates", "Eng-NA/Bates.zip", "1;8-2;4", "Bates 20- and 28-month sessions"),
        CorpusSpec("Suppes", "Eng-NA/Suppes.zip", "1;11-3;3", "Nina; case study"),
        CorpusSpec("Valian", "Eng-NA/Valian.zip", "1;9-2;8", "21 children; home conversation"),
        CorpusSpec("Clark", "Eng-NA/Clark.zip", "2;2-3;2", "Shem; naturalistic"),
        CorpusSpec("Demetras1", "Eng-NA/Demetras1.zip", "2;0-3;11", "Demetras-Trevor; father-son"),
        CorpusSpec("Demetras2", "Eng-NA/Demetras2.zip", "2;0-2;6", "Demetras-Working; naturalistic"),
        CorpusSpec("Bohannon", "Eng-NA/Bohannon.zip", "2;8-3;0", "adult-child interaction"),
        CorpusSpec("Evans", "Eng-NA/Evans.zip", "2;1-2;9", "verbal dyad interactions"),
        CorpusSpec("VanHouten", "Eng-NA/VanHouten.zip", "2;0-3;0", "maternal-age study; home"),
        CorpusSpec("VanKleeck", "Eng-NA/VanKleeck.zip", "3;0-4;0", "two sessions per child"),
        CorpusSpec("Peters", "Eng-NA/Peters.zip", "1;7-4;1", "Peters/Wilson; father-child naturalistic"),
        CorpusSpec("Post", "Eng-NA/Post.zip", "1;7-2;8", "free play in homes"),
        CorpusSpec("Nelson", "Eng-NA/Nelson.zip", "1;9-3;0", "Emily; bedtime monologue + dialogue"),
        CorpusSpec("Higginson", "Eng-NA/Higginson.zip", "0;11-2;11", "play sessions; only the >=2;0 tail is in scope"),
        CorpusSpec("Morisset", "Eng-NA/Morisset.zip", "2;6", "welfare-family study; cross-sectional"),

        # ---------------- TRAIN: Eng-NA, cross-sectional / peer / school (many children) ----------------
        CorpusSpec("Hall", "Eng-NA/Hall.zip", "4;6-5;0",
                   "39 kids x ~300 min, home+school+transition, 4 SES/race groups; naturalistic"),
        CorpusSpec("Garvey", "Eng-NA/Garvey.zip", "2;10-5;7", "dyadic PEER dialogue at school"),
        CorpusSpec("Sawyer", "Eng-NA/Sawyer.zip", "3;6-4;11", "group conversation in daycare"),
        CorpusSpec("Gathercole", "Eng-NA/Gathercole.zip", "2;10-5;7", "lunchtime dialogue"),
        CorpusSpec("Bliss", "Eng-NA/Bliss.zip", "2;3-11;8",
                   "7 TD children (modals study); naturalistic; reaches 11y",
                   verify="folders are child names; confirm no SLI subgroup shipped in this zip"),
        CorpusSpec("Rondal-TD", "Eng-NA/Rondal-TD.zip", "3-12", "TD controls of a Down-syndrome study",
                   verify="confirm only the TD group is in this zip"),
        CorpusSpec("Nadig", "Eng-NA/Nadig.zip", "3-7", "TD controls of an autism study",
                   verify="confirm ASD group is NOT in this zip (Eng-NA holds controls only?)"),
        CorpusSpec("EllisWeismer", "Eng-NA/EllisWeismer.zip", "2;6-5;6", "late talkers + TD controls",
                   verify="EXCLUDE the late-talker subgroup via child_identity._CLINICAL_PATH_MARKERS once folder names are known"),
        CorpusSpec("Nicholas-TD", "Eng-NA/Nicholas-TD.zip", "1;0-4;0", "TD controls (hearing study)",
                   verify="confirm TD-only"),

        # ---------------- TRAIN: Eng-UK (British English -- keep OUT of norms: dialect) ----------------
        CorpusSpec("Wells", "Eng-UK/Wells.zip", "1;6-5;0", "32 Bristol children; large naturalistic study"),
        CorpusSpec("Thomas", "Eng-UK/Thomas.zip", "2;0-4;11", "dense single-child longitudinal"),
        CorpusSpec("Manchester", "Eng-UK/Manchester.zip", "1;8-3;0", "12 children, weekly for a year"),
        CorpusSpec("MPI-EVA-Manchester", "Eng-UK/MPI-EVA-Manchester.zip", "1;8-3;2", "dense sampling"),
        CorpusSpec("Belfast", "Eng-UK/Belfast.zip", "2;4-4;5", "input study; naturalistic"),
        CorpusSpec("Lara", "Eng-UK/Lara.zip", "1;9-3;3", "longitudinal case study"),
        CorpusSpec("Howe", "Eng-UK/Howe.zip", "1;6-2;1", "mother-child free play; only >=2;0 tail in scope"),
        CorpusSpec("Fletcher", "Eng-UK/Fletcher.zip", "3;5;7", "normative INTERVIEWS at 3/5/7 (same register as OCSC)"),
        CorpusSpec("Tommerdahl", "Eng-UK/Tommerdahl.zip", "2;6-3;6", "play (verb tense study)"),
        CorpusSpec("Forrester", "Eng-UK/Forrester.zip", "1;0-3;2", "video, conversation analysis; >=2;0 tail"),
        CorpusSpec("Sekali", "Eng-UK/Sekali.zip", "1-4", "sibling video study"),
        CorpusSpec("Gathburn", "Eng-UK/Gathburn.zip", "3;0-6;4", "Gathercole/Burns structured play",
                   verify="zip name guess; structured play -- keep only if child talk is spontaneous"),
    ],
    # CHILDES has no Korean corpora in [60, 156) months; AI Hub children's sets are READ speech
    # (excluded by scope). No Korean training corpus exists -- see docs/data/sources.md.
    "kor": [],
}

# Surveyed and EXCLUDED (2026-09-03), with the reason, so nobody re-adds them by accident.
EXCLUDED: dict[str, str] = {
    # clinical / atypical population (whole corpus)
    "Conti-Ramsden 1/4": "SLI children (+ siblings mixed in); atypical",
    "QuigleyMcNally": "ASD study",
    "Feldman-Narrative/Parent-Child/Twins": "focal brain lesion",
    # read speech / literacy register (consistent with dropping HSLLD book-reading activities)
    "Snow": "joint book reading",
    "McMillan": "book reading video",
    "StoopsMontag": "book reading",
    "KellyQuigley": "father-child book reading",
    # narrative / elicited monologue (not conversation)
    "Nicolopoulou": "storytelling",
    "Gelman": "story / picture elicitation",
    "New England": "lab elicitation sessions",
    "Early Headstart": "video elicited tasks",
    "kidLUCID": "descriptions under noise, 9-14",
    "Tardif": "cross-sectional play/book, 1;6-1;9",
    "CAPIL": "inhalation development",
    # infants (max age < 2;0 = below the youngest bin)
    "Brent, Rollins, Rowe, Soderstrom, NewmanRatner, Edinburgh, Nuffield, Feldman (Andrea), BernsteinRatner": "max age < 2;0",
    "Haggerty, McCune, Champaign, Lego": "single session / in progress / <=3 with tiny size",
    # phonology banks (phonetic transcription, not orthographic dialogue)
    "ComptonPater, Davis, Goad, Inkelas, Menn, Paidologos, Providence, Stanford, Cruttenden, Smith": "PhonBank",
    # L2 / bilingual speakers
    "Mizo-English, Odia-English": "bilingual L2 speakers, out of scope",
    "Sprott": "in progress",
}


def fetch(url: str, cookie: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Cookie": cookie,
            "User-Agent": "Mozilla/5.0",
            "Accept": "*/*",
            "Referer": "https://sla.talkbank.org/",
            "User-Agent": UA,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def is_zip(data: bytes) -> bool:
    return data.startswith(b"PK\x03\x04") or data.startswith(b"PK\x05\x06")


def download_one(spec: CorpusSpec, lang: str, cookie: str, raw_dir: Path,
                 unpack: bool) -> bool:
    url = f"{DATA_BASE}/{spec.path}"
    target_zip = raw_dir / lang / f"{spec.name}.zip"
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    if target_zip.exists() and target_zip.stat().st_size > 1024:
        print(f"  [{spec.name}] already present ({target_zip.stat().st_size:,} bytes), skip download")
    else:
        try:
            data = fetch(url, cookie)
        except urllib.error.HTTPError as e:
            print(f"  [{spec.name}] HTTP {e.code} {e.reason} -> {url}")
            return False
        except Exception as e:
            print(f"  [{spec.name}] {type(e).__name__}: {e}")
            return False

        if not is_zip(data):
            print(f"  [{spec.name}] got {len(data)} bytes of non-zip "
                  f"(cookie likely expired or invalid). First 80 chars:\n    "
                  f"{data[:80]!r}")
            return False

        target_zip.write_bytes(data)
        print(f"  [{spec.name}] downloaded {len(data):,} bytes -> {target_zip}")

    if unpack:
        unpack_dir = raw_dir / lang / spec.name
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target_zip) as zf:
            zf.extractall(unpack_dir)
        n_cha = sum(1 for _ in unpack_dir.rglob("*.cha"))
        print(f"  [{spec.name}] unpacked -> {unpack_dir} ({n_cha} .cha files)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cookie-file", default=".tb_session.txt",
                    help="File containing a Cookie: header value (one line).")
    ap.add_argument("--raw-dir", default="data/raw",
                    help="Output root (per-language subdirs created beneath).")
    ap.add_argument("--languages", nargs="+", default=["eng"],
                    help="Languages to download.")
    ap.add_argument("--corpus", nargs="*",
                    help="Restrict to specific corpus names (default: all).")
    ap.add_argument("--split", choices=["norm", "train", "all"], default="all",
                    help="Download only the NORM (evaluation) or TRAIN corpora.")
    ap.add_argument("--unpack", action="store_true",
                    help="Unzip after download.")
    ap.add_argument("--list", action="store_true",
                    help="List available corpora and exit.")
    args = ap.parse_args()

    if args.list:
        for lang, specs in CORPORA.items():
            print(f"[{lang}]")
            for split in ("norm", "train"):
                sub = [x for x in specs if x.split == split]
                if not sub:
                    continue
                print(f"  -- {split.upper()} ({len(sub)}) --")
                for x in sub:
                    flag = "  [verify]" if x.verify else ""
                    print(f"  {x.name:20s}  ages {x.age_range:9s}  {x.notes}{flag}")
            if not specs:
                print("  (none configured)")
        print(f"\n[excluded: {len(EXCLUDED)} groups]")
        for k, v in EXCLUDED.items():
            print(f"  {k:60s} {v}")
        return 0

    cookie = obtain_cookie(Path(args.cookie_file))
    if not cookie:
        print("ERROR: no authorized TalkBank session. Put TALKBANK_EMAIL/TALKBANK_PASSWORD in .env "
              "(preferred) or a valid Cookie line in .tb_session.txt. See module docstring.",
              file=sys.stderr)
        return 1

    raw_dir = Path(args.raw_dir)
    ok = 0
    fail = 0
    for lang in args.languages:
        specs = CORPORA.get(lang, [])
        if args.split != "all":
            specs = [x for x in specs if x.split == args.split]
        if not specs:
            print(f"[{lang}] no corpora configured, skipping")
            continue
        if args.corpus:
            specs = [s for s in specs if s.name in args.corpus]
        print(f"[{lang}] {len(specs)} corpora")
        for s in specs:
            if download_one(s, lang, cookie, raw_dir, args.unpack):
                ok += 1
            else:
                fail += 1
    print(f"\nDone. {ok} succeeded, {fail} failed.")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
