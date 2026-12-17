"""Download the paper's 38 CHILDES corpora from TalkBank (and unpack them with --unpack).

TalkBank serves every `talkbank.org/data/{Area}/{Corpus}.zip` only to a logged-in session; without
one it answers HTTP 200 with a short HTML page, so the body is checked for a zip signature before
anything is written. Authentication, tried in this order:

  1. LOGIN: TALKBANK_EMAIL / TALKBANK_PASSWORD in a `.env` at the repo root. The script logs in at
     sla2.talkbank.org and uses the `talkbank=...` session cookie the server sets.
  2. COOKIE: the `Cookie:` header of a logged-in browser session in `.tb_session.txt` (sessions
     appear to be bound to the IP address, so this often fails).

Each corpus goes where the paper had it: Gleason, HSLLD, OCSC and Sachs in data/raw/eng/, the other
34 in data/raw/train/eng/. The SFT sample depends on this placement (build_sft_corpus.py walks
data/raw/train before data/raw), and scripts/check_raw.py checks it.

  python scripts/download_childes.py --unpack
  python scripts/download_childes.py --unpack --corpus Brown Wells     # only these
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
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


# (corpus, zip path under DATA_BASE): the 8 test and 30 training corpora of the paper.
CORPORA = [
    ("Bates", "Eng-NA/Bates.zip"),
    ("Belfast", "Eng-UK/Belfast.zip"),
    ("Bliss", "Eng-NA/Bliss.zip"),
    ("Bloom", "Eng-NA/Bloom.zip"),
    ("Bohannon", "Eng-NA/Bohannon.zip"),
    ("Braunwald", "Eng-NA/Braunwald.zip"),
    ("Brown", "Eng-NA/Brown.zip"),
    ("Clark", "Eng-NA/Clark.zip"),
    ("Demetras1", "Eng-NA/Demetras1.zip"),
    ("Demetras2", "Eng-NA/Demetras2.zip"),
    ("Evans", "Eng-NA/Evans.zip"),
    ("Fletcher", "Eng-UK/Fletcher.zip"),
    ("Forrester", "Eng-UK/Forrester.zip"),
    ("Garvey", "Eng-NA/Garvey.zip"),
    ("Gleason", "Eng-NA/Gleason.zip"),
    ("Higginson", "Eng-NA/Higginson.zip"),
    ("Howe", "Eng-UK/Howe.zip"),
    ("HSLLD", "Eng-NA/HSLLD.zip"),
    ("Kuczaj", "Eng-NA/Kuczaj.zip"),
    ("Lara", "Eng-UK/Lara.zip"),
    ("MacWhinney", "Eng-NA/MacWhinney.zip"),
    ("Manchester", "Eng-UK/Manchester.zip"),
    ("Morisset", "Eng-NA/Morisset.zip"),
    ("MPI-EVA-Manchester", "Eng-UK/MPI-EVA-Manchester.zip"),
    ("Nelson", "Eng-NA/Nelson.zip"),
    ("OCSC", "Eng-NA/OCSC.zip"),
    ("Peters", "Eng-NA/Peters.zip"),
    ("Post", "Eng-NA/Post.zip"),
    ("Sachs", "Eng-NA/Sachs.zip"),
    ("Suppes", "Eng-NA/Suppes.zip"),
    ("Thomas", "Eng-UK/Thomas.zip"),
    ("Tommerdahl", "Eng-UK/Tommerdahl.zip"),
    ("Valian", "Eng-NA/Valian.zip"),
    ("VanHouten", "Eng-NA/VanHouten.zip"),
    ("VanKleeck", "Eng-NA/VanKleeck.zip"),
    ("Warren", "Eng-NA/Warren.zip"),
    ("Weist", "Eng-NA/Weist.zip"),
    ("Wells", "Eng-UK/Wells.zip"),
]
# corpora that sat in data/raw/eng/ in the paper's runs; every other one sat in data/raw/train/eng/
IN_RAW_ENG = {"Gleason", "HSLLD", "OCSC", "Sachs"}


def corpus_root(raw_dir: Path, name: str) -> Path:
    """The folder a corpus goes into: <raw-dir>/eng or <raw-dir>/train/eng, as in the paper."""
    return raw_dir / "eng" if name in IN_RAW_ENG else raw_dir / "train" / "eng"


def fetch(url: str, cookie: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Cookie": cookie,
            "Accept": "*/*",
            "Referer": "https://sla.talkbank.org/",
            "User-Agent": UA,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def is_zip(data: bytes) -> bool:
    return data.startswith(b"PK\x03\x04") or data.startswith(b"PK\x05\x06")


def download_one(name: str, zip_path: str, cookie: str, raw_dir: Path, unpack: bool) -> bool:
    url = f"{DATA_BASE}/{zip_path}"
    root = corpus_root(raw_dir, name)
    target_zip = root / f"{name}.zip"
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    if target_zip.exists() and target_zip.stat().st_size > 1024:
        print(f"  [{name}] already present ({target_zip.stat().st_size:,} bytes), skip download")
    else:
        try:
            data = fetch(url, cookie)
        except urllib.error.HTTPError as e:
            print(f"  [{name}] HTTP {e.code} {e.reason} -> {url}")
            return False
        except Exception as e:
            print(f"  [{name}] {type(e).__name__}: {e}")
            return False

        if not is_zip(data):
            print(f"  [{name}] got {len(data)} bytes of non-zip "
                  f"(cookie likely expired or invalid). First 80 chars:\n    "
                  f"{data[:80]!r}")
            return False

        target_zip.write_bytes(data)
        print(f"  [{name}] downloaded {len(data):,} bytes -> {target_zip}")

    if unpack:
        unpack_dir = root / name
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target_zip) as zf:
            zf.extractall(unpack_dir)
        n_cha = sum(1 for _ in unpack_dir.rglob("*.cha"))
        print(f"  [{name}] unpacked -> {unpack_dir} ({n_cha} .cha files)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cookie-file", default=".tb_session.txt",
                    help="file containing a browser Cookie: header value (one line), the fallback to .env")
    ap.add_argument("--raw-dir", default="data/raw",
                    help="output root; corpora go to <raw-dir>/eng/ or <raw-dir>/train/eng/")
    ap.add_argument("--corpus", nargs="*", help="only these corpora (default: all 38)")
    ap.add_argument("--unpack", action="store_true", help="unzip after download")
    args = ap.parse_args()

    specs = CORPORA
    if args.corpus:
        unknown = set(args.corpus) - {n for n, _ in CORPORA}
        if unknown:
            ap.error(f"not one of the paper's corpora: {sorted(unknown)}")
        specs = [(n, z) for n, z in CORPORA if n in args.corpus]

    cookie = obtain_cookie(Path(args.cookie_file))
    if not cookie:
        print("ERROR: no authorized TalkBank session. Put TALKBANK_EMAIL/TALKBANK_PASSWORD in .env "
              "(preferred) or a valid Cookie line in .tb_session.txt. See module docstring.",
              file=sys.stderr)
        return 1

    raw_dir = Path(args.raw_dir)
    ok = fail = 0
    print(f"{len(specs)} corpora")
    for name, zip_path in specs:
        if download_one(name, zip_path, cookie, raw_dir, args.unpack):
            ok += 1
        else:
            fail += 1
    print(f"\nDone. {ok} succeeded, {fail} failed.")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
