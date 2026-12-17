#!/usr/bin/env python3
"""What ACTIVITY was being recorded -- the register tag, read out of the transcript itself.

Why this exists
---------------
A child's turn is shaped by two things we can condition on: how old they are, and what is
going on around them. The pipeline has always modelled the first ("you are a 5-year-old")
and never the second, and the second is large: the same HSLLD children average MLU 3.72 at
the dinner table and 2.98 doing the magnet task (docs/data/mlu.md 7), and desire-marker rate
runs 8.13% at a meal against 0.67% in a task. Because TRAIN and TEST differ in activity mix
much more than in age (school-age TRAIN is 90%+ OCSC task battery / interview; TEST 7-8 is
91% HSLLD mealtime), an SFT model conditioned on age ALONE has to average the two registers
together and can only land between them.

So: tag every slot with its activity, put a one-line description of that activity in the
system prompt, and the model learns "meal-time 7-year-old" and "interview 7-year-old" as
separate conditions instead of one blurred average. At evaluation the TEST slot's own tag is
used, so the model is asked for the register the gold turn actually came from. This is the
same move the project already makes for age ("age is a parameter"), applied to register.

Where the tag comes from -- four sources, most specific first, provenance always recorded
-------------------------------------------------------------------------------------------
  1. `path_code`  HSLLD's directory code (HV{n}/MT/, /ET/, ...). AUTHORITATIVE for HSLLD:
                  the free-text header spells the magnet activity four different ways, so a
                  keyword match on the header misses most of it (docs/data/naturalness_audit.md).
  2. `gem`        `@G:` markers, which delimit labelled segments IN THE BODY. All 303 OCSC
                  files carry them and name their own task battery (`Wug`, `Alphabet`,
                  `Reading`, `DescriptivePictures`, `HowTo`, `EndTasks`).
  3. `situation`  `@Situation:` / `@Activities:`, which also change mid-file (Fletcher
                  alternates `free conv` with `sent comp` and `pictures/ constrained`).
  4. `types`      the register token of the file-level `@Types:` line (`toyplay`, `meal`,
                  `everyday`, `book`, `interview`, `reading`, `narrative`). FILE-LEVEL and
                  a self-declaration, so it is the last resort: for example,
                  `Bates/Story28` declares `toyplay` and is elicited narrative, and that
                  OCSC declares `interview` while 96.8% of it is a task battery. Sources
                  1-3 beat it wherever they exist, which is exactly those two cases.
  otherwise       `unknown` -> NO activity line is added to the prompt (the pre-2026-09-10
                  behaviour), rather than a guessed one.

The tag is never inferred from corpus identity. A corpus-name lookup table would encode
"OCSC = interview" as a fact about the corpus when it is a fact about 1,137 of its 86,517
utterances; every tag here is something the transcript says about itself, and
`activity_source` says which line it was read from.

Mid-file attribution. `read_regions` returns one (gem, situation) pair per `*SPK:` line in
file order, and `utterance_activities` aligns that to the pylangacq utterance stream
positionally: pylangacq emits one entry per body line, including header lines (as entries
with no participant), so dropping those leaves a 1:1 correspondence. The alignment is
CHECKED (participant codes must match line for line) and the function returns None if it
does not hold, in which case the caller falls back to the file-level tag.

  python scripts/activity_tag.py --census                 # corpus x tag over the raw CHAT
  python scripts/activity_tag.py --census --side train    # only the TRAIN-split corpora
  python scripts/activity_tag.py --annotate data/train_sft/sft/eng/7-8.jsonl   # add tags in place
  python scripts/activity_tag.py --self-test
"""
from __future__ import annotations

import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# the tag vocabulary
# --------------------------------------------------------------------------- #
# Ordered roughly conversation-like -> task-like. `mealtime` is kept apart from
# `family_talk` on purpose: it is the register the production BANDS are scoped to
# (child_identity.is_band_register keeps HSLLD MT only) and the one TEST 7-8 is 91% made of,
# so it has to be nameable at prompt time.
ACTIVITIES = (
    "mealtime",       # eating and talking
    "family_talk",    # everyday household talk, not at a meal
    "play",           # shared physical scene: toys, pretend, games
    "book",           # looking at / being read a picture book
    "interview",      # a grown-up asks about the child's own life; no shared object
    "classroom",      # whole-class lesson: an adult leads, children answer and explain to the room
    "explain_task",   # explain or recount something the listener cannot see
    "picture_task",   # describe pictures the adult presents
    "language_test",  # a test with a right answer (wug, alphabet, definitions, imitation)
    "read_aloud",     # reading printed text out loud
    "media",          # talking about TV / radio
    "solo",           # playing alone, talking to oneself
    "unknown",        # nothing in the transcript says -> no prompt line
)

# Which activities count as SPONTANEOUS CONVERSATION for evaluation.
#
# The other tags are sessions with a task in them: the adult presents pictures, runs a
# language test, asks for an explanation of something the listener cannot see, has the child
# read print aloud, or interviews them. Those turns are still real child speech and the paired
# replay comparison stays valid inside them (the gold turn is its own register control), but
# they are not the register this project is about, so the scorers drop them by default
# (2026-09-13, on request) and `--keep-task-slots` puts them back.
#
# Cost, measured on the v2 TEST replay seeds: 2-3 loses 56 of 500, 4 loses 10, 5-6 loses 120,
# 7-8 loses 31, and 9-10 loses 153 of 267 -- more than half of the oldest bin, which is already
# the thinnest. Effect on the numbers, same arms re-scored: every arm moves by <=0.13 tokens
# except the untrained 9B (-1.24), and no arm ordering changes.
#
# `unknown` is KEPT: nothing in the transcript declares a task, and an unknown tag also means the
# prompt carried no activity line at all.
CONVERSATIONAL_ACTIVITIES = frozenset({"mealtime", "family_talk", "play", "classroom", "unknown"})


def is_conversational_activity(tag: str | None) -> bool:
    """True when a slot's activity is spontaneous conversation (see CONVERSATIONAL_ACTIVITIES)."""
    return (tag or "unknown") in CONVERSATIONAL_ACTIVITIES


# One short line, second person, in the child's own frame. Deliberately describes the
# SITUATION only -- never how to talk, how long to answer, or how well to do: that would
# smuggle a target into the conditioning and the model would learn our stereotype of a
# register instead of the register in the data.
ACTIVITY_INSTRUCTIONS: dict[str, dict[str, str]] = {
    "eng": {
        "mealtime": "Right now you are at the table eating with your family, talking while you eat.",
        "family_talk": "Right now you are at home with your family, talking about everyday things.",
        "play": "Right now you are playing with toys with the other person -- you can both see them.",
        "book": "Right now you are looking at a picture book together with a grown-up.",
        "interview": "Right now a grown-up you don't know well is asking you questions about yourself.",
        "classroom": "Right now you are in class at school and the teacher is asking the whole class about the work you are doing.",
        "explain_task": "Right now a grown-up has asked you to explain something or tell what happened; they cannot see it, so it has to be in words.",
        "picture_task": "Right now a grown-up is showing you pictures and asking what is in them.",
        "language_test": "Right now a grown-up is giving you a school-type test and is waiting for the answer.",
        "read_aloud": "Right now you are reading out loud from a page a grown-up gave you.",
        "media": "Right now the TV is on and you are talking about what is on it.",
        "solo": "Right now you are playing by yourself and talking out loud.",
        "unknown": "",
    },
    "kor": {
        "mealtime": "지금 너는 식탁에서 가족이랑 밥을 먹으면서 이야기하고 있어.",
        "family_talk": "지금 너는 집에서 가족이랑 평소 이야기를 하고 있어.",
        "play": "지금 너는 상대방이랑 장난감을 가지고 놀고 있어 -- 둘 다 그걸 보고 있어.",
        "book": "지금 너는 어른이랑 같이 그림책을 보고 있어.",
        "interview": "지금 잘 모르는 어른이 너한테 네 이야기를 물어보고 있어.",
        "classroom": "지금 너는 학교 교실에 있고, 선생님이 반 전체한테 지금 하는 공부에 대해 물어보고 있어.",
        "explain_task": "지금 어른이 뭔가를 설명하거나 있었던 일을 말해 보라고 했어. 어른은 그걸 볼 수 없어서 말로만 해야 해.",
        "picture_task": "지금 어른이 그림을 보여주면서 뭐가 있는지 물어보고 있어.",
        "language_test": "지금 어른이 학교 시험 같은 걸 내고 답을 기다리고 있어.",
        "read_aloud": "지금 너는 어른이 준 종이에 적힌 글을 소리내어 읽고 있어.",
        "media": "지금 텔레비전이 켜져 있고 너는 거기 나오는 걸 이야기하고 있어.",
        "solo": "지금 너는 혼자 놀면서 혼잣말을 하고 있어.",
        "unknown": "",
    },
}


def activity_instruction(activity: str | None, lang: str = "eng") -> str:
    """The one prompt line for a tag; "" for unknown/unrecognised (caller adds nothing)."""
    if not activity:
        return ""
    return ACTIVITY_INSTRUCTIONS.get(lang, ACTIVITY_INSTRUCTIONS["eng"]).get(activity, "")


# --------------------------------------------------------------------------- #
# source 1: HSLLD path code (authoritative for HSLLD)
# --------------------------------------------------------------------------- #
# HSLLD is longitudinal and each home visit records a fixed set of activities, one per
# directory: MT mealtime, TP toy play, BR book reading, ER elicited report, ET explanatory
# task (magnets), MD mother-child definitions, RE reading, LW letter/word identification.
HSLLD_CODES = {"MT": "mealtime", "TP": "play", "BR": "book", "ER": "explain_task",
               "ET": "explain_task", "MD": "language_test", "RE": "book",
               "LW": "language_test"}

# --------------------------------------------------------------------------- #
# source 2: OCSC (and other) @G gem labels
# --------------------------------------------------------------------------- #
GEM_ACTIVITIES = {
    "Alphabet": "language_test", "Numbers": "language_test", "Wug": "language_test",
    "Reading": "read_aloud",
    "DescriptivePictures": "picture_task", "ExpPictures": "picture_task",
    "DescriptiveTasks": "picture_task",
    "HowTo": "explain_task",
    "EndTasks": "interview",       # the post-battery chat, the only OCSC talk that is talk
    "Mother_Freeplay": "play",
}

# --------------------------------------------------------------------------- #
# source 3: @Situation / @Activities free text
# --------------------------------------------------------------------------- #
# Ordered: the first match wins, so task descriptions are tested before the generic
# `play` / `talk` words they often contain ("Prohibition Task" also contains no play word,
# but "Structured Play" and "playing the preposition game" do).
SITUATION_RULES = [
    ("language_test", r"sent\s*comp|sentence completion|\baks\b|\bakf\b|\bques\b|wug|"
                      r"standardi[sz]ed|\bnaming\b|prohibition|teaching|structured play|"
                      r"repeat|imitat|definition|preposition game"),
    ("explain_task", r"explanatory task|elicited report|magnet|how\s?to|"
                     r"tell(ing)? (me )?(a )?story|narrat"),
    # (?<!un) matters: Fletcher writes both `pictures/ constrained` and
    # `pictures/ unconstrained`, and a bare `constrained` match captures the second too.
    ("picture_task", r"(?<!un)constrained|pict sequ|sequential pictur|picture sequ|"
                     r"descriptive pictures|looking at (some )?pictures of"),
    ("read_aloud", r"read(ing)? aloud|reading passage|read(s|ing)? (the )?text"),
    ("book", r"book|catalogue|magazine|advent calend|reads? (a )?story"),
    ("media", r"watching tv|\btv on\b|tv in background|radio on|cartoon|"
              r"blue peter|jackanory|play school|telling story on tv"),
    ("solo", r"\balone\b|by him ?self|by her ?self|plays alone|potters about|"
             r"on (his|her) own|murmuring|singing to himself|singing to herself"),
    ("mealtime", r"meal|breakfast|lunch|dinner|supper|snack|eating|"
                 r"at the table|feeding|having (a )?bite"),
    ("play", r"\bplay|game|puppet|\btoys?\b|duplo|blocks|play_?doh"),
    ("classroom", r"whole[- ]class|classroom|\blesson\b|\bmath(ematics)? (class|discussion)\b"),
    ("family_talk", r"family discussion|chat|free conv|conversation|talking|talk\b|"
                    r"bed ?time|bath ?time|morning|evening|in the car|riding in|"
                    r"kitchen|at home|learning at home"),
]
SITUATION_RULES = [(tag, re.compile(pat)) for tag, pat in SITUATION_RULES]

# --------------------------------------------------------------------------- #
# source 4: the @Types register token (file-level self-declaration; last resort)
# --------------------------------------------------------------------------- #
TYPES_ACTIVITIES = {"toyplay": "play", "meal": "mealtime", "everyday": "family_talk",
                    "book": "book", "interview": "interview", "reading": "read_aloud",
                    "narrative": "explain_task", "classroom": "classroom"}
# `group` (Garvey, Sawyer, Gathercole) says how MANY people, not what they are doing --
# deliberately unmapped.


# --------------------------------------------------------------------------- #
# reading a transcript
# --------------------------------------------------------------------------- #
_SPK = re.compile(r"\*([A-Za-z0-9]{2,4}):\s*(.*)$")


def read_regions(path: Path) -> list[tuple]:
    """(gem, (header_kind, value) | None, speaker, text) per `*SPK:` line, in file order.

    Header state carries forward: a `*SPK:` line is attributed to the most recent `@G:` /
    `@Situation:` above it, which is what makes mid-file activity changes readable."""
    gem = None
    sit = None
    out = []
    lines: list[str] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln[:1] == "\t" and lines:      # CHAT wraps continuations with a leading tab
            lines[-1] += " " + ln.strip()
        else:
            lines.append(ln)
    for ln in lines:
        if ln.startswith("@G:"):
            gem = ln.split(":", 1)[1].strip().rstrip(".=").strip() or None
        elif ln.startswith("@Situation:") or ln.startswith("@Activities:"):
            sit = (ln.split(":", 1)[0][1:], ln.split(":", 1)[1].strip())
        elif ln[:1] == "*":
            m = _SPK.match(ln)
            if m:
                out.append((gem, sit, m.group(1), m.group(2)))
    return out


def norm(s: str) -> str:
    """Normalize a CHAT line toward what the extractor's tokenizer produced."""
    s = re.sub(r"\d+_\d+", "", s)                                  # media timestamps
    s = re.sub(r"<([^>]*)>\s*\[(?://|/)\]", "", s)                 # retraced material
    s = re.sub(r"(\S+)\s*\[(?://|/)\]", "", s)
    s = re.sub(r"(\S+)\s*\[x\s*(\d+)\]",
               lambda m: (" " + m.group(1)) * int(m.group(2)), s)   # `off [x 5]`
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"&[-~+]?[\w:]+", "", s)
    s = re.sub(r"\(([^)]*)\)", r"\1", s)                           # (be)cause -> because
    s = re.sub(r"[@][a-z:]+", "", s)
    s = re.sub(r"[^\w'+ ]", " ", s).replace("+", " ")
    return " ".join(s.lower().split())


def types_register(path: Path) -> str | None:
    """The register token of `@Types:` (`long, meal, TD` -> `meal`), or None."""
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("@Types:"):
            for tok in ln.split(":", 1)[1].split(","):
                t = tok.strip().lower()
                if t in TYPES_ACTIVITIES:
                    return t
            return None
        if ln[:1] == "*":
            break
    return None


def classify_activity(corpus: str, file_path: str, gem: str | None, situation: str | None,
                      types_reg: str | None = None) -> tuple[str, str]:
    """-> (activity, source). Sources, most specific first: path_code | gem | situation | types."""
    if corpus == "HSLLD":
        m = re.search(r"/HSLLD/HV\d+/([A-Za-z]+)/", file_path.replace("\\", "/"))
        if m and m.group(1).upper() in HSLLD_CODES:
            return HSLLD_CODES[m.group(1).upper()], "path_code"
    g = (gem or "").strip().rstrip(".").strip()
    if g in GEM_ACTIVITIES:
        return GEM_ACTIVITIES[g], "gem"
    s = (situation or "").lower()
    if s:
        for tag, pat in SITUATION_RULES:
            if pat.search(s):
                return tag, "situation"
    if types_reg and types_reg in TYPES_ACTIVITIES:
        return TYPES_ACTIVITIES[types_reg], "types"
    return "unknown", "unknown"


def utterance_activities(path: Path, corpus: str, utterances: list) -> list[tuple[str, str]] | None:
    """One (activity, source) per entry of the pylangacq utterance stream, or None if the
    stream and the raw `*SPK:` lines do not correspond 1:1.

    pylangacq emits one entry per body line -- header lines appear as entries with no
    participant -- so the participant-bearing entries line up with the `*SPK:` lines. The
    correspondence is verified speaker code by speaker code before it is trusted; where it
    fails (a handful of files) the caller falls back to the file-level tag."""
    regions = read_regions(path)
    spoken = [i for i, u in enumerate(utterances) if u.participant]
    if len(spoken) != len(regions):
        return None
    for i, (g, s, spk, _t) in zip(spoken, regions):
        if utterances[i].participant != spk:
            return None
    treg = types_register(path)
    out: list[tuple[str, str]] = [("unknown", "unknown")] * len(utterances)
    for i, (g, s, _spk, _t) in zip(spoken, regions):
        out[i] = classify_activity(corpus, str(path), g, s[1] if s else None, treg)
    return out


def file_activity(path: Path, corpus: str) -> tuple[str, str]:
    """The single file-level tag: the activity of the most `*SPK:` lines in the file
    (files whose activity changes mid-file are handled by `utterance_activities`; this is
    the fallback when the stream cannot be aligned, and what `--census` counts)."""
    import collections
    treg = types_register(path)
    c: collections.Counter = collections.Counter()
    for g, s, _spk, _t in read_regions(path):
        c[classify_activity(corpus, str(path), g, s[1] if s else None, treg)] += 1
    if not c:
        return classify_activity(corpus, str(path), None, None, treg)
    return c.most_common(1)[0][0]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def census(raw_dirs: list[str], lang: str, corpora: list[str] | None) -> None:
    import collections
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chat_io import corpus_for
    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    src: collections.Counter = collections.Counter()
    for rd in raw_dirs:
        lr = Path(rd) / lang
        if not lr.is_dir():
            print(f"[warn] no such raw root: {lr}")
            continue
        for p in sorted(lr.rglob("*.cha")):
            corpus = corpus_for(p, lr)
            if corpora and corpus not in corpora:
                continue
            tag, source = file_activity(p, corpus)
            per[corpus][tag] += 1
            src[source] += 1
    tot: collections.Counter = collections.Counter()
    for c in per.values():
        tot.update(c)
    used = [a for a in ACTIVITIES if tot[a]]
    print(f"{'corpus':22s}" + "".join(f"{a[:11]:>13s}" for a in used))
    for corpus, c in sorted(per.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"{corpus:22s}" + "".join(f"{c[a] or '':>13}" for a in used))
    print(f"{'TOTAL (files)':22s}" + "".join(f"{tot[a]:>13}" for a in used))
    print("\ntag source: " + "  ".join(f"{k}={v:,}" for k, v in src.most_common()))


def annotate(paths: list[str], lang: str = "eng") -> None:
    """Add `activity` / `activity_source` to slots that ALREADY exist, by re-reading each
    slot's own source transcript and looking its turn up by the index in `slot_id`.

    Used instead of rebuilding so a frozen artifact keeps exactly the slots it had: the
    Exp 7 eval seeds and the current SFT corpus were sampled with a seeded RNG, and a
    rebuild would be a second chance for the sample to move. The turn index comes from
    `slot_id` ("<stem>:<target>:<i>"), and the turns are recomputed with the same
    `file_turns` the builders use, so the lookup is exact rather than a re-match on text.
    """
    import collections
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harvest_replay import file_turns

    cache: dict[tuple[str, str], list | None] = {}

    def turns_for(file_path: str, corpus: str, target: str):
        key = (file_path, target)
        if key not in cache:
            ft = file_turns(Path(file_path), Path("."), target, corpus=corpus)
            cache[key] = ft[0] if ft else None
        return cache[key]

    def tag_slot(s: dict) -> None:
        target = s.get("target_speaker", "CHI")
        turns = turns_for(s["file"], s["corpus"], target)
        i = int(s["slot_id"].rsplit(":", 1)[1])
        t = turns[i] if turns and i < len(turns) else None
        if t is None or t["role"] != "child" or t["text"] != s["gold"]:
            # the transcript moved under us (or the file is gone) -- fall back to the
            # file-level tag rather than trusting a shifted index
            tag = (file_activity(Path(s["file"]), s["corpus"]) if Path(s["file"]).exists()
                   else ("unknown", "unknown"))
            s["activity"], s["activity_source"] = tag
            s["activity_realigned"] = True
            return
        s["activity"] = t.get("activity", "unknown")
        s["activity_source"] = t.get("activity_source", "unknown")
        if t.get("activity_mixed"):
            s["activity_mixed"] = t["activity_mixed"]

    for path in paths:
        p = Path(path)
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            slots = [s for lang_d in data.values() for v in lang_d.values() for s in v]
            for s in slots:
                tag_slot(s)
            p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            slots = [json.loads(l) for l in p.open(encoding="utf-8")]
            for s in slots:
                tag_slot(s)
            with p.open("w", encoding="utf-8") as fh:
                for s in slots:
                    fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        c = collections.Counter(s["activity"] for s in slots)
        miss = sum(1 for s in slots if s.get("activity_realigned"))
        print(f"{p}: {len(slots):>6} slots  " + " ".join(f"{k}={v}" for k, v in c.most_common())
              + (f"   [{miss} fell back to the file tag]" if miss else ""))


def self_test() -> None:
    import tempfile
    cha = ("@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child, INV Investigator\n"
           "@ID:\teng|X|CHI|4;00.00|female|||Target_Child||\n"
           "@Types:\tlong, everyday, TD\n"
           "@Situation:\tfree conv\n"
           "*INV:\twhat did you do ?\n*CHI:\twe went to the park .\n"
           "@Situation:\tpictures/ constrained\n"
           "*INV:\ttell me a story .\n*CHI:\ta boy and a boat .\n"
           "@G:\tWug\n*INV:\tthis is a brib .\n*CHI:\ttwo bribs .\n@End\n")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.cha"
        p.write_text(cha, encoding="utf-8")
        raw = read_regions(p)
        assert types_register(p) == "everyday"
        got = [classify_activity("X", str(p), g, s[1] if s else None, "everyday")
               for g, s, spk, _ in raw if spk == "CHI"]
    assert got == [("family_talk", "situation"), ("picture_task", "situation"),
                   ("language_test", "gem")], got
    print("mid-file region -> tag        OK (situation changes, then a gem overrides it)")

    # the `unconstrained` trap and the generic-word ordering
    cases = [("pictures/ constrained", "picture_task"), ("pictures/ unconstrained", "unknown"),
             ("Structured Play", "language_test"), ("Free Play", "play"),
             ("playing with toys", "play"), ("Prohibition Task", "language_test"),
             ("M-C book-reading", "book"), ("Mother-child snack in lab", "mealtime"),
             ("Family discussion", "family_talk"), ("watching tv", "media"),
             ("whole-class mathematics discussion", "classroom"),
             ("Recording 6", "unknown")]
    for sit, want in cases:
        got_tag, got_src = classify_activity("X", "f.cha", None, sit, None)
        assert got_tag == want, f"{sit!r}: {got_tag} != {want}"
    print("situation rules               OK (12 cases incl. the unconstrained trap)")

    # HSLLD: all four spellings of the magnet activity land on the path code, and the path
    # code beats a contradicting header
    for spelling in ("Magnet Activity", "Magnets", "Magnet activity",
                     "Explanatory task (magnets)", "Mealtime"):
        got_tag, got_src = classify_activity("HSLLD", "data/raw/eng/HSLLD/HV7/ET/x.cha",
                                             None, spelling, "meal")
        assert (got_tag, got_src) == ("explain_task", "path_code"), (spelling, got_tag)
    assert classify_activity("HSLLD", "data/raw/eng/HSLLD/HV5/MT/x.cha", None,
                             "Home Visit 4", None) == ("mealtime", "path_code")
    print("HSLLD path code beats header  OK")

    # @Types only when nothing more specific exists; `group` is not a register
    assert classify_activity("X", "f.cha", None, None, "toyplay") == ("play", "types")
    assert classify_activity("X", "f.cha", None, "Family discussion", "toyplay")[0] == "family_talk"
    assert classify_activity("X", "f.cha", None, None, None) == ("unknown", "unknown")
    print("@Types is the last resort     OK")

    # every tag has an instruction in every language, and unknown adds nothing
    for lg in ("eng", "kor"):
        for a in ACTIVITIES:
            got_line = activity_instruction(a, lg)
            assert (got_line == "") == (a == "unknown"), (lg, a)
    assert activity_instruction(None) == ""
    print("instructions complete         OK (eng+kor, unknown -> no line)")

    assert norm("off [x 5] . 100_200") == "off off off off off"
    print("CHAT normalization            OK")
    print("\nself-test passed")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census", action="store_true", help="corpus x activity over raw CHAT files")
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw/train", "data/raw"])
    ap.add_argument("--language", default="eng")
    ap.add_argument("--corpus", nargs="+", default=None)
    ap.add_argument("--annotate", nargs="+", default=None,
                    help="add activity/activity_source to existing slot files (.json seeds or .jsonl)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.census:
        census(a.raw_dir, a.language, a.corpus)
    elif a.annotate:
        annotate(a.annotate, a.language)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
