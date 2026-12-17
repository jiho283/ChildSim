"""What ACTIVITY was being recorded -- the scene tag, read out of the transcript itself.

Every slot carries the activity of its child turn, and the prompt gets one scene sentence for it
(ACTIVITY_INSTRUCTIONS), so a mealtime turn and a test turn are not conditioned alike. The tag
comes from four sources, most specific first, and `activity_source` records which one:

  1. `path_code`  HSLLD's directory code (HV{n}/MT/, /ET/, ...), authoritative for HSLLD.
  2. `gem`        `@G:` markers delimiting labelled segments in the body (OCSC's task battery).
  3. `situation`  `@Situation:` / `@Activities:` lines, which can change mid-file.
  4. `types`      the register token of the file-level `@Types:` line (last resort).
  otherwise       `unknown`: no scene sentence is added.

The tag is never inferred from the corpus name. `read_regions` returns one (gem, situation) pair
per `*SPK:` line, and `utterance_activities` aligns it with the pylangacq utterance stream after
checking that the speaker codes match line for line; if they do not, the caller falls back to the
file-level tag (`file_activity`).
"""
from __future__ import annotations

import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# the tag vocabulary
# --------------------------------------------------------------------------- #
# Ordered roughly conversation-like -> task-like. `mealtime` is kept apart from `family_talk`
# because meals are a large share of the test openings.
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

# One short line, second person, in the child's own frame. It describes the situation only,
# never how to talk, how long to answer or how well to do.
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
    """The single file-level tag: the activity of the most `*SPK:` lines in the file (the
    fallback when `utterance_activities` cannot align the stream)."""
    import collections
    treg = types_register(path)
    c: collections.Counter = collections.Counter()
    for g, s, _spk, _t in read_regions(path):
        c[classify_activity(corpus, str(path), g, s[1] if s else None, treg)] += 1
    if not c:
        return classify_activity(corpus, str(path), None, None, treg)
    return c.most_common(1)[0][0]
