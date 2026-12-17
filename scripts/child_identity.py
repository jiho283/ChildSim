"""Resolve a REAL-child unique id for a CHILDES file.

`extract_childes.py` historically used child_id = filename stem, but in
longitudinal / multi-session corpora the same child spans many files, inflating
n_children and the per-child band SDs (see archive/docs_exp1-6/eval_modes_and_results.md §0.2.1).
This module derives an authoritative-ish real-child key from the CHAT header
where available (`@Birth of CHI` for HSLLD/Nippold/Ko; `@ID` custom name for
OCSC) and per-corpus facts otherwise. Single source of truth shared by
extract_childes.py, compute_norms.py, tom_markers.py and recompute_real_child.py.
"""
from __future__ import annotations

import functools
import pathlib
import re

# Named single-child longitudinal studies: the whole corpus is ONE child.
SINGLE_CHILD_CORPORA = {
    # NORM set
    "Sachs",                       # Naomi
    "Ryu", "Jiwon",                # kor 2-3 single-child corpora
    # TRAIN set -- verified 2026-09-03 from @ID Target_Child codes + corpus docs:
    # exactly one target child, every file a session of that child.
    "Thomas", "Kuczaj", "Braunwald", "Suppes", "Clark", "Nelson", "Lara",
    "Demetras1",                   # Trevor
    "Forrester",                   # Ella
    "Peters",                      # Seth (Peters/Wilson)
    # MacWhinney holds TWO target children in the SAME file -- @ID Target_Child is `CHI`
    # (Ross, 291 entries) and `MAR` (Mark, 225). extract_file keeps only the *CHI tier, so
    # what we actually extract IS one child: Ross, 0;7-8;0. Filenames are age-encoded
    # (010411a = 1;04.11 session a), which is why the flat-file fallback produced 283
    # bogus "children" before this was set (fixed 2026-09-03).
    "MacWhinney",
}

# TRAIN corpora organised as  <Corpus>/<ChildName>/<session>.cha  (confirmed from the TalkBank
# corpus pages, 2026-09-03). For these the immediate parent folder IS the child, and the file
# stem is a session number -- the default `corpus::stem` uid would turn every session into a
# separate "child" and destroy the child-level split. Cross-sectional corpora whose folders are
# AGES (OCSC: 4/4001.cha) must NOT be listed here. Anything unlisted falls back to the @ID
# participant name, then to the stem; run scripts/audit_corpus_layout.py after unpacking a
# new corpus and extend this set before extracting.
CHILD_DIR_CORPORA = {
    # Verified 2026-09-03: the immediate parent folder IS the child's name.
    "Brown",              # Adam / Eve / Sarah
    "Bloom",              # Peter / Gia / Eric
    "Manchester",         # Anne / Aran / Becky / ... (12)
    "MPI-EVA-Manchester", # Fraser / Helen / Eleanor / Gina
    "Wells",              # 32 named Bristol children
    "Weist",              # Matt / Roman / Emma / Emily / Jillian / Ben
    "Belfast",            # Barbara / Conor / David / ... (8)
    "Bohannon",           # Nat / Bax
    "Higginson",          # June / April / May
    "Post",               # Lew / She / Tow
}

# Folders that look like children but are NOT: ages, collection sites, or task
# conditions. Listed so a future reader does not "fix" them into CHILD_DIR_CORPORA.
#   Fletcher   -> 3 / 5 / 7            (ages)
#   Morisset   -> Topeka / Seattle / UCLA   (sites)
#   VanHouten  -> Threes / Twos + task (age x task)
#   Bates      -> Free20 / Free28 / Story28 / Snack28  (task x age in months)
#   Demetras2  -> Jimmy|Michael|Tim / father|mother    (child is the GRANDparent dir)
NON_CHILD_DIR_CORPORA = {"Fletcher", "Morisset", "VanHouten", "Bates", "Demetras2"}

# Corpora whose FILE STEM carries a session suffix that must be stripped to reach the
# child. Verified against the actual filenames (2026-09-03).
#   Valian      16a.cha / 01a.cha        -> digits prefix
#   VanKleeck   justin1b.cha / megan2.cha-> alpha prefix
#   Tommerdahl  AJC1.cha / SAU2.cha      -> alpha prefix
#   Morisset    754m30.cha               -> digits before the 'm<age>' marker
# Warren (susan.cha), Fletcher (bncar.cha), Evans (dyad13.cha) and Garvey
# (wesann.cha) are already one file per child/dyad -> stem is the key.
STEM_CHILD_PATTERNS = {
    "Valian": r"^(\d+)",
    "VanKleeck": r"^([A-Za-z]+)",
    "Tommerdahl": r"^([A-Za-z]+)",
    "Morisset": r"^(\d+)",
    # Bates:     amy / amy28 / amyst / ed_snack  -> the child is the bare first name; the
    #            suffix is the task+age condition (Free20 / Free28 / Story28 / Snack28).
    #            80 stems -> 31 children (verified 2026-09-03).
    "Bates": r"^([a-z]+?)(?:_[a-z]+|st)?\d*$",
    # VanHouten: brownf / brownl / brownt -> surname + task letter (freeplay/lunch/teaching),
    #            same family recorded in every condition. 79 stems -> 30 children.
    "VanHouten": r"^([a-z]+?)[ftl]?$",
}
# Numeric stems, no header identifier -> dedup is uncertain; we keep the stem
# (possible residual inflation). Flagged so reports can disclose it.
DEDUP_UNCERTAIN_CORPORA = {"Gillam", "POLER"}

# Clinical / atypically-developing subgroups to EXCLUDE for a TD-only dataset.
# The corpora organise clinical status by directory, so a path test is authoritative:
#   Gillam/SLI/**            -> specific language impairment (developmental language disorder)
#   POLER/NewOnset|Chronic/** -> children with epilepsy (POLER/Match/** are the TD controls -> KEPT)
# Every other corpus is typically-developing (HSLLD, OCSC, Gleason, Nippold, Sachs, kor/*).
# (No psychiatric diagnoses exist in this data; "clinical" here = SLI + epilepsy only.)
_CLINICAL_PATH_MARKERS = {
    "Gillam": ("/SLI/",),
    "POLER": ("/NewOnset/", "/Chronic/"),
}
# Audit completed 2026-09-03 for every TRAIN corpus actually downloaded: @Types carries
# "TD" on all 5,329 tagged files and no folder or @ID group field indicates a clinical
# subgroup, so nothing new needs a marker. (The five clinical-control corpora that WOULD
# have needed one -- EllisWeismer / Nadig / Rondal-TD / Nicholas-TD -- did not download.)
_PENDING_CLINICAL_AUDIT: set[str] = set()

# ---- Data-quality exclusions found by scripts/audit_corpus_layout.py (2026-09-03) ------
# WHOLE CORPUS. Each is a real corpus that cannot be used as-is, with the measurement that
# decided it. Kept on disk; skipped at extraction.
UNUSABLE_CORPORA = {
    "Hall": "fully anonymised: tiers are *PAR0/*PAR1, @ID role is 'Participant' for all 80 "
            "entries, and 40/40 files carry no age -- the child cannot be identified at all",
    "Sawyer": "0/518 @ID lines carry an age (35/35 files); group daycare talk with 17 "
              "initial-coded child tiers and no ages -> no bin can be assigned",
    "Sekali": "76/76 files carry no age -> no bin can be assigned",
}

# PATH PREFIXES inside an otherwise-good corpus.
EXCLUDE_PATH_MARKERS = {
    # Parent-kept DIARY notes, not verbatim transcription. Measured on Braunwald: diary
    # MLU(w) 3.76 vs recorded-transcript 2.99 on the SAME child = +26% inflation, i.e. the
    # exact over-maturity bias the project is trying not to teach.
    "Braunwald": ("/0diary/",),
    "Lara": ("/Lara-Diary/",),
    # Unchecked ASR output ("Batchalign 0.8.2, ASR Engine rev. Unchecked output of ASR
    # model.") with anonymous *PAR0/*PAR1 tiers and no ages.
    "MacWhinney": ("/0older-ASR/", "/0young-ASR/"),
}


def is_excluded_path(corpus: str, file_path: str) -> bool:
    """True if the file sits under a data-quality-excluded subtree (diary / ASR)."""
    markers = EXCLUDE_PATH_MARKERS.get(corpus)
    if not markers:
        return False
    p = file_path.replace("\\", "/")
    return any(m in p for m in markers)


def is_clinical_atypical(corpus: str, file_path: str) -> bool:
    """True if the file belongs to a clinical/atypical subgroup excluded from the TD-only set."""
    markers = _CLINICAL_PATH_MARKERS.get(corpus)
    if not markers:
        return False
    p = file_path.replace("\\", "/")
    return any(m in p for m in markers)


# ---- Register / genre classification (for conversation-only extraction) -------------
# Why: bin composition mixes spontaneous CONVERSATION with NARRATIVE/EXPOSITORY monologue
# and LITERACY tasks, and the genre moves with age (school-age bins are narrative-heavy),
# confounding the developmental signal. `--register conversation` keeps only conversational
# speech (see archive/docs_exp1-6/eval_modes_and_results.md corpus survey).
#
# Whole-corpus narrative / expository / clinical-narrative -> EXCLUDED:
#   Gillam (story production), POLER (narrative, incl. TD-Match controls), Nippold (expository monologue + conversation; dropped wholesale because the conversation is only separable at the @G gem level, not yet wired into extraction).
# Conversational corpora -> KEPT: OCSC (interview/conversation), Gleason, Sachs, kor/*.
# HSLLD is MIXED by ACTIVITY (encoded in the path /HSLLD/HV{n}/{CODE}/):
#   conversation/play -> KEEP: MT (meal time), TP (toy play), ET (magnet activity), MD (mother's definitions)
#   narrative/literacy -> DROP: ER (elicited report=narrative), BR (book reading), RE (reading aloud), LW (letter writing)
_NARRATIVE_CORPORA = {"Gillam", "POLER", "Nippold"}
_HSLLD_CONV_ACTIVITIES = {"MT", "TP", "ET", "MD"}


def is_conversational(corpus: str, file_path: str) -> bool:
    """True if the file is spontaneous CONVERSATION (vs narrative / expository / literacy).
    Used by `extract_childes.py --register conversation`. Corpus-level for the pure-genre
    corpora; activity-level (path code) for the mixed HSLLD."""
    if corpus in _NARRATIVE_CORPORA:
        return False
    if corpus == "HSLLD":
        m = re.search(r"/HSLLD/HV\d+/([A-Za-z]+)/", file_path.replace("\\", "/"))
        code = m.group(1).upper() if m else None
        return code in _HSLLD_CONV_ACTIVITIES
    return True  # OCSC, Gleason, Sachs, kor/* are conversational


@functools.lru_cache(maxsize=None)
def _header_ids(path: str) -> tuple[str | None, str | None]:
    """(birthdate, custom-name) for the CHI from a .cha header, if present.
    Cached so each file's header is read at most once across the whole pipeline."""
    bd = name = None
    try:
        head = open(path, encoding="utf-8", errors="replace").read(4000)
    except OSError:
        return None, None
    m = re.search(r"@Birth of CHI:\s*([0-9A-Za-z\-]+)", head)
    if m:
        bd = m.group(1)
    for line in head.splitlines():
        if line.startswith("@ID:") and "|CHI|" in line:
            # CHAT @ID: language|corpus|code|age|sex|group|SES|role|education|custom|
            f = line.split("|")
            custom = f[9].strip() if len(f) >= 10 else ""
            if custom and custom != "Target_Child":
                name = custom
    return bd, name


# ---- BAND scope: which files may set the reference distribution (2026-09-08) -----------
# `is_conversational` (above) decides what belongs in the DATASET. This decides what belongs
# in the BAND -- a stricter question, because a band has to hold register CONSTANT ACROSS
# BINS or its ordering stops meaning age.
#
# What forced it: v3 TEST's `9-10` MLU band sat BELOW `7-8` (3.43 < 3.80), so Mode B read a
# more adult-like output as more childlike there -- a sign inversion on the project's own
# headline direction. The cause was not development and not the task battery. Measured:
#
#   HSLLD activity mix, conversation-filtered      MLU/child by HSLLD activity
#     5-6   HV3 toy play 36% / meal 28% / magnet 21%      MT meal time    3.716  (64 kids)
#     7-8   HV5 meal 91%                                  TP toy play     3.210  (63 kids)
#     9-10  HV7 magnet 54% / meal 45%                     ET magnet       2.982  (66 kids)
#
# HSLLD is longitudinal (home visits HV1-HV7) and the ACTIVITY changes with the visit, so a
# 0.73-word register gap rides along with age. Hold the activity fixed and the age curve is
# clean again: MT alone gives 3.52 -> 3.81 -> 4.02 across 5-6/7-8/9-10. (The note in
# docs/data/split_v2.md that HSLLD is "monotone internally" was wrong: within HSLLD it falls
# 3.73 -> 3.40, and it falls WITHIN CHILD too -- of 25 children present in both bins only 9
# rise, median delta -0.087.)
#
# The peer dyads are the same problem on the corpus axis rather than the activity axis:
# Garvey's per-child MLU at `5-6` is 5.52 against HSLLD's 3.20, so it inflates whichever bin
# it lands in. Peer register is real and worth having -- it is just not a reference level.
# It stays in the dataset, in the split and in the replay seeds, where `replay_score
# --by-prompt-role` reads the peer condition SEPARATELY instead of averaging it in.
#
# Measured effect of this rule on the v3 TEST bands (see docs/data/filtering.md):
#   MLU        2.86/3.23/3.59/3.80/3.43  ->  2.87/3.45/3.64/3.90/3.98   MONOTONE
#   band SD    .62/.70/.90/.70/.48       ->  .59/.52/.70/.70/.77
#   mean resolution d over 4 metrics x 4 pairs   +0.213 -> +0.352
# Cost: `9-10` drops to 36 children / 78 utterances per child, below the 60-children
# sufficiency point, so read that bin through paired replay rather than the band.

# HSLLD activity codes admitted to the band. MT = meal time: the only activity present in
# usable quantity at every school-age bin, and the one whose within-activity age curve is
# monotone. TP/ET/MD stay in the dataset.
_HSLLD_BAND_ACTIVITIES = {"MT"}

# Peer-dyad corpora: both speakers are @ID Target_Child. Excluded from the band only.
_PEER_DYAD_CORPORA = {"Garvey", "Evans"}


def is_band_register(corpus: str, file_path: str) -> bool:
    """True if this file may contribute to a REFERENCE BAND.

    Strictly narrower than `is_conversational`: that keeps a file in the dataset, this keeps
    it in the measuring stick. A file can legitimately be child conversation and still be
    the wrong thing to average into a per-age reference level."""
    if corpus in _PEER_DYAD_CORPORA:
        return False
    if corpus == "HSLLD":
        m = re.search(r"/HSLLD/HV\d+/([A-Za-z]+)/", file_path.replace("\\", "/"))
        code = m.group(1).upper() if m else None
        return code in _HSLLD_BAND_ACTIVITIES
    return True


# ---- Speaker roles: who ELSE is in the room (2026-09-03) ----------------------------
# CHILDES conversation is not two-party. Collapsing every non-CHI speaker to "adult"
# labels siblings, playmates and -- in the peer corpora -- a second target child as
# adults. The role is not guesswork: CHAT records it in @ID field 8. Measured effect of
# the collapse before this existed: 10-19% of the `adult` channel's tokens on the v2
# TEST side were a child speaking (docs/data/sft_corpus.md 6).

# extract_childes.CHILD_SPEAKER duplicated here on purpose: extract_childes imports this
# module, so importing back would be circular.
CHILD_SPEAKER_CODE = "CHI"

CHILD_SPEAKER_ROLES = {
    "target_child", "child", "sibling", "brother", "sister", "playmate",
    "cousin", "friend", "classmate", "peer", "twin",
}
TARGET_CHILD_ROLE = "target_child"


@functools.lru_cache(maxsize=None)
def _id_fields(path: str) -> tuple[tuple[str, str, str], ...]:
    """(speaker code, role, age-string) per @ID line. CHAT @ID is
    language|corpus|code|age|sex|group|SES|role|education|custom|."""
    out = []
    try:
        head = open(path, encoding="utf-8", errors="replace").read(8000)
    except OSError:
        return ()
    for line in head.splitlines():
        if not line.startswith("@ID:"):
            continue
        f = line.split("|")
        if len(f) > 7:
            out.append((f[2].strip(), f[7].strip().lower(), f[3].strip()))
    return tuple(out)


def speaker_roles(file_path: str) -> dict[str, str]:
    """{speaker code -> lowercased CHAT role}. Empty when the header has no @ID lines."""
    return {c: r for c, r, _ in _id_fields(file_path)}


def parse_chat_age(age_str: str) -> int | None:
    """CHAT age `Y;MM.DD` (or `Y;MM.`, `Y;`) -> whole months. Days are dropped, matching
    extract_childes.age_bin, which bins on int months."""
    m = re.match(r"^(\d+);(\d*)", (age_str or "").strip())
    if not m:
        return None
    years = int(m.group(1))
    months = int(m.group(2)) if m.group(2) else 0
    return years * 12 + months


def speaker_ages(file_path: str) -> dict[str, int]:
    """{speaker code -> age in months} for every @ID that carries an age. In the peer
    corpora the PARTNER child's age is recorded too (Garvey: ANN 4;00 beside CHI 3;06)
    and was previously discarded."""
    out = {}
    for code, _, age in _id_fields(file_path):
        m = parse_chat_age(age)
        if m is not None:
            out[code] = m
    return out


def target_children(file_path: str) -> list[str]:
    """Every speaker whose CHAT role is Target_Child, CHI first when present.

    Garvey and Evans are peer dyads: `@Participants: ANN Target_Child, CHI Target_Child`.
    Extracting only *CHI throws away half the corpus AND leaves the other target child
    in the interlocutor channel, so the two costs are the same bug seen from both ends."""
    roles = speaker_roles(file_path)
    tc = [c for c, r in roles.items() if r == TARGET_CHILD_ROLE]
    tc.sort(key=lambda c: (c != CHILD_SPEAKER_CODE, c))
    return tc


# Corpora whose age is NOT recorded per child and comes from a declared, path-carried
# mapping instead. Only TalkMoves so far: it is a classroom corpus that records a GRADE, and
# `scripts/ingest_talkmoves.py` writes grade 4 (a US 4th grader is 9;0-10;11 across the
# school year) into the output path rather than inventing a birthday for the @ID line.
#
# This is a SLOT-path fallback only (harvest_replay.file_turns). It is deliberately NOT
# reachable from extract_childes, so grade-derived ages can never enter the developmental
# BANDS -- a band is a claim about children of a measured age, and a grade is not one.
DECLARED_BIN_PATHS: dict[str, tuple[tuple[str, str], ...]] = {
    "TalkMoves": (("/grade4/", "9-10"),),
}


def declared_bin(corpus: str, file_path: str) -> str | None:
    """Age bin declared by the file's location, for corpora with no per-child age.
    Returns None for everything else, so the normal @ID path is unaffected."""
    for marker, b in DECLARED_BIN_PATHS.get(corpus, ()):
        if marker in file_path.replace("\\", "/"):
            return b
    return None


def classify_speaker(code: str, target: str, roles: dict[str, str]) -> str:
    """Three-valued turn role: the slot's own target child, another child, or an adult.

    `peer` deliberately covers siblings and playmates as well as a second target child:
    what the distinction has to carry is "the register a child is being addressed in",
    and a 6-year-old sibling is not an adult interlocutor for that purpose."""
    if code == target:
        return "child"
    if roles.get(code, "") in CHILD_SPEAKER_ROLES:
        return "peer"
    return "adult"


# Garvey stems are <chi3><partner3> -- amyann.cha is Amy (as CHI) with Ann (as ANN), and
# wesann.cha is Wes with the SAME Ann. The 3-letter prefix is therefore a real child key
# on both sides of the dyad, which no other corpus here affords.
_STEM_DYAD_CORPORA = {"Garvey"}


def partner_child_uid(file_path: str, corpus: str, child_id_stem: str, code: str) -> str:
    """Real-child key for a target child who is NOT *CHI.

    Defaults to FILE-SCOPED (`spk=CODE@stem`), which over-counts a child who recurs
    across files but never merges two different children under one key. Over-counting
    only loosens the per-child cap; false merging would corrupt a child-level split, so
    the asymmetry is deliberate."""
    if corpus in _STEM_DYAD_CORPORA:
        return f"{corpus}::pfx={code.lower()[:3]}"
    if corpus in SINGLE_CHILD_CORPORA:
        # one family across the whole corpus, so a code never denotes two children:
        # MacWhinney MAR is the same Mark in all 225 files, and file-scoping him would
        # count 225 children and defeat the per-child cap entirely.
        return f"{corpus}::spk={code}"
    return f"{corpus}::spk={code}@{child_id_stem}"


def resolve_child_uid(file_path: str, corpus: str, child_id_stem: str) -> str:
    """Real-child key for one file. Falls back to a corpus-namespaced stem when no
    header identifier exists, so the value is always corpus-disjoint (no cross-corpus
    filename collisions) and deterministic."""
    if corpus in SINGLE_CHILD_CORPORA:
        return f"{corpus}::SINGLE"
    bd, name = _header_ids(file_path)
    if corpus == "HSLLD":
        return f"HSLLD::bd={bd}" if bd else f"HSLLD::pfx={child_id_stem[:3]}"
    if corpus == "OCSC":
        return f"OCSC::name={name}" if name else f"OCSC::stem={child_id_stem}"
    if corpus in _STEM_DYAD_CORPORA:
        # the CHI half of a dyad is the stem's first 3 letters (amyann -> amy)
        return f"{corpus}::pfx={child_id_stem[:3].lower()}"
    if corpus in ("Nippold", "Ko"):
        return f"{corpus}::bd={bd}" if bd else f"{corpus}::stem={child_id_stem}"
    # Gleason: stem already collapses the Dinner/Father/Mother settings.
    # Gillam/POLER: stem (dedup uncertain).
    if corpus == "Demetras2":
        # <Corpus>/<child>/<father|mother>/<file>.cha -- the child is the grandparent dir
        parts = pathlib.PurePath(file_path.replace("\\", "/")).parts
        if len(parts) >= 3:
            return f"{corpus}::dir={parts[-3]}"
    if corpus in CHILD_DIR_CORPORA and corpus not in NON_CHILD_DIR_CORPORA:
        parent = pathlib.PurePath(file_path.replace("\\", "/")).parent.name
        if parent and parent != corpus:
            return f"{corpus}::dir={parent}"
    pat = STEM_CHILD_PATTERNS.get(corpus)
    if pat:
        m = re.match(pat, child_id_stem)
        if m:
            return f"{corpus}::pfx={m.group(1).lower()}"
    # TRAIN corpora not otherwise keyed: @ID participant name if the header has one
    if name:
        return f"{corpus}::name={name}"
    # default: corpus-namespaced stem
    return f"{corpus}::stem={child_id_stem}"
