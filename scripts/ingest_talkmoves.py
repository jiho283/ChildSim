#!/usr/bin/env python3
"""TalkMoves (K-12 math classrooms) -> CHAT, to give the TRAIN side a 9-10 bin that is not
100% one task battery.

The problem this addresses
--------------------------
On the TRAIN side of the v2/v3 split, `9-10` is OCSC and nothing else: 43 files, all of it
the science-museum task battery (picture description / wug / alphabet / read-aloud / HowTo).
A census of every raw file containing a speaker aged 9-10 (target child OR sibling OR peer)
finds no other source -- it is a gap in English CHILDES, not something our filters removed.
The one excluded candidate, `MacWhinney/0older-ASR` (Ross and Mark at 7;8-11;4 at home), is
unusable: its speaker labels are batchalign diarization output and do not correspond to
persons -- 33 of 40 channels contain BOTH a child addressing "dad" AND the father talking
about Ross and Mark, and turns split mid-sentence across labels.

So at `9-10` the model currently sees age and register perfectly confounded: every 9-10 pair
it will ever train on is a task response. It cannot learn that "9-10" and "task register" are
separable, which is exactly what the activity-conditioning bet needs it to learn
(docs/data/sft_corpus.md 10). TalkMoves does not supply the TEST register (HSLLD mealtime
and the magnet explanatory task) -- nothing available does -- but it does supply a SECOND
register at that age from many children, which breaks the confound.

What it is
----------
TalkMoves (Suresh et al.; https://github.com/SumnerLab/TalkMoves, CC BY-NC-SA): 567
transcribed K-12 mathematics lessons, teacher and named students, released as xlsx with a
`Turn / Speaker / Sentence` layout plus a datasheet giving each lesson's grade. Whole-class
discussion, so it is `classroom` register: an adult leads, students answer and explain to
the room.

AGE IS NOT RECORDED. The source has a grade, not a birthday, and this script NEVER writes an
invented age into `@ID` -- the age field stays empty. The bin comes from the grade through
one declared mapping (`GRADE_BINS`, default 4th -> `9-10`, since a US 4th grader is 9;0-10;11
across the school year, which is exactly that bin) and is carried by the output PATH, which
`child_identity.declared_bin` reads. Every slot built from these files records
`age_source: "grade"`, so nothing downstream can mistake it for a measured age. 5th grade is
deliberately NOT mapped: 10;0-11;11 straddles two bins and half of it is outside production.

Identity. A named student is a target child, scoped to their lesson (`TalkMoves::spk=S01@stem`
via the default `partner_child_uid` path) -- the same name in two lessons may or may not be
the same child and file scope over-counts rather than mis-merging, matching the policy the
rest of the pipeline uses. Chorus labels (`SS`, `Class`, `Students`) are NOT target children:
they are several children at once, and their turns enter as `classmate` (peer) context.

  python scripts/ingest_talkmoves.py --dry-run          # what would be written
  python scripts/ingest_talkmoves.py                    # -> data/raw/train/eng/TalkMoves/grade4/*.cha
  python scripts/ingest_talkmoves.py --grades 4th 6th   # more grades (each needs a GRADE_BINS entry)
"""
from __future__ import annotations

import argparse
import collections
import difflib
import glob
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SRC = "data/raw/external/TalkMoves/data"
OUT = "data/raw/train/eng/TalkMoves"

# grade -> (age bin, the age range that justifies it). A US 4th grader is 9;0-10;11 over the
# school year = bin 9-10 exactly. 5th (10;0-11;11) straddles 9-10 and 11-12 and is left out;
# 3rd (8;0-9;11) straddles 7-8 and 9-10 and is left out for the same reason.
GRADE_BINS = {"4th": ("9-10", "US grade 4 = 9;0-10;11 across the school year")}

TEACHER_RE = re.compile(r"^(t|teacher|instructor|r|tr|t/r)\s*\d*$", re.I)
CHORUS_RE = re.compile(r"^(ss+|s|students?|class|multiple|several|all|many|boys|girls|"
                       r"student\s*\d*|unknown|\?+)$", re.I)


def norm_name(s: str) -> str:
    """Workbook stem <-> datasheet name: both are hand-typed, so compare on letters+digits."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def read_grades(src: Path) -> dict[str, str]:
    """{normalized workbook name -> grade}. The two datasheet sheets name a lesson in
    different columns -- Subset 1 in `Name of File`, Subset 2 in `Lesson Title` (its first
    column is the teacher, which is not unique) -- so the join column is looked up by header
    rather than assumed to be the first one."""
    import openpyxl
    p = src / "Datasheet for Public Release.xlsx"
    wb = openpyxl.load_workbook(p, read_only=True)
    out: dict[str, str] = {}
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        hdr = [str(h).strip() if h else "" for h in next(it)]
        gi = [i for i, h in enumerate(hdr) if "Grade" in h][0]
        ni = ([i for i, h in enumerate(hdr) if h.lower().startswith("name of file")]
              or [i for i, h in enumerate(hdr) if h.lower().startswith("lesson title")]
              or [0])[0]
        for r in it:
            if r and ni < len(r) and r[ni]:
                out[norm_name(str(r[ni]))] = (str(r[gi]).strip() if r[gi] else "")
    wb.close()
    return out


def clean_text(s: str) -> str:
    """Plain sentence -> a CHAT main-tier line.

    CHAT gives `[ ] < > & +` structural meaning, and the TalkMoves sentences contain them as
    ordinary punctuation (`Let me shut this [the overhead projector fan`), so they are removed
    rather than escaped -- keeping them would silently turn transcriber asides into retracing
    and error codes. Every line gets a terminator, which CHAT requires."""
    s = re.sub(r"\[[^\]]*\]?", " ", s)          # transcriber asides, often unclosed
    s = s.replace("<", " ").replace(">", " ").replace("&", " and ").replace("+", " ")
    s = s.replace("=", " ").replace("|", " ").replace("’", "'").replace("“", " ")
    s = s.replace("”", " ").replace("…", " ")
    # a hyphen or colon BETWEEN digits is a date or a timestamp that leaked out of an xlsx
    # cell, and CHAT reads `2020-05-05` as an illegal 0-affix; separators between words are
    # left alone
    s = re.sub(r"(?<=\d)[-:](?=\d)", " ", s)
    s = re.sub(r"[^\w\s'.?!,;:-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(",;:-").strip()
    if not s:
        return ""
    if s[-1] not in ".?!":
        s += " ."
    else:
        s = s[:-1].rstrip() + " " + s[-1]
    # a row that was only punctuation or a bracketed aside now reads " ." -- CHAT rejects an
    # utterance with no content before its terminator, so drop it rather than emit it
    body = s[:-1]
    if not re.search(r"\w", body):
        return ""
    # no letters and more than two tokens = a leaked timestamp/date row, not speech. A short
    # all-digit line IS kept: "5 ." is a real answer in a maths lesson.
    if not re.search(r"[A-Za-z]", body) and len(body.split()) > 2:
        return ""
    return s


def convert(path: str, grade: str, bin_label: str) -> tuple[str, dict] | None:
    """One workbook -> (CHAT text, stats), or None if it has no usable student turns."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb[wb.sheetnames[0]]
    it = ws.iter_rows(values_only=True)
    hdr = [str(h).strip() if h else "" for h in next(it)]
    if "Speaker" not in hdr or "Sentence" not in hdr:
        wb.close()
        return None
    si, ti = hdr.index("Speaker"), hdr.index("Sentence")
    rows = []
    for r in it:
        if si >= len(r) or r[si] is None or ti >= len(r) or not r[ti]:
            continue
        rows.append((str(r[si]).strip().rstrip(":").strip(), str(r[ti])))
    wb.close()
    if not rows:
        return None

    # speaker -> (code, role). Codes are assigned in order of first appearance.
    code_of: dict[str, tuple[str, str]] = {}
    n_tea = n_stu = 0
    for name, _ in rows:
        if name in code_of:
            continue
        if TEACHER_RE.match(name):
            n_tea += 1
            code_of[name] = (f"TE{n_tea}" if n_tea > 1 else "TEA", "Teacher")
        elif CHORUS_RE.match(name):
            # several students answering at once. CHAT's role vocabulary (as pylangacq
            # validates it) has no `Classmate`; `Child` is the accurate valid choice and is
            # in child_identity.CHILD_SPEAKER_ROLES, so these turns enter as `peer` context
            # and are never a target child.
            code_of[name] = ("SSS", "Child")
        else:
            n_stu += 1
            if n_stu > 99:
                continue
            code_of[name] = (f"S{n_stu:02d}", "Target_Child")
    if not any(r == "Target_Child" for _, r in code_of.values()):
        return None

    parts = ", ".join(f"{c} {r}" for c, r in sorted(set(code_of.values())))
    lines = ["@UTF8", "@Begin", "@Languages:\teng", f"@Participants:\t{parts}"]
    for c, r in sorted(set(code_of.values())):
        # age field (4th) deliberately EMPTY: the source records a grade, not an age
        lines.append(f"@ID:\teng|TalkMoves|{c}|||||{r}|||")
    lines += [
        "@Situation:\twhole-class mathematics discussion",
        "@Types:\tcross, classroom, TD",
        f"@Comment:\tsource: TalkMoves {os.path.basename(path)} (Suresh et al., CC BY-NC-SA)",
        f"@Comment:\tgrade {grade} per the TalkMoves datasheet; NO age is recorded in the "
        f"source, so @ID age is empty and the {bin_label} bin comes from the grade "
        f"({GRADE_BINS[grade][1]}) -- see scripts/ingest_talkmoves.py",
        "@Comment:\tconverted from xlsx; CHAT-structural characters removed from the sentences",
    ]
    n_stu_utt = 0
    for name, sent in rows:
        if name not in code_of:
            continue
        code, role = code_of[name]
        txt = clean_text(sent)
        if not txt:
            continue
        lines.append(f"*{code}:\t{txt}")
        if role == "Target_Child":
            n_stu_utt += 1
    lines.append("@End")
    if not n_stu_utt:
        return None
    return "\n".join(lines) + "\n", {
        "students": sum(1 for _, r in code_of.values() if r == "Target_Child"),
        "teachers": sum(1 for _, r in code_of.values() if r == "Teacher"),
        "student_utts": n_stu_utt, "utts": len(lines) - len(parts.split(",")) - 12,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--grades", nargs="+", default=["4th"], choices=sorted(GRADE_BINS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    src = Path(a.src)
    if not src.is_dir():
        sys.exit(f"no TalkMoves source at {src}\n"
                 f"  git clone https://github.com/SumnerLab/TalkMoves data/raw/external/TalkMoves")
    grades = read_grades(src)
    books = sorted(glob.glob(str(src / "Subset */*.xlsx")))
    print(f"{len(books)} workbooks, {len(grades)} datasheet rows, keeping grades {a.grades}")

    tot: collections.Counter = collections.Counter()
    unmatched = []
    written = 0
    for b in books:
        stem = os.path.splitext(os.path.basename(b))[0]
        key = norm_name(stem)
        g = grades.get(key)
        if g is None:
            # the two name lists are hand-typed and disagree on a handful of spellings
            # (`LEWIS-WOLFSON` vs `LEWIS-WOLFSEN`). A high-cutoff fuzzy match recovers those
            # and is counted separately so the fallback never hides a real mismatch.
            near = difflib.get_close_matches(key, list(grades), n=1, cutoff=0.92)
            if near:
                g = grades[near[0]]
                tot["matched by near-spelling"] += 1
            else:
                unmatched.append(stem)
                continue
        if g not in a.grades:
            tot[f"skip grade {g}"] += 1
            continue
        bin_label = GRADE_BINS[g][0]
        got = convert(b, g, bin_label)
        if got is None:
            tot["no usable student turns"] += 1
            continue
        text, st = got
        tot["files"] += 1
        tot["students"] += st["students"]
        tot["student_utts"] += st["student_utts"]
        if not a.dry_run:
            d = Path(a.out) / f"grade{re.sub(r'[^0-9]', '', g)}"
            d.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-")[:60]
            (d / f"{slug}.cha").write_text(text, encoding="utf-8")
            written += 1
    print(f"\nkept   {tot['files']} files, {tot['students']} named students, "
          f"{tot['student_utts']} student utterances")
    for k, v in tot.most_common():
        if k.startswith("skip") or k.startswith("no "):
            print(f"  {k}: {v}")
    if unmatched:
        print(f"  workbook name not in the datasheet: {len(unmatched)}"
              + (f"  e.g. {unmatched[:3]}" if unmatched else ""))
    print(f"\n{'--dry-run: nothing written' if a.dry_run else f'wrote {written} .cha -> {a.out}/'}")
    if not a.dry_run and written:
        print("next:  python scripts/build_sft_corpus.py --extra-train-corpus TalkMoves --dry-run")


if __name__ == "__main__":
    main()
