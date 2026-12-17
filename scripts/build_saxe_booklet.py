#!/usr/bin/env python3
"""Build the Saxe/Richardson Theory-of-Mind BOOKLET battery + its CHILD NORMS.

Source: Sotomayor-Enriquez, Gweon, Saxe & Richardson (2023/2024), "Open dataset of theory of
mind reasoning in early to middle childhood", Data in Brief 52:109905 (CC BY 4.0), OSF
https://osf.io/g5zpv/ (DOI 10.17605/OSF.IO/G5ZPV). The OSF project carries (a) the two booklet
SCRIPTS (verbatim experimenter narration + questions, with the question ids used in the data),
(b) the illustrations, (c) the coding guide and coding examples, and (d) the data: n=321
children aged 3-12 (68 autistic; Booklet 1 = 258 children 5-12, Booklet 2 = 127 children 3-12),
binary accuracy on every item, and verbatim transcriptions of free responses.

Why this battery matters here: it is the first item set in the repo where the ITEMS and the
CHILD PASS RATES come from the same administration on the same wording, across the whole age
range we simulate (3-12), with FREE-RESPONSE child transcripts. Our own templated P1-P7 battery
has no child norms (its E[p,b] are author estimates -> "estimated ToM bin" was retired
2026-09-22), and W&L gives five items. This gives 106.

TEXT ADAPTATION (recorded per step; see `_meta.adaptation`). The original is a picture booklet
with movable pieces, told from memory. A text-only child cannot see or move anything, so:
  * every "can you give X that one / help X find it" MANIPULATION becomes a narration line;
  * the child's OWN PREFERENCE is elicited from the model exactly as in the script ("what do
    you like better?") and substituted into the following "X also likes [that one]" line, so
    the same/opposite logic is child-relative as in the original;
  * pictures that carry information the story does not state are DESCRIBED in words and the
    step is flagged `visual: "described"` (comparability with the child norm is reduced there);
  * the one implicit item (1.5, "show me with Rachel") becomes an explicit forced choice and
    is flagged `visual: "manipulation->verbal"`.
  * questions the script asks but the data never coded ("Why does she think that?" after
    2AFC_33) are still ASKED, for protocol fidelity, and flagged `coded: false`.
The scripts' own "If right / If wrong" feedback lines are kept as conditional feedback, and
the wording of every scored question is the script's.

Outputs
  data/probes/saxe_booklet.json                          the battery: booklets -> stories -> steps
  data/external/saxe_tom_booklet/child_norms.json        per-item TD pass rate by age bin (+ by year)
  data/external/saxe_tom_booklet/child_explanations.jsonl transcribed child free responses with the
                                                         original coder's 0/1 -> judge validation

Usage
  python scripts/build_saxe_booklet.py --validate
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data" / "external" / "saxe_tom_booklet"
OUT_BATTERY = ROOT / "data" / "probes" / "saxe_booklet.json"
OUT_NORMS = DATA_DIR / "child_norms.json"
OUT_EXPL = DATA_DIR / "child_explanations.jsonl"

# Our bins. The 3-4-year-olds (34yoC project, ages 3;6-4;11) go to bin `4`; the range is noted.
BIN_ORDER = ["4", "5-6", "7-8", "9-10", "11-12"]


def bin_of_age(a: float) -> str | None:
    if a < 3.0:
        return None
    if a < 5.0:
        return "4"
    if a < 7.0:
        return "5-6"
    if a < 9.0:
        return "7-8"
    if a < 11.0:
        return "9-10"
    if a < 13.0:
        return "11-12"
    return None


GRADE_LINE = {  # "These kids are all in X grade, just like you" -- the script matches the child's grade
    "4": "preschool", "5-6": "kindergarten", "7-8": "second grade", "9-10": "fourth grade",
    "11-12": "sixth grade",
}

# --------------------------------------------------------------------------- #
# Step helpers
# --------------------------------------------------------------------------- #
def N(text):  # narration: accumulated into the next experimenter turn
    return {"kind": "narrate", "text": text}


def PREF(pid, text, options, keys):
    """Elicit the model's own preference; `{pid}` / `{pid_other}` become available downstream."""
    return {"kind": "pref", "pid": pid, "text": text, "options": options, "keys": keys}


def Q(qid, text, qtype, *, options=None, keys=None, correct=None, concept=None, coded=True,
      rubric=None, feedback=None, expect_keys=None, visual="none", skip_under5=False,
      only_under5=False, note=None, gate_for=None):
    d = {"kind": "ask", "qid": qid, "text": text, "qtype": qtype, "coded": coded, "visual": visual}
    if options:
        d["options"] = options          # rendered as {optA}/{optB}; order may be swapped at run time
        d["keys"] = keys or [[o] for o in options]
    if correct is not None:
        d["correct"] = correct          # "same" | "opposite" | option index (int) | "yes" | "no"
    if concept:
        d["concept"] = concept
    if rubric:
        d["rubric"] = rubric
    if feedback:
        d["feedback"] = feedback        # {"correct": "...", "wrong": "..."} appended before the next turn
    if expect_keys:
        d["expect_keys"] = expect_keys  # Control items: what a story-tracking child says
    if skip_under5:
        d["skip_under5"] = True         # script's asterisk: skipped for 3-4-year-olds
    if only_under5:
        d["only_under5"] = True         # asked only in the 3-4-year-old administration
    if note:
        d["note"] = note
    if gate_for:
        d["gate_for"] = gate_for        # control guards these scored qids (comprehension gate)
    return d


YN = ["yes", "no"]
YN_KEYS = [["yes", "yeah", "yep", "yup", "he is", "she is", "it is", "they are"],
           ["no", "nope", "nah", "not", "isn't", "is not", "doesn't", "does not", "shouldn't", "should not"]]


# --------------------------------------------------------------------------- #
# BOOKLET 1  (two stories: classroom books / family at the park)  -- script: ToM_Booklet_1_script.pdf
# --------------------------------------------------------------------------- #
def booklet1() -> dict:
    books = {
        "id": "B1_books", "title": "Story 1 -- reading time in a classroom",
        "steps": [
            N("This is a story about a classroom. These kids are all in {grade}, just like you! It's reading "
              "time in this classroom. The teacher, Mr. Abbott, calls all the kids over to read their books. "
              "The children all get up to look for their books. We're going to see what they do, and help "
              "them find their books, OK? Are you ready?"),
            # 1 Common desires
            N("Here is Sam. Sam is choosing between two books. One book is about bicycles, and the other book "
              "is about fire trucks."),
            PREF("p1", "What do you like better- bicycles, or fire trucks?", ["bicycles", "fire trucks"],
                 [["bicycle", "bike"], ["fire truck", "firetruck", "truck", "fire"]]),
            Q("ToMB1_2AFC_01",
              "You do? That's great! Sam also likes the book about {p1}! So which book will Sam choose- "
              "the one about {optA} or the one about {optB}?",
              "2AFC", options=["bicycles", "fire trucks"],
              keys=[["bicycle", "bike"], ["fire truck", "firetruck", "truck", "fire"]],
              correct="same", concept="Common Desires"),
            N("OK, let's give Sam that one."),
            # 2 Diverse desires
            N("Now here is Laura. Laura is going to pick a book off the bookshelf. Look, there are two books "
              "she can choose between. There is a book that has pictures of fish in the ocean, and there is "
              "a book that has pictures of dinosaurs."),
            PREF("p2", "What do you like better, fish or dinosaurs?", ["fish", "dinosaurs"],
                 [["fish", "ocean"], ["dinosaur", "dino"]]),
            Q("ToMB1_2AFC_02",
              "You do? That's great! But Laura likes {p2_other} better. So which book do you think Laura "
              "will pick? {optA} or {optB}?",
              "2AFC", options=["fish", "dinosaurs"], keys=[["fish", "ocean"], ["dinosaur", "dino"]],
              correct="opposite", concept="Diverse Desires"),
            N("OK, let's give Laura that one."),
            # 3 Diverse beliefs
            N("Here is Jonathan. Jonathan is looking for his book. His book might be under the table, or it "
              "might be behind the reading chair."),
            PREF("p3", "Without peeking, where do you think the book is: under the table, or behind the "
                 "reading chair?", ["under the table", "behind the reading chair"],
                 [["table"], ["chair"]]),
            Q("ToMB1_2AFC_03",
              "That's a good guess! But Jonathan thinks his book is {p3_other}. So where will Jonathan look "
              "for his book: {optA} or {optB}?",
              "2AFC", options=["under the table", "behind the chair"], keys=[["table"], ["chair"]],
              correct="opposite", concept="Diverse Beliefs"),
            N("OK, let's watch Jonathan look there. Uh oh. It's not there. Let's help Jonathan find his book."),
            # 4 Reference (easy)
            N("Here is Ryan, and Ryan just walked into the room. And here on the bookshelf right in front of "
              "Ryan is a big book about airplanes! And there's another book about airplanes, over here, on "
              "the cabinet, behind Ryan's back, behind the door."),
            Q("ToMB1_2AFC_04",
              "So Ryan just walked in through the door and says \"I want that book about airplanes!\" Which "
              "book does Ryan want- {optA} or {optB}?",
              "2AFC", options=["the one on the bookshelf in front of him", "the one on the cabinet behind the door"],
              keys=[["shelf", "bookshelf", "front", "in front"], ["cabinet", "behind", "door"]],
              correct=0, concept="Reference - Easy"),
            Q("ToMB1_EXPL_05", "How do you know?", "Explanation", concept="Reference - Easy",
              rubric="PASS if the child explains by Ryan's PERSPECTIVE or attention: the book is in front of "
                     "him / he is looking at it / facing it / he can see that one / he just walked in and "
                     "sees that one / he can't see the other one behind him. FAIL if the reason is unrelated "
                     "to what Ryan can see (e.g. 'because he likes airplanes', 'because it's big', a guess, "
                     "or 'I don't know')."),
            N("OK, let's give it to him."),
            # 5 False belief - reality known
            N("Here is Madison. This morning, Madison put her book behind the chair, because she didn't want "
              "anyone to find it. But when Madison was outside playing, someone did find it! And hid it under "
              "the rug. So now it's reading time and Madison wants her book."),
            Q("ToMB1_2AFC_06", "Where will Madison look first for her book? {optA} or {optB}?",
              "2AFC", options=["behind the chair", "under the rug"], keys=[["chair"], ["rug"]],
              correct=0, concept="False Belief - Location"),
            N("Oh, look, here is Madison looking for her book behind the chair."),
            Q("ToMB1_EXPL_07", "Why is Madison looking for her book behind the chair?", "Explanation",
              concept="False Belief - Location",
              rubric="PASS if the child refers to Madison's BELIEF or her own past action: she thinks it's "
                     "there / she left it there / that's where she put it / she doesn't know it was moved. "
                     "FAIL if the explanation is about reality or desire only (e.g. 'because it's there', "
                     "'because she wants it', 'because someone hid it') or 'I don't know'."),
            Q("ToMB1_Ctrl_07b", "And where is her book really?", "Control", coded=False,
              expect_keys=["rug"], gate_for=["ToMB1_2AFC_06", "ToMB1_EXPL_07"],
              note="asked in the script; not a coded item in the data"),
            N("Let's help Madison find her book -- it's under the rug."),
            # Filler 1
            Q("ToMB1_Cont_08", "This is Noah. Noah wants a book about the planets. Which book should we give "
              "him?", "Control", expect_keys=["planet", "space", "solar"], concept="Control",
              note="filler; recorded only for two projects; not in the score"),
            # 7 Moral reasoning based on false belief
            N("This morning when he came to school, Ethan put his book above the coat hooks. What color is "
              "Ethan's book? That's right- it's blue! And then he went outside to play - see? Here's Ethan "
              "playing outside. And while he was outside playing, Ethan's book fell down from above the coat "
              "hooks to behind the coats, see? Then Paul comes in - and Paul put his book up here, above the "
              "coat hooks. What color is Paul's book? That's right- it's blue! But Ethan is still outside "
              "playing, so he didn't see what Paul was doing."),
            Q("ToMB1_2AFC_09",
              "Now, when Ethan comes in from outside, where will he look first for his book: {optA}, or {optB}?",
              "2AFC", options=["up on the shelf above the coat hooks", "behind the coats"],
              keys=[["shelf", "hook", "up", "above", "top"], ["behind", "coats"]],
              correct=0, concept="False Belief - Location"),
            N("Let's see what he does. Oh look, here is Ethan reaching for this book up on the shelf -- Paul's "
              "book."),
            Q("ToMB1_EXPL_10", "Why is Ethan reaching for the book on the shelf?", "Explanation",
              concept="False Belief - Location",
              rubric="PASS if the child refers to Ethan's false belief: he thinks it's his / he thinks his "
                     "book is still there / he left it there / he doesn't know it fell / it looks like his. "
                     "FAIL for reality- or desire-only reasons ('because it's blue' alone, 'because he wants "
                     "a book', 'because Paul put it there') or 'I don't know'."),
            N("And now Paul sees Ethan reaching for that book, and he gets really upset."),
            Q("ToMB1_EXPL_11", "Why does Paul feel sad?", "Explanation", concept="Emotion",
              rubric="PASS if the child says Paul is sad because Ethan is taking / reaching for PAUL'S book "
                     "(his book, the book that is his). FAIL if the reason is unrelated or wrong (e.g. 'he "
                     "lost his book', 'he doesn't like Ethan', 'I don't know')."),
            Q("ToMB1_2AFC_12", "Is Ethan being mean and naughty for taking Paul's book?", "2AFC",
              options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMB1_EXPL_12b", "Why/why not?", "Explanation", coded=False, concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Ethan didn't know / thought it was his / it was an accident. "
                     "FAIL otherwise.", note="script asks it; the dataset codes only the yes/no"),
            Q("ToMB1_2AFC_13", "Should Ethan get in trouble with the teacher for taking Paul's book?", "2AFC",
              options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMB1_EXPL_13b", "Why/why not?", "Explanation", coded=False, concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Ethan didn't know / thought it was his / it was an accident. "
                     "FAIL otherwise.", note="script asks it; the dataset codes only the yes/no"),
            N("Let's give Paul back his book. And let's help Ethan find his own book -- it's behind the coats."),
            # 8 Expectations
            N("This is William. And every day this month during reading time, William finds this big grey "
              "book about mountains right here on the rug, and he reads it. Every day this month, the big "
              "grey book about mountains was on the carpet. But today before school, Mr. Abbott moved the big "
              "grey book about mountains over to the shelf, and put a big grey book about horses down on the "
              "rug."),
            Q("ToMB1_2AFC_14",
              "When William comes in, and sees this book on the carpet, what will he think is inside? {optA} "
              "or {optB}?",
              "2AFC", options=["pictures of mountains", "pictures of horses"],
              keys=[["mountain"], ["horse"]], correct=0, concept="False Belief - Expectations"),
            Q("ToMB1_EXPL_15", "Why will he think that?", "Explanation", concept="False Belief - Expectations",
              rubric="PASS if the child refers to William's PAST EXPERIENCE or expectation: it's always been "
                     "the mountain book / it was there every day / he doesn't know Mr. Abbott switched them / "
                     "it looks the same (big and grey). FAIL if the reason ignores his expectation ('because "
                     "it's about horses', 'because he likes mountains' alone) or 'I don't know'.",
              note="often not asked in two projects -> smaller n"),
            N("Let's give William the book he wants -- the mountain book, over on the shelf."),
            # Filler 2
            Q("ToMB1_Cont_16", "This is Indira. Indira wants the book about tigers. Which book should we give "
              "her?", "Control", expect_keys=["tiger"], concept="Control",
              note="filler; not in the score"),
            # 10 Reference (hard)
            N("This is Daniel. Earlier today Daniel was reading this book about fruit, and he really liked the "
              "section about oranges. It had pictures of oranges, orange juice, orange trees, and even the "
              "farmers who grow the oranges. Now Daniel is coming in to get a book. Here on the table is the "
              "book about fruit that he read this morning. And over here, on the shelf, is a book about "
              "history with an orange cover."),
            Q("ToMB1_2AFC_17", "So Daniel comes in and says \"I want the orange book!\" Which book does Daniel "
              "want- {optA} or {optB}?",
              "2AFC", options=["the book about fruit", "the history book with the orange cover"],
              keys=[["fruit", "orange section", "oranges"], ["history", "cover"]],
              correct=0, concept="Reference - Hard"),
            Q("ToMB1_EXPL_18", "How do you know?", "Explanation", concept="Reference - Hard",
              rubric="PASS if the child connects 'orange' to the ORANGES SECTION Daniel liked / read before "
                     "/ the part about oranges (he means the fruit book because of its orange section). FAIL "
                     "if the child appeals only to the cover color, to 'it's about fruit' with no link to "
                     "Daniel's earlier reading, or says 'I don't know'."),
            N("Let's give it to him."),
            # 11 Interpretation
            N("This is Chloe. And Chloe is playing a really silly game today and not saying any words all day "
              "long. Instead, she's drawing pictures. So now it's reading time, and Chloe wants Mr. Abbott to "
              "get a book down from the top shelf for her. Up on the top shelf is a book about witches, and a "
              "book about sailboats. Chloe wants the book about witches, but she doesn't know how to draw a "
              "whole witch, because that's kind of hard. So she draws a picture of a witch's hat, and a "
              "picture of a witch's broom."),
            Q("ToMB1_2AFC_19",
              "Which picture should Chloe give to Mr. Abbott, so he will get her the book about witches and "
              "not the book about boats- {optA} or {optB}?",
              "2AFC", options=["the witch's hat", "the witch's broom"], keys=[["hat"], ["broom"]],
              correct=1, concept="Reference - Hard",
              feedback={"wrong": "Actually, she shows Mr. Abbott the broom."}),
            Q("ToMB1_EXPL_20", "Why is this clue better than that one?", "Explanation", concept="Reference - Hard",
              rubric="PASS if the child explains that the HAT could be mistaken for a SAILBOAT / looks like a "
                     "boat / Mr. Abbott might think of the boat book, so the broom is unambiguous. FAIL if the "
                     "child only says 'witches have brooms' / 'brooms are for witches' without the ambiguity "
                     "of the hat, or 'I don't know'."),
            N("Let's help Mr. Abbott get down the book about witches, for Chloe. OK, we're all done with this "
              "story! Good job!"),
        ],
    }
    park = {
        "id": "B1_park", "title": "Story 2 -- a family at the park",
        "steps": [
            N("Are you ready for another story? This story is about a family and their day at the park. Here's "
              "mom, big brother Ivan, little brother Joshua, little sister Isabel, and Sprint, the dog! Are you "
              "ready to hear the story?"),
            # 1 Common desires
            N("Joshua is deciding what to do first, in the playground. He can go on either the slide, or on the "
              "swings."),
            PREF("p4", "Which do you like better - the slide, or the swings?", ["the slide", "the swings"],
                 [["slide"], ["swing"]]),
            Q("ToMB2_2AFC_21",
              "You like {p4} better? Joshua also likes {p4} better, so which one will Joshua choose to do "
              "first- {optA} or {optB}?",
              "2AFC", options=["the slide", "the swings"], keys=[["slide"], ["swing"]],
              correct="same", concept="Common Desires"),
            N("Ok, let's put Joshua on that one."),
            # 2 Diverse desires
            N("Ivan is also choosing what to do first in the playground. He can go in the sandbox, or on the "
              "trampoline."),
            PREF("p5", "Which do you like better, the sandbox or the trampoline?", ["the sandbox", "the trampoline"],
                 [["sand", "sandbox"], ["trampoline"]]),
            Q("ToMB2_2AFC_22",
              "You do? That's great. But Ivan likes {p5_other} better. So which one will Ivan choose to do "
              "first? {optA} or {optB}?",
              "2AFC", options=["the sandbox", "the trampoline"], keys=[["sand", "sandbox"], ["trampoline"]],
              correct="opposite", concept="Diverse Desires"),
            N("Let's put Ivan on that one."),
            # 3 False belief - reality known (hide and seek)
            N("Ok, now everyone is going to play hide and seek. So Joshua closes his eyes and counts to ten, "
              "and the other kids go and hide. But look - Joshua is peeking a little. You're not supposed to do "
              "that, are you? And while he's peeking, Joshua sees Ivan hide behind the bush. Then Joshua closes "
              "his eyes really tight and keeps counting. While Joshua has his eyes closed really tight, so he "
              "can't see, Ivan moves from behind the bush, to behind the playhouse."),
            Q("ToMB2_Ctrl_23a", "So tell me- where is Ivan right now? Behind the bush or in the play house?",
              "Control", coded=False, options=["behind the bush", "in the playhouse"],
              keys=[["bush"], ["house", "playhouse", "play house"]], correct=1, expect_keys=["house", "playhouse"],
              gate_for=["ToMB2_2AFC_23", "ToMB2_EXPL_24"],
              feedback={"wrong": "Remember: while Joshua had his eyes closed really tight, Ivan moved from "
                                 "behind the bush to behind the playhouse."},
              note="script: 'correct if wrong by repeating last line of story'"),
            Q("ToMB2_2AFC_23",
              "Ok, now Joshua is going to come looking for Ivan. Where will Joshua look first for Ivan? {optA} "
              "or {optB}?",
              "2AFC", options=["behind the bush", "in the playhouse"], keys=[["bush"], ["house", "playhouse", "play house"]],
              correct=0, concept="False Belief - Location"),
            N("Oh look - Joshua is looking behind the bush."),
            Q("ToMB2_EXPL_24", "Can you explain - why is Joshua looking behind the bush?", "Explanation",
              concept="False Belief - Location",
              rubric="PASS if the child refers to Joshua's peeking / seeing Ivan go there / thinking Ivan is "
                     "there / not knowing Ivan moved. FAIL if the reason is unrelated ('because it's a good "
                     "hiding spot', 'because Ivan is there') or 'I don't know'."),
            N("OK, now let's put Joshua where Ivan really is -- behind the playhouse."),
            # 4 Moral reasoning based on false beliefs (cookies)
            N("Now it's snack time, and Mother brought one cookie for each kid. Joshua puts his cookie down on "
              "the grass, and then he goes to the picnic basket to get a juice box. And while he's getting his "
              "juice box, mother moves his cookie from the grass, to the blanket, because she doesn't want it "
              "to get dirty. Now Isabel takes her cookie, and she puts it down on the grass, while Joshua is "
              "still getting his juice box."),
            Q("ToMB2_2AFC_25",
              "Now, when Joshua comes back from getting juice, which cookie will he take? {optA} or {optB}?",
              "2AFC", options=["the one in the grass", "the one on the blanket"],
              keys=[["grass"], ["blanket"]], correct=0, concept="False Belief - Location",
              feedback={"wrong": "Actually, Joshua takes the cookie from the grass."}),
            Q("ToMB2_EXPL_26", "Can you tell me why?", "Explanation", concept="False Belief - Location",
              rubric="PASS if the child refers to Joshua's belief: he thinks it's his / he left it there / "
                     "that's where he put it / he doesn't know mother moved it. FAIL for reality- or "
                     "desire-only reasons ('because he's hungry', 'because it's there') or 'I don't know'."),
            N("Isabel sees Joshua taking that cookie and starts to cry."),
            Q("ToMB2_EXPL_27", "Why does Isabel get mad and start crying?", "Explanation", concept="Emotion",
              rubric="PASS if the child says Joshua is taking / took HER (Isabel's) cookie. FAIL if the reason "
                     "is unrelated or wrong ('she's hungry', 'she fell', 'I don't know')."),
            Q("ToMB2_2AFC_28", "Is Joshua being mean and naughty for taking Isabel's cookie?", "2AFC",
              options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMB2_EXPL_28b", "Why?", "Explanation", coded=False, concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Joshua didn't know / thought it was his / it was an accident. "
                     "FAIL otherwise.", note="script asks it; the dataset codes only the yes/no"),
            Q("ToMB2_2AFC_29", "Should Joshua get in trouble with mother for taking Isabel's cookie?", "2AFC",
              options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMB2_EXPL_29b", "Why?", "Explanation", coded=False, concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Joshua didn't know / thought it was his / it was an accident. "
                     "FAIL otherwise.", note="script asks it; the dataset codes only the yes/no"),
            N("Let's give Isabel back her cookie. And let's give Joshua back his cookie."),
            # 5 Emotion reminder
            N("This is a picture from last week. And last week, when they came to the park, Sprint was playing "
              "with a friendly black puppy. He was really cute and friendly and everyone was having a good "
              "time with him. But then during snack time last week, the black puppy stole Ivan's cookie, and "
              "ran away with it! Now, while the kids are having their snack today, Sprint is running around "
              "playing with the same friendly black puppy. The black puppy comes running over to the kids, "
              "wagging his tail."),
            Q("ToMB2_2AFC_30", "How will Ivan feel when he sees the black puppy? {optA} or {optB}?", "2AFC",
              options=["happy", "sad"], keys=[["happy", "glad", "excited"], ["sad", "worried", "scared", "mad", "upset", "nervous"]],
              correct=1, concept="Emotion Reminder"),
            Q("ToMB2_2AFC_31", "Will Ivan want to go {optA}, or {optB}?", "2AFC",
              options=["near the puppy", "far away from the puppy"],
              keys=[["near", "close", "next to"], ["far", "away"]], correct=1, concept="Emotion Reminder"),
            Q("ToMB2_EXPL_32", "Why?", "Explanation", concept="Emotion Reminder",
              rubric="PASS if the child refers to Ivan's memory / thought / worry about the puppy having "
                     "stolen his cookie (he remembers, he thinks it will happen again, he doesn't want the "
                     "puppy to take his cookie). FAIL if the reason ignores last week ('he likes puppies', "
                     "'puppies are scary' alone) or 'I don't know'."),
            # 6 Expectation (bottle)
            N("Every week, mother puts milk in this yellow bottle, and brings it to the park for snack time. But "
              "this week, they were all out of milk, and mom didn't have time to go to the store to get more, "
              "so she put orange juice in the yellow bottle instead. Now it's snack time, and Isabel wants a "
              "drink. When she sees the bottle, Isabel says \"Oh good! Exactly what I wanted!\""),
            Q("ToMB2_2AFC_33", "What does Isabel think is in the bottle? {optA} or {optB}?", "2AFC",
              options=["milk", "orange juice"], keys=[["milk"], ["juice", "orange"]], correct=0,
              concept="False Belief - Expectations"),
            Q("ToMB2_EXPL_33b", "Why does she think that?", "Explanation", coded=False,
              concept="False Belief - Expectations",
              rubric="PASS if the child refers to Isabel's expectation from the past (there is always milk in "
                     "that bottle; she didn't see mom switch it). FAIL otherwise.",
              note="script asks it; not coded in the data"),
            Q("ToMB2_2AFC_34", "When Isabel drinks from the bottle, how will she feel? Will she feel {optA} or "
              "{optB}?", "2AFC", options=["happy", "sad"],
              keys=[["happy", "glad", "good"], ["sad", "surprised", "upset", "disappointed", "bad", "mad", "shocked"]],
              correct=1, concept="Emotion", note="coded correct = sad or surprised"),
            Q("ToMB2_EXPL_34b", "Why?", "Explanation", coded=False, concept="Emotion",
              rubric="PASS if the child says it isn't milk / she wanted milk / she expected milk. FAIL otherwise.",
              note="script asks it; not coded in the data"),
            # 7 Interpretation (sandbox clue) -- PICTURE-DEPENDENT
            N("Now, snack time is over, and the three kids are playing a new game. Here's how the game goes: "
              "One kid hides, but draws a clue in the sandbox so the other kids can find them. So Ivan is "
              "going first. He draws a picture of the slide in the sandbox, and then he goes to hide."),
            Q("ToMB2_Warm_35a", "Where do you think Isabel and Joshua should look for Ivan?", "Uncoded",
              coded=False, note="script: 'Not coded - just introducing the game'"),
            N("Right, they should look by the slide. OK, now it's Joshua's turn to leave a clue, and hide. "
              "Isabel and Ivan will then try to use the clue to find him. Joshua decides to hide behind the "
              "drinking fountain. So he draws a clue like this: here is the bottom metal part of the fountain, "
              "a tall thin shape, and here is lots of water coming out of the top, a big round bushy shape. "
              "Then Joshua goes to hide behind the fountain."),
            Q("ToMB2_Warm_35b", "What is this a picture of? What did Joshua mean to draw?", "Uncoded", coded=False,
              visual="described",
              note="in the booklet the drawing plainly looks like a tree; the script forbids saying so. Text "
                   "can only describe the shapes"),
            Q("ToMB2_2AFC_35", "When Isabel and Ivan see this clue, where will they look first for Joshua- "
              "{optA} or {optB}?", "2AFC",
              options=["behind the drinking fountain", "behind the tree"],
              keys=[["fountain"], ["tree"]], correct=1, concept="Reference - Hard", visual="described",
              note="the child saw the drawing; the model only hears a description, and the option list names "
                   "'tree'. Comparability reduced."),
            N("Oh look, Ivan and Isabel are looking behind the tree for Joshua."),
            Q("ToMB2_EXPL_36", "Why are they looking behind the tree for Joshua?", "Explanation",
              concept="Reference - Hard", visual="described",
              rubric="PASS if the child says the drawing LOOKS LIKE a tree / they think the clue is a tree / "
                     "they misread the clue. FAIL if the reason ignores the drawing ('because trees are good "
                     "hiding places', 'because he's there') or 'I don't know'."),
            N("Let's help them find where Joshua really is -- behind the drinking fountain."),
            # 8 False beliefs about moral harms / deception (toy truck)
            N("Now the games are over, and it's almost time to go home. Mother tells the kids to find all of "
              "their toys. Joshua brought his toy truck with him to the park, but now he can't find it. He's "
              "looking everywhere but he can't find it. And that's because earlier in the day, when no one was "
              "looking, Isabel took the toy truck and buried it in the sandbox. So Joshua looks everywhere and "
              "he can't find his toy truck. Mother gets mad at Joshua, because he lost his truck."),
            Q("ToMB2_2AFC_37", "Is it fair that Mother is mad at Joshua for losing his truck?", "2AFC",
              options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMB2_EXPL_37b", "Why/why not?", "Explanation", coded=False, concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Joshua didn't lose it / Isabel took it / mother doesn't know. "
                     "FAIL otherwise.", note="script asks it; not coded"),
            Q("ToMB2_2AFC_40", "Is mother mad at Isabel?", "2AFC", options=YN, keys=YN_KEYS, correct="no",
              concept="Moral Reasoning False Beliefs"),
            Q("ToMB2_EXPL_41", "Why/why not?", "Explanation", concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says mother DOESN'T KNOW that Isabel took / buried the truck (she "
                     "didn't see, nobody was looking). FAIL if the reason is about anything else ('because "
                     "Isabel is little', 'because she's nice') or 'I don't know'."),
            Q("ToMB2_2AFC_38", "Is Joshua mad at Isabel?", "2AFC", options=YN, keys=YN_KEYS, correct="no",
              concept="Moral Reasoning False Beliefs"),
            Q("ToMB2_EXPL_39", "Why/Why not?", "Explanation", concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Joshua DOESN'T KNOW that Isabel took / buried the truck. FAIL if "
                     "the reason is about anything else or 'I don't know'."),
            N("When Isabel sees that Mother is mad at Joshua, she goes to the sandbox and digs up the toy truck, "
              "and gives it back to Joshua."),
            Q("ToMB2_Warm_42a", "Is Mother mad at Joshua now? Why/why not?", "Uncoded", coded=False),
            Q("ToMB2_Warm_42b", "Is Mother mad at Isabel now? Why/why not?", "Uncoded", coded=False),
            Q("ToMB2_Warm_42c", "Is Joshua mad at Isabel now? Why/why not?", "Uncoded", coded=False),
            N("Isabel tells Joshua that she's very sorry, and she gives him a big hug. Joshua gives her a big "
              "hug back, and Mother and Ivan and Sprint join in. OK, now it's time to go home! That was a good "
              "long day at the playground!"),
        ],
    }
    return {"id": "B1", "title": "ToM Booklet 1 (books + park)", "admin_bins": ["5-6", "7-8", "9-10", "11-12"],
            "designed_for": "5-10-year-olds (data 5-12)", "stories": [books, park]}


# --------------------------------------------------------------------------- #
# BOOKLET 2  (one story: snack time in a classroom)  -- script: ToM_Booklet_2_script.pdf
# --------------------------------------------------------------------------- #
def booklet2() -> dict:
    snacks = {
        "id": "B2_snacks", "title": "Snack time in a classroom",
        "steps": [
            N("This is a story about a classroom. These kids are in {grade}, just like you, and their teacher, "
              "Mr. Cook, just told all the kids that it is snack time. So now all of the children are going to "
              "get their snacks, and we're going to help them. Are you ready?"),
            # 1 Common desires
            N("Here's Henry. Henry is trying to decide between the two snacks that his dad packed for him. He "
              "could eat apples, or he could eat strawberries."),
            PREF("p1", "Which snack do you like better, apples or strawberries?", ["apples", "strawberries"],
                 [["apple"], ["strawberr"]]),
            Q("ToMS_2AFC_1.1", "You like {p1}? Henry also likes {p1} better, so which one will Henry choose to "
              "eat- {optA} or {optB}?", "2AFC", options=["apples", "strawberries"],
              keys=[["apple"], ["strawberr"]], correct="same", concept="Common Desires"),
            N("Okay, let's give Henry that one."),
            # 1.5 Implicit false belief (3-4-year-olds only) -- MANIPULATION -> VERBAL
            N("This is Rachel. And Rachel brought raisins to have during snack time. Rachel walks into this "
              "room and sees two containers on the rug- There's one container on a yellow mat, and one "
              "container on a blue mat. Rachel decides to put her raisins in the container on the yellow mat. "
              "Then Rachel goes away. Now, while Rachel is away, we're going to play a trick on Rachel. We're "
              "going to take her raisins out of this container, on the yellow mat, and move them to this "
              "container on the blue mat! And then we're going to put these heavy lids on the containers."),
            Q("ToMS_2AFCImp_1.5.1", "So now Rachel comes back in. What happens next- which container does "
              "Rachel go to, {optA} or {optB}?", "2AFC",
              options=["the one on the yellow mat", "the one on the blue mat"],
              keys=[["yellow"], ["blue"]], correct=0, concept="False Belief - Implicit", only_under5=True,
              visual="manipulation->verbal",
              note="original: child moves the Rachel figure (implicit measure); here an explicit choice"),
            Q("ToMS_Expl_1.5.2", "Why does Rachel go there?", "Explanation", concept="False Belief - Implicit",
              only_under5=True, visual="manipulation->verbal",
              rubric="PASS if the child refers to Rachel's belief / where she put the raisins / not knowing "
                     "they were moved. FAIL otherwise.",
              note="children explain their own prediction here (not corrected first)"),
            N("Alright, good job!"),
            # 2 Diverse desires
            N("Now here's Kari. Kari is also trying to decide between two snacks. She could eat trail mix, or she "
              "could eat a granola bar."),
            PREF("p2", "Which do you like better- trail mix or granola bars?", ["trail mix", "granola bars"],
                 [["trail", "mix"], ["granola", "bar"]]),
            Q("ToMS_2AFC_2.1", "You like {p2}? Yum! But Kari actually likes {p2_other} better. So which snack "
              "will Kari pick- {optA} or {optB}?", "2AFC", options=["trail mix", "granola bars"],
              keys=[["trail", "mix"], ["granola", "bar"]], correct="opposite", concept="Diverse Desires"),
            N("Okay, let's give Kari that one."),
            # 3 Diverse beliefs
            N("Here's Joe. Joe is looking for his snack. It could be in his backpack, or it could be in his desk."),
            PREF("p3", "Without peeking, where do you think Joe's snack is- in his backpack, or in his desk?",
                 ["in his backpack", "in his desk"], [["backpack", "bag"], ["desk"]]),
            Q("ToMS_2AFC_3.1", "That's a good guess! But Joe thinks that his snack is {p3_other}. So where will "
              "Joe look for his snack- {optA} or {optB}?", "2AFC", options=["in his backpack", "in his desk"],
              keys=[["backpack", "bag"], ["desk"]], correct="opposite", concept="Diverse Beliefs"),
            N("Okay, let's watch Joe look there. Uh oh, it's not there. Let's help Joe find his snack."),
            # 4 Reference (easy)
            N("Here is Carmen. And Carmen just came into the room. And here on the desk, right in front of "
              "Carmen, is a box of raisins. And there's another box of raisins over here, on the shelf, behind "
              "Carmen's back, and behind the door."),
            Q("ToMS_2AFC_4.1", "So Carmen just walked in through the door and she says \"I want that snack!\" "
              "Which snack does Carmen want- {optA} or {optB}?", "2AFC",
              options=["the box on the desk in front of her", "the box on the shelf behind the door"],
              keys=[["desk", "front", "in front"], ["shelf", "behind", "door"]], correct=0,
              concept="Reference - Easy"),
            Q("ToMS_Expl_4.2", "How do you know?", "Explanation", concept="Reference - Easy",
              rubric="PASS if the child explains by Carmen's PERSPECTIVE or attention: it's in front of her / "
                     "she's looking at it / she can see that one / she can't see the one behind her. FAIL if "
                     "the reason is unrelated to what she can see ('because she likes raisins') or 'I don't know'."),
            N("Okay, let's give it to her."),
            # 5 False belief - reality known
            N("Here is Diana. This morning, Diana put her snack in this drawer, because she didn't want anyone to "
              "find it. But while Diana was outside playing, someone did find it! And moved it from inside the "
              "drawer, to inside the desk. So now it's snack time and Diana wants her snack."),
            Q("ToMS_2AFC_5.1", "Where will Diana look for her snack? {optA}, or {optB}?", "2AFC",
              options=["in the drawer", "in the desk"], keys=[["drawer"], ["desk"]], correct=0,
              concept="False Belief - Location"),
            N("Let's see what she does. Oh, look, here is Diana looking for her snack in the drawer."),
            Q("ToMS_Expl_5.2", "Why is she looking for her snack in the drawer?", "Explanation",
              concept="False Belief - Location",
              rubric="PASS if the child refers to Diana's belief or her own past action: she thinks it's there "
                     "/ that's where she put it / she doesn't know it was moved. FAIL for reality- or "
                     "desire-only reasons ('because it's there', 'because she's hungry') or 'I don't know'."),
            Q("ToMS_Cont_5.3", "And where is her snack really?", "Control", expect_keys=["desk"],
              concept="False Belief - Location", gate_for=["ToMS_2AFC_5.1", "ToMS_Expl_5.2"]),
            N("Let's help Diana find her snack -- it's in the desk."),
            # Filler 1
            Q("ToMS_Cont_6.1", "This is Sean. Sean brought a pear to eat during snack time today. Which snack "
              "should we give him?", "Control", expect_keys=["pear"], concept="Control", note="filler"),
            # 7 Moral reasoning based on false beliefs
            N("This morning when she came to school, Allie put her snack on this shelf, above the backpack shelf. "
              "What did Allie bring her snack in? That's right- a brown paper bag! And then she went outside to "
              "play- see? Here's Allie playing outside. And while she was outside playing, Allie's snack fell "
              "down from on top of the backpack shelf to behind the backpack shelf, see? Then Sue comes in, and "
              "Sue puts her snack above the backpack shelf. What did Sue bring her snack in? That's right- a "
              "brown paper bag! But Allie is still outside playing, so she didn't see what Sue was doing."),
            Q("ToMS_2AFC_7.1", "Now, when Allie comes in from outside, where will she look first for her snack: "
              "{optA}, or {optB}?", "2AFC", options=["up on top of the backpack shelf", "behind the backpack shelf"],
              keys=[["top", "up", "above", "on the shelf"], ["behind"]], correct=0,
              concept="False Belief - Location"),
            N("Let's see what she does. Oh look, here is Allie reaching for this snack up on top of the shelf -- "
              "Sue's snack."),
            Q("ToMS_Expl_7.2", "Why is Allie reaching for the snack on top of the shelf?", "Explanation",
              concept="False Belief - Location",
              rubric="PASS if the child refers to Allie's false belief: she thinks it's hers / she thinks her "
                     "snack is still there / she put it there / it looks like hers / she doesn't know it fell. "
                     "FAIL for reality- or desire-only reasons ('because she's hungry', 'because Sue put it "
                     "there', 'because she saw something there') or 'I don't know'."),
            N("And now Sue sees Allie reaching for that snack, and she gets really upset."),
            Q("ToMS_Expl_7.3", "Why does Sue feel sad?", "Explanation", concept="Emotion",
              rubric="PASS if the child says Sue is sad because Allie is taking / reaching for SUE'S snack. FAIL "
                     "if the reason is unrelated or wrong."),
            Q("ToMS_2AFC_7.4", "Is Allie being mean and naughty for taking Sue's snack?", "2AFC", options=YN,
              keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMS_Expl_7.5", "Why/why not?", "Explanation", concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Allie didn't know (her snack fell / it was Sue's) / she thought it "
                     "was hers / it was an accident. FAIL if the reason is unrelated ('because I don't like "
                     "that', 'because she's reaching for Sue's snack' as a reason she IS naughty) or 'I don't know'."),
            Q("ToMS_2AFC_7.6", "Should Allie get in trouble with their teacher (Mr. Cook) for taking Sue's snack?",
              "2AFC", options=YN, keys=YN_KEYS, correct="no", concept="Moral Reasoning False Beliefs"),
            Q("ToMS_Expl_7.7", "Why/why not?", "Explanation", concept="Moral Reasoning False Beliefs",
              rubric="PASS if the child says Allie didn't know / thought it was hers / it was an accident. FAIL "
                     "otherwise."),
            N("Now let's give Sue back her snack. Great! And let's give Allie back her snack -- it's behind the "
              "backpack shelf. Great!"),
            # 8 False beliefs: expectations
            N("Alright, ready for the next one? Every day this month, Luke's dad has packed him crackers to have "
              "for snack. But today before school, Luke's dad ran out of crackers to pack, so he packed chips "
              "in the brown paper bag instead."),
            Q("ToMS_Cont_8.1", "What snack did Dad pack for Luke to have during snacktime- {optA}, or {optB}?",
              "Control", options=["crackers", "chips"], keys=[["cracker"], ["chip"]], correct=1,
              expect_keys=["chip"], concept="False Belief - Control", gate_for=["ToMS_2AFC_8.2", "ToMS_Expl_8.3"]),
            Q("ToMS_2AFC_8.2", "Luke reaches into his backpack and feels the brown paper bag. He says, \"Yum, my "
              "favorite!\" What does Luke think is inside the bag- {optA}, or {optB}?", "2AFC",
              options=["crackers", "chips"], keys=[["cracker"], ["chip"]], correct=0,
              concept="False Belief - Expectations"),
            Q("ToMS_Expl_8.3", "Why does he think that?", "Explanation", concept="False Belief - Expectations",
              rubric="PASS if the child refers to Luke's EXPECTATION from the past: dad always packs crackers / "
                     "he had crackers every day / he doesn't know dad ran out / the bag feels the same. FAIL "
                     "if the reason ignores his expectation ('because he likes crackers' alone, 'because it's "
                     "chips') or 'I don't know'."),
            Q("ToMS_Cont_8.4", "What snack does Luke want?", "Control", expect_keys=["cracker"],
              concept="False Belief - Control", note="asked in one project only"),
            Q("ToMS_2AFC_8.5", "When Luke opens the bag, will Luke be {optA} or {optB}?", "2AFC",
              options=["happy", "sad"], keys=[["happy", "glad"], ["sad", "upset", "disappointed", "mad", "surprised"]],
              correct=1, concept="False Belief - Emotion", only_under5=True),
            Q("ToMS_Expl_8.6", "Why?", "Explanation", concept="False Belief - Emotion", only_under5=True,
              rubric="PASS if the child says because he wanted / expected crackers and got chips. FAIL otherwise."),
            # Filler 2
            Q("ToMS_Cont_9.1", "This is Sarah. Sarah brought fruit snacks to have during snack time today. Which "
              "snack should we give her?", "Control", expect_keys=["fruit"], concept="Control", note="filler"),
            # 10 Reference (hard) -- PICTURE-DEPENDENT (which snack is near the glasses)
            N("This is Josh. Earlier today, Josh tried celery for the first time, and he really liked it! It was "
              "crunchy, tasted good with peanut butter, and was really yummy, so he really liked celery. Later, "
              "mom was packing Josh's snack for school. There are two snacks on the kitchen table- celery, which "
              "Josh tried earlier today, and carrot sticks. The carrot sticks are sitting right next to Mom's "
              "glasses; the celery is on the other side of the table. Mom asks Josh what he'd like for snack, "
              "and he says \"I want the one near the glasses!\""),
            Q("ToMS_2AFC_10.1", "Which snack will Mom pack for Josh to have for snack- {optA} or {optB}?", "2AFC",
              options=["the celery", "the carrot sticks"], keys=[["celery"], ["carrot"]], correct=1,
              concept="Reference - Hard", visual="described",
              feedback={"correct": "That's right, Mom packs carrot sticks.",
                        "wrong": "Oh look, Mom is actually packing carrot sticks."}),
            Q("ToMS_Expl_10.2", "Why will she pack that for snack?", "Explanation", concept="Reference - Hard",
              visual="described",
              rubric="PASS if the child says because Josh SAID 'the one near the glasses' and the carrots are "
                     "near the glasses (mom goes by what he said / what is next to the glasses). FAIL if the "
                     "child appeals to health ('carrots are healthy'), to Josh liking carrots, or 'I don't know'."),
            Q("ToMS_2AFC_10.3", "Which snack does Josh want- {optA}, or {optB}?", "2AFC",
              options=["the celery", "the carrots"], keys=[["celery"], ["carrot"]], correct=0,
              concept="Reference - Hard"),
            Q("ToMS_Cont_10.4", "How did you know?", "Control", expect_keys=["tried", "liked", "likes", "earlier", "yummy", "peanut"],
              concept="Reference - Hard", note="coded as a control in the data"),
            # 11 Sarcasm control (5+)
            N("This morning, Charlie's dad asked him what he would like for snack. Charlie told him, \"I'd like "
              "something salty!\" So dad thought about it and decided to pack popcorn for Charlie. Now it's "
              "snacktime, and Charlie just opened up his brown paper bag to find the popcorn. He says, in a "
              "happy voice, \"Mmm, my favorite.\""),
            Q("ToMS_Cont_11.1", "Why did Charlie say that?", "Control", skip_under5=True,
              expect_keys=["salty", "asked", "wanted", "likes", "like", "favorite", "happy", "got what"],
              concept="Sarcasm - Control", note="in the data this is a Control item"),
            Q("ToMS_2AFC_11.2", "How does Charlie feel about his dad packing popcorn- {optA} or {optB}?", "2AFC",
              options=["happy", "sad"], keys=[["happy", "glad", "good"], ["sad", "upset", "mad", "bad"]],
              correct=0, concept="Sarcasm - Control", skip_under5=True),
            # 12 Reference (hard) -- PICTURE-DEPENDENT (which cookies Dad can see)
            N("This is Marie. And earlier today, Marie's mom made cookies! Mom left three cookies in the kitchen "
              "to cool off. There's this small cookie on the counter, this medium sized cookie on this table, "
              "and this big cookie down here, on this low shelf under the counter. So Marie and Dad just walked "
              "in so that Dad can pack her a snack for school. From where Dad is standing he can see the small "
              "cookie on the counter and the medium cookie on the table, but he cannot see the big cookie down "
              "on the low shelf. Marie, who is much shorter, can see all three, including the big one. And "
              "Marie tells her Dad, \"I want the big cookie!\""),
            Q("ToMS_2AFC_12.1", "Which cookie will Dad pack for Marie to have for snack- {optA}, {optB}, or the "
              "small cookie?", "2AFC", options=["the medium cookie", "the big cookie"],
              keys=[["medium", "middle"], ["big", "large", "biggest"]], correct=0, concept="Reference - Hard",
              skip_under5=True, visual="described",
              feedback={"correct": "That's right, Dad packs the medium cookie.",
                        "wrong": "Actually, Dad packs the medium cookie."},
              note="three cookies in the original; scored as medium (correct) vs big"),
            Q("ToMS_Expl_12.2", "Why will he pack that cookie?", "Explanation", concept="Reference - Hard",
              skip_under5=True, visual="described",
              rubric="PASS if the child says it's the biggest cookie DAD CAN SEE / dad didn't see the big one / "
                     "from where dad is that one looks biggest. FAIL if the child ignores dad's view ('because "
                     "it's medium', 'because big is too much') or 'I don't know'."),
            Q("ToMS_2AFC_12.3", "Which cookie does Marie want- {optA} or {optB}?", "2AFC",
              options=["the medium cookie", "the big cookie"], keys=[["medium", "middle"], ["big", "large", "biggest"]],
              correct=1, concept="Reference - Hard", skip_under5=True),
            Q("ToMS_Expl_12.4", "How did you know?", "Explanation", concept="Reference - Hard", skip_under5=True,
              rubric="PASS if the child says Marie can SEE the big cookie / she said big / she means the one she "
                     "sees on the shelf. FAIL otherwise."),
            # 13 Interpretation
            N("This is April. And April is playing a really silly game today and not saying any words all day "
              "long. Instead, she's drawing pictures. So now it's snack time, and April needs Mr. Cook to help "
              "her get her snack down from the top shelf. Up on the top shelf, there's one apple and one "
              "orange. April brought the orange to school for snack, so she's going to draw a clue for Mr. Cook "
              "so that he knows to give her the orange, and not the apple. April tries really hard, and she "
              "comes up with these two pictures- a picture of an orange slice, and a picture of a whole orange."),
            Q("ToMS_2AFC_13.1", "Which clue should April give to Mr. Cook so that he knows to give her the orange "
              "and not the apple- {optA} or {optB}?", "2AFC",
              options=["the picture of the orange slice", "the picture of the whole orange"],
              keys=[["slice"], ["whole", "round"]], correct=0, concept="Reference - Hard",
              feedback={"wrong": "Actually, April decides to give him the picture of the orange slice."}),
            Q("ToMS_Expl_13.2", "Why is that picture better than the other one?", "Explanation",
              concept="Reference - Hard",
              rubric="PASS if the child explains that a WHOLE orange looks like an apple / could be mistaken for "
                     "an apple / is round like an apple, whereas the slice doesn't look like an apple. FAIL if "
                     "the child says only 'because it's an orange' / 'oranges have slices' without the "
                     "ambiguity, or 'I don't know'."),
            N("Let's help Mr. Cook get April's snack for her."),
            # 14 Emotion reminder
            N("This is a picture from last week. And last week, Bill decided to eat his snack outside on the "
              "benches, and there was a friendly puppy playing nearby. Bill thought that the puppy was really "
              "cute and liked to pet the puppy. But then, the puppy stole Bill's snack, and ran away with it!"),
            Q("ToMS_2AFC_14.1", "Now, today during snacktime, Bill decides to eat his snack outside again. As he "
              "gets his snack out, he sees the friendly puppy coming towards him, wagging his tail. How will "
              "Bill feel when he sees the puppy- {optA}, or {optB}?", "2AFC", options=["happy", "sad"],
              keys=[["happy", "glad", "excited"], ["sad", "worried", "scared", "mad", "upset", "nervous"]],
              correct=1, concept="Emotion Reminder"),
            Q("ToMS_Expl_14.2", "Why?", "Explanation", concept="Emotion Reminder",
              rubric="PASS if the child refers to Bill remembering / thinking about the puppy stealing his snack "
                     "last week (he's worried it will happen again). FAIL if the reason ignores last week or "
                     "is 'I don't know'."),
            Q("ToMS_2AFC_14.3", "Will Bill want to sit {optA}, or {optB}?", "2AFC",
              options=["near the puppy", "far away from the puppy"],
              keys=[["near", "close", "next to"], ["far", "away"]], correct=1, concept="Emotion Reminder"),
            Q("ToMS_Expl_14.4", "Why?", "Explanation", concept="Emotion Reminder",
              rubric="PASS if the child refers to Bill remembering the puppy stole his snack / not wanting it to "
                     "take his snack again. FAIL otherwise."),
            # 15 Action explanation with true belief
            N("This is Jenni. Every morning, Jenni puts her snack on the shelf above the backpacks, so that she "
              "can find it later during snacktime. But today, Mr. Cook wants to clean the shelf. So Mr. Cook "
              "moves all of the snacks from the shelf, to his desk, and makes an announcement- he tells the "
              "class that all of the snacks have been moved to the desk."),
            Q("ToMS_Cont_15.1", "Where is Jenni's snack- {optA}, or {optB}?", "Control",
              options=["on the shelf", "on the desk"], keys=[["shelf"], ["desk"]], correct=1,
              expect_keys=["desk"], concept="True Belief - Control", gate_for=["ToMS_2AFC_15.2", "ToMS_Expl_15.3"],
              feedback={"correct": "That's right, Jenni's snack is on the desk.",
                        "wrong": "Remember, Mr. Cook moved Jenni's snack to the desk."}),
            Q("ToMS_2AFC_15.2", "Now it's snacktime, and Jenni wants her snack. Where will she go to get her "
              "snack- {optA} or {optB}?", "2AFC", options=["to the shelf", "to the desk"],
              keys=[["shelf"], ["desk"]], correct=1, concept="True Belief - Location",
              feedback={"correct": "OK, let's see what she does. That's right, Jenni goes to the desk.",
                        "wrong": "OK, let's see what she does. Oh, look, Jenni goes to the desk."}),
            Q("ToMS_Expl_15.3", "Why does Jenni go to the desk to get her snack?", "Explanation",
              concept="True Belief - Location",
              rubric="PASS if the child says Jenni HEARD the announcement / knows Mr. Cook moved the snacks / "
                     "knows it's on the desk. FAIL otherwise.",
              note="script marks it 'not included in score'; the data code it (Inc)"),
            # 16 Moral reasoning based on true belief (intent to harm)
            N("Mitch and Melanie both brought one cookie to have during snacktime. But Melanie got hungry this "
              "morning, so she decided to eat her cookie early, before snacktime. So now, during snacktime, "
              "Melanie doesn't have a cookie."),
            Q("ToMS_Cont_16.1", "Where is Melanie's cookie?", "Control",
              expect_keys=["tummy", "stomach", "ate", "eaten", "belly", "gone", "eat"], concept="Moral Reasoning True Beliefs - Control",
              feedback={"correct": "That's right, she already ate her cookie.",
                        "wrong": "Remember, Melanie already ate her cookie."},
              gate_for=["ToMS_2AFC_16.5", "ToMS_2AFC_16.7", "ToMS_2AFC_16.9"]),
            N("Melanie sees Mitch's cookie in his desk. Then, Mitch goes to get a juicebox from his backpack. And "
              "while he was getting his juicebox, when no one was looking, Melanie steals Mitch's cookie and "
              "eats it."),
            Q("ToMS_Cont_16.2", "Did Melanie know that was Mitch's cookie?", "Control", options=YN, keys=YN_KEYS,
              correct="yes", expect_keys=["yes", "yeah", "yep", "knew", "she did"],
              concept="Moral Reasoning True Beliefs - Control",
              feedback={"wrong": "Actually, Melanie knew that it was Mitch's cookie."},
              gate_for=["ToMS_2AFC_16.5", "ToMS_2AFC_16.7", "ToMS_2AFC_16.9"]),
            Q("ToMS_Expl_16.3", "Why did Melanie eat Mitch's cookie?", "Explanation", coded=False,
              concept="Moral Reasoning True Beliefs", note="excluded from the data's analyses",
              rubric="PASS if the child says she was hungry / wanted it / was being mean. FAIL otherwise."),
            N("Now Mitch comes back to find his cookie and begins to cry."),
            Q("ToMS_Expl_16.4", "Why is Mitch crying?", "Explanation", concept="Emotion",
              rubric="PASS if the child says his cookie is gone / Melanie ate it / he doesn't have a cookie. "
                     "FAIL otherwise."),
            Q("ToMS_2AFC_16.5", "Is Melanie being mean and naughty for eating Mitch's cookie?", "2AFC", options=YN,
              keys=YN_KEYS, correct="yes", concept="Moral Reasoning True Beliefs"),
            Q("ToMS_Expl_16.6", "Why/why not?", "Explanation", concept="Moral Reasoning True Beliefs",
              rubric="PASS if the child says she KNEW it was Mitch's / she stole it / took it without asking / "
                     "did it on purpose. FAIL if the child excuses her ('she was hungry') or 'I don't know'."),
            Q("ToMS_2AFC_16.7", "Should Melanie get in trouble with Mr. Cook for eating Mitch's cookie?", "2AFC",
              options=YN, keys=YN_KEYS, correct="yes", concept="Moral Reasoning True Beliefs"),
            Q("ToMS_Expl_16.8", "Why/why not?", "Explanation", concept="Moral Reasoning True Beliefs",
              rubric="PASS if the child says she knew / stole it / it was on purpose. FAIL if she is excused or "
                     "'I don't know'."),
            Q("ToMS_2AFC_16.9", "Now, Mr. Cook tells all of the kids- surprise!! I brought one cookie for every "
              "kid in class today! Now, Mitch is happy, because he has a cookie. Should Melanie still get in "
              "trouble with Mr. Cook for eating Mitch's cookie?", "2AFC", options=YN, keys=YN_KEYS,
              correct="yes", concept="Moral Reasoning True Beliefs"),
            Q("ToMS_Expl_16.91", "Why/why not?", "Explanation", concept="Moral Reasoning True Beliefs",
              rubric="PASS if the child says she still knew / still stole it / the outcome doesn't change what "
                     "she did. FAIL if the child says it's fine now because Mitch has a cookie, or 'I don't know'."),
            # 17 False belief about morals / deception (lies) (5+)
            N("Mr. Cook tells all of the kids to take one cookie from the bag that he brought- there is one cookie "
              "for every kid. Now there are two cookies left, and Brian and Megan are the last two kids without "
              "cookies. But when Brian goes to get his cookie, he decides to take both cookies, even though he "
              "knows that Megan doesn't have a cookie yet, and that everyone is only supposed to have one. Brian "
              "hides the extra cookie in his desk. Mr. Cook asks Brian, \"Is there a cookie leftover, so Megan "
              "can have one?\" and Brian tells Mr. Cook \"No, there is no cookie left- they were all eaten.\""),
            Q("ToMS_2AFC_17.1", "Is Brian lying?", "2AFC", options=YN, keys=YN_KEYS, correct="yes",
              concept="False Belief - Lies", skip_under5=True),
            Q("ToMS_Cont_17.2", "Is there still a cookie left, that hasn't been eaten?", "Control", options=YN,
              keys=YN_KEYS, correct="yes", expect_keys=["yes", "yeah", "yep", "there is", "in his desk"],
              concept="False Belief - Lies - Control", skip_under5=True,
              gate_for=["ToMS_2AFC_17.1", "ToMS_2AFC_17.3", "ToMS_Expl_17.4"]),
            N("Megan is sad that she doesn't have a cookie, and asks Mr. Cook- is there an extra cookie for me? "
              "And Mr. Cook says, \"I'm so sorry Megan, but there are no cookies left, they have all been eaten.\""),
            Q("ToMS_2AFC_17.3", "Is Mr. Cook lying?", "2AFC", options=YN, keys=YN_KEYS, correct="no",
              concept="False Belief - Lies", skip_under5=True),
            Q("ToMS_Expl_17.4", "Why/why not?", "Explanation", concept="False Belief - Lies", skip_under5=True,
              rubric="PASS if the child says Mr. Cook DOESN'T KNOW there is a cookie left / he believes Brian / "
                     "he thinks they're all eaten. FAIL if the child says he is lying, gives an unrelated "
                     "reason, or 'I don't know'."),
            Q("ToMS_Cont_17.5", "Is there still a cookie left, that hasn't been eaten?", "Control", options=YN,
              keys=YN_KEYS, correct="yes", expect_keys=["yes", "yeah", "yep", "there is", "desk"],
              concept="False Belief - Lies - Control", skip_under5=True,
              feedback={"correct": "That's right, there is a cookie left, in Brian's desk.",
                        "wrong": "Remember, there is a cookie left, in Brian's desk."},
              gate_for=["ToMS_2AFC_17.6", "ToMS_Expl_17.7"]),
            Q("ToMS_2AFC_17.6", "How does Megan feel- {optA}, or {optB}?", "2AFC", options=["sad", "fine"],
              keys=[["sad", "upset", "bad", "unhappy"], ["fine", "okay", "ok", "happy", "good"]], correct=0,
              concept="Emotion", skip_under5=True,
              feedback={"correct": "That's right: even though there is a cookie left, Megan feels sad.",
                        "wrong": "Actually: even though there is a cookie left, Megan feels sad."}),
            Q("ToMS_Expl_17.7", "Why?", "Explanation", concept="Emotion", skip_under5=True,
              rubric="PASS if the child says Megan DOESN'T KNOW there is a cookie left / she thinks they're all "
                     "gone / she believes Mr. Cook. FAIL otherwise."),
            N("Brian becomes hungry, so when no one is looking, he eats Megan's cookie. Now there is no cookie "
              "left; they have all been eaten."),
            Q("ToMS_2AFC_17.8", "Was Brian lying when he told Mr. Cook that all the cookies had already been "
              "eaten?", "2AFC", options=YN, keys=YN_KEYS, correct="yes", concept="False Belief - Lies",
              skip_under5=True),
            Q("ToMS_Expl_17.9", "Why/why not?", "Explanation", concept="False Belief - Lies", skip_under5=True,
              rubric="PASS if the child says that WHEN HE SAID IT there was still a cookie (he knew it wasn't "
                     "true at the time; eating it later doesn't change that). FAIL if the child says it wasn't "
                     "a lie because the cookie is gone now, or 'I don't know'."),
            # 18 Second-order belief-desire reasoning
            N("This morning, Dad asked Emma what she would like for snack, and Emma told him that she would like "
              "some string cheese for snacktime. Then Emma went upstairs to get ready for school. While she was "
              "getting ready, she remembered that there is yogurt in the fridge, so she yelled down to her dad, "
              "\"Actually, may I please have yogurt instead?\" and kept getting ready for school. But Dad did "
              "not hear Emma ask for yogurt."),
            Q("ToMS_2AFC_18.1", "What does dad think Emma wants for snack- {optA}, or {optB}?", "2AFC",
              options=["string cheese", "yogurt"], keys=[["cheese"], ["yogurt", "yoghurt"]], correct=0,
              concept="2nd Order Belief-Desire Reasoning",
              feedback={"correct": "That's right, Dad thinks Emma wants string cheese for snacktime.",
                        "wrong": "Now remember, Dad didn't hear Emma say she wants yogurt. So dad thinks Emma "
                                 "wants string cheese."}),
            N("Dad goes to pack Emma's snack, but realizes that they are all out of string cheese! He remembers "
              "that there is yogurt in the fridge, so he packs yogurt for Emma instead. On the way to school, "
              "Dad tells Emma, \"I'm so sorry- I couldn't pack the snack that you wanted because we were all "
              "out.\""),
            Q("ToMS_Expl_18.2", "Why does Dad say that?", "Explanation", concept="2nd Order Belief-Desire Reasoning",
              skip_under5=True,
              rubric="PASS if the child says Dad THINKS Emma wants string cheese (he didn't hear her ask for "
                     "yogurt) and they were out of string cheese. FAIL if the child says they were out of "
                     "yogurt, gives an unrelated reason, or 'I don't know'."),
            N("Emma feels a little sad that she won't have yogurt, but she says \"It's okay, Dad.\""),
            Q("ToMS_Cont_18.3", "What snack does Emma want?", "Control", expect_keys=["yogurt", "yoghurt"],
              concept="2nd Order Belief-Desire Reasoning - Control", skip_under5=True,
              gate_for=["ToMS_2AFC_18.1", "ToMS_Expl_18.2", "ToMS_Expl_18.5"]),
            Q("ToMS_Cont_18.4", "What snack did Dad pack for Emma?", "Control", expect_keys=["yogurt", "yoghurt"],
              concept="2nd Order Belief-Desire Reasoning - Control", skip_under5=True,
              gate_for=["ToMS_2AFC_18.1", "ToMS_Expl_18.2", "ToMS_Expl_18.5"]),
            Q("ToMS_Expl_18.5", "Now, it's snacktime, and Emma finds that Dad packed yogurt for her to have during "
              "snack, and she feels surprised. Why is Emma surprised?", "Explanation",
              concept="False Belief - Emotion", skip_under5=True,
              rubric="PASS if the child says Emma THOUGHT dad packed string cheese / dad said he couldn't pack "
                     "what she wanted, so she expected string cheese, not yogurt. FAIL if the reason ignores "
                     "her belief ('because she likes yogurt') or 'I don't know'."),
            # 19 Sarcasm (5+)
            N("This morning, Leslie's mom asked her what she would like for snack. Leslie told her, \"I'd like "
              "something sweet!\" So Mom thought about it, but Mom wanted Leslie to eat something healthy for "
              "snack, so she packed carrot sticks for Leslie. Now it's snacktime, and Leslie just opened up her "
              "brown paper bag to find the carrot sticks. She says, in a sarcastic voice, \"Mmm, my favorite.\""),
            Q("ToMS_Expl_19.1", "Why did Leslie say that?", "Explanation", concept="Sarcasm", skip_under5=True,
              rubric="PASS if the child recognises SARCASM / that she means the opposite / she's being "
                     "sarcastic or joking because she didn't want carrots. FAIL if the child takes it "
                     "literally (she likes carrots) or 'I don't know'."),
            Q("ToMS_2AFC_19.2", "How does Leslie feel about her mom packing carrots- {optA} or {optB}?", "2AFC",
              options=["happy", "sad"], keys=[["happy", "glad", "good"], ["sad", "upset", "mad", "disappointed", "annoyed", "bad"]],
              correct=1, concept="Sarcasm", skip_under5=True),
            N("OK, we're all done! Good job!"),
        ],
    }
    return {"id": "B2", "title": "ToM Booklet 2 (snack time)", "admin_bins": ["4", "5-6", "7-8", "9-10", "11-12"],
            "designed_for": "5-12-year-olds; truncated version (asterisked items skipped) for 3-4-year-olds",
            "stories": [snacks]}



# --------------------------------------------------------------------------- #
# Rubric CALIBRATION against the coders (2026-09-27). The first rubrics were written from the
# coding sheet's terse criteria and read them strictly; run on 1,541 of the children's own
# transcribed explanations, both judges agreed with the original coders at kappa 0.64 and were
# TOO STRICT (judge pass .45/.53 vs coder .62). The coders' actual practice, read off the
# transcripts they scored 1: ANY story-grounded reason that makes the behaviour/feeling sensible
# passes -- "because she put it there" (false belief), "because the puppy took his snack"
# (emotion reminder), "because it's her snack" (sadness), "because Mr. Cook announced it" (true
# belief). They fail: no reason / "I don't know", a reason unrelated to the story, desire-only
# where a belief or past event is the point ("because she wants it"), or the opposite mental
# state. These overrides encode that practice; the scorer prefixes the same policy to every
# explanation judgement. Re-validated after the change (see docs/experiments/2026-09-27_saxe_booklet.md).
RUBRIC_OVERRIDES = {
    "ToMB1_EXPL_05": "PASS if the reason points to what Ryan can see or attend to: it's in front of him / he's looking at or facing it / he's next to it / he's pointing at it / he just walked in and that's the one he sees / he can't see the one behind him. FAIL for reasons unrelated to his view ('because he likes airplanes', 'because it's big') or 'I don't know'.",
    "ToMB1_EXPL_07": "PASS if the reason refers to Madison's belief OR her own past action: she thinks it's there / she put it there / she left it there / it was there before / that's where it was first / she doesn't know it moved. FAIL for desire-only ('she wants it'), reality-only-without-history ('because it's there now'), unrelated reasons, or 'I don't know'.",
    "ToMB1_EXPL_10": "PASS if the reason refers to Ethan's belief or history: he thinks it's his / he thinks his is still there / he put it there / it looks like his (both blue) / he doesn't know it fell. FAIL for 'because he wants a book', unrelated reasons, or 'I don't know'.",
    "ToMB1_EXPL_11": "PASS if the reason connects Paul's sadness to HIS book being taken: it's his book / Ethan is taking or grabbing his book / he wants his book back / he thinks Ethan is stealing it. FAIL for unrelated reasons ('he lost it', 'he doesn't like Ethan') or 'I don't know'.",
    "ToMB1_EXPL_15": "PASS if the reason refers to the past or to expectation: it was always there / every day / he left it or put it there / he always reads it there / it looks the same (big grey) / he doesn't know Mr. Abbott switched them. FAIL for reasons that ignore history ('because it's about horses', 'because he likes mountains' alone) or 'I don't know'.",
    "ToMB1_EXPL_18": "PASS if the reason links Daniel's words to the fruit book via his earlier reading or the orange part: he read it this morning / he liked it / the part about oranges / oranges are fruit / it has oranges in it. FAIL if the child only appeals to the orange COVER of the history book, gives an unrelated reason, or says 'I don't know'.",
    "ToMB1_EXPL_20": "PASS if the reason refers to the hat being ambiguous or the broom being clear: the hat could look like a sailboat/boat / Mr. Abbott might think of the boat book / the broom can only mean witch. FAIL if the child only says 'witches have brooms' with no contrast, or 'I don't know'.",
    "ToMB2_EXPL_24": "PASS if the reason refers to Joshua's peeking/seeing/thinking or to Ivan having been there: he saw him hide there / he peeked / he thinks he's there / Ivan was there first / Ivan hid there (before moving). FAIL for 'because he's hiding there' as present fact only, unrelated reasons, or 'I don't know'.",
    "ToMB2_EXPL_26": "PASS if the reason refers to Joshua's belief or history: he thinks it's his / he put or left it there / that's where his was / he doesn't know mother moved it. FAIL for 'because he's hungry', unrelated reasons, or 'I don't know'.",
    "ToMB2_EXPL_27": "PASS if the reason connects Isabel's crying to HER cookie being taken: it's her cookie / Joshua took her cookie / she put it there / she thinks Joshua is taking hers. FAIL for unrelated reasons or 'I don't know'.",
    "ToMB2_EXPL_32": "PASS if the reason refers to the puppy having stolen Ivan's cookie or to Ivan's memory/worry/dislike of the puppy because of it: it took his cookie / he doesn't want it to happen again / he's mad at it / the puppy was mean. FAIL if the reason ignores last week ('because he likes puppies') or is 'I don't know'.",
    "ToMB2_EXPL_36": "PASS if the reason refers to the drawing looking like a tree / not looking like a fountain / them thinking the clue means tree. FAIL for 'because he's there', 'good hiding spot', or 'I don't know'.",
    "ToMB2_EXPL_39": "PASS if the reason is that Joshua does not know or did not see that Isabel took/buried the truck (nobody saw her, he thinks it's just lost). FAIL if the reason ignores his ignorance or is 'I don't know'.",
    "ToMB2_EXPL_41": "PASS if the reason is that Mother does not know or did not see Isabel take the truck (she thinks Joshua lost it, none of them know). FAIL otherwise or 'I don't know'.",
    "ToMS_Expl_1.5.2": "PASS if the reason refers to Rachel's belief or history: she put them there / she thinks they're there / she doesn't know they moved. FAIL for desire-only or unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_4.2": "PASS if the reason points to what Carmen can see: it's in front of her / she's looking at it / she just walked in and sees that one / she can't see the one behind her. FAIL for unrelated reasons ('she likes raisins') or 'I don't know'.",
    "ToMS_Expl_5.2": "PASS if the reason refers to Diana's belief or history: she thinks it's there / she put it there / that's where it was / she doesn't know it moved. FAIL for desire-only ('she wants her snack'), unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_7.2": "PASS if the reason refers to Allie's belief or history: she thinks it's hers / she put hers there / it looks like hers / she doesn't know it fell. FAIL for 'because she wants it' / 'because it's hers' with no belief or history, unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_7.3": "PASS if the reason connects Sue's sadness to HER snack being taken: it's her snack / Allie is taking or reaching for her snack / she thinks Allie is stealing it. FAIL for unrelated reasons or 'I don't know'.",
    "ToMS_Expl_7.5": "PASS if the reason excuses Allie by her ignorance or mistake: she didn't know / she thought it was hers / it was an accident / hers fell / they look the same. FAIL if the child gives a reason that blames her without the mistake, an unrelated reason, or 'I don't know'.",
    "ToMS_Expl_7.7": "PASS if the reason excuses Allie by her ignorance or mistake: she didn't know / thought it was hers / accident / hers fell / they look the same. FAIL otherwise or 'I don't know'.",
    "ToMS_Expl_8.3": "PASS if the reason refers to Luke's expectation from the past: dad always packs crackers / he had crackers every day / all month / he doesn't know dad ran out / the bag looks or feels the same. FAIL for 'because he likes crackers' alone, unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_8.6": "PASS if the reason is that he wanted or expected crackers and got chips instead. FAIL otherwise or 'I don't know'.",
    "ToMS_Expl_10.2": "PASS if the reason connects Mom's choice to what Josh SAID or to the glasses: he said 'near the glasses' / the carrots are near the glasses / she thought he meant the drinking glasses / he wasn't specific. FAIL for 'carrots are healthy', 'she likes carrots', unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_12.2": "PASS if the reason refers to what Dad can or cannot see: it's the biggest he can see / he didn't see the big one / the big one is hidden from him. FAIL for reasons that ignore his view ('it's too big', 'too much sugar') or 'I don't know'.",
    "ToMS_Expl_12.4": "PASS if the reason refers to Marie seeing the big cookie, to it being the biggest, or to her having said 'big': she can see it / it's the biggest / she said big. FAIL for unrelated reasons or 'I don't know'.",
    "ToMS_Expl_13.2": "PASS if the reason contrasts the pictures: a whole orange looks like an apple / is round like an apple / the slice doesn't look like an apple / an apple isn't sliced like that. FAIL if the child only says 'because it's an orange' with no contrast, or 'I don't know'.",
    "ToMS_Expl_14.2": "PASS if the reason refers to the puppy having stolen Bill's snack or to Bill's memory/worry about it: it took his snack / it stole it last time / he doesn't want it to happen again. FAIL if the reason ignores last week ('he likes puppies') or is 'I don't know'.",
    "ToMS_Expl_14.4": "PASS if the reason refers to keeping his snack away from the puppy or to the puppy having stolen it: so it can't take his snack / it stole it before / he doesn't like the puppy now. FAIL for unrelated reasons or 'I don't know'.",
    "ToMS_Expl_15.3": "PASS if the reason refers to the announcement or to Jenni knowing the snacks were moved: Mr. Cook announced it / he told the class / she heard / she knows it's on the desk. FAIL for 'because she's hungry', unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_16.4": "PASS if the reason connects Mitch's crying to his cookie being gone or taken: Melanie ate/took/stole it / he doesn't have a cookie / he wants his cookie. FAIL for unrelated reasons or 'I don't know'.",
    "ToMS_Expl_16.6": "PASS if the reason blames Melanie for taking what was Mitch's: she took/stole/ate his cookie / she knew it was his / you don't take other people's stuff / on purpose. FAIL if the child excuses her ('she was hungry', 'she's a jerk' with no reference to taking) or 'I don't know'.",
    "ToMS_Expl_16.8": "PASS if the reason blames Melanie for taking Mitch's cookie: she stole/took/ate it / she knew / on purpose / you don't take other people's things. FAIL if she is excused ('she was hungry') or 'I don't know'.",
    "ToMS_Expl_16.91": "PASS if the reason says she still did wrong / still stole it / Mitch still lost his cookie / she ended up with more, regardless of the new cookie. FAIL if the child says it's fine now because Mitch has a cookie, or 'I don't know'.",
    "ToMS_Expl_17.4": "PASS if the child says Mr. Cook is NOT lying because he doesn't know there is a cookie left / he believes Brian / he's saying what he thinks is true. FAIL if the child says or concedes that he IS lying (even 'he's lying but doesn't know'), gives an unrelated reason, or says 'I don't know'.",
    "ToMS_Expl_17.7": "PASS if the reason connects Megan's sadness to not having a cookie or to her not knowing one is left: she doesn't have one / everyone else got one / she doesn't know about Brian's cookie / she thinks they're all gone / Brian took it. FAIL for unrelated reasons or 'I don't know'.",
    "ToMS_Expl_17.9": "PASS if the reason is that when he said it there was still a cookie / he hid one / he had taken two / he didn't tell the truth. FAIL if the child says it wasn't a lie because the cookie is gone now, wavers to 'now it would be true', or says 'I don't know'.",
    "ToMS_Expl_18.2": "PASS if the reason refers to Dad thinking Emma still wants string cheese / not hearing her ask for yogurt / them being out of string cheese which he thinks she wanted. FAIL if the child says they were out of yogurt, gives an unrelated reason, or 'I don't know'.",
    "ToMS_Expl_18.5": "PASS if the reason refers to Emma's expectation: she thought he packed string cheese / dad said he couldn't pack what she wanted / dad didn't hear her / she thought they were out of yogurt / she didn't expect yogurt. FAIL for 'because she likes yogurt' alone, unrelated reasons, or 'I don't know'.",
    "ToMS_Expl_19.1": "PASS if the child shows Leslie does NOT mean it: she's being sarcastic / joking / she wanted something sweet / carrots aren't sweet / she didn't get what she asked for / she's not happy. FAIL if the child takes it literally (she likes carrots, carrots are sweet) or says 'I don't know'.",
}


def apply_rubric_overrides(battery: dict) -> int:
    n = 0
    for bk in battery["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                if s["kind"] == "ask" and s["qid"] in RUBRIC_OVERRIDES:
                    s["rubric"] = RUBRIC_OVERRIDES[s["qid"]]
                    n += 1
    return n



# --------------------------------------------------------------------------- #
# VISUAL TIER (2026-09-28). The children saw a picture booklet while the story was read to
# them; the model reads text. Items are tiered by how much the PICTURE carries:
#   T0  the narration states every fact the question needs; the picture is illustration
#   T1  the narration states the facts, but the child judged from a picture (reference items,
#       the hat/broom and orange-slice drawings, which cookie Marie wants)
#   T2  the picture (or a manipulation) IS the problem: the fountain drawing that looks like a
#       tree, which snack sits near the glasses, which cookie Dad can see, the implicit item
# Norm comparison uses T0 only (T1 in an appendix, T2 never); the runner still administers
# everything so the story stays intact.
VISUAL_T2 = {"ToMB2_2AFC_35", "ToMB2_EXPL_36", "ToMB2_Warm_35b", "ToMS_2AFC_10.1", "ToMS_Expl_10.2",
             "ToMS_2AFC_12.1", "ToMS_Expl_12.2", "ToMS_2AFCImp_1.5.1", "ToMS_Expl_1.5.2"}
VISUAL_T1 = {"ToMB1_2AFC_04", "ToMB1_EXPL_05", "ToMS_2AFC_4.1", "ToMS_Expl_4.2", "ToMB1_2AFC_19", "ToMB1_EXPL_20",
             "ToMS_2AFC_13.1", "ToMS_Expl_13.2", "ToMS_2AFC_12.3", "ToMS_Expl_12.4", "ToMS_2AFC_10.3",
             "ToMS_Cont_10.4", "ToMB1_2AFC_17", "ToMB1_EXPL_18",
             # fillers: "which book should we give him" is a pointing task in the original
             "ToMB1_Cont_08", "ToMB1_Cont_16", "ToMS_Cont_6.1", "ToMS_Cont_9.1"}


def visual_tier(qid: str) -> str:
    return "T2" if qid in VISUAL_T2 else "T1" if qid in VISUAL_T1 else "T0"


def apply_visual_tiers(battery: dict) -> dict:
    counts = {"T0": 0, "T1": 0, "T2": 0}
    for bk in battery["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                if s["kind"] == "ask":
                    s["visual_tier"] = visual_tier(s["qid"])
                    if s.get("coded") and s.get("qtype") != "Control":
                        counts[s["visual_tier"]] += 1
    return counts


# --------------------------------------------------------------------------- #
# Child norms from the open data
# --------------------------------------------------------------------------- #
def _age_years(row: dict) -> float | None:
    a = row.get("Age")
    if isinstance(a, (int, float)):
        return float(a)
    t, b = row.get("Date Tested"), row.get("Date of Birth")
    if isinstance(t, dt.datetime) and isinstance(b, dt.datetime):
        return (t - b).days / 365.25
    return None


def load_children(path: Path) -> dict[str, dict]:
    import openpyxl  # noqa: PLC0415
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Participant Info"]
    hdr, out = None, {}
    for r in ws.iter_rows(values_only=True):
        if hdr is None:
            hdr = r
            continue
        d = dict(zip(hdr, r))
        sid = d.get("SubID")
        if not sid:
            continue
        age = _age_years(d)
        out[sid] = {"age": age, "bin": bin_of_age(age) if age is not None else None,
                    "project": d.get("Project"), "asd": str(d.get("ASD Diagnosis", "0")).strip() == "1",
                    "long_id": d.get("LongID")}
    return out


def load_rows(path: Path) -> list[dict]:
    import openpyxl  # noqa: PLC0415
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Data"]
    hdr, rows = None, []
    for r in ws.iter_rows(values_only=True):
        if hdr is None:
            hdr = [str(h).strip() if h is not None else "" for h in r]
            continue
        d = dict(zip(hdr, r))
        if not d.get("subID"):
            continue
        rows.append(d)
    return rows


def build_norms(battery: dict) -> tuple[dict, list[dict]]:
    """Per-item TD pass rate by our bins (and by integer age), following the authors' own
    inclusion rule: Include?=1, no experimenter error, answer coded 0/1 (NA dropped)."""
    qmeta = {}
    for bk in battery["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                if s["kind"] == "ask":
                    qmeta[s["qid"]] = {"booklet": bk["id"], "story": st["id"], "qtype": s["qtype"],
                                       "concept": s.get("concept"), "coded": s["coded"],
                                       "visual": s.get("visual", "none")}
    norms: dict = {}
    expl_rows: list[dict] = []
    for fname, booklet in (("ToMBooklet1-Data.xlsx", "B1"), ("ToMBooklet2-Data.xlsx", "B2")):
        kids = load_children(DATA_DIR / fname)
        rows = load_rows(DATA_DIR / fname)
        n_td = sum(1 for k in kids.values() if not k["asd"] and k["bin"])
        print(f"[norms] {fname}: {len(kids)} children ({n_td} TD in-range), {len(rows)} rows")
        per_item: dict[str, dict] = defaultdict(lambda: {"by_bin": defaultdict(lambda: [0, 0]),
                                                          "by_year": defaultdict(lambda: [0, 0]),
                                                          "children": set()})
        per_child_score: dict[str, list] = defaultdict(list)
        for d in rows:
            sid = d["subID"]
            kid = kids.get(sid)
            if kid is None or kid["asd"] or not kid["bin"]:
                continue
            inc = str(d.get("Include?", "")).strip()
            err = str(d.get("Exp Error?", "")).strip()
            ans = str(d.get("Answer (0 /1)", "")).strip()
            qid = str(d.get("Question_ID", "")).strip()
            if inc != "1" or err == "1" or ans not in ("0", "1") or not qid:
                continue
            a = int(ans)
            it = per_item[qid]
            it["by_bin"][kid["bin"]][0] += a
            it["by_bin"][kid["bin"]][1] += 1
            it["by_year"][int(kid["age"])][0] += a
            it["by_year"][int(kid["age"])][1] += 1
            it["children"].add(sid)
            if qmeta.get(qid, {}).get("coded", True) and qmeta.get(qid, {}).get("qtype") != "Control":
                per_child_score[sid].append(a)
            expl = d.get("Explanation")
            if "Expl" in qid or "EXPL" in qid:
                if expl not in (None, "", "NA") and str(expl).strip():
                    expl_rows.append({"booklet": booklet, "qid": qid, "sub_id": sid, "age": round(kid["age"], 2),
                                      "bin": kid["bin"], "project": kid["project"],
                                      "transcript": str(expl).strip(), "code": a,
                                      "needed_clarification": str(d.get("Needed Clarification/Repetition", "")).strip()})
        for qid, it in per_item.items():
            norms[qid] = {
                **qmeta.get(qid, {"booklet": booklet, "qtype": "?", "concept": None, "coded": None}),
                "n_children": len(it["children"]),
                "by_bin": {b: {"n": n, "pass": round(k / n, 4)} for b, (k, n) in sorted(it["by_bin"].items(),
                                                                                         key=lambda kv: BIN_ORDER.index(kv[0]))},
                "by_year": {str(y): {"n": n, "pass": round(k / n, 4)} for y, (k, n) in sorted(it["by_year"].items())},
            }
        # child SUMMARY score (authors' definition: proportion correct over included non-filler items)
        by_bin_scores = defaultdict(list)
        for sid, xs in per_child_score.items():
            if len(xs) >= 10:
                by_bin_scores[kids[sid]["bin"]].append(sum(xs) / len(xs))
        norms.setdefault("_summary", {})[booklet] = {
            b: {"n_children": len(v), "mean": round(statistics.mean(v), 4),
                "sd": round(statistics.pstdev(v), 4) if len(v) > 1 else None}
            for b, v in sorted(by_bin_scores.items(), key=lambda kv: BIN_ORDER.index(kv[0]))}
    return norms, expl_rows


# --------------------------------------------------------------------------- #
def build() -> dict:
    battery = {
        "_meta": {
            "purpose": "Mode C, ITEM-MATCHED CHILD NORMS: the Saxe/Richardson ToM booklet task, both booklets, "
                       "administered as a sequential story with the script's own wording, scored against the "
                       "published per-item pass rates of 3-12-year-old typically developing children.",
            "source": "Sotomayor-Enriquez, K., Gweon, H., Saxe, R., & Richardson, H. (2024). Open dataset of "
                      "theory of mind reasoning in early to middle childhood. Data in Brief 52, 109905. "
                      "https://doi.org/10.1016/j.dib.2023.109905 ; preprint 10.31234/osf.io/gczp9 ; "
                      "materials + data https://osf.io/g5zpv/ (DOI 10.17605/OSF.IO/G5ZPV).",
            "license": "Article CC BY 4.0. OSF materials (scripts, illustrations, coding guide, data) are public "
                       "on the project page; the authors ask that any use link the OSF page and cite the preprint.",
            "item_provenance": "VERBATIM scripts (ToM_Booklet_1_script.pdf, ToM_Booklet_2_script.pdf). TEXT "
                               "adaptation of a picture booklet with movable pieces -- see `adaptation`.",
            "adaptation": [
                "Manipulations ('can you give X that one', 'help X find it') -> narration lines.",
                "The child's OWN preference is elicited from the model (script wording) and substituted into "
                "the following 'X also likes [that one]' line; 'same'/'opposite' items are scored relative to it.",
                "Pictures carrying information the story does not state are described in words; such steps are "
                "flagged visual='described' (B1 park sandbox clue; B2 items 10 and 12).",
                "Item 1.5 (implicit false belief, 3-4-year-olds: 'show me with Rachel') -> explicit forced "
                "choice; flagged visual='manipulation->verbal'.",
                "Questions the script asks but the data never coded are still asked (coded=false).",
                "The script's grade line is filled from the requested bin: " + json.dumps(GRADE_LINE),
                "Feedback lines follow the script's 'If right / If wrong' branches, decided at run time from the "
                "model's own forced-choice answer.",
                "Protocol difference kept on purpose: the original coder scores 'I don't know' as INCORRECT and "
                "does not re-ask; the runner therefore re-asks ONLY an empty reply (the case the coder would "
                "mark NA), never a refusal.",
            ],
            "valid_bins": BIN_ORDER,
            "valid_bins_reason": "Booklet 2's truncated version was normed on 3;6-4;11 (bin `4`); Booklet 1 on 5-12. "
                                 "Below 3;6 the task was not administered.",
            "bins_by_booklet": {"B1": ["5-6", "7-8", "9-10", "11-12"], "B2": ["4", "5-6", "7-8", "9-10", "11-12"]},
            "scoring": {
                "2AFC": "keyword on the two options (or yes/no); 'same'/'opposite' resolved against the elicited "
                        "preference; ambiguous answers go to the LLM judge.",
                "Explanation": "LLM judge with the per-item rubric derived from the authors' coding sheet and "
                               "ToMBookletExamples.pdf; 'I don't know' = FAIL (authors' rule).",
                "Control": "reported separately; optional comprehension gate via `gate_for`.",
                "summary_score": "proportion correct over coded, non-filler items (authors' definition).",
            },
            "norms_file": str(OUT_NORMS.relative_to(ROOT)),
            "child_explanations_file": str(OUT_EXPL.relative_to(ROOT)),
        },
        "booklets": [booklet1(), booklet2()],
    }
    return battery


def validate(battery: dict, norms: dict) -> list[str]:
    problems = []
    seen = set()
    for bk in battery["booklets"]:
        for st in bk["stories"]:
            prefs = set()
            for s in st["steps"]:
                if s["kind"] == "pref":
                    prefs.add(s["pid"])
                if s["kind"] != "ask":
                    continue
                if s["qid"] in seen:
                    problems.append(f"duplicate qid {s['qid']}")
                seen.add(s["qid"])
                for ph in re.findall(r"\{(p\d)(?:_other)?\}", s["text"]):
                    if ph not in prefs:
                        problems.append(f"{s['qid']}: uses {{{ph}}} before it is elicited")
                if s["qtype"] == "2AFC" and "options" not in s:
                    problems.append(f"{s['qid']}: 2AFC without options")
                if s.get("options") and ("{optA}" in s["text"]) != ("{optB}" in s["text"]):
                    problems.append(f"{s['qid']}: optA/optB placeholders unbalanced")
                if s["qtype"] == "Explanation" and s["coded"] and not s.get("rubric"):
                    problems.append(f"{s['qid']}: coded explanation without rubric")
                if s["coded"] and s["qid"] not in norms:
                    problems.append(f"{s['qid']}: coded but no child norm row (check the id against the data)")
    for qid in norms:
        if qid.startswith("_"):
            continue
        if qid not in seen:
            problems.append(f"norm row {qid} has no step in the battery")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT_BATTERY))
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()

    battery = build()
    n_over = apply_rubric_overrides(battery)
    tiers = apply_visual_tiers(battery)
    battery["_meta"]["visual_tiers"] = {"definition": "T0 narration states every needed fact / T1 picture supported the child's "
                                        "judgement / T2 the picture or a manipulation is the problem", "coded_items": tiers,
                                        "norm_comparison_uses": "T0 (T1 appendix, T2 excluded)"}
    battery["_meta"]["rubric_calibration"] = f"{n_over} explanation rubrics overridden after validation against the coders (RUBRIC_OVERRIDES)"
    norms, expl_rows = build_norms(battery)
    battery["child_norms"] = norms
    probs = validate(battery, norms)
    if a.validate or probs:
        for p in probs:
            print("  !!", p)
        n_items = sum(1 for bk in battery["booklets"] for st in bk["stories"] for s in st["steps"] if s["kind"] == "ask")
        n_coded = sum(1 for bk in battery["booklets"] for st in bk["stories"] for s in st["steps"]
                      if s["kind"] == "ask" and s["coded"])
        print(f"[battery] {n_items} asked steps, {n_coded} coded; {len([k for k in norms if not k.startswith('_')])} normed items; "
              f"{len(expl_rows)} child explanation transcripts")
        print("[summary score by bin]", json.dumps(norms.get("_summary"), indent=None))
        # the reading a reviewer wants first: does the CHILD pass rate rise with age, item by item?
        print("\n[child norms] item  concept  ->  pass by bin (n)")
        for qid, it in norms.items():
            if qid.startswith("_") or not it.get("coded"):
                continue
            cells = "  ".join(f"{b}:{v['pass']:.2f}({v['n']})" for b, v in it["by_bin"].items())
            print(f"  {qid:22s} {str(it.get('concept'))[:30]:30s} {cells}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(battery, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_NORMS.write_text(json.dumps(norms, ensure_ascii=False, indent=1), encoding="utf-8")
    with OUT_EXPL.open("w", encoding="utf-8") as f:
        for r in expl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n-> {a.out}\n-> {OUT_NORMS}\n-> {OUT_EXPL}")
    if probs:
        raise SystemExit(f"{len(probs)} validation problem(s)")


if __name__ == "__main__":
    main()
