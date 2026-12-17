#!/usr/bin/env bash
# Human evaluation (Section 6.4, Appendix E): items, rating page, analysis, LLM judges.
# The items quote CHILDES conversations, so items.json and key.json are rebuilt locally, never released;
# the released windows.json / manual_keep.json / plans.json are pointers and hashes only.
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPUS2

# 1. simulator outputs for the items: trace-only steering of run 1 on the item openings (ages 4, 5-6; 7-8 and 9-10 unsteered)
python scripts/human_eval/build_slots.py --min-clarity 0     # -> data/human_eval/slots.json, windows.json; the released manual_keep.json fixes the windows
for b in 4 5-6; do python scripts/steer/form_steer.py replay --model $(model 1) --thinking --reality --real-vectors $(vec 1) \
    --real-schedule schedule_lc27b_at4ownTP_wl78.json --steer-phase trace --seeds data/human_eval/slots.json --context-bin $b \
    --bins $b --label he_27b_ownT_c$b; done
for b in 7-8 9-10; do python scripts/steer/form_steer.py replay --model $(model 1) --thinking --seeds data/human_eval/slots.json \
    --context-bin $b --bins $b --label he_27b_ownT_c$b; done                     # the schedule is alpha 0 at 7-8 and 9-10
# additional part: 12-turn free conversations from one pooled set of real openings, the adult told a fixed age (5-6) and
# prompted with real CHILDES adult turns (data/seeds/dialogue_seeds.json, rebuilt and checked in 01_data.sh)
python scripts/steer/free_chat.py --model $(model 1) --real-vectors $(vec 1) --real-schedule schedule_lc27b_at4ownTP_wl78.json \
    --n-conv 5 --turns 12 --name agechat_27b_ownT78
# part 3: the run-1 trace-only ToM-test answers at 4 and 5-6, the unsteered run at 9-10
mkdir -p $S/HE_BALT_27b_at4own && cp $S/BALT_27b_at4own/booklet_*_{4,5-6}.jsonl $S/HF_27b_at4nokl_s0/booklet_*_9-10.jsonl $S/HE_BALT_27b_at4own/
score HE_BALT_27b_at4own
python scripts/age_judge.py chatpairs --arm 27b_ownT78=data/generated/eng/freechat/agechat_27b_ownT78
python scripts/human_eval/build_items.py                    # -> items.json, key.json (seed 0; part 3 seed 5)
python scripts/human_eval/polish_items.py                   # capitals and punctuation in parts 1-2 (Gemini, cached)
# the released plans.json is the study's rater assignment (item ids are hashes, so it fits the rebuilt items); rebuild it
# only for a new study: python scripts/human_eval/build_plans.py --raters 40 --seed 0
python scripts/human_eval/item_counts.py                    # Tables 23, 24: rated items per part and age, part-3 pairs
python scripts/human_eval/build_page.py data/human_eval/rating_page.html --web-endpoint "<your Apps Script URL>" --completion-code "<code>"
# collection: deploy scripts/human_eval/apps_script.gs as a Google Apps Script web app (sheets: profiles, answers, slots)

# 2. analysis of the exported answers and profiles (private: rater ids)
python scripts/human_eval/speed_check.py --answers answers.csv --out speed_excluded.txt          # Appendix E.3 speed rule
python scripts/human_eval/rater_groups.py --profiles profiles.csv --out groups.csv                # Appendix E.3 groups
python scripts/human_eval/analyze.py --answers answers.csv --key data/human_eval/key.json --exclude speed_excluded.txt \
    --groups groups.csv                                     # Table 22 (humans), Table 25, Table 26 (first two columns)
python scripts/human_eval/analyze.py --answers answers.csv --key data/human_eval/key.json   # Table 26: speed exclusions kept

# 3. LLM judges: the raters' instructions plus a one-line reason, temperature 0, three runs
for jm in "gemini gemini-4-argon" "openai gpt-6.1-sol" "anthropic claude-opus-5-5"; do set -- $jm
  python scripts/human_eval/judge_runs.py --runs 3 --backend $1 --model $2 --out data/human_eval/judges/$2.jsonl
done
python scripts/human_eval/build_unsteered_items.py --steered $S/HE_BALT_27b_at4own --unsteered $S/HF_27b_at4nokl_s0 \
    --out data/human_eval/items_unsteered.json
for jm in "gemini gemini-4-argon" "openai gpt-6.1-sol" "anthropic claude-opus-5-5"; do set -- $jm
  python scripts/human_eval/judge_runs.py --runs 3 --tasks 5 --items data/human_eval/items_unsteered.json --backend $1 --model $2 \
      --out data/human_eval/judges/unsteered_$2.jsonl
done
# Table 22 (judges), Appendix E.5 agreement with raters and longer-answer baseline; unsteered rows of Table 22 from the
# unsteered_* files
python scripts/human_eval/analyze.py --answers answers.csv --key data/human_eval/key.json --exclude speed_excluded.txt \
    --judge-runs data/human_eval/judges/*.jsonl
