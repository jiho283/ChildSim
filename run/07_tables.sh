#!/usr/bin/env bash
# Tables (CPU; outputs under data/generated/eng/paper/review_cpu/ and data/train_runs/review_cpu/). Table numbers are
# those of the paper PDF. Every ToM-test arm is read through saxe/_frozen_1113 (scripts/paper/freeze_snapshot.py).
# Outputs have fixed names, so a rerun replaces them; copy a folder first if you want to keep it.
source "$(dirname "$0")/common.sh"
RC=data/generated/eng/paper/review_cpu
# Tables 1 and 14 (ages 4 and 5-6): ToM level / false belief and talk per system and run (mean ± SD), and the Holm-adjusted
# p-values and W1 equivalence of Table 15 and Appendix C.3 (10,000 draws)
REVIEW_FROZEN=1 REVIEW_B=10000 REVIEW_STEM=final_1118 python scripts/paper/review_final_1115.py
python scripts/paper/review1120_at4gyo.py                    # Tables 1, 13, 36: training to fail by age (ToM, talk; reality reasons)
python scripts/paper/review_clause_paper.py                  # Tables 13, 14: turns with a subordinate clause
python scripts/paper/review_booklet_stats.py                 # Section 5 text: the age-4 children of the ToM test
python scripts/paper/review_reanalysis_1115.py               # Table 15: talk differences per run, opening- and child-clustered
python scripts/paper/review_replay_stats.py                  # Appendix C.2 text, Table 13: |delta|, W1 and core-vocabulary rho per run
python scripts/paper/talk_reference.py                       # Tables 16, 12: talk reference values, turn-length shares
python scripts/paper/talk_per_run.py                         # Table 17: talk per training run
python scripts/paper/review1117_talk.py                      # Tables 18, 31: answer-only steering by strength; random directions in the trace
python scripts/paper/review1118_talk.py                      # Tables 18, 33
python scripts/paper/review1118_booklet.py                   # Table 33
python scripts/paper/tom_by_category.py                      # Table 19: ToM test by question category
python scripts/paper/review_error_types_1115.py              # Table 20: error-type coding (Gemini judge, cached)
python scripts/paper/review1118_errors.py                    # Table 20: wrong-answer types against the children's
python scripts/paper/calib_tables.py                         # Tables 28, 29, 31 (calibration column), 32, 34 (calibration rows)
python scripts/paper/steer_transfer.py                       # Tables 30, 34 (ToM test)
python scripts/paper/at4g_tables.py                          # Tables 35, 36 (talk rows): training to fail by age
python scripts/paper/text_trace_talk.py                      # Appendix F.6: talk under the text intervention (sentence / ability lines)
python scripts/paper/review_trace_answer.py                  # Table 38: does the answer follow the trace (Gemini judge)
python scripts/paper/random_draws.py                         # Table 39: r and each random draw
python scripts/paper/review1118_pooled.py                    # Table 40: r against the random draws, pooled
python scripts/paper/data_tables.py                          # Tables 2-5, 7: corpora, activities, sizes, task filter, rationale filter
python scripts/paper/contamination_audit.py                  # Table 6: overlap of the generated ToM data with the ToM test
# prompting baselines, turns-only model, model size and answer-only steering
# (Tables 10, 11, 13, 14, 31, 37; the turns-only row of Table 1)
python scripts/paper/arm_stats.py --ref _frozen_1113/BALR_27b_at4own \
  --talk "Gemini 3.8 Flash, age=exp7/gemini-3.8-flash/baseline_scene" "Gemini 3.8 Flash, ability=exp7/gemini-3.8-flash/teacher" \
         "Gemini 3.8 Flash, per-turn ability=exp7/gemini-3.8-flash/teacher_turn" \
         "Gemini 3.8 Flash, per-turn ability + vocabulary=exp7/gemini-3.8-flash/teacher_vocab" \
         "GPT-5.6 Luna, age=exp7/gpt-5.6-luna/baseline_scene" "GPT-5.6 Luna, ability=exp7/gpt-5.6-luna/teacher" \
         "GPT-5.6 Luna, per-turn ability=exp7/gpt-5.6-luna/teacher_turn" \
         "GPT-5.6 Luna, per-turn ability + vocabulary=exp7/gpt-5.6-luna/teacher_vocab" \
         "GPT-6.1 Terra, age=exp7/gpt-6.1-terra/baseline_scene" "GPT-6.1 Terra, ability=exp7/gpt-6.1-terra/teacher" \
         "GPT-6.1 Sol, age=exp7/gpt-6.1-sol/baseline_scene" "GPT-6.1 Sol, ability=exp7/gpt-6.1-sol/teacher" \
         "Gemini 4 Argon, age=exp7/gemini-4-argon/baseline_scene" "Gemini 4 Argon, ability=exp7/gemini-4-argon/teacher" \
         "Qwen base, age=steer/hf_27b_base_age" "Qwen base, ability=steer/hf_27b_base_ability" \
         "Child-style, ability=steer/hf_27b_at4nokl_s0_ability" \
         "Turns only 1=steer/hf_27b_sft_s0" "Turns only 2=steer/hf_27b_sft_s1" "Turns only 3=steer/hf_27b_sft_s2" \
         "2B=steer/hf_2b_at4nokl" "4B=steer/hf_4b_at4nokl" \
         "9B 1=steer/hf_9b_at4nokl" "9B 2=steer/hf_9b_at4nokl_s2" "9B 3=steer/hf_9b_at4nokl_s3" \
  --book "Gemini 3.8 Flash, age=BAL_gemini_baseline" "Gemini 3.8 Flash, ability=gemini_teacher_bal" \
         "GPT-5.6 Luna, age=BAL_gpt_baseline" "GPT-5.6 Luna, ability=gpt_teacher_bal" \
         "GPT-6.1 Terra, age=BAL_terra61_baseline_r1" "GPT-6.1 Terra, ability=terra61_teacher_bal_r1" \
         "GPT-6.1 Sol, age=BAL_sol61_baseline_r1" "GPT-6.1 Sol, ability=sol61_teacher_bal_r1" \
         "Gemini 4 Argon, age=BAL_argon_baseline_r1" "Gemini 4 Argon, ability=argon_teacher_bal_r1" \
         "Qwen base, age=HF_27b_base_age" "Qwen base, ability=HF_27b_base_ability" \
         "Child-style, ability=HF_27b_at4nokl_s0_ability" \
         "Turns only 1=HF_27b_sft_s0" "Turns only 2=HF_27b_sft_s1" "Turns only 3=HF_27b_sft_s2" \
         "2B=HF_2b_at4nokl" "4B=HF_4b_at4nokl" \
         "9B 1=HF_9b_at4nokl" "9B 2=HF_9b_at4nokl_s2" "9B 3=HF_9b_at4nokl_s3" \
         "Answer only, alpha 16=BALA16_27b_at4own" \
  --json-out $RC/arm_stats.json
# Table 21: Gemini judge against the original coders (printed by 04_tom_test.sh, saxe_booklet_score.py --validate-judge)
# Tables 22-27: run/08_human_eval.sh
# Figures 1, 3 and the calibration figure (values typed in from the tables)
python scripts/paper/make_figs.py figures
