#!/usr/bin/env bash
# Prompting baselines: commercial models through their APIs (age prompt / ability prompt), the Qwen base model and
# the child-style model with the ability prompt, the turns-only model, the smaller models and training to fail by age.
source "$(dirname "$0")/common.sh"
E=data/generated/eng/exp7
api_talk(){ # BACKEND MODEL STRATEGY DIR
  for b in 4 5-6 7-8 9-10; do mkdir -p $E/$2/$4
    python scripts/generate.py --task replay --strategy $3 --bin $b --backend $1 --model $2 --temperature 1.0 --concurrency 16 \
        --replay-contexts data/seeds/replay_contexts_v2test.json --out $E/$2/$4/replay_$b.jsonl; done; }
api_tom(){ # BACKEND MODEL STRATEGY ARM REPS
  python scripts/saxe_booklet_run.py --backend $1 --model $2 --model-label $4 --strategy $3 --bins 4 5-6 7-8 9-10 --reps $5 \
      --seed 0 --option-order balanced --concurrency 6 --out-dir $S/$4; score $4; }
# age prompt = strategy baseline (folder baseline_scene); ability prompt = strategy teacher
for m in "gemini gemini-3.8-flash" "gpt gpt-5.6-luna" "gpt gpt-6.1-terra" "gpt gpt-6.1-sol" "gemini gemini-4-argon"; do
  set -- $m; api_talk $1 $2 baseline baseline_scene; api_talk $1 $2 teacher teacher; done
api_tom gemini gemini-3.8-flash baseline BAL_gemini_baseline 4;  api_tom gpt gpt-5.6-luna baseline BAL_gpt_baseline 4
api_tom gemini gemini-3.8-flash teacher gemini_teacher_bal 8;    api_tom gpt gpt-5.6-luna teacher gpt_teacher_bal 8
api_tom gpt gpt-6.1-terra baseline BAL_terra61_baseline_r1 1;    api_tom gpt gpt-6.1-terra teacher terra61_teacher_bal_r1 1
api_tom gpt gpt-6.1-sol baseline BAL_sol61_baseline_r1 1;        api_tom gpt gpt-6.1-sol teacher sol61_teacher_bal_r1 1
api_tom gemini gemini-4-argon baseline BAL_argon_baseline_r1 1;  api_tom gemini gemini-4-argon teacher argon_teacher_bal_r1 1
# turn-length profile lines (appendix), without and with the vocabulary line: strategies teacher_turn, teacher_vocab
for m in "gemini gemini-3.8-flash" "gpt gpt-5.6-luna"; do set -- $m
  api_talk $1 $2 teacher_turn teacher_turn; api_talk $1 $2 teacher_vocab teacher_vocab; done

export CUDA_VISIBLE_DEVICES=$GPUS2
hf_arm(){ # LABEL MODEL STRATEGY THINK : talk hf_<LABEL>, ToM test HF_<LABEL>, unsteered
  local lab=$1 m=$2 st=$3 th=$4
  python scripts/steer/form_steer.py replay --model $m $th --strategy $st --bins 4 5-6 7-8 9-10 --label hf_$lab
  for b in 4 5-6 7-8 9-10; do python scripts/saxe_booklet_run.py --backend hf-steer --strategy $st --reps 8 --seed 0 --model $m \
      --model-label HF_$lab $th --bins $b --steer-vectors $(vec 1) --steer-layer 24 --steer-alpha 0 --out-dir $P/HF_${lab}_$b; done
  python scripts/paper/assemble_arm.py --arm HF_$lab; score HF_$lab; }
hf_arm 27b_base_age $M27 baseline --thinking
hf_arm 27b_base_ability $M27 teacher --thinking
hf_arm 27b_at4nokl_s0_ability $(model 1) teacher --thinking
for s in 0 1 2; do hf_arm 27b_sft_s$s $R/sft_qwen3.5-27b_nlsep_s$s/merged baseline ""; done          # turns only
for m in 2b 4b; do hf_arm ${m}_at4nokl $R/${m}_AT4nokl/merged baseline --thinking; done                 # smaller models
for x in "" _s2 _s3; do hf_arm 9b_at4nokl$x $R/9b_AT4nokl$x/merged baseline --thinking; done
for d in 27b_AT4g78_s0 27b_AT4g78_s2 27b_AT4g78_s3 27b_AT4gR78_s0 27b_AT4gyo_s0 27b_AT4gyo_s2 27b_AT4gyo_s3; do
  hf_arm ${d/AT4/at4} $R/$d/merged baseline --thinking; done                                                  # training to fail by age
python scripts/paper/freeze_snapshot.py
