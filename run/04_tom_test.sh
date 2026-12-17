#!/usr/bin/env bash
# The ToM test (Richardson et al. booklet, balanced option order, 8 episodes per age, reasoning trace <= 768 tokens):
# one process per arm and age -> saxe/steer_parts/<ARM>_<age>/, assembled into saxe/<ARM>/ and scored.
# Arm names are the ones the table scripts read (scripts/paper/review_*.py).
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPUS2
booklet(){ # ARM MODEL BIN ALPHA PHASE VECTORS [extra args]
  local arm=$1 m=$2 b=$3 al=$4 ph=$5 v=$6; shift 6
  python scripts/saxe_booklet_run.py --backend hf-steer --strategy baseline --reps 8 --seed 0 --model $m --model-label $arm \
      --thinking --bins $b --steer-vectors $v --steer-layer 24 --steer-alpha $al --steer-phase $ph --out-dir $P/${arm}_$b "$@"; }

for r in 1 2 3; do
  M=$(model $r)
  # unsteered model, all four ages
  for b in 4 5-6 7-8 9-10; do booklet ${HF0[$r]} $M $b 0 both $(vec $r); done
  python scripts/paper/assemble_arm.py --arm ${HF0[$r]}; score ${HF0[$r]}
  # steered arms at 4 and 5-6 (7-8 and 9-10 come from the unsteered arm: the schedules use alpha 0 there)
  #      out-prefix:key-suffix:phase:direction:out-suffix
  for spec in "BALT:T:trace:r:" "BALR::both:r:" "BALT:RT:trace:rand:R"; do
    IFS=: read pre arm ph dir suf <<< "$spec"
    key=${NM[$r]}$arm; out=${pre}_${NM[$r]}$suf
    if [ $dir = rand ]; then V=$(rvec $r); else V=$(vec $r); fi
    for b in 4 5-6; do booklet $out $M $b $(alpha $key $b) $ph $V; done
    python scripts/paper/assemble_arm.py --arm $out --alpha0 ${HF0[$r]}; score $out
  done
done
# answer only (run 1), matched both-phase (runs 2, 3), random draws 3010-3013 (run 1, age 4)
for b in 4 5-6; do booklet BALA_27b_at4own $(model 1) $b $(alpha 27b_at4ownA $b) answer $(vec 1); done
python scripts/paper/assemble_arm.py --arm BALA_27b_at4own --alpha0 HF_27b_at4nokl_s0; score BALA_27b_at4own
for r in 2 3; do out=BALM_${NM[$r]}
  for b in 4 5-6; do booklet $out $(model $r) $b $(alpha ${NM[$r]}M $b) both $(vec $r); done
  python scripts/paper/assemble_arm.py --arm $out --alpha0 ${HF0[$r]}; score $out; done
for d in 3010 3011 3012 3013; do out=BALT_27b_at4ownR$d
  booklet $out $(model 1) 4 $(alpha 27b_at4ownR${d}T 4) trace random_vectors_27b_at4own_s$d.pt
  python scripts/paper/assemble_arm.py --arm $out --bins 4; score $out; done
# text in the trace, no steering (the level picked per run and age; the ability lines on run 1)
for r in 1 2 3; do out=BALX_${NM[$r]}
  for b in 4 5-6; do booklet $out $(model $r) $b 0 trace $(vec $r) --trace-prefix-json data/steer/trace_text_picked_${NM[$r]}.json; done
  python scripts/paper/assemble_arm.py --arm $out --alpha0 ${HF0[$r]}; score $out; done
for b in 4 5-6; do booklet BALXA_27b_at4own $(model 1) $b 0 trace $(vec 1) --trace-prefix-json data/steer/trace_text_ability.json; done
python scripts/paper/assemble_arm.py --arm BALXA_27b_at4own --alpha0 HF_27b_at4nokl_s0; score BALXA_27b_at4own

# judge validation against the original coders on the children's own explanations (Table D3): the Gemini row, then the
# GPT-5.6 Luna row (accuracy .895, kappa .77); both print their numbers, verdicts cached in data/external/saxe_tom_booklet/
python scripts/saxe_booklet_score.py --validate-judge --judge-backend gemini
python scripts/saxe_booklet_score.py --validate-judge --judge-backend gpt
# second rater for the error-type labels (App. D.3): Gemini, then GPT-5.6 Luna, label the children's failed explanations;
# the GPT run reports the agreement (raw .79, kappa .72) -> data/generated/eng/paper/saxe_error_types_gpt_children.{json,md}
python scripts/saxe_error_types.py --children-only
python scripts/saxe_error_types.py --judge gpt --children-only
# appendix: answer-only at a fixed strength 16, age 4
booklet BALA16_27b_at4own $(model 1) 4 16 answer $(vec 1)
python scripts/paper/assemble_arm.py --arm BALA16_27b_at4own --bins 4; score BALA16_27b_at4own
# handing both-phase traces, as text, to an unsteered answer pass (age 4; talk in 05_talk.sh)
for r in 1 2 3; do src=BALR_${NM[$r]}
  python scripts/paper/transplant.py booklet --model $(model $r) --rows saxe/steer_parts/${src}_4/booklet_B2_4.jsonl \
      --episodes saxe/steer_parts/${src}_4/episodes_B2.jsonl --out saxe/XPB_${NM[$r]}; score XPB_${NM[$r]}; done
python scripts/paper/freeze_snapshot.py
