#!/usr/bin/env bash
# Talk on the replay openings (test corpora, 500 openings per age): the model continues each real conversation at
# the child's turn; reasoning trace <= 256 tokens, answer <= 256. -> data/generated/eng/steer/<LABEL>/replay_<age>.jsonl
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPUS2
replay(){ # LABEL MODEL [args]
  local lab=$1 m=$2; shift 2
  python scripts/steer/form_steer.py replay --model $m --thinking --bins 4 5-6 7-8 9-10 --label $lab "$@"; }
steered(){ # LABEL RUN KEY VECTORS PHASE
  replay $1 $(model $2) --reality --real-vectors $4 --real-schedule schedule_lc$3P_wl78.json --steer-phase $5; }

replay q27_27b_at4nokl_hf $(model 1); replay hf_27b_at4nokl_s2 $(model 2); replay hf_27b_at4nokl_s3 $(model 3)   # unsteered
steered q27_27b_at4ownT_steered 1 27b_at4ownT $(vec 1) trace
steered q27_27b_at4nokl_s2ownT_steered 2 27b_at4nokl_s2ownT $(vec 2) trace
steered hfT_27b_at4nokl_s3ownT 3 27b_at4nokl_s3ownT $(vec 3) trace
steered q27_27b_at4own_steered 1 27b_at4own $(vec 1) both
steered q27_27b_at4nokl_s2own_steered 2 27b_at4nokl_s2own $(vec 2) both
steered q27_27b_at4nokl_s3own_steered 3 27b_at4nokl_s3own $(vec 3) both
steered q27_27b_at4ownRT_steered 1 27b_at4ownRT $(rvec 1) trace
steered hfT_27b_at4nokl_s2ownRT 2 27b_at4nokl_s2ownRT $(rvec 2) trace
steered hfT_27b_at4nokl_s3ownRT 3 27b_at4nokl_s3ownRT $(rvec 3) trace
steered hfA_27b_at4ownA 1 27b_at4ownA $(vec 1) answer
steered hfM_27b_at4nokl_s2ownM 2 27b_at4nokl_s2ownM $(vec 2) both
steered hfM_27b_at4nokl_s3ownM 3 27b_at4nokl_s3ownM $(vec 3) both
for d in 3010 3011 3012 3013; do
  python scripts/steer/form_steer.py replay --model $(model 1) --thinking --bins 4 --label hfT_27b_at4ownR${d}T --reality \
      --real-vectors random_vectors_27b_at4own_s$d.pt --real-schedule schedule_lc27b_at4ownR${d}TP_wl78.json --steer-phase trace; done
for r in 1 2 3; do python scripts/steer/form_steer.py replay --model $(model $r) --thinking --bins 4 5-6 --label hfX_${NM[$r]} \
    --steer-phase trace --trace-prefix-json data/steer/trace_text_picked_${NM[$r]}.json; done
python scripts/steer/form_steer.py replay --model $(model 1) --thinking --bins 4 5-6 --label hfXA_27b_at4own \
    --steer-phase trace --trace-prefix-json data/steer/trace_text_ability.json
# handing both-phase traces, as text, to an unsteered answer pass (appendix; age 4)
declare -A BOTH=( [1]=q27_27b_at4own_steered [2]=q27_27b_at4nokl_s2own_steered [3]=q27_27b_at4nokl_s3own_steered )
for r in 1 2 3; do python scripts/paper/transplant.py replay --model $(model $r) --src ${BOTH[$r]} --bin 4 --label hfXP_${NM[$r]}; done
# appendix: answer-only steering at fixed strengths 16 and 8 (age 4; schedules data/steer/schedule_rev27b_at4ownA{16,8}.json)
for a in 16 8; do python scripts/steer/form_steer.py replay --model $(model 1) --thinking --reality --real-vectors $(vec 1) \
    --real-schedule schedule_rev27b_at4ownA$a.json --steer-phase answer --bins 4 --label hfA${a}_27b_at4own; done
