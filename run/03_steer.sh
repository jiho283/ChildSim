#!/usr/bin/env bash
# Steering: the reality direction r of each run, its norm-matched random control, the calibration on the 78 stories
# at a grid of strengths, and the per-age strength (schedule) that reaches the children's false-belief rate.
# The released data/steer/ already holds every output below (directions, calibrations, schedules); rerun to reproduce.
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPUS2
CAL="--episodes data/steer/long_calib.json --ep-reps 2 --layers 24"            # reasoning trace, then answer
PICK="--tb-floor 0 --ctrl-floor 0.45 --none-ceiling 0.35 --targets data/steer/targets_wl_78.json"   # first crossing of the target

# (released) the 120 vector stories: $B stories        -> data/steer/fb_stories.json
for r in 1 2 3; do
  M=$(model $r)
  # 1. r: reality answer minus belief answer at the answer's last token, four age prompts, reasoning off
  $B extract-answer --model $M --vectors $(vec $r)
  python scripts/steer/random_direction.py --like $(vec $r) --seed ${RSEED[$r]} --out $(rvec $r)
  # 2. unsteered calibration cells
  $B calibrate-ep $CAL --model $M --vectors $(vec $r) --tag lc${A0[$r]}a0- --alphas 0
  # 3. calibration grid per arm (the grid of each released calib_*P_L24.json), merge, pick the schedule
  for arm in T "" A R RT; do
    key=${NM[$r]}$arm
    [ -f data/steer/calib_lc${key}P_L24.json ] || continue           # answer only (A) and some random arms: run 1 only
    case $arm in T|RT) ph=trace;; A) ph=answer;; *) ph=both;; esac
    case $arm in R|RT) V=$(rvec $r);; *) V=$(vec $r);; esac
    grid=$(python scripts/steer/grid_of.py data/steer/calib_lc${key}P_L24.json)
    for a in $grid; do $B calibrate-ep $CAL --model $M --vectors $V --tag lc${key}a$a- --alphas $a --steer-phase $ph; done
    python scripts/steer/merge_calib.py --key $key --a0 data/steer/calib_lc${A0[$r]}a0-L24.json --alphas $grid
    $B pick $PICK --tag lc${key}P_ --vectors $V --schedule-out schedule_lc${key}P_wl78.json
  done
done
# 4. matched both-phase (runs 2, 3): both phases at the false-belief rate trace-only steering reaches
for r in 2 3; do python scripts/steer/match_schedule.py --both ${NM[$r]} --trace ${NM[$r]}T --out ${NM[$r]}M; done
# 5. four more random draws on run 1, trace only, age 4
for d in 3010 3011 3012 3013; do
  python scripts/steer/random_direction.py --like $(vec 1) --seed $d --out random_vectors_27b_at4own_s$d.pt
  $B calibrate-ep $CAL --model $(model 1) --vectors random_vectors_27b_at4own_s$d.pt --tag lc27b_at4ownR${d}T- \
      --alphas 12 16 20 24 --steer-phase trace --cal-bins 4
  python scripts/steer/pick_random_draw.py --draw $d
done
# 5b. three of these draws with both phases steered, on the full grid as in step 3 (Tables F1, F2)
for d in 3010 3011 3012; do
  key=27b_at4ownR$d; V=random_vectors_27b_at4own_s$d.pt
  grid=$(python scripts/steer/grid_of.py data/steer/calib_lc${key}P_L24.json)
  for a in $grid; do $B calibrate-ep $CAL --model $(model 1) --vectors $V --tag lc${key}a$a- --alphas $a --steer-phase both; done
  python scripts/steer/merge_calib.py --key $key --a0 data/steer/calib_lc${A0[1]}a0-L24.json --alphas $grid
  $B pick $PICK --tag lc${key}P_ --vectors $V --schedule-out schedule_lc${key}P_wl78.json
done
# 6. text in the trace instead of steering: three written levels (and the ability lines) after <think>, no steering
for r in 1 2 3; do
  for lv in L1 L2 L3; do $B calibrate-ep $CAL --model $(model $r) --vectors $(vec $r) --tag lctx${lv}_${NM[$r]}- --alphas 0 \
      --steer-phase trace --cal-bins 4 5-6 --trace-prefix-json data/steer/trace_text_$lv.json; done
  python scripts/steer/pick_trace_text.py --key ${NM[$r]}
done
$B calibrate-ep $CAL --model $(model 1) --vectors $(vec 1) --tag lctxability_27b_at4own- --alphas 0 --steer-phase trace \
    --cal-bins 4 5-6 --trace-prefix-json data/steer/trace_text_ability.json
# 7. calibration rate measured at the deployed (interpolated) strengths (Table F2)
for spec in "Ts0 1 trace T" "Bs0 1 both " "Bs2 2 both " "Bs3 3 both " "Ms2 2 both M" "Ms3 3 both M" "Ts2 2 trace T" "Ts3 3 trace T"; do
  set -- $spec; nm=$1; r=$2; ph=$3; key=${NM[$r]}${4:-}
  for b in 4 5-6; do
    $B calibrate-ep $CAL --model $(model $r) --vectors $(vec $r) --tag lcmeas_${nm}_$b- --alphas $(alpha $key $b) \
        --steer-phase $ph --cal-bins $b
  done
done
# 8. appendix: layer sweep on the calibration stories (age 4): strength scaled per layer so that alpha * ||v_l|| / ||h_l||
#    matches the layer-24 grid points 12 / 16 / 24
python scripts/paper/layer_norms.py --model $(model 1) --vectors $(vec 1) --layers 12 16 32 40 --ref-layer 24 --tag rev27b_at4own
for L in 12 16 32 40; do for ph in trace answer; do
  c=$(python -c "import json; print(json.load(open('data/steer/layer_norms_rev27b_at4own.json'))['$L']['c'])")
  $B calibrate-ep $CAL --model $(model 1) --vectors $(vec 1) --tag rev_lsw_L${L}_${ph}_ --layers $L --steer-phase $ph --cal-bins 4 \
      --alphas $(python -c "print(' '.join(str(round($c*x,2)) for x in (12,16,24)))")
done; done
