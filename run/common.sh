#!/usr/bin/env bash
# Shared settings for the run/ scripts (source it). Edit the GPU list and paths to your machine.
# 27B steering and generation use two 48 GB GPUs; training uses four (QLoRA, torchrun).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
export STEER_MAX_GPU_MEM=${STEER_MAX_GPU_MEM:-44GiB}      # per-GPU cap when the 27B model is split over two GPUs
export GEMINI_ROUTE=${GEMINI_ROUTE:-}                    # set to "gateway" to send Gemini calls to GATEWAY_BASE_URL
GPUS2=${GPUS2:-0,1}                                       # two GPUs for 27B inference
GPUS4=${GPUS4:-0,1,2,3}                                   # four GPUs for training

M27=Qwen/Qwen3.5-27B
M9=Qwen/Qwen3.5-9B
R=data/train_runs
K=data/steer/kl
S=data/generated/eng/saxe
P=$S/steer_parts
B="python scripts/steer/belief_steer.py"

# the three training runs of the child-style model (the paper's runs 1, 2, 3 = training seeds 0, 2, 3)
declare -A RUN=( [1]=kl_27b_AT4nokl [2]=kl_27b_AT4nokl_s2 [3]=kl_27b_AT4nokl_s3 )
declare -A SEED=( [1]=0 [2]=2 [3]=3 )
declare -A NM=( [1]=27b_at4own [2]=27b_at4nokl_s2own [3]=27b_at4nokl_s3own )      # steering key of each run
declare -A A0=( [1]=27b_at4nokl [2]=27b_at4nokl_s2 [3]=27b_at4nokl_s3 )           # its unsteered calibration key
declare -A HF0=( [1]=HF_27b_at4nokl_s0 [2]=HF_27b_at4nokl_s2 [3]=HF_27b_at4nokl_s3 )  # its unsteered ToM-test arm
declare -A RSEED=( [1]=3000 [2]=3020 [3]=3030 )                                    # seed of its random direction
model(){ echo $R/${RUN[$1]}/merged; }
vec(){ echo reality_vectors_${NM[$1]}.pt; }
rvec(){ echo random_vectors_${NM[$1]}.pt; }
# alpha of a schedule at one age:  alpha 27b_at4ownT 4
alpha(){ python -c "import json; print(json.load(open('data/steer/schedule_lc$1P_wl78.json'))['schedule']['$2']['alpha'])"; }
# score one ToM-test arm with the Gemini judge (explanation items) on the T0 item set
score(){ python scripts/saxe_booklet_score.py --arm $1=$S/$1 --judge llm --judge-backend gemini --tier T0 \
           --json-out $S/$1/report_gemini.json; }
