#!/usr/bin/env bash
# The child-style model: Qwen3.5-27B, QLoRA, on CHILDES turns (with the model's own reasoning traces) + ToM story
# episodes. Our generated episodes, stories and their traces are released under data/; the steps that regenerate
# them with Gemini / GPT are listed but commented out (sampling is not deterministic; use the released files).
source "$(dirname "$0")/common.sh"
# Steps 1 and 3 generate traces with vLLM: run them in the separate vllm environment (README, Setup), e.g.
#   conda activate vllm; bash run/02_train.sh      (or run those lines by hand there). Training (step 4 on) uses childsim.

# 1. (vllm env) reasoning traces written by Qwen3.5-9B for every CHILDES slot; slots whose trace rejects the child's turn are
#    dropped (--drop-rejected). 8 / 6 shards here; run them on separate GPUs.
for i in 0 1 2 3 4 5 6 7; do python scripts/train/build_rationale_corpus.py --model $M9 --shard $i --num-shards 8; done
for i in 0 1; do python scripts/train/build_rationale_corpus.py --model $M9 --split dev --shard $i --num-shards 2; done
for i in 0 1 2 3 4 5; do python scripts/train/build_gold_rationale_corpus.py --shard $i --num-shards 6 \
    --out-root data/train_sft/rationale/gold_neutral; done
for i in 0 1; do python scripts/train/build_gold_rationale_corpus.py --split dev --shard $i --num-shards 2 \
    --out-root data/train_sft/rationale/gold_neutral; done

# 2. (released) CHILDES subset, two-option stories and their traces, ToM story episodes and their traces
# python scripts/train/kl_data.py subset            # -> data/steer/kl/subset.json (6,000 slots per age)
# python scripts/train/kl_data.py write             # Gemini: 150 stories per construct -> stories.json
# python scripts/train/kl_data.py traces            # Qwen3.5-9B -> story_traces_base.json
# python scripts/train/kl_data.py childvoice        # Gemini -> story_traces_child.json
# python scripts/train/episode_data.py write                               # Gemini -> episodes.json
# python scripts/train/episode_data.py write --set cov --n 450             # Gemini -> episodes_cov.json
# python scripts/train/episode_data.py traces                              # Gemini -> episode_traces.json
# python scripts/train/episode_data.py traces --episodes episodes_cov.json --traces-out episode_traces_cov.json
# (file arguments of kl_data.py / episode_data.py are names inside $K; of at4_graded.py / agegraded_episodes.py, inside
#  data/steer/agegraded)
python scripts/train/episode_data.py build --episodes episodes.json episodes_cov.json \
    --dst data/train_sft_ep3 --subset-out subset_ep3.json
python scripts/train/episode_data.py tracedir --traces episode_traces.json episode_traces_cov.json \
    --trace-name gold_ep3 --dst data/train_sft_ep3

# 3. (vllm env) the 27B model's own traces for the CHILDES rows of the subset (vLLM, tensor parallel 2)
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=$GPUS2 python scripts/train/build_gold_rationale_hf.py --model $M27 --tp 2 \
    --slots-file $K/subset_ep3.json --shard $s --num-shards 3 --out-root data/train_sft/rationale/gold_27b; done
for d in 0 1; do CUDA_VISIBLE_DEVICES=$GPUS2 python scripts/train/build_gold_rationale_hf.py --model $M27 --tp 2 \
    --split dev --shard $d --num-shards 2 --out-root data/train_sft/rationale/gold_27b_dev; done
T=data/train_sft/rationale/gold_ep3_27b/eng; mkdir -p $T
for f in data/train_sft/rationale/gold_27b/eng/shard0*.jsonl data/train_sft/rationale/gold_27b_dev/eng/dev_shard0*.jsonl \
         data/train_sft/rationale/gold_ep3/eng/episodes.jsonl; do ln -sf $(realpath $f) $T/$(basename $f); done

# 4. training, three runs (seeds 0, 2, 3), then merge each adapter (vLLM and the steering code load merged weights)
COMMON27="--preset qwen3.5-27b --qlora --per-bin-cap 20000 --epochs 1 --batch-size 2 --grad-accum 16 --gradient-checkpointing
  --eval-every 250 --save-every 1000 --lr 1e-4 --lora-target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
  --lora-exclude-modules mtp,visual"
for r in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPUS4 torchrun --nproc_per_node 4 scripts/train/sft.py $COMMON27 \
      --sft-dir data/train_sft_ep3 --slots-file $K/subset_ep3.json --trace-dir data/train_sft/rationale/gold_ep3_27b \
      --drop-rejected --story-rows child --seed ${SEED[$r]} --out-dir $R/${RUN[$r]}
  CUDA_VISIBLE_DEVICES="" python scripts/train/merge_adapter.py --run $R/${RUN[$r]} --verify
done

# 5. calibration stories for steering (released: data/steer/long_calib.json)
# python scripts/steer/long_calib.py write --n 80                      # GPT-5.6 Luna; 78 stories kept

# 6. appendix models -------------------------------------------------------------------------------------------
# turns only (no episodes, no story rows): the same flags on the full SFT corpus, seeds 0, 1, 2
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=$GPUS4 torchrun --nproc_per_node 4 scripts/train/sft.py $COMMON27 --seed $s \
    --out-dir $R/sft_qwen3.5-27b_nlsep_s$s; CUDA_VISIBLE_DEVICES="" python scripts/train/merge_adapter.py --run $R/sft_qwen3.5-27b_nlsep_s$s --verify; done
# smaller models (bf16 LoRA, the 9B traces): 2B and 4B (one run each)
for m in 2b 4b; do python scripts/train/sft.py --preset qwen3.5-$m --sft-dir data/train_sft_ep3 --slots-file $K/subset_ep3.json \
    --trace-dir data/train_sft/rationale/gold_ep3 --drop-rejected --story-rows child --per-bin-cap 20000 --epochs 1 --batch-size 4 \
    --grad-accum 8 --gradient-checkpointing --eval-every 250 --save-every 0 --seed 0 \
    --lora-target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --lora-exclude-modules mtp,visual \
    --out-dir $R/${m}_AT4nokl; python scripts/train/merge_adapter.py --run $R/${m}_AT4nokl --verify; done
# 9B: three runs (seeds 0, 2, 3), the same recipe on one GPU with 16 examples per step
for s in 0 2 3; do out=$R/9b_AT4nokl$([ $s = 0 ] || echo _s$s)
  python scripts/train/sft.py --preset qwen3.5-9b --sft-dir data/train_sft_ep3 --slots-file $K/subset_ep3.json \
    --trace-dir data/train_sft/rationale/gold_ep3 --drop-rejected --story-rows child --per-bin-cap 20000 --epochs 1 --batch-size 4 \
    --grad-accum 4 --gradient-checkpointing --eval-every 250 --save-every 0 --seed $s \
    --lora-target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --lora-exclude-modules mtp,visual \
    --out-dir $out; python scripts/train/merge_adapter.py --run $out --verify; done
# training to fail by age: episode answers wrong at the literature rate of each age (released: data/steer/agegraded/)
# python scripts/train/at4_graded.py annotate                         # Gemini -> agegraded/at4_episodes.json
# which child answers each question wrong (offline, seeded; reproduces the released *_assembled.json byte for byte).
# 7-8 uses the W&L-based 7-8 targets; the other ages keep the first draw (--base ... --redraw 7-8).
# python scripts/train/at4_graded.py assemble --assembled at4g_assembled.json
# python scripts/train/at4_graded.py assemble --targets data/steer/targets_wl_78.json --base at4g_assembled.json \
#     --redraw 7-8 --assembled at4g78_assembled.json
# python scripts/train/at4_graded.py assemble --reasons reality --assembled at4gR_assembled.json
# python scripts/train/at4_graded.py assemble --targets data/steer/targets_wl_78.json --reasons reality \
#     --base at4gR_assembled.json --redraw 7-8 --assembled at4gR78_assembled.json
# python scripts/train/at4_graded.py assemble --all-correct --iid --assembled at4c_assembled.json
# for v in g78 gR78 c; do                                              # Gemini -> agegraded/at4${v}_traces.json
#   python scripts/train/agegraded_episodes.py traces --assembled at4${v}_assembled.json --traces-out at4${v}_traces.json; done
python scripts/train/agegraded_episodes.py build --assembled at4g78_assembled.json \
    --traces-out at4g78_traces.json --dst data/train_sft_at4g78 --subset-out subset_at4g78.json \
    --trace-name gold_at4g78
T=data/train_sft/rationale/gold_at4g78_27b/eng; mkdir -p $T
for f in data/train_sft/rationale/gold_27b/eng/shard0*.jsonl data/train_sft/rationale/gold_27b_dev/eng/dev_shard0*.jsonl \
         data/train_sft/rationale/gold_at4g78/eng/episodes.jsonl; do ln -sf $(realpath $f) $T/$(basename $f); done
for s in 0 2 3; do CUDA_VISIBLE_DEVICES=$GPUS4 torchrun --nproc_per_node 4 scripts/train/sft.py $COMMON27 \
    --sft-dir data/train_sft_at4g78 --slots-file $K/subset_at4g78.json --trace-dir data/train_sft/rationale/gold_at4g78_27b \
    --drop-rejected --seed $s --out-dir $R/27b_AT4g78_s$s; CUDA_VISIBLE_DEVICES="" python scripts/train/merge_adapter.py --run $R/27b_AT4g78_s$s --verify; done
# appendix variants: reality-bias reasons (seed 0) and wrong answers at 4 and 5-6 only (seeds 0, 2, 3)
python scripts/train/agegraded_episodes.py build --assembled at4gR78_assembled.json \
    --traces-out at4gR78_traces.json --dst data/train_sft_at4gR78 --subset-out subset_at4gR78.json \
    --trace-name gold_at4gR78
python scripts/train/agegraded_episodes.py build --assembled at4c_assembled.json \
    --traces-out at4c_traces.json --dst data/train_sft_at4c --subset-out subset_at4c.json --trace-name gold_at4c
python scripts/paper/build_at4gyo.py            # -> data/train_sft_at4gyo, subset_at4gyo.json, gold_at4gyo{,_27b}
for v in gR78 gyo; do
  T=data/train_sft/rationale/gold_at4${v}_27b/eng; mkdir -p $T
  for f in data/train_sft/rationale/gold_27b/eng/shard0*.jsonl data/train_sft/rationale/gold_27b_dev/eng/dev_shard0*.jsonl; do
    ln -sf $(realpath $f) $T/$(basename $f); done
  ln -sf $(realpath data/train_sft/rationale/gold_at4${v}/eng/episodes.jsonl) $T/episodes.jsonl
done
CUDA_VISIBLE_DEVICES=$GPUS4 torchrun --nproc_per_node 4 scripts/train/sft.py $COMMON27 --sft-dir data/train_sft_at4gR78 \
    --slots-file $K/subset_at4gR78.json --trace-dir data/train_sft/rationale/gold_at4gR78_27b --drop-rejected --seed 0 \
    --out-dir $R/27b_AT4gR78_s0
for s in 0 2 3; do CUDA_VISIBLE_DEVICES=$GPUS4 torchrun --nproc_per_node 4 scripts/train/sft.py $COMMON27 --sft-dir data/train_sft_at4gyo \
    --slots-file $K/subset_at4gyo.json --trace-dir data/train_sft/rationale/gold_at4gyo_27b --drop-rejected --seed $s \
    --out-dir $R/27b_AT4gyo_s$s; done
for d in 27b_AT4gR78_s0 27b_AT4gyo_s0 27b_AT4gyo_s2 27b_AT4gyo_s3; do CUDA_VISIBLE_DEVICES="" python scripts/train/merge_adapter.py --run $R/$d --verify; done
