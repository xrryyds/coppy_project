#!/bin/bash
# Matched GRPO control for run_fill_math3ep.sh: identical code, config, data, seed,
# and training grid, with token-roll/FILL disabled as the only algorithmic change.
set -uo pipefail
cd "$(dirname "$0")"

mkdir -p /home/xiongrengrong.xrr/SDCL_A_TOKEN/runs/fill_math3ep
LOG=/home/xiongrengrong.xrr/SDCL_A_TOKEN/runs/fill_math3ep/baseline_math_3ep.log
exec > >(tee "$LOG") 2>&1

export DATA_PATH=datasets/math_only
export CANDIDATE_POOL_PATH=/home/xiongrengrong.xrr/SDCL_A_TOKEN/datasets/first_token_candidates_math_only.json
export TOKEN_ROLL_ENABLE=False
export N_TOKENS_PER_GROUP=8
export FILL_ROUNDS=3
export TOTAL_EPOCHS=3
export GPU_MEM_UTIL=0.7
export PPO_MAX_TOKEN_LEN=16384
export TEST_FREQ=50
export SAVE_FREQ=0
export RUN_TAG=basemath-3ep-matched

echo "Matched GRPO baseline: MATH-only train (7498), both test (1819), 3 epochs = 702 steps"
echo "Same sdpo/SDPO checkout and srpo_v10 config as FILL; only token_roll.enable=False"
exec bash run_local_grpo_fill.sh full
