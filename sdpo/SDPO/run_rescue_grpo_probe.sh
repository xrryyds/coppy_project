#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"

POOL=/home/xiongrengrong.xrr/SDCL_A_TOKEN/datasets/first_token_candidates_math_only.json
PY=/home/xiongrengrong.xrr/miniconda3/envs/xrr_new/bin/python

mkdir -p /home/xiongrengrong.xrr/SDCL_A_TOKEN/runs/rescue_grpo_math3ep
LOG=/home/xiongrengrong.xrr/SDCL_A_TOKEN/runs/rescue_grpo_math3ep/probe_10steps.log
exec > >(tee "$LOG") 2>&1

export DATA_PATH=datasets/math_only
export CANDIDATE_POOL_PATH="$POOL"
export TOKEN_ROLL_ENABLE=True
export TRAIN_RESCUED_WITH_GRPO=True
export N_TOKENS_PER_GROUP=8
export FILL_ROUNDS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['n_rounds'])" "$POOL")
export FILL_COEF=0
export TOTAL_STEPS=10
export TOTAL_EPOCHS=3
export GPU_MEM_UTIL=0.7
export PPO_MAX_TOKEN_LEN=16384
export TEST_FREQ=0
export VAL_BEFORE_TRAIN=False
export SAVE_FREQ=0
export RUN_TAG=rescuegrpo-probe

exec bash run_local_grpo_fill.sh probe
