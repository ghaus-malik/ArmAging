#!/bin/bash
# Full P02-lite pipeline on one GPU. Waits until that GPU is free (another user may be on it).
# Usage: bash run_all.sh <gpu index>
GPU=${1:-0}
cd "$(dirname "$0")"
. ../venv/bin/activate
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 WANDB_MODE=disabled
mkdir -p results
wait_free() {
  # the GPU must stay below 3 GB used for N checks in a row, 2 minutes apart
  # (N=5 at start, 10 minutes, because another user runs back-to-back jobs; N=1 between stages)
  local need=${1:-1} ok=0
  while [ $ok -lt $need ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
    if [ "$used" -lt 3000 ]; then ok=$((ok+1)); else
      [ $ok -gt 0 ] || echo "$(date +%H:%M) GPU $GPU busy (${used} MiB used by someone else), waiting" >> results/wait_log.txt
      ok=0; fi
    if [ $ok -lt $need ]; then sleep 120; fi
  done
}
wait_free 5
echo "$(date +%H:%M) GPU $GPU free, starting" >> results/wait_log.txt
set -e
wait_free; python scripts/00_check_week0.py
wait_free; python scripts/01_sensitivity.py
python scripts/01b_max_levels.py | tee results/max_levels.txt
wait_free; python scripts/04_train_robust.py
wait_free; python scripts/02_timeline.py
wait_free; python scripts/03_responses.py
echo "$(date +%H:%M) ALL DONE" >> results/wait_log.txt
