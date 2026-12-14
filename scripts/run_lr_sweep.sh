#!/usr/bin/env bash
# LR sweep of the base config (see _train_common.sh).
#
#   bash scripts/run_lr_sweep.sh
#   LRS="3e-4 1e-3" bash scripts/run_lr_sweep.sh
#
# Results go to $RESULTS/lr_sweep/lr_<lr>.{csv,json,log}. Finished runs are skipped.

source "$(dirname "${BASH_SOURCE[0]}")/_train_common.sh"

LRS="${LRS:-3e-4 1e-3 3e-3 1e-2 3e-2}"
OUT=$RESULTS/lr_sweep

check_prereqs
echo "==> LR sweep: $LRS steps=$STEPS max_grad_norm=$MAX_GRAD_NORM seed=$SEED device=$DEVICE"

for lr in $LRS; do
  run_one "$OUT/lr_$lr.csv" "$STEPS" "lr_$lr" --lr "$lr"
done

report_and_exit
