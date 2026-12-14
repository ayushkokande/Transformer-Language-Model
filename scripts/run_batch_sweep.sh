#!/usr/bin/env bash
# Batch-size sweep with a fixed token budget, at BASE_LR (or at each of LRS).
#
#   BASE_LR=1e-3 bash scripts/run_batch_sweep.sh
#   BASE_LR=1e-3 BATCHES="64 128" LRS="2e-3 4e-3" bash scripts/run_batch_sweep.sh
#
# steps = TOKEN_BUDGET / (batch * 256). The default budget is the base run's
# STEPS x 32 x 256 (40.96M tokens), so bs 32 is the base run and the step counts
# come out whole (16: 10000, 32: 5000, 64: 2500, 128: 1250). Eval runs every
# VAL_TOKENS tokens so the val points line up when plotted against tokens.
#
# Results go to $RESULTS/batch_sweep/bs_<batch>.{csv,json,log}, or
# bs_<batch>_lr_<lr> for an LR other than BASE_LR. Finished runs are skipped.

source "$(dirname "${BASH_SOURCE[0]}")/_train_common.sh"

: "${BASE_LR:?Set BASE_LR, e.g. BASE_LR=1e-3 (choose it from the LR sweep results)}"
BATCHES="${BATCHES:-16 32 64 128}"
LRS="${LRS:-$BASE_LR}"
TOKEN_BUDGET="${TOKEN_BUDGET:-$((STEPS * BATCH * CTX))}"
VAL_TOKENS="${VAL_TOKENS:-$((VAL_EVERY * BATCH * CTX))}"
OUT=$RESULTS/batch_sweep

check_prereqs
echo "==> Batch sweep: batches=$BATCHES budget=$TOKEN_BUDGET tokens lrs=$LRS seed=$SEED"

for bs in $BATCHES; do
  steps=$((TOKEN_BUDGET / (bs * CTX)))
  val_every=$((VAL_TOKENS / (bs * CTX)))
  [ "$val_every" -ge 1 ] || val_every=1
  for lr in $LRS; do
    name="bs_$bs"
    [ "$lr" = "$BASE_LR" ] || name="bs_${bs}_lr_$lr"
    run_one "$OUT/$name.csv" "$steps" "$name" \
      --lr "$lr" --batch_size "$bs" --val_every "$val_every"
  done
done

report_and_exit
