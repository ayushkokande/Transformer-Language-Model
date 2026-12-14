#!/usr/bin/env bash
# Architecture ablations at the base config (see _train_common.sh).
# BASE_LR should be the best LR from run_lr_sweep.sh.
#
#   BASE_LR=1e-3 bash scripts/run_ablations.sh
#
# Results go to $RESULTS/ablations/<name>.{csv,json,log}. Finished runs are skipped.

source "$(dirname "${BASH_SOURCE[0]}")/_train_common.sh"

: "${BASE_LR:?Set BASE_LR, e.g. BASE_LR=1e-3 (choose it from the LR sweep results)}"
LR_DIV4="$(calc "$BASE_LR / 4")"
OUT=$RESULTS/ablations

check_prereqs
echo "==> Ablations: BASE_LR=$BASE_LR (BASE_LR/4=$LR_DIV4) seed=$SEED device=$DEVICE"

run_one "$OUT/base.csv"              "$STEPS" base              --lr "$BASE_LR"
run_one "$OUT/norm_none.csv"         "$STEPS" norm_none         --lr "$BASE_LR" --norm none
run_one "$OUT/norm_none_lr_div4.csv" "$STEPS" norm_none_lr_div4 --lr "$LR_DIV4" --norm none
run_one "$OUT/norm_post.csv"         "$STEPS" norm_post         --lr "$BASE_LR" --norm post
run_one "$OUT/pos_none.csv"          "$STEPS" pos_none          --lr "$BASE_LR" --pos none
run_one "$OUT/ffn_silu.csv"          "$STEPS" ffn_silu          --lr "$BASE_LR" --ffn silu --d_ff 2048

report_and_exit
