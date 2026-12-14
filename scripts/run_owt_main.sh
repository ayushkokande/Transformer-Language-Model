#!/usr/bin/env bash
# OWT main run: same model and hyperparameters as the TinyStories main run
# (run_tinystories_main.sh defaults), but on OWT with the 32K tokenizer. Samples a few prompts at the end.
#
#   bash scripts/run_owt_main.sh
#   MAX_ITERS=40000 bash scripts/run_owt_main.sh
#
# Writes results/owt/main.{csv,json,log}, results/owt/generate.txt and
# checkpoints under artifacts_owt/checkpoints/.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ART_OWT="${ART_OWT:-artifacts_owt}"
VOCAB_SIZE="${VOCAB_SIZE:-32000}"
MAX_ITERS="${MAX_ITERS:-100000}"
CKPT_EVERY="${CKPT_EVERY:-$((MAX_ITERS / 5))}"
VAL_EVERY="${VAL_EVERY:-1000}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-a1-owt}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"
OUT=results/owt
export PYTHONUNBUFFERED=1

for f in "$ART_OWT/train.npy" "$ART_OWT/val.npy" "$ART_OWT/vocab.json"; do
  [ -f "$f" ] || { echo "Missing $f. Run: bash scripts/prepare_owt.sh" >&2; exit 1; }
done
mkdir -p "$OUT"

echo "==> OWT main: iters=$MAX_ITERS ckpt_every=$CKPT_EVERY val_every=$VAL_EVERY extra='$EXTRA_FLAGS'"
# shellcheck disable=SC2086
uv run python -m student.train \
  --train_data "$ART_OWT/train.npy" --val_data "$ART_OWT/val.npy" \
  --vocab_size "$VOCAB_SIZE" --context_length 256 --batch_size 64 \
  --d_model 512 --num_layers 6 --num_heads 8 --d_ff 1344 \
  --lr 3e-4 --max_iters "$MAX_ITERS" --cosine_cycle_iters "$MAX_ITERS" \
  --val_every "$VAL_EVERY" \
  --checkpoint_dir "$ART_OWT/checkpoints" --checkpoint_every "$CKPT_EVERY" \
  --seed "$SEED" --device "$DEVICE" \
  --log_csv "$OUT/main.csv" \
  --wandb_project "$WANDB_PROJECT" --wandb_run_name owt_main \
  $EXTRA_FLAGS 2>&1 | tee "$OUT/main.log"

CKPT="$ART_OWT/checkpoints/checkpoint_${MAX_ITERS}.pt"
echo "==> Sampling from $CKPT"
{
  for prompt in "The" "In a recent study," "The city council voted"; do
    echo "### prompt: $prompt"
    uv run python -m student.decode \
      --checkpoint "$CKPT" --vocab_json "$ART_OWT/vocab.json" --merges_txt "$ART_OWT/merges.txt" \
      --context_length 256 --num_heads 8 \
      --prompt "$prompt" --max_new_tokens 256 --temperature 0.8 --top_p 0.95 --device "$DEVICE"
    echo
  done
} 2>&1 | tee "$OUT/generate.txt"

echo "==> Done. Checkpoint: $CKPT"
