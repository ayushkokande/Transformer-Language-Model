#!/usr/bin/env bash
# Full TinyStories pipeline: data, BPE, tokenize, train, sample.
# Re-running skips the data steps that are already done.
#
#   bash scripts/run_tinystories_main.sh
#   MAX_ITERS=50000 bash scripts/run_tinystories_main.sh
#   D_MODEL=256 LAYERS=4 HEADS=4 D_FF=512 bash scripts/run_tinystories_main.sh   # small model for testing
#
# Defaults: 100k iters, ctx 256, batch 64, d_model 512, 6 layers (28.9M params).
# That's about 1.6B tokens, roughly 3 passes over the training set.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VOCAB_SIZE="${VOCAB_SIZE:-10000}"
MAX_ITERS="${MAX_ITERS:-100000}"
NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
CTX="${CTX:-256}"
BATCH="${BATCH:-64}"
D_MODEL="${D_MODEL:-512}"
LAYERS="${LAYERS:-6}"
HEADS="${HEADS:-8}"
D_FF="${D_FF:-1344}"
ART="${ART:-artifacts}"
DATA="${DATA:-data}"
DEVICE="${DEVICE:-cuda}"

echo "==> Config: vocab=$VOCAB_SIZE iters=$MAX_ITERS ctx=$CTX batch=$BATCH"
echo "           d_model=$D_MODEL layers=$LAYERS heads=$HEADS d_ff=$D_FF nproc=$NPROC device=$DEVICE"

echo "==> [0-2/4] Deps, download, BPE, tokenize"
VOCAB_SIZE="$VOCAB_SIZE" NPROC="$NPROC" ART="$ART" DATA="$DATA" bash scripts/prepare_data.sh

echo "==> [3/4] Train Transformer LM"
uv run python -m student.train \
  --train_data "$ART/train.npy" --val_data "$ART/val.npy" \
  --vocab_size "$VOCAB_SIZE" --context_length "$CTX" --batch_size "$BATCH" \
  --d_model "$D_MODEL" --num_layers "$LAYERS" --num_heads "$HEADS" --d_ff "$D_FF" \
  --max_iters "$MAX_ITERS" --cosine_cycle_iters "$MAX_ITERS" \
  --checkpoint_dir "$ART/checkpoints" --device "$DEVICE"

echo "==> [4/4] Sample from final checkpoint"
CKPT="$ART/checkpoints/checkpoint_${MAX_ITERS}.pt"
uv run python -m student.decode \
  --checkpoint "$CKPT" --vocab_json "$ART/vocab.json" --merges_txt "$ART/merges.txt" \
  --prompt "Once upon a time" --max_new_tokens 200 --temperature 0.8 --top_p 0.95 \
  --device "$DEVICE"

echo "==> Done. Checkpoint: $CKPT"
