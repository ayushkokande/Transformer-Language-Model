#!/usr/bin/env bash
# TinyStories data: deps, download, 10K BPE, tokenize to artifacts/{train,val}.npy.
# Steps whose output already exists are skipped, so results/tinystories/bpe_timing.txt only
# gets written when the tokenizer is actually trained.
#
#   bash scripts/prepare_data.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VOCAB_SIZE="${VOCAB_SIZE:-10000}"
NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
ART="${ART:-artifacts}"
DATA="${DATA:-data}"

TRAIN_TXT="$DATA/TinyStoriesV2-GPT4-train.txt"
VAL_TXT="$DATA/TinyStoriesV2-GPT4-valid.txt"
BASE="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"

echo "==> [prep 1/4] Sync deps"
uv sync

echo "==> [prep 2/4] Download TinyStories"
mkdir -p "$DATA"
[ -f "$TRAIN_TXT" ] || wget -q --show-progress -O "$TRAIN_TXT" "$BASE/TinyStoriesV2-GPT4-train.txt"
[ -f "$VAL_TXT" ]   || wget -q --show-progress -O "$VAL_TXT"   "$BASE/TinyStoriesV2-GPT4-valid.txt"

echo "==> [prep 3/4] Train BPE tokenizer"
if [ ! -f "$ART/vocab.json" ]; then
  uv run python -m student.train_bpe \
    --input_path "$TRAIN_TXT" --vocab_size "$VOCAB_SIZE" \
    --out_dir "$ART" --num_processes "$NPROC" \
    --timing_out results/tinystories/bpe_timing.txt
else
  echo "    (skip: $ART/vocab.json exists; results/tinystories/bpe_timing.txt not regenerated)"
fi

echo "==> [prep 4/4] Tokenize train + val -> .npy"
[ -f "$ART/train.npy" ] || uv run python -m student.tokenize_dataset \
  --input_path "$TRAIN_TXT" --vocab_json "$ART/vocab.json" --merges_txt "$ART/merges.txt" \
  --output_path "$ART/train.npy" --num_processes "$NPROC"
[ -f "$ART/val.npy" ] || uv run python -m student.tokenize_dataset \
  --input_path "$VAL_TXT" --vocab_json "$ART/vocab.json" --merges_txt "$ART/merges.txt" \
  --output_path "$ART/val.npy" --num_processes "$NPROC"

echo "==> Data ready: $ART/train.npy $ART/val.npy"
