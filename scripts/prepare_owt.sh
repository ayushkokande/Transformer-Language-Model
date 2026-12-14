#!/usr/bin/env bash
# OpenWebText data: download the OWT sample, train a 32K BPE, tokenize to artifacts_owt/.
# Same steps as prepare_data.sh; anything that already exists is skipped.
#
#   bash scripts/prepare_owt.sh
#
# BPE stats (time, peak memory, longest token) go to results/owt/bpe_timing.txt.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VOCAB_SIZE="${VOCAB_SIZE:-32000}"
NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
ART_OWT="${ART_OWT:-artifacts_owt}"
DATA="${DATA:-data}"

TRAIN_TXT="$DATA/owt_train.txt"
VAL_TXT="$DATA/owt_valid.txt"
BASE="https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main"

echo "==> [owt 1/4] Sync deps"
uv sync

echo "==> [owt 2/4] Download OpenWebText sample"
mkdir -p "$DATA"
for split in train valid; do
  txt="$DATA/owt_$split.txt"
  if [ ! -f "$txt" ]; then
    wget -q --show-progress -O "$txt.gz" "$BASE/owt_$split.txt.gz"
    gunzip -f "$txt.gz"
  fi
done

echo "==> [owt 3/4] Train BPE tokenizer (vocab $VOCAB_SIZE)"
if [ ! -f "$ART_OWT/vocab.json" ]; then
  uv run python -m student.train_bpe \
    --input_path "$TRAIN_TXT" --vocab_size "$VOCAB_SIZE" \
    --out_dir "$ART_OWT" --num_processes "$NPROC" \
    --timing_out results/owt/bpe_timing.txt
else
  echo "    (skip: $ART_OWT/vocab.json exists)"
fi

echo "==> [owt 4/4] Tokenize train + val -> .npy"
[ -f "$ART_OWT/train.npy" ] || uv run python -m student.tokenize_dataset \
  --input_path "$TRAIN_TXT" --vocab_json "$ART_OWT/vocab.json" --merges_txt "$ART_OWT/merges.txt" \
  --output_path "$ART_OWT/train.npy" --num_processes "$NPROC"
[ -f "$ART_OWT/val.npy" ] || uv run python -m student.tokenize_dataset \
  --input_path "$VAL_TXT" --vocab_json "$ART_OWT/vocab.json" --merges_txt "$ART_OWT/merges.txt" \
  --output_path "$ART_OWT/val.npy" --num_processes "$NPROC"

echo "==> OWT data ready: $ART_OWT/train.npy $ART_OWT/val.npy"
