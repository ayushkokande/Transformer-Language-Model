# Shared settings and helpers for the sweep / ablation scripts. Sourced, not run.
#
# Each run logs to its own CSV (train.py --log_csv), with the config in a .json
# and stdout in a .log next to it. DRY_RUN=1 prints the commands instead.
#
# Overridable from the environment:
#   STEPS=40000 VAL_EVERY=1000   full 327.68M-token budget (default is 5000 steps = 40.96M)
#   RESULTS=results/full         where the CSVs go (default results/)
#   MAX_GRAD_NORM=inf            turn gradient clipping off (default 1.0)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ART="${ART:-artifacts}"
TRAIN_DATA="${TRAIN_DATA:-$ART/train.npy}"
VAL_DATA="${VAL_DATA:-$ART/val.npy}"
VOCAB_SIZE="${VOCAB_SIZE:-10000}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-0}"
RESULTS="${RESULTS:-results}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
WANDB_PROJECT="${WANDB_PROJECT:-a1-ablations}"
CKPT_ROOT="${CKPT_ROOT:-$ART/checkpoints_ablations}"
export PYTHONUNBUFFERED=1  # so tee shows output live

# base config for every sweep / ablation run
D_MODEL=512
LAYERS=4
HEADS=16
D_FF=1344
CTX=256
BATCH=32
STEPS="${STEPS:-5000}"
VAL_EVERY="${VAL_EVERY:-250}"

FAILED_RUNS=()

check_prereqs() {
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  for f in "$TRAIN_DATA" "$VAL_DATA"; do
    if [ ! -f "$f" ]; then
      echo "Missing $f. Run: bash scripts/prepare_data.sh" >&2
      exit 1
    fi
  done
  # without a login wandb.init() sits at a prompt and the sweep hangs
  case "${WANDB_MODE:-}" in
    offline|disabled|dryrun) ;;
    *)
      if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" "$HOME/.netrc"; then
        echo "W&B is not logged in. Run 'uv run wandb login' or export WANDB_API_KEY" >&2
        echo "(or WANDB_MODE=offline to log locally only)." >&2
        exit 1
      fi
      ;;
  esac
}

# calc "1e-3 / 4" -> 0.00025
calc() { awk "BEGIN { printf \"%.6g\", $1 }"; }

# done = the CSV's last row is the final iteration (train.py always logs it)
run_complete() {
  local csv="$1" steps="$2"
  [ -s "$csv" ] || return 1
  [ "$(tail -n 1 "$csv" | cut -d, -f1)" = "$((steps - 1))" ]
}

# run_one <csv> <steps> <name> [extra train.py flags]
# extra flags go last so they override the base config
run_one() {
  local csv="$1" steps="$2" name="$3"
  shift 3
  local stem="${csv%.csv}"

  local cmd=(
    uv run python -m student.train
    --train_data "$TRAIN_DATA" --val_data "$VAL_DATA"
    --vocab_size "$VOCAB_SIZE" --context_length "$CTX"
    --d_model "$D_MODEL" --num_layers "$LAYERS" --num_heads "$HEADS" --d_ff "$D_FF"
    --batch_size "$BATCH" --max_grad_norm "$MAX_GRAD_NORM"
    --max_iters "$steps" --cosine_cycle_iters "$steps"
    --val_every "$VAL_EVERY"
    --checkpoint_dir "$CKPT_ROOT/$name" --checkpoint_every "$steps"
    --seed "$SEED" --device "$DEVICE"
    --log_csv "$csv"
    --wandb_project "$WANDB_PROJECT" --wandb_run_name "$name"
    "$@"
  )

  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry run] $name: ${cmd[*]}"
    return 0
  fi
  if run_complete "$csv" "$steps"; then
    echo "==> [$name] already complete ($csv), skipping"
    return 0
  fi
  if [ -e "$csv" ]; then
    # don't append a second run onto a half-finished CSV
    mv "$csv" "$stem.csv.partial"
    echo "==> [$name] moved incomplete $csv -> $stem.csv.partial"
  fi
  mkdir -p "$(dirname "$csv")"

  echo "==> [$name] steps=$steps flags: $*"
  if "${cmd[@]}" 2>&1 | tee "$stem.log"; then
    echo "==> [$name] done -> $csv"
  else
    echo "==> [$name] FAILED (see $stem.log)" >&2
    FAILED_RUNS+=("$name")
  fi
}

report_and_exit() {
  if [ "${#FAILED_RUNS[@]}" -gt 0 ]; then
    echo "==> Failed runs: ${FAILED_RUNS[*]}" >&2
    exit 1
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "==> Dry run only; nothing was trained."
  else
    echo "==> All runs complete."
  fi
}
