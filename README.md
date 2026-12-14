# Transformer Language Model from Scratch

A decoder-only Transformer language model written in plain PyTorch: byte-level BPE tokenizer,
RoPE, SwiGLU, RMSNorm, AdamW, cosine LR schedule, training loop and sampler. No Hugging Face
`transformers`. Trained on TinyStories and OpenWebText.

## What's in the repo

| Path | Contents |
|---|---|
| `student/` | The implementation (see below) |
| `tests/` | Unit tests, wired to the implementation through `tests/adapters.py` |
| `scripts/` | Data prep, the training / sweep / ablation runners and the plotting scripts |
| `results/` | Loss CSVs, run configs, samples and plots for every run reported below |
| `app.py`, `hf_space/` | Gradio playground for a trained checkpoint, and how to deploy it to HF Spaces |

Inside `student/`:

| File | What it does |
|---|---|
| `pretokenize.py`, `bpe.py`, `tokenizer.py` | GPT-2 style pre-tokenization, BPE training, encode / decode |
| `linear.py`, `embedding.py`, `rmsnorm.py`, `rope.py`, `softmax.py`, `swiglu.py` | Layers |
| `attention.py`, `lm.py` | Causal multi-head attention, Transformer block and LM (with the ablation switches) |
| `adamw.py`, `nn_utils.py` | AdamW; cross-entropy, gradient clipping, cosine LR schedule |
| `data.py`, `checkpointing.py` | Memory-mapped token data and batch sampling; save / load |
| `train_bpe.py`, `tokenize_dataset.py`, `train.py`, `decode.py` | Command line entry points (`uv run python -m student.<name>`) |

## Setup

The environment is managed with [`uv`](https://github.com/astral-sh/uv) (`pip install uv` or `brew install uv`).
`uv run` resolves and activates it on first use:

```sh
uv run pytest
```

`tests/test_lm_ablations.py` checks that the default model still matches the reference snapshot and
that each ablation switch changes what it should.

## Data

`bash scripts/prepare_data.sh` downloads TinyStories, trains a 10K-vocab BPE tokenizer and tokenizes
both splits into `artifacts/{train,val}.npy`. Steps whose output already exists are skipped.

`bash scripts/prepare_owt.sh` does the same for the OpenWebText sample with a 32K vocab, writing to
`artifacts_owt/`. It needs about 16 GB of disk for the raw text.

## Ablation switches

`student/train.py` defaults to the main architecture. These flags change it:

| Flag | Values | Effect |
|---|---|---|
| `--norm` | `pre` (default), `post`, `none` | `post`: `x = ln1(x + attn(x)); x = ln2(x + ffn(x))`. `none`: no norm layers at all, including the final one. |
| `--pos` | `rope` (default), `none` | `none`: no RoPE on Q and K, so no explicit position information. |
| `--ffn` | `swiglu` (default), `silu` | `silu`: `W2(SiLU(W1 x))`, no gate. Use `--d_ff 2048` to roughly match SwiGLU's parameter count at `--d_ff 1344`. |
| `--log_csv PATH` | path | Appends `iter,train_loss,val_loss,lr,wallclock_s` rows (val is blank on steps without an eval) and saves the run config next to it as `.json`. |
| `--seed N` | int | Seeds init and batch sampling. |

The final iteration is always evaluated, so every CSV ends with a val loss.

## Reproducing the results

Everything runs on one GPU. The scripts were written for RunPod but only need CUDA and `uv`.

```sh
# TinyStories data
bash scripts/prepare_data.sh

# W&B logging (or export WANDB_MODE=offline). Set WANDB_BASE_URL if your account is not on wandb.ai.
uv run wandb login

# Main model: 100k steps, ~1.6B tokens
bash scripts/run_tinystories_main.sh

# LR sweep of the small base config: 3e-4, 1e-3, 3e-3, 1e-2, 3e-2 (LRS="..." to choose)
bash scripts/run_lr_sweep.sh

# Ablations and batch-size sweep at the best LR from the sweep
BASE_LR=<lr> bash scripts/run_ablations.sh
BASE_LR=<lr> bash scripts/run_batch_sweep.sh
BASE_LR=<lr> BATCHES="64 128" LRS="2e-3 4e-3" bash scripts/run_batch_sweep.sh   # re-tune the LR

# Clipping comparison
RESULTS=results/clipping LRS="1e-3 1e-2" bash scripts/run_lr_sweep.sh

# Plots + the results table below (reads only the CSVs in results/)
uv run --with matplotlib python scripts/plot_ablations.py

# OpenWebText: tokenizer, tokenizer comparison, main model
bash scripts/prepare_owt.sh
uv run python scripts/tokenizer_experiments.py
bash scripts/run_owt_main.sh
uv run --with matplotlib python scripts/plot_owt.py

# Main-model loss curve (re-measures the checkpoints if the cache is missing)
uv run --with matplotlib python scripts/plot_loss_curve.py
```

The sweeps and ablations share a smaller base config: d_model 512, 4 layers, 16 heads, d_ff 1344,
context 256, batch 32, 5000 steps with a cosine schedule over all 5000, eval every 250 steps, seed 0.
That is 40.96M tokens per run. The scripts read a few settings from the environment:
`STEPS=40000 VAL_EVERY=1000 RESULTS=results/full` runs the same sweeps at 327.68M tokens per run,
and `MAX_GRAD_NORM=inf` turns clipping off.

| Script | Runs | Output |
|---|---|---|
| `run_lr_sweep.sh` | base at lr 3e-4, 1e-3, 3e-3, 1e-2, 3e-2 | `results/lr_sweep/lr_<lr>.csv` |
| `run_ablations.sh` | `base`; `norm_none` at BASE_LR and BASE_LR/4; `norm_post`; `pos_none`; `ffn_silu` (d_ff 2048) | `results/ablations/<name>.csv` |
| `run_batch_sweep.sh` | batch 16/32/64/128, same 40.96M tokens each (10000/5000/2500/1250 steps), at BASE_LR or each of LRS | `results/batch_sweep/bs_<batch>.csv`, `bs_<batch>_lr_<lr>.csv` |
| `run_owt_main.sh` | main-model config on OWT (32K vocab), 100k steps, then samples | `results/owt/main.csv`, `results/owt/generate.txt` |

Each run also leaves a `.json` (config and parameter count) and a `.log` next to its CSV. Rerunning a
script skips runs that already finished; a run that died partway has its CSV renamed to
`.csv.partial` and starts over. `DRY_RUN=1` prints the commands without training.

## Results

The main models and the original sweeps and ablations were trained with `--max_grad_norm 1.0`, but
because of a bug that has since been fixed, gradient clipping was never actually applied:
`model.parameters()` is a generator, and the old clipping function read it twice, so the second pass
that scales the gradients saw nothing. The short runs added later (`lr_sweep/lr_1e-1` and the
`batch_sweep/bs_*_lr_*` re-tunes) turn clipping off on purpose with `--max_grad_norm inf`, so every
short run compares like for like. The two runs in `results/clipping/` have it on, to show what it
changes.

### Main model (TinyStories)

28.9M parameters (d_model 512, 6 layers, 8 heads, d_ff 1344), context 256, batch 64, lr 3e-4,
100k steps. Final validation loss **1.216**. Losses below were measured on the saved checkpoints by
`scripts/plot_loss_curve.py` (cached in `results/tinystories/loss_curve.json`; delete it to re-measure).

![Loss curve](results/plots/tinystories_main.png)

Samples (prompt "Once upon a time", temperature 0.8, top-p 0.95) are in `results/tinystories/generate.txt`.

### Ablations and sweeps

Generated by `scripts/plot_ablations.py` from the CSVs in `results/`. A run only shows up once its CSV exists.

<!-- results-table:start -->
| Run | Flags | Final val loss |
|---|---|---|
| `ablations/base` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6344 |
| `ablations/norm_none` | `--norm none --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.8217 |
| `ablations/norm_none_lr_div4` | `--norm none --pos rope --ffn swiglu --d_ff 1344 --lr 0.00025 --batch_size 32 --max_iters 5000` | 2.2509 |
| `ablations/norm_post` | `--norm post --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6437 |
| `ablations/pos_none` | `--norm pre --pos none --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.7250 |
| `ablations/ffn_silu` | `--norm pre --pos rope --ffn silu --d_ff 2048 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6502 |
| `lr_sweep/lr_3e-4` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.0003 --batch_size 32 --max_iters 5000` | 1.8114 |
| `lr_sweep/lr_1e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6344 |
| `lr_sweep/lr_3e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.003 --batch_size 32 --max_iters 5000` | 2.0924 |
| `lr_sweep/lr_1e-2` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.01 --batch_size 32 --max_iters 5000` | 3.0681 |
| `lr_sweep/lr_3e-2` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.03 --batch_size 32 --max_iters 5000` | 3.6531 |
| `lr_sweep/lr_1e-1` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.1 --batch_size 32 --max_iters 5000` | 3.8265 |
| `batch_sweep/bs_16` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 16 --max_iters 10000` | 1.6346 |
| `batch_sweep/bs_32` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6344 |
| `batch_sweep/bs_64` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 64 --max_iters 2500` | 1.6982 |
| `batch_sweep/bs_64_lr_2e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.002 --batch_size 64 --max_iters 2500` | 1.6547 |
| `batch_sweep/bs_64_lr_4e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.004 --batch_size 64 --max_iters 2500` | 2.0955 |
| `batch_sweep/bs_128` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 128 --max_iters 1250` | 1.7821 |
| `batch_sweep/bs_128_lr_2e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.002 --batch_size 128 --max_iters 1250` | 1.6843 |
| `batch_sweep/bs_128_lr_4e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.004 --batch_size 128 --max_iters 1250` | 1.7066 |
| `clipping/lr_sweep/lr_1e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 5000` | 1.6342 |
| `clipping/lr_sweep/lr_1e-2` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.01 --batch_size 32 --max_iters 5000` | 2.6826 |
<!-- results-table:end -->

<!-- results-plots:start -->
**RMSNorm on vs. off**

![RMSNorm on vs. off](results/plots/rmsnorm_on_off.png)

**Pre-norm vs. post-norm**

![Pre-norm vs. post-norm](results/plots/pre_vs_post_norm.png)

**RoPE vs. no positional encoding**

![RoPE vs. no positional encoding](results/plots/rope_vs_nope.png)

**SwiGLU vs. SiLU feed-forward**

![SwiGLU vs. SiLU feed-forward](results/plots/swiglu_vs_silu.png)

**Learning-rate sweep**

![Learning-rate sweep](results/plots/lr_sweep.png)

**Batch size at an equal token budget**

![Batch size at an equal token budget](results/plots/batch_size_sweep.png)

**Batch size with the LR re-tuned for 64 and 128**

![Batch size with the LR re-tuned for 64 and 128](results/plots/batch_size_retuned.png)

**Gradient clipping on vs. off**

![Gradient clipping on vs. off](results/plots/clipping_on_off.png)
<!-- results-plots:end -->

**Learning rate.** 1e-3 is the best of the sweep. Above that, nothing diverges to NaN: the runs spike
early and then stall. At 1e-1 the loss jumps to 7.6 around step 20, recovers, and ends at 3.83 (3e-2:
3.65). A likely reason: Adam scales each update to roughly the size of the learning rate whatever the
gradient size, so a too-high LR keeps the model bouncing around a poor solution instead of blowing up.

**Batch size.** At lr 1e-3, batch 64 and 128 come out worse than 16 and 32 at the same token budget
(1.698 and 1.782 against 1.634). Most of that gap comes from the LR, not the batch size: at 2e-3
batch 64 reaches 1.655 and batch 128 reaches 1.684, while 4e-3 is too high for both (2.095 and
1.707). Bigger batches take fewer steps for the same tokens, so they need a bigger LR to keep up.

**Gradient clipping.** At lr 1e-3 clipping makes no difference (1.6342 with, 1.6344 without). At lr
1e-2 it helps a lot, 2.683 against 3.068, and removes the loss spike around step 1000, but that LR is
still far worse than 1e-3. So the clipping bug barely matters for the runs at the chosen LR.

### Full token budget (327.68M tokens)

The same sweeps and ablations at the full budget: 40,000 steps at batch 32 (327.68M tokens, about 0.6
passes over the training set), the cosine schedule over all 40,000 steps, eval every 1,000 steps, and
gradient clipping at 1.0, which works in these runs. Made with `STEPS=40000 VAL_EVERY=1000
RESULTS=results/full`; the table and plots come from `scripts/plot_ablations.py --results_dir
results/full --readme_tag results-full`. `ablations/base` and `batch_sweep/bs_32` have exactly the
config of `lr_sweep/lr_1e-3`, so they are copies of that run rather than separate trainings.

<!-- results-full-table:start -->
| Run | Flags | Final val loss |
|---|---|---|
| `ablations/base` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3392 |
| `ablations/norm_none` | `--norm none --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | nan (diverged) |
| `ablations/norm_none_lr_div4` | `--norm none --pos rope --ffn swiglu --d_ff 1344 --lr 0.00025 --batch_size 32 --max_iters 40000` | 1.4427 |
| `ablations/norm_post` | `--norm post --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3656 |
| `ablations/pos_none` | `--norm pre --pos none --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3981 |
| `ablations/ffn_silu` | `--norm pre --pos rope --ffn silu --d_ff 2048 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3438 |
| `lr_sweep/lr_3e-4` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.0003 --batch_size 32 --max_iters 40000` | 1.4047 |
| `lr_sweep/lr_1e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3392 |
| `lr_sweep/lr_3e-3` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.003 --batch_size 32 --max_iters 40000` | 1.8753 |
| `lr_sweep/lr_1e-2` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.01 --batch_size 32 --max_iters 40000` | 2.1708 |
| `batch_sweep/bs_16` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 16 --max_iters 80000` | 1.3182 |
| `batch_sweep/bs_32` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 32 --max_iters 40000` | 1.3392 |
| `batch_sweep/bs_64` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 64 --max_iters 20000` | 1.3488 |
| `batch_sweep/bs_128` | `--norm pre --pos rope --ffn swiglu --d_ff 1344 --lr 0.001 --batch_size 128 --max_iters 10000` | 1.3738 |
<!-- results-full-table:end -->

<!-- results-full-plots:start -->
**RMSNorm on vs. off**

![RMSNorm on vs. off](results/full/plots/rmsnorm_on_off.png)

**Pre-norm vs. post-norm**

![Pre-norm vs. post-norm](results/full/plots/pre_vs_post_norm.png)

**RoPE vs. no positional encoding**

![RoPE vs. no positional encoding](results/full/plots/rope_vs_nope.png)

**SwiGLU vs. SiLU feed-forward**

![SwiGLU vs. SiLU feed-forward](results/full/plots/swiglu_vs_silu.png)

**Learning-rate sweep**

![Learning-rate sweep](results/full/plots/lr_sweep.png)

**Batch size at an equal token budget**

![Batch size at an equal token budget](results/full/plots/batch_size_sweep.png)
<!-- results-full-plots:end -->

**Learning rate.** 1e-3 is still the best, now at 1.339, so the base config clears 1.45 at this budget
(the short runs stop at 1.634). 3e-4 is close behind at 1.405: with eight times the steps the lower LR
has time to catch up. 3e-3 and 1e-2 still fail to train (1.875 and 2.171).

**Divergence.** Without RMSNorm, lr 1e-3 now blows up. The validation loss spikes to 95 at step 1,000
and recovers, then at step 3,290 the training loss jumps to 31, reaches about 1e28 by step 5,000 and
is NaN from step 14,420. Clipping was on. The same setup at the short budget trained to 1.822; one
difference is the schedule: at step 3,400 the short run's LR had already decayed to 3.2e-4, while this
run was still at 9.8e-4. Dividing the LR by 4 trains stably and ends at 1.443.

**Ablations.** Same order as at the short budget: SwiGLU 1.339, SiLU 1.344 (almost tied now), post-norm
1.366, NoPE 1.398. With more training the post-norm gap grows (0.009 to 0.027) while the NoPE and SiLU
gaps shrink (0.091 to 0.059 and 0.016 to 0.004).

**Batch size.** At lr 1e-3, batch 16 is the best (1.318), ahead of 32 (1.339) and 64 (1.349).
Batch 128 is last at 1.374. The LR re-tune for big batches was only done at the short budget.

### OpenWebText

**Tokenizer.** 32K-vocab byte-level BPE trained on the 11.9 GB OWT training split in 9,197 s (2.6 h)
with 64 worker processes, peak memory 9.3 GB, 31,743 merges. The longest tokens are 64 bytes: a run of
`-` and a run of `ÃÂ` mojibake (UTF-8 decoded as Latin-1 more than once), both common in scraped web
text. Timing and stats are in `results/owt/bpe_timing.txt`.

**Tokenizer comparison** (`scripts/tokenizer_experiments.py`, 10 random documents from each
validation set, seed 0; output in `results/tokenizer_experiments.json`):

| Tokenizer | TinyStories bytes/token | OWT bytes/token |
|---|---|---|
| TinyStories 10K | 4.14 | 3.24 |
| OWT 32K | 4.00 | 4.51 |

Each tokenizer compresses its own data best. The TinyStories vocab has nothing for the long tail of web
words, so OWT text takes about 39% more tokens with it, while the OWT vocab loses only a little on
TinyStories. Encoding speed in one process is 1.41 MB/s (TinyStories 10K) and 1.19 MB/s (OWT 32K),
which works out to roughly 162 h and 193 h for the 825 GB Pile.

**Main model.** Same architecture, optimizer and schedule as the TinyStories main model. The 32K vocab
grows the embedding and output layers, so it has 51.5M parameters instead of 28.9M. 100k steps at
batch 64 x 256 is 1.64B tokens, about 1.2 passes over the 1.36B-token training set. Took 8.8 h on one
A100 in FP32 (0.32 s/step).

Final validation loss **3.686** (perplexity 39.9). Train and validation loss stay on top of each other
for the whole run, so there is no sign of overfitting even past one epoch.

![OWT loss curve](results/plots/owt_main.png)

Per-token losses can't be compared across tokenizers, so the table converts both to bits per byte
(val loss / bytes per token / ln 2), with bytes per token taken over the whole validation file
(TinyStories: 22.5 MB in 5.47M tokens; OWT: 290 MB in 66.4M tokens):

| Run | Val loss (nats/token) | Bytes/token | Bits/byte |
|---|---|---|---|
| TinyStories, 10K vocab | 1.216 | 4.12 | 0.43 |
| OWT, 32K vocab | 3.686 | 4.37 | 1.22 |

The same recipe is almost 3x worse per byte on OWT. TinyStories is synthetic children's stories with a
small vocabulary and a handful of plot shapes; web text covers every topic and has far more rare words
and long-range structure for a model this size to learn in 100k steps.

Samples are in `results/owt/generate.txt` (prompts "The", "In a recent study," and "The city council
voted"; temperature 0.8, top-p 0.95, 256 tokens). They read like news copy and stay on topic for a
paragraph or two, but the facts don't hold together: invented names and organizations, statistics that
contradict each other, and boilerplate such as a newspaper copyright line memorized from the training
data. The TinyStories samples are more coherent despite the smaller model, because the domain is so
much narrower.

## Credits

Scaffolding and the test suite are adapted from Stanford CS336, Language Modeling from Scratch
([original repository](https://github.com/stanford-cs336/)). Built for Building LLM Reasoners at NYU.
