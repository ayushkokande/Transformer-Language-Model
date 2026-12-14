#!/usr/bin/env python3
"""
Train the Transformer LM on pre-tokenized .npy data.

    uv run python -m student.train --train_data artifacts/train.npy --val_data artifacts/val.npy \
        --d_model 512 --num_layers 6 --num_heads 8 --d_ff 1344 --context_length 256 \
        --batch_size 64 --lr 3e-4 --max_iters 100000 --cosine_cycle_iters 100000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from student.adamw import AdamW
from student.checkpointing import save_checkpoint
from student.data import get_batch, load_tokens
from student.lm import FFN_CHOICES, NORM_CHOICES, POS_CHOICES, TransformerLM
from student.nn_utils import clip_grad_norm, cosine_lr, cross_entropy


class CsvLossLogger:
    """
    Appends iter, train_loss, val_loss, lr, wallclock_s rows to a CSV (val_loss is
    empty when there was no eval). Header only for a new/empty file; every row is
    flushed so a crashed run keeps what it logged.
    """

    FIELDS = ("iter", "train_loss", "val_loss", "lr", "wallclock_s")

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists() or path.stat().st_size == 0
        self._f = path.open("a", newline="")
        self._w = csv.writer(self._f)
        if is_new:
            self._w.writerow(self.FIELDS)
            self._f.flush()

    def log(self, it: int, train_loss: float, val_loss: float | None, lr: float, wallclock_s: float) -> None:
        self._w.writerow(
            [
                it,
                f"{train_loss:.6f}",
                "" if val_loss is None else f"{val_loss:.6f}",
                f"{lr:.6e}",
                f"{wallclock_s:.3f}",
            ]
        )
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def set_seed(seed: int) -> None:
    """Seed Python, NumPy (batch sampling) and torch (init, all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Transformer LM with memmap data and checkpointing.")
    p.add_argument("--train_data", type=str, required=True, help="Path to training data (.npy or .bin)")
    p.add_argument("--val_data", type=str, default=None, help="Path to validation data (.npy or .bin)")
    p.add_argument(
        "--data_dtype",
        type=str,
        default="uint32",
        choices=["uint16", "uint32", "int32"],
        help="Dtype for memmap array (for .bin files)",
    )
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--context_length", type=int, default=128)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--rope_theta", type=float, default=10000.0)
    p.add_argument(
        "--norm",
        type=str,
        default="pre",
        choices=NORM_CHOICES,
        help="pre: pre-norm RMSNorm (default); post: x = ln(x + sublayer(x)); none: no RMSNorm anywhere",
    )
    p.add_argument(
        "--pos",
        type=str,
        default="rope",
        choices=POS_CHOICES,
        help="rope: rotary embeddings on Q/K (default); none: no positional encoding",
    )
    p.add_argument(
        "--ffn",
        type=str,
        default="swiglu",
        choices=FFN_CHOICES,
        help="swiglu (default) or silu: W2(SiLU(W1 x)), no gate; raise --d_ff to match params",
    )

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    p.add_argument("--eps", type=float, default=1e-8)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_iters", type=int, default=10_000)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--cosine_cycle_iters", type=int, default=10_000)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    p.add_argument("--checkpoint_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument("--wandb_project", type=str, default=None, help="If set, enable Weights & Biases logging")
    p.add_argument("--wandb_run_name", type=str, default=None)
    p.add_argument(
        "--log_csv",
        type=str,
        default=None,
        help="Append iter,train_loss,val_loss,lr,wallclock_s rows to this CSV (flushed per row); "
        "the run config is written next to it as <name>.json",
    )
    p.add_argument("--seed", type=int, default=None, help="Seed for init and batch sampling (default: unseeded)")

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        set_seed(args.seed)
    device = args.device
    data_dtype = np.dtype(args.data_dtype)

    train_ds = load_tokens(args.train_data, dtype=data_dtype)
    val_ds = None
    if args.val_data:
        val_ds = load_tokens(args.val_data, dtype=data_dtype)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        norm=args.norm,
        pos=args.pos,
        ffn=args.ffn,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (norm={args.norm} pos={args.pos} ffn={args.ffn} d_ff={args.d_ff})")

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=tuple(args.betas),
        eps=args.eps,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.wandb_project:
        try:
            import wandb

            wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        except Exception as e:
            print(f"wandb init failed: {e}, continuing without wandb")
            args.wandb_project = None

    csv_logger = None
    if args.log_csv:
        csv_logger = CsvLossLogger(args.log_csv)
        meta = {
            "args": vars(args),
            "n_params": n_params,
            "torch_version": torch.__version__,
            "device_name": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else str(device),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        Path(args.log_csv).with_suffix(".json").write_text(json.dumps(meta, indent=2))

    last_iter = args.max_iters - 1
    t_start = time.perf_counter()
    model.train()
    for it in range(args.max_iters):
        lr = cosine_lr(
            it,
            max_lr=args.lr,
            min_lr=args.lr * 0.1,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_ds, args.batch_size, args.context_length, device)
        optimizer.zero_grad()
        logits = model(x)
        loss = cross_entropy(logits, y)
        loss.backward()
        clip_grad_norm(model.parameters(), args.max_grad_norm)
        optimizer.step()

        # always log + eval the last step so every CSV ends with a val loss
        is_last = it == last_iter
        log_now = it % args.log_every == 0 or is_last
        val_now = val_ds is not None and ((it > 0 and it % args.val_every == 0) or is_last)
        train_loss = loss.item() if (log_now or val_now) else None
        val_loss = None

        if log_now:
            msg = f"iter {it} loss {train_loss:.4f} lr {lr:.2e}"
            print(msg)
            if args.wandb_project:
                try:
                    wandb.log({"train/loss": train_loss, "train/lr": lr}, step=it)
                except Exception:
                    pass

        if val_now:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(50):
                    xv, yv = get_batch(val_ds, args.batch_size, args.context_length, device)
                    val_losses.append(cross_entropy(model(xv), yv).item())
            model.train()
            val_loss = sum(val_losses) / len(val_losses)
            print(f"iter {it} val_loss {val_loss:.4f}")
            if args.wandb_project:
                try:
                    wandb.log({"val/loss": val_loss}, step=it)
                except Exception:
                    pass

        if csv_logger is not None and (log_now or val_now):
            csv_logger.log(it, train_loss, val_loss, lr, time.perf_counter() - t_start)

        if (it + 1) % args.checkpoint_every == 0:
            ckpt_path = checkpoint_dir / f"checkpoint_{it + 1}.pt"
            save_checkpoint(model, optimizer, it + 1, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

    if csv_logger is not None:
        csv_logger.close()
    if args.wandb_project:
        try:
            wandb.finish()
        except Exception:
            pass
    print("Training complete.")


if __name__ == "__main__":
    main()
