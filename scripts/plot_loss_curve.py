#!/usr/bin/env python3
"""
Measure train/val loss at each saved checkpoint of the TinyStories main run and plot
results/plots/tinystories_main.png.

Losses are cached in results/tinystories/loss_curve.json; delete it to re-measure.

    PYTHONPATH=. uv run --with matplotlib python scripts/plot_loss_curve.py
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CKPT_DIR = REPO / "artifacts" / "checkpoints"
CACHE = REPO / "results" / "tinystories" / "loss_curve.json"
N_BATCHES = 25
BATCH_SIZE = 64
CONTEXT = 256
NUM_HEADS = 8
SEED = 0


def evaluate_checkpoints() -> dict:
    import numpy as np
    import torch

    from student.data import get_batch
    from student.nn_utils import cross_entropy
    from student.decode import infer_hparams_from_state_dict
    from student.lm import TransformerLM

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def eval_loss(model: TransformerLM, ds) -> float:
        # reseed so every checkpoint is scored on the same batches
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        losses = []
        with torch.no_grad():
            for _ in range(N_BATCHES):
                x, y = get_batch(ds, BATCH_SIZE, CONTEXT, device)
                losses.append(cross_entropy(model(x), y).item())
        return sum(losses) / len(losses)

    train_ds = np.load(REPO / "artifacts" / "train.npy", mmap_mode="r").ravel()
    val_ds = np.load(REPO / "artifacts" / "val.npy", mmap_mode="r").ravel()

    ckpts = sorted(
        CKPT_DIR.glob("checkpoint_*.pt"),
        key=lambda p: int(re.search(r"\d+", p.stem).group()),
    )

    torch.manual_seed(SEED)
    data = {
        "generated_by": "scripts/plot_loss_curve.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": device,
        "torch_version": torch.__version__,
        "n_batches": N_BATCHES,
        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT,
        "seed": SEED,
        "checkpoints": [p.name for p in ckpts],
        "iters": [],
        "train_losses": [],
        "val_losses": [],
    }

    first_state = torch.load(ckpts[0], map_location="cpu")
    first_state = first_state["model"] if "model" in first_state else first_state
    hparams = infer_hparams_from_state_dict(first_state, context_length=CONTEXT, num_heads=NUM_HEADS)
    data["hparams"] = {k: v for k, v in hparams.items() if isinstance(v, (int, float, str))}
    data["n_params"] = sum(p.numel() for p in TransformerLM(**hparams).parameters())

    # iteration 0 is the random init, should be about ln(10000) = 9.21
    states = [(0, None)] + [(int(re.search(r"\d+", p.stem).group()), p) for p in ckpts]
    for it, ckpt_path in states:
        model = TransformerLM(**hparams)
        if ckpt_path is not None:
            state = torch.load(ckpt_path, map_location="cpu")
            state = state["model"] if "model" in state else state
            model.load_state_dict(state)
        model.to(device).eval()
        data["iters"].append(it)
        data["train_losses"].append(eval_loss(model, train_ds))
        data["val_losses"].append(eval_loss(model, val_ds))
        print(f"iter {it}: train {data['train_losses'][-1]:.4f} val {data['val_losses'][-1]:.4f}")

    CACHE.write_text(json.dumps(data, indent=2))
    print(f"Cached losses to {CACHE}")
    return data


def main() -> None:
    if CACHE.exists():
        data = json.loads(CACHE.read_text())
        print(f"Using cached losses from {CACHE} (delete to re-evaluate)")
    else:
        data = evaluate_checkpoints()

    iters = data["iters"]
    train_losses = data["train_losses"]
    val_losses = data["val_losses"]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_full, ax_zoom) = plt.subplots(
        2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [1, 1.3]}
    )

    final_ppl = math.exp(val_losses[-1])
    fig.suptitle(
        f"TinyStories LM ({data['n_params'] / 1e6:.1f}M params), loss at saved checkpoints\n"
        f"final val loss {val_losses[-1]:.3f} (ppl {final_ppl:.2f})"
    )

    ax_full.plot(iters, train_losses, "o-", label="train loss", color="tab:blue")
    ax_full.plot(iters, val_losses, "s-", label="val loss", color="tab:orange")
    ax_full.set_yscale("log")
    ax_full.set_ylabel("Cross-entropy loss (log scale)")
    vocab_size = data["hparams"]["vocab_size"]
    ax_full.set_title(
        f"Full run incl. random-init baseline (val loss {val_losses[0]:.2f}; "
        f"ln {vocab_size} = {math.log(vocab_size):.2f})",
        fontsize=10,
    )
    ax_full.legend()
    ax_full.grid(alpha=0.3, which="both")

    zi = [i for i, it in enumerate(iters) if it > 0]
    z_iters = [iters[i] for i in zi]
    z_train = [train_losses[i] for i in zi]
    z_val = [val_losses[i] for i in zi]
    ax_zoom.plot(z_iters, z_train, "o-", label="train loss", color="tab:blue")
    ax_zoom.plot(z_iters, z_val, "s-", label="val loss", color="tab:orange")
    ax_zoom.annotate(
        f"{z_train[-1]:.3f}", (z_iters[-1], z_train[-1]),
        textcoords="offset points", xytext=(10, -12), fontsize=9, color="tab:blue",
    )
    ax_zoom.annotate(
        f"{z_val[-1]:.3f}", (z_iters[-1], z_val[-1]),
        textcoords="offset points", xytext=(10, 6), fontsize=9, color="tab:orange",
    )
    ax_zoom.set_xlabel(f"Iteration (batch {data['batch_size']}, ctx {data['context_length']})")
    ax_zoom.set_ylabel("Cross-entropy loss")
    ax_zoom.set_title("Zoom: saved checkpoints 20k-100k", fontsize=10)
    ax_zoom.legend()
    ax_zoom.grid(alpha=0.3)

    fig.text(
        0.01, 0.005,
        f"Measured from artifacts/checkpoints on artifacts/{{train,val}}.npy, "
        f"{data['n_batches']} batches each, seed {data['seed']}, {data['device']}",
        fontsize=7, color="gray",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = REPO / "results" / "plots" / "tinystories_main.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
