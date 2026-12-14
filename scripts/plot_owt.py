#!/usr/bin/env python3
"""
Loss curve for the OpenWebText main run, from results/owt/main.csv.

    uv run --with matplotlib python scripts/plot_owt.py

Writes results/plots/owt_main.png. The y axis is cut at 6 so the long tail is readable;
the first few hundred steps (loss 10.4 down to 6) are above the frame.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "results" / "owt" / "main.csv"
OUT = REPO / "results" / "plots" / "owt_main.png"

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID, SPINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SMOOTH = 50  # train loss is logged every 10 steps, so this averages over 500 steps


def load(path):
    it, train, val_it, val = [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            step = int(row["iter"])
            it.append(step)
            train.append(float(row["train_loss"]))
            if row["val_loss"]:
                val_it.append(step)
                val.append(float(row["val_loss"]))
    return it, train, val_it, val


def running_mean(xs, ys, w):
    out_x, out_y = [], []
    for i in range(w, len(ys) + 1):
        out_x.append(xs[i - 1])
        out_y.append(sum(ys[i - w : i]) / w)
    return out_x, out_y


def main():
    it, train, val_it, val = load(CSV_PATH)
    sx, sy = running_mean(it, train, SMOOTH)

    plt.rcParams.update({
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": SPINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(it, train, color=BLUE, lw=0.6, alpha=0.2)
    ax.plot(sx, sy, color=BLUE, lw=2, label=f"train ({SMOOTH * 10}-step mean)")
    ax.plot(val_it, val, color=ORANGE, lw=2, marker="o", ms=2.5, label="validation")
    ax.annotate(f"{val[-1]:.3f}", (val_it[-1], val[-1]), xytext=(6, -12),
                textcoords="offset points", color=ORANGE, fontsize=9)

    ax.set_ylim(3.4, 6.0)
    ax.set_xlim(0, it[-1] * 1.06)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss (nats / token)")
    ax.set_title("OpenWebText main run: 51.5M params, 32K vocab, batch 64 x 256, lr 3e-4 cosine",
                 fontsize=10, loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
