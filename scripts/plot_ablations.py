#!/usr/bin/env python3
"""
Plots and the README results table for the sweep / ablation runs.

Reads the CSVs (and the .json next to each) in results/{ablations,lr_sweep,batch_sweep,
clipping/lr_sweep}/, saves one figure per comparison to results/plots/, and rewrites the
table and figure list between the <tag>-table / <tag>-plots markers in README.md (tag set by
--readme_tag, default "results").
A comparison with a missing CSV is skipped with a warning.

    uv run --with matplotlib python scripts/plot_ablations.py
    uv run --with matplotlib python scripts/plot_ablations.py --no_readme   # plots only
    uv run --with matplotlib python scripts/plot_ablations.py --results_dir results/full --readme_tag results-full
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
GROUPS = ("ablations", "lr_sweep", "batch_sweep", "clipping/lr_sweep")
ABLATION_ORDER = ("base", "norm_none", "norm_none_lr_div4", "norm_post", "pos_none", "ffn_silu")


# colorblind-safe palette, used in order
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MARKERS = ("o", "s", "^", "D", "v", "P")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


@dataclass
class Run:
    key: str  # e.g. "ablations/base"
    csv_path: Path
    iters: list[int] = field(default_factory=list)
    train: list[float] = field(default_factory=list)
    val_iters: list[int] = field(default_factory=list)
    val: list[float] = field(default_factory=list)
    meta: dict | None = None

    @property
    def args(self) -> dict:
        return (self.meta or {}).get("args", {})

    @property
    def final_val(self) -> tuple[int, float] | None:
        return (self.val_iters[-1], self.val[-1]) if self.val else None

    @property
    def expected_last_iter(self) -> int | None:
        n = self.args.get("max_iters")
        return n - 1 if isinstance(n, int) else None

    def first_iter_above(self, ceiling: float, after: int) -> int | None:
        """First logged iteration past `after` whose train or val loss is above `ceiling`."""
        hits = [it for it, v in zip(self.iters, self.train) if it > after and v > ceiling]
        hits += [it for it, v in zip(self.val_iters, self.val) if it > after and v > ceiling]
        return min(hits) if hits else None

    def first_nonfinite_iter(self) -> int | None:
        bad = [it for it, v in zip(self.iters, self.train) if not math.isfinite(v)]
        bad += [it for it, v in zip(self.val_iters, self.val) if not math.isfinite(v)]
        return min(bad) if bad else None


@dataclass
class Comparison:
    name: str
    title: str
    runs: list[tuple[str, str]]  # (run key, label template filled from the run's .json config)
    x: str = "iter"  # "iter" or "tokens"
    partial_ok: bool = False  # plot whichever runs exist instead of skipping


COMPARISONS = [
    Comparison(
        "rmsnorm_on_off",
        "RMSNorm on vs. off",
        [
            ("ablations/base", "RMSNorm (pre-norm), lr {lr}"),
            ("ablations/norm_none", "no RMSNorm, lr {lr}"),
            ("ablations/norm_none_lr_div4", "no RMSNorm, lr {lr}"),
        ],
    ),
    Comparison(
        "pre_vs_post_norm",
        "Pre-norm vs. post-norm",
        [("ablations/base", "pre-norm"), ("ablations/norm_post", "post-norm")],
    ),
    Comparison(
        "rope_vs_nope",
        "RoPE vs. no positional encoding",
        [("ablations/base", "RoPE"), ("ablations/pos_none", "NoPE")],
    ),
    Comparison(
        "swiglu_vs_silu",
        "SwiGLU vs. SiLU feed-forward",
        [
            ("ablations/base", "SwiGLU, d_ff {d_ff} ({params} params)"),
            ("ablations/ffn_silu", "SiLU, d_ff {d_ff} ({params} params)"),
        ],
    ),
    Comparison(
        "lr_sweep",
        "Learning-rate sweep",
        [(f"lr_sweep/lr_{lr}", "lr {lr}") for lr in ("3e-4", "1e-3", "3e-3", "1e-2", "3e-2", "1e-1")],
        partial_ok=True,
    ),
    Comparison(
        "batch_size_sweep",
        "Batch size at an equal token budget",
        [(f"batch_sweep/bs_{bs}", "batch {batch}, {steps} steps") for bs in (16, 32, 64, 128)],
        x="tokens",
    ),
    Comparison(
        "batch_size_retuned",
        "Batch size with the LR re-tuned for 64 and 128",
        [
            ("batch_sweep/bs_16", "batch {batch}, lr {lr}"),
            ("batch_sweep/bs_32", "batch {batch}, lr {lr}"),
            ("batch_sweep/bs_64_lr_2e-3", "batch {batch}, lr {lr}"),
            ("batch_sweep/bs_128_lr_2e-3", "batch {batch}, lr {lr}"),
        ],
        x="tokens",
    ),
    Comparison(
        "clipping_on_off",
        "Gradient clipping on vs. off",
        [
            ("lr_sweep/lr_1e-3", "lr {lr}, no clipping"),
            ("clipping/lr_sweep/lr_1e-3", "lr {lr}, clipped at 1.0"),
            ("lr_sweep/lr_1e-2", "lr {lr}, no clipping"),
            ("clipping/lr_sweep/lr_1e-2", "lr {lr}, clipped at 1.0"),
        ],
    ),
]


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


def _float(s: str) -> float:
    return float(s)  # accepts "nan"/"inf", which a diverged run logs


def load_run(results: Path, key: str) -> Run | None:
    path = results / f"{key}.csv"
    if not path.exists():
        return None
    run = Run(key=key, csv_path=path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        need = {"iter", "train_loss", "val_loss", "lr", "wallclock_s"}
        if not reader.fieldnames or not need.issubset(reader.fieldnames):
            warn(f"{rel(path)}: unexpected header {reader.fieldnames}; ignoring")
            return None
        rows = list(reader)

    # several runs appended to one CSV: iter restarts at 0, keep the last one
    start = 0
    for i in range(1, len(rows)):
        if int(rows[i]["iter"]) <= int(rows[i - 1]["iter"]):
            start = i
    if start:
        warn(f"{rel(path)}: contains more than one run; using the last one (row {start + 2} on)")
    for r in rows[start:]:
        it = int(r["iter"])
        if r["train_loss"] != "":
            run.iters.append(it)
            run.train.append(_float(r["train_loss"]))
        if r["val_loss"] != "":
            run.val_iters.append(it)
            run.val.append(_float(r["val_loss"]))
    if not run.iters and not run.val:
        warn(f"{rel(path)}: no data rows")
        return None

    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        run.meta = json.loads(meta_path.read_text())
    else:
        warn(f"{rel(meta_path)} missing: flags and labels for {key} unavailable")
    return run


def fill_label(template: str, run: Run) -> str:
    a = run.args
    if not a:
        return run.key
    n_params = (run.meta or {}).get("n_params")
    return template.format(
        lr=f"{a['lr']:g}",
        d_ff=a["d_ff"],
        batch=a["batch_size"],
        steps=a["max_iters"],
        params=f"{n_params / 1e6:.2f}M" if n_params else "?",
    )


def centered_mean(xs: list[float], ys: list[float], window: int) -> tuple[list[float], list[float]]:
    """Centered moving average. The first/last window//2 points are dropped (no lag)."""
    half = window // 2
    idx = range(half, len(ys) - half)
    return [xs[i] for i in idx], [sum(ys[i - half : i + half + 1]) / (2 * half + 1) for i in idx]


def label_line_ends(ax, ends: list[tuple[float, float, str]], x_span: float) -> None:
    """Put each run's final value next to its last point, spaced out so labels don't overlap."""
    lo, hi = ax.get_ylim()
    gap = 0.055 * (hi - lo)
    last_y = -math.inf
    for x, y, text in sorted(ends, key=lambda e: e[1]):
        y_text = max(y, last_y + gap)
        last_y = y_text
        ax.text(x + 0.012 * x_span, y_text, text, va="center", fontsize=8.5, color=INK)


def source_note(runs: list[Run]) -> str:
    parents = {r.csv_path.parent for r in runs}
    if len(parents) == 1:
        names = ",".join(r.csv_path.stem for r in runs)
        return f"Source: {rel(parents.pop())}/{{{names}}}.csv"
    return "Source: " + ", ".join(rel(r.csv_path) for r in runs)


def x_values(run: Run, iters: list[int], x: str) -> list[float] | None:
    if x == "iter":
        return [float(i) for i in iters]
    a = run.args
    if not a:
        return None
    per_step = a["batch_size"] * a["context_length"]
    return [(i + 1) * per_step / 1e6 for i in iters]  # tokens seen after iteration i, in millions


def plot_comparison(comp: Comparison, runs: dict[str, Run], smooth: int, plots_dir: Path) -> Path | None:
    missing = [k for k, _ in comp.runs if k not in runs]
    if comp.partial_ok and len(comp.runs) - len(missing) >= 2:
        comp = Comparison(comp.name, comp.title, [(k, t) for k, t in comp.runs if k in runs], comp.x)
    elif missing:
        files = ", ".join(f"{k}.csv" for k in missing)
        warn(f"skipping {comp.name}: missing {files}")
        return None
    if comp.x == "tokens" and any(not runs[k].args for k, _ in comp.runs):
        warn(f"skipping {comp.name}: tokens-seen axis needs each run's .json config")
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax_tr, ax_val) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)

    # anything above the loss of a uniform guess (+1) counts as blown up and is left off the y-range,
    # so one exploding run doesn't flatten the others
    vocab = next((runs[k].args.get("vocab_size") for k, _ in comp.runs if runs[k].args), None)
    ceiling = math.log(vocab) + 1 if vocab else math.inf

    in_range: list[float] = []
    ends: list[tuple[float, float, str]] = []
    x_max = 0.0
    for slot, (key, template) in enumerate(comp.runs):
        run = runs[key]
        color, marker = COLORS[slot], MARKERS[slot]
        label = fill_label(template, run)
        blown = run.first_iter_above(ceiling, after=run.args.get("warmup_iters", 0))
        bad = run.first_nonfinite_iter()
        if blown is not None and bad is not None:
            label += f" (blows up at iter {blown}, NaN from {bad})"
        elif bad is not None:
            label += f" (non-finite from iter {bad})"
        elif blown is not None:
            label += f" (blows up at iter {blown})"

        xt = x_values(run, run.iters, comp.x)
        xv = x_values(run, run.val_iters, comp.x)
        if smooth > 1 and len(run.train) >= 3 * smooth:
            xs, smoothed = centered_mean(xt, run.train, smooth)
            ax_tr.plot(xt, run.train, color=color, lw=0.8, alpha=0.22)
        else:  # smoothing off, or too few logged points to smooth: draw raw at full weight
            xs, smoothed = xt, run.train
            if smooth > 1:
                label += " (train line unsmoothed: too few points)"
        ax_tr.plot(xs, smoothed, color=color, lw=2, label=label)
        ax_val.plot(
            xv, run.val, color=color, lw=2, marker=marker, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.8, label=label,
        )
        fin = run.final_val
        if fin is not None and math.isfinite(fin[1]):
            ends.append((xv[-1], fin[1], f"{fin[1]:.3f}"))

        # y-range from the last 90% of training, otherwise the initial ~ln(V) loss squashes the curves
        x_end = max((xt or [0.0])[-1], (xv or [0.0])[-1])
        x_max = max(x_max, x_end)
        for px, py in ((xs, smoothed), (xv, run.val)):
            in_range += [y for x0, y in zip(px, py) if x0 >= 0.1 * x_end and math.isfinite(y) and y <= ceiling]

    if not in_range:
        warn(f"skipping {comp.name}: no finite loss values")
        plt.close(fig)
        return None
    lo, hi = min(in_range), max(in_range)
    pad = 0.06 * (hi - lo or 1.0)
    ax_tr.set_ylim(lo - pad, hi + pad)
    label_line_ends(ax_val, ends, x_max)

    xlabel = "iteration" if comp.x == "iter" else "tokens seen (millions)"
    smooth_note = f" (faint: raw; solid: centered {smooth // 2 * 2 + 1}-point mean)" if smooth > 1 else ""
    ax_tr.set_title(f"Train loss{smooth_note}", fontsize=10, loc="left")
    ax_val.set_title("Validation loss (final value labeled)", fontsize=10, loc="left")
    for ax in (ax_tr, ax_val):
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, x_max * 1.08)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax_tr.set_ylabel("cross-entropy loss")
    # many runs: two columns in the top-right corner, so the legend doesn't sit on the curves
    ax_val.legend(frameon=False, fontsize=8.5, labelcolor=INK, **({"loc": "upper right", "ncol": 2} if len(comp.runs) > 4 else {}))

    fig.suptitle(comp.title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, source_note([runs[k] for k, _ in comp.runs]), fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))

    plots_dir.mkdir(parents=True, exist_ok=True)
    out = plots_dir / f"{comp.name}.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved {rel(out)}")
    return out


def flags_for(run: Run) -> str:
    a = run.args
    if not a:
        return "(no .json config)"
    return (
        f"`--norm {a['norm']} --pos {a['pos']} --ffn {a['ffn']} --d_ff {a['d_ff']} "
        f"--lr {a['lr']:g} --batch_size {a['batch_size']} --max_iters {a['max_iters']}`"
    )


def final_val_cell(run: Run) -> str:
    fin = run.final_val
    if fin is None:
        return "(no val rows)"
    it, v = fin
    cell = f"{v:.4f}" if math.isfinite(v) else f"{v} (diverged)"
    expected = run.expected_last_iter
    if expected is not None and it != expected:
        cell += f" (partial: iter {it} of {expected})"
    return cell


def results_table(runs: list[Run]) -> str:
    lines = ["| Run | Flags | Final val loss |", "|---|---|---|"]
    for r in runs:
        lines.append(f"| `{r.key}` | {flags_for(r)} | {final_val_cell(r)} |")
    return "\n".join(lines)


def plots_section(written: list[tuple[Comparison, Path]]) -> str:
    if not written:
        return "_No plots yet. They appear here after the runs in Reproduce and `scripts/plot_ablations.py`._"
    return "\n\n".join(f"**{c.title}**\n\n![{c.title}]({rel(p)})" for c, p in written)


def replace_between(text: str, start: str, end: str, body: str) -> str:
    i, j = text.find(start), text.find(end)
    if i < 0 or j < i:
        raise SystemExit(f"README.md is missing the {start} ... {end} markers")
    return text[: i + len(start)] + "\n" + body + "\n" + text[j:]


def table_order(run: Run) -> tuple:
    group, name = run.key.rsplit("/", 1)
    if group == "ablations":
        within = (ABLATION_ORDER.index(name) if name in ABLATION_ORDER else len(ABLATION_ORDER), 0)
    elif group.endswith("lr_sweep"):
        within = (run.args.get("lr", math.inf), 0)
    else:
        within = (run.args.get("batch_size", math.inf), run.args.get("lr", math.inf))
    return (GROUPS.index(group), within, name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--results_dir", type=str, default=str(REPO / "results"), help="Directory holding the run CSVs")
    p.add_argument("--smooth", type=int, default=9, help="Centered-mean window over logged train points (1 = raw)")
    p.add_argument("--no_readme", action="store_true", help="Only write plots; leave README.md untouched")
    p.add_argument("--readme_tag", default="results", help="README markers to write between: <!-- TAG-table:start --> etc.")
    args = p.parse_args()
    results = Path(args.results_dir)
    plots_dir = results / "plots"

    # every CSV goes in the table; the plots only use the lists above
    all_keys = [f"{g}/{c.stem}" for g in GROUPS for c in sorted((results / g).glob("*.csv"))]
    loaded = {k: r for k in all_keys if (r := load_run(results, k)) is not None}
    print(f"Loaded {len(loaded)} run(s) from {rel(results)}/")

    written = []
    for comp in COMPARISONS:
        out = plot_comparison(comp, loaded, args.smooth, plots_dir)
        if out is not None:
            written.append((comp, out))
        elif (stale := plots_dir / f"{comp.name}.png").exists():
            warn(f"{rel(stale)} exists but was not regenerated from current CSVs")

    table = results_table(sorted(loaded.values(), key=table_order))
    print("\n" + table + "\n")
    if not args.no_readme:
        text = README.read_text()
        tag = args.readme_tag
        text = replace_between(text, f"<!-- {tag}-table:start -->", f"<!-- {tag}-table:end -->", table)
        text = replace_between(text, f"<!-- {tag}-plots:start -->", f"<!-- {tag}-plots:end -->", plots_section(written))
        README.write_text(text)
        print(f"Updated {rel(README)}")


if __name__ == "__main__":
    main()
