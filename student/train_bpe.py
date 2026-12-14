#!/usr/bin/env python3
"""
Train a byte-level BPE tokenizer on a raw text file and serialize it.

Outputs two files in the format expected by `Tokenizer.from_files`:
- vocab.json : {token_id (str) -> token_bytes_as_hex (str)}
- merges.txt : one merge per line, "a_hex b_hex"

It also writes the measured training time and vocab/merge counts to
--timing_out (default results/tinystories/bpe_timing.txt).

Example:
    uv run python -m student.train_bpe \
        --input_path data/TinyStoriesV2-GPT4-train.txt \
        --vocab_size 10000 \
        --out_dir artifacts \
        --num_processes 8

Add --profile results/tinystories/bpe_profile.prof to see where the time goes.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import resource
import sys
import time
from pathlib import Path

from student.bpe import train_bpe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    p.add_argument("--input_path", type=str, required=True, help="Path to raw training text (e.g. TinyStories train .txt)")
    p.add_argument("--vocab_size", type=int, default=10000, help="Target vocabulary size (incl. 256 byte tokens + specials)")
    p.add_argument("--out_dir", type=str, default="artifacts", help="Directory to write vocab.json and merges.txt")
    p.add_argument(
        "--special_tokens",
        type=str,
        nargs="*",
        default=["<|endoftext|>"],
        help="Special tokens to reserve in the vocab",
    )
    p.add_argument("--num_processes", type=int, default=8, help="Worker processes for pretokenization")
    p.add_argument(
        "--timing_out",
        type=str,
        default="results/tinystories/bpe_timing.txt",
        help="Where to write the measured training time and vocab/merge counts",
    )
    p.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Run under cProfile, save the stats to this path and print the top functions",
    )
    return p.parse_args()


def save_vocab(vocab: dict[int, bytes], path: Path) -> None:
    serializable = {str(tid): token_bytes.hex() for tid, token_bytes in vocab.items()}
    with path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False)


def save_merges(merges: list[tuple[bytes, bytes]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{a.hex()} {b.hex()}\n")


def _peak_rss_mb(who: int) -> float:
    """ru_maxrss is bytes on macOS and KiB on Linux."""
    rss = resource.getrusage(who).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def save_timing(
    path: Path,
    args: argparse.Namespace,
    seconds: float,
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
) -> None:
    """Write this run's time, vocab stats and peak memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    longest_len = max(len(tok) for tok in vocab.values())
    longest = [tok.decode("utf-8", errors="replace") for tok in vocab.values() if len(tok) == longest_len]
    lines = [
        f"finished_at: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"input_path: {args.input_path}",
        f"input_bytes: {Path(args.input_path).stat().st_size}",
        f"target_vocab_size: {args.vocab_size}",
        f"special_tokens: {args.special_tokens}",
        f"num_processes: {args.num_processes}",
        f"cpu_count: {os.cpu_count()}",
        f"platform: {platform.platform()}",
        f"train_seconds: {seconds:.2f}",
        f"vocab_size: {len(vocab)}",
        f"num_merges: {len(merges)}",
        f"longest_token_bytes: {longest_len}",
        f"longest_tokens: {longest!r}",
        # peak RSS for the main process and the largest worker (separate processes, so don't add them)
        f"peak_rss_main_mb: {_peak_rss_mb(resource.RUSAGE_SELF):.2f}",
        f"peak_rss_largest_worker_mb: {_peak_rss_mb(resource.RUSAGE_CHILDREN):.2f}",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training BPE: input={args.input_path} vocab_size={args.vocab_size} procs={args.num_processes}")
    profiler = cProfile.Profile() if args.profile else None
    t0 = time.time()
    if profiler:
        profiler.enable()
    vocab, merges = train_bpe(args.input_path, args.vocab_size, args.special_tokens, args.num_processes)
    if profiler:
        profiler.disable()
    dt = time.time() - t0

    if profiler:
        Path(args.profile).parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(args.profile)
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(40)

    vocab_path = out_dir / "vocab.json"
    merges_path = out_dir / "merges.txt"
    save_vocab(vocab, vocab_path)
    save_merges(merges, merges_path)
    timing_path = Path(args.timing_out)
    save_timing(timing_path, args, dt, vocab, merges)

    print(f"Done in {dt:.1f}s. vocab={len(vocab)} merges={len(merges)}")
    print(f"  -> {vocab_path}")
    print(f"  -> {merges_path}")
    print(f"  -> {timing_path}")


if __name__ == "__main__":
    main()
