"""
Pre-tokenization: split text on special tokens, then into GPT-2 style pieces.

count_pretokens() does this for a whole file in parallel and is the first step of
BPE training. The Tokenizer uses the same split when encoding.
"""

from __future__ import annotations

import os
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from typing import BinaryIO

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = re.compile(PAT)


@lru_cache(maxsize=None)
def _special_token_re(special_tokens: tuple[str, ...]) -> re.Pattern:
    # longest first, so with overlapping tokens the longer one wins
    alternatives = sorted(special_tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, alternatives)) + ")")


def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """Split on special tokens and keep them: "a<|endoftext|>b" -> ["a", "<|endoftext|>", "b"]."""
    if not special_tokens:
        return [text]
    return [part for part in _special_token_re(tuple(special_tokens)).split(text) if part]


def find_chunk_boundaries(file: BinaryIO, desired_num_chunks: int, split_special_token: bytes) -> list[int]:
    """
    Byte offsets that cut the file into about desired_num_chunks pieces, each boundary
    moved forward to the next split_special_token so no document is cut in half.
    Can return fewer chunks than asked for if boundaries collide.
    """
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size

    read_size = 4096
    for bi in range(1, len(boundaries) - 1):
        pos = boundaries[bi]
        file.seek(pos)
        while True:
            block = file.read(read_size)
            if block == b"":
                boundaries[bi] = file_size
                break
            found_at = block.find(split_special_token)
            if found_at != -1:
                boundaries[bi] = pos + found_at
                break
            pos += read_size

    return sorted(set(boundaries))


def _count_range(path: str, start: int, end: int, special_tokens: list[str]) -> Counter[str]:
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")

    counts: Counter[str] = Counter()
    for part in split_on_special_tokens(text, special_tokens):
        if part in special_tokens:
            continue
        counts.update(m.group(0) for m in PAT_RE.finditer(part))
    return counts


def count_pretokens(path: str | os.PathLike, special_tokens: list[str], num_processes: int = 1) -> Counter[str]:
    """Count every pre-token in a text file, splitting the work across num_processes workers."""
    split_token = (special_tokens[0] if special_tokens else "<|endoftext|>").encode("utf-8")
    with open(path, "rb") as f:
        boundaries = find_chunk_boundaries(f, max(4 * num_processes, 1), split_token)

    jobs = [(str(Path(path)), start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
    total: Counter[str] = Counter()
    with Pool(num_processes) as pool:
        for counts in pool.starmap(_count_range, jobs):
            total.update(counts)
    return total
