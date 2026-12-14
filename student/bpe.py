"""
Byte-level BPE training.

Pre-tokens are counted once, then each merge only touches the words that contain
the merged pair: pair_counts holds the frequency of every adjacent pair, and
pair_to_words maps each pair to the words it appears in.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict

from student.pretokenize import count_pretokens

Word = tuple[bytes, ...]
Pair = tuple[bytes, bytes]


def _pairs(word: Word):
    return zip(word, word[1:])


def _index_pairs(word_counts: dict[Word, int]) -> tuple[Counter[Pair], dict[Pair, set[Word]]]:
    pair_counts: Counter[Pair] = Counter()
    pair_to_words: dict[Pair, set[Word]] = defaultdict(set)
    for word, freq in word_counts.items():
        for pair in _pairs(word):
            pair_counts[pair] += freq
            pair_to_words[pair].add(word)
    return pair_counts, pair_to_words


def _merge_word(word: Word, pair: Pair) -> Word:
    a, b = pair
    out: list[bytes] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _apply_merge(
    word_counts: dict[Word, int],
    pair_counts: Counter[Pair],
    pair_to_words: dict[Pair, set[Word]],
    pair: Pair,
) -> None:
    for word in list(pair_to_words[pair]):
        freq = word_counts.pop(word)

        # take the old word's pairs out of the index
        for p in _pairs(word):
            pair_counts[p] -= freq
            if pair_counts[p] == 0:
                del pair_counts[p]
            words = pair_to_words.get(p)
            if words is not None:
                words.discard(word)
                if not words:
                    del pair_to_words[p]

        # and put the merged word's pairs in
        new_word = _merge_word(word, pair)
        word_counts[new_word] = word_counts.get(new_word, 0) + freq
        for p in _pairs(new_word):
            pair_counts[p] += freq
            pair_to_words.setdefault(p, set()).add(new_word)

    pair_counts.pop(pair, None)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int = 8,
) -> tuple[dict[int, bytes], list[Pair]]:
    """
    Train a byte-level BPE tokenizer on a text file.

    The vocabulary starts as the 256 single bytes followed by the special tokens, and
    merges are added until it has vocab_size entries (or nothing is left to merge).
    Ties between equally frequent pairs go to the lexicographically greater pair.
    """
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    word_counts: dict[Word, int] = Counter()
    for pretoken, count in count_pretokens(input_path, special_tokens, num_processes).items():
        word_counts[tuple(bytes([b]) for b in pretoken.encode("utf-8"))] += count

    pair_counts, pair_to_words = _index_pairs(word_counts)
    merges: list[Pair] = []
    while len(vocab) < vocab_size and pair_counts:
        best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]
        _apply_merge(word_counts, pair_counts, pair_to_words, best)

    return vocab, merges
