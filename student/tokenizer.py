from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from student.pretokenize import PAT_RE, split_on_special_tokens


class Tokenizer:
    """Byte-level BPE tokenizer built from a vocabulary and an ordered list of merges."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []

        self._bytes_to_id = {token: i for i, token in vocab.items()}
        # special tokens that aren't in the vocab yet get new ids at the end
        for token in self.special_tokens:
            b = token.encode("utf-8")
            if b not in self._bytes_to_id:
                new_id = max(self.vocab, default=-1) + 1
                self.vocab[new_id] = b
                self._bytes_to_id[b] = new_id

        self._merge_rank = {pair: rank for rank, pair in enumerate(merges)}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        """Load the vocab.json / merges.txt written by train_bpe.py (token bytes stored as hex)."""
        with Path(vocab_filepath).open(encoding="utf-8") as f:
            vocab = {int(i): bytes.fromhex(h) for i, h in json.load(f).items()}

        merges = []
        with Path(merges_filepath).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a, b = line.split()
                    merges.append((bytes.fromhex(a), bytes.fromhex(b)))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def token_id(self, token: str) -> int | None:
        """Id of a token given as text (e.g. "<|endoftext|>"), or None if it isn't in the vocab."""
        return self._bytes_to_id.get(token.encode("utf-8"))

    def _encode_pretoken(self, piece: bytes) -> list[int]:
        """Apply merges to one pre-token, always merging the lowest-rank pair first."""
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            ranks = [self._merge_rank.get(pair) for pair in zip(parts, parts[1:])]
            candidates = [(r, i) for i, r in enumerate(ranks) if r is not None]
            if not candidates:
                break
            _, i = min(candidates)
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self._bytes_to_id[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in split_on_special_tokens(text, self.special_tokens):
            if part in self.special_tokens:
                ids.append(self._bytes_to_id[part.encode("utf-8")])
                continue
            for m in PAT_RE.finditer(part):
                ids.extend(self._encode_pretoken(m.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode an iterable of strings, such as an open text file, one item at a time."""
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Invalid UTF-8 (e.g. a multi-byte character cut in half) becomes U+FFFD."""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
