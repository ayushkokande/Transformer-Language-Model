"""Compare the TinyStories (10K) and OWT (32K) tokenizers.

Bytes/token for each tokenizer on 10 sampled docs from each validation set, plus
encoding throughput and what that means for tokenizing the Pile (825 GB).
Saves everything to results/tokenizer_experiments.json.

    uv run python scripts/tokenizer_experiments.py
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from student.tokenizer import Tokenizer

SPECIAL = "<|endoftext|>"
PILE_BYTES = 825 * 10**9


def load_tokenizer(art_dir: Path) -> Tokenizer:
    return Tokenizer.from_files(
        vocab_filepath=str(art_dir / "vocab.json"),
        merges_filepath=str(art_dir / "merges.txt"),
        special_tokens=[SPECIAL],
    )


def sample_docs(path: Path, n: int, seed: int) -> list[str]:
    docs = [d.strip() for d in path.read_text(encoding="utf-8").split(SPECIAL) if d.strip()]
    return random.Random(seed).sample(docs, n)


def bytes_per_token(tok: Tokenizer, docs: list[str]) -> dict:
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    n_tokens = sum(len(tok.encode(d)) for d in docs)
    per_doc = [len(d.encode("utf-8")) / len(tok.encode(d)) for d in docs]
    return {
        "bytes": n_bytes,
        "tokens": n_tokens,
        "bytes_per_token": n_bytes / n_tokens,
        "mean_of_per_doc_ratios": statistics.fmean(per_doc),
    }


def throughput(tok: Tokenizer, path: Path, n_bytes: int) -> dict:
    with path.open("rb") as f:
        data = f.read(n_bytes)
    text = data.decode("utf-8", errors="ignore")
    t0 = time.perf_counter()
    ids = tok.encode(text)
    dt = time.perf_counter() - t0
    bps = len(data) / dt
    return {
        "sample_bytes": len(data),
        "seconds": dt,
        "bytes_per_second": bps,
        "tokens": len(ids),
        "pile_825GB_hours": PILE_BYTES / bps / 3600,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ts_art", default="artifacts")
    p.add_argument("--owt_art", default="artifacts_owt")
    p.add_argument("--ts_valid", default="data/TinyStoriesV2-GPT4-valid.txt")
    p.add_argument("--owt_valid", default="data/owt_valid.txt")
    p.add_argument("--n_docs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--throughput_bytes", type=int, default=5_000_000)
    p.add_argument("--out", default="results/tokenizer_experiments.json")
    args = p.parse_args()

    toks = {"ts10k": load_tokenizer(Path(args.ts_art)), "owt32k": load_tokenizer(Path(args.owt_art))}
    data = {"tinystories": Path(args.ts_valid), "owt": Path(args.owt_valid)}
    docs = {name: sample_docs(path, args.n_docs, args.seed) for name, path in data.items()}

    out: dict = {"n_docs": args.n_docs, "seed": args.seed, "compression": {}, "throughput": {}}
    for tname, tok in toks.items():
        for dname, ds in docs.items():
            r = bytes_per_token(tok, ds)
            out["compression"][f"{tname}_on_{dname}"] = r
            print(f"{tname:>7} on {dname:<11}: {r['bytes_per_token']:.3f} bytes/token "
                  f"({r['bytes']:,} bytes -> {r['tokens']:,} tokens)")

    for tname, dname in (("ts10k", "tinystories"), ("owt32k", "owt")):
        r = throughput(toks[tname], data[dname], args.throughput_bytes)
        out["throughput"][f"{tname}_on_{dname}"] = r
        print(f"{tname:>7} throughput on {dname}: {r['bytes_per_second'] / 1e6:.2f} MB/s "
              f"-> Pile (825 GB) in ~{r['pile_825GB_hours']:.0f} h single-process")

    out["max_token_id"] = {name: max(t.vocab) for name, t in toks.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
