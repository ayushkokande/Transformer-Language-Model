#!/usr/bin/env python3
"""
Generate text from a trained checkpoint with temperature and top-p sampling.

    uv run python -m student.decode --checkpoint artifacts/checkpoints/checkpoint_100000.pt \
        --vocab_json artifacts/vocab.json --merges_txt artifacts/merges.txt \
        --prompt "Once upon a time" --temperature 0.8 --top_p 0.95
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch

from student.lm import TransformerLM
from student.softmax import softmax
from student.tokenizer import Tokenizer


def infer_hparams_from_state_dict(
    state: dict[str, torch.Tensor],
    context_length: int | None = None,
    num_heads: int | None = None,
) -> dict[str, int]:
    """
    Read the model shape back from a state dict. context_length and num_heads can only
    be inferred from the RoPE buffers, which newer checkpoints don't save, so for those
    they have to be passed in.
    """
    vocab_size, d_model = state["token_embeddings.weight"].shape
    layer_ids = {int(k.split(".")[1]) for k in state if k.startswith("layers.") and k.split(".")[1].isdigit()}
    num_layers = max(layer_ids) + 1 if layer_ids else 0

    rope_cos_key = next((k for k in state if k.endswith("rope.cos")), None)
    if rope_cos_key is not None:
        cos = state[rope_cos_key]
        context_length = context_length or int(cos.shape[0])
        num_heads = num_heads or int(d_model // (2 * int(cos.shape[1])))
    if context_length is None or num_heads is None:
        raise ValueError(
            "Checkpoint has no 'rope.cos' buffer, so context_length and num_heads cannot be "
            "inferred. Pass them explicitly (e.g. --context_length 256 --num_heads 8)."
        )

    w1_key = next(k for k in state if k.endswith("ffn.w1.W"))
    return {
        "vocab_size": int(vocab_size),
        "context_length": int(context_length),
        "d_model": int(d_model),
        "num_layers": int(num_layers),
        "num_heads": int(num_heads),
        "d_ff": int(state[w1_key].shape[0]),
    }


def load_model(
    checkpoint: str | Path,
    device: str,
    context_length: int | None = None,
    num_heads: int | None = None,
) -> TransformerLM:
    """Load a training checkpoint (or a bare state dict) into an eval-mode model."""
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hparams = infer_hparams_from_state_dict(state, context_length=context_length, num_heads=num_heads)
    model = TransformerLM(**hparams).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """
    Sample one token id from (vocab_size,) logits. temperature 0 is greedy. With top_p < 1
    only the smallest set of tokens whose probabilities add up to top_p is kept.
    """
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    probs = softmax(logits / temperature, dim=-1)
    if top_p >= 1.0:
        return torch.multinomial(probs, num_samples=1)

    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    # keep a token if the tokens ranked above it don't reach top_p yet
    keep = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) < top_p
    keep[..., 0] = True
    kept = sorted_probs * keep
    choice = torch.multinomial(kept / kept.sum(dim=-1, keepdim=True), num_samples=1)
    return sorted_ids.gather(dim=-1, index=choice)


@torch.no_grad()
def generate(
    model: TransformerLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    end_id: int | None = None,
) -> Iterator[int]:
    """Yield new token ids one at a time, stopping after end_id or max_new_tokens."""
    device = next(model.parameters()).device
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -model.context_length :])
        next_id = sample_next_token(logits[0, -1], temperature=temperature, top_p=top_p)
        idx = torch.cat([idx, next_id.view(1, 1)], dim=1)
        yield int(next_id)
        if end_id is not None and int(next_id) == end_id:
            break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a trained Transformer LM checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--vocab_json", type=str, required=True)
    p.add_argument("--merges_txt", type=str, required=True)
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--prompt_path", type=str, default=None, help="Read the prompt from this file instead")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    p.add_argument("--top_p", type=float, default=1.0, help="1.0 = no top-p truncation")
    p.add_argument("--end_token", type=str, default="<|endoftext|>", help="Stop when this token is generated")
    p.add_argument("--context_length", type=int, default=None, help="Needed if the checkpoint has no rope.cos")
    p.add_argument("--num_heads", type=int, default=None, help="Needed if the checkpoint has no rope.cos")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prompt = Path(args.prompt_path).read_text(encoding="utf-8") if args.prompt_path else args.prompt

    tokenizer = Tokenizer.from_files(args.vocab_json, args.merges_txt, special_tokens=[args.end_token])
    model = load_model(args.checkpoint, args.device, context_length=args.context_length, num_heads=args.num_heads)

    prompt_ids = tokenizer.encode(prompt)
    new_ids = list(
        generate(
            model,
            prompt_ids,
            args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            end_id=tokenizer.token_id(args.end_token),
        )
    )
    print(tokenizer.decode(prompt_ids + new_ids))


if __name__ == "__main__":
    main()
