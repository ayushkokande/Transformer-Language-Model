from __future__ import annotations

import torch
import torch.nn as nn

from student.attention import multihead_self_attention
from student.embedding import Embedding
from student.linear import Linear
from student.rmsnorm import RMSNorm
from student.rope import RotaryPositionalEmbedding
from student.swiglu import SiLUFFN, SwiGLU

# ablation options; the first of each is the default, which is what the
# checkpoints and the snapshot tests use
NORM_CHOICES = ("pre", "post", "none")
POS_CHOICES = ("rope", "none")
FFN_CHOICES = ("swiglu", "silu")


# reference weight names (as used by the test fixtures) -> parameter names here
REFERENCE_NAMES = {
    "attn.q_proj.weight": "attn_q_proj.W",
    "attn.k_proj.weight": "attn_k_proj.W",
    "attn.v_proj.weight": "attn_v_proj.W",
    "attn.output_proj.weight": "attn_output_proj.W",
    "ffn.w1.weight": "ffn.w1.W",
    "ffn.w2.weight": "ffn.w2.W",
    "ffn.w3.weight": "ffn.w3.W",
    "lm_head.weight": "lm_head.W",
}


def rename_reference_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map a reference state dict onto TransformerBlock / TransformerLM parameter names."""
    out = {}
    for key, value in weights.items():
        for src, dst in REFERENCE_NAMES.items():
            if key.endswith(src):
                key = key[: -len(src)] + dst
                break
        out[key] = value
    return out


class Identity(nn.Module):
    """Takes the place of a norm layer when norm="none"."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


class TransformerBlock(nn.Module):
    """
    Transformer block with causal multi-head self-attention and a position-wise FFN.

    Defaults give the pre-norm block with RoPE and SwiGLU:
        x = x + attn(ln1(x)); x = x + ffn(ln2(x))

    Ablations:
        norm="post": x = ln1(x + attn(x)); x = ln2(x + ffn(x))
        norm="none": pre-norm wiring with ln1/ln2 replaced by identity
        pos="none":  no RoPE on Q and K (no explicit position information)
        ffn="silu":  W2(SiLU(W1 x)) instead of SwiGLU
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        rope_theta: float,
        eps: float = 1e-5,
        norm: str = "pre",
        pos: str = "rope",
        ffn: str = "swiglu",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        _check_choice("norm", norm, NORM_CHOICES)
        _check_choice("pos", pos, POS_CHOICES)
        _check_choice("ffn", ffn, FFN_CHOICES)

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.norm = norm

        # keep the original creation order so the default config gets the same init for a seed
        self.ln1 = RMSNorm(d_model, eps=eps) if norm != "none" else Identity()
        self.attn_q_proj = Linear(d_model, d_model)
        self.attn_k_proj = Linear(d_model, d_model)
        self.attn_v_proj = Linear(d_model, d_model)
        self.attn_output_proj = Linear(d_model, d_model)
        self.rope = (
            RotaryPositionalEmbedding(theta=rope_theta, d_k=self.head_dim, max_seq_len=max_seq_len)
            if pos == "rope"
            else None
        )
        self.ln2 = RMSNorm(d_model, eps=eps) if norm != "none" else Identity()
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff) if ffn == "swiglu" else SiLUFFN(d_model=d_model, d_ff=d_ff)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        return multihead_self_attention(
            x,
            self.attn_q_proj.W,
            self.attn_k_proj.W,
            self.attn_v_proj.W,
            self.attn_output_proj.W,
            num_heads=self.num_heads,
            rope=self.rope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm == "post":
            x = self.ln1(x + self._attn(x))
            x = self.ln2(x + self.ffn(x))
            return x

        # pre-norm (default); ln1/ln2 are Identity when norm="none"
        x = x + self._attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """Transformer language model: embedding + N blocks + final norm + lm_head."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        eps: float = 1e-5,
        norm: str = "pre",
        pos: str = "rope",
        ffn: str = "swiglu",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model

        self.token_embeddings = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    rope_theta=rope_theta,
                    eps=eps,
                    norm=norm,
                    pos=pos,
                    ffn=ffn,
                )
                for _ in range(num_layers)
            ]
        )
        # no final norm for norm="none", post-norm keeps it
        self.ln_final = RMSNorm(d_model, eps=eps) if norm != "none" else Identity()
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(indices)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x)
