from __future__ import annotations

import math

import torch

from student.rope import RotaryPositionalEmbedding
from student.softmax import masked_softmax, softmax


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(Q K^T / sqrt(d_k)) V. mask is boolean, True where a query may attend to a key."""
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.shape[-1])
    probs = softmax(scores, dim=-1) if mask is None else masked_softmax(scores, mask, dim=-1)
    return probs @ V


def causal_mask(seq_len: int, device: torch.device | str | None = None) -> torch.Tensor:
    return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))


def multihead_self_attention(
    x: torch.Tensor,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    o_proj: torch.Tensor,
    num_heads: int,
    rope: RotaryPositionalEmbedding | None = None,
    token_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Causal multi-head self-attention on x of shape (..., seq_len, d_model).

    The projections are (d_out, d_in) weight matrices, as stored by Linear. Heads are
    split out of the projected Q, K, V and handled as one more batch dimension. If rope
    is given it is applied to Q and K (positions default to 0..seq_len-1).
    """
    *batch, seq_len, d_model = x.shape
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    head_dim = d_model // num_heads

    def split_heads(t: torch.Tensor) -> torch.Tensor:
        return t.view(*batch, seq_len, num_heads, head_dim).transpose(-3, -2)

    Q = split_heads(x @ q_proj.T)
    K = split_heads(x @ k_proj.T)
    V = split_heads(x @ v_proj.T)

    if rope is not None:
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device)
        Q = rope(Q, token_positions)
        K = rope(K, token_positions)

    out = scaled_dot_product_attention(Q, K, V, mask=causal_mask(seq_len, x.device))
    out = out.transpose(-3, -2).reshape(*batch, seq_len, d_model)
    return out @ o_proj.T
