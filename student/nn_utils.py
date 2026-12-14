from __future__ import annotations

import math
from collections.abc import Iterable

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood. logits (..., vocab_size), targets (...) of token ids."""
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


def clip_grad_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float, eps: float = 1e-6) -> float:
    """
    Scale all gradients in place so their combined l2 norm is at most max_norm.
    Returns the norm before clipping.
    """
    # list first: parameters is often a generator (model.parameters()) and is read twice
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_norm = float(torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads)))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
    return total_norm


def cosine_lr(it: int, max_lr: float, min_lr: float, warmup_iters: int, cosine_cycle_iters: int) -> float:
    """Linear warmup to max_lr, cosine decay to min_lr at cosine_cycle_iters, then constant."""
    if it <= warmup_iters:
        return max_lr * it / warmup_iters if warmup_iters > 0 else max_lr
    if it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)
    return min_lr
