"""
Tests for the ablation switches in student.lm, gradient clipping in the training loop
and the CSV logging in train.py.

The default model is checked against the same snapshot as test_transformer_lm.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys

import pytest
import torch

from student.attention import multihead_self_attention
from student.lm import (
    FFN_CHOICES,
    NORM_CHOICES,
    POS_CHOICES,
    TransformerBlock,
    TransformerLM,
    rename_reference_weights,
)
from student.nn_utils import clip_grad_norm
from student.rmsnorm import RMSNorm
from student.swiglu import SiLUFFN, SwiGLU

from .common import FIXTURES_PATH


def test_default_lm_matches_reference_snapshot(
    numpy_snapshot, vocab_size, n_keys, d_model, n_layers, n_heads, d_ff, theta, ts_state_dict, in_indices
):
    state_dict, _ = ts_state_dict
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=n_keys,
        d_model=d_model,
        num_layers=n_layers,
        num_heads=n_heads,
        d_ff=d_ff,
        rope_theta=theta,
    )
    model.load_state_dict(rename_reference_weights(state_dict))  # strict: every key must line up
    with torch.no_grad():
        out = model(in_indices)
    numpy_snapshot.assert_match(out, atol=1e-4, rtol=1e-2, test_name="test_transformer_lm")


def test_default_block_structure_unchanged():
    block = TransformerBlock(d_model=32, num_heads=4, d_ff=48, max_seq_len=16, rope_theta=10000.0)
    assert isinstance(block.ln1, RMSNorm) and isinstance(block.ln2, RMSNorm)
    assert isinstance(block.ffn, SwiGLU)
    assert block.rope is not None
    assert list(block.state_dict()) == [
        "ln1.weight",
        "attn_q_proj.W",
        "attn_k_proj.W",
        "attn_v_proj.W",
        "attn_output_proj.W",
        "ln2.weight",
        "ffn.w1.W",
        "ffn.w3.W",
        "ffn.w2.W",
    ]


@pytest.mark.parametrize("norm", NORM_CHOICES)
@pytest.mark.parametrize("pos", POS_CHOICES)
@pytest.mark.parametrize("ffn", FFN_CHOICES)
def test_all_variants_forward_and_backward(norm, pos, ffn):
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=50, context_length=12, d_model=32, num_layers=2, num_heads=4, d_ff=48, norm=norm, pos=pos, ffn=ffn
    )
    idx = torch.randint(0, 50, (3, 12))
    logits = model(idx)
    assert logits.shape == (3, 12, 50)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_norm_none_removes_every_rmsnorm():
    model = TransformerLM(vocab_size=50, context_length=8, d_model=32, num_layers=2, num_heads=4, d_ff=48, norm="none")
    assert not any(isinstance(m, RMSNorm) for m in model.modules())
    assert not any("ln" in name for name, _ in model.named_parameters())


def test_post_norm_block_formula():
    torch.manual_seed(0)
    d_model, heads, T = 32, 4, 10
    block = TransformerBlock(d_model=d_model, num_heads=heads, d_ff=48, max_seq_len=T, rope_theta=10000.0, norm="post")
    x = torch.randn(2, T, d_model)
    with torch.no_grad():
        attn = multihead_self_attention(
            x,
            block.attn_q_proj.W,
            block.attn_k_proj.W,
            block.attn_v_proj.W,
            block.attn_output_proj.W,
            num_heads=heads,
            rope=block.rope,
        )
        h = block.ln1(x + attn)
        expected = block.ln2(h + block.ffn(h))
        torch.testing.assert_close(block(x), expected)


def test_pos_none_skips_rope():
    torch.manual_seed(0)
    d_model, heads, T = 32, 4, 10
    block = TransformerBlock(d_model=d_model, num_heads=heads, d_ff=48, max_seq_len=T, rope_theta=10000.0, pos="none")
    assert block.rope is None
    x = torch.randn(2, T, d_model)
    with torch.no_grad():
        attn = multihead_self_attention(
            block.ln1(x),
            block.attn_q_proj.W,
            block.attn_k_proj.W,
            block.attn_v_proj.W,
            block.attn_output_proj.W,
            num_heads=heads,
        )
        h = x + attn
        expected = h + block.ffn(block.ln2(h))
        torch.testing.assert_close(block(x), expected)


def test_silu_ffn_is_ungated():
    torch.manual_seed(0)
    ffn = SiLUFFN(d_model=16, d_ff=24)
    assert sorted(n for n, _ in ffn.named_parameters()) == ["w1.W", "w2.W"]
    x = torch.randn(3, 16)
    with torch.no_grad():
        expected = torch.nn.functional.silu(x @ ffn.w1.W.T) @ ffn.w2.W.T
        torch.testing.assert_close(ffn(x), expected)


def test_silu_d_ff_2048_param_count_close_to_swiglu_1344():
    swiglu = sum(p.numel() for p in SwiGLU(d_model=512, d_ff=1344).parameters())
    silu = sum(p.numel() for p in SiLUFFN(d_model=512, d_ff=2048).parameters())
    assert swiglu == 3 * 512 * 1344
    assert silu == 2 * 512 * 2048
    assert abs(silu - swiglu) / swiglu < 0.02


def test_invalid_choice_rejected():
    with pytest.raises(ValueError):
        TransformerBlock(d_model=32, num_heads=4, d_ff=48, max_seq_len=8, rope_theta=10000.0, norm="layer")


def test_clip_grad_norm_accepts_a_generator():
    # train.py passes model.parameters(), which can only be iterated once
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 8)
    (model(torch.randn(4, 8)) * 100).sum().backward()
    norm_before = clip_grad_norm(model.parameters(), 1.0)
    norm_after = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters())).item()
    assert norm_before > 1.0
    assert norm_after == pytest.approx(1.0, rel=1e-4)


def test_train_log_csv(tmp_path):
    """Runs train.py for a few CPU steps and checks the CSV/JSON structure (not the loss values)."""
    csv_path = tmp_path / "sub" / "run.csv"
    cmd = [
        sys.executable, "-m", "student.train",
        "--train_data", str(FIXTURES_PATH / "train_tokens.npy"),
        "--val_data", str(FIXTURES_PATH / "val_tokens.npy"),
        "--vocab_size", "10000", "--context_length", "16",
        "--d_model", "32", "--num_layers", "1", "--num_heads", "4", "--d_ff", "64",
        "--batch_size", "2", "--max_iters", "6", "--warmup_iters", "2", "--cosine_cycle_iters", "6",
        "--log_every", "2", "--val_every", "3",
        "--checkpoint_dir", str(tmp_path / "ckpt"), "--checkpoint_every", "1000",
        "--device", "cpu", "--seed", "0",
        "--norm", "post", "--pos", "none", "--ffn", "silu",
        "--log_csv", str(csv_path),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)

    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == ["iter", "train_loss", "val_loss", "lr", "wallclock_s"]
    # log_every=2 -> 0, 2, 4; val_every=3 -> 3; last iteration (5) always logged + validated.
    assert [int(r["iter"]) for r in rows] == [0, 2, 3, 4, 5]
    assert [r["val_loss"] != "" for r in rows] == [False, False, True, False, True]
    assert all(r["train_loss"] != "" and r["lr"] != "" for r in rows)
    times = [float(r["wallclock_s"]) for r in rows]
    assert times == sorted(times)

    meta = json.loads(csv_path.with_suffix(".json").read_text())
    assert meta["args"]["norm"] == "post" and meta["args"]["pos"] == "none" and meta["args"]["ffn"] == "silu"
    assert meta["n_params"] > 0

    # A second run to the same path appends rows without a second header.
    subprocess.run(cmd, check=True, capture_output=True)
    lines = csv_path.read_text().splitlines()
    assert sum(line.startswith("iter,") for line in lines) == 1
    assert len(lines) == 1 + 2 * len(rows)
