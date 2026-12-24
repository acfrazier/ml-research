"""Unit tests for Stage 15A: Boundary-Value Marginal-Depth Pondering Free-Energy (`LeafCoreV2`)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ml_research.leaf_agent.leaf_core_v2 import (
    LeafCoreV2,
    LeafCoreV2Config,
    generate_bytes_leaf_v2,
    load_leaf_v2_checkpoint,
    save_leaf_v2_checkpoint,
)


def _tiny_ponder_cfg() -> LeafCoreV2Config:
    return LeafCoreV2Config(
        name="tiny_ponder_test",
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_unique_layers=1,
        recurrence_k=4,
        glial_heads=4,
        glial_dk=8,
        glial_dv=8,
        glial_chunk=8,
        engram_buckets=256,
        engram_dim=8,
        copy_window=16,
        copy_min_lag=4,
        use_pointer_head=True,
        pointer_heads=2,
        pointer_dh=16,
        pointer_min_lag=4,
        use_ponder_marginal=True,
        ponder_prior_p=0.30,
    )


def test_bv_ponder_strict_causality_and_marginal_identity() -> None:
    """Pondering q_{n,r} and marginal mixture logits must be strictly causal and exact."""
    mx.random.seed(15)
    model = LeafCoreV2(_tiny_ponder_cfg())

    x1 = mx.array(np.random.default_rng(7).integers(0, 256, size=(2, 24), dtype=np.int32))
    x2_np = np.array(x1)
    x2_np[:, 13:] = (x2_np[:, 13:] + 53) % 256
    x2 = mx.array(x2_np)

    lg1, d1 = model.forward_with_diagnostics(x1)
    lg2, d2 = model.forward_with_diagnostics(x2)
    mx.eval(lg1, lg2, d1["q_probs"], d2["q_probs"], d1["ponder_kl"])

    # Strict causality for both marginal logits AND halting distribution q_{n,r}!
    diff_lg = float(mx.max(mx.abs(lg1[:, :13, :] - lg2[:, :13, :])).item())
    diff_q = float(mx.max(mx.abs(d1["q_probs"][:, :, :13] - d2["q_probs"][:, :, :13])).item())
    assert diff_lg < 1e-4, f"Marginal logits leaked future bytes: {diff_lg}"
    assert diff_q < 1e-5, f"Halting distribution q_probs leaked future bytes: {diff_q}"

    # Simplex sum_r q_{n,r} == 1.0 identically, and KL >= 0
    q_sum = np.asarray(mx.sum(d1["q_probs"], axis=0))
    assert np.max(np.abs(q_sum - 1.0)) < 1e-5
    assert float(d1["ponder_kl"].item()) >= -1e-6

    # Exact identity: cross_entropy(marginal_logp, y) == -log(sum_r q_{n,r} p_r(y_n))
    y = mx.array(np.random.default_rng(9).integers(0, 256, size=(2, 24), dtype=np.int32))
    ce_from_logits = nn.losses.cross_entropy(lg1, y, reduction="none")
    all_logp = d1["all_logits"] - mx.logsumexp(d1["all_logits"], axis=-1, keepdims=True)
    p_y = mx.exp(mx.take_along_axis(all_logp, y[None, :, :, None], axis=-1)[..., 0])  # [K, B, T]
    explicit_nll = -mx.log(mx.maximum(mx.sum(d1["q_probs"] * p_y, axis=0), 1e-12))
    mx.eval(ce_from_logits, explicit_nll)
    err = float(mx.max(mx.abs(ce_from_logits - explicit_nll)).item())
    assert err < 1e-4, f"Marginal logsumexp mismatch: {err}"


def test_bv_ponder_true_early_exit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """True early-exit actually skips ticks (< K) and INT8 checkpoint preserves halt_head."""
    mx.random.seed(21)
    model = LeafCoreV2(_tiny_ponder_cfg())
    prompt = b"<|user|>fix foo.py\n<|assistant|>"

    out_early, stats_early = generate_bytes_leaf_v2(
        model, prompt, max_new_bytes=6, stop_seq=None, exit_threshold=0.20, return_stats=True
    )
    out_full, stats_full = generate_bytes_leaf_v2(
        model, prompt, max_new_bytes=6, stop_seq=None, exit_threshold=None, return_stats=True
    )
    assert len(out_early) == 6 and len(out_full) == 6
    # With init sigmoid(-1.1) ~= 0.25 > 0.20, threshold 0.20 exits at tick 1 (< K=4)!
    assert stats_early["mean_ticks"] < 2.0, f"Expected early exit < 2 ticks, got {stats_early}"
    assert stats_full["mean_ticks"] == 4.0

    save_leaf_v2_checkpoint(model, tmp_path / "ponder_ckpt", quantize_int8=True)
    reloaded = load_leaf_v2_checkpoint(tmp_path / "ponder_ckpt")
    assert reloaded.cfg.use_ponder_marginal is True
    assert reloaded.halt_head is not None and reloaded.halt_bias is not None

    x = mx.array([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=mx.int32)
    _, d_orig = model.forward_with_diagnostics(x)
    _, d_re = reloaded.forward_with_diagnostics(x)
    mx.eval(d_orig["q_probs"], d_re["q_probs"])
    assert float(mx.max(mx.abs(d_orig["q_probs"] - d_re["q_probs"])).item()) < 0.03
