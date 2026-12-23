"""Unit tests for Stage 9 Substrate-style streaming primitives and 1-pass causal localization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml_research.streaming.deepseek_v41_streamer import (
    FP4_LUT,
    PackedTensorLRU,
    apply_rotary_tail_outofplace,
    dequant_fp4_ue8m0,
    dequant_fp8_ue8m0,
    hc_split_sinkhorn_pt,
    precompute_freqs_cis_pt,
    sparse_attn_pt,
)


def test_packed_tensor_lru_pinning_and_eviction():
    cache = PackedTensorLRU(max_bytes=100)
    trunk = torch.zeros(10, dtype=torch.float32)  # 40 B pinned
    e0 = torch.zeros(10, dtype=torch.int8)        # 10 B expert
    e1 = torch.ones(40, dtype=torch.int8)         # 40 B expert
    e2 = torch.full((30,), 2, dtype=torch.int8)   # 30 B expert -> forces eviction of LRU e0
    cache.put("trunk", trunk, pin=True)
    cache.put("e0", e0, pin=False)
    cache.put("e1", e1, pin=False)
    assert cache.get("trunk") is not None
    assert cache.get("e0") is not None  # touch e0 so e1 becomes LRU!
    cache.put("e2", e2, pin=False)
    assert cache.get("trunk") is not None
    assert cache.get("e0") is not None
    assert cache.get("e1") is None
    assert cache.get("e2") is not None
    assert cache.total_bytes == 80

    # Verify multi-token suppress mask broadcasting (regression test for m >= 2!)
    tok_idx = torch.tensor([1, 5], dtype=torch.long)
    w_e = torch.tensor([[0.4], [0.6]], dtype=torch.float32)
    scale_vec = torch.where((tok_idx == 5).unsqueeze(-1), torch.zeros_like(w_e), torch.ones_like(w_e))
    assert scale_vec.shape == w_e.shape == (2, 1)
    assert torch.allclose(w_e * scale_vec, torch.tensor([[0.4], [0.0]]))


def test_fp4_and_fp8_ue8m0_dequant_exact():
    # Pack known nibbles: low=3 (1.5), high=12 (-2.0) -> byte = (12 << 4) | 3 = 195 -> int8(-61)
    byte_val = np.uint8((12 << 4) | 3).view(np.int8)
    w_i8 = torch.full((4, 32), int(byte_val), dtype=torch.int8)  # logical [4, 64]
    # e8m0 scale = 2.0 on block 0, 0.25 on block 1
    sc_f = torch.tensor([[2.0, 0.25]] * 4, dtype=torch.float32).to(torch.float8_e8m0fnu)
    w = dequant_fp4_ue8m0(w_i8, sc_f)
    assert w.shape == (4, 64)
    # Block 0 (cols 0..31): alternating 1.5*2=3.0 and -2.0*2=-4.0
    assert torch.allclose(w[:, 0:32:2], torch.full((4, 16), 3.0))
    assert torch.allclose(w[:, 1:32:2], torch.full((4, 16), -4.0))
    # Block 1 (cols 32..63): alternating 1.5*0.25=0.375 and -2.0*0.25=-0.5
    assert torch.allclose(w[:, 32:64:2], torch.full((4, 16), 0.375))
    assert torch.allclose(w[:, 33:64:2], torch.full((4, 16), -0.5))

    # FP8 2D 32x32 block scale
    w_fp8 = torch.ones((64, 64), dtype=torch.float32).to(torch.float8_e4m3fn)
    sc2 = torch.tensor([[1.0, 2.0], [4.0, 0.5]], dtype=torch.float32).to(torch.float8_e8m0fnu)
    w8 = dequant_fp8_ue8m0(w_fp8, sc2)
    assert torch.allclose(w8[:32, :32], torch.full((32, 32), 1.0))
    assert torch.allclose(w8[:32, 32:], torch.full((32, 32), 2.0))
    assert torch.allclose(w8[32:, :32], torch.full((32, 32), 4.0))
    assert torch.allclose(w8[32:, 32:], torch.full((32, 32), 0.5))

    # FP8 1D row-wise block scale (Engram layout [rows, dim//32])
    w_eng = torch.full((3, 64), 1.5, dtype=torch.float32).to(torch.float8_e4m3fn)
    sc1 = torch.tensor([[2.0, 4.0], [0.5, 1.0], [8.0, 0.25]], dtype=torch.float32).to(torch.float8_e8m0fnu)
    we = dequant_fp8_ue8m0(w_eng, sc1)
    assert torch.allclose(we[0, :32], torch.full((32,), 3.0))
    assert torch.allclose(we[0, 32:], torch.full((32,), 6.0))
    assert torch.allclose(we[2, 32:], torch.full((32,), 0.375))


def test_sinkhorn_hc_and_sparse_attn_sink_and_autograd():
    torch.manual_seed(0)
    hc = 4
    mixes = torch.randn(1, 5, (2 + hc) * hc, requires_grad=True)
    hc_scale = torch.tensor([0.5, 0.5, 0.5])
    hc_base = torch.zeros((2 + hc) * hc)
    pre, post, comb = hc_split_sinkhorn_pt(mixes, hc_scale, hc_base, hc_mult=hc, sinkhorn_iters=20, eps=1e-6)
    assert pre.shape == (1, 5, hc) and post.shape == (1, 5, hc) and comb.shape == (1, 5, hc, hc)
    # Doubly stochastic rows & cols
    assert torch.allclose(comb.sum(dim=-1), torch.ones(1, 5, hc), atol=1e-4)
    assert torch.allclose(comb.sum(dim=-2), torch.ones(1, 5, hc), atol=1e-4)
    (pre.sum() + post.sum() + comb.sum()).backward()
    assert mixes.grad is not None and torch.isfinite(mixes.grad).all()

    # Sparse attention with attn_sink vs exact manual formula + all-(-1) safety
    B, S, H, D = 1, 3, 4, 8
    q = torch.randn(B, S, H, D, requires_grad=True)
    kv = torch.randn(B, 4, D, requires_grad=True)
    sink = torch.tensor([0.5, -1.0, 2.0, 0.0])
    idxs = torch.tensor([[[0, -1, -1], [0, 1, -1], [-1, -1, -1]]], dtype=torch.int32)
    scale = D ** -0.5
    out = sparse_attn_pt(q, kv, sink, idxs, scale)
    assert torch.isfinite(out).all()
    # Row 2 has all -1 -> exact zero output (matches kernel.py convention!)
    assert torch.allclose(out[0, 2], torch.zeros(H, D), atol=1e-6)
    # Row 1 attends to tokens 0 and 1 with sink in denominator
    for h_i in range(H):
        s0 = float((q[0, 1, h_i].detach() @ kv[0, 0].detach()) * scale)
        s1 = float((q[0, 1, h_i].detach() @ kv[0, 1].detach()) * scale)
        ss = float(sink[h_i])
        m = max(s0, s1, ss)
        e0, e1, es = np.exp(s0 - m), np.exp(s1 - m), np.exp(ss - m)
        expected = (e0 * kv[0, 0] + e1 * kv[0, 1]) / (e0 + e1 + es)
        assert torch.allclose(out[0, 1, h_i], expected, atol=1e-5)
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # Out-of-place inverse RoPE roundtrip
    fc = precompute_freqs_cis_pt(4, 3, 0, 10000.0, 1.0, 32.0, 1.0)
    x = torch.randn(1, 3, 2, 8)
    xr = apply_rotary_tail_outofplace(x, fc, 4, inverse=False)
    x_rt = apply_rotary_tail_outofplace(xr, fc, 4, inverse=True)
    assert torch.allclose(x, x_rt, atol=1e-5)


def test_one_pass_causal_attribution_matches_exact_suppression_and_neuron_sum():
    """Verify D_hat == D_exact for linear readout and sum_j D_hat_neuron == D_hat_expert exactly."""
    torch.manual_seed(7)
    D, d_ff, E, K = 16, 24, 6, 2
    x = torch.randn(D)
    W_g = torch.randn(E, d_ff, D) * 0.2
    W_u = torch.randn(E, d_ff, D) * 0.2
    W_d = torch.randn(E, D, d_ff) * 0.2
    v_margin = torch.randn(D)  # linear target margin direction

    inds = [1, 4]
    scores = [0.65, 0.35]
    raw_y = []
    acts = []
    for e in inds:
        a = F.silu(W_g[e] @ x) * (W_u[e] @ x)
        acts.append(a)
        raw_y.append(W_d[e] @ a)
    c_vecs = [scores[k] * raw_y[k] for k in range(K)]

    # Base residual + linear functional F(h) = <h, v_margin>
    delta = torch.zeros(D, requires_grad=True)
    h_out = x + sum(c_vecs) + delta
    F_base = (h_out * v_margin).sum()
    (g_delta,) = torch.autograd.grad(F_base, (delta,))

    for k, e in enumerate(inds):
        d_hat = float((c_vecs[k] * g_delta).sum())
        # Exact suppression: drop c_vecs[k]
        F_sup = ((x + sum(c_vecs) - c_vecs[k]) * v_margin).sum()
        d_exact = float((F_base - F_sup).detach())
        assert abs(d_hat - d_exact) < 1e-5
        # Additive neuron decomposition
        d_neurons = scores[k] * acts[k] * (W_d[e].T @ g_delta)
        assert abs(float(d_neurons.sum()) - d_hat) < 1e-5

    # Exact revisiting decomposition c_B - c_A = g_B(y_B - y_A) + (g_B - g_A)y_A
    ga, gb = 0.65, 0.40
    ya, yb = raw_y[0], raw_y[1]
    ca, cb = ga * ya, gb * yb
    recon = gb * (yb - ya) + (gb - ga) * ya
    assert torch.allclose(cb - ca, recon, atol=1e-6)
