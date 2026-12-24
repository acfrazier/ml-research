"""Unit tests for Stage 13A/13B: Norm-Free 3-Tier SU(2) LLG + Dyadic WY Glial + Copy Radar."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ml_research.leaf_agent.su2_llg_brain import (
    EpisodicCopyRadar,
    SU2LeafConfig,
    SU2LLGLeafBrain,
    SparseHouseholderGlialMemory,
    dyadic_lower_tri_inv,
    svd_spectroscopy_report,
)


def test_dyadic_lower_tri_inv_exact() -> None:
    """Verify O(log C) dyadic Schur block inversion matches L @ L_inv = I exactly."""
    rng = np.random.default_rng(7)
    C = 32
    M = np.tril(rng.normal(0.0, 0.35, size=(2, 3, C, C)).astype(np.float32), k=-1)
    L = mx.array(np.eye(C, dtype=np.float32)[None, None, :, :] + M)
    L_inv = dyadic_lower_tri_inv(L)
    prod = mx.matmul(L, L_inv)
    mx.eval(prod)
    eye = np.broadcast_to(np.eye(C, dtype=np.float32), (2, 3, C, C))
    err = float(np.max(np.abs(np.asarray(prod) - eye)))
    assert err < 2e-5, f"Dyadic inverse mismatch: max_err={err}"


def test_householder_glial_wy_matches_sequential_even_at_high_beta() -> None:
    """Chunked WY parallel Householder Delta must match exact sequential O(T) streaming."""
    mx.random.seed(11)
    glial = SparseHouseholderGlialMemory(d_in=48, n_heads=4, d_k=8, d_v=12, chunk_size=16)
    # Push beta near ~0.92 (stress test!) to verify exactness under strong Householder reflection
    glial.beta_proj.bias = mx.full((4,), 3.0, dtype=mx.float32)
    x = mx.random.normal((2, 53, 48))  # deliberately non-multiple of chunk_size=16!
    y_par = glial(x)
    y_seq = glial.forward_sequential(x)
    mx.eval(y_par, y_seq)
    err = float(mx.max(mx.abs(y_par - y_seq)).item())
    assert err < 2e-4, f"WY parallel vs sequential Glial mismatch: {err}"


def test_su2_llg_3tier_strict_causality_and_s2_manifold() -> None:
    """All 3 tiers (Ewald + Glial + Engram + Copy Radar) must be strictly causal & norm-free on S^2."""
    mx.random.seed(13)
    cfg = SU2LeafConfig(
        name="test_su2",
        n_spinors=16,
        d_mix=48,
        glial_heads=4,
        glial_dk=8,
        glial_dv=12,
        short_window=16,
        chunk_size=16,
        recurrence_k=4,
        use_engram=True,
        engram_buckets=256,
        engram_dim=8,
        use_copy_radar=True,
        copy_window=32,
    )
    model = SU2LLGLeafBrain(cfg)
    # Verify ZERO LayerNorm/RMSNorm parameters in the entire model!
    from mlx.utils import tree_flatten

    names = [k for k, _ in tree_flatten(model.parameters())]
    assert not any("norm" in n.lower() for n in names), f"Found unexpected norm param: {names}"

    # Create a sequence with repeated 4-byte pattern so Copy Radar fires!
    base = np.array(
        list(b'{"path": "src/main.py"} -> read {"path": "src/main.py"} ok!!'),
        dtype=np.int32,
    )
    x1 = mx.array(base[None, :])
    x2_np = base.copy()
    cut = 30
    x2_np[cut:] = (x2_np[cut:] + 77) % 256
    x2 = mx.array(x2_np[None, :])

    l1, d1 = model.forward_with_diagnostics(x1, collect_ticks=True)
    l2, _ = model.forward_with_diagnostics(x2, collect_ticks=False)
    mx.eval(l1, l2, d1["s_final"])

    # 1. Exact S^2 unit-sphere preservation!
    norms = mx.sqrt(mx.sum(d1["s_final"] ** 2, axis=-1))
    mx.eval(norms)
    norm_err = float(mx.max(mx.abs(norms - 1.0)).item())
    assert norm_err < 1e-5, f"Spinors left S^2 manifold! max |norm-1|={norm_err}"

    # 2. Strict bit-exact causality before `cut`!
    diff_before = float(mx.max(mx.abs(l1[:, :cut, :] - l2[:, :cut, :])).item())
    diff_after = float(mx.max(mx.abs(l1[:, cut:, :] - l2[:, cut:, :])).item())
    assert diff_before < 1e-5, f"Causality leak before cut={cut}! max_diff={diff_before}"
    assert diff_after > 1e-3, "Model appears insensitive to input changes after cut!"

    # 3. Verify Copy Radar fires strictly on the repeated `"src/main.py"` suffix!
    radar = EpisodicCopyRadar(48, window=64)
    cm = radar.compute_copy_logits(x1)
    mx.eval(cm)
    # At the second occurrence of `"src/` (around index 43..46), next byte `'m'` (ord('m')=109) must be boosted!
    idx_second = base.astype(np.uint8).tobytes().rfind(b"src/") + 3  # index of '/'
    assert float(cm[0, idx_second, ord("m")].item()) >= 2.0, "Copy Radar missed exact 4-byte suffix match!"

    # 3b. Verify min_lag=16 blocks short self-echo loops (lag=5) while preserving real lag=32 copies!
    echo = np.array(list(b"test|test|test|"), dtype=np.int32)
    r_anti = EpisodicCopyRadar(48, window=64, min_lag=16)
    cm_echo = r_anti.compute_copy_logits(mx.array(echo[None, :]))
    cm_long = r_anti.compute_copy_logits(x1)
    mx.eval(cm_echo, cm_long)
    assert float(mx.max(cm_echo).item()) == 0.0, "min_lag=16 failed to suppress short lag=5 self-echo!"
    assert float(cm_long[0, idx_second, ord("m")].item()) >= 2.0, "min_lag=16 broke legitimate lag=32 copy!"

    # 4. Depth extrapolation K=4 -> K=8 & SVD spectroscopy
    l8, d8 = model.forward_with_diagnostics(x1, recurrence_k=8, collect_ticks=True)
    mx.eval(l8)
    assert len(d8["tick_rms_deltas"]) == 8
    assert np.isfinite(np.asarray(l8)).all()
    spec = svd_spectroscopy_report(model)
    assert len(spec) >= 5


def test_hybrid_su2_w64_local_attention_normfree_and_causal() -> None:
    """Stage 13C: Spherical W=64 sliding-window attention must remain zero-norm, S^2-unit, and strictly causal."""
    mx.random.seed(19)
    cfg = SU2LeafConfig(
        name="test_hybrid_w64",
        n_spinors=16,
        d_mix=48,
        glial_heads=4,
        glial_dk=8,
        glial_dv=12,
        short_window=16,
        chunk_size=16,
        recurrence_k=4,
        use_engram=True,
        engram_buckets=256,
        engram_dim=8,
        use_copy_radar=True,
        copy_window=64,
        copy_min_lag=16,
        local_attn_window=16,
        local_attn_heads=4,
        local_attn_dh=12,
    )
    model = SU2LLGLeafBrain(cfg)
    from mlx.utils import tree_flatten

    names = [k for k, _ in tree_flatten(model.parameters())]
    assert not any("norm" in n.lower() for n in names), f"Hybrid model introduced norm param: {names}"

    x1 = mx.random.randint(0, 256, (1, 48), dtype=mx.int32)
    x2_np = np.asarray(x1).copy()
    cut = 24
    x2_np[:, cut:] = (x2_np[:, cut:] + 53) % 256
    x2 = mx.array(x2_np)

    l1, d1 = model.forward_with_diagnostics(x1, collect_ticks=True)
    l2, _ = model.forward_with_diagnostics(x2, collect_ticks=False)
    mx.eval(l1, l2, d1["s_final"])

    norms = mx.sqrt(mx.sum(d1["s_final"] ** 2, axis=-1))
    mx.eval(norms)
    assert float(mx.max(mx.abs(norms - 1.0)).item()) < 1e-5
    assert float(mx.max(mx.abs(l1[:, :cut, :] - l2[:, :cut, :])).item()) < 1e-5
    assert float(mx.max(mx.abs(l1[:, cut:, :] - l2[:, cut:, :])).item()) > 1e-3
