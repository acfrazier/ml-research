"""Self-contained unit tests for Stage 5 Zero-SGD Cartridge Linker (`ld.nn`), TIES-Merging, and Exec Scorer."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ml_research.mlx_moe.carver import carve_olmoe_pullback_cholesky
from ml_research.mlx_moe.slot_compiler import (
    BackboneLoRACartridge,
    build_anchor_cache,
    compile_vacant_expert_cartridge,
    compute_anchor_layer_stats,
    link_vacant_cartridges,
    materialize_vacant_cartridge,
)
from mlx_lm.models import olmoe

from ml_research.mlx_moe.stage5_suite import (
    EXEC_PYTHON_TASKS,
    SKILLS_8,
    evaluate_exec_python_output,
    merge_loras_dense_deltas,
)


def _make_mini_olmoe(seed: int = 31) -> olmoe.Model:
    mx.random.seed(seed)
    args = olmoe.ModelArgs(
        model_type="olmoe",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    m = olmoe.Model(args)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    return m


def test_stage5_zero_sgd_cartridge_linker_and_disjoint_4way_merge() -> None:
    model = _make_mini_olmoe(seed=31)
    rng = np.random.default_rng(31)
    cal = [mx.array(rng.integers(1, 127, size=(1, 20), dtype=np.int32)) for _ in range(4)]
    rep = carve_olmoe_pullback_cholesky(
        model, cal, prune_frac=[0.50, 0.50, 0.75, 0.75], method="g_pull_cholesky", delta_ridge=True, verbose=False
    )

    # Precompute anchor cache once and compile 4 independent cartridges into disjoint vacant slots of layers [2, 3]
    anc_stats, anc_cache = build_anchor_cache(model, [2, 3], cal)
    occupied = rep.keep_masks.copy()
    carts = []
    for k in range(4):
        lo, hi = 1 + k * 30, 30 + k * 30
        sk_seqs = [mx.array(rng.integers(lo, hi, size=(1, 18), dtype=np.int32)) for _ in range(3)]
        c = compile_vacant_expert_cartridge(
            model,
            occupied,
            sk_seqs,
            [6] * 3,
            cal,
            precomputed_anchor_cache=anc_cache,
            name=f"sk_{k}",
            layer_indices=[2, 3],
            experts_per_layer=3,
            slots_per_expert=4,
            steps=6,
            lr=5e-3,
            verbose=False,
        )
        assert c.layer_stats is not None
        carts.append(c)

    # Zero-SGD Cartridge Linker: Target-Value Ridge + beta-Gauge rescaling!
    # W_down stays 100% untouched; W_up is strictly gauge-scaled by 1/beta; W_gate is closed-form solved!
    anc_stats_direct = compute_anchor_layer_stats(model, [2, 3], cal)
    assert np.allclose(anc_stats[2][0], anc_stats_direct[2][0], atol=1e-5)
    linked = link_vacant_cartridges(carts, anc_stats, beta=3.0)
    assert len(linked) == 4
    for orig, lnk in zip(carts, linked):
        assert orig.prompt_stats is not None
        for li in (2, 3):
            assert np.allclose(lnk.w_up[li], orig.w_up[li] / 3.0, atol=1e-6)
            assert np.array_equal(orig.w_down[li], lnk.w_down[li])
            assert lnk.w_gate[li].shape == orig.w_gate[li].shape
            assert not np.array_equal(orig.w_gate[li], lnk.w_gate[li])

    # Mount all 4 linked cartridges simultaneously and verify zero core-weight mutation!
    core_wd = [np.array(l.mlp.switch_mlp.down_proj.weight.astype(mx.float32)) for l in model.model.layers]
    for lnk in linked:
        materialize_vacant_cartridge(model, lnk, sign=1.0)
    for li, layer in enumerate(model.model.layers):
        wd_now = np.array(layer.mlp.switch_mlp.down_proj.weight.astype(mx.float32))
        for e in range(8):
            km = rep.keep_masks[li, e]
            assert np.array_equal(wd_now[e, :, km], core_wd[li][e, :, km])

    # Verify post-merge 4-bit MLX quantization runs cleanly on stock OlmoeModel with mounted cartridges!
    nn.quantize(model, group_size=32, bits=4)
    mx.eval(model.parameters())
    out = model(cal[0])
    mx.eval(out)
    assert out.shape == (1, 20, 128)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_stage5_ties_merging_and_exec_python_scorer() -> None:
    assert len(SKILLS_8) == 8
    assert len(EXEC_PYTHON_TASKS) == 8

    # TIES-Merging correctness: conflicting signs resolve by majority magnitude; bottom magnitudes trimmed
    d1 = {(0, "q_proj"): (np.eye(4, dtype=np.float32), np.full((4, 4), 2.0, dtype=np.float32))}
    d2 = {(0, "q_proj"): (np.eye(4, dtype=np.float32), np.full((4, 4), 2.0, dtype=np.float32))}
    d3 = {(0, "q_proj"): (np.eye(4, dtype=np.float32), np.full((4, 4), -1.0, dtype=np.float32))}
    loras = [
        BackboneLoRACartridge(f"l{i}", [0], 4, 4.0, d, 32, 0.1)
        for i, d in enumerate((d1, d2, d3))
    ]
    m_sum = merge_loras_dense_deltas(loras, mode="sum")[(0, "q_proj")]
    m_sqrt = merge_loras_dense_deltas(loras, mode="scaled_sqrt")[(0, "q_proj")]
    m_ties = merge_loras_dense_deltas(loras, mode="ties", ties_density=1.0)[(0, "q_proj")]
    assert np.allclose(m_sum, 3.0)
    assert np.allclose(m_sqrt, 3.0 / np.sqrt(3.0))
    # Majority sign is +1 (+2 + +2 - 1 = +3 > 0); disjoint mean over agreeing (+2, +2) == +2.0!
    assert np.allclose(m_ties, 2.0)

    # Executable Python scorer sanity
    good = "```python\ndef fact(n: int) -> int:\n    return 1 if n <= 1 else n * fact(n - 1)\n```"
    bad = "```python\ndef fact(n: int) -> int:\n    return 0\n```"
    assert evaluate_exec_python_output(good, EXEC_PYTHON_TASKS[1][2]) is True
    assert evaluate_exec_python_output(bad, EXEC_PYTHON_TASKS[1][2]) is False
