"""Unit tests for Stage 14: Unified LeafCoreV2 (Looped ALiBi + Dyadic-WY Glial + Anti-Echo Copy) & OOD-Leaf-16."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from ml_research.leaf_agent.leaf_core_v2 import (
    LeafCoreV2,
    LeafCoreV2Config,
    apply_fake_quant_for_audit,
    load_leaf_v2_checkpoint,
    save_leaf_v2_checkpoint,
)
from ml_research.leaf_agent.omp_byte_corpus import OOD_LEAF_16_PROBES, score_ood_leaf_probe


def test_leaf_core_v2_strict_causality_and_extrapolation() -> None:
    """LeafCoreV2 (ALiBi + Dyadic-WY Glial + Engram + Anti-Echo Copy) must be strictly causal."""
    mx.random.seed(21)
    cfg = LeafCoreV2Config(
        name="test_leaf_v2",
        d_model=64,
        n_heads=4,
        d_ff=160,
        n_unique_layers=1,
        recurrence_k=4,
        use_glial=True,
        glial_heads=4,
        glial_dk=8,
        glial_dv=12,
        glial_chunk=16,
        use_engram=True,
        engram_buckets=256,
        engram_dim=8,
        use_copy_radar=True,
        copy_window=64,
        copy_min_lag=16,
        use_pointer_head=True,
        pointer_heads=2,
        pointer_dh=16,
        pointer_min_lag=8,
    )
    model = LeafCoreV2(cfg)
    base = np.array(
        list(b'Read `billing_service/tax_calc.py` now -> <call name="read">{"path": "billing_service/tax_calc.py"}</call>'),
        dtype=np.int32,
    )
    x1 = mx.array(base[None, :])
    x2_np = base.copy()
    cut = 48
    x2_np[cut:] = (x2_np[cut:] + 31) % 256
    x2 = mx.array(x2_np[None, :])

    l1, d1 = model.forward_with_diagnostics(x1, collect_ticks=True)
    l2, _ = model.forward_with_diagnostics(x2, collect_ticks=False)
    mx.eval(l1, l2)

    diff_before = float(mx.max(mx.abs(l1[:, :cut, :] - l2[:, :cut, :])).item())
    diff_after = float(mx.max(mx.abs(l1[:, cut:, :] - l2[:, cut:, :])).item())
    assert diff_before < 1e-5, f"Causality leak in LeafCoreV2: {diff_before}"
    assert diff_after > 1e-3

    # Depth extrapolation K=4 -> K=8
    l8, d8 = model.forward_with_diagnostics(x1, recurrence_k=8, collect_ticks=True)
    mx.eval(l8)
    assert len(d8["tick_rms_deltas"]) == 8
    assert np.isfinite(np.asarray(l8)).all()


def test_leaf_core_v2_int8_checkpoint_roundtrip_and_quant(tmp_path: Path) -> None:
    """INT8 checkpoint save/reload & fake-quant audit must preserve finite, close logits."""
    mx.random.seed(23)
    cfg = LeafCoreV2Config(
        name="test_ckpt",
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_unique_layers=1,
        recurrence_k=3,
        use_glial=True,
        glial_heads=4,
        glial_dk=8,
        glial_dv=8,
        glial_chunk=16,
        engram_buckets=256,
        engram_dim=8,
        copy_window=32,
        copy_min_lag=16,
    )
    model = LeafCoreV2(cfg)
    x = mx.random.randint(0, 256, (1, 32), dtype=mx.int32)
    l_fp = model(x)
    mx.eval(l_fp)

    info = save_leaf_v2_checkpoint(model, tmp_path / "ckpt_int8", quantize_int8=True)
    assert info["weights_mib"] > 0.0
    reloaded = load_leaf_v2_checkpoint(tmp_path / "ckpt_int8")
    l_q8 = reloaded(x)
    mx.eval(l_q8)
    max_diff = float(mx.max(mx.abs(l_fp - l_q8)).item())
    assert max_diff < 0.25, f"INT8 reload drift unexpectedly high: {max_diff}"

    # Verify INT4 audit & clean restore
    from mlx.utils import tree_unflatten

    backup = apply_fake_quant_for_audit(model, neural_bits=4, engram_bits=8)
    l_q4 = model(x)
    mx.eval(l_q4)
    assert np.isfinite(np.asarray(l_q4)).all()
    model.update(tree_unflatten(backup))
    l_rest = model(x)
    mx.eval(l_rest)
    assert float(mx.max(mx.abs(l_fp - l_rest)).item()) < 1e-6


def test_ood_leaf_16_scorer() -> None:
    assert len(OOD_LEAF_16_PROBES) == 16
    p0 = OOD_LEAF_16_PROBES[0]
    good = score_ood_leaf_probe(b'<call name="read">{"path": "billing_service/tax_calc.py"}</call>', p0)
    assert good["pass_full"] is True
    bad_path = score_ood_leaf_probe(b'<call name="read">{"path": "wrong/file.py"}</call>', p0)
    assert bad_path["json_valid"] is True and bad_path["grounded"] is False and bad_path["pass_full"] is False


def test_omp_gym_lockstep_and_zero_leak_episode_factory() -> None:
    """Verify lockstep omp-gym executes real oh-my-pi EditTool + Python AST + tests & factory has 0% eval overlap."""
    import json
    from ml_research.omp_gym import OmpGymClient, build_omp_gym_task_bank
    from ml_research.omp_gym.episode_factory import generate_lsp_grounded_byte_corpus

    stream, mask, stats = generate_lsp_grounded_byte_corpus(n_episodes=120, seed=7)
    assert stats["n_episodes"] >= 100
    assert len(stream) == len(mask)
    raw_txt = stream.tobytes().decode("utf-8", errors="ignore")
    # Zero eval leakage check!
    _, eval_tasks = build_omp_gym_task_bank()
    for t in eval_tasks:
        assert t.target_file not in raw_txt, f"Eval leak detected: {t.target_file}"
    for p in OOD_LEAF_16_PROBES:
        for tok in p["must_ground"]:
            if len(tok) > 5:
                assert tok not in raw_txt, f"OOD-Leaf-16 leak detected: {tok}"

    # Live lockstep omp-gym execution check (1 Python edit + 1 bad edit!)
    t_eval = eval_tasks[0]
    with OmpGymClient(enable_lsp=False) as gym:
        rst = gym.reset(t_eval)
        assert rst["diag_errors"] == 1
        good_gen = f'<call name="{t_eval.gold_tool}">{json.dumps(t_eval.gold_args)}</call>'.encode()
        r_good = gym.eval_generation(t_eval, good_gen)
        assert r_good["reward"] == 1.0 and r_good["test_passed"] is True and r_good["diag_after"] == 0
        bad_gen = b'<call name="edit">{"path": "billing/vat.py", "old_string": "NOPE", "new_string": "NOPE"}</call>'
        r_bad = gym.eval_generation(t_eval, bad_gen)
        assert r_bad["reward"] < 0.5 and r_bad["test_passed"] is False
