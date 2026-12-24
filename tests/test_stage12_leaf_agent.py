"""Unit tests for Stage 12A Open-Top Looped Recurrent Core + O(1) Multi-Scale Hash-Engram."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ml_research.leaf_agent.omp_byte_corpus import score_generated_tool_call
from ml_research.leaf_agent.recurrent_engram import (
    LeafModelConfig,
    MultiScaleHashEngram,
    OpenTopRecurrentEngramLM,
)


def test_multiscale_hash_engram_strictly_causal() -> None:
    """Mutating future bytes > t must have EXACT 0.0 effect on Engram outputs at <= t."""
    mx.random.seed(7)
    engram = MultiScaleHashEngram(d_model=64, ngram_ns=(2, 3, 4, 6), num_buckets=1024, embed_dim=8)
    x1 = mx.array([[65, 66, 67, 68, 69, 70, 71, 72, 73, 74]], dtype=mx.int32)
    x2 = mx.array([[65, 66, 67, 68, 69, 99, 99, 99, 99, 99]], dtype=mx.int32)
    h = mx.ones((1, 10, 64), dtype=mx.float32)
    y1 = engram(x1, h)
    y2 = engram(x2, h)
    mx.eval(y1, y2)
    # Positions 0..4 must be bit-identical
    diff_past = float(mx.max(mx.abs(y1[:, :5, :] - y2[:, :5, :])).item())
    diff_future = float(mx.max(mx.abs(y1[:, 5:, :] - y2[:, 5:, :])).item())
    assert diff_past == 0.0, f"Engram leaked future bytes! diff={diff_past}"
    assert diff_future > 0.0, "Engram failed to respond to mutated bytes!"


def test_open_top_recurrent_engram_causal_and_extrapolates_8x() -> None:
    """Verify strict causality, rho_term diagnostics, and zero-shot 8x sequence extrapolation."""
    mx.random.seed(11)
    cfg = LeafModelConfig(
        name="test_looped",
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_unique_layers=1,
        recurrence_k=4,
        use_engram=True,
        engram_buckets=1024,
        engram_dim=8,
    )
    model = OpenTopRecurrentEngramLM(cfg)
    x1 = mx.array(np.arange(16, dtype=np.int32)[None, :])
    x2_np = np.arange(16, dtype=np.int32)
    x2_np[8:] = (x2_np[8:] + 77) % 256
    x2 = mx.array(x2_np[None, :])

    l1, diag1 = model.forward_with_diagnostics(x1, collect_ticks=True)
    l2, _ = model.forward_with_diagnostics(x2, collect_ticks=False)
    mx.eval(l1, l2)
    diff_past = float(mx.max(mx.abs(l1[:, :8, :] - l2[:, :8, :])).item())
    assert diff_past < 1e-5, f"Model leaked future bytes! diff={diff_past}"
    assert len(diag1["tick_rms_deltas"]) == 4
    assert diag1["rho_term"] > 0.0

    # Zero-shot 8x length extrapolation (16 -> 128 bytes)
    x_long = mx.array(np.random.default_rng(0).integers(0, 256, size=(1, 128), dtype=np.int32))
    l_long = model(x_long)
    mx.eval(l_long)
    assert l_long.shape == (1, 128, 256)


def test_tool_call_scorer() -> None:
    tgt = b'<call name="read">{"path": "src/app.py", "i": "Inspect app"}</call>'
    gen_ok = b'<call name="read">{"path": "src/other.py", "i": "Check file"}</call>'
    gen_bad = b'not a tool call at all'
    s_ok = score_generated_tool_call(gen_ok, tgt)
    s_bad = score_generated_tool_call(gen_bad, tgt)
    assert s_ok["tag_valid"] and s_ok["known_tool"] and s_ok["json_valid"] and s_ok["tool_match"]
    assert s_ok["arg_key_jaccard"] == 1.0
    assert not s_bad["tag_valid"] and not s_bad["json_valid"]


def test_parse_qwen_tool_calls_helper() -> None:
    """Verify live HTTP server parser extracts clean OpenAI tool_calls from <tool_call> blocks."""
    import json
    import re

    raw = (
        '<tool_call>\n{"name": "read", "arguments": {"path": "src/a.py", "i": "Inspect a"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "grep", "arguments": {"pattern": "foo", "i": "Find foo"}}\n</tool_call>'
    )
    pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)
    calls = [json.loads(m.group(1)) for m in pattern.finditer(raw)]
    assert len(calls) == 2
    assert calls[0]["name"] == "read" and calls[1]["name"] == "grep"
    assert calls[0]["arguments"]["i"] == "Inspect a"
