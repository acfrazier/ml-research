"""Unit tests for Stage 4B-2 exact scale-preserving GGUF LoRA surgery."""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np

from ml_research.forensics.gguf_lora_surgery import GGUFSurgerySpec, surgical_edit_gguf_lora
from ml_research.forensics.qwen4_ab_eval import (
    build_copy_memory_tasks,
    build_voice_kl_prompts,
    detect_repetition_loop,
    kl_and_tv_from_top_logprobs,
    score_omp_turn,
    score_verbatim_patch,
    score_voice_response,
)


def _write_synthetic_qwen4_lora(path: Path) -> dict[str, np.ndarray]:
    """Create a mini synthetic qwen4exp GGUF LoRA with fused attn_qkv_gate (r=8) + ssm_out + ffn_down_shexp."""
    rng = np.random.default_rng(123)
    alpha = 16.0
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_string("general.name", "synthetic_qwen4")
    w.add_float32("adapter.lora.alpha", alpha)
    w.add_uint32("general.quantization_version", 2)

    # Fused attn_qkv_gate: qkv rows [0:64] (r=4), gate rows [64:96] (r=4) -> fused r=8
    # Note: llama.cpp uses scale = alpha / r_tensor, so effective delta is (16/8) * B @ A = 2 * B @ A
    A_qkv = rng.standard_normal((4, 32)).astype(np.float16) * 0.2
    B_qkv = rng.standard_normal((64, 4)).astype(np.float16) * 0.2
    A_gate = rng.standard_normal((4, 32)).astype(np.float16) * 0.2
    B_gate = rng.standard_normal((32, 4)).astype(np.float16) * 0.2

    A_fused = np.concatenate([A_qkv, A_gate], axis=0)  # (8, 32)
    B_fused = np.zeros((96, 8), dtype=np.float16)
    B_fused[:64, :4] = B_qkv
    B_fused[64:, 4:] = B_gate

    A_ssm = rng.standard_normal((4, 32)).astype(np.float16) * 0.2
    B_ssm = rng.standard_normal((32, 4)).astype(np.float16) * 0.2

    A_ffn = rng.standard_normal((4, 32)).astype(np.float16) * 0.2
    B_ffn = rng.standard_normal((32, 4)).astype(np.float16) * 0.2

    for blk in (0, 20):
        w.add_tensor(f"blk.{blk}.attn_qkv_gate.weight.lora_a", A_fused)
        w.add_tensor(f"blk.{blk}.attn_qkv_gate.weight.lora_b", B_fused)
        w.add_tensor(f"blk.{blk}.ssm_out.weight.lora_a", A_ssm)
        w.add_tensor(f"blk.{blk}.ssm_out.weight.lora_b", B_ssm)
        w.add_tensor(f"blk.{blk}.ffn_down_shexp.weight.lora_a", A_ffn)
        w.add_tensor(f"blk.{blk}.ffn_down_shexp.weight.lora_b", B_ffn)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Exact effective deltas under llama.cpp scale = alpha / r_tensor
    return {
        "qkv_eff": (alpha / 8.0) * (B_qkv.astype(np.float64) @ A_qkv.astype(np.float64)),
        "gate_eff": (alpha / 8.0) * (B_gate.astype(np.float64) @ A_gate.astype(np.float64)),
        "ssm_eff": (alpha / 4.0) * (B_ssm.astype(np.float64) @ A_ssm.astype(np.float64)),
        "ffn_eff": (alpha / 4.0) * (B_ffn.astype(np.float64) @ A_ffn.astype(np.float64)),
    }


def _read_effective_deltas(path: Path) -> dict[str, np.ndarray]:
    r = gguf.GGUFReader(str(path))
    alpha = float(r.fields["adapter.lora.alpha"].contents())
    pairs: dict[str, dict[str, np.ndarray]] = {}
    for t in r.tensors:
        if t.name.endswith(".lora_a"):
            pairs.setdefault(t.name[:-7], {})["a"] = np.array(t.data, dtype=np.float64)
        elif t.name.endswith(".lora_b"):
            pairs.setdefault(t.name[:-7], {})["b"] = np.array(t.data, dtype=np.float64)
    out = {}
    for k, p in pairs.items():
        r_t = float(p["b"].shape[1])
        out[k] = (alpha / r_t) * (p["b"] @ p["a"])
    return out


def test_gguf_surgery_exact_scale_and_double_dissociation(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    ref = _write_synthetic_qwen4_lora(src)

    # 1. No-DeltaNet at full rank: drops ssm_out + zeroes gate rows, halves attn_qkv_gate rank 8 -> 4
    dst_no_dn = tmp_path / "no_dn.gguf"
    rep1 = surgical_edit_gguf_lora(
        src,
        dst_no_dn,
        GGUFSurgerySpec(
            name="no_dn",
            description="drop ssm_out + gate",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            qkv_split_row=64,
            target_rank=4,
            out_alpha=12.0,  # arbitrary alpha to prove exact scale invariance!
        ),
    )
    assert rep1["n_pairs_out"] == 4
    assert rep1["per_subtype_ranks"]["attn_qkv_gate"] == 4
    assert rep1["max_f16_rel_err"] < 5e-3

    eff1 = _read_effective_deltas(dst_no_dn)
    assert "blk.0.ssm_out.weight" not in eff1
    assert np.allclose(eff1["blk.0.attn_qkv_gate.weight"][:64], ref["qkv_eff"], atol=3e-3)
    assert np.max(np.abs(eff1["blk.0.attn_qkv_gate.weight"][64:])) < 1e-6
    assert np.allclose(eff1["blk.0.ffn_down_shexp.weight"], ref["ffn_eff"], atol=3e-3)

    # 2. Inverse DeltaNet-only control: keeps ONLY ssm_out + gate slice of attn_qkv_gate
    dst_dn = tmp_path / "dn_only.gguf"
    rep2 = surgical_edit_gguf_lora(
        src,
        dst_dn,
        GGUFSurgerySpec(
            name="dn_only",
            description="only ssm_out + gate",
            keep_subtypes=frozenset({"ssm_out", "attn_qkv_gate"}),
            qkv_gate_mode="keep_gate_only",
            qkv_split_row=64,
            target_rank=4,
            out_alpha=4.0,
        ),
    )
    assert rep2["n_pairs_out"] == 4
    eff2 = _read_effective_deltas(dst_dn)
    assert "blk.0.ffn_down_shexp.weight" not in eff2
    assert np.max(np.abs(eff2["blk.0.attn_qkv_gate.weight"][:64])) < 1e-6
    assert np.allclose(eff2["blk.0.attn_qkv_gate.weight"][64:], ref["gate_eff"], atol=3e-3)
    assert np.allclose(eff2["blk.0.ssm_out.weight"], ref["ssm_eff"], atol=3e-3)

    # 3. Exact partition of energy: no_dn + dn_only == 1.000 of raw energy!
    assert abs((rep1["kept_energy_frac_of_raw"] + rep2["kept_energy_frac_of_raw"]) - 1.0) < 1e-6

    # 4. Layer filter + rank-2 SVD compression
    dst_late = tmp_path / "late_r2.gguf"
    rep3 = surgical_edit_gguf_lora(
        src,
        dst_late,
        GGUFSurgerySpec(
            name="late_r2",
            description="late only r=2",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            qkv_split_row=64,
            layer_min=20,
            target_rank=2,
            out_alpha=2.0,
        ),
    )
    assert rep3["n_pairs_out"] == 2
    eff3 = _read_effective_deltas(dst_late)
    assert all(k.startswith("blk.20.") for k in eff3)
    # Verify SVD optimality against exact rank-2 numpy SVD
    u, s, vh = np.linalg.svd(ref["ffn_eff"], full_matrices=False)
    ref_r2 = (u[:, :2] * s[:2]) @ vh[:2, :]
    assert np.allclose(eff3["blk.20.ffn_down_shexp.weight"], ref_r2, atol=3e-3)


def test_ab_eval_scorers() -> None:
    # 1. KL & TV divergence
    base = [(10, -0.2), (20, -1.8), (30, -3.5)]
    kl0, tv0, hit0 = kl_and_tv_from_top_logprobs(base, base)
    assert kl0 < 1e-9 and tv0 < 1e-9 and hit0 is True

    shifted = [(20, -0.3), (10, -1.7), (40, -3.0)]
    kl1, tv1, hit1 = kl_and_tv_from_top_logprobs(base, shifted)
    assert kl1 > 0.3 and tv1 > 0.3 and hit1 is False

    # 2. Repetition loop detector
    clean = "This is a clear explanation of 68040 instruction cache flushing via CPUSHA."
    assert not detect_repetition_loop(clean)
    loopy = ("flush the cache before jumping to translated code now " * 12).strip()
    assert detect_repetition_loop(loopy)

    # 3. Verbatim patch scorer
    tasks = build_copy_memory_tasks()
    assert len(tasks) == 8
    patch_task = [t for t in tasks if t.kind == "verbatim_patch"][0]
    fixed_lines = list(patch_task.original_lines)
    fixed_lines[patch_task.bug_line_idx] = patch_task.expected_fixed_line
    good = "```c\n" + "\n".join(fixed_lines) + "\n```"
    sc_good = score_verbatim_patch(good, list(patch_task.original_lines), patch_task.bug_line_idx, patch_task.expected_fixed_line)
    assert sc_good["exact_full_match"] and sc_good["has_fixed_line"] and sc_good["bug_removed"]

    bad = "```c\n" + "\n".join(patch_task.original_lines) + "\n```"
    sc_bad = score_verbatim_patch(bad, list(patch_task.original_lines), patch_task.bug_line_idx, patch_task.expected_fixed_line)
    assert not sc_bad["has_fixed_line"] and not sc_bad["bug_removed"]

    # 4. OMP tool-call scorer
    msg_good = {
        "content": "",
        "reasoning_content": "Let's read both files in parallel.",
        "tool_calls": [
            {"function": {"name": "read", "arguments": '{"path": "a.py", "i": "Reading a.py"}'}},
            {"function": {"name": "grep", "arguments": '{"pattern": "foo", "i": "Searching foo"}'}},
        ],
    }
    sc_omp = score_omp_turn(msg_good, {"read", "grep", "bash"}, ["read", "grep"])
    assert sc_omp["syntax_clean"] and sc_omp["tool_jaccard"] == 1.0 and sc_omp["i_field_hits"] == 2 and sc_omp["arm_is_parallel"]

    # 5. Voice leakage & prompts
    assert len(build_voice_kl_prompts()) == 32
    v_clean = score_voice_response("Use CPUSHA BC to flush both caches.", "Use CPUSHA BC to flush both caches.")
    assert v_clean["seq_similarity_to_base"] == 1.0 and not v_clean["omp_leak"]
    v_leak = score_voice_response("Use CPUSHA BC.", "<tool_call>read history://current/full")
    assert v_leak["omp_leak"]

