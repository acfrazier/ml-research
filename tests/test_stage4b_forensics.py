"""Self-contained unit tests for Stage 4B real-metal FP4 forensics & QR-SVD LoRA X-ray/sanitizer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from gguf import quants
from safetensors.torch import save_file

from ml_research.forensics.fp4_frontier import (
    _E2M1_LUT,
    unpack_mxfp4_nibbles,
    unpack_nvfp4_superblocks,
)
from ml_research.forensics.lora_xray import exact_lora_svd, sanitize_peft_lora, xray_peft_lora


def test_mxfp4_nibble_unpack_preserves_signed_zeros_and_dead_columns() -> None:
    """Verifies packed uint8 E2M1 nibble decoding distinguishes +0.0 (0x0) vs -0.0 (0x8) bit-exactly."""
    # Construct [4, 8] nibble matrix where col 2 is all +0.0 (0x0) and col 5 is 50/50 +0.0/-0.0
    nibs = np.array(
        [
            [1, 2, 0, 3, 4, 0, 5, 6],
            [9, 10, 0, 11, 12, 8, 13, 14],
            [2, 1, 0, 7, 1, 0, 2, 1],
            [15, 3, 0, 1, 2, 8, 3, 4],
        ],
        dtype=np.uint8,
    )
    packed = nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))
    unpacked = unpack_mxfp4_nibbles(packed)
    assert np.array_equal(unpacked, nibs)

    dead_cols = np.all((unpacked & np.uint8(0x07)) == 0, axis=0)
    assert dead_cols.tolist() == [False, False, True, False, False, True, False, False]
    assert float((unpacked[:, 5] == 0).mean()) == 0.5
    assert float((unpacked[:, 5] == 8).mean()) == 0.5


def test_nvfp4_superblock_unpack_matches_gguf_dequantize_bit_closely() -> None:
    """Verifies our fast NVFP4 superblock unpacker matches gguf.quants.NVFP4.dequantize_blocks."""
    rng = np.random.default_rng(123)
    # 2 experts, out_dim=4, in_dim=128 (2 superblocks per row -> 2*4*2 = 16 superblocks of 36 bytes)
    raw = rng.integers(0, 256, size=(2, 4, 2, 36), dtype=np.uint8)
    # Force valid finite UE4M3 scale bytes (avoid 0x7F NaN edge)
    raw[..., :4] = rng.integers(1, 0x7E, size=(2, 4, 2, 4), dtype=np.uint8)

    nibs, scales = unpack_nvfp4_superblocks(raw.reshape(-1), n_experts=2, out_dim=4, in_dim=128)
    ours = (_E2M1_LUT[nibs].reshape(2, 4, 8, 16) * scales[:, :, :, None]).reshape(2, 4, 128)
    ref = quants.NVFP4.dequantize_blocks(raw.reshape(-1, 36)).reshape(2, 4, 128)
    assert np.allclose(ours, ref, atol=1e-6, rtol=1e-5)


def test_exact_lora_svd_matches_dense_svd_and_sanitizer_drops_sacred_backbone(tmp_path: Path) -> None:
    """Verifies QR-SVD matches full dense SVD to 1e-6 and sanitizer surgically strips DeltaNet."""
    torch.manual_seed(7)
    r, d_in, d_out, alpha = 8, 96, 128, 16.0
    scale = alpha / r

    # 1. Exact QR-SVD parity check against dense B @ A
    A = torch.randn(r, d_in, dtype=torch.float32) * 0.1
    B = torch.randn(d_out, r, dtype=torch.float32) * 0.1
    u_eff, svs, vh_eff = exact_lora_svd(A, B, scale)
    dense = scale * (B.to(torch.float64) @ A.to(torch.float64))
    ref_svs = torch.linalg.svdvals(dense)
    assert torch.allclose(svs, ref_svs[:r], atol=1e-6, rtol=1e-5)
    assert float(ref_svs[r:].abs().max().item()) < 1e-12
    recon = (u_eff * svs.unsqueeze(0)) @ vh_eff
    assert torch.allclose(recon, dense, atol=1e-6, rtol=1e-5)

    # 2. Build a realistic synthetic PEFT adapter with sacred DeltaNet + self_attn + shared_expert
    src_dir = tmp_path / "src_adapter"
    dst_dir = tmp_path / "dst_adapter"
    src_dir.mkdir()
    (src_dir / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "base_model_name_or_path": "synthetic-qwen4"})
    )
    # Give self_attn a clean rank-2 signal + tiny tail noise so rank-4 SVD preserves >99% energy!
    u2 = torch.randn(d_out, 2)
    v2 = torch.randn(2, d_in)
    B_attn = torch.cat([u2, torch.randn(d_out, r - 2) * 0.01], dim=1)
    A_attn = torch.cat([v2, torch.randn(r - 2, d_in) * 0.01], dim=0)

    tensors = {
        "base_model.model.layers.12.linear_attn.out_proj.lora_A.weight": A.clone(),
        "base_model.model.layers.12.linear_attn.out_proj.lora_B.weight": B.clone(),
        "base_model.model.layers.12.linear_attn.in_proj_z.lora_A.weight": A.clone(),
        "base_model.model.layers.12.linear_attn.in_proj_z.lora_B.weight": B.clone(),
        "base_model.model.layers.12.self_attn.q_proj.lora_A.weight": A_attn,
        "base_model.model.layers.12.self_attn.q_proj.lora_B.weight": B_attn,
        "base_model.model.layers.12.mlp.shared_expert.down_proj.lora_A.weight": A.clone(),
        "base_model.model.layers.12.mlp.shared_expert.down_proj.lora_B.weight": B.clone(),
    }
    save_file(tensors, str(src_dir / "adapter_model.safetensors"))

    rep = xray_peft_lora(src_dir)
    assert rep.n_pairs == 4
    assert rep.sacred_backbone_energy_frac == 1.0
    assert rep.routed_expert_energy_frac == 0.0

    san = sanitize_peft_lora(
        src_dir,
        dst_dir,
        drop_families={"sacred_deltanet_out", "sacred_deltanet_z"},
        target_rank=4,
    )
    assert san["dropped_pairs"] == 2
    assert san["kept_pairs"] == 2
    assert san["new_r"] == 4
    assert san["param_reduction_ratio"] == 4.0  # half pairs x half rank = 4x smaller!

    rep_after = xray_peft_lora(dst_dir)
    assert rep_after.n_pairs == 2
    assert "sacred_deltanet_out" not in rep_after.family_energy_frac
    assert "sacred_deltanet_z" not in rep_after.family_energy_frac
