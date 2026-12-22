"""Streaming real-metal FP4/UE8M0/NVFP4 weight forensics for frontier MoE checkpoints.

Supports:
  1. Native MXFP4 safetensors checkpoints (`I8`/`U8` packed 2×E2M1 nibbles + `F8_E8M0` 1×32
     scales along contiguous `in_features`, e.g. DeepSeek-V4.1-Flash-1214, Mistral 5 Nano 95B).
  2. Native GGUF `NVFP4` (`GGMLQuantizationType.NVFP4`: 64-element super-blocks of 4×16 E2M1
     sub-blocks with UE4M3 scales, e.g. Thinking Machines Inkling-2-Mini-UD-Q4_K_M.gguf).

Measures exact-zero `w2` columns vs `w1` rows, IEEE `+0.0` (`0x0`) vs `-0.0` (`0x8`) sign-bit
splits, dequantized column L2 norm ratios (`p01/med`, `p05/med`, dormant tail), and E8M0/UE4M3
shared-block scale statistics without ever loading a multi-hundred-GB model into RAM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader, quants
from safetensors import safe_open


# Exact FP4 E2M1 lookup table indexed by raw 4-bit nibble 0..15 (0x0=+0.0, 0x8=-0.0)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def unpack_mxfp4_nibbles(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack packed uint8 `[..., K // 2]` E2M1 nibbles into `[..., K]` uint8 nibble codes `0..15`."""
    lo = packed_u8 & np.uint8(0x0F)
    hi = (packed_u8 >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty((*packed_u8.shape[:-1], packed_u8.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def unpack_nvfp4_superblocks(raw_u8: np.ndarray, n_experts: int, out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack GGUF NVFP4 raw bytes into `(nibs[E, out, in], scale_f32[E, out, in // 16])`.

    Matches `gguf.quants.NVFP4.dequantize_blocks` bit-for-bit:
      each 36-byte superblock stores 4 UE4M3 micro-scales (1 per 16 elements) + 32 packed bytes
      (4 sub-blocks × 8 bytes -> `concat([lo_8, hi_8])` = 16 nibbles per sub-block).
    """
    assert in_dim % 64 == 0, f"NVFP4 requires in_dim divisible by 64, got {in_dim}"
    n_super = in_dim // 64
    b = raw_u8.reshape(n_experts, out_dim, n_super, 36)
    d_bytes = b[..., :4]  # [E, out, n_super, 4]
    qs = b[..., 4:].reshape(n_experts, out_dim, n_super, 4, 8)
    lo = qs & np.uint8(0x0F)
    hi = (qs >> np.uint8(4)) & np.uint8(0x0F)
    nibs = np.concatenate([lo, hi], axis=-1).reshape(n_experts, out_dim, in_dim)
    # Match gguf NVFP4 ue4m3 scale decoding (includes 0.5 factor; *2.0 restores E2M1 [0..6] grid)
    scales = (quants.NVFP4.ue4m3_to_fp32(d_bytes) * 2.0).reshape(n_experts, out_dim, in_dim // 16)
    return nibs, scales


@dataclass(frozen=True)
class FP4LayerAudit:
    layer_idx: int
    region: str                   # e.g. "mxfp4_layer", "unlooped_entry", "looped_3x_core", "unlooped_exit"
    quant_type: str
    experts_audited: int
    d_model: int
    d_ff_expert: int
    total_neurons: int
    dead_w2_exact_zero: int
    dead_w1_exact_zero: int
    dead_w2_frac: float
    pos_zero_frac: float
    neg_zero_frac: float
    w2_nz_frac_min: float
    w2_nz_frac_median: float
    w2_col_norm_p01_over_med: float
    w2_col_norm_p05_over_med: float
    w2_col_norm_p95_over_med: float
    w2_dormant_lt10pct_med: int   # Columns whose L2 norm < 0.10 * layer median (dormant tail!)
    scale_median: float


def _e8m0_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    """Convert raw UE8M0 uint8 exponent bytes to float32 `2^(u8 - 127)` (0xFF -> 0.0)."""
    exp = u8.astype(np.int32) - 127
    return np.where(u8 == 255, 0.0, np.ldexp(np.ones_like(exp, dtype=np.float32), exp))


def audit_mxfp4_safetensors_layers(
    model_dir: str | Path,
    *,
    layer_indices: list[int],
    max_experts_per_layer: int = 32,
) -> list[FP4LayerAudit]:
    """Stream-audit MXFP4 `w2` vs `w1` tensors across selected layers of a sharded safetensors MoE."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]

    results: list[FP4LayerAudit] = []
    # Keep tiny shard handle cache so NAS streaming opens each needed shard once
    open_shards: dict[str, object] = {}

    def _get_tensor_u8(key: str) -> np.ndarray:
        shard_name = weight_map[key]
        if shard_name not in open_shards:
            # Limit open file handles to keep memory flat
            if len(open_shards) >= 3:
                old_k = next(iter(open_shards))
                open_shards.pop(old_k)
            open_shards[shard_name] = safe_open(str(root / shard_name), framework="pt", device="cpu")
        f = open_shards[shard_name]
        return f.get_tensor(key).view(torch.uint8).numpy()

    for l_idx in layer_indices:
        # Discover expert indices present for this layer
        e_list = [
            e for e in range(max_experts_per_layer)
            if f"layers.{l_idx}.ffn.experts.{e}.w2.weight" in weight_map
        ]
        if not e_list:
            continue

        dead_w2 = 0
        dead_w1 = 0
        pos_z = 0
        neg_z = 0
        nz_fracs: list[np.ndarray] = []
        col_norms: list[np.ndarray] = []
        scale_meds: list[float] = []
        d_m = 0
        d_ff = 0

        for e in e_list:
            w2_u8 = _get_tensor_u8(f"layers.{l_idx}.ffn.experts.{e}.w2.weight")
            s2_u8 = _get_tensor_u8(f"layers.{l_idx}.ffn.experts.{e}.w2.scale")
            w1_u8 = _get_tensor_u8(f"layers.{l_idx}.ffn.experts.{e}.w1.weight")

            nibs2 = unpack_mxfp4_nibbles(w2_u8)          # [d_model, d_ff]
            d_m, d_ff = nibs2.shape
            s2_f32 = _e8m0_u8_to_f32(s2_u8)              # [d_model, d_ff // 32]
            scale_meds.append(float(np.median(s2_f32)))

            # Exact-zero w2 column check: mag bits == 0 OR block scale == 0
            s2_zero = np.repeat(s2_u8 == 255, 32, axis=1)
            z2 = ((nibs2 & np.uint8(0x07)) == 0) | s2_zero
            dc = np.all(z2, axis=0)                      # [d_ff]
            n_dc = int(dc.sum())
            dead_w2 += n_dc
            if n_dc > 0:
                dv = nibs2[:, dc]
                pos_z += int((dv == 0).sum())
                neg_z += int((dv == 8).sum())
            nz_fracs.append((~z2).mean(axis=0).astype(np.float32))

            # Fast dequantized column L2 norm via 32-element block grouping
            vals2 = _E2M1_LUT[nibs2].reshape(d_m, d_ff // 32, 32) * s2_f32[:, :, None]
            cn = np.sqrt((vals2 * vals2).sum(axis=0)).reshape(d_ff)
            col_norms.append(cn)

            # Exact-zero w1 row check
            nibs1 = unpack_mxfp4_nibbles(w1_u8)          # [d_ff, d_model]
            dr1 = np.all((nibs1 & np.uint8(0x07)) == 0, axis=1)
            dead_w1 += int(dr1.sum())

        all_nz = np.concatenate(nz_fracs)
        all_cn = np.concatenate(col_norms)
        med_cn = max(float(np.median(all_cn)), 1e-12)
        tot_n = len(e_list) * d_ff
        tot_z = pos_z + neg_z

        results.append(
            FP4LayerAudit(
                layer_idx=l_idx,
                region="mxfp4_layer",
                quant_type="MXFP4_E2M1_E8M0",
                experts_audited=len(e_list),
                d_model=d_m,
                d_ff_expert=d_ff,
                total_neurons=tot_n,
                dead_w2_exact_zero=dead_w2,
                dead_w1_exact_zero=dead_w1,
                dead_w2_frac=dead_w2 / max(1, tot_n),
                pos_zero_frac=(pos_z / tot_z) if tot_z > 0 else 0.0,
                neg_zero_frac=(neg_z / tot_z) if tot_z > 0 else 0.0,
                w2_nz_frac_min=float(all_nz.min()),
                w2_nz_frac_median=float(np.median(all_nz)),
                w2_col_norm_p01_over_med=float(np.quantile(all_cn, 0.01) / med_cn),
                w2_col_norm_p05_over_med=float(np.quantile(all_cn, 0.05) / med_cn),
                w2_col_norm_p95_over_med=float(np.quantile(all_cn, 0.95) / med_cn),
                w2_dormant_lt10pct_med=int((all_cn < 0.10 * med_cn).sum()),
                scale_median=float(np.median(scale_meds)),
            )
        )
    return results


def audit_nvfp4_gguf_model(
    gguf_path: str | Path,
    *,
    loop_core_start: int = 6,
    loop_core_end: int = 18,
    max_experts_for_norm: int = 128,
) -> list[FP4LayerAudit]:
    """Audit all unique layers of a GGUF MoE (e.g. Inkling-2-Mini NVFP4, 24L x 128E).

    Automatically labels `unlooped_entry` (L < core_start), `looped_3x_core` (core_start <= L < core_end),
    and `unlooped_exit` (L >= core_end), and handles mixed-quant exit layers (e.g. Q6_K/Q8_0) gracefully.
    """
    reader = GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in reader.tensors}

    # Discover all layer indices having `blk.{L}.ffn_down_exps.weight`
    layer_ids = sorted(
        int(name.split(".")[1])
        for name in tmap
        if name.startswith("blk.") and name.endswith(".ffn_down_exps.weight")
    )

    results: list[FP4LayerAudit] = []
    for l_idx in layer_ids:
        t_down = tmap[f"blk.{l_idx}.ffn_down_exps.weight"]
        t_up = tmap.get(f"blk.{l_idx}.ffn_gate_up_exps.weight")
        t_scale_down = tmap.get(f"blk.{l_idx}.ffn_down_exps.scale")

        in_dim, out_dim, n_exp = [int(x) for x in t_down.shape]  # [d_ff, d_model, E]
        region = (
            "unlooped_entry"
            if l_idx < loop_core_start
            else ("looped_3x_core" if l_idx < loop_core_end else "unlooped_exit")
        )
        qname = t_down.tensor_type.name
        e_use = min(n_exp, max_experts_for_norm)

        if t_down.tensor_type == GGMLQuantizationType.NVFP4:
            raw = np.asarray(t_down.data)
            nibs2, scales2 = unpack_nvfp4_superblocks(raw, n_exp, out_dim, in_dim)  # [E, out, in]
            nibs2 = nibs2[:e_use]
            scales2 = scales2[:e_use]
            exp_scale = (
                np.asarray(t_scale_down.data, dtype=np.float32)[:e_use, None, None]
                if t_scale_down is not None
                else np.ones((e_use, 1, 1), dtype=np.float32)
            )
            s_zero = np.repeat(scales2 == 0.0, 16, axis=2)
            z2 = ((nibs2 & np.uint8(0x07)) == 0) | s_zero
            dc = np.all(z2, axis=1)  # [e_use, in_dim]
            dead_w2 = int(dc.sum())
            pos_z = int((nibs2.transpose(0, 2, 1)[dc] == 0).sum()) if dead_w2 > 0 else 0
            neg_z = int((nibs2.transpose(0, 2, 1)[dc] == 8).sum()) if dead_w2 > 0 else 0
            all_nz = (~z2).mean(axis=1).reshape(-1).astype(np.float32)

            # Dequantized column L2 norm per expert (in chunks of 16 experts to keep peak RAM <200 MB)
            cn_chunks: list[np.ndarray] = []
            for lo in range(0, e_use, 16):
                hi = min(e_use, lo + 16)
                vals = (
                    _E2M1_LUT[nibs2[lo:hi]].reshape(hi - lo, out_dim, in_dim // 16, 16)
                    * scales2[lo:hi, :, :, None]
                ).reshape(hi - lo, out_dim, in_dim) * exp_scale[lo:hi]
                cn_chunks.append(np.sqrt((vals * vals).sum(axis=1)).reshape(-1))
            all_cn = np.concatenate(cn_chunks)
            scale_med = float(np.median(scales2 * exp_scale))

            # Check w1/w3 (`ffn_gate_up_exps`) exact-zero rows if also NVFP4
            dead_w1 = 0
            if t_up is not None and t_up.tensor_type == GGMLQuantizationType.NVFP4:
                in_u, out_u, n_eu = [int(x) for x in t_up.shape]
                nibs1, scales1 = unpack_nvfp4_superblocks(np.asarray(t_up.data), n_eu, out_u, in_u)
                z1 = ((nibs1[:e_use] & np.uint8(0x07)) == 0) | np.repeat(scales1[:e_use] == 0.0, 16, axis=2)
                dead_w1 = int(np.all(z1, axis=2).sum())
        else:
            # Fallback dequantization for mixed-quant exit layers (e.g. Q6_K / Q8_0 in UD-Q4_K_M)
            # Dequantize expert-by-expert via gguf.quants to keep peak RAM tiny
            raw_rows = np.asarray(t_down.data)  # [E, out_dim, row_bytes] or flattened
            row_bytes = raw_rows.size // (n_exp * out_dim)
            raw_3d = raw_rows.reshape(n_exp, out_dim, row_bytes)
            dead_w2 = 0
            pos_z = 0
            neg_z = 0
            nz_list = []
            cn_list = []
            for e in range(e_use):
                w_e = quants.dequantize(raw_3d[e], t_down.tensor_type)  # [out_dim, in_dim]
                z_e = w_e == 0.0
                dc_e = np.all(z_e, axis=0)
                dead_w2 += int(dc_e.sum())
                nz_list.append((~z_e).mean(axis=0).astype(np.float32))
                cn_list.append(np.sqrt((w_e * w_e).sum(axis=0)).astype(np.float32))
            all_nz = np.concatenate(nz_list)
            all_cn = np.concatenate(cn_list)
            dead_w1 = 0
            scale_med = 0.0

        med_cn = max(float(np.median(all_cn)), 1e-12)
        tot_n = e_use * in_dim
        tot_z = pos_z + neg_z
        results.append(
            FP4LayerAudit(
                layer_idx=l_idx,
                region=region,
                quant_type=qname,
                experts_audited=e_use,
                d_model=out_dim,
                d_ff_expert=in_dim,
                total_neurons=tot_n,
                dead_w2_exact_zero=dead_w2,
                dead_w1_exact_zero=dead_w1,
                dead_w2_frac=dead_w2 / max(1, tot_n),
                pos_zero_frac=(pos_z / tot_z) if tot_z > 0 else 0.0,
                neg_zero_frac=(neg_z / tot_z) if tot_z > 0 else 0.0,
                w2_nz_frac_min=float(all_nz.min()),
                w2_nz_frac_median=float(np.median(all_nz)),
                w2_col_norm_p01_over_med=float(np.quantile(all_cn, 0.01) / med_cn),
                w2_col_norm_p05_over_med=float(np.quantile(all_cn, 0.05) / med_cn),
                w2_col_norm_p95_over_med=float(np.quantile(all_cn, 0.95) / med_cn),
                w2_dormant_lt10pct_med=int((all_cn < 0.10 * med_cn).sum()),
                scale_median=scale_med,
            )
        )
    return results
