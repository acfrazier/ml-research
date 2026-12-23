"""Exact Scale-Preserving GGUF LoRA Surgical Editor for Real-Metal Frontier A/B Ablations.

Operates directly on `llama.cpp` GGUF LoRA adapters (including `qwen4exp` fused
`blk.{L}.attn_qkv_gate.weight` linear-attention projections where rows `[0:8192]` are
`in_proj_qkv` and rows `[8192:12288]` are Shonu's fragile copy-memory gate `in_proj_z`).

Mathematical invariant guaranteed for every exported tensor pair `(A_new, B_new)`:
  llama.cpp applies `scale = alpha / r_tensor`, where `r_tensor = b->ne[0]` (the tensor's
  actual rank!). Whenever surgery halves a fused tensor's rank (e.g., `32 -> 16` after excising
  `in_proj_z`) or QR-SVD compresses `16 -> 8 -> 4`, we explicitly re-factorize the exact
  effective delta:
      ΔW_eff = (alpha_orig / r_orig) * (B_masked @ A)  ≈  U[:, :k] diag(S[:k]) Vh[:k, :]
  using the exported per-tensor runtime scale `scale_out = alpha_out / k`:
      B_new = U[:, :k] * sqrt(S[:k] / scale_out),
      A_new = sqrt(S[:k] / scale_out)[:, None] * Vh[:k, :]
  so that `llama.cpp` applies the EXACT optimal rank-k update with ZERO scale distortion!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import gguf
import numpy as np
import torch

from ml_research.forensics.lora_xray import exact_lora_svd


_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)\.weight$")


@dataclass(frozen=True)
class GGUFSurgerySpec:
    name: str
    description: str
    drop_subtypes: frozenset[str] = field(default_factory=frozenset)
    keep_subtypes: frozenset[str] | None = None
    qkv_gate_mode: str = "keep_all"  # "keep_all" | "keep_qkv_only" | "keep_gate_only"
    qkv_split_row: int = 8192
    layer_min: int | None = None
    layer_max: int | None = None
    target_rank: int | None = None
    out_alpha: float | None = None


def _parse_base_tensor_name(base_name: str) -> tuple[int, str]:
    m = _BLK_RE.match(base_name)
    if m:
        return int(m.group(1)), m.group(2)
    return -1, base_name


def surgical_edit_gguf_lora(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    spec: GGUFSurgerySpec,
) -> dict:
    """Surgically filter & QR-SVD compress a GGUF LoRA into a NEW file (never mutates source)."""
    if spec.qkv_gate_mode not in ("keep_all", "keep_qkv_only", "keep_gate_only"):
        raise ValueError(f"Invalid qkv_gate_mode: {spec.qkv_gate_mode}")

    src_path = Path(src_gguf)
    dst_path = Path(dst_gguf)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    reader = gguf.GGUFReader(str(src_path))
    arch = str(reader.fields["general.architecture"].contents())
    alpha_orig = float(reader.fields["adapter.lora.alpha"].contents())
    base_name_meta = (
        str(reader.fields["general.name"].contents())
        if "general.name" in reader.fields
        else src_path.stem
    )

    pairs: dict[str, dict[str, np.ndarray]] = {}
    params_in = 0
    for t in reader.tensors:
        arr = np.array(t.data, dtype=np.float32)
        params_in += int(arr.size)
        if t.name.endswith(".lora_a"):
            bk = t.name[: -len(".lora_a")]
            pairs.setdefault(bk, {})["a"] = arr
        elif t.name.endswith(".lora_b"):
            bk = t.name[: -len(".lora_b")]
            pairs.setdefault(bk, {})["b"] = arr

    alpha_out = (
        float(spec.out_alpha)
        if spec.out_alpha is not None
        else (float(spec.target_rank) if spec.target_rank is not None else alpha_orig)
    )

    writer = gguf.GGUFWriter(str(dst_path), arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_string("general.name", f"{base_name_meta} [{spec.name}]")
    writer.add_float32("adapter.lora.alpha", alpha_out)
    writer.add_uint32("general.quantization_version", 2)

    total_energy_in = 0.0
    selected_energy_before_svd = 0.0
    kept_energy_out = 0.0
    params_out = 0
    n_pairs_out = 0
    max_f16_rel_err = 0.0
    per_subtype_counts: dict[str, int] = {}
    per_subtype_ranks: dict[str, int] = {}

    for bk in sorted(pairs):
        pair = pairs[bk]
        if "a" not in pair or "b" not in pair:
            continue
        A_np = pair["a"]  # numpy [r_orig, d_in]
        B_np = pair["b"]  # numpy [d_out, r_orig]
        r_orig = int(A_np.shape[0])
        assert int(B_np.shape[1]) == r_orig, f"Rank mismatch on {bk}: {A_np.shape} vs {B_np.shape}"
        scale_orig = alpha_orig / float(r_orig)

        A_t = torch.from_numpy(A_np)
        B_t = torch.from_numpy(B_np)

        # Measure full pre-surgery Frobenius energy of this pair
        _, svs_full, _ = exact_lora_svd(A_t, B_t, scale_orig)
        pair_energy = float((svs_full * svs_full).sum().item())
        total_energy_in += pair_energy

        layer_idx, subtype = _parse_base_tensor_name(bk)
        if spec.layer_min is not None and layer_idx < spec.layer_min:
            continue
        if spec.layer_max is not None and layer_idx > spec.layer_max:
            continue
        if spec.keep_subtypes is not None and subtype not in spec.keep_subtypes:
            continue
        if subtype in spec.drop_subtypes:
            continue

        B_work = B_t.clone()
        if subtype == "attn_qkv_gate" and spec.qkv_gate_mode != "keep_all":
            if B_work.shape[0] <= spec.qkv_split_row:
                raise ValueError(
                    f"{bk} has d_out={B_work.shape[0]} <= qkv_split_row={spec.qkv_split_row}"
                )
            if spec.qkv_gate_mode == "keep_qkv_only":
                B_work[spec.qkv_split_row :, :] = 0.0
            elif spec.qkv_gate_mode == "keep_gate_only":
                B_work[: spec.qkv_split_row, :] = 0.0

        u_eff, svs, vh_eff = exact_lora_svd(A_t, B_work, scale_orig)
        e_sq = svs * svs
        sel_e = float(e_sq.sum().item())
        if sel_e <= 1e-24:
            continue
        selected_energy_before_svd += sel_e

        # Count true nonzero rank (e.g. drops 32 -> 16 automatically when half of fused qkv_gate is zeroed)
        nonzero_r = int((svs > (svs[0] * 1e-7)).sum().item())
        r_new = nonzero_r if spec.target_rank is None else min(int(spec.target_rank), nonzero_r)
        r_new = max(1, r_new)

        scale_out = alpha_out / float(r_new)
        s_keep = svs[:r_new]
        kept_energy_out += float((s_keep * s_keep).sum().item())

        root = torch.sqrt((s_keep / scale_out).clamp(min=0.0))
        B_new_f64 = u_eff[:, :r_new] * root.unsqueeze(0)   # [d_out, r_new]
        A_new_f64 = root.unsqueeze(1) * vh_eff[:r_new, :]  # [r_new, d_in]

        A_f16 = A_new_f64.to(torch.float16).contiguous().numpy()
        B_f16 = B_new_f64.to(torch.float16).contiguous().numpy()

        # Verify F16 quantization fidelity against exact rank-k target in O(r^2 * D)
        # ||scale_out * B_f16 @ A_f16 - scale_out * B_f64 @ A_f64||_F / ||target||_F
        # Compute via Gram matrices (no dense D_out x D_in materialization!).
        B1 = torch.from_numpy(B_f16.astype(np.float64))
        A1 = torch.from_numpy(A_f16.astype(np.float64))
        B0 = B_new_f64
        A0 = A_new_f64
        t00 = float(((B0.T @ B0) * (A0 @ A0.T)).sum().item())
        t11 = float(((B1.T @ B1) * (A1 @ A1.T)).sum().item())
        t01 = float(((B0.T @ B1) * (A0 @ A1.T)).sum().item())
        diff_sq = max(0.0, t00 + t11 - 2.0 * t01)
        rel_err = float(np.sqrt(diff_sq / max(t00, 1e-24)))
        max_f16_rel_err = max(max_f16_rel_err, rel_err)

        writer.add_tensor(f"{bk}.lora_a", A_f16)
        writer.add_tensor(f"{bk}.lora_b", B_f16)
        params_out += int(A_f16.size + B_f16.size)
        n_pairs_out += 1
        per_subtype_counts[subtype] = per_subtype_counts.get(subtype, 0) + 1
        per_subtype_ranks[subtype] = r_new

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "name": spec.name,
        "description": spec.description,
        "src_gguf": str(src_path),
        "dst_gguf": str(dst_path),
        "arch": arch,
        "alpha_orig": alpha_orig,
        "alpha_out": alpha_out,
        "n_pairs_in": len(pairs),
        "n_pairs_out": n_pairs_out,
        "params_in": params_in,
        "params_out": params_out,
        "param_reduction_x": round(params_in / max(params_out, 1), 3),
        "file_bytes_out": int(dst_path.stat().st_size),
        "total_energy_in": total_energy_in,
        "selected_energy_frac_of_raw": selected_energy_before_svd / max(total_energy_in, 1e-24),
        "kept_energy_frac_of_raw": kept_energy_out / max(total_energy_in, 1e-24),
        "svd_retention_of_selected": kept_energy_out / max(selected_energy_before_svd, 1e-24),
        "max_f16_rel_err": max_f16_rel_err,
        "per_subtype_counts": per_subtype_counts,
        "per_subtype_ranks": per_subtype_ranks,
    }


def qwen4_ablation_specs() -> list[GGUFSurgerySpec]:
    """The 5 surgical GGUF ablation specs derived from Stage 4B Qwen4-35B-A3B X-ray findings."""
    return [
        GGUFSurgerySpec(
            name="no_deltanet_r16",
            description="Excise all 60 fragile DeltaNet (ssm_out + in_proj_z gate) pairs; keep r=16 intact on surviving 190 pairs",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            target_rank=16,
            out_alpha=32.0,
        ),
        GGUFSurgerySpec(
            name="no_deltanet_r8",
            description="Excise fragile DeltaNet (ssm_out + in_proj_z) + exact QR-SVD compress surviving 190 pairs r=16 -> r=8",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            target_rank=8,
            out_alpha=16.0,
        ),
        GGUFSurgerySpec(
            name="no_deltanet_r4",
            description="Excise fragile DeltaNet + aggressive QR-SVD compress surviving 190 pairs r=16 -> r=4 (top-4 energy test)",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            target_rank=4,
            out_alpha=8.0,
        ),
        GGUFSurgerySpec(
            name="late_only_r8",
            description="Excise fragile DeltaNet + r=8 + ONLY late layers L20-L39 (early layers L0-L19 100% untouched!)",
            drop_subtypes=frozenset({"ssm_out"}),
            qkv_gate_mode="keep_qkv_only",
            layer_min=20,
            target_rank=8,
            out_alpha=16.0,
        ),
        GGUFSurgerySpec(
            name="deltanet_only_r16",
            description="Inverse double-dissociation control: ONLY the 60 fragile DeltaNet (ssm_out + in_proj_z gate) pairs!",
            keep_subtypes=frozenset({"ssm_out", "attn_qkv_gate"}),
            qkv_gate_mode="keep_gate_only",
            target_rank=16,
            out_alpha=32.0,
        ),
    ]


def export_qwen4_ablation_suite(
    src_gguf: str | Path,
    out_dir: str | Path,
) -> list[dict]:
    """Export all 5 surgical GGUF ablation variants from `src_gguf` into `out_dir`."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    reports = []
    for spec in qwen4_ablation_specs():
        dst = out_root / f"qwen4_omp_{spec.name}.gguf"
        reports.append(surgical_edit_gguf_lora(src_gguf, dst, spec))
    return reports
