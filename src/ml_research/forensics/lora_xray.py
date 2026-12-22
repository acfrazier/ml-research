"""Exact QR-SVD Spectral X-Ray & Sacred-Backbone Surgical Sanitizer for Real PEFT LoRA Adapters.

Analyzes any PEFT `adapter_model.safetensors` (`ΔW = (alpha / r) * B @ A`) without ever
materializing dense `[D_out, D_in]` matrices:
    B = Q_B R_B,  A^T = Q_A R_A  ==>  svd(ΔW) == svd((alpha / r) * R_B @ R_A^T)  (tiny r x r SVD!)

Produces:
  1. Per-module & per-layer Frobenius energy distribution (`||ΔW||_F^2`), spectral norm (`σ_1`),
     effective rank (`r_eff`, `r_90`, `r_95`, `r_99`), and top-1/top-4 energy capture.
  2. Shonu Sacred-Backbone Collateral Audit — quantifying exact adapter energy injected into
     fragile copy-memory / voice layers (`linear_attn.out_proj`, `linear_attn.in_proj_z`,
     `self_attn`, `shared_expert`) vs routed MoE experts!
  3. `sanitize_peft_lora(...)` — exports a surgically filtered adapter to a NEW output directory
     (never modifying the source!), optionally dropping fragile backbone modules and/or projecting
     surviving pairs strictly onto their top-`k` / `keep_energy` QR-SVD subspace!
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def exact_lora_svd(
    lora_A: torch.Tensor, lora_B: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact thin SVD `(U_eff, S, Vh_eff)` of `scale * (B @ A)` in O(r^2 * (D_out + D_in)).

    Returns `(U_eff[D_out, r], S[r], Vh_eff[r, D_in])` in FP64/FP32 such that
    `U_eff @ diag(S) @ Vh_eff == scale * (B @ A)` up to machine precision!
    """
    A = lora_A.detach().to(torch.float64)  # [r, D_in]
    B = lora_B.detach().to(torch.float64)  # [D_out, r]
    q_b, r_b = torch.linalg.qr(B, mode="reduced")     # [D_out, r], [r, r]
    q_a, r_a = torch.linalg.qr(A.T, mode="reduced")   # [D_in, r], [r, r]
    core = scale * (r_b @ r_a.T)                      # [r, r]
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    u_eff = q_b @ u_c                                 # [D_out, r]
    vh_eff = vh_c @ q_a.T                             # [r, D_in]
    return u_eff, s, vh_eff


def _classify_module(base_key: str) -> tuple[int, str, str]:
    """Extract `(layer_idx, family, subtype)` from a PEFT LoRA key."""
    m = re.search(r"layers\.(\d+)\.(.+)", base_key)
    layer_idx = int(m.group(1)) if m else -1
    tail = m.group(2) if m else base_key

    if "linear_attn.out_proj" in tail:
        return layer_idx, "sacred_deltanet_out", "linear_attn.out_proj"
    if "linear_attn.in_proj_z" in tail:
        return layer_idx, "sacred_deltanet_z", "linear_attn.in_proj_z"
    if "linear_attn.in_proj_qkv" in tail:
        return layer_idx, "deltanet_qkv", "linear_attn.in_proj_qkv"
    if "linear_attn" in tail:
        return layer_idx, "deltanet_other", tail
    if "self_attn" in tail:
        sub = tail.split(".")[-1] if not tail.endswith(".linear") else tail.split(".")[-2]
        return layer_idx, "self_attn", f"self_attn.{sub}"
    if "shared_expert" in tail:
        sub = tail.split(".")[-1]
        return layer_idx, "shared_expert", f"shared_expert.{sub}"
    if "experts" in tail or "switch_mlp" in tail:
        return layer_idx, "routed_experts", tail
    return layer_idx, "other", tail


@dataclass(frozen=True)
class LoRALayerMetric:
    base_key: str
    layer_idx: int
    family: str
    subtype: str
    rank: int
    d_out: int
    d_in: int
    frob_sq: float
    spectral_norm: float
    top1_energy_frac: float
    top4_energy_frac: float
    r_eff_entropy: float
    r_90: int
    r_95: int


@dataclass(frozen=True)
class LoRAXRayReport:
    adapter_dir: str
    base_model: str
    rank: int
    alpha: float
    n_pairs: int
    total_adapter_params: int
    total_frob_sq: float
    family_energy_frac: dict[str, float]
    family_pair_counts: dict[str, int]
    layer_energy_frac: dict[int, float]
    mean_top1_energy_frac: float
    mean_top4_energy_frac: float
    mean_r_eff: float
    mean_r_90: float
    mean_r_95: float
    sacred_backbone_energy_frac: float
    routed_expert_energy_frac: float
    metrics: list[LoRALayerMetric]


def xray_peft_lora(adapter_dir: str | Path) -> LoRAXRayReport:
    """Perform exact QR-SVD spectral & sacred-backbone collateral X-ray on a PEFT LoRA directory."""
    root = Path(adapter_dir)
    cfg = json.loads((root / "adapter_config.json").read_text())
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(rank)
    base_model = str(cfg.get("base_model_name_or_path", "unknown"))

    st_path = root / "adapter_model.safetensors"
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    total_params = 0

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            total_params += t.numel()
            if ".lora_A." in k:
                bk = k.replace(".lora_A.weight", "").replace(".lora_A.default.weight", "")
                pairs.setdefault(bk, {})["A"] = t
            elif ".lora_B." in k:
                bk = k.replace(".lora_B.weight", "").replace(".lora_B.default.weight", "")
                pairs.setdefault(bk, {})["B"] = t

    metrics: list[LoRALayerMetric] = []
    fam_energy: dict[str, float] = {}
    fam_counts: dict[str, int] = {}
    layer_energy: dict[int, float] = {}
    tot_frob_sq = 0.0

    for bk in sorted(pairs):
        pair = pairs[bk]
        if "A" not in pair or "B" not in pair:
            continue
        A, B = pair["A"], pair["B"]
        r_local = int(A.shape[0])
        scale_local = alpha / float(r_local)
        _, svs, _ = exact_lora_svd(A, B, scale_local)
        e_sq = svs * svs
        f_sq = float(e_sq.sum().item())
        tot_frob_sq += f_sq

        if f_sq > 1e-24:
            probs = (e_sq / f_sq).clamp(min=1e-30)
            ent = float(-(probs * probs.log()).sum().item())
            r_eff = float(torch.exp(torch.tensor(ent)).item())
            cum = torch.cumsum(probs, dim=0)
            r_90 = int((cum < 0.90).sum().item()) + 1
            r_95 = int((cum < 0.95).sum().item()) + 1
            top1 = float(probs[0].item())
            top4 = float(probs[: min(4, probs.numel())].sum().item())
        else:
            r_eff, r_90, r_95, top1, top4 = 0.0, 0, 0, 0.0, 0.0

        l_idx, fam, sub = _classify_module(bk)
        fam_energy[fam] = fam_energy.get(fam, 0.0) + f_sq
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        layer_energy[l_idx] = layer_energy.get(l_idx, 0.0) + f_sq

        metrics.append(
            LoRALayerMetric(
                base_key=bk,
                layer_idx=l_idx,
                family=fam,
                subtype=sub,
                rank=r_local,
                d_out=int(B.shape[0]),
                d_in=int(A.shape[1]),
                frob_sq=f_sq,
                spectral_norm=float(svs[0].item()) if svs.numel() > 0 else 0.0,
                top1_energy_frac=top1,
                top4_energy_frac=top4,
                r_eff_entropy=r_eff,
                r_90=r_90,
                r_95=r_95,
            )
        )

    denom = max(tot_frob_sq, 1e-24)
    fam_frac = {k: v / denom for k, v in sorted(fam_energy.items(), key=lambda x: -x[1])}
    layer_frac = {k: v / denom for k, v in sorted(layer_energy.items())}
    sacred_fams = {"sacred_deltanet_out", "sacred_deltanet_z", "deltanet_qkv", "self_attn", "shared_expert"}
    sacred_frac = sum(v for k, v in fam_frac.items() if k in sacred_fams)
    routed_frac = fam_frac.get("routed_experts", 0.0)
    n_p = max(1, len(metrics))

    return LoRAXRayReport(
        adapter_dir=str(root),
        base_model=base_model,
        rank=rank,
        alpha=alpha,
        n_pairs=len(metrics),
        total_adapter_params=total_params,
        total_frob_sq=tot_frob_sq,
        family_energy_frac=fam_frac,
        family_pair_counts=fam_counts,
        layer_energy_frac=layer_frac,
        mean_top1_energy_frac=sum(m.top1_energy_frac for m in metrics) / n_p,
        mean_top4_energy_frac=sum(m.top4_energy_frac for m in metrics) / n_p,
        mean_r_eff=sum(m.r_eff_entropy for m in metrics) / n_p,
        mean_r_90=sum(m.r_90 for m in metrics) / n_p,
        mean_r_95=sum(m.r_95 for m in metrics) / n_p,
        sacred_backbone_energy_frac=sacred_frac,
        routed_expert_energy_frac=routed_frac,
        metrics=metrics,
    )


def sanitize_peft_lora(
    src_adapter_dir: str | Path,
    dst_adapter_dir: str | Path,
    *,
    drop_families: set[str] = frozenset({"sacred_deltanet_out", "sacred_deltanet_z"}),
    target_rank: int | None = None,
    keep_energy_frac: float | None = None,
) -> dict:
    """Surgically sanitize a PEFT LoRA adapter into a NEW directory (never mutates source!).

    1. Drops pairs belonging to `drop_families` (e.g. Shonu's fragile `linear_attn.out_proj` &
       `linear_attn.in_proj_z` copy-memory projections!).
    2. Optionally compresses every surviving `(A, B)` pair to `target_rank` (or minimum rank
       capturing `keep_energy_frac` of Frobenius energy) via exact balanced QR-SVD factorization:
           B_new = U[:, :k] * sqrt(S[:k] / scale_new),  A_new = sqrt(S[:k] / scale_new) * Vh[:k, :]
       which preserves `(scale_new * B_new @ A_new) == best rank-k approximation of (scale * B @ A)`!
    """
    src = Path(src_adapter_dir)
    dst = Path(dst_adapter_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "adapter_config.json").read_text())
    orig_r = int(cfg["r"])
    orig_alpha = float(cfg["lora_alpha"])
    orig_scale = orig_alpha / float(orig_r)

    raw_tensors: dict[str, torch.Tensor] = {}
    key_pairs: dict[str, tuple[str, str]] = {}
    with safe_open(str(src / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw_tensors[k] = f.get_tensor(k)
        for k in raw_tensors:
            if ".lora_A." in k:
                bk = k.replace(".lora_A.weight", "").replace(".lora_A.default.weight", "")
                b_key = k.replace(".lora_A.", ".lora_B.")
                if b_key in raw_tensors:
                    key_pairs[bk] = (k, b_key)

    new_r = target_rank if target_rank is not None else orig_r
    new_r = max(1, min(new_r, orig_r))
    # Preserve effective scaling semantics cleanly: alpha_new = orig_scale * new_r
    new_alpha = orig_scale * float(new_r)

    out_tensors: dict[str, torch.Tensor] = {}
    dropped_pairs = 0
    kept_pairs = 0
    orig_energy_tot = 0.0
    kept_energy_tot = 0.0
    dropped_energy_tot = 0.0
    svd_trimmed_energy_tot = 0.0

    for bk, (ka, kb) in sorted(key_pairs.items()):
        A, B = raw_tensors[ka], raw_tensors[kb]
        dtype_orig = A.dtype
        _, fam, _ = _classify_module(bk)
        u_eff, svs, vh_eff = exact_lora_svd(A, B, orig_scale)
        e_sq = svs * svs
        f_sq = float(e_sq.sum().item())
        orig_energy_tot += f_sq

        if fam in drop_families:
            dropped_pairs += 1
            dropped_energy_tot += f_sq
            continue

        kept_pairs += 1
        k_use = new_r
        if keep_energy_frac is not None and f_sq > 1e-24:
            cum = torch.cumsum(e_sq / f_sq, dim=0)
            k_e = int((cum < keep_energy_frac).sum().item()) + 1
            k_use = min(new_r, max(1, k_e))

        s_keep = svs[:k_use]
        kept_e = float((s_keep * s_keep).sum().item())
        kept_energy_tot += kept_e
        svd_trimmed_energy_tot += max(0.0, f_sq - kept_e)

        # Pad to uniform `new_r` if `keep_energy_frac` trimmed below `new_r` (valid PEFT uniform-r!)
        sqrt_s = (s_keep / orig_scale).clamp(min=0.0).sqrt()
        B_k = u_eff[:, :k_use] * sqrt_s.unsqueeze(0)   # [D_out, k_use]
        A_k = sqrt_s.unsqueeze(1) * vh_eff[:k_use, :]  # [k_use, D_in]
        if k_use < new_r:
            B_pad = torch.zeros((B.shape[0], new_r), dtype=torch.float64)
            A_pad = torch.zeros((new_r, A.shape[1]), dtype=torch.float64)
            B_pad[:, :k_use] = B_k
            A_pad[:k_use, :] = A_k
            B_k, A_k = B_pad, A_pad

        out_tensors[ka] = A_k.to(dtype_orig).contiguous()
        out_tensors[kb] = B_k.to(dtype_orig).contiguous()

    save_file(out_tensors, str(dst / "adapter_model.safetensors"))
    new_cfg = dict(cfg)
    new_cfg["r"] = new_r
    new_cfg["lora_alpha"] = new_alpha
    (dst / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2))

    orig_params = sum(t.numel() for t in raw_tensors.values())
    new_params = sum(t.numel() for t in out_tensors.values())
    return {
        "src_dir": str(src),
        "dst_dir": str(dst),
        "orig_r": orig_r,
        "new_r": new_r,
        "kept_pairs": kept_pairs,
        "dropped_pairs": dropped_pairs,
        "orig_params": orig_params,
        "new_params": new_params,
        "param_reduction_ratio": orig_params / max(1, new_params),
        "kept_energy_frac_of_total": kept_energy_tot / max(orig_energy_tot, 1e-24),
        "dropped_backbone_energy_frac": dropped_energy_tot / max(orig_energy_tot, 1e-24),
        "svd_trimmed_energy_frac": svd_trimmed_energy_tot / max(orig_energy_tot, 1e-24),
    }
