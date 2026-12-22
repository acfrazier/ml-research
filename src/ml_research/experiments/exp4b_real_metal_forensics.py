"""Experiment 4B (Stage 4B — Real Metal): Frontier MoE FP4 Forensics & Real `omp` LoRA Spectral X-Ray.

Audits real multi-billion frontier MoE checkpoints and real PEFT `omp` LoRA adapters on disk
(strictly read-only on all external weights; outputs saved cleanly inside `results/`):

  Part 1 — DeepSeek-V4.1-Flash-1214 (40L x 384E x 2304, native 1x32 MXFP4 E2M1 + F8_E8M0, SwiGLU):
    Streams 8 depth slices (L0, L5, L10, L15, L20, L25, L30, L39) across 16 experts/layer
    (294,912 real frontier MXFP4 neurons) to test our Stage 3 two-factor `basalt#3690` law!

  Part 2 — Thinking Machines Inkling-2-Mini (24 unique layers x 128E x 1152 = 3,538,944 neurons,
    native 1x16 NVFP4 in GGUF, middle 12 layers L06..17 looped 3x):
    Audits ALL 24 unique layers comparing Unlooped Entry (L00..05), 3x-Looped Core (L06..17),
    and Unlooped Exit (L18..23) for exact-zero w2, nonzero density, and dormant norm tails.

  Part 3 — Exact QR-SVD Spectral & Sacred-Backbone Collateral X-Ray on 3 Real `omp` LoRAs:
    1. Qwen4-35B-A3B `omp` LoRA (`ckpt-00073`, r=16)
    2. Inkling-2-Mini `omp` LoRA (`run2-out`, r=16)
    3. Inkling-2-Mini `pi-adapted` LoRA (`pi-adapted`, r=32)
    Plus dry-run surgical sanitization of Qwen4-35B-A3B `omp` LoRA into `results/sanitized_qwen4_omp_lora/`
    (removing fragile DeltaNet `out_proj` & `in_proj_z` copy-memory perturbations + rank-8 SVD denoising).

Usage:
    uv run python -m ml_research.experiments.exp4b_real_metal_forensics
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from ml_research.forensics.fp4_frontier import (
    FP4LayerAudit,
    audit_mxfp4_safetensors_layers,
    audit_nvfp4_gguf_model,
)
from ml_research.forensics.lora_xray import sanitize_peft_lora, xray_peft_lora


DEEPSEEK_DIR = Path("/Volumes/data/model_weights/deepseek-ai/DeepSeek-V4.1-Flash-1214")
INKLING_GGUF = Path("/Volumes/dev-scratch-2/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf")
LORA_SPECS = [
    ("Qwen4-35B-A3B omp (ckpt-00073)", Path("/Volumes/dev-scratch/qwen4-omp-main/output_v1/ckpt-00073")),
    ("Inkling-2-Mini omp (run2-out)", Path("/Volumes/dev-scratch/inkling-omp-lora/run2-out/adapter")),
    ("Inkling-2-Mini pi-adapted", Path("/Volumes/dev-scratch/inkling-omp-lora/pi-adapted")),
]


def _print_fp4_table(title: str, audits: list[FP4LayerAudit]) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)
    print(
        f"{'Lyr':>3} {'Region':<16} {'Quant':<15} | {'Exp':>3} {'Neurons':>8} | "
        f"{'DeadW2':>7} {'DeadW1':>6} | {'NZ Min/Med':>12} | {'Norm p01/p05/p95':>18} {'<10%Med':>7} {'MedScale':>9}"
    )
    print("-" * 116)
    for a in audits:
        print(
            f"L{a.layer_idx:02d} {a.region:<16} {a.quant_type:<15} | {a.experts_audited:3d} {a.total_neurons:8,d} | "
            f"{a.dead_w2_exact_zero:7d} {a.dead_w1_exact_zero:6d} | "
            f"{a.w2_nz_frac_min:5.3f}/{a.w2_nz_frac_median:5.3f}  | "
            f"{a.w2_col_norm_p01_over_med:5.2f}/{a.w2_col_norm_p05_over_med:5.2f}/{a.w2_col_norm_p95_over_med:5.2f} "
            f"{a.w2_dormant_lt10pct_med:7d} {a.scale_median:9.5f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    payload: dict = {}

    # Part 1: DeepSeek-V4.1-Flash-1214 (native MXFP4 safetensors on NAS)
    if DEEPSEEK_DIR.exists():
        t1 = time.perf_counter()
        ds_layers = [0, 5, 10, 15, 20, 25, 30, 39]
        ds_audits = audit_mxfp4_safetensors_layers(
            DEEPSEEK_DIR, layer_indices=ds_layers, max_experts_per_layer=16
        )
        _print_fp4_table(
            f"PART 1: DeepSeek-V4.1-Flash-1214 (SwiGLU, native 1x32 MXFP4 E2M1 + F8_E8M0) — {time.perf_counter() - t1:.1f}s",
            ds_audits,
        )
        tot_n = sum(a.total_neurons for a in ds_audits)
        tot_dw2 = sum(a.dead_w2_exact_zero for a in ds_audits)
        tot_dw1 = sum(a.dead_w1_exact_zero for a in ds_audits)
        tot_dorm = sum(a.w2_dormant_lt10pct_med for a in ds_audits)
        print(
            f"Summary DeepSeek-V4.1-Flash: audited {tot_n:,} neurons across {len(ds_audits)} layers | "
            f"exact_zero_w2={tot_dw2} ({tot_dw2/max(1,tot_n):.4%}) | exact_zero_w1={tot_dw1} | dormant(<10%med)={tot_dorm}"
        )
        payload["part1_deepseek_v41_mxfp4"] = [asdict(a) for a in ds_audits]
    else:
        print(f"[SKIP] DeepSeek-V4.1-Flash not found at {DEEPSEEK_DIR}")

    # Part 2: Thinking Machines Inkling-2-Mini (ALL 24 unique layers, native NVFP4 Looped MoE!)
    if INKLING_GGUF.exists():
        t2 = time.perf_counter()
        ink_audits = audit_nvfp4_gguf_model(
            INKLING_GGUF, loop_core_start=6, loop_core_end=18, max_experts_for_norm=128
        )
        _print_fp4_table(
            f"PART 2: Thinking Machines Inkling-2-Mini (24L x 128E = 3.54M neurons, native NVFP4, L06-17 looped 3x) — {time.perf_counter() - t2:.1f}s",
            ink_audits,
        )
        # Regional comparison: unlooped entry vs 3x-looped core vs unlooped exit
        print("\nInkling-2-Mini Regional Breakdown (Unlooped Entry vs 3x-Looped Core vs Unlooped Exit):")
        for reg in ("unlooped_entry", "looped_3x_core", "unlooped_exit"):
            sub = [a for a in ink_audits if a.region == reg]
            if not sub:
                continue
            avg_p01 = sum(a.w2_col_norm_p01_over_med for a in sub) / len(sub)
            avg_p95 = sum(a.w2_col_norm_p95_over_med for a in sub) / len(sub)
            avg_nz = sum(a.w2_nz_frac_median for a in sub) / len(sub)
            tot_dw2 = sum(a.dead_w2_exact_zero for a in sub)
            tot_dorm = sum(a.w2_dormant_lt10pct_med for a in sub)
            print(
                f"  {reg:<16}: {len(sub):2d} layers | exact_dead_w2={tot_dw2} | dormant(<10%med)={tot_dorm} | "
                f"med_nz={avg_nz:.4f} | mean norm p01/p95={avg_p01:.3f} / {avg_p95:.3f}"
            )
        payload["part2_inkling2_mini_nvfp4"] = [asdict(a) for a in ink_audits]
    else:
        print(f"[SKIP] Inkling-2-Mini GGUF not found at {INKLING_GGUF}")

    # Part 3: Exact QR-SVD & Sacred-Backbone Collateral X-Ray on ALL 3 Real `omp` LoRAs
    print("\n" + "=" * 116)
    print("PART 3: REAL `omp` LoRA EXACT QR-SVD SPECTRAL & SACRED-BACKBONE COLLATERAL X-RAY")
    print("=" * 116)
    lora_reports: dict = {}
    for label, path in LORA_SPECS:
        if not (path / "adapter_model.safetensors").exists():
            print(f"[SKIP] {label} not found at {path}")
            continue
        rep = xray_peft_lora(path)
        print(f"\n>>> {label} (r={rep.rank}, alpha={rep.alpha:.0f}, pairs={rep.n_pairs}, params={rep.total_adapter_params:,})")
        print(
            f"    Total ||ΔW||_F^2 = {rep.total_frob_sq:.3f} | "
            f"Sacred Backbone Energy = {rep.sacred_backbone_energy_frac:.1%} | "
            f"Routed Expert Energy = {rep.routed_expert_energy_frac:.1%}"
        )
        print(
            f"    Spectral Rank: top-1 = {rep.mean_top1_energy_frac:.1%}, top-4 = {rep.mean_top4_energy_frac:.1%}, "
            f"mean r_eff = {rep.mean_r_eff:.2f}/{rep.rank}, r_90 = {rep.mean_r_90:.1f}, r_95 = {rep.mean_r_95:.1f}"
        )
        print("    Energy by module family:")
        for fam, frac in rep.family_energy_frac.items():
            cnt = rep.family_pair_counts.get(fam, 0)
            print(f"      - {fam:<22}: {frac:6.2%}  ({cnt:3d} matrices)")
        # Show top-6 hottest layers and band energy split
        top_layers = sorted(rep.layer_energy_frac.items(), key=lambda x: -x[1])[:6]
        print(
            "    Top-6 hottest layers: "
            + ", ".join(f"L{l:02d}={f:.1%}" for l, f in top_layers)
        )
        if "Inkling" in label:
            entry_e = sum(f for l, f in rep.layer_energy_frac.items() if 0 <= l < 6)
            loop_e = sum(f for l, f in rep.layer_energy_frac.items() if 6 <= l < 18)
            exit_e = sum(f for l, f in rep.layer_energy_frac.items() if l >= 18)
            print(
                f"    Looped-region energy: Unlooped Entry (L00-05)={entry_e:.1%} | "
                f"3x-Looped Core (L06-17)={loop_e:.1%} | Unlooped Exit (L18-23)={exit_e:.1%}"
            )
        elif "Qwen4" in label:
            b0 = sum(f for l, f in rep.layer_energy_frac.items() if 0 <= l < 12)
            b1 = sum(f for l, f in rep.layer_energy_frac.items() if 12 <= l < 20)
            b2 = sum(f for l, f in rep.layer_energy_frac.items() if 20 <= l < 30)
            b3 = sum(f for l, f in rep.layer_energy_frac.items() if l >= 30)
            print(
                f"    Qwen4 depth bands: Early(L00-11)={b0:.1%} | Heart(L12-19)={b1:.1%} | "
                f"MidLate(L20-29)={b2:.1%} | Exit(L30-39)={b3:.1%}"
            )
        lora_reports[label] = {
            "base_model": rep.base_model,
            "rank": rep.rank,
            "alpha": rep.alpha,
            "n_pairs": rep.n_pairs,
            "total_adapter_params": rep.total_adapter_params,
            "total_frob_sq": rep.total_frob_sq,
            "sacred_backbone_energy_frac": rep.sacred_backbone_energy_frac,
            "routed_expert_energy_frac": rep.routed_expert_energy_frac,
            "mean_top1_energy_frac": rep.mean_top1_energy_frac,
            "mean_top4_energy_frac": rep.mean_top4_energy_frac,
            "mean_r_eff": rep.mean_r_eff,
            "mean_r_90": rep.mean_r_90,
            "mean_r_95": rep.mean_r_95,
            "family_energy_frac": rep.family_energy_frac,
            "family_pair_counts": rep.family_pair_counts,
            "layer_energy_frac": {str(k): v for k, v in rep.layer_energy_frac.items()},
        }

    # Surgical sanitization demo on Qwen4-35B-A3B omp LoRA -> writes ONLY into local `results/`!
    qwen_lora_src = LORA_SPECS[0][1]
    if (qwen_lora_src / "adapter_model.safetensors").exists():
        dst = Path("results/sanitized_qwen4_omp_lora")
        san = sanitize_peft_lora(
            qwen_lora_src,
            dst,
            drop_families={"sacred_deltanet_out", "sacred_deltanet_z"},
            target_rank=8,
            keep_energy_frac=0.90,
        )
        print("\n>>> Surgical Sanitizer Output (Qwen4-35B-A3B `omp` LoRA -> results/sanitized_qwen4_omp_lora/):")
        print(
            f"    Dropped {san['dropped_pairs']} fragile DeltaNet (out_proj + in_proj_z) pairs "
            f"({san['dropped_backbone_energy_frac']:.1%} energy removed) | "
            f"Kept {san['kept_pairs']} pairs at r={san['new_r']} "
            f"(params {san['orig_params']:,} -> {san['new_params']:,}, {san['param_reduction_ratio']:.2f}x smaller | "
            f"retained {san['kept_energy_frac_of_total']:.1%} of total energy, SVD tail trimmed {san['svd_trimmed_energy_frac']:.1%})"
        )
        payload["part3_sanitized_qwen4_demo"] = san

    payload["part3_lora_xray"] = lora_reports
    payload["total_wall_s"] = time.perf_counter() - t0

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp4b_real_metal_forensics.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Stage 4B real-metal forensics report to {out_path} ({payload['total_wall_s']:.1f}s total).")


if __name__ == "__main__":
    main()
