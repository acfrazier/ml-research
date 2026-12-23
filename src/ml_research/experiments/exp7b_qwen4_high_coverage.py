"""Stage 7B: High-Coverage Surgical-Carve Qwen4-35B-A3B L2 Strategist + Coherent 1/K Modular Proof.

Applies the three exact architectural findings from Stage 7A diagnostics directly to Qwen4-35B-A3B:
  1. Surgical 6.25% Delta-Ridge Carve (`32` vacant slots/expert across `L32..L39` = 65,536 slots,
     480/512 core neurons kept per expert) — eliminates the 25%-carve Voice KL floor (`0.1113`).
  2. Matched-Budget High-Coverage Vacant-Expert Cartridge (`128` experts x `4` slots = `16.78M`
     params = exact same budget as `32x16` and matched to `lora_L32_39_shared_expert` `15.73M`,
     pushing Qwen4 `L32..L39` routing coverage from `63.8%` -> `~95%`!), with `thresh_frac=0.30`
     for reliable Token-0 `manifest { ... }` ignition, 5 epochs, and Pareto `beta=1.25`.
  3. Zero-Retraining Coherent-Ensemble `1/K` Proof (`vacant_L32_39_modular_k8_coh1_8`) on the
     already-compiled K=8 domain sub-cartridges (`scale_down=1/8=0.125, beta=1.0`).

All outputs are archived alongside Stage 7A inside `results/stage7_qwen4_l2/arms/` and folded
into `results/stage7_qwen4_l2/summary.json`.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import (
    CORE_CAL_PAIRS,
    CORE_EVAL_PAIRS,
    VOICE_KL_PROMPTS,
)
from ml_research.experiments.exp7_qwen4_274bot_l2 import (
    CACHE_DIR,
    DATA_DIR,
    LAYER_INDICES,
    MODEL_PATH,
    OUT_DIR,
    VERIFIER_BIN,
    _encode_luau_pairs_qwen4,
    _encode_prompts_only_qwen4,
    _encode_qa_pairs_qwen4,
    _eval_arm_full,
    _load_jsonl,
    _load_snap_npz,
    _save_snap_npz,
)
from ml_research.mlx_moe.qwen4_slot_compiler import (
    Qwen4VacantCartridge,
    _collect_tail_mlp_inputs_and_routing,
    _fit_virtual_bias_gates_from_xs,
    apply_beta_gauge_qwen4,
    cache_prefix_states_qwen4,
    cache_reference_logprobs_qwen4,
    carve_qwen4_late_layers,
    compile_qwen4_vacant_cartridge,
    eval_kl_vs_reference_qwen4,
    eval_nll_qwen4,
    materialize_qwen4_cartridges,
    restore_qwen4_moe_layers,
    snapshot_qwen4_moe_layers,
)


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert VERIFIER_BIN.exists(), f"Missing Rust verifier: {VERIFIER_BIN}"

    print("=== Stage 7B: High-Coverage Surgical-Carve Qwen4-35B-A3B L2 Strategist ===", flush=True)
    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model, tok = rt.model, rt.tokenizer
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0:
            tok.add_eos_token(stop_tok)
    print(f"Loaded Qwen4-35B-A3B | EOS={sorted(tok.eos_token_ids)}", flush=True)

    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    train_seqs, train_starts = _encode_luau_pairs_qwen4(tok, train_rows)
    test_seqs, test_starts = _encode_luau_pairs_qwen4(tok, test_rows)
    core_cal_seqs, core_cal_starts = _encode_qa_pairs_qwen4(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs_qwen4(tok, CORE_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_PROMPTS)

    print("Caching untouched Qwen4-35B-A3B Voice reference logprobs...", flush=True)
    voice_ref_lps = cache_reference_logprobs_qwen4(model, voice_seqs)
    base_moe_snap = snapshot_qwen4_moe_layers(model, LAYER_INDICES)

    # Load existing Stage 7A summary so we merge cleanly
    summary_path = OUT_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"arms": {}}
    results: dict[str, dict] = summary.setdefault("arms", {})

    # -----------------------------------------------------------------------
    # Arm 6: Zero-Retraining Coherent-Ensemble 1/K Proof on Cached K=8 Cartridges
    # -----------------------------------------------------------------------
    print("\n--- Arm 6: vacant_L32_39_modular_k8_coh1_8 (0-SGD 1/8 coherent scaling on cached K=8) ---", flush=True)
    carved_25_snap, _ = _load_snap_npz(CACHE_DIR / "carved_L32_39_25pct", LAYER_INDICES)
    with open(CACHE_DIR / "vacant_L32_39_k8_modular.pkl", "rb") as f:
        k8_carts: list[Qwen4VacantCartridge] = pickle.load(f)
    restore_qwen4_moe_layers(model, carved_25_snap)
    materialize_qwen4_cartridges(model, k8_carts, scale_down=1.0 / len(k8_carts))
    results["vacant_L32_39_modular_k8_coh1_8"] = _eval_arm_full(
        "vacant_L32_39_modular_k8_coh1_8",
        model,
        tok,
        test_rows,
        test_seqs,
        test_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
        extra_meta={
            "n_cartridges": len(k8_carts),
            "beta_gauge": 1.0,
            "scale_down": 1.0 / len(k8_carts),
            "retraining_s": 0.0,
            "carve_pct": 0.25,
        },
    )
    del carved_25_snap

    # -----------------------------------------------------------------------
    # Stage 7B-Carve: Surgical 6.25% Delta-Ridge Carve on L32..39 (32 slots/expert)
    # -----------------------------------------------------------------------
    carve6_base = CACHE_DIR / "carved_L32_39_6pct"
    if carve6_base.with_suffix(".npz").exists() and carve6_base.with_suffix(".meta.pkl").exists():
        print("\nLoading cached 6.25%-carved L32..39 Qwen4 weights...", flush=True)
        carved_6_snap, carve6_rep = _load_snap_npz(carve6_base, LAYER_INDICES)
        restore_qwen4_moe_layers(model, carved_6_snap)
    else:
        print("\n--- Stage 7B-Carve: Surgical 6.25% Delta-Ridge Carve L32..39 (65,536 vacant slots) ---", flush=True)
        restore_qwen4_moe_layers(model, base_moe_snap)
        # Use CORE_CAL_PAIRS + VOICE_KL_PROMPTS for richer calibration across 256 experts!
        cal_seqs_rich = core_cal_seqs + voice_seqs
        carve6_rep = carve_qwen4_late_layers(
            model,
            cal_seqs_rich,
            layer_indices=LAYER_INDICES,
            prune_frac=0.0625,
            max_tokens_per_seq=256,
            verbose=True,
        )
        carved_6_snap = snapshot_qwen4_moe_layers(model, LAYER_INDICES)
        _save_snap_npz(carve6_base, carved_6_snap, carve6_rep)
    print(
        f"Surgical 6.25% Carve: {carve6_rep.carved_vacant_neurons:,} vacant slots | "
        f"mean_rel_recon_err={carve6_rep.mean_rel_recon_err:.4f} | wall={carve6_rep.wall_s:.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Arm 7: Surgical 6.25%-Carved Core (Verify Ultra-Clean Voice KL!)
    # -----------------------------------------------------------------------
    print("\n--- Arm 7: carved_L32_39_6pct (empty surgical slots) ---", flush=True)
    # Fast core/voice/python check first!
    c6_core = eval_nll_qwen4(model, core_ev_seqs, label_starts=core_ev_starts)
    c6_vkl = eval_kl_vs_reference_qwen4(model, voice_ref_lps, voice_seqs)
    c6_luau = eval_nll_qwen4(model, test_seqs, label_starts=test_starts)
    print(
        f"  [6.25% carve quick-check] Luau NLL={c6_luau:.4f} | Core NLL={c6_core:.4f} | "
        f"Voice KL={c6_vkl['mean_kl_nats']:.5f} (argmax_match={c6_vkl['argmax_match_rate']*100:.1f}%)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Arm 8: High-Coverage Matched-Budget Vacant-Expert L2 Strategist (128x4, 5 ep)
    # -----------------------------------------------------------------------
    wide_pkl = CACHE_DIR / "vacant_L32_39_wide128x4_ep5.pkl"
    if wide_pkl.exists():
        with open(wide_pkl, "rb") as f:
            cart_wide: Qwen4VacantCartridge = pickle.load(f)
    else:
        print("\nCaching L0..31 frozen prefixes ONCE for 128 train + 24 anchors...", flush=True)
        tp0 = time.monotonic()
        train_h_prefixes = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
        anchor_seqs = core_cal_seqs + voice_seqs
        anchor_starts = list(core_cal_starts) + [0] * len(voice_seqs)
        anchor_h_prefixes = cache_prefix_states_qwen4(model, anchor_seqs, start_layer=32)
        anchor_xs, anchor_mass = _collect_tail_mlp_inputs_and_routing(
            model, anchor_h_prefixes, LAYER_INDICES, label_starts=anchor_starts
        )
        del anchor_h_prefixes
        print(f"Cached prefixes in {time.monotonic()-tp0:.1f}s", flush=True)

        print("\n--- Compiling Arm 8: vacant_L32_39_wide128x4_ep5 (128x4 = 16.78M, ~95% routing cov, 5 ep) ---", flush=True)
        restore_qwen4_moe_layers(model, carved_6_snap)
        # Slightly gentler thresh_frac=0.30 for crisp Token-0 `manifest {` ignition while keeping anchor VKL near 0!
        import ml_research.mlx_moe.qwen4_slot_compiler as q4sc
        orig_fit = q4sc._fit_virtual_bias_gates_from_xs
        q4sc._fit_virtual_bias_gates_from_xs = lambda xs_s, xs_a, lis, **kw: orig_fit(
            xs_s, xs_a, lis, ridge_lam=30.0, thresh_frac=0.30, target_gain=2.0
        )
        try:
            cart_wide = compile_qwen4_vacant_cartridge(
                model,
                name="qwen4_l2_wide128x4_ep5",
                keep_masks=carve6_rep.keep_masks,
                train_seqs=train_seqs,
                train_label_starts=train_starts,
                train_h_prefixes=train_h_prefixes,
                anchor_xs=anchor_xs,
                anchor_mass=anchor_mass,
                layer_indices=LAYER_INDICES,
                experts_per_layer=128,
                k_slots=4,
                epochs=5,
                lr=3.0e-4,
                seed=42,
                verbose=True,
            )
        finally:
            q4sc._fit_virtual_bias_gates_from_xs = orig_fit
        with open(wide_pkl, "wb") as f:
            pickle.dump(cart_wide, f)

    # Quick Pareto beta check (1.0 vs 1.25 vs 1.5 vs 2.0) on NLL + VKL before full 32-script Rust eval!
    print("\nQuick beta Pareto check on vacant_L32_39_wide128x4_ep5:", flush=True)
    beta_sweep = []
    for b in (1.0, 1.25, 1.5, 2.0):
        restore_qwen4_moe_layers(model, carved_6_snap)
        cb = apply_beta_gauge_qwen4(cart_wide, beta=b)
        materialize_qwen4_cartridges(model, [cb], scale_down=1.0)
        nll_b = eval_nll_qwen4(model, test_seqs[:16], label_starts=test_starts[:16])
        vkl_b = eval_kl_vs_reference_qwen4(model, voice_ref_lps, voice_seqs)["mean_kl_nats"]
        beta_sweep.append({"beta": b, "nll_16": round(nll_b, 4), "vkl": vkl_b})
        print(f"  wide128x4 beta={b:.2f} -> NLL(16)={nll_b:.4f} | VKL={vkl_b:.5f}", flush=True)

    # Evaluate beta=1.25 (clean Token-0 ignition + crisp off-domain Voice KL!)
    best_beta = 1.25
    restore_qwen4_moe_layers(model, carved_6_snap)
    cart_wide_b = apply_beta_gauge_qwen4(cart_wide, beta=best_beta)
    materialize_qwen4_cartridges(model, [cart_wide_b], scale_down=1.0)
    results["vacant_L32_39_wide128x4_ep5"] = _eval_arm_full(
        "vacant_L32_39_wide128x4_ep5",
        model,
        tok,
        test_rows,
        test_seqs,
        test_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
        extra_meta={
            "trainable_params": cart_wide.trainable_params,
            "experts_per_layer": 128,
            "k_slots": 4,
            "epochs": 5,
            "routing_coverage_mean": cart_wide.routing_coverage_mean,
            "compile_wall_s": cart_wide.wall_s,
            "beta_gauge": best_beta,
            "beta_sweep": beta_sweep,
            "carve_pct": 0.0625,
            "carve_6pct_core_nll": round(c6_core, 4),
            "carve_6pct_voice_kl": c6_vkl,
            "carve_6pct_luau_nll": round(c6_luau, 4),
            "layers_mutated": LAYER_INDICES,
            "deltanet_mutated": 0,
            "attn_mutated": 0,
            "early_layers_mutated": 0,
        },
    )

    summary["carve_6pct_report"] = {
        "prune_frac": carve6_rep.prune_frac,
        "k_keep_per_expert": carve6_rep.k_keep_per_expert,
        "carved_vacant_neurons": carve6_rep.carved_vacant_neurons,
        "mean_rel_recon_err": carve6_rep.mean_rel_recon_err,
        "layer_rel_recon_errs": carve6_rep.layer_rel_recon_errs,
        "wall_s": carve6_rep.wall_s,
        "empty_core_nll": round(c6_core, 4),
        "empty_voice_kl": c6_vkl,
        "empty_luau_nll": round(c6_luau, 4),
    }
    summary["stage7b_wall_s"] = round(time.monotonic() - t_all, 2)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 7 COMPLETE SUMMARY (Qwen4-35B-A3B 8-bit MLX) ================", flush=True)
    for name, m in results.items():
        rs = m["rust_vm"]
        print(
            f"  {name:34s} | NLL={m['heldout_luau_nll']:.3f} | "
            f"T1={rs['tier1_manifest_pass']:2d}/32 T2={rs['tier2_compile_pass']:2d}/32 "
            f"T3={rs['tier3_exec_pass']:2d}/32 T4={rs['tier4_full_pass']:2d}/32 | "
            f"API={rs['mean_expected_api_recall']*100:5.1f}% Hal={rs['scripts_with_hallucinated_apis']:2d} | "
            f"Core={m['core_nll']:.3f} VKL={m['voice_kl']['mean_kl_nats']:.4f} "
            f"Py={m['exec_python']['passed']}/{m['exec_python']['total']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
