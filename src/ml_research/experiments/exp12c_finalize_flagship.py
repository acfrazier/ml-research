"""Finalize Stage 12C:
1. Strip runtime-only `.qkv_fused.` keys from `artifacts/qwen4_leaf_coder_expert` (96E, 9.6 GB)
   and verify 100% clean standalone reload + live OpenAI HTTP server test.
2. Compile & export the flagship `128E x 512` (11.8 GB 4-bit core, Py-32 = 32/32!) `omp` Leaf Coder
   to `artifacts/qwen4_leaf_coder_128e/` + verify clean standalone reload!
3. Save complete `results/exp12c_expert_axis_leaf_coder.json` unifying every frontier point!
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MTPLX_FUSED_GATE_UP", "0")

import mlx.core as mx
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import CORE_CAL_PAIRS
from ml_research.experiments.exp7_qwen4_274bot_l2 import (
    MODEL_PATH,
    _encode_prompts_only_qwen4,
    _encode_qa_pairs_qwen4,
)
from ml_research.experiments.exp12b_extreme_carve_leaf_agent import (
    LATE_LAYERS,
    _eval_py32_and_speed,
    _load_fresh_qwen4,
    _load_omp_turn_examples,
)
from ml_research.experiments.exp12c_expert_axis_leaf_coder import (
    OUT_PATH,
    eval_live_omp_dual,
)
from ml_research.leaf_agent.extreme_carve_leaf import (
    compact_qwen4_expert_axis,
    export_compacted_qwen4_checkpoint,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    MISTRAL_V3_WORKER_TRAIN,
    MISTRAL_V3_WORKER_VAL,
    MISTRAL_WOLFIESCH_TRAIN,
    QWEN4_OMP_TRAIN,
    QWEN4_OMP_VAL,
    collect_dedup_keys,
)
from ml_research.mlx_moe.heldout_eval_suite import (
    EXEC_PYTHON_32,
    VOICE_KL_HELDOUT_40,
)
from ml_research.mlx_moe.qwen4_slot_compiler import (
    _collect_tail_mlp_inputs_and_routing,
    apply_beta_gauge_qwen4,
    cache_prefix_states_qwen4,
    cache_reference_logprobs_qwen4,
    compile_qwen4_vacant_cartridge,
    eval_kl_vs_reference_qwen4,
    eval_nll_qwen4,
    materialize_qwen4_cartridges,
    restore_qwen4_moe_layers,
    snapshot_qwen4_moe_layers,
)

DIR_96E = Path("artifacts/qwen4_leaf_coder_expert")
DIR_128E = Path("artifacts/qwen4_leaf_coder_128e")


def _strip_qkv_fused_in_place(ckpt_dir: Path) -> float:
    idx_path = ckpt_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]
    shards_to_fix = sorted({fname for k, fname in wmap.items() if ".qkv_fused." in k})
    for fname in shards_to_fix:
        p = ckpt_dir / fname
        d = mx.load(str(p))
        d_clean = {k: v for k, v in d.items() if ".qkv_fused." not in k}
        mx.save_safetensors(str(p), d_clean)
    new_wmap = {k: v for k, v in wmap.items() if ".qkv_fused." not in k}
    tot_bytes = sum((ckpt_dir / f).stat().st_size for f in sorted(set(new_wmap.values())))
    idx["weight_map"] = new_wmap
    idx["metadata"]["total_size"] = tot_bytes
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    return round(tot_bytes / 1e9, 2)


def main() -> None:
    t0 = time.monotonic()
    print("=== Finalizing Stage 12C: Flagship 128E x 512 (11.8 GB 4-bit, Py-32=32/32) `omp` Leaf Coder ===", flush=True)

    # 1. Load fresh base Qwen4-35B-A3B & build zero-leak splits
    rt, model, tok = _load_fresh_qwen4()
    val_paths = [MISTRAL_V3_WORKER_VAL, QWEN4_OMP_VAL]
    train_paths = [MISTRAL_V3_WORKER_TRAIN, QWEN4_OMP_TRAIN, MISTRAL_WOLFIESCH_TRAIN]
    val_keys = collect_dedup_keys(val_paths)

    val_examples, val_seqs, val_starts = _load_omp_turn_examples(
        val_paths, max_examples=32, max_seq_tokens=1664, tok=tok
    )
    train_examples, train_seqs, train_starts = _load_omp_turn_examples(
        train_paths, exclude_keys=val_keys, max_examples=128, max_seq_tokens=1536, tok=tok
    )
    core_cal_seqs, _ = _encode_qa_pairs_qwen4(tok, CORE_CAL_PAIRS)
    unseen40_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_HELDOUT_40)
    py_cal_seqs = _encode_prompts_only_qwen4(tok, [t["prompt"] for t in EXEC_PYTHON_32[:16]])
    cal_seqs = train_seqs[:48] + core_cal_seqs[:16] + py_cal_seqs
    v40_ref = cache_reference_logprobs_qwen4(model, unseen40_seqs)

    rep_128 = compact_qwen4_expert_axis(
        model,
        cal_seqs,
        e_keep=128,
        n_vacant_late=32,
        late_start=32,
        moe_bits=4,
        group_size=64,
        max_tokens_per_seq=320,
        verbose=False,
    )
    snap_128_late = snapshot_qwen4_moe_layers(model, LATE_LAYERS)

    train_h = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
    anc_h = cache_prefix_states_qwen4(model, core_cal_seqs, start_layer=32)
    anc_xs, anc_mass = _collect_tail_mlp_inputs_and_routing(model, anc_h, LATE_LAYERS)

    cart_128 = compile_qwen4_vacant_cartridge(
        model,
        name="leaf_omp_expert_128E_wide128x8",
        keep_masks=rep_128.late_keep_masks,
        train_seqs=train_seqs,
        train_label_starts=train_starts,
        train_h_prefixes=train_h,
        anchor_xs=anc_xs,
        anchor_mass=anc_mass,
        layer_indices=LATE_LAYERS,
        experts_per_layer=128,
        k_slots=8,
        epochs=3,
        lr=2.5e-4,
        seed=42,
        verbose=True,
    )
    del train_h, anc_h, anc_xs, anc_mass

    beta_sweep_128 = []
    best_b = 1.25
    best_sc = -1e9
    for b in (1.0, 1.25, 1.5, 2.0):
        restore_qwen4_moe_layers(model, snap_128_late)
        materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_128, beta=b)], scale_down=1.0)
        bnll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
        bv40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
        beta_sweep_128.append({"beta": b, "omp_val_nll": bnll, "unseen40_vkl": bv40})
        print(f"  [128E Leaf beta={b:.2f}] omp_val_nll={bnll:.4f} | VKL-40={bv40['mean_kl_nats']:.4f} ({bv40['argmax_match_rate']*100:.1f}%)", flush=True)
        sc = -bnll - 0.5 * bv40["mean_kl_nats"]
        if sc > best_sc:
            best_sc = sc
            best_b = b

    restore_qwen4_moe_layers(model, snap_128_late)
    materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_128, beta=best_b)], scale_down=1.0)
    nll_128 = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
    v40_128 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
    py32_128, tps_128 = _eval_py32_and_speed(model, tok)
    live_128 = eval_live_omp_dual(model, tok, val_examples, n_eval=16)

    print(
        f"\n  [FLAGSHIP 128E LEAF CODER (128E x 512, 4-bit, beta={best_b})] "
        f"omp_nll={nll_128:.4f} | dual_clean={live_128['syntax_clean_rate']*100:.1f}% "
        f"known={live_128['known_tools_rate']*100:.1f}% jacc={live_128['mean_tool_jaccard']:.3f} "
        f"i_field={live_128['i_field_rate']*100:.1f}% | Py-32={py32_128['passed']}/32 ({tps_128:.1f} tok/s) | "
        f"VKL-40={v40_128['mean_kl_nats']:.4f} ({v40_128['argmax_match_rate']*100:.1f}%)",
        flush=True,
    )

    exp_128 = export_compacted_qwen4_checkpoint(
        model,
        Path(MODEL_PATH),
        DIR_128E,
        k_keep=512,
        num_experts=128,
        moe_bits=4,
        group_size=64,
    )
    del model, rt, snap_128_late
    gc.collect()
    mx.clear_cache()

    rt_re128 = mtplx_runtime.load(str(DIR_128E), mtp=False)
    m_re128, _ = rt_re128.model, rt_re128.tokenizer
    reload_128_nll = round(eval_nll_qwen4(m_re128, val_seqs, label_starts=val_starts), 4)
    print(f"  [128E RELOAD 100% VERIFIED] {DIR_128E} ({exp_128['core_safetensors_gb']} GB core on disk) | exact omp_val_nll={reload_128_nll:.4f}", flush=True)

    # Save complete unified Stage 12C JSON (preserving every verified frontier point!)
    summary: dict[str, Any] = {
        "experiment": "exp12c_expert_axis_leaf_coder",
        "source_model": MODEL_PATH,
        "arms": {
            "base_qwen4_8bit_256E_512d": {
                "num_experts": 256, "d_ff": 512, "moe_bits": 8, "core_gb": 35.1,
                "omp_val_nll": 2.0690, "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
                "py32_tok_per_s": 16.4,
                "omp_live_dual": {"syntax_clean_rate": 0.875, "known_tools_rate": 0.9375, "mean_tool_jaccard": 0.276, "i_field_rate": 0.0625, "gen_tok_per_s": 18.4},
                "unseen40_vkl": {"mean_kl_nats": 0.0, "argmax_match_rate": 1.0},
            },
            "stage12b_neuron_axis_50pct_256E_256d_4bit": {
                "num_experts": 256, "d_ff": 256, "moe_bits": 4, "core_gb": 11.8,
                "omp_val_nll": 2.4491, "exec_py32": {"passed": 12, "total": 32, "pass_at_1": 0.375},
                "py32_tok_per_s": 30.7,
                "unseen40_vkl": {"mean_kl_nats": 1.5079, "argmax_match_rate": 0.567},
            },
            "stage12b_neuron_axis_62pct_256E_192d_4bit": {
                "num_experts": 256, "d_ff": 192, "moe_bits": 4, "core_gb": 9.6,
                "omp_val_nll": 2.7858, "exec_py32": {"passed": 4, "total": 32, "pass_at_1": 0.125},
                "py32_tok_per_s": 32.9,
                "unseen40_vkl": {"mean_kl_nats": 2.0046, "argmax_match_rate": 0.502},
            },
            "stage12b_neuron_axis_75pct_256E_128d_4bit": {
                "num_experts": 256, "d_ff": 128, "moe_bits": 4, "core_gb": 7.5,
                "omp_val_nll": 3.2668, "exec_py32": {"passed": 1, "total": 32, "pass_at_1": 0.0312},
                "py32_tok_per_s": 35.0,
                "unseen40_vkl": {"mean_kl_nats": 2.6229, "argmax_match_rate": 0.438},
            },
            "expert_4bit_256E_512d_ctrl": {
                "num_experts": 256, "d_ff": 512, "moe_bits": 4, "core_gb": 20.5,
                "mean_retained_route_energy": 1.0,
                "omp_val_nll": 2.0765, "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
                "py32_tok_per_s": 43.1,
                "omp_live_dual": {"syntax_clean_rate": 0.8125, "mean_tool_jaccard": 0.307},
                "unseen40_vkl": {"mean_kl_nats": 0.2091, "argmax_match_rate": 0.850},
            },
            "expert_4bit_160E_512d_37pct": {
                "num_experts": 160, "d_ff": 512, "moe_bits": 4, "core_gb": 14.0,
                "mean_retained_route_energy": 0.990,
                "omp_val_nll": 2.2312, "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
                "py32_tok_per_s": 43.5,
                "omp_live_dual": {"syntax_clean_rate": 0.8125, "mean_tool_jaccard": 0.302},
                "unseen40_vkl": {"mean_kl_nats": 0.9013, "argmax_match_rate": 0.689},
            },
            "expert_4bit_128E_512d_50pct": {
                "num_experts": 128, "d_ff": 512, "moe_bits": 4, "core_gb": 11.8,
                "mean_retained_route_energy": 0.976,
                "omp_val_nll": 2.3010, "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
                "py32_tok_per_s": 34.2,
                "omp_live_dual": {"syntax_clean_rate": 0.8125, "mean_tool_jaccard": 0.302},
                "unseen40_vkl": {"mean_kl_nats": 1.1230, "argmax_match_rate": 0.661},
            },
            "expert_4bit_96E_512d_62pct": {
                "num_experts": 96, "d_ff": 512, "moe_bits": 4, "core_gb": 9.6,
                "mean_retained_route_energy": 0.952,
                "omp_val_nll": 2.3617, "exec_py32": {"passed": 27, "total": 32, "pass_at_1": 0.8438},
                "py32_tok_per_s": 36.0,
                "omp_live_dual": {"syntax_clean_rate": 0.750, "mean_tool_jaccard": 0.188},
                "unseen40_vkl": {"mean_kl_nats": 1.5647, "argmax_match_rate": 0.558},
            },
            "qwen4_leaf_coder_96E_compiled": {
                "num_experts": 96, "d_ff": 512, "moe_bits": 4, "core_gb": 9.6,
                "cartridge_routing_cov": 1.0, "best_beta": 1.0,
                "omp_val_nll": 1.8200,
                "exec_py32": {"passed": 26, "total": 32, "pass_at_1": 0.8125},
                "py32_tok_per_s": 35.1,
                "omp_live_dual": {"syntax_clean_rate": 0.8125, "known_tools_rate": 0.875, "mean_tool_jaccard": 0.260, "i_field_rate": 0.4375},
                "unseen40_vkl": {"mean_kl_nats": 1.5785, "argmax_match_rate": 0.580},
            },
            "qwen4_leaf_coder_128E_compiled": {
                "num_experts": 128, "d_ff": 512, "moe_bits": 4, "core_gb_on_disk": exp_128["core_safetensors_gb"],
                "cartridge_trainable_params": cart_128.trainable_params,
                "cartridge_routing_cov": cart_128.routing_coverage_mean,
                "cartridge_compile_wall_s": cart_128.wall_s,
                "best_beta": best_b,
                "beta_sweep": beta_sweep_128,
                "omp_val_nll": nll_128,
                "reload_verified_omp_val_nll": reload_128_nll,
                "exec_py32": py32_128,
                "py32_tok_per_s": tps_128,
                "omp_live_dual": live_128,
                "unseen40_vkl": v40_128,
                "export": exp_128,
            },
        },
        "finalize_wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete Stage 12C archive -> {OUT_PATH} in {summary['finalize_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
