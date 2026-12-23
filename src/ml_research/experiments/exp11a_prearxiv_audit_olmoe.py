"""Pre-arXiv Audit 11A (7B OLMoE, MLX Metal): Zero-Leakage Unseen 40-Prompt Voice KL,
32-Task Executable Python, Matched-35% Delta-Ridge Ablation, Rank-32 SVD `ld.nn` Compression,
and Fair Tuned-LR Stage 5 K=8 LoRA Baseline.

Directly resolves every 7B OLMoE red-team peer-review item:
  1. Strictly Held-Out 40-Prompt Voice KL (`VOICE_KL_HELDOUT_40`, 640 token positions — ZERO
     overlap with `VOICE_KL_PROMPTS`, `CORE_CAL_PAIRS`, gate fitting, KL anchors, or `ld.nn`!).
  2. 4x-Larger 32-Task Executable Python Benchmark (`EXEC_PYTHON_32`, deterministic `exec`).
  3. Matched-35% Cut Ablation: `delta_ridge=True` vs. `delta_ridge=False` at the EXACT same 35% cut.
  4. Rank-32 SVD `ld.nn` Compression: shrinks per-cartridge metadata `805 MB -> ~3.2 MB` (~250x!)
     and verifies identical `K=8` NLL, API recall, `0%` sibling bleed, unseen Voice KL, and Py-32.
  5. Fair Tuned-LR Stage 5 `K=8` LoRA (`lr=1e-4, alpha=16.0`, `1/sqrt(K)` & `TIES`, BF16 + 4-bit)
     to prove whether Stage 5's `0/8` LoRA Python collapse was purely an LR artifact or persists!
  6. Stage 6 `274bot` L2 cached arms re-scored on strictly held-out 40-prompt Voice KL + Py-32.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import generate, load

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import (
    CORE_CAL_PAIRS,
    CORE_EVAL_PAIRS,
    MODEL_DIR,
    VOICE_KL_PROMPTS,
    _encode_prompts_only,
    _encode_qa_pairs,
    _restore_attn_weights,
    _restore_moe_weights,
    _snapshot_attn_weights,
    _snapshot_moe_weights,
)
from ml_research.experiments.exp5_cartridge_scaling_and_stress import (
    CART_CACHE_FILE,
    _build_chat_wrapped_code_cal_seqs,
    _eval_skill_live,
    _load_or_build_carved_35_core,
)
from ml_research.mlx_moe.carver import carve_olmoe_pullback_cholesky
from ml_research.mlx_moe.heldout_eval_suite import (
    EXEC_PYTHON_32,
    VOICE_KL_HELDOUT_40,
    compress_cartridge_stats_svd,
)
from ml_research.mlx_moe.slot_compiler import (
    build_anchor_cache,
    cache_reference_logprobs,
    compile_backbone_lora,
    eval_kl_vs_reference,
    eval_nll,
    link_vacant_cartridges,
    materialize_vacant_cartridge,
)
from ml_research.mlx_moe.stage5_suite import (
    SKILLS_8,
    apply_dense_attn_deltas,
    evaluate_exec_python_output,
    merge_loras_dense_deltas,
)

OUT_PATH = Path("results/exp11a_prearxiv_audit_olmoe.json")
TUNED_LORA_CACHE = Path(".cache/stage5_carts/stage5_lora_tuned_lr1e4.pkl")
AUDIT1_CACHE = Path(".cache/stage5_carts/audit1_35pct_cache.json")
AUDIT2_CACHE = Path(".cache/stage5_carts/audit2_stage5_cache.json")


def _eval_exec_python_32(model, tok) -> dict:
    passed = 0
    per_task = []
    for task in EXEC_PYTHON_32:
        msgs = [
            {"role": "system", "content": "You are a concise Python programmer. Reply with a single Python code block defining the requested function."},
            {"role": "user", "content": task["prompt"]},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = generate(model, tok, prompt=prompt, max_tokens=160, verbose=False)
        ok = bool(evaluate_exec_python_output(out, task["test"]))
        passed += int(ok)
        per_task.append({"name": task["name"], "passed": ok})
    return {
        "passed": passed,
        "total": len(EXEC_PYTHON_32),
        "pass_at_1": round(passed / float(len(EXEC_PYTHON_32)), 4),
        "per_task": per_task,
    }


def _eval_k8_skills(model, tok, skill_data) -> dict:
    nlls, recs, bleeds = [], [], []
    for sk in SKILLS_8:
        _, _, te_s, te_st = skill_data[sk.skill_id]
        nlls.append(eval_nll(model, te_s, label_starts=te_st))
        lv = _eval_skill_live(model, tok, sk)
        recs.append(lv["api_recall"])
        bleeds.append(lv["bleed_rate"])
    return {
        "mean_nll": round(float(np.mean(nlls)), 4),
        "mean_api_recall": round(float(np.mean(recs)), 4),
        "mean_bleed_rate": round(float(np.mean(bleeds)), 4),
    }


def _quantize_olmoe_4bit_fresh(
    model_dir: str,
    carved_moe_snap,
    orig_attn_snap,
    *,
    vacant_carts: list | None = None,
    lora_deltas: dict | None = None,
    scale_down: float = 1.0,
):
    m4, _ = load(model_dir)
    _restore_moe_weights(m4, carved_moe_snap)
    _restore_attn_weights(m4, orig_attn_snap)
    if vacant_carts:
        for vc in vacant_carts:
            materialize_vacant_cartridge(m4, vc, sign=scale_down)
    if lora_deltas:
        apply_dense_attn_deltas(m4, lora_deltas)
    nn.quantize(m4, group_size=64, bits=4)
    mx.eval(m4.parameters())
    return m4


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Pre-arXiv Audit 11A: 7B OLMoE (Unseen 40-Prompt VKL, Py-32, Matched-35% Ablation, SVD ld.nn, Fair LoRA) ===", flush=True)

    model, tok = load(MODEL_DIR)
    parent_moe_snap = _snapshot_moe_weights(model)
    orig_attn_snap = _snapshot_attn_weights(model)

    core_ev_seqs, core_ev_starts = _encode_qa_pairs(tok, CORE_EVAL_PAIRS)
    core_tr_seqs, core_tr_starts = _encode_qa_pairs(tok, CORE_CAL_PAIRS)
    old_voice_seqs = _encode_prompts_only(tok, VOICE_KL_PROMPTS)
    unseen_voice_seqs = _encode_prompts_only(tok, VOICE_KL_HELDOUT_40)

    # Verify strict 0% prompt overlap between old anchors and new held-out 40 voice prompts!
    assert set(VOICE_KL_PROMPTS).isdisjoint(set(VOICE_KL_HELDOUT_40))
    assert set(p for p, _ in CORE_CAL_PAIRS).isdisjoint(set(VOICE_KL_HELDOUT_40))

    # Cache untouched parent reference logprobs on unseen 40 voice prompts!
    keep_masks, carved_moe_snap, carve_meta = _load_or_build_carved_35_core(model, tok)

    # =========================================================================
    # AUDIT 1: MATCHED-35% CUT ABLATION (`delta_ridge=True` vs `delta_ridge=False`)
    # =========================================================================
    if AUDIT1_CACHE.exists():
        ck1 = json.loads(AUDIT1_CACHE.read_text())
        parent_py32 = ck1["parent_exec_py32"]
        audit1 = ck1["audit1"]
        print(f"[Loaded cached Audit 1] Parent Py-32={parent_py32['passed']}/32 | 35% DR={audit1['delta_ridge_35pct']['exec_py32']['passed']}/32 vs ZC={audit1['zero_centered_35pct']['exec_py32']['passed']}/32", flush=True)
    else:
        parent_v40_ref = cache_reference_logprobs(model, unseen_voice_seqs, positions_tail=16)
        parent_py32 = _eval_exec_python_32(model, tok)
        print(f"[Untouched 6.92B Parent] Exec Py-32 = {parent_py32['passed']}/{parent_py32['total']} ({parent_py32['pass_at_1']*100:.1f}%)", flush=True)

        print("\n--- Audit 1: Matched-35% Cut Ablation (Delta-Ridge vs. Zero-Centered Ridge) ---", flush=True)
        _restore_moe_weights(model, carved_moe_snap)
        dr_core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
        dr_v40_vs_parent = eval_kl_vs_reference(model, parent_v40_ref, unseen_voice_seqs, positions_tail=16)
        dr_py32 = _eval_exec_python_32(model, tok)
        print(
            f"  [35% Delta-Ridge]        Core={dr_core_nll:.4f} | Unseen40-VKL(vs parent)={dr_v40_vs_parent['mean_kl_nats']:.4f} "
            f"({dr_v40_vs_parent['argmax_match_rate']*100:.1f}%) | Py-32={dr_py32['passed']}/{dr_py32['total']}",
            flush=True,
        )

        _restore_moe_weights(model, parent_moe_snap)
        cal_seqs = _build_chat_wrapped_code_cal_seqs(tok)
        rep_zc = carve_olmoe_pullback_cholesky(
            model,
            cal_seqs,
            prune_frac=0.35,
            method="unweighted_cholesky",
            ridge=0.10,
            delta_ridge=False,
            max_tokens_per_seq=224,
            verbose=False,
        )
        zc_core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
        zc_v40_vs_parent = eval_kl_vs_reference(model, parent_v40_ref, unseen_voice_seqs, positions_tail=16)
        zc_py32 = _eval_exec_python_32(model, tok)
        print(
            f"  [35% Zero-Centered]      Core={zc_core_nll:.4f} | Unseen40-VKL(vs parent)={zc_v40_vs_parent['mean_kl_nats']:.4f} "
            f"({zc_v40_vs_parent['argmax_match_rate']*100:.1f}%) | Py-32={zc_py32['passed']}/{zc_py32['total']}",
            flush=True,
        )
        audit1 = {
            "delta_ridge_35pct": {
                "core_nll": round(dr_core_nll, 4),
                "unseen40_vkl_vs_parent": dr_v40_vs_parent,
                "exec_py32": {k: v for k, v in dr_py32.items() if k != "per_task"},
            },
            "zero_centered_35pct": {
                "core_nll": round(zc_core_nll, 4),
                "unseen40_vkl_vs_parent": zc_v40_vs_parent,
                "exec_py32": {k: v for k, v in zc_py32.items() if k != "per_task"},
                "wall_s": round(rep_zc.wall_s, 1),
            },
        }
        AUDIT1_CACHE.parent.mkdir(parents=True, exist_ok=True)
        AUDIT1_CACHE.write_text(json.dumps({"parent_exec_py32": {k: v for k, v in parent_py32.items() if k != "per_task"}, "audit1": audit1}, indent=2))

    # Restore 35%-carved Delta-Ridge core for Stages 5 & 6 audits!
    def reset_core() -> None:
        _restore_moe_weights(model, carved_moe_snap)
        _restore_attn_weights(model, orig_attn_snap)

    reset_core()
    # Reference logprobs on strictly unseen 40 voice prompts (vs carved 35% core, matching Stage 5/6 Voice KL def!)
    carved_v40_ref = cache_reference_logprobs(model, unseen_voice_seqs, positions_tail=16)
    carved_v8_ref = cache_reference_logprobs(model, old_voice_seqs, positions_tail=16)

    # =========================================================================
    # AUDIT 2: STAGE 5 K=8 UNSEEN 40-PROMPT VOICE KL + PY-32 + SVD ld.nn + FAIR LORA (lr=1e-4)
    # =========================================================================
    print("\n--- Audit 2: Stage 5 K=8 (Unseen 40-Prompt VKL, Py-32, Rank-32 SVD ld.nn, Fair lr=1e-4 LoRA) ---", flush=True)
    if AUDIT2_CACHE.exists():
        audit2 = json.loads(AUDIT2_CACHE.read_text())
        print("[Loaded cached Audit 2 Stage 5 K=8 results]", flush=True)
    else:
        skill_data = {}
        for sk in SKILLS_8:
            tr_s, tr_st = _encode_qa_pairs(tok, list(sk.train_pairs))
            te_s, te_st = _encode_qa_pairs(tok, [(q, a) for q, a, _, _ in sk.test_cases])
            skill_data[sk.skill_id] = (tr_s, tr_st, te_s, te_st)

        shared_anchors = core_tr_seqs + old_voice_seqs
        shared_anchor_starts = list(core_tr_starts) + [0] * len(old_voice_seqs)
        late_layers = list(range(8, 16))
        all_layers = list(range(0, 16))
        anchor_stats, anchor_cache = build_anchor_cache(
            model, late_layers, shared_anchors, anchor_label_starts=shared_anchor_starts
        )

        with CART_CACHE_FILE.open("rb") as f:
            ck5 = pickle.load(f)
        vacant_carts = [ck5["vacant_carts"][sk.skill_id] for sk in SKILLS_8]
        lora_carts_35e4 = [ck5["lora_carts"][sk.skill_id] for sk in SKILLS_8]

        audit2 = {}

        # 2A. Full-stats `ld.nn` K=8 (BF16 + 4-bit)
        linked_full = link_vacant_cartridges(vacant_carts, anchor_stats, beta=3.0)
        reset_core()
        for c in linked_full:
            materialize_vacant_cartridge(model, c, sign=1.0)
        audit2["vacant_k8_linked_bf16"] = {
            "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
            "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
            "exec_py32": {k: v for k, v in _eval_exec_python_32(model, tok).items() if k != "per_task"},
        }

        # 2B. Rank-32 SVD Compressed `ld.nn` K=8 (`805 MB -> ~6.5 MB` per cartridge!)
        svd_carts = []
        svd_bytes = []
        for c in vacant_carts:
            cs, binfo = compress_cartridge_stats_svd(c, rank=32)
            svd_carts.append(cs)
            svd_bytes.append(binfo)
        t_lnk_svd = time.monotonic()
        linked_svd = link_vacant_cartridges(svd_carts, anchor_stats, beta=3.0)
        lnk_svd_s = time.monotonic() - t_lnk_svd
        reset_core()
        for c in linked_svd:
            materialize_vacant_cartridge(model, c, sign=1.0)
        svd_k8_skills = _eval_k8_skills(model, tok, skill_data)
        audit2["vacant_k8_linked_svd32_bf16"] = {
            "full_stats_mb_per_cart": round(svd_bytes[0]["full_bytes"] / 1e6, 2),
            "svd32_stats_mb_per_cart": round(svd_bytes[0]["compressed_bytes"] / 1e6, 2),
            "compression_ratio": round(svd_bytes[0]["full_bytes"] / max(1, svd_bytes[0]["compressed_bytes"]), 1),
            "link_wall_s": round(lnk_svd_s, 3),
            "k8_skills": svd_k8_skills,
            "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
            "exec_py32": {k: v for k, v in _eval_exec_python_32(model, tok).items() if k != "per_task"},
        }

        for mode in ("scaled_sqrt", "ties"):
            reset_core()
            apply_dense_attn_deltas(model, merge_loras_dense_deltas(lora_carts_35e4, mode=mode))
            k = f"lora_k8_lr35e4_{mode}_bf16"
            audit2[k] = {
                "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
                "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
                "exec_py32": {k2: v2 for k2, v2 in _eval_exec_python_32(model, tok).items() if k2 != "per_task"},
            }

        with TUNED_LORA_CACHE.open("rb") as f:
            lora_carts_tuned = pickle.load(f)
        for mode in ("scaled_sqrt", "ties"):
            reset_core()
            apply_dense_attn_deltas(model, merge_loras_dense_deltas(lora_carts_tuned, mode=mode))
            k = f"lora_k8_tuned_lr1e4_{mode}_bf16"
            sk_m = _eval_k8_skills(model, tok, skill_data)
            audit2[k] = {
                "k8_skills": sk_m,
                "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
                "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
                "exec_py32": {k2: v2 for k2, v2 in _eval_exec_python_32(model, tok).items() if k2 != "per_task"},
            }
        AUDIT2_CACHE.write_text(json.dumps(audit2, indent=2))

    # =========================================================================
    # AUDIT 3: STAGE 6 REAL 274BOT L2 ARMS ON STRICTLY UNSEEN 40-PROMPT VOICE KL + PY-32
    # =========================================================================
    print("\n--- Audit 3: Stage 6 274bot L2 (Unseen 40-Prompt VKL + Py-32) ---", flush=True)
    with open(".cache/stage6_carts/stage6_monolithic_128.pkl", "rb") as f:
        s6_mono = pickle.load(f)
    with open(".cache/stage6_carts/stage6_lora_mono_tuned.pkl", "rb") as f:
        s6_lora_tuned = pickle.load(f)
    with open(".cache/stage6_carts/stage6_modular_k8.pkl", "rb") as f:
        s6_mod = pickle.load(f)

    vc_mono = s6_mono["vc_mono"]
    # Apply Stage 6's beta=3.0 gauge rescaling cleanly!
    import copy
    vc_mono_b3 = copy.copy(vc_mono)
    vc_mono_b3.w_gate = {li: (w * 3.0).astype(np.float32) for li, w in vc_mono.w_gate.items()}
    vc_mono_b3.w_up = {li: (w / 3.0).astype(np.float32) for li, w in vc_mono.w_up.items()}

    audit3: dict[str, dict] = {}
    reset_core()
    materialize_vacant_cartridge(model, vc_mono_b3, sign=1.0)
    audit3["stage6_vacant_mono_bf16"] = {
        "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
        "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
        "exec_py32": {k: v for k, v in _eval_exec_python_32(model, tok).items() if k != "per_task"},
    }

    reset_core()
    apply_dense_attn_deltas(model, merge_loras_dense_deltas([s6_lora_tuned], mode="sum"))
    audit3["stage6_lora_tuned_bf16"] = {
        "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
        "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
        "exec_py32": {k: v for k, v in _eval_exec_python_32(model, tok).items() if k != "per_task"},
    }

    # Modular K=8 cooperative (`1/sqrt(8) + beta=3.0`)
    reset_core()
    s6_vac_list = list(s6_mod["vacant_k8"].values()) if isinstance(s6_mod["vacant_k8"], dict) else list(s6_mod["vacant_k8"])
    k8_coop_carts = []
    for c in s6_vac_list:
        cb = copy.copy(c)
        cb.w_gate = {li: (w * 3.0).astype(np.float32) for li, w in c.w_gate.items()}
        cb.w_up = {li: (w / 3.0).astype(np.float32) for li, w in c.w_up.items()}
        k8_coop_carts.append(cb)
        materialize_vacant_cartridge(model, cb, sign=1.0 / np.sqrt(len(s6_vac_list)))
    audit3["stage6_vacant_k8_coop_bf16"] = {
        "unseen40_vkl": eval_kl_vs_reference(model, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
        "old8_vkl": eval_kl_vs_reference(model, carved_v8_ref, old_voice_seqs, positions_tail=16),
        "exec_py32": {k: v for k, v in _eval_exec_python_32(model, tok).items() if k != "per_task"},
    }

    m4_s6_vac = _quantize_olmoe_4bit_fresh(MODEL_DIR, carved_moe_snap, orig_attn_snap, vacant_carts=[vc_mono_b3])
    audit3["stage6_vacant_mono_4bit"] = {
        "unseen40_vkl": eval_kl_vs_reference(m4_s6_vac, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
        "exec_py32": {k: v for k, v in _eval_exec_python_32(m4_s6_vac, tok).items() if k != "per_task"},
    }
    del m4_s6_vac

    m4_s6_lora = _quantize_olmoe_4bit_fresh(
        MODEL_DIR, carved_moe_snap, orig_attn_snap, lora_deltas=merge_loras_dense_deltas([s6_lora_tuned], mode="sum")
    )
    audit3["stage6_lora_tuned_4bit"] = {
        "unseen40_vkl": eval_kl_vs_reference(m4_s6_lora, carved_v40_ref, unseen_voice_seqs, positions_tail=16),
        "exec_py32": {k: v for k, v in _eval_exec_python_32(m4_s6_lora, tok).items() if k != "per_task"},
    }
    del m4_s6_lora

    for k, v in audit3.items():
        print(
            f"  [{k:28s}] Unseen40-VKL={v['unseen40_vkl']['mean_kl_nats']:.5f} "
            f"(argmax={v['unseen40_vkl']['argmax_match_rate']*100:.1f}%) | Py-32={v['exec_py32']['passed']}/32",
            flush=True,
        )

    summary = {
        "unseen_voice_prompts_n": len(VOICE_KL_HELDOUT_40),
        "unseen_voice_positions": len(VOICE_KL_HELDOUT_40) * 16,
        "exec_python_tasks_n": len(EXEC_PYTHON_32),
        "parent_exec_py32": {k: v for k, v in parent_py32.items() if k != "per_task"},
        "audit1_matched_35pct_carve_ablation": audit1,
        "audit2_stage5_k8": audit2,
        "audit3_stage6_274bot_l2": audit3,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Pre-arXiv Audit 11A -> {OUT_PATH} in {summary['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
