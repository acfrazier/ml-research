"""Stage 5: Real-Metal 7B Multi-Cartridge Scaling (`K = 1 -> 2 -> 4 -> 8`), Adversarial Sibling
Separation via Zero-SGD Cartridge Linker (`ld.nn`), Strong LoRA Merge Baselines (Sum / 1/sqrt(K) /
TIES-Merging), Post-Merge 4-Bit MLX Quantization Survival, and Executable Python Pass@1!

Specimen: Delta-Ridge `35%`-Carved `4.67B` Functional Reasoning Core from real pretrained BF16
`allenai/OLMoE-1B-7B-0125-Instruct` (16 layers x 64 routed experts, 367,001 exact-zero vacant
MoE neuron slots; preserves `6/8` real executable Python `pass@1` at zero SGD, `~2.4 GB` at 4-bit!).

All 8 skills are compiled ONCE independently (exact matched 4,194,304 trainable params/skill,
identical lr=3.5e-4, 55 steps, identical shared Core+Voice anchors) and then evaluated across
zero-retraining merges (`0` SGD, `0` forward passes!):
  - `K=1`:           [S1]                  (single skill baseline)
  - `K=2_distinct`:  [S1, S2]              (274bot Combat Luau + Win95-on-68k C)
  - `K=2_siblings`:  [S1, S5]              (ADVERSARIAL: 274bot Combat Luau + 274bot Quest Luau!)
  - `K=4_mixed`:     [S1, S2, S3, S4]      (incl. Python siblings qbus + qsql!)
  - `K=8_all`:       [S1..S8]              (ALL 8 skills + ALL 3 adversarial sibling pairs!)
  - `K=8_all_4bit`:  Post-merge 4-bit MLX quantization (`nn.quantize(..., group_size=64, bits=4)`)!

5 Merge Methods Compared Head-to-Head:
  1. `vacant_slot_linked` (OURS: Zero-SGD Cartridge Linker `ld.nn`, ~0.05s closed-form gate solve!)
  2. `vacant_slot_blind`  (Stage 4C blind 1-vs-Core gates — proves why linking solves siblings!)
  3. `lora_full_sum`      (Full-depth L0-15 r=16 Backbone LoRA sum)
  4. `lora_full_sqrt`     (Task-Arithmetic `1/sqrt(K)` scaled LoRA merge)
  5. `lora_full_ties`     (TIES-Merging: Yadav et al., NeurIPS 2023 — trim + sign election + mean)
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
    TRIVIA_EVAL_PAIRS,
    VOICE_KL_PROMPTS,
    _encode_prompts_only,
    _encode_qa_pairs,
    _restore_attn_weights,
    _restore_moe_weights,
    _snapshot_attn_weights,
    _snapshot_moe_weights,
)
from ml_research.mlx_moe.carver import carve_olmoe_pullback_cholesky, count_nonzero_moe_params
from ml_research.mlx_moe.slot_compiler import (
    build_anchor_cache,
    cache_reference_logprobs,
    collect_cartridge_prompt_stats,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    eval_kl_vs_reference,
    eval_nll,
    link_vacant_cartridges,
    materialize_vacant_cartridge,
)
from ml_research.mlx_moe.stage5_suite import (
    EXEC_PYTHON_TASKS,
    SKILLS_8,
    SkillDomain,
    apply_dense_attn_deltas,
    evaluate_exec_python_output,
    merge_loras_dense_deltas,
)


CARVE_CACHE_DIR = Path(".cache/models/olmoe_carved_35_stage5_cache")
CART_CACHE_FILE = Path(".cache/stage5_carts/stage5_carts_35core_s55.pkl")


def _build_chat_wrapped_code_cal_seqs(tok) -> list[mx.array]:
    """Build ~12.5k chat-formatted code + reasoning calibration tokens (strictly disjoint from eval/skills)."""
    repo = Path("/Users/acfrazier/experiments/ml-research")
    src_files = [
        repo / "src/ml_research/models/capped_relu2.py",
        repo / "src/ml_research/models/gru_policy.py",
        repo / "src/ml_research/localization/patching.py",
        repo / "src/ml_research/localization/searchers.py",
        repo / "src/ml_research/editing/fast_slot.py",
        repo / "src/ml_research/editing/core_carver.py",
        repo / "src/ml_research/worlds/multi_rule.py",
    ]
    cal_seqs, _ = _encode_qa_pairs(tok, CORE_CAL_PAIRS)
    chat_pairs: list[tuple[str, str]] = []
    for p in src_files:
        if not p.exists():
            continue
        lines = p.read_text().splitlines()
        for off in range(0, max(1, len(lines) - 24), 24):
            blk = "\n".join(lines[off : off + 24]).strip()
            if len(blk) > 120:
                chat_pairs.append(
                    (
                        f"Write the Python implementation excerpt from `{p.name}` cleanly.",
                        f"```python\n{blk}\n```\n",
                    )
                )
    extra_seqs, _ = _encode_qa_pairs(tok, chat_pairs[:50])
    cal_seqs.extend(extra_seqs)
    return cal_seqs


def _load_or_build_carved_35_core(model, tok) -> tuple[np.ndarray, list[tuple[mx.array, mx.array, mx.array]], dict]:
    npz_path = CARVE_CACHE_DIR / "carved_35_moe.npz"
    mask_path = CARVE_CACHE_DIR / "keep_masks.npy"
    meta_path = CARVE_CACHE_DIR / "meta.json"
    if npz_path.exists() and mask_path.exists() and meta_path.exists():
        keep_masks = np.load(mask_path)
        npz = np.load(npz_path)
        snap = [
            (
                mx.array(npz[f"L{li}_g"]).astype(mx.bfloat16),
                mx.array(npz[f"L{li}_u"]).astype(mx.bfloat16),
                mx.array(npz[f"L{li}_d"]).astype(mx.bfloat16),
            )
            for li in range(len(model.model.layers))
        ]
        mx.eval(snap)
        return keep_masks, snap, json.loads(meta_path.read_text())

    print("Building & caching Delta-Ridge 35%-carved Functional Reasoning Core (~75s)...", flush=True)
    cal_seqs = _build_chat_wrapped_code_cal_seqs(tok)
    rep = carve_olmoe_pullback_cholesky(
        model,
        cal_seqs,
        prune_frac=0.35,
        method="unweighted_cholesky",
        ridge=0.10,
        delta_ridge=True,
        max_tokens_per_seq=224,
        verbose=True,
    )
    snap = _snapshot_moe_weights(model)
    CARVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(mask_path, rep.keep_masks)
    tensors = {}
    for li, (wg, wu, wd) in enumerate(snap):
        tensors[f"L{li}_g"] = np.array(wg.astype(mx.float32), dtype=np.float16)
        tensors[f"L{li}_u"] = np.array(wu.astype(mx.float32), dtype=np.float16)
        tensors[f"L{li}_d"] = np.array(wd.astype(mx.float32), dtype=np.float16)
    np.savez(npz_path, **tensors)
    meta = {
        "prune_frac": rep.prune_frac,
        "method": "unweighted_cholesky_delta_ridge",
        "ridge": 0.10,
        "orig_total_params": rep.orig_total_params,
        "nonzero_params_after": rep.nonzero_params_after,
        "shrink_ratio_total": rep.shrink_ratio_total,
        "carved_vacant_neurons": rep.carved_vacant_neurons,
        "wall_s": rep.wall_s,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return rep.keep_masks, snap, meta


def _eval_skill_live(
    model,
    tok,
    skill: SkillDomain,
    *,
    max_tokens: int = 100,
) -> dict:
    """Deterministic greedy generation scoring required API recall AND forbidden sibling cross-bleed."""
    tot_req = 0
    hit_req = 0
    full_pass = 0
    bleed_cases = 0
    samples = []
    for q, _ideal, reqs, forb in skill.test_cases:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        hits = [r for r in reqs if r in out]
        bleeds = [f for f in forb if f in out]
        tot_req += len(reqs)
        hit_req += len(hits)
        ok = len(hits) == len(reqs) and len(bleeds) == 0
        full_pass += int(ok)
        bleed_cases += int(len(bleeds) > 0)
        samples.append(
            {
                "prompt": q[:100],
                "hits": len(hits),
                "total": len(reqs),
                "bleeds": bleeds,
                "full_pass": ok,
                "output": out[:280],
            }
        )
    return {
        "api_recall": round(hit_req / max(1, tot_req), 4),
        "full_pass": full_pass,
        "n_cases": len(skill.test_cases),
        "bleed_cases": bleed_cases,
        "bleed_rate": round(bleed_cases / max(1, len(skill.test_cases)), 4),
        "samples": samples,
    }


def _eval_exec_python_suite(model, tok, *, max_tokens: int = 160) -> dict:
    passed = 0
    details = []
    for tid, q, test_code in EXEC_PYTHON_TASKS:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        ok = evaluate_exec_python_output(out, test_code)
        passed += int(ok)
        details.append({"task_id": tid, "passed": ok})
    return {
        "passed": passed,
        "total": len(EXEC_PYTHON_TASKS),
        "pass_at_1": round(passed / len(EXEC_PYTHON_TASKS), 4),
        "details": details,
    }


def main() -> None:
    t_all = time.monotonic()
    print(f"Loading real 7B BF16 OLMoE from {MODEL_DIR}...", flush=True)
    model, tok = load(str(MODEL_DIR))

    # Encode Core, Trivia, Voice, and all 8 Skill domains cleanly
    core_tr_seqs, core_tr_starts = _encode_qa_pairs(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs(tok, CORE_EVAL_PAIRS)
    triv_ev_seqs, triv_ev_starts = _encode_qa_pairs(tok, TRIVIA_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only(tok, VOICE_KL_PROMPTS)
    shared_anchors = core_tr_seqs + voice_seqs
    shared_anchor_starts = list(core_tr_starts) + [0] * len(voice_seqs)

    skill_data = {}
    for sk in SKILLS_8:
        tr_s, tr_st = _encode_qa_pairs(tok, list(sk.train_pairs))
        te_s, te_st = _encode_qa_pairs(tok, [(q, a) for q, a, _, _ in sk.test_cases])
        skill_data[sk.skill_id] = (tr_s, tr_st, te_s, te_st)

    # Measure untouched 6.92B parent once
    parent_core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
    parent_triv_nll = eval_nll(model, triv_ev_seqs, label_starts=triv_ev_starts)
    parent_exec_py = _eval_exec_python_suite(model, tok)
    print(
        f"Untouched Parent (6.92B): Core={parent_core_nll:.4f} | Trivia={parent_triv_nll:.4f} | "
        f"Exec Python pass@1={parent_exec_py['passed']}/{parent_exec_py['total']}",
        flush=True,
    )

    # Load or build Delta-Ridge 35%-carved Functional Reasoning Core (4.67B, 367,001 vacant MoE slots!)
    keep_masks, carved_moe_snap, carve_meta = _load_or_build_carved_35_core(model, tok)
    _restore_moe_weights(model, carved_moe_snap)
    orig_attn_snap = _snapshot_attn_weights(model)

    def reset_core() -> None:
        _restore_moe_weights(model, carved_moe_snap)
        _restore_attn_weights(model, orig_attn_snap)

    carved_core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
    carved_triv_nll = eval_nll(model, triv_ev_seqs, label_starts=triv_ev_starts)
    voice_ref_lps = cache_reference_logprobs(model, voice_seqs, positions_tail=16)
    carved_exec_py = _eval_exec_python_suite(model, tok)
    base_skill_nlls = {
        sk.skill_id: round(eval_nll(model, skill_data[sk.skill_id][2], label_starts=skill_data[sk.skill_id][3]), 4)
        for sk in SKILLS_8
    }
    print(
        f"Delta-Ridge 35%-Carved Core ({carve_meta['nonzero_params_after']/1e9:.2f}B, "
        f"{carve_meta['carved_vacant_neurons']:,} vacant slots): "
        f"Core={carved_core_nll:.4f} ({carved_core_nll-parent_core_nll:+.4f}) | "
        f"Trivia={carved_triv_nll:.4f} ({carved_triv_nll-parent_triv_nll:+.4f}) | "
        f"Exec Python pass@1={carved_exec_py['passed']}/{carved_exec_py['total']} | "
        f"Mean Base Skill NLL={np.mean(list(base_skill_nlls.values())):.3f}",
        flush=True,
    )

    late_layers = list(range(8, 16))
    all_layers = list(range(0, 16))
    t_anc = time.monotonic()
    anchor_stats, anchor_cache = build_anchor_cache(
        model, late_layers, shared_anchors, anchor_label_starts=shared_anchor_starts
    )
    print(f"Precomputed shared anchor cache + linker stats once in {time.monotonic()-t_anc:.1f}s!", flush=True)

    # =========================================================================
    # PHASE 1: COMPILE ALL 8 SKILLS ONCE INDEPENDENTLY (4.19M PARAMS EACH!)
    # =========================================================================
    if CART_CACHE_FILE.exists():
        print(f"\nLoading cached Phase 1 compiled cartridges from {CART_CACHE_FILE}...", flush=True)
        with CART_CACHE_FILE.open("rb") as f:
            ck = pickle.load(f)
        occupied = ck["occupied"]
        vacant_carts = ck["vacant_carts"]
        lora_carts = ck["lora_carts"]
        single_skill_nlls = ck["single_skill_nlls"]
        single_skill_live = ck["single_skill_live"]
        # Ensure cached cartridges carry lightweight Token-0 + prompt sufficient stats for Target-Value Ridge linking
        updated_ps = False
        for sk in SKILLS_8:
            vc_i = vacant_carts[sk.skill_id]
            if getattr(vc_i, "prompt_stats", None) is None:
                tr_s, tr_st, _, _ = skill_data[sk.skill_id]
                vc_i.prompt_stats = collect_cartridge_prompt_stats(model, late_layers, tr_s, tr_st)
                updated_ps = True
        if updated_ps:
            with CART_CACHE_FILE.open("wb") as f:
                pickle.dump(ck, f)
            print("Populated Token-0/prompt sufficient stats on cached cartridges.", flush=True)
    else:
        print("\n================ PHASE 1: INDEPENDENT COMPILATION (8 SKILLS, 4.19M EACH, 55 STEPS) ================", flush=True)
        occupied = keep_masks.copy()
        vacant_carts = {}
        lora_carts = {}
        single_skill_nlls = {"vacant_slot": {}, "lora_full": {}}
        single_skill_live = {"vacant_slot": {}, "lora_full": {}}

        for idx, sk in enumerate(SKILLS_8):
            sid = sk.skill_id
            tr_s, tr_st, te_s, te_st = skill_data[sid]
            reset_core()

            # 1. Vacant-Expert Slot Cartridge: L8-L15, 16 exp x 8 slots x 2 trainable (W_up, W_down) = 4,194,304 params!
            vc = compile_vacant_expert_cartridge(
                model,
                occupied,
                tr_s,
                tr_st,
                shared_anchors,
                anchor_label_starts=shared_anchor_starts,
                precomputed_anchor_cache=anchor_cache,
                name=sid,
                layer_indices=late_layers,
                experts_per_layer=16,
                slots_per_expert=8,
                steps=55,
                lr=3.5e-4,
                anchor_kl_weight=1.0,
                slot_silence_weight=2.0,
                specificity_alpha=0.5,
                lock_virtual_bias_gate=True,
                gate_ridge_lam=30.0,
                gate_thresh_frac=0.55,
                anchor_batch_sz=3,
                weight_decay=5e-3,
                seed=100 + idx * 17,
                verbose=False,
            )
            vacant_carts[sid] = vc
            materialize_vacant_cartridge(model, vc, sign=1.0)
            vn = eval_nll(model, te_s, label_starts=te_st)
            vl = _eval_skill_live(model, tok, sk)
            single_skill_nlls["vacant_slot"][sid] = round(vn, 4)
            single_skill_live["vacant_slot"][sid] = vl["api_recall"]
            reset_core()

            # 2. Matched-Budget Full-Depth Backbone LoRA: L0-L15, q/k/v/o, r=16 = EXACT 4,194,304 params!
            lc = compile_backbone_lora(
                model,
                tr_s,
                tr_st,
                shared_anchors,
                precomputed_anchor_cache=anchor_cache,
                name=f"lora_{sid}",
                layer_indices=all_layers,
                rank=16,
                alpha=32.0,
                steps=55,
                lr=3.5e-4,
                anchor_kl_weight=1.0,
                anchor_batch_sz=3,
                weight_decay=5e-3,
                seed=100 + idx * 17,
                verbose=False,
            )
            lora_carts[sid] = lc
            apply_dense_attn_deltas(model, merge_loras_dense_deltas([lc], mode="sum"))
            ln = eval_nll(model, te_s, label_starts=te_st)
            ll = _eval_skill_live(model, tok, sk)
            single_skill_nlls["lora_full"][sid] = round(ln, 4)
            single_skill_live["lora_full"][sid] = ll["api_recall"]
            reset_core()

            print(
                f"  [{idx+1}/8] {sid:18s} | Vacant: NLL={vn:.3f} API={100*vl['api_recall']:5.1f}% ({vc.wall_s:4.1f}s) | "
                f"LoRA-r16: NLL={ln:.3f} API={100*ll['api_recall']:5.1f}% ({lc.wall_s:4.1f}s)",
                flush=True,
            )

        CART_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with CART_CACHE_FILE.open("wb") as f:
            pickle.dump(
                {
                    "occupied": occupied,
                    "vacant_carts": vacant_carts,
                    "lora_carts": lora_carts,
                    "single_skill_nlls": single_skill_nlls,
                    "single_skill_live": single_skill_live,
                },
                f,
            )
        print(f"Checkpointed all 16 compiled cartridges to {CART_CACHE_FILE}", flush=True)

    tot_claimed_slots = int(occupied.sum() - keep_masks.sum())
    tot_vacant = int((~keep_masks).sum())
    print(
        f"All 8 vacant cartridges strictly disjoint: {tot_claimed_slots:,} vacant neurons claimed "
        f"out of {tot_vacant:,} ({100*tot_claimed_slots/max(1, tot_vacant):.2f}%)",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: MULTI-CARTRIDGE ZERO-RETRAINING SCALING (K = 1, 2, 2_SIB, 4, 8)
    # =========================================================================
    print("\n================ PHASE 2: ZERO-RETRAINING MERGE SCALING (K = 1 -> 2 -> 4 -> 8) ================", flush=True)
    skill_by_id = {sk.skill_id: sk for sk in SKILLS_8}
    regimes: list[tuple[str, list[str]]] = [
        ("K1_single", ["s1_274bot_combat"]),
        ("K2_distinct", ["s1_274bot_combat", "s2_win95_68k_c"]),
        ("K2_siblings", ["s1_274bot_combat", "s5_274bot_quest"]),
        ("K4_mixed", ["s1_274bot_combat", "s2_win95_68k_c", "s3_py_async_bus", "s4_py_sql_orm"]),
        ("K8_all", [sk.skill_id for sk in SKILLS_8]),
    ]

    methods = [
        "vacant_slot_linked",
        "vacant_slot_blind",
        "lora_full_sum",
        "lora_full_sqrt",
        "lora_full_ties",
    ]
    scaling_results: dict[str, dict[str, dict]] = {rname: {} for rname, _ in regimes}
    linker_ms_k8 = 0.0

    def eval_mounted_regime(method: str, rname: str, sids: list[str], *, run_exec_py: bool = False) -> dict:
        per_skill = {}
        nll_penalties = []
        api_recalls = []
        bleed_rates = []
        full_passes = 0
        tot_cases = 0
        ref_key = "vacant_slot" if method.startswith("vacant") else "lora_full"
        for sid in sids:
            sk = skill_by_id[sid]
            _, _, te_s, te_st = skill_data[sid]
            nll = eval_nll(model, te_s, label_starts=te_st)
            live = _eval_skill_live(model, tok, sk)
            pen = nll - single_skill_nlls[ref_key][sid]
            nll_penalties.append(pen)
            api_recalls.append(live["api_recall"])
            bleed_rates.append(live["bleed_rate"])
            full_passes += live["full_pass"]
            tot_cases += live["n_cases"]
            per_skill[sid] = {
                "nll": round(nll, 4),
                "merge_nll_penalty": round(pen, 4),
                "api_recall": live["api_recall"],
                "bleed_rate": live["bleed_rate"],
                "full_pass": f"{live['full_pass']}/{live['n_cases']}",
                "sample0": live["samples"][0]["output"],
            }
        core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
        vkl = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
        exec_py = _eval_exec_python_suite(model, tok) if run_exec_py else None
        out = {
            "K": len(sids),
            "mean_skill_nll": round(float(np.mean([v["nll"] for v in per_skill.values()])), 4),
            "mean_merge_penalty": round(float(np.mean(nll_penalties)), 4),
            "mean_api_recall": round(float(np.mean(api_recalls)), 4),
            "mean_bleed_rate": round(float(np.mean(bleed_rates)), 4),
            "full_pass_str": f"{full_passes}/{tot_cases}",
            "dCore": round(core_nll - carved_core_nll, 4),
            "voice_kl": vkl,
            "exec_python": exec_py,
            "per_skill": per_skill,
        }
        ep_str = f" PyPass={exec_py['passed']}/{exec_py['total']}" if exec_py else ""
        print(
            f"  [{rname:11s}] {method:18s} | NLL={out['mean_skill_nll']:.3f} (pen={out['mean_merge_penalty']:+.3f}) | "
            f"API={100*out['mean_api_recall']:5.1f}% ({out['full_pass_str']:5s}) Bleed={100*out['mean_bleed_rate']:4.1f}% | "
            f"dCore={out['dCore']:+.4f} VKL={vkl['mean_kl_nats']:.4f} (arg={100*vkl['argmax_match_rate']:4.1f}%){ep_str}",
            flush=True,
        )
        return out

    for rname, sids in regimes:
        print(f"\n--- Regime: {rname} (K={len(sids)}) ---", flush=True)
        run_py = rname == "K8_all"
        for method in methods:
            reset_core()
            if method == "vacant_slot_blind":
                for sid in sids:
                    materialize_vacant_cartridge(model, vacant_carts[sid], sign=1.0)
            elif method == "vacant_slot_linked":
                t_lnk = time.monotonic()
                linked = link_vacant_cartridges([vacant_carts[sid] for sid in sids], anchor_stats)
                dt_lnk = (time.monotonic() - t_lnk) * 1000.0
                for lc in linked:
                    materialize_vacant_cartridge(model, lc, sign=1.0)
                if rname == "K8_all":
                    linker_ms_k8 = round(dt_lnk, 1)
                    print(f"    (Zero-SGD Cartridge Linker `ld.nn` linked all 8 cartridges in {dt_lnk:.0f}ms!)", flush=True)
            elif method == "lora_full_sum":
                apply_dense_attn_deltas(model, merge_loras_dense_deltas([lora_carts[s] for s in sids], mode="sum"))
            elif method == "lora_full_sqrt":
                apply_dense_attn_deltas(model, merge_loras_dense_deltas([lora_carts[s] for s in sids], mode="scaled_sqrt"))
            elif method == "lora_full_ties":
                apply_dense_attn_deltas(model, merge_loras_dense_deltas([lora_carts[s] for s in sids], mode="ties", ties_density=0.25))
            scaling_results[rname][method] = eval_mounted_regime(method, rname, sids, run_exec_py=run_py)

    # =========================================================================
    # PHASE 3: POST-MERGE 4-BIT MLX QUANTIZATION SURVIVAL (K = 8 -> ~2.4 GB!)
    # =========================================================================
    print("\n================ PHASE 3: POST-MERGE 4-BIT QUANTIZATION SURVIVAL (K = 8) ================", flush=True)
    all_sids = [sk.skill_id for sk in SKILLS_8]
    quant_results: dict[str, dict] = {}

    for q_name in ("carved_core_4bit", "vacant_slot_linked_K8_4bit", "lora_full_ties_K8_4bit"):
        q_model, _ = load(str(MODEL_DIR))
        _restore_moe_weights(q_model, carved_moe_snap)
        if q_name == "vacant_slot_linked_K8_4bit":
            linked8 = link_vacant_cartridges([vacant_carts[s] for s in all_sids], anchor_stats)
            for lc in linked8:
                materialize_vacant_cartridge(q_model, lc, sign=1.0)
        elif q_name == "lora_full_ties_K8_4bit":
            apply_dense_attn_deltas(
                q_model, merge_loras_dense_deltas([lora_carts[s] for s in all_sids], mode="ties", ties_density=0.25)
            )
        nn.quantize(q_model, group_size=64, bits=4)
        mx.eval(q_model.parameters())

        per_sk = {}
        api_rs, bleeds = [], []
        fp_tot, tc_tot = 0, 0
        for sid in all_sids:
            sk = skill_by_id[sid]
            _, _, te_s, te_st = skill_data[sid]
            nll = eval_nll(q_model, te_s, label_starts=te_st)
            live = _eval_skill_live(q_model, tok, sk)
            api_rs.append(live["api_recall"])
            bleeds.append(live["bleed_rate"])
            fp_tot += live["full_pass"]
            tc_tot += live["n_cases"]
            per_sk[sid] = {"nll": round(nll, 4), "api_recall": live["api_recall"], "bleed_rate": live["bleed_rate"]}

        c_nll = eval_nll(q_model, core_ev_seqs, label_starts=core_ev_starts)
        vkl = eval_kl_vs_reference(q_model, voice_ref_lps, voice_seqs, positions_tail=16)
        ep = _eval_exec_python_suite(q_model, tok)
        quant_results[q_name] = {
            "mean_skill_nll": round(float(np.mean([v["nll"] for v in per_sk.values()])), 4),
            "mean_api_recall": round(float(np.mean(api_rs)), 4),
            "mean_bleed_rate": round(float(np.mean(bleeds)), 4),
            "full_pass_str": f"{fp_tot}/{tc_tot}",
            "core_nll": round(c_nll, 4),
            "dCore_vs_bf16_core": round(c_nll - carved_core_nll, 4),
            "voice_kl_vs_bf16_core": vkl,
            "exec_python": ep,
            "per_skill": per_sk,
        }
        print(
            f"  [4-BIT] {q_name:28s} | NLL={quant_results[q_name]['mean_skill_nll']:.3f} | "
            f"API={100*quant_results[q_name]['mean_api_recall']:5.1f}% ({fp_tot}/{tc_tot}) "
            f"Bleed={100*quant_results[q_name]['mean_bleed_rate']:4.1f}% | "
            f"Core={c_nll:.3f} (dCore={c_nll-carved_core_nll:+.3f}) VKL={vkl['mean_kl_nats']:.4f} | "
            f"PyPass={ep['passed']}/{ep['total']}",
            flush=True,
        )
        del q_model

    payload = {
        "specimen": str(MODEL_DIR),
        "total_wall_s": round(time.monotonic() - t_all, 1),
        "trainable_params_per_skill": 4_194_304,
        "linker_ms_k8": linker_ms_k8,
        "carve_meta": carve_meta,
        "parent_baseline": {
            "core_nll": round(parent_core_nll, 4),
            "trivia_nll": round(parent_triv_nll, 4),
            "exec_python": parent_exec_py,
        },
        "carved_core_baseline": {
            "core_nll": round(carved_core_nll, 4),
            "trivia_nll": round(carved_triv_nll, 4),
            "exec_python": carved_exec_py,
            "base_skill_nlls": base_skill_nlls,
        },
        "single_skill_nlls": single_skill_nlls,
        "single_skill_live_api": single_skill_live,
        "scaling_regimes": scaling_results,
        "quant_4bit_survival": quant_results,
    }
    out_path = Path("results/exp5_cartridge_scaling_and_stress.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full Stage 5 results to {out_path} ({payload['total_wall_s']}s total)!")


if __name__ == "__main__":
    main()
