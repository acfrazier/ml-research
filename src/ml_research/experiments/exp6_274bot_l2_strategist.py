"""Stage 6: Real-World 274bot L2 Strategist — 160 Real-VM-Verified Luau v2 Scripts on Carved 7B MoE.

Builds and benchmarks a deployable 274bot L2 Strategist directly on top of the Delta-Ridge
35%-carved `4.67B` Functional Reasoning Core (`allenai/OLMoE-1B-7B-0125-Instruct`, `367,001`
vacant MoE neuron slots, `6/8` executable Python `pass@1`, `~2.4 GB` at 4-bit) using our
160-script real-VM-verified 274bot Luau API v2 corpus (`128` train + `32` strictly held-out test
across 8 domains covering all 73 registered `api.*` members).

Every generated held-out script is graded by 274bot's REAL Rust 4-tier sandbox verifier
(`crates/script-luau/examples/verify_luau_corpus`):
  - Tier 1: Zero-VM `manifest { apiVersion = 2, ... }` parser acceptance
  - Tier 2: Real `mlua` Luau sandbox bytecode compilation & load
  - Tier 3: Multi-tick synthetic game-world execution (0 runtime errors, 0 `onPaint` errors, clean `onStop`)
  - Tier 4: Static `api.*` surface audit (0 hallucinated members) + expected API/native behavior match

Arms Compared Head-to-Head (all raw outputs & Rust receipts archived in `results/stage6_274bot_l2/`):
  1. `base_carved_35`               — Untouched 35%-carved 4.67B core (zero-shot baseline)
  2. `vacant_monolithic`            — Single L2 Vacant-Expert Cartridge (128 train, L8-15, 24x16 = 12.58M params)
  3. `lora_monolithic`              — Matched-Budget Full-Depth Backbone LoRA (128 train, L0-15 r=48 = 12.58M params)
  4. `vacant_modular_k8_linked`     — 8 Independent Domain Sub-Cartridges (16 train each, 4.19M) linked via Zero-SGD `ld.nn`
  5. `lora_modular_k8_sqrt`         — 8 Independent Domain LoRAs (r=16, 4.19M) merged via `1/sqrt(K)` Task Arithmetic
  6. `lora_modular_k8_ties`         — 8 Independent Domain LoRAs (r=16, 4.19M) merged via NeurIPS'23 TIES-Merging
  7. `vacant_monolithic_4bit`       — Post-merge 4-bit MLX quantization (`~2.4 GB`) of monolithic L2 Strategist
  8. `vacant_modular_k8_linked_4bit`— Post-merge 4-bit MLX quantization (`~2.4 GB`) of modular `ld.nn` L2 Strategist
"""

from __future__ import annotations

from dataclasses import replace
import json
import pickle
import subprocess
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
    _eval_exec_python_suite,
    _load_or_build_carved_35_core,
)
from ml_research.mlx_moe.slot_compiler import (
    VacantExpertCartridge,
    build_anchor_cache,
    cache_reference_logprobs,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    eval_kl_vs_reference,
    eval_nll,
    link_vacant_cartridges,
    materialize_vacant_cartridge,
)
from ml_research.mlx_moe.stage5_suite import (
    apply_dense_attn_deltas,
    merge_loras_dense_deltas,
)


DATA_DIR = Path("/Users/acfrazier/experiments/ml-research/data/274bot_luau_l2")
OUT_DIR = Path("/Users/acfrazier/experiments/ml-research/results/stage6_274bot_l2")
CART_CACHE_DIR = Path("/Users/acfrazier/experiments/ml-research/.cache/stage6_carts")
VERIFIER_BIN = Path(
    "/Volumes/dev-scratch-2/274bot-worktrees/dev/target/debug/examples/verify_luau_corpus"
)

DOMAINS = [
    "d1_neural_combat",
    "d2_scripted_combat",
    "d3_gathering_skilling",
    "d4_banking_economy",
    "d5_navigation_world",
    "d6_team_squads",
    "d7_quests_hud_telemetry",
    "d8_l2_macro_strategist",
]

SYSTEM_PROMPT = (
    "You are the 274bot L2 Strategist. Output a complete, runnable 274bot Luau API v2 script "
    "starting with `manifest { apiVersion = 2, ... }` and returning `{ tick = function(api: Api) ... end }`."
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _format_prompt(tok, user_prompt: str) -> str:
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def _encode_luau_pairs(tok, rows: list[dict], *, max_seq_tokens: int = 1664) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    for r in rows:
        p_txt = _format_prompt(tok, r["prompt"])
        full_txt = p_txt + r["code"].rstrip() + "\n" + (tok.eos_token or "")
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(full_txt, add_special_tokens=False)[:max_seq_tokens]
        seqs.append(mx.array(f_ids, dtype=mx.int32))
        starts.append(min(len(p_ids), max(1, len(f_ids) - 2)))
    return seqs, starts


def _apply_beta_gauge_single(cart: VacantExpertCartridge, beta: float = 3.0) -> VacantExpertCartridge:
    """Apply exact zero-retraining SwiGLU beta-gauge rescaling (`w_gate *= beta`, `w_up /= beta`)."""
    new_wg = {li: (wg * np.float32(beta)).astype(wg.dtype) for li, wg in cart.w_gate.items()}
    new_wu = {li: (wu / np.float32(beta)).astype(wu.dtype) for li, wu in cart.w_up.items()}
    return replace(cart, name=f"{cart.name}_beta{beta:g}", w_gate=new_wg, w_up=new_wu)


def _extract_luau_code(raw: str) -> str:
    txt = raw.strip()
    if "```" in txt:
        idx = txt.find("```")
        after = txt[idx + 3 :]
        nl = after.find("\n")
        body = after[nl + 1 :] if nl >= 0 else after
        end = body.find("```")
        if end >= 0:
            return body[:end].strip()
        return body.strip()
    return txt


def _eval_arm_full(
    arm_name: str,
    model,
    tok,
    test_rows: list[dict],
    test_seqs: list[mx.array],
    test_starts: list[int],
    core_ev_seqs: list[mx.array],
    core_ev_starts: list[int],
    voice_seqs: list[mx.array],
    voice_ref_lps: list[mx.array],
    *,
    max_gen_tokens: int = 1450,
) -> dict:
    """Evaluate one arm across held-out NLL, real Rust 4-tier VM verification, Core NLL, Voice KL, and Exec Python."""
    arm_dir = OUT_DIR / "arms" / arm_name
    cached_metrics = arm_dir / "metrics.json"
    if cached_metrics.exists():
        m = json.loads(cached_metrics.read_text(encoding="utf-8"))
        rs = m["rust_vm"]
        n = max(1, rs["total"])
        print(
            f"  [CACHED] {arm_name:30s} | NLL={m['heldout_luau_nll']:.3f} | "
            f"T1={rs['tier1_manifest_pass']}/{n} T2={rs['tier2_compile_pass']}/{n} "
            f"T3={rs['tier3_exec_pass']}/{n} T4={rs['tier4_full_pass']}/{n} "
            f"API_rec={100*rs['mean_expected_api_recall']:5.1f}% Hall={rs['scripts_with_hallucinated_apis']}/{n} | "
            f"Core={m['core_nll']:.3f} VKL={m['voice_kl_nats']:.4f} Py={m['exec_python_passed']}/{m['exec_python_total']}",
            flush=True,
        )
        return m
    t0 = time.monotonic()
    scripts_dir = arm_dir / "generated_scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    luau_nll = eval_nll(model, test_seqs, label_starts=test_starts)
    core_nll = eval_nll(model, core_ev_seqs, label_starts=core_ev_starts)
    voice_kl = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
    exec_py = _eval_exec_python_suite(model, tok)

    # Generate all 32 held-out Luau scripts deterministically (reuse generations.jsonl if already saved!)
    gen_jsonl = arm_dir / "generations.jsonl"
    if gen_jsonl.exists() and len(_load_jsonl(gen_jsonl)) == len(test_rows):
        print(f"    [{arm_name}] reusing existing {len(test_rows)} generations from {gen_jsonl}", flush=True)
    else:
        gen_records: list[dict] = []
        t_gen = time.monotonic()
        for i, r in enumerate(test_rows):
            prompt = _format_prompt(tok, r["prompt"])
            out = generate(model, tok, prompt=prompt, max_tokens=max_gen_tokens, verbose=False)
            code = _extract_luau_code(out)
            rec = {
                "id": r["id"],
                "domain": r["domain"],
                "split": "test",
                "difficulty": r.get("difficulty", "unspecified"),
                "prompt": r["prompt"],
                "raw_output": out,
                "code": code,
                "expected_apis": r.get("expected_apis", []),
                "expected_native_kinds": r.get("expected_native_kinds", []),
            }
            gen_records.append(rec)
            (scripts_dir / f"{r['id']}.luau").write_text(code + "\n", encoding="utf-8")
            if (i + 1) % 8 == 0 or (i + 1) == len(test_rows):
                print(
                    f"    [{arm_name}] generated {i+1}/{len(test_rows)} held-out scripts ({time.monotonic()-t_gen:.1f}s)",
                    flush=True,
                )

        gen_jsonl.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gen_records),
            encoding="utf-8",
        )

    # Grade all 32 generated scripts with 274bot's REAL Rust 4-tier Luau sandbox verifier!
    receipts_path = arm_dir / "rust_receipts.jsonl"
    summary_path = arm_dir / "rust_summary.json"
    subprocess.run(
        [
            str(VERIFIER_BIN),
            "--jsonl",
            str(gen_jsonl),
            "--out",
            str(receipts_path),
            "--summary",
            str(summary_path),
        ],
        check=True,
    )
    receipts = _load_jsonl(receipts_path)
    rs = json.loads(summary_path.read_text(encoding="utf-8"))
    n = max(1, rs["total"])
    mean_exp_api_recall = float(np.mean([r["expected_api_recall"] for r in receipts]))
    mean_used_apis = float(np.mean([len(r["used_apis"]) for r in receipts]))
    mean_hallucinated = float(np.mean([len(r["hallucinated_apis"]) for r in receipts]))

    metrics = {
        "arm": arm_name,
        "heldout_luau_nll": round(luau_nll, 4),
        "core_nll": round(core_nll, 4),
        "voice_kl_nats": voice_kl["mean_kl_nats"],
        "voice_argmax_match": voice_kl["argmax_match_rate"],
        "exec_python_passed": exec_py["passed"],
        "exec_python_total": exec_py["total"],
        "exec_python_pass_at_1": exec_py["pass_at_1"],
        "rust_vm": {
            "total": rs["total"],
            "tier1_manifest_pass": rs["tier1_manifest_pass"],
            "tier1_manifest_rate": round(rs["tier1_manifest_pass"] / n, 4),
            "tier2_compile_pass": rs["tier2_compile_pass"],
            "tier2_compile_rate": round(rs["tier2_compile_pass"] / n, 4),
            "tier3_exec_pass": rs["tier3_exec_pass"],
            "tier3_exec_rate": round(rs["tier3_exec_pass"] / n, 4),
            "tier4_api_static_pass": rs["tier4_api_static_pass"],
            "tier4_api_static_rate": round(rs["tier4_api_static_pass"] / n, 4),
            "tier4_behavior_pass": rs["tier4_behavior_pass"],
            "tier4_full_pass": rs["tier4_full_pass"],
            "tier4_full_rate": round(rs["tier4_full_pass"] / n, 4),
            "scripts_with_hallucinated_apis": rs["scripts_with_hallucinated_apis"],
            "hallucinated_script_rate": round(rs["scripts_with_hallucinated_apis"] / n, 4),
            "mean_expected_api_recall": round(mean_exp_api_recall, 4),
            "mean_valid_apis_per_script": round(mean_used_apis, 2),
            "mean_hallucinated_apis_per_script": round(mean_hallucinated, 2),
            "api_members_covered_in_gen": rs["api_members_covered"],
            "by_domain": rs["by_domain"],
        },
        "eval_wall_s": round(time.monotonic() - t0, 1),
    }
    (arm_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"  ==> {arm_name:30s} | NLL={luau_nll:.3f} | "
        f"T1={rs['tier1_manifest_pass']}/{n} T2={rs['tier2_compile_pass']}/{n} "
        f"T3={rs['tier3_exec_pass']}/{n} T4={rs['tier4_full_pass']}/{n} "
        f"API_rec={100*mean_exp_api_recall:5.1f}% Hall={rs['scripts_with_hallucinated_apis']}/{n} | "
        f"Core={core_nll:.3f} VKL={voice_kl['mean_kl_nats']:.4f} Py={exec_py['passed']}/{exec_py['total']}",
        flush=True,
    )
    return metrics


def main() -> None:
    t_all = time.monotonic()
    assert VERIFIER_BIN.exists(), f"Missing Rust verifier: {VERIFIER_BIN}"
    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    print(
        f"Loaded 274bot_luau_l2 dataset: {len(train_rows)} train + {len(test_rows)} held-out test scripts",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CART_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading BF16 OLMoE-1B-7B from {MODEL_DIR}...", flush=True)
    model, tok = load(str(MODEL_DIR))

    # Shared Core & Voice evaluation + anchor sets (identical to Stage 5!)
    core_tr_seqs, core_tr_starts = _encode_qa_pairs(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs(tok, CORE_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only(tok, VOICE_KL_PROMPTS)
    shared_anchors = core_tr_seqs + voice_seqs
    shared_anchor_starts = list(core_tr_starts) + [0] * len(voice_seqs)

    all_tr_seqs, all_tr_starts = _encode_luau_pairs(tok, train_rows)
    all_te_seqs, all_te_starts = _encode_luau_pairs(tok, test_rows)
    dom_tr: dict[str, tuple[list[mx.array], list[int]]] = {}
    for d in DOMAINS:
        d_rows = [r for r in train_rows if r["domain"] == d]
        dom_tr[d] = _encode_luau_pairs(tok, d_rows)

    # Load Delta-Ridge 35%-carved Functional Reasoning Core (4.67B, 367,001 vacant slots!)
    keep_masks, carved_moe_snap, carve_meta = _load_or_build_carved_35_core(model, tok)
    _restore_moe_weights(model, carved_moe_snap)
    orig_attn_snap = _snapshot_attn_weights(model)

    def reset_core() -> None:
        _restore_moe_weights(model, carved_moe_snap)
        _restore_attn_weights(model, orig_attn_snap)

    voice_ref_lps = cache_reference_logprobs(model, voice_seqs, positions_tail=16)

    late_layers = list(range(8, 16))
    all_layers = list(range(0, 16))
    t_anc = time.monotonic()
    anchor_stats, anchor_cache = build_anchor_cache(
        model, late_layers, shared_anchors, anchor_label_starts=shared_anchor_starts
    )
    print(f"Precomputed shared anchor cache + linker stats in {time.monotonic()-t_anc:.1f}s", flush=True)

    all_metrics: dict[str, dict] = {}

    # -------------------------------------------------------------------------
    # ARM 1: Untouched 35%-carved Core (Zero-Shot Baseline)
    # -------------------------------------------------------------------------
    print("\n=== ARM 1: Zero-Shot Base Carved Core (4.67B) ===", flush=True)
    all_metrics["base_carved_35"] = _eval_arm_full(
        "base_carved_35",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )

    # -------------------------------------------------------------------------
    # PHASE A: Monolithic L2 Strategist (128 train scripts, matched 12.58M params)
    # -------------------------------------------------------------------------
    mono_cache = CART_CACHE_DIR / "stage6_monolithic_128.pkl"
    if mono_cache.exists():
        print(f"\nLoading cached monolithic cartridges from {mono_cache}...", flush=True)
        with mono_cache.open("rb") as f:
            mc = pickle.load(f)
        vc_mono = mc["vc_mono"]
        lc_mono = mc["lc_mono"]
    else:
        print("\n=== PHASE A: Compiling Monolithic L2 Strategist (128 scripts, 12.58M params) ===", flush=True)
        reset_core()
        occ_mono = keep_masks.copy()
        # L8-15 (8 layers) x 24 experts x 16 slots x 2 matrices (W_up, W_down) x D(2048) = 12,582,912 params!
        vc_mono = compile_vacant_expert_cartridge(
            model,
            occ_mono,
            all_tr_seqs,
            all_tr_starts,
            shared_anchors,
            anchor_label_starts=shared_anchor_starts,
            precomputed_anchor_cache=anchor_cache,
            name="274bot_l2_monolithic",
            layer_indices=late_layers,
            experts_per_layer=24,
            slots_per_expert=16,
            steps=160,
            lr=3.5e-4,
            anchor_kl_weight=1.0,
            slot_silence_weight=2.0,
            specificity_alpha=0.5,
            lock_virtual_bias_gate=True,
            gate_ridge_lam=30.0,
            gate_thresh_frac=0.55,
            anchor_batch_sz=3,
            weight_decay=5e-3,
            seed=274,
            verbose=True,
        )
        reset_core()
        # Exact matched budget: L0-15 (16 layers) x 4 attn projs x 2 x 2048 x r(48) = 12,582,912 params!
        lc_mono = compile_backbone_lora(
            model,
            all_tr_seqs,
            all_tr_starts,
            shared_anchors,
            precomputed_anchor_cache=anchor_cache,
            name="lora_274bot_l2_monolithic",
            layer_indices=all_layers,
            rank=48,
            alpha=96.0,
            steps=160,
            lr=3.5e-4,
            anchor_kl_weight=1.0,
            anchor_batch_sz=3,
            weight_decay=5e-3,
            seed=274,
            verbose=True,
        )
        with mono_cache.open("wb") as f:
            pickle.dump({"vc_mono": vc_mono, "lc_mono": lc_mono}, f)

    # Evaluate Monolithic Vacant-Expert Cartridge (with beta=3.0 gauge!)
    print("\n=== ARM 2: Monolithic Vacant-Expert L2 Strategist (beta=3.0, 0 Core Mutated) ===", flush=True)
    reset_core()
    vc_mono_b3 = _apply_beta_gauge_single(vc_mono, beta=3.0)
    materialize_vacant_cartridge(model, vc_mono_b3, sign=1.0)
    all_metrics["vacant_monolithic"] = _eval_arm_full(
        "vacant_monolithic",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )
    all_metrics["vacant_monolithic"]["compile_wall_s"] = round(vc_mono.wall_s, 1)
    all_metrics["vacant_monolithic"]["trainable_params"] = vc_mono.trainable_params

    # Evaluate Monolithic Matched-Budget Full-Depth LoRA (matched LR=3.5e-4 AND fair tuned LR=1e-4, alpha=48!)
    print("\n=== ARM 3a: Monolithic Full-Depth Backbone LoRA (r=48, matched lr=3.5e-4) ===", flush=True)
    reset_core()
    apply_dense_attn_deltas(model, merge_loras_dense_deltas([lc_mono], mode="sum"))
    all_metrics["lora_monolithic_matched_lr"] = _eval_arm_full(
        "lora_monolithic_matched_lr",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )
    all_metrics["lora_monolithic_matched_lr"]["compile_wall_s"] = round(lc_mono.wall_s, 1)
    all_metrics["lora_monolithic_matched_lr"]["trainable_params"] = lc_mono.trainable_params

    tuned_lora_cache = CART_CACHE_DIR / "stage6_lora_mono_tuned.pkl"
    if tuned_lora_cache.exists():
        with tuned_lora_cache.open("rb") as f:
            lc_mono_tuned = pickle.load(f)
    else:
        print("\n=== Compiling Fair Tuned Monolithic Backbone LoRA (r=48, alpha=48, lr=1e-4) ===", flush=True)
        reset_core()
        lc_mono_tuned = compile_backbone_lora(
            model,
            all_tr_seqs,
            all_tr_starts,
            shared_anchors,
            precomputed_anchor_cache=anchor_cache,
            name="lora_274bot_l2_monolithic_tuned",
            layer_indices=all_layers,
            rank=48,
            alpha=48.0,
            steps=160,
            lr=1.0e-4,
            anchor_kl_weight=1.0,
            anchor_batch_sz=3,
            weight_decay=5e-3,
            seed=274,
            verbose=True,
        )
        with tuned_lora_cache.open("wb") as f:
            pickle.dump(lc_mono_tuned, f)

    print("\n=== ARM 3b: Monolithic Full-Depth Backbone LoRA (r=48, fair tuned lr=1e-4) ===", flush=True)
    reset_core()
    apply_dense_attn_deltas(model, merge_loras_dense_deltas([lc_mono_tuned], mode="sum"))
    all_metrics["lora_monolithic_tuned"] = _eval_arm_full(
        "lora_monolithic_tuned",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )
    all_metrics["lora_monolithic_tuned"]["compile_wall_s"] = round(lc_mono_tuned.wall_s, 1)
    all_metrics["lora_monolithic_tuned"]["trainable_params"] = lc_mono_tuned.trainable_params

    # -------------------------------------------------------------------------
    # PHASE B: Modular K=8 Composable 274bot Domain Sub-Cartridges (16 train each)
    # -------------------------------------------------------------------------
    mod_cache = CART_CACHE_DIR / "stage6_modular_k8.pkl"
    if mod_cache.exists():
        print(f"\nLoading cached modular K=8 cartridges from {mod_cache}...", flush=True)
        with mod_cache.open("rb") as f:
            mk = pickle.load(f)
        vacant_k8 = mk["vacant_k8"]
        lora_k8 = mk["lora_k8"]
    else:
        print("\n=== PHASE B: Compiling 8 Independent 274bot Domain Sub-Cartridges (4.19M params each) ===", flush=True)
        occ_k8 = keep_masks.copy()
        vacant_k8: dict[str, VacantExpertCartridge] = {}
        lora_k8: dict = {}
        for idx, dom in enumerate(DOMAINS):
            tr_s, tr_st = dom_tr[dom]
            reset_core()
            vc = compile_vacant_expert_cartridge(
                model,
                occ_k8,
                tr_s,
                tr_st,
                shared_anchors,
                anchor_label_starts=shared_anchor_starts,
                precomputed_anchor_cache=anchor_cache,
                name=dom,
                layer_indices=late_layers,
                experts_per_layer=16,
                slots_per_expert=8,
                steps=75,
                lr=3.5e-4,
                anchor_kl_weight=1.0,
                slot_silence_weight=2.0,
                specificity_alpha=0.5,
                lock_virtual_bias_gate=True,
                gate_ridge_lam=30.0,
                gate_thresh_frac=0.55,
                anchor_batch_sz=3,
                weight_decay=5e-3,
                seed=600 + idx * 19,
                verbose=False,
            )
            vacant_k8[dom] = vc
            reset_core()
            lc = compile_backbone_lora(
                model,
                tr_s,
                tr_st,
                shared_anchors,
                precomputed_anchor_cache=anchor_cache,
                name=f"lora_{dom}",
                layer_indices=all_layers,
                rank=16,
                alpha=16.0,
                steps=75,
                lr=1.5e-4,
                anchor_kl_weight=1.0,
                anchor_batch_sz=3,
                weight_decay=5e-3,
                seed=600 + idx * 19,
                verbose=False,
            )
            lora_k8[dom] = lc
            print(
                f"  [{idx+1}/8] {dom:26s} | Vacant: cov={100*vc.routing_coverage_mean:4.1f}% ({vc.wall_s:.1f}s) | "
                f"LoRA-r16 (lr=1.5e-4): ({lc.wall_s:.1f}s)",
                flush=True,
            )
        with mod_cache.open("wb") as f:
            pickle.dump({"vacant_k8": vacant_k8, "lora_k8": lora_k8}, f)

    # Zero-SGD Cartridge Linker (ld.nn) across all 8 274bot sub-cartridges!
    print("\n=== ARM 4a: Modular K=8 Vacant-Expert L2 Strategist (Zero-SGD ld.nn + beta=3.0) ===", flush=True)
    reset_core()
    t_link = time.monotonic()
    linked_k8 = link_vacant_cartridges(
        [vacant_k8[d] for d in DOMAINS],
        anchor_stats,
        beta=3.0,
        ridge_lam=8.0,
    )
    link_wall_s = round(time.monotonic() - t_link, 2)
    print(f"  Zero-SGD Cartridge Linker `ld.nn` linked all 8 274bot sub-cartridges in {link_wall_s:.2f}s!", flush=True)
    for vc_l in linked_k8:
        materialize_vacant_cartridge(model, vc_l, sign=1.0)
    all_metrics["vacant_modular_k8_linked"] = _eval_arm_full(
        "vacant_modular_k8_linked",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )
    all_metrics["vacant_modular_k8_linked"]["link_wall_s"] = link_wall_s
    all_metrics["vacant_modular_k8_linked"]["compile_wall_s_sum"] = round(
        sum(vacant_k8[d].wall_s for d in DOMAINS), 1
    )

    # Control: Unlinked (blind) Modular K=8 Vacant-Expert
    print("\n=== ARM 4b: Modular K=8 Vacant-Expert (Blind / Unlinked Control) ===", flush=True)
    reset_core()
    for d in DOMAINS:
        materialize_vacant_cartridge(model, vacant_k8[d], sign=1.0)
    all_metrics["vacant_modular_k8_blind"] = _eval_arm_full(
        "vacant_modular_k8_blind",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )

    # Control 2: Cooperative Zero-SGD K=8 Merge (beta=3.0 + 1/sqrt(K) w_down scaling, no mutual repulsion!)
    print("\n=== ARM 4c: Modular K=8 Vacant-Expert (Cooperative 1/sqrt(K) + beta=3.0, 0 SGD) ===", flush=True)
    reset_core()
    inv_sqrt_k = np.float32(1.0 / np.sqrt(len(DOMAINS)))
    coop_k8 = []
    for d in DOMAINS:
        c_b3 = _apply_beta_gauge_single(vacant_k8[d], beta=3.0)
        scaled_wd = {li: (wd * inv_sqrt_k).astype(wd.dtype) for li, wd in c_b3.w_down.items()}
        c_coop = replace(c_b3, name=f"{d}_coop", w_down=scaled_wd)
        coop_k8.append(c_coop)
        materialize_vacant_cartridge(model, c_coop, sign=1.0)
    all_metrics["vacant_modular_k8_coop"] = _eval_arm_full(
        "vacant_modular_k8_coop",
        model,
        tok,
        test_rows,
        all_te_seqs,
        all_te_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
    )

    # Modular K=8 LoRA 1/sqrt(K) and TIES-Merging
    for mode, arm_key in [("scaled_sqrt", "lora_modular_k8_sqrt"), ("ties", "lora_modular_k8_ties")]:
        print(f"\n=== ARM: Modular K=8 LoRA ({mode.upper()}) ===", flush=True)
        reset_core()
        apply_dense_attn_deltas(
            model, merge_loras_dense_deltas([lora_k8[d] for d in DOMAINS], mode=mode)
        )
        all_metrics[arm_key] = _eval_arm_full(
            arm_key,
            model,
            tok,
            test_rows,
            all_te_seqs,
            all_te_starts,
            core_ev_seqs,
            core_ev_starts,
            voice_seqs,
            voice_ref_lps,
        )

    # -------------------------------------------------------------------------
    # PHASE C: Post-Merge 4-Bit MLX Quantization Survival (~2.4 GB Deployable L2!)
    # -------------------------------------------------------------------------
    print("\n=== PHASE C: Post-Merge 4-Bit MLX Quantization Survival (~2.4 GB) ===", flush=True)
    for label, setup_fn in [
        (
            "vacant_monolithic_4bit",
            lambda m: materialize_vacant_cartridge(m, vc_mono_b3, sign=1.0),
        ),
        (
            "vacant_modular_k8_coop_4bit",
            lambda m: [materialize_vacant_cartridge(m, c, sign=1.0) for c in coop_k8],
        ),
        (
            "lora_monolithic_tuned_4bit",
            lambda m: apply_dense_attn_deltas(m, merge_loras_dense_deltas([lc_mono_tuned], mode="sum")),
        ),
    ]:
        # Load fresh model copy for clean 4-bit quantization (nn.quantize mutates layers in-place)
        q_model, _ = load(str(MODEL_DIR))
        _restore_moe_weights(q_model, carved_moe_snap)
        setup_fn(q_model)
        nn.quantize(q_model, group_size=64, bits=4)
        mx.eval(q_model.parameters())
        all_metrics[label] = _eval_arm_full(
            label,
            q_model,
            tok,
            test_rows,
            all_te_seqs,
            all_te_starts,
            core_ev_seqs,
            core_ev_starts,
            voice_seqs,
            voice_ref_lps,
        )
        del q_model
        mx.clear_cache()

    final_report = {
        "experiment": "stage6_274bot_l2_strategist",
        "model": "allenai/OLMoE-1B-7B-0125-Instruct (Delta-Ridge 35%-carved 4.67B core)",
        "carve_meta": carve_meta,
        "dataset": {
            "path": str(DATA_DIR),
            "train_scripts": len(train_rows),
            "test_scripts": len(test_rows),
            "domains": DOMAINS,
        },
        "arms": all_metrics,
        "total_wall_s": round(time.monotonic() - t_all, 1),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(final_report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nDONE! Saved complete Stage 6 report to {OUT_DIR / 'summary.json'} ({final_report['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
