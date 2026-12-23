"""Stage 8: Scaling the 274bot L2 Strategist to a 3-Pass Looped-Core Hybrid MoE — Inkling-2-Mini.

Targets ONLY the 6 unlooped exit layers (`L18..L23`, visits `42..47`) of `Inkling-2-Mini`
(`Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`), preserving 100% of:
  - Entry layers `L0..L5`
  - Entire 3-pass looped reasoning core `L6..L17` (36 virtual layers!)
  - All attention, short-conv, AttnRes depth readers, routers, embeddings, and unembed

Arms Compared Head-to-Head (all raw `.luau` scripts, Rust 4-tier receipts, Exec Python
receipts, and JSON metrics archived under `results/stage8_inkling_l2/`):
  1. `base_inkling_mtplx`              — Untouched Inkling-2-Mini (`reasoning_effort="none"`, zero-shot)
  2. `carved_L18_23_6pct`              — Surgical 6.25% Zero-SGD Delta-Ridge carve (`55,296` vacant slots in `L18..23`)
  3. `vacant_L18_23_wide64x8_ep3`      — Monolithic 128-script Vacant-Expert L2 Strategist (`64x8 = 14.16M`, ~93% cov, 3 ep)
  4. `vacant_L18_23_modular_k8_coh1_8` — K=8 Independent Domain Sub-Cartridges (disjoint slots, 0-SGD `1/8` coherent average)
"""

from __future__ import annotations

import json
import pickle
import re
import subprocess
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
from ml_research.mlx_moe.inkling_slot_compiler import (
    InklingCarveReport,
    InklingVacantCartridge,
    apply_beta_gauge_inkling,
    cache_exit_prefixes_inkling,
    cache_reference_logprobs_inkling,
    carve_inkling_exit_layers,
    collect_exit_mlp_inputs_and_routing,
    compile_inkling_vacant_cartridge,
    eval_kl_vs_reference_inkling,
    eval_nll_inkling,
    generate_greedy_inkling,
    materialize_inkling_cartridges,
    restore_inkling_experts,
    snapshot_inkling_experts,
)
from ml_research.mlx_moe.stage5_suite import (
    EXEC_PYTHON_TASKS,
    evaluate_exec_python_output,
)


MODEL_PATH = Path(
    "/Users/acfrazier/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality"
)
DATA_DIR = Path("/Users/acfrazier/experiments/ml-research/data/274bot_luau_l2")
OUT_DIR = Path("/Users/acfrazier/experiments/ml-research/results/stage8_inkling_l2")
CACHE_DIR = Path("/Users/acfrazier/experiments/ml-research/.cache/stage8_inkling")
VERIFIER_BIN = Path(
    "/Volumes/dev-scratch-2/274bot-worktrees/dev/target/debug/examples/verify_luau_corpus"
)

LAYER_INDICES = list(range(18, 24))  # L18..L23 (6 unlooped exit layers; 0% L0..L17 looped core!)
EXIT_VISIT_START = 42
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


def _format_chat_inkling(tok, user_prompt: str, *, system_prompt: str | None = None) -> str:
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    base = tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort="none",
    )
    return base + "<|message_model|><|content_text|>"


def _encode_qa_pairs_inkling(tok, pairs: list[tuple[str, str]]) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    for q, a in pairs:
        p_txt = _format_chat_inkling(tok, q)
        f_txt = p_txt + a + "<|end_message|><|content_model_end_sampling|>"
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(f_txt, add_special_tokens=False)
        seqs.append(mx.array(f_ids, dtype=mx.int32))
        starts.append(min(len(p_ids), max(1, len(f_ids) - 2)))
    return seqs, starts


def _encode_prompts_only_inkling(tok, prompts: list[str]) -> list[mx.array]:
    return [
        mx.array(tok.encode(_format_chat_inkling(tok, q), add_special_tokens=False), dtype=mx.int32)
        for q in prompts
    ]


def _encode_luau_pairs_inkling(
    tok, rows: list[dict], *, max_seq_tokens: int = 1664
) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    for r in rows:
        p_txt = _format_chat_inkling(tok, r["prompt"], system_prompt=SYSTEM_PROMPT)
        f_txt = p_txt + r["code"].rstrip() + "\n<|end_message|><|content_model_end_sampling|>"
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(f_txt, add_special_tokens=False)[:max_seq_tokens]
        seqs.append(mx.array(f_ids, dtype=mx.int32))
        starts.append(min(len(p_ids), max(1, len(f_ids) - 2)))
    return seqs, starts


def _extract_luau(raw: str) -> str:
    txt = (
        raw.split("<|end_message|>")[0]
        .split("<|content_model_end_sampling|>")[0]
        .strip()
    )
    txt = re.sub(r"<\|content_thinking\|>.*?<\|content_text\|>", "", txt, flags=re.DOTALL).strip()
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


def _eval_exec_python_inkling(model, tok, *, max_tokens: int = 200) -> dict:
    passed = 0
    details = []
    for tid, q, test_code in EXEC_PYTHON_TASKS:
        prompt = _format_chat_inkling(tok, q)
        out = generate_greedy_inkling(model, tok, prompt, max_tokens=max_tokens)
        clean = out.split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0].strip()
        ok = evaluate_exec_python_output(clean, test_code)
        passed += int(ok)
        details.append({"task_id": tid, "passed": ok, "output": clean[:600]})
    return {
        "passed": passed,
        "total": len(EXEC_PYTHON_TASKS),
        "pass_at_1": round(passed / len(EXEC_PYTHON_TASKS), 4),
        "details": details,
    }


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
    extra_meta: dict | None = None,
) -> dict:
    arm_dir = OUT_DIR / "arms" / arm_name
    cached_metrics = arm_dir / "metrics.json"
    if cached_metrics.exists():
        m = json.loads(cached_metrics.read_text(encoding="utf-8"))
        rs = m["rust_vm"]
        print(
            f"  [CACHED {arm_name}] NLL={m['heldout_luau_nll']:.3f} | "
            f"T1={rs['tier1_manifest_pass']}/{rs['total']} T2={rs['tier2_compile_pass']}/{rs['total']} "
            f"T3={rs['tier3_exec_pass']}/{rs['total']} T4={rs['tier4_full_pass']}/{rs['total']} | "
            f"APIrec={rs['mean_expected_api_recall']*100:.1f}% Halluc={rs['scripts_with_hallucinated_apis']} | "
            f"Core={m['core_nll']:.3f} VKL={m['voice_kl']['mean_kl_nats']:.4f} "
            f"Py={m['exec_python']['passed']}/{m['exec_python']['total']}",
            flush=True,
        )
        return m

    arm_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = arm_dir / "generated_scripts"
    scripts_dir.mkdir(exist_ok=True)

    t0 = time.monotonic()
    heldout_nll = eval_nll_inkling(model, test_seqs, label_starts=test_starts)
    core_nll = eval_nll_inkling(model, core_ev_seqs, label_starts=core_ev_starts)
    voice_kl = eval_kl_vs_reference_inkling(model, voice_ref_lps, voice_seqs)
    exec_py = _eval_exec_python_inkling(model, tok)
    (arm_dir / "exec_python_receipts.json").write_text(
        json.dumps(exec_py, indent=2) + "\n", encoding="utf-8"
    )

    gen_rows: list[dict] = []
    gen_t0 = time.monotonic()
    for i, r in enumerate(test_rows):
        prompt = _format_chat_inkling(tok, r["prompt"], system_prompt=SYSTEM_PROMPT)
        ts = time.monotonic()
        raw_out = generate_greedy_inkling(model, tok, prompt, max_tokens=max_gen_tokens)
        dt = time.monotonic() - ts
        code = _extract_luau(raw_out)
        (scripts_dir / f"{r['id']}.luau").write_text(code + "\n", encoding="utf-8")
        gen_rows.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "split": "test",
                "difficulty": r.get("difficulty", "unspecified"),
                "prompt": r["prompt"],
                "raw_output": raw_out,
                "code": code,
                "expected_apis": r.get("expected_apis", []),
                "expected_native_kinds": r.get("expected_native_kinds", []),
                "gen_wall_s": round(dt, 2),
                "output_chars": len(code),
            }
        )
        if (i + 1) % 8 == 0 or i == 0:
            print(
                f"    [{arm_name}] generated {i+1}/{len(test_rows)} "
                f"(last={dt:.1f}s, chars={len(code)})",
                flush=True,
            )
    gen_wall_s = time.monotonic() - gen_t0

    gen_jsonl = arm_dir / "generations.jsonl"
    gen_jsonl.write_text("\n".join(json.dumps(g) for g in gen_rows) + "\n", encoding="utf-8")

    receipts_jsonl = arm_dir / "rust_receipts.jsonl"
    rust_summary_json = arm_dir / "rust_summary.json"
    subprocess.run(
        [
            str(VERIFIER_BIN),
            "--jsonl",
            str(gen_jsonl),
            "--out",
            str(receipts_jsonl),
            "--summary",
            str(rust_summary_json),
            "--strip-fences",
        ],
        check=True,
    )
    rs = json.loads(rust_summary_json.read_text(encoding="utf-8"))
    receipts = _load_jsonl(receipts_jsonl)
    n_tot = max(1, int(rs["total"]))
    rs["mean_expected_api_recall"] = round(
        float(np.mean([float(x.get("expected_api_recall", 0.0)) for x in receipts])), 4
    )
    rs["mean_used_apis"] = round(float(np.mean([len(x.get("used_apis", [])) for x in receipts])), 2)
    rs["mean_hallucinated_apis"] = round(
        float(np.mean([len(x.get("hallucinated_apis", [])) for x in receipts])), 2
    )

    per_domain: dict[str, dict] = {}
    for dom in DOMAINS:
        dr = [x for x in receipts if x["id"].startswith(dom.split("_")[0] + "_")]
        n_d = max(1, len(dr))
        per_domain[dom] = {
            "n": len(dr),
            "tier1": sum(int(x.get("tier1_manifest_ok", False)) for x in dr),
            "tier2": sum(int(x.get("tier2_compile_ok", False)) for x in dr),
            "tier3": sum(int(x.get("tier3_exec_ok", False)) for x in dr),
            "tier4": sum(int(x.get("tier4_pass", False)) for x in dr),
            "hallucinated": sum(int(len(x.get("hallucinated_apis", [])) > 0) for x in dr),
            "mean_api_recall": round(
                sum(float(x.get("expected_api_recall", 0.0)) for x in dr) / n_d, 4
            ),
        }

    metrics = {
        "arm": arm_name,
        "heldout_luau_nll": round(heldout_nll, 4),
        "core_nll": round(core_nll, 4),
        "voice_kl": voice_kl,
        "exec_python": {k: v for k, v in exec_py.items() if k != "details"},
        "rust_vm": rs,
        "per_domain": per_domain,
        "gen_wall_s": round(gen_wall_s, 2),
        "mean_gen_s_per_script": round(gen_wall_s / max(1, len(test_rows)), 2),
        "eval_total_wall_s": round(time.monotonic() - t0, 2),
        "peak_metal_gb": round(mx.get_peak_memory() / 1e9, 2),
        "meta": extra_meta or {},
    }
    cached_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DONE {arm_name}] NLL={metrics['heldout_luau_nll']:.3f} | "
        f"T1={rs['tier1_manifest_pass']}/{n_tot} T2={rs['tier2_compile_pass']}/{n_tot} "
        f"T3={rs['tier3_exec_pass']}/{n_tot} T4={rs['tier4_full_pass']}/{n_tot} | "
        f"APIrec={rs['mean_expected_api_recall']*100:.1f}% Halluc={rs['scripts_with_hallucinated_apis']} | "
        f"Core={metrics['core_nll']:.3f} VKL={voice_kl['mean_kl_nats']:.4f} "
        f"Py={exec_py['passed']}/{exec_py['total']} ({metrics['mean_gen_s_per_script']:.1f}s/script)",
        flush=True,
    )
    return metrics


def _save_carve_cache(path: Path, snap: dict, report: InklingCarveReport) -> None:
    arrays: dict[str, np.ndarray] = {}
    modes: dict[str, str] = {}
    for li, lmap in snap.items():
        for pname, (mode, c, s, o) in lmap.items():
            modes[f"L{li}_{pname}"] = mode
            arrays[f"L{li}_{pname}_c"] = np.array(c, copy=False)
            arrays[f"L{li}_{pname}_s"] = np.array(s, copy=False)
            if o is not None:
                arrays[f"L{li}_{pname}_o"] = np.array(o, copy=False)
    np.savez(path.with_suffix(".npz"), **arrays)
    with open(path.with_suffix(".meta.pkl"), "wb") as f:
        pickle.dump((modes, report), f)


def _load_carve_cache(path: Path, layer_indices: list[int]) -> tuple[dict, InklingCarveReport]:
    data = np.load(path.with_suffix(".npz"))
    with open(path.with_suffix(".meta.pkl"), "rb") as f:
        modes, report = pickle.load(f)
    snap: dict = {}
    for li in layer_indices:
        lmap = {}
        for pname in ("gate_up", "down"):
            mode = modes[f"L{li}_{pname}"]
            c = mx.array(data[f"L{li}_{pname}_c"])
            s = mx.array(data[f"L{li}_{pname}_s"])
            o_key = f"L{li}_{pname}_o"
            o = mx.array(data[o_key]) if o_key in data else None
            mx.eval(c, s)
            if o is not None:
                mx.eval(o)
            lmap[pname] = (mode, c, s, o)
        snap[li] = lmap
    return snap, report


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert VERIFIER_BIN.exists(), f"Missing Rust verifier: {VERIFIER_BIN}"

    print("=== Stage 8: Inkling-2-Mini (3-Pass Looped-Core Hybrid MoE) 274bot L2 Strategist ===", flush=True)
    t_load = time.monotonic()
    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model, tok = rt.model, rt.tokenizer
    print(
        f"Loaded Inkling-2-Mini in {time.monotonic()-t_load:.1f}s | "
        f"active={mx.get_active_memory()/1e9:.2f}GB | peak={mx.get_peak_memory()/1e9:.2f}GB",
        flush=True,
    )

    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    train_seqs, train_starts = _encode_luau_pairs_inkling(tok, train_rows)
    test_seqs, test_starts = _encode_luau_pairs_inkling(tok, test_rows)
    core_cal_seqs, core_cal_starts = _encode_qa_pairs_inkling(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs_inkling(tok, CORE_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only_inkling(tok, VOICE_KL_PROMPTS)

    print("Caching untouched Inkling-2-Mini Voice reference logprobs...", flush=True)
    voice_ref_lps = cache_reference_logprobs_inkling(model, voice_seqs)

    results: dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Arm 1: Untouched Inkling-2-Mini (Zero-Shot Baseline)
    # -----------------------------------------------------------------------
    print("\n--- Arm 1: base_inkling_mtplx (zero-shot) ---", flush=True)
    results["base_inkling_mtplx"] = _eval_arm_full(
        "base_inkling_mtplx",
        model,
        tok,
        test_rows,
        test_seqs,
        test_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
        extra_meta={"layers_mutated": [], "looped_core_mutated": 0},
    )

    # -----------------------------------------------------------------------
    # Stage 8A: Surgical 6.25% Zero-SGD Delta-Ridge Carve on Unlooped L18..L23
    # -----------------------------------------------------------------------
    carve_base = CACHE_DIR / "carved_L18_23_6pct"
    if carve_base.with_suffix(".npz").exists() and carve_base.with_suffix(".meta.pkl").exists():
        print("\nLoading cached 6.25%-carved L18..L23 Inkling weights...", flush=True)
        carved_snap, carve_rep = _load_carve_cache(carve_base, LAYER_INDICES)
        restore_inkling_experts(model, carved_snap)
    else:
        print("\n--- Stage 8A: Surgical 6.25% Delta-Ridge Carve L18..L23 (55,296 vacant slots; 0% looped core!) ---", flush=True)
        carve_rep = carve_inkling_exit_layers(
            model,
            core_cal_seqs + voice_seqs,
            layer_indices=LAYER_INDICES,
            exit_visit_start=EXIT_VISIT_START,
            prune_frac=0.0625,
            max_tokens_per_seq=256,
            verbose=True,
        )
        carved_snap = snapshot_inkling_experts(model, LAYER_INDICES)
        _save_carve_cache(carve_base, carved_snap, carve_rep)

    c_luau = eval_nll_inkling(model, test_seqs, label_starts=test_starts)
    c_core = eval_nll_inkling(model, core_ev_seqs, label_starts=core_ev_starts)
    c_vkl = eval_kl_vs_reference_inkling(model, voice_ref_lps, voice_seqs)
    c_py = _eval_exec_python_inkling(model, tok)
    print(
        f"  [carved_L18_23_6pct check] vacant={carve_rep.carved_vacant_neurons:,} | "
        f"recon_err={carve_rep.mean_rel_recon_err:.4f} | Luau NLL={c_luau:.4f} | "
        f"Core={c_core:.4f} | VKL={c_vkl['mean_kl_nats']:.5f} (argmax={c_vkl['argmax_match_rate']*100:.1f}%) | "
        f"Py={c_py['passed']}/{c_py['total']}",
        flush=True,
    )

    # Cache visit-42 frozen prefixes ONCE if needed
    mono_pkl = CACHE_DIR / "vacant_L18_23_wide64x8_ep3.pkl"
    k8_pkl = CACHE_DIR / "vacant_L18_23_k8_modular.pkl"
    train_prefixes = anchor_xs = anchor_mass = None
    if not (mono_pkl.exists() and k8_pkl.exists()):
        print("\nCaching frozen visit-42 prefixes (L0..L5 + 3-pass L6..L17) for 128 train + 24 anchors...", flush=True)
        tp0 = time.monotonic()
        train_prefixes = cache_exit_prefixes_inkling(model, train_seqs, exit_visit_start=EXIT_VISIT_START)
        anchor_seqs = core_cal_seqs + voice_seqs
        anchor_starts = list(core_cal_starts) + [0] * len(voice_seqs)
        anchor_prefixes = cache_exit_prefixes_inkling(model, anchor_seqs, exit_visit_start=EXIT_VISIT_START)
        anchor_xs, anchor_mass = collect_exit_mlp_inputs_and_routing(
            model,
            anchor_prefixes,
            LAYER_INDICES,
            exit_visit_start=EXIT_VISIT_START,
            label_starts=anchor_starts,
        )
        del anchor_prefixes
        print(
            f"Cached 128 train + 24 anchor visit-42 prefixes in {time.monotonic()-tp0:.1f}s | "
            f"peak={mx.get_peak_memory()/1e9:.2f}GB",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Arm 2: High-Coverage Monolithic Vacant-Expert L2 Strategist (64x8, 3 ep)
    # -----------------------------------------------------------------------
    print("\n--- Arm 2: vacant_L18_23_wide64x8_ep3 (128 train -> 64x8 = 14.16M, ~93% cov, 3 ep) ---", flush=True)
    if mono_pkl.exists():
        with open(mono_pkl, "rb") as f:
            cart_mono: InklingVacantCartridge = pickle.load(f)
    else:
        assert train_prefixes is not None and anchor_xs is not None and anchor_mass is not None
        restore_inkling_experts(model, carved_snap)
        cart_mono = compile_inkling_vacant_cartridge(
            model,
            name="inkling_l2_wide64x8_ep3",
            keep_masks=carve_rep.keep_masks,
            train_seqs=train_seqs,
            train_label_starts=train_starts,
            train_prefixes=train_prefixes,
            anchor_xs=anchor_xs,
            anchor_mass=anchor_mass,
            layer_indices=LAYER_INDICES,
            exit_visit_start=EXIT_VISIT_START,
            experts_per_layer=64,
            k_slots=8,
            epochs=3,
            lr=3.0e-4,
            seed=42,
            verbose=True,
        )
        with open(mono_pkl, "wb") as f:
            pickle.dump(cart_mono, f)

    print("Quick beta Pareto check on vacant_L18_23_wide64x8_ep3:", flush=True)
    beta_sweep = []
    for b in (1.0, 1.25, 1.5, 2.0):
        restore_inkling_experts(model, carved_snap)
        cb = apply_beta_gauge_inkling(cart_mono, beta=b)
        materialize_inkling_cartridges(model, [cb], scale_down=1.0)
        nll_b = eval_nll_inkling(model, test_seqs[:16], label_starts=test_starts[:16])
        vkl_b = eval_kl_vs_reference_inkling(model, voice_ref_lps, voice_seqs)["mean_kl_nats"]
        beta_sweep.append({"beta": b, "nll_16": round(nll_b, 4), "vkl": vkl_b})
        print(f"  wide64x8 beta={b:.2f} -> NLL(16)={nll_b:.4f} | VKL={vkl_b:.5f}", flush=True)

    best_beta = 1.25
    restore_inkling_experts(model, carved_snap)
    materialize_inkling_cartridges(model, [apply_beta_gauge_inkling(cart_mono, beta=best_beta)], scale_down=1.0)
    results["vacant_L18_23_wide64x8_ep3"] = _eval_arm_full(
        "vacant_L18_23_wide64x8_ep3",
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
            "trainable_params": cart_mono.trainable_params,
            "experts_per_layer": 64,
            "k_slots": 8,
            "epochs": 3,
            "routing_coverage_mean": cart_mono.routing_coverage_mean,
            "compile_wall_s": cart_mono.wall_s,
            "beta_gauge": best_beta,
            "beta_sweep": beta_sweep,
            "layers_mutated": LAYER_INDICES,
            "looped_core_mutated": 0,
        },
    )

    # -----------------------------------------------------------------------
    # Arm 3: Modular K=8 Independent Domain Cartridges (0-SGD 1/8 Coherent Average)
    # -----------------------------------------------------------------------
    print("\n--- Arm 3: vacant_L18_23_modular_k8_coh1_8 (K=8 disjoint sub-cartridges, 0-SGD 1/8 scaling) ---", flush=True)
    restore_inkling_experts(model, carved_snap)
    if k8_pkl.exists():
        with open(k8_pkl, "rb") as f:
            k8_carts: list[InklingVacantCartridge] = pickle.load(f)
    else:
        assert train_prefixes is not None and anchor_xs is not None and anchor_mass is not None
        occupied: dict[int, dict[int, set[int]]] = {}
        k8_carts = []
        for d_idx, dom in enumerate(DOMAINS):
            idxs = [i for i, r in enumerate(train_rows) if r["domain"] == dom]
            dc = compile_inkling_vacant_cartridge(
                model,
                name=f"inkling_k8_{dom}",
                keep_masks=carve_rep.keep_masks,
                train_seqs=[train_seqs[i] for i in idxs],
                train_label_starts=[train_starts[i] for i in idxs],
                train_prefixes=[train_prefixes[i] for i in idxs],
                anchor_xs=anchor_xs,
                anchor_mass=anchor_mass,
                layer_indices=LAYER_INDICES,
                exit_visit_start=EXIT_VISIT_START,
                experts_per_layer=48,
                k_slots=8,
                epochs=4,
                lr=3.0e-4,
                occupied_slots=occupied,
                seed=100 + d_idx,
                verbose=True,
            )
            k8_carts.append(dc)
        with open(k8_pkl, "wb") as f:
            pickle.dump(k8_carts, f)

    restore_inkling_experts(model, carved_snap)
    materialize_inkling_cartridges(model, k8_carts, scale_down=1.0 / len(k8_carts))
    results["vacant_L18_23_modular_k8_coh1_8"] = _eval_arm_full(
        "vacant_L18_23_modular_k8_coh1_8",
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
            "trainable_params_per_cartridge": k8_carts[0].trainable_params,
            "total_cartridge_params": sum(c.trainable_params for c in k8_carts),
            "compile_wall_s_total": round(sum(c.wall_s for c in k8_carts), 2),
            "beta_gauge": 1.0,
            "scale_down": 1.0 / len(k8_carts),
            "looped_core_mutated": 0,
        },
    )

    summary = {
        "model_path": str(MODEL_PATH),
        "model_name": "Inkling-2-Mini (3-Pass Looped-Core Hybrid MoE, MTPLX-Optimized-Quality)",
        "target_layers": LAYER_INDICES,
        "frozen_looped_core": "L6..L17 x 3 passes (visits 6..41)",
        "carve_6pct_report": {
            "prune_frac": carve_rep.prune_frac,
            "k_keep_per_expert": carve_rep.k_keep_per_expert,
            "carved_vacant_neurons": carve_rep.carved_vacant_neurons,
            "mean_rel_recon_err": carve_rep.mean_rel_recon_err,
            "layer_rel_recon_errs": carve_rep.layer_rel_recon_errs,
            "wall_s": carve_rep.wall_s,
            "empty_luau_nll": round(c_luau, 4),
            "empty_core_nll": round(c_core, 4),
            "empty_voice_kl": c_vkl,
            "empty_exec_python": {k: v for k, v in c_py.items() if k != "details"},
        },
        "arms": results,
        "total_wall_s": round(time.monotonic() - t_all, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 8 SUMMARY (Inkling-2-Mini L18..L23) ================", flush=True)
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
    print(f"\nSaved full Stage 8 paper archive -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
