"""Stage 7: Scaling the 274bot L2 Strategist to Frontier Hybrid MoE — Qwen4-35B-A3B (8-bit MLX).

Scales Stage 6's real-VM-verified 160-script 274bot Luau API v2 L2 Strategist onto real
35B-A3B `Qwen4-35B-A3B` (40 layers: 30 GatedDeltaNet + 10 QSA full-attention, 256 routed
experts/layer, top-8, hyper-connections, PLE n-gram sidecar, native 8-bit affine MLX).

Unifies Stage 4B-2 (Hybrid-Architecture Preservation Law: 0% mutation to early layers L0..31,
0% mutation to GatedDeltaNet, 0% mutation to QSA attention, 0% mutation to shared experts)
with Stage 4C/5/6 (Zero-SGD Delta-Ridge Carving -> Virtual-Bias SwiGLU Vacant-Expert Cartridge
Compilation -> beta-Gauge Materialization directly into native 8-bit affine `L32..L39` slots!).

Every generated held-out script across all 32 strictly unseen 274bot tasks is graded by
274bot's REAL Rust 4-tier sandbox verifier (`crates/script-luau/examples/verify_luau_corpus`).
All raw generations, Rust receipts, executable Python receipts, and metrics are archived in
`results/stage7_qwen4_l2/` for the paper.

Arms Compared Head-to-Head:
  1. `base_qwen4_8bit`               — Untouched Qwen4-35B-A3B 8-bit MLX (zero-shot)
  2. `carved_L32_39_25pct`           — Zero-SGD Delta-Ridge 25%-carved L32..39 core (262,144 vacant slots)
  3. `vacant_L32_39_monolithic`      — Monolithic 128-script Vacant-Expert Cartridge (L32..39, 32x16 = 16.78M, beta=3.0)
  4. `lora_L32_39_shared_expert`     — Fair Matched-Budget Late Shared-Expert LoRA (L32..39, r=256 = 15.73M, 0% DeltaNet)
  5. `vacant_L32_39_modular_k8_coop` — K=8 Independent Domain Sub-Cartridges (disjoint slots, 0-SGD 1/sqrt(K) + beta=3.0)
"""

from __future__ import annotations

import json
import math
import pickle
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import generate
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import (
    CORE_CAL_PAIRS,
    CORE_EVAL_PAIRS,
    VOICE_KL_PROMPTS,
)
from ml_research.mlx_moe.qwen4_slot_compiler import (
    Qwen4CarveReport,
    Qwen4SharedExpertLoRA,
    Qwen4VacantCartridge,
    _collect_tail_mlp_inputs_and_routing,
    apply_beta_gauge_qwen4,
    cache_prefix_states_qwen4,
    cache_reference_logprobs_qwen4,
    carve_qwen4_late_layers,
    compile_qwen4_shared_expert_lora,
    compile_qwen4_vacant_cartridge,
    eval_kl_vs_reference_qwen4,
    eval_nll_qwen4,
    materialize_qwen4_cartridges,
    materialize_qwen4_shared_expert_lora,
    restore_qwen4_moe_layers,
    restore_qwen4_shared_experts,
    snapshot_qwen4_moe_layers,
    snapshot_qwen4_shared_experts,
)
from ml_research.mlx_moe.stage5_suite import (
    EXEC_PYTHON_TASKS,
    evaluate_exec_python_output,
)


MODEL_PATH = Path(
    "/Users/acfrazier/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
)
DATA_DIR = Path("/Users/acfrazier/experiments/ml-research/data/274bot_luau_l2")
OUT_DIR = Path("/Users/acfrazier/experiments/ml-research/results/stage7_qwen4_l2")
CACHE_DIR = Path("/Users/acfrazier/experiments/ml-research/.cache/stage7_qwen4")
VERIFIER_BIN = Path(
    "/Volumes/dev-scratch-2/274bot-worktrees/dev/target/debug/examples/verify_luau_corpus"
)

LAYER_INDICES = list(range(32, 40))  # L32..L39 (8 late layers; 0% L0..31, 0% DeltaNet/Attn)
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


def _format_chat(tok, user_prompt: str, *, system_prompt: str | None = None) -> str:
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _encode_qa_pairs_qwen4(tok, pairs: list[tuple[str, str]]) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    eos = tok.eos_token or "<|im_end|>"
    for q, a in pairs:
        p_txt = _format_chat(tok, q)
        f_txt = p_txt + a + eos
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(f_txt, add_special_tokens=False)
        seqs.append(mx.array(f_ids, dtype=mx.int32))
        starts.append(min(len(p_ids), max(1, len(f_ids) - 2)))
    return seqs, starts


def _encode_prompts_only_qwen4(tok, prompts: list[str]) -> list[mx.array]:
    return [
        mx.array(tok.encode(_format_chat(tok, q), add_special_tokens=False), dtype=mx.int32)
        for q in prompts
    ]


def _encode_luau_pairs_qwen4(
    tok, rows: list[dict], *, max_seq_tokens: int = 1664
) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    eos = tok.eos_token or "<|im_end|>"
    for r in rows:
        p_txt = _format_chat(tok, r["prompt"], system_prompt=SYSTEM_PROMPT)
        full_txt = p_txt + r["code"].rstrip() + "\n" + eos
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(full_txt, add_special_tokens=False)[:max_seq_tokens]
        seqs.append(mx.array(f_ids, dtype=mx.int32))
        starts.append(min(len(p_ids), max(1, len(f_ids) - 2)))
    return seqs, starts


def _strip_think_and_fences(raw: str) -> str:
    txt = raw.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    # Strip any accidental <think>...</think> block if present
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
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


def _eval_exec_python_qwen4(model, tok, *, max_tokens: int = 192) -> dict:
    passed = 0
    details = []
    for tid, q, test_code in EXEC_PYTHON_TASKS:
        prompt = _format_chat(tok, q)
        out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        clean = out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
        clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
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
    heldout_nll = eval_nll_qwen4(model, test_seqs, label_starts=test_starts)
    core_nll = eval_nll_qwen4(model, core_ev_seqs, label_starts=core_ev_starts)
    voice_kl = eval_kl_vs_reference_qwen4(model, voice_ref_lps, voice_seqs)
    exec_py = _eval_exec_python_qwen4(model, tok)
    (arm_dir / "exec_python_receipts.json").write_text(
        json.dumps(exec_py, indent=2) + "\n", encoding="utf-8"
    )

    gen_rows: list[dict] = []
    gen_t0 = time.monotonic()
    for i, r in enumerate(test_rows):
        prompt = _format_chat(tok, r["prompt"], system_prompt=SYSTEM_PROMPT)
        ts = time.monotonic()
        raw_out = generate(model, tok, prompt=prompt, max_tokens=max_gen_tokens, verbose=False)
        dt = time.monotonic() - ts
        code = _strip_think_and_fences(raw_out)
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
    gen_jsonl.write_text(
        "\n".join(json.dumps(g) for g in gen_rows) + "\n", encoding="utf-8"
    )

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
    rs["mean_used_apis"] = round(
        float(np.mean([len(x.get("used_apis", [])) for x in receipts])), 2
    )
    rs["mean_hallucinated_apis"] = round(
        float(np.mean([len(x.get("hallucinated_apis", [])) for x in receipts])), 2
    )

    # Per-domain breakdown for the paper
    per_domain: dict[str, dict] = {}
    for dom in DOMAINS:
        dr = [x for x in receipts if x["id"].startswith(dom.split("_")[0] + "_")]
        n_d = max(1, len(dr))
        per_domain[dom] = {
            "n": len(dr),
            "tier1": sum(int(x.get("tier1_manifest", False)) for x in dr),
            "tier2": sum(int(x.get("tier2_compile", False)) for x in dr),
            "tier3": sum(int(x.get("tier3_exec", False)) for x in dr),
            "tier4": sum(int(x.get("tier4_full", False)) for x in dr),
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


def _save_snap_npz(path: Path, snap: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]], report: Qwen4CarveReport) -> None:
    arrays: dict[str, np.ndarray] = {}
    for li, lmap in snap.items():
        for pname, (w, s, b) in lmap.items():
            # uint32 weight, bfloat16 scales/biases -> save raw uint16 view for bfloat16!
            arrays[f"L{li}_{pname}_w"] = np.array(w, copy=False)
            arrays[f"L{li}_{pname}_s"] = np.array(s.view(mx.uint16), copy=False)
            arrays[f"L{li}_{pname}_b"] = np.array(b.view(mx.uint16), copy=False)
    np.savez(path.with_suffix(".npz"), **arrays)
    with open(path.with_suffix(".meta.pkl"), "wb") as f:
        pickle.dump(report, f)


def _load_snap_npz(path: Path, layer_indices: list[int]) -> tuple[dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]], Qwen4CarveReport]:
    data = np.load(path.with_suffix(".npz"))
    snap: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
    for li in layer_indices:
        lmap = {}
        for pname in ("gate_proj", "up_proj", "down_proj"):
            w = mx.array(data[f"L{li}_{pname}_w"])
            s = mx.array(data[f"L{li}_{pname}_s"]).view(mx.bfloat16)
            b = mx.array(data[f"L{li}_{pname}_b"]).view(mx.bfloat16)
            mx.eval(w, s, b)
            lmap[pname] = (w, s, b)
        snap[li] = lmap
    with open(path.with_suffix(".meta.pkl"), "rb") as f:
        report = pickle.load(f)
    return snap, report


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert VERIFIER_BIN.exists(), f"Missing Rust verifier: {VERIFIER_BIN}"

    print(f"=== Stage 7: Qwen4-35B-A3B (8-bit MLX) 274bot L2 Strategist ===", flush=True)
    t_load = time.monotonic()
    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model = rt.model
    tok = rt.tokenizer
    # Ensure <|im_end|> (248046) and <|endoftext|> (248044) both terminate generation cleanly!
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0:
            tok.add_eos_token(stop_tok)
    print(f"Configured EOS token IDs: {sorted(tok.eos_token_ids)}", flush=True)
    print(
        f"Loaded Qwen4-35B-A3B in {time.monotonic()-t_load:.1f}s | "
        f"active={mx.get_active_memory()/1e9:.2f}GB | peak={mx.get_peak_memory()/1e9:.2f}GB",
        flush=True,
    )

    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    print(f"Loaded corpus: {len(train_rows)} train + {len(test_rows)} held-out test scripts", flush=True)

    train_seqs, train_starts = _encode_luau_pairs_qwen4(tok, train_rows)
    test_seqs, test_starts = _encode_luau_pairs_qwen4(tok, test_rows)
    core_cal_seqs, core_cal_starts = _encode_qa_pairs_qwen4(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs_qwen4(tok, CORE_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_PROMPTS)

    # Exact reference logprobs from untouched Qwen4-35B-A3B
    print("Caching untouched Qwen4-35B-A3B Voice reference logprobs...", flush=True)
    voice_ref_lps = cache_reference_logprobs_qwen4(model, voice_seqs)

    # Snapshot untouched L32..39 shared experts for restoring after LoRA control
    base_se_snap = snapshot_qwen4_shared_experts(model, LAYER_INDICES)

    results: dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Arm 1: Untouched Qwen4-35B-A3B 8-bit MLX (Zero-Shot Baseline)
    # -----------------------------------------------------------------------
    print("\n--- Arm 1: base_qwen4_8bit (zero-shot) ---", flush=True)
    results["base_qwen4_8bit"] = _eval_arm_full(
        "base_qwen4_8bit",
        model,
        tok,
        test_rows,
        test_seqs,
        test_starts,
        core_ev_seqs,
        core_ev_starts,
        voice_seqs,
        voice_ref_lps,
        extra_meta={"layers_mutated": [], "params_mutated": 0},
    )

    # -----------------------------------------------------------------------
    # Stage 7A: Zero-SGD Delta-Ridge 25%-Carve on L32..39 (Cached)
    # -----------------------------------------------------------------------
    carve_cache_base = CACHE_DIR / "carved_L32_39_25pct"
    if carve_cache_base.with_suffix(".npz").exists() and carve_cache_base.with_suffix(".meta.pkl").exists():
        print("\nLoading cached 25%-carved L32..39 Qwen4 weights...", flush=True)
        carved_moe_snap, carve_report = _load_snap_npz(carve_cache_base, LAYER_INDICES)
        restore_qwen4_moe_layers(model, carved_moe_snap)
    else:
        print("\n--- Stage 7A: Zero-SGD Delta-Ridge Carving L32..39 (25% cut -> 262,144 vacant slots) ---", flush=True)
        carve_report = carve_qwen4_late_layers(
            model,
            core_cal_seqs,
            layer_indices=LAYER_INDICES,
            prune_frac=0.25,
            max_tokens_per_seq=256,
            verbose=True,
        )
        carved_moe_snap = snapshot_qwen4_moe_layers(model, LAYER_INDICES)
        _save_snap_npz(carve_cache_base, carved_moe_snap, carve_report)
    print(
        f"Carve summary: {carve_report.carved_vacant_neurons:,} vacant slots across L32..39 | "
        f"mean_rel_recon_err={carve_report.mean_rel_recon_err:.4f} | wall={carve_report.wall_s:.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Arm 2: Carved L32..39 Empty-Slot Core (Proves Zero-SGD Carve Safety!)
    # -----------------------------------------------------------------------
    print("\n--- Arm 2: carved_L32_39_25pct (empty vacant slots) ---", flush=True)
    results["carved_L32_39_25pct"] = _eval_arm_full(
        "carved_L32_39_25pct",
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
            "prune_frac": carve_report.prune_frac,
            "vacant_slots": carve_report.carved_vacant_neurons,
            "mean_rel_recon_err": carve_report.mean_rel_recon_err,
            "carve_wall_s": carve_report.wall_s,
        },
    )

    # Check whether we need to compile any uncached cartridges/LoRA
    mono_pkl = CACHE_DIR / "vacant_L32_39_mono_128.pkl"
    lora_pkl = CACHE_DIR / "lora_L32_39_se_128.pkl"
    k8_pkl = CACHE_DIR / "vacant_L32_39_k8_modular.pkl"

    need_train_prefix = not (mono_pkl.exists() and lora_pkl.exists() and k8_pkl.exists())
    train_h_prefixes: list[mx.array] | None = None
    anchor_xs: dict[int, np.ndarray] | None = None
    anchor_mass: dict[int, np.ndarray] | None = None

    if need_train_prefix:
        print("\nCaching frozen prefix L0..31 hyper-connection states ONCE for 128 train + 24 anchors...", flush=True)
        tp0 = time.monotonic()
        train_h_prefixes = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
        anchor_seqs = core_cal_seqs + voice_seqs
        anchor_starts = list(core_cal_starts) + [0] * len(voice_seqs)
        anchor_h_prefixes = cache_prefix_states_qwen4(model, anchor_seqs, start_layer=32)
        anchor_xs, anchor_mass = _collect_tail_mlp_inputs_and_routing(
            model, anchor_h_prefixes, LAYER_INDICES, label_starts=anchor_starts
        )
        del anchor_h_prefixes
        print(
            f"Cached 128 train + 24 anchor L32 prefixes in {time.monotonic()-tp0:.1f}s | "
            f"peak={mx.get_peak_memory()/1e9:.2f}GB",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Arm 3: Monolithic Vacant-Expert L2 Strategist (L32..39, 32x16, beta=3.0)
    # -----------------------------------------------------------------------
    print("\n--- Arm 3: vacant_L32_39_monolithic (128 train -> 32x16 vacant slots, beta=3.0) ---", flush=True)
    if mono_pkl.exists():
        with open(mono_pkl, "rb") as f:
            cart_mono: Qwen4VacantCartridge = pickle.load(f)
    else:
        assert train_h_prefixes is not None and anchor_xs is not None and anchor_mass is not None
        restore_qwen4_moe_layers(model, carved_moe_snap)
        cart_mono = compile_qwen4_vacant_cartridge(
            model,
            name="qwen4_l2_mono_128",
            keep_masks=carve_report.keep_masks,
            train_seqs=train_seqs,
            train_label_starts=train_starts,
            train_h_prefixes=train_h_prefixes,
            anchor_xs=anchor_xs,
            anchor_mass=anchor_mass,
            layer_indices=LAYER_INDICES,
            experts_per_layer=32,
            k_slots=16,
            epochs=3,
            lr=2.5e-4,
            seed=42,
            verbose=True,
        )
        with open(mono_pkl, "wb") as f:
            pickle.dump(cart_mono, f)

    cart_mono_b3 = apply_beta_gauge_qwen4(cart_mono, beta=3.0)
    restore_qwen4_moe_layers(model, carved_moe_snap)
    materialize_qwen4_cartridges(model, [cart_mono_b3], scale_down=1.0)
    results["vacant_L32_39_monolithic"] = _eval_arm_full(
        "vacant_L32_39_monolithic",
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
            "routing_coverage_mean": cart_mono.routing_coverage_mean,
            "compile_wall_s": cart_mono.wall_s,
            "beta_gauge": 3.0,
            "layers_mutated": LAYER_INDICES,
            "deltanet_mutated": 0,
            "attn_mutated": 0,
            "early_layers_mutated": 0,
        },
    )

    # -----------------------------------------------------------------------
    # Arm 4: Fair Matched-Budget Late Shared-Expert LoRA (L32..39, r=256)
    # -----------------------------------------------------------------------
    print("\n--- Arm 4: lora_L32_39_shared_expert (fair matched-budget, 0% DeltaNet) ---", flush=True)
    restore_qwen4_moe_layers(model, carved_moe_snap)
    restore_qwen4_shared_experts(model, base_se_snap)
    if lora_pkl.exists():
        with open(lora_pkl, "rb") as f:
            lora_se: Qwen4SharedExpertLoRA = pickle.load(f)
    else:
        assert train_h_prefixes is not None
        lora_se = compile_qwen4_shared_expert_lora(
            model,
            name="qwen4_l2_lora_se_128",
            train_seqs=train_seqs,
            train_label_starts=train_starts,
            train_h_prefixes=train_h_prefixes,
            layer_indices=LAYER_INDICES,
            rank=256,
            alpha=256.0,
            epochs=3,
            lr=1.0e-4,
            seed=42,
            verbose=True,
        )
        with open(lora_pkl, "wb") as f:
            pickle.dump(lora_se, f)

    materialize_qwen4_shared_expert_lora(model, lora_se)
    results["lora_L32_39_shared_expert"] = _eval_arm_full(
        "lora_L32_39_shared_expert",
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
            "trainable_params": lora_se.trainable_params,
            "rank": lora_se.rank,
            "alpha": lora_se.alpha,
            "compile_wall_s": lora_se.wall_s,
            "layers_mutated": LAYER_INDICES,
            "deltanet_mutated": 0,
            "attn_mutated": 0,
            "early_layers_mutated": 0,
        },
    )
    restore_qwen4_shared_experts(model, base_se_snap)

    # -----------------------------------------------------------------------
    # Arm 5: Modular K=8 Independent Domain Cartridges (0-SGD 1/sqrt(K) + beta=3.0)
    # -----------------------------------------------------------------------
    print("\n--- Arm 5: vacant_L32_39_modular_k8_coop (K=8 disjoint sub-cartridges, 1/sqrt(8) + beta=3.0) ---", flush=True)
    restore_qwen4_moe_layers(model, carved_moe_snap)
    if k8_pkl.exists():
        with open(k8_pkl, "rb") as f:
            k8_carts: list[Qwen4VacantCartridge] = pickle.load(f)
    else:
        assert train_h_prefixes is not None and anchor_xs is not None and anchor_mass is not None
        occupied: dict[int, dict[int, set[int]]] = {}
        k8_carts = []
        for d_idx, dom in enumerate(DOMAINS):
            idxs = [i for i, r in enumerate(train_rows) if r["domain"] == dom]
            dom_cart = compile_qwen4_vacant_cartridge(
                model,
                name=f"qwen4_k8_{dom}",
                keep_masks=carve_report.keep_masks,
                train_seqs=[train_seqs[i] for i in idxs],
                train_label_starts=[train_starts[i] for i in idxs],
                train_h_prefixes=[train_h_prefixes[i] for i in idxs],
                anchor_xs=anchor_xs,
                anchor_mass=anchor_mass,
                layer_indices=LAYER_INDICES,
                experts_per_layer=24,
                k_slots=8,
                epochs=5,
                lr=3.0e-4,
                occupied_slots=occupied,
                seed=100 + d_idx,
                verbose=True,
            )
            k8_carts.append(dom_cart)
        with open(k8_pkl, "wb") as f:
            pickle.dump(k8_carts, f)

    k8_b3 = [apply_beta_gauge_qwen4(c, beta=3.0) for c in k8_carts]
    restore_qwen4_moe_layers(model, carved_moe_snap)
    materialize_qwen4_cartridges(model, k8_b3, scale_down=1.0 / math.sqrt(len(k8_b3)))
    results["vacant_L32_39_modular_k8_coop"] = _eval_arm_full(
        "vacant_L32_39_modular_k8_coop",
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
            "beta_gauge": 3.0,
            "scale_down": round(1.0 / math.sqrt(len(k8_carts)), 5),
        },
    )

    # Save master summary
    summary = {
        "model_path": str(MODEL_PATH),
        "model_name": "Qwen4-35B-A3B (8-bit affine MLX, MTPLX-Optimized-Quality)",
        "target_layers": LAYER_INDICES,
        "carve_report": {
            "prune_frac": carve_report.prune_frac,
            "k_keep_per_expert": carve_report.k_keep_per_expert,
            "carved_vacant_neurons": carve_report.carved_vacant_neurons,
            "mean_rel_recon_err": carve_report.mean_rel_recon_err,
            "layer_rel_recon_errs": carve_report.layer_rel_recon_errs,
            "wall_s": carve_report.wall_s,
        },
        "arms": results,
        "total_wall_s": round(time.monotonic() - t_all, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 7 SUMMARY (Qwen4-35B-A3B 8-bit MLX) ================", flush=True)
    for name, m in results.items():
        rs = m["rust_vm"]
        print(
            f"  {name:30s} | NLL={m['heldout_luau_nll']:.3f} | "
            f"T1={rs['tier1_manifest_pass']:2d}/32 T2={rs['tier2_compile_pass']:2d}/32 "
            f"T3={rs['tier3_exec_pass']:2d}/32 T4={rs['tier4_full_pass']:2d}/32 | "
            f"API={rs['mean_expected_api_recall']*100:5.1f}% Hal={rs['scripts_with_hallucinated_apis']:2d} | "
            f"Core={m['core_nll']:.3f} VKL={m['voice_kl']['mean_kl_nats']:.4f} "
            f"Py={m['exec_python']['passed']}/{m['exec_python']['total']}",
            flush=True,
        )
    print(f"\nSaved full Stage 7 paper archive -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
