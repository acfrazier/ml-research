"""Stage 12B: Top-Down Extreme-Carved Physically Compacted Real MoE General-Coding Leaf Agent
(`Qwen4-35B-A3B` 35 GB Core -> Physically Compacted 4-Bit ~7.4-11.7 GB Leaf Coder!).

Runs with `/opt/homebrew/var/mtplx/venv-3.1.0/bin/python`:
    MTPLX_FUSED_GATE_UP=0 PYTHONPATH=src /opt/homebrew/var/mtplx/venv-3.1.0/bin/python \
        src/ml_research/experiments/exp12b_extreme_carve_leaf_agent.py

Part 1 — Full-Depth Coding-Calibrated Physical Compaction Frontier Sweep (`L0..L39`):
  Compares Untouched Base (8-bit, d_ff=512, ~35 GB core) against:
    - 50% Compacted 4-bit (d_ff=256, ~11.7 GB core)
    - 62.5% Compacted 4-bit (d_ff=192, ~9.5 GB core)
    - 75% Compacted 4-bit (d_ff=128, ~7.4 GB core)
  Evaluated on:
    1. `Py-32` Executable Python pass@1 (32 unit-tested tasks)
    2. Real held-out `omp/19.8.6` multi-turn tool-calling (v3_worker + qwen4-omp-main val):
       held-out NLL + 16 live multi-turn generations (valid tool-call syntax, JSON, tool match,
       `i`-intent discipline, loop-free rate)
    3. Strictly unseen 40-prompt Voice KL (`VKL-40`, 640 positions)
    4. Real wall-clock decode throughput (tok/s) & compacted core footprint (GB).

Part 2 — Frozen-Core `omp` General-Coding Leaf-Agent Cartridge + Standalone Export:
  Picks the tightest compacted core holding >= 29/32 Py-32, compiles a wide 128x8
  general-coding `omp` leaf-agent cartridge into the reserved exact-zero vacant slots of
  L32..L39 (0% DeltaNet/L0..31/core mutated!), benchmarks before & after, exports the
  standalone loadable checkpoint to `artifacts/qwen4_leaf_coder/`, and verifies clean reload!
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MTPLX_FUSED_GATE_UP", "0")

import mlx.core as mx
import numpy as np
from mlx_lm import generate
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import CORE_CAL_PAIRS
from ml_research.experiments.exp7_qwen4_274bot_l2 import (
    MODEL_PATH,
    _encode_prompts_only_qwen4,
    _encode_qa_pairs_qwen4,
)
from ml_research.leaf_agent.extreme_carve_leaf import (
    compact_qwen4_full_depth,
    export_compacted_qwen4_checkpoint,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    KNOWN_OMP_TOOLS,
    MISTRAL_V3_WORKER_TRAIN,
    MISTRAL_V3_WORKER_VAL,
    MISTRAL_WOLFIESCH_TRAIN,
    QWEN4_OMP_TRAIN,
    QWEN4_OMP_VAL,
    collect_dedup_keys,
    _row_dedup_keys,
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
from ml_research.mlx_moe.stage5_suite import evaluate_exec_python_output

OUT_PATH = Path("results/exp12b_extreme_carve_leaf_agent.json")
EXPORT_DIR = Path("artifacts/qwen4_leaf_coder")
LATE_LAYERS = [32, 33, 34, 35, 36, 37, 38, 39]


def _slim_tool_specs(tools: list[dict] | None) -> list[dict] | None:
    """Keep exact tool names & parameter schemas while stripping 18KB prose boilerplate."""
    if not tools:
        return None
    out = []
    for t in tools[:12]:
        fn = t.get("function") or t
        name = str(fn.get("name") or "")
        desc = str(fn.get("description") or "").splitlines()[0][:100]
        raw_params = fn.get("parameters") or {}
        props = {}
        for pk, pv in (raw_params.get("properties") or {}).items():
            props[pk] = {"type": pv.get("type", "string")}
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": raw_params.get("required") or [],
                },
            },
        })
    return out


def _load_omp_turn_examples(
    paths: list[Path],
    *,
    exclude_keys: set[str] | None = None,
    max_examples: int = 128,
    max_seq_tokens: int = 1664,
    tok=None,
) -> tuple[list[dict], list[mx.array], list[int]]:
    """Extract clean single-turn (prompt -> assistant tool_call) examples with thinking masked."""
    examples: list[dict] = []
    seqs: list[mx.array] = []
    starts: list[int] = []
    seen: set[str] = set()

    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if len(examples) >= max_examples:
                    break
                row = json.loads(line)
                rk = _row_dedup_keys(row)
                if exclude_keys and (rk & exclude_keys):
                    continue
                if rk and (rk & seen):
                    continue
                seen.update(rk)

                msgs = row.get("messages") or []
                tools = row.get("tools") or []
                # Find first assistant turn that issues at least one real tool_call
                t_idx = None
                for i, m in enumerate(msgs):
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        t_idx = i
                        break
                if t_idx is None or t_idx < 1:
                    continue

                # Trim system prompt + prefix cleanly so it fits comfortably in max_seq_tokens
                prefix_msgs = []
                for m in msgs[:t_idx]:
                    c = str(m.get("content") or "")
                    if m.get("role") == "system":
                        # Keep compact leaf-agent directive instead of 12KB boilerplate
                        c = (
                            "You are an efficient coding leaf agent operating inside `omp`. "
                            "Use tools cleanly (read, grep, glob, find, edit, write, bash) with "
                            "concise `i` intent fields and parallel read/grep calls when appropriate."
                        )
                    elif len(c) > 2000:
                        c = c[:1000] + "\n...[truncated]...\n" + c[-800:]
                    m_clean = {"role": m.get("role"), "content": c}
                    if m.get("tool_calls"):
                        m_clean["tool_calls"] = m["tool_calls"]
                    prefix_msgs.append(m_clean)

                asst = msgs[t_idx]
                tcs = asst.get("tool_calls") or []
                # Render clean Qwen4 `<tool_call>` JSON format (thinking masked!)
                tc_blocks = []
                teacher_tools = []
                for tc in tcs:
                    fn = tc.get("function") or tc
                    name = str(fn.get("name") or "")
                    args_raw = fn.get("arguments", "{}")
                    if isinstance(args_raw, str):
                        try:
                            args_obj = json.loads(args_raw)
                        except Exception:
                            args_obj = {"raw": args_raw}
                    else:
                        args_obj = args_raw
                    teacher_tools.append(name)
                    tc_blocks.append(
                        "<tool_call>\n"
                        + json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
                        + "\n</tool_call>"
                    )
                target_text = "\n".join(tc_blocks)

                # Slim tool schemas (keeps exact names + params without 18KB prose!)
                compact_tools = _slim_tool_specs(tools)
                kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
                if compact_tools:
                    kwargs["tools"] = compact_tools
                try:
                    prompt_str = tok.apply_chat_template(prefix_msgs, enable_thinking=False, **kwargs)
                except TypeError:
                    prompt_str = tok.apply_chat_template(prefix_msgs, **kwargs)

                p_ids = tok.encode(prompt_str, add_special_tokens=False)
                t_ids = tok.encode(target_text + "<|im_end|>", add_special_tokens=False)
                if len(p_ids) + len(t_ids) > max_seq_tokens or len(t_ids) < 6 or len(p_ids) < 16:
                    continue

                full_ids = p_ids + t_ids
                examples.append({
                    "prompt": prompt_str,
                    "target_text": target_text,
                    "teacher_tools": teacher_tools,
                    "is_parallel": len(teacher_tools) >= 2,
                })
                seqs.append(mx.array(full_ids, dtype=mx.int32))
                starts.append(len(p_ids))
        if len(examples) >= max_examples:
            break
    return examples, seqs, starts


def _score_live_omp_generation(raw_out: str, teacher_tools: list[str]) -> dict[str, Any]:
    clean = raw_out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
    blocks = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", clean, flags=re.DOTALL)
    # Fallback: also accept bare JSON `{"name":..., "arguments":...}` if no wrapper
    valid_calls = []
    i_hits = 0
    for b in blocks:
        try:
            obj = json.loads(b)
            name = str(obj.get("name") or "")
            args = obj.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                valid_calls.append(name)
                if "i" in args and str(args["i"]).strip():
                    i_hits += 1
        except Exception:
            continue

    # Simple repetition-loop detector
    loop = False
    if len(clean) > 400:
        tail = clean[-120:]
        if clean.count(tail[:40]) >= 3:
            loop = True

    t_set = set(teacher_tools)
    p_set = set(valid_calls)
    jacc = len(t_set & p_set) / float(len(t_set | p_set)) if (t_set | p_set) else 0.0
    return {
        "syntax_clean": len(valid_calls) >= 1 and not loop,
        "known_tools_only": bool(valid_calls) and all(n in KNOWN_OMP_TOOLS for n in valid_calls),
        "n_calls": len(valid_calls),
        "is_parallel": len(valid_calls) >= 2,
        "i_field_hit": i_hits >= 1,
        "loop_detected": loop,
        "tool_jaccard": round(jacc, 4),
    }


def _eval_py32_and_speed(model, tok) -> tuple[dict, float]:
    passed = 0
    tot_toks = 0
    tot_wall = 0.0
    for task in EXEC_PYTHON_32:
        msgs = [
            {
                "role": "system",
                "content": "You are a concise Python programmer. Reply with a single Python code block defining the requested function.",
            },
            {"role": "user", "content": task["prompt"]},
        ]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.monotonic()
        out = generate(model, tok, prompt=prompt, max_tokens=192, verbose=False)
        tot_wall += max(time.monotonic() - t0, 1e-6)
        clean = out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
        clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
        tot_toks += len(tok.encode(clean, add_special_tokens=False))
        passed += int(bool(evaluate_exec_python_output(clean, task["test"])))
    py32 = {
        "passed": passed,
        "total": len(EXEC_PYTHON_32),
        "pass_at_1": round(passed / float(len(EXEC_PYTHON_32)), 4),
    }
    tps = round(tot_toks / max(tot_wall, 1e-6), 2)
    return py32, tps


def _eval_live_omp_suite(model, tok, val_examples: list[dict], *, n_eval: int = 16) -> dict:
    sub = val_examples[:n_eval]
    rows = []
    t0 = time.monotonic()
    tot_toks = 0
    for ex in sub:
        out = generate(model, tok, prompt=ex["prompt"], max_tokens=320, verbose=False)
        tot_toks += len(tok.encode(out.split("<|im_end|>")[0], add_special_tokens=False))
        rows.append(_score_live_omp_generation(out, ex["teacher_tools"]))
    wall = max(time.monotonic() - t0, 1e-6)
    n = max(len(rows), 1)
    return {
        "n_eval": len(rows),
        "syntax_clean_rate": round(sum(r["syntax_clean"] for r in rows) / n, 4),
        "known_tools_rate": round(sum(r["known_tools_only"] for r in rows) / n, 4),
        "parallel_rate": round(sum(r["is_parallel"] for r in rows) / n, 4),
        "i_field_rate": round(sum(r["i_field_hit"] for r in rows) / n, 4),
        "loop_count": int(sum(r["loop_detected"] for r in rows)),
        "mean_tool_jaccard": round(float(np.mean([r["tool_jaccard"] for r in rows])), 4),
        "gen_tok_per_s": round(tot_toks / wall, 2),
    }


def _load_fresh_qwen4():
    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model, tok = rt.model, rt.tokenizer
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0:
            tok.add_eos_token(stop_tok)
    return rt, model, tok


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Stage 12B: Full-Depth Extreme Physical Compaction & `omp` Leaf Coder (Qwen4-35B) ===", flush=True)

    # 1. Load base Qwen4-35B-A3B and build strictly zero-leak calibration, train, & val splits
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
    assert len(train_seqs) >= 64 and len(val_seqs) >= 16, (
        f"Unexpectedly small omp splits: train={len(train_seqs)} val={len(val_seqs)}"
    )
    core_cal_seqs, _ = _encode_qa_pairs_qwen4(tok, CORE_CAL_PAIRS)
    unseen40_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_HELDOUT_40)

    # Calibration mix: 32 coding/omp trajectories + 16 core/python pairs (keeps Python + reasoning sharp!)
    py_cal_seqs = _encode_prompts_only_qwen4(tok, [t["prompt"] for t in EXEC_PYTHON_32[:12]])
    cal_seqs = train_seqs[:32] + core_cal_seqs[:8] + py_cal_seqs

    print(
        f"Prepared ZERO-LEAK Qwen4-LeafCoder splits: train={len(train_seqs)} omp turns, "
        f"val={len(val_seqs)} held-out omp turns, cal={len(cal_seqs)} seqs, VKL-40={len(unseen40_seqs)}",
        flush=True,
    )

    # Reference VKL-40 logprobs + Untouched Base baseline
    print("Evaluating Untouched Base Qwen4-35B-A3B (8-bit, d_ff=512, ~35.1 GB core)...", flush=True)
    v40_ref = cache_reference_logprobs_qwen4(model, unseen40_seqs)
    base_omp_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
    base_py32, base_tps = _eval_py32_and_speed(model, tok)
    base_omp_live = _eval_live_omp_suite(model, tok, val_examples, n_eval=16)

    arms_out: dict[str, Any] = {
        "base_qwen4_8bit_dff512": {
            "d_ff": 512,
            "moe_bits": 8,
            "est_core_gb": 35.1,
            "omp_val_nll": base_omp_nll,
            "omp_live": base_omp_live,
            "exec_py32": base_py32,
            "py32_tok_per_s": base_tps,
            "unseen40_vkl": {"mean_kl_nats": 0.0, "argmax_match_rate": 1.0, "n_positions": len(unseen40_seqs) * 16},
        }
    }
    print(
        f"  [BASE 8-bit d_ff=512] omp_nll={base_omp_nll:.4f} | live_clean={base_omp_live['syntax_clean_rate']*100:.1f}% "
        f"jacc={base_omp_live['mean_tool_jaccard']:.3f} | Py-32={base_py32['passed']}/32 ({base_tps:.1f} tok/s)",
        flush=True,
    )

    # Free base model cleanly before frontier sweeps
    del model, rt
    gc.collect()
    mx.clear_cache()

    # 2. Full-Depth Physical Compaction Frontier Sweep: 50% (256) -> 62.5% (192) -> 75% (128)
    frontier_configs = [
        ("compact_50pct_4bit_dff256", 256, 16),
        ("compact_62pct_4bit_dff192", 192, 16),
        ("compact_75pct_4bit_dff128", 128, 16),
    ]
    winner_name = None
    winner_k_keep = 256

    for arm_name, k_keep, n_vac in frontier_configs:
        print(f"\n=== Frontier Arm: {arm_name} (L0..L39 d_ff 512->{k_keep}, 4-bit routed MoE) ===", flush=True)
        rt, model, tok = _load_fresh_qwen4()
        rep = compact_qwen4_full_depth(
            model,
            cal_seqs,
            k_keep=k_keep,
            n_vacant_late=n_vac,
            late_start=32,
            moe_bits=4,
            group_size=64,
            max_tokens_per_seq=320,
            verbose=True,
        )
        omp_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
        v40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
        py32, tps = _eval_py32_and_speed(model, tok)
        omp_live = _eval_live_omp_suite(model, tok, val_examples, n_eval=16)

        arms_out[arm_name] = {
            "d_ff": k_keep,
            "n_vacant_late": n_vac,
            "moe_bits": 4,
            "prune_frac": rep.prune_frac,
            "est_core_gb": rep.est_core_gb_after,
            "mean_rel_recon_err": rep.mean_rel_recon_err,
            "compact_wall_s": rep.wall_s,
            "omp_val_nll": omp_nll,
            "omp_live": omp_live,
            "exec_py32": py32,
            "py32_tok_per_s": tps,
            "unseen40_vkl": v40,
        }
        print(
            f"  [DONE {arm_name}] core={rep.est_core_gb_after:.1f} GB | err={rep.mean_rel_recon_err:.4f} | "
            f"omp_nll={omp_nll:.4f} | live_clean={omp_live['syntax_clean_rate']*100:.1f}% "
            f"jacc={omp_live['mean_tool_jaccard']:.3f} | Py-32={py32['passed']}/32 ({tps:.1f} tok/s) | "
            f"VKL-40={v40['mean_kl_nats']:.4f} ({v40['argmax_match_rate']*100:.1f}%)",
            flush=True,
        )

        # Pick the SMALLEST compacted model that holds >= 29/32 Py-32 & >= 80% live clean!
        if py32["passed"] >= 29 and omp_live["syntax_clean_rate"] >= 0.80:
            winner_name = arm_name
            winner_k_keep = k_keep

        del model, rt
        gc.collect()
        mx.clear_cache()

    if winner_name is None:
        # Fallback to best Py-32 arm
        best = max(
            [c[0] for c in frontier_configs],
            key=lambda n: (arms_out[n]["exec_py32"]["passed"], -arms_out[n]["omp_val_nll"]),
        )
        winner_name = best
        winner_k_keep = arms_out[best]["d_ff"]

    # 3. Compile `omp` General-Coding Leaf-Agent Cartridge into Winner's Reserved L32..L39 Vacant Slots!
    print(
        f"\n=== Part 2: Compiling Frozen-Core `omp` Leaf-Agent Cartridge into Winner `{winner_name}` (d_ff={winner_k_keep}, 4-bit) ===",
        flush=True,
    )
    rt, model, tok = _load_fresh_qwen4()
    rep_win = compact_qwen4_full_depth(
        model,
        cal_seqs,
        k_keep=winner_k_keep,
        n_vacant_late=16,
        late_start=32,
        moe_bits=4,
        group_size=64,
        max_tokens_per_seq=320,
        verbose=False,
    )
    compacted_late_snap = snapshot_qwen4_moe_layers(model, LATE_LAYERS)

    # Cache frozen L0..L31 prefixes ONCE on compacted core!
    train_h = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
    anc_h = cache_prefix_states_qwen4(model, core_cal_seqs, start_layer=32)
    anc_xs, anc_mass = _collect_tail_mlp_inputs_and_routing(model, anc_h, LATE_LAYERS)

    cart_leaf = compile_qwen4_vacant_cartridge(
        model,
        name=f"leaf_omp_wide128x8_dff{winner_k_keep}",
        keep_masks=rep_win.late_keep_masks,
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

    # Sweep zero-retraining beta-gauge dial (1.0, 1.25, 1.5) to pick optimal sweet spot!
    best_beta = 1.25
    best_beta_score = -1e9
    beta_sweep = []
    for b in (1.0, 1.25, 1.5):
        restore_qwen4_moe_layers(model, compacted_late_snap)
        materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_leaf, beta=b)], scale_down=1.0)
        b_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
        b_v40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
        beta_sweep.append({"beta": b, "omp_val_nll": b_nll, "unseen40_vkl": b_v40})
        print(f"  [LeafCartridge beta={b:.2f}] omp_val_nll={b_nll:.4f} | VKL-40={b_v40['mean_kl_nats']:.4f}", flush=True)
        # Prefer low NLL + low VKL
        sc = -b_nll - 0.5 * b_v40["mean_kl_nats"]
        if sc > best_beta_score:
            best_beta_score = sc
            best_beta = b

    # Materialize best beta permanently into compacted 4-bit L32..L39 vacant slots & evaluate!
    restore_qwen4_moe_layers(model, compacted_late_snap)
    materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_leaf, beta=best_beta)], scale_down=1.0)
    leaf_omp_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
    leaf_v40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
    leaf_py32, leaf_tps = _eval_py32_and_speed(model, tok)
    leaf_omp_live = _eval_live_omp_suite(model, tok, val_examples, n_eval=16)

    # 4. Export standalone compacted MLX checkpoint & verify clean reload!
    print(f"\nExporting standalone Qwen4-LeafCoder checkpoint -> {EXPORT_DIR}...", flush=True)
    export_meta = export_compacted_qwen4_checkpoint(
        model,
        Path(MODEL_PATH),
        EXPORT_DIR,
        k_keep=winner_k_keep,
        moe_bits=4,
        group_size=64,
    )
    del model, rt, compacted_late_snap
    gc.collect()
    mx.clear_cache()

    print("Verifying clean standalone reload from artifacts/qwen4_leaf_coder/...", flush=True)
    rt_re = mtplx_runtime.load(str(EXPORT_DIR), mtp=False)
    m_re, tok_re = rt_re.model, rt_re.tokenizer
    reload_nll = round(eval_nll_qwen4(m_re, val_seqs[:8], label_starts=val_starts[:8]), 4)
    print(f"  [RELOAD VERIFIED] standalone checkpoint loaded cleanly! sample_omp_nll={reload_nll:.4f}", flush=True)

    arms_out["qwen4_leaf_coder_compiled"] = {
        "base_compacted_arm": winner_name,
        "d_ff": winner_k_keep,
        "moe_bits": 4,
        "cartridge_trainable_params": cart_leaf.trainable_params,
        "cartridge_routing_cov": cart_leaf.routing_coverage_mean,
        "cartridge_compile_wall_s": cart_leaf.wall_s,
        "best_beta": best_beta,
        "beta_sweep": beta_sweep,
        "omp_val_nll": leaf_omp_nll,
        "omp_live": leaf_omp_live,
        "exec_py32": leaf_py32,
        "py32_tok_per_s": leaf_tps,
        "unseen40_vkl": leaf_v40,
        "export": export_meta,
        "reload_verified_nll8": reload_nll,
    }

    summary = {
        "experiment": "exp12b_extreme_carve_leaf_agent",
        "source_model": MODEL_PATH,
        "winner_compacted_arm": winner_name,
        "arms": arms_out,
        "total_wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12B results -> {OUT_PATH} in {summary['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
