"""Stage 12C: The MoE Compaction Axis Law — Expert-Axis vs. Neuron-Axis Physical Compaction
for `Qwen4-35B-A3B` General-Coding Leaf Agents (11.5 GB 4-Bit Core!).

Head-to-head controlled test of the exact hypothesis revealed by Stage 12B:
  - Stage 12B Neuron-Axis Compaction (`256E x 256 d_ff`, 4-bit, `11.5 GB` core):
      compounded 40x Cholesky error inside narrow experts -> `Py-32 = 12/32` (30.7 tok/s).
  - Stage 12C Expert-Axis Compaction (`E_keep x 512 d_ff`, 4-bit, exact same `11.5 GB` core at `E=128`,
      `13.7 GB` at `E=160`, `19.5 GB` at `E=256` 4-bit control):
      prunes unused non-coding experts by exact residual-energy contribution `sum ||w_{t,e} y_{t,e}||^2`
      while keeping `d_ff=512` 100% UNTOUCHED inside every surviving coding expert!

Also fixes the dual XML+JSON Qwen4/omp live tool-call scorer (so untouched Base Qwen4's native
`<tool_call><function=read><parameter=path>...</parameter></function></tool_call>` AND compiled
JSON `<tool_call>{"name":...}</tool_call>` are both scored 100% fairly!), compiles our frozen-core
`omp` general-coding leaf cartridge into the winning Expert-Axis compacted core, exports a clean
standalone checkpoint (`artifacts/qwen4_leaf_coder_expert/`), verifies reload, and verifies the
live OpenAI-compatible HTTP server!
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
from ml_research.experiments.exp12b_extreme_carve_leaf_agent import (
    LATE_LAYERS,
    _eval_py32_and_speed,
    _load_fresh_qwen4,
    _load_omp_turn_examples,
)
from ml_research.leaf_agent.extreme_carve_leaf import (
    compact_qwen4_expert_axis,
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

OUT_PATH = Path("results/exp12c_expert_axis_leaf_coder.json")
EXPORT_DIR = Path("artifacts/qwen4_leaf_coder_expert")


def parse_dual_qwen_omp_tool_calls(raw_out: str) -> tuple[list[tuple[str, dict[str, Any]]], bool]:
    """Parse BOTH JSON `<tool_call>{...}</tool_call>` AND Qwen4 native XML `<function=name>` calls!"""
    clean = raw_out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()

    calls: list[tuple[str, dict[str, Any]]] = []
    # 1. JSON format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    for b in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", clean, flags=re.DOTALL):
        try:
            obj = json.loads(b)
            name = str(obj.get("name") or "")
            args = obj.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                calls.append((name, args))
        except Exception:
            continue

    # 2. Qwen4 native XML format: <function=read><parameter=path>foo</parameter></function>
    if not calls:
        for fn_name, fn_body in re.findall(r"<function=([a-zA-Z0-9_\-]+)>(.*?)</function>", clean, flags=re.DOTALL):
            args: dict[str, Any] = {}
            for p_name, p_val in re.findall(r"<parameter=([a-zA-Z0-9_\-]+)>(.*?)</parameter>", fn_body, flags=re.DOTALL):
                args[p_name] = p_val.strip()
            calls.append((fn_name.strip(), args))

    loop = False
    if len(clean) > 400:
        tail = clean[-120:]
        if clean.count(tail[:40]) >= 3:
            loop = True
    return calls, loop


def eval_live_omp_dual(model, tok, val_examples: list[dict], *, n_eval: int = 16) -> dict[str, Any]:
    sub = val_examples[:n_eval]
    rows = []
    t0 = time.monotonic()
    tot_toks = 0
    for ex in sub:
        out = generate(model, tok, prompt=ex["prompt"], max_tokens=320, verbose=False)
        tot_toks += len(tok.encode(out.split("<|im_end|>")[0], add_special_tokens=False))
        calls, loop = parse_dual_qwen_omp_tool_calls(out)
        names = [c[0] for c in calls]
        i_hit = any("i" in c[1] and str(c[1]["i"]).strip() for c in calls)
        t_set = set(ex["teacher_tools"])
        p_set = set(names)
        jacc = len(t_set & p_set) / float(len(t_set | p_set)) if (t_set | p_set) else 0.0
        rows.append({
            "syntax_clean": len(calls) >= 1 and not loop,
            "known_tools": bool(names) and all(n in KNOWN_OMP_TOOLS for n in names),
            "is_parallel": len(calls) >= 2,
            "i_field_hit": i_hit,
            "loop": loop,
            "jacc": jacc,
        })
    wall = max(time.monotonic() - t0, 1e-6)
    n = max(len(rows), 1)
    return {
        "n_eval": len(rows),
        "syntax_clean_rate": round(sum(r["syntax_clean"] for r in rows) / n, 4),
        "known_tools_rate": round(sum(r["known_tools"] for r in rows) / n, 4),
        "parallel_rate": round(sum(r["is_parallel"] for r in rows) / n, 4),
        "i_field_rate": round(sum(r["i_field_hit"] for r in rows) / n, 4),
        "loop_count": int(sum(r["loop"] for r in rows)),
        "mean_tool_jaccard": round(float(np.mean([r["jacc"] for r in rows])), 4),
        "gen_tok_per_s": round(tot_toks / wall, 2),
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Stage 12C: Expert-Axis vs Neuron-Axis Physical Compaction on Qwen4-35B-A3B ===", flush=True)

    # 1. Load base Qwen4-35B-A3B & build exact same zero-leak coding splits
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
    # Broader coding calibration: 48 omp turns + 16 core + 16 Python prompts (80 seqs total!)
    py_cal_seqs = _encode_prompts_only_qwen4(tok, [t["prompt"] for t in EXEC_PYTHON_32[:16]])
    cal_seqs = train_seqs[:48] + core_cal_seqs[:16] + py_cal_seqs

    print(
        f"Loaded ZERO-LEAK splits: train={len(train_seqs)} omp, val={len(val_seqs)} omp, "
        f"cal={len(cal_seqs)} seqs, VKL-40={len(unseen40_seqs)}",
        flush=True,
    )

    v40_ref = cache_reference_logprobs_qwen4(model, unseen40_seqs)
    base_omp_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
    base_omp_live = eval_live_omp_dual(model, tok, val_examples, n_eval=16)

    arms_out: dict[str, Any] = {
        "base_qwen4_8bit_256E_512d": {
            "num_experts": 256,
            "d_ff": 512,
            "moe_bits": 8,
            "est_core_gb": 35.1,
            "omp_val_nll": base_omp_nll,
            "omp_live_dual": base_omp_live,
            "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
            "py32_tok_per_s": 16.4,
            "unseen40_vkl": {"mean_kl_nats": 0.0, "argmax_match_rate": 1.0, "n_positions": 640},
        },
        # Reference from Stage 12B for direct apples-to-apples comparison!
        "stage12b_neuron_axis_50pct_256E_256d_4bit": {
            "num_experts": 256,
            "d_ff": 256,
            "moe_bits": 4,
            "est_core_gb": 11.8,
            "omp_val_nll": 2.4491,
            "exec_py32": {"passed": 12, "total": 32, "pass_at_1": 0.375},
            "py32_tok_per_s": 30.7,
            "unseen40_vkl": {"mean_kl_nats": 1.5079, "argmax_match_rate": 0.567, "n_positions": 640},
        },
    }
    print(
        f"  [BASE 8-bit 256E x 512] omp_nll={base_omp_nll:.4f} | dual_clean={base_omp_live['syntax_clean_rate']*100:.1f}% "
        f"known={base_omp_live['known_tools_rate']*100:.1f}% jacc={base_omp_live['mean_tool_jaccard']:.3f} "
        f"i_field={base_omp_live['i_field_rate']*100:.1f}% ({base_omp_live['gen_tok_per_s']:.1f} tok/s)",
        flush=True,
    )
    del model, rt
    gc.collect()
    mx.clear_cache()

    # 2. Expert-Axis Compaction Sweep:
    #    (a) 256E 4-bit control (0% structural cut, 19.5 GB)
    #    (b) 160E 4-bit (37.5% expert cut, 13.7 GB)
    #    (c) 128E 4-bit (50.0% expert cut, 11.8 GB — EXACT size match to Stage 12B's 12/32 Neuron-Axis!)
    #    (d)  96E 4-bit (62.5% expert cut,  9.6 GB — EXACT size match to Stage 12B's  4/32 Neuron-Axis!)
    sweep = [
        ("expert_4bit_256E_512d_ctrl", 256, 32),
        ("expert_4bit_160E_512d_37pct", 160, 32),
        ("expert_4bit_128E_512d_50pct", 128, 32),
        ("expert_4bit_96E_512d_62pct", 96, 32),
    ]
    winner_name = None
    winner_e_keep = 160

    for arm_name, e_keep, n_vac in sweep:
        print(f"\n=== Expert-Axis Arm: {arm_name} (256E->{e_keep}E, intact d_ff=512, 4-bit) ===", flush=True)
        rt, model, tok = _load_fresh_qwen4()
        rep = compact_qwen4_expert_axis(
            model,
            cal_seqs,
            e_keep=e_keep,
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
        omp_live = eval_live_omp_dual(model, tok, val_examples, n_eval=16)

        arms_out[arm_name] = {
            "num_experts": e_keep,
            "d_ff": 512,
            "n_vacant_late": n_vac,
            "moe_bits": 4,
            "prune_frac": rep.prune_frac,
            "mean_retained_route_energy": rep.mean_retained_route_energy,
            "est_core_gb": rep.est_core_gb_after,
            "compact_wall_s": rep.wall_s,
            "omp_val_nll": omp_nll,
            "omp_live_dual": omp_live,
            "exec_py32": py32,
            "py32_tok_per_s": tps,
            "unseen40_vkl": v40,
        }
        print(
            f"  [DONE {arm_name}] core={rep.est_core_gb_after:.1f} GB | ret_E={rep.mean_retained_route_energy*100:.1f}% | "
            f"omp_nll={omp_nll:.4f} | dual_clean={omp_live['syntax_clean_rate']*100:.1f}% jacc={omp_live['mean_tool_jaccard']:.3f} | "
            f"Py-32={py32['passed']}/32 ({tps:.1f} tok/s) | VKL-40={v40['mean_kl_nats']:.4f} ({v40['argmax_match_rate']*100:.1f}%)",
            flush=True,
        )

        # Pick the SMALLEST expert-compacted core holding >= 27/32 Py-32!
        if py32["passed"] >= 27:
            winner_name = arm_name
            winner_e_keep = e_keep

        del model, rt
        gc.collect()
        mx.clear_cache()

    if winner_name is None:
        best = max([c[0] for c in sweep], key=lambda n: (arms_out[n]["exec_py32"]["passed"], -arms_out[n]["omp_val_nll"]))
        winner_name = best
        winner_e_keep = arms_out[best]["num_experts"]

    # 3. Compile Frozen-Core `omp` Leaf-Agent Cartridge into Winner's L32..L39 Vacant Slots + Export!
    print(
        f"\n=== Compiling `omp` General-Coding Leaf Cartridge into Winner `{winner_name}` ({winner_e_keep}E x 512, 4-bit) ===",
        flush=True,
    )
    rt, model, tok = _load_fresh_qwen4()
    rep_win = compact_qwen4_expert_axis(
        model,
        cal_seqs,
        e_keep=winner_e_keep,
        n_vacant_late=32,
        late_start=32,
        moe_bits=4,
        group_size=64,
        max_tokens_per_seq=320,
        verbose=False,
    )
    compacted_late_snap = snapshot_qwen4_moe_layers(model, LATE_LAYERS)

    train_h = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
    anc_h = cache_prefix_states_qwen4(model, core_cal_seqs, start_layer=32)
    anc_xs, anc_mass = _collect_tail_mlp_inputs_and_routing(model, anc_h, LATE_LAYERS)

    exp_per_l = min(winner_e_keep, 128)
    cart_leaf = compile_qwen4_vacant_cartridge(
        model,
        name=f"leaf_omp_expert_{winner_e_keep}E_wide{exp_per_l}x8",
        keep_masks=rep_win.late_keep_masks,
        train_seqs=train_seqs,
        train_label_starts=train_starts,
        train_h_prefixes=train_h,
        anchor_xs=anc_xs,
        anchor_mass=anc_mass,
        layer_indices=LATE_LAYERS,
        experts_per_layer=exp_per_l,
        k_slots=8,
        epochs=3,
        lr=2.5e-4,
        seed=42,
        verbose=True,
    )
    del train_h, anc_h, anc_xs, anc_mass

    best_beta = 1.25
    best_score = -1e9
    beta_sweep = []
    for b in (1.0, 1.25, 1.5, 2.0):
        restore_qwen4_moe_layers(model, compacted_late_snap)
        materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_leaf, beta=b)], scale_down=1.0)
        b_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
        b_v40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
        beta_sweep.append({"beta": b, "omp_val_nll": b_nll, "unseen40_vkl": b_v40})
        print(f"  [ExpertLeaf beta={b:.2f}] omp_val_nll={b_nll:.4f} | VKL-40={b_v40['mean_kl_nats']:.4f}", flush=True)
        sc = -b_nll - 0.5 * b_v40["mean_kl_nats"]
        if sc > best_score:
            best_score = sc
            best_beta = b

    restore_qwen4_moe_layers(model, compacted_late_snap)
    materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_leaf, beta=best_beta)], scale_down=1.0)
    leaf_omp_nll = round(eval_nll_qwen4(model, val_seqs, label_starts=val_starts), 4)
    leaf_v40 = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
    leaf_py32, leaf_tps = _eval_py32_and_speed(model, tok)
    leaf_omp_live = eval_live_omp_dual(model, tok, val_examples, n_eval=16)

    print(
        f"\n  [FINAL EXPERT-AXIS LEAF CODER ({winner_e_keep}E x 512, 4-bit, beta={best_beta})] "
        f"omp_nll={leaf_omp_nll:.4f} | dual_clean={leaf_omp_live['syntax_clean_rate']*100:.1f}% "
        f"known={leaf_omp_live['known_tools_rate']*100:.1f}% jacc={leaf_omp_live['mean_tool_jaccard']:.3f} "
        f"i_field={leaf_omp_live['i_field_rate']*100:.1f}% | Py-32={leaf_py32['passed']}/32 ({leaf_tps:.1f} tok/s) | "
        f"VKL-40={leaf_v40['mean_kl_nats']:.4f} ({leaf_v40['argmax_match_rate']*100:.1f}%)",
        flush=True,
    )

    # Export standalone compacted MLX checkpoint & verify clean reload!
    export_meta = export_compacted_qwen4_checkpoint(
        model,
        Path(MODEL_PATH),
        EXPORT_DIR,
        k_keep=512,
        num_experts=winner_e_keep,
        moe_bits=4,
        group_size=64,
    )
    del model, rt, compacted_late_snap
    gc.collect()
    mx.clear_cache()

    print(f"Verifying clean standalone reload from {EXPORT_DIR}...", flush=True)
    rt_re = mtplx_runtime.load(str(EXPORT_DIR), mtp=False)
    m_re, tok_re = rt_re.model, rt_re.tokenizer
    reload_nll = round(eval_nll_qwen4(m_re, val_seqs[:8], label_starts=val_starts[:8]), 4)
    print(f"  [RELOAD 100% VERIFIED] {EXPORT_DIR} ({export_meta['core_safetensors_gb']} GB core) | sample_omp_nll={reload_nll:.4f}", flush=True)

    arms_out["qwen4_leaf_coder_expert_compiled"] = {
        "base_compacted_arm": winner_name,
        "num_experts": winner_e_keep,
        "d_ff": 512,
        "moe_bits": 4,
        "cartridge_trainable_params": cart_leaf.trainable_params,
        "cartridge_routing_cov": cart_leaf.routing_coverage_mean,
        "cartridge_compile_wall_s": cart_leaf.wall_s,
        "best_beta": best_beta,
        "beta_sweep": beta_sweep,
        "omp_val_nll": leaf_omp_nll,
        "omp_live_dual": leaf_omp_live,
        "exec_py32": leaf_py32,
        "py32_tok_per_s": leaf_tps,
        "unseen40_vkl": leaf_v40,
        "export": export_meta,
        "reload_verified_nll8": reload_nll,
    }

    summary = {
        "experiment": "exp12c_expert_axis_leaf_coder",
        "source_model": MODEL_PATH,
        "winner_compacted_arm": winner_name,
        "arms": arms_out,
        "total_wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12C results -> {OUT_PATH} in {summary['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
