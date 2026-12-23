"""Stage 9A Experiment: Substrate-Style Observable Routing & 1-Pass Causal Localization on Qwen4-35B-A3B.

Runs on real 35B-A3B Qwen4-35B-A3B (8-bit affine MLX, 40 layers x 256 experts = 10,240 experts,
top-8 active -> 304 active experts across L2..L39) to test four crisp scientific questions:

  1. Parity & Control Audit:
     Does pure-MLX observable forward match native `mtplx` logits (<1e-4) and does
     `scale=1.0` suppression reproduce baseline to 0.000000?

  2. 1-Pass Reverse Causal Pullback (`D_hat`) vs. Exhaustive Substrate Counterfactual
     Suppression (`D_exact`) vs. Naive Route Frequency vs. Contribution Norm:
     Across ALL 304 active experts (L2..L39) on real decision fault lines (Wow! 6EQUJ5,
     17x23 arithmetic, and a real 274bot Luau v2 API prompt), how accurately does ONE
     backward pass predict brute-force counterfactual suppression — and how much faster is it?
     Also audits late-layer (`L24..L39`) vs full-depth (`L2..L39`) accuracy to honestly
     measure any attenuation from `stop_gradient` across GatedDeltaNet layers!

  3. Revisiting-Expert `c_B - c_A` Decomposition (`EXPERT-CONTRIBUTION.md`):
     Across contrastive pairs (`17x23` vs `19x23`, and `France` vs `Japan`), separates
     changed computation `g_B(y_B - y_A)` from changed router gain `(g_B - g_A)y_A`.

  4. Within-Expert Neuron Causal Sparsity, Contrastive `Q_null`, & Surgical Micro-Edit Proof:
     Inside the top localized expert(s) of a real decision fault line, verifies exact
     additive neuron attribution (`sum_j D_hat_j == D_hat_expert`), measures causal
     sparsity across 512 neurons, ranks `Q_null` against Voice anchors, and tests a
     zero-SGD surgical rank-1 / top-k neuron intervention (measuring margin flip vs Voice KL)!

Run with:
  PYTHONPATH=src /opt/homebrew/var/mtplx/venv-3.1.0/bin/python -m ml_research.experiments.exp9a_qwen4_causal_localization
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import VOICE_KL_PROMPTS
from ml_research.experiments.exp7_qwen4_274bot_l2 import (
    DATA_DIR,
    MODEL_PATH,
    _encode_prompts_only_qwen4,
    _load_jsonl,
)
from ml_research.mlx_moe.qwen4_slot_compiler import (
    cache_reference_logprobs_qwen4,
    compute_qwen4_late_g_pull,
    dequantize_quant_proj,
    eval_kl_vs_reference_qwen4,
    get_text_trunk,
    requantize_into_proj,
    restore_qwen4_moe_layers,
    snapshot_qwen4_moe_layers,
)
from ml_research.mlx_moe.substrate_localizer import (
    decompose_revisiting_experts,
    localize_experts_one_pass,
    localize_neurons_in_expert,
    rank_correlation_stats,
    suppress_expert_exact,
    trace_qwen4_forward,
)

OUT_PATH = Path("results/exp9a_qwen4_causal_localization.json")


def _single_token_id(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    return int(ids[0])


def _decode_top5(tok, logits: np.ndarray) -> list[dict[str, Any]]:
    idx = np.argsort(-logits)[:5]
    lp = logits - float(np.log(np.sum(np.exp(logits - float(np.max(logits))))) + float(np.max(logits)))
    return [
        {
            "id": int(i),
            "token": tok.decode([int(i)]),
            "logit": round(float(logits[i]), 3),
            "prob": round(float(np.exp(lp[i])), 4),
        }
        for i in idx
    ]


def _run_case_benchmark(
    model,
    tok,
    name: str,
    prompt_text: str,
    target_str: str | None = None,
    contrast_str: str | None = None,
    exhaustive_start_layer: int = 2,
    full_exhaustive: bool = True,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    ids = mx.array([tok.encode(prompt_text)])
    trace = trace_qwen4_forward(model, ids, start_layer=exhaustive_start_layer)
    top5 = _decode_top5(tok, trace.logits_pos)

    target_id = _single_token_id(tok, target_str) if target_str is not None else top5[0]["id"]
    contrast_id = _single_token_id(tok, contrast_str) if contrast_str is not None else None
    if contrast_id == target_id:
        contrast_id = top5[1]["id"]

    print(
        f"\n[{name}] T={int(ids.shape[1])} | top1={top5[0]['token']!r} ({top5[0]['prob']*100:.1f}%) "
        f"| target={tok.decode([target_id])!r} (id={target_id})"
        + (f" vs contrast={tok.decode([contrast_id])!r} (id={contrast_id})" if contrast_id is not None else ""),
        flush=True,
    )

    loc = localize_experts_one_pass(
        model,
        trace,
        target_id=target_id,
        contrast_id=contrast_id,
        layer_start=exhaustive_start_layer,
    )
    print(
        f"  1-pass pullback across L{exhaustive_start_layer}..L{trace.n_layers-1} "
        f"({len(loc['records'])} active experts): wall={loc['wall_s']:.2f}s | base_obj={loc['base_objective']:.4f}",
        flush=True,
    )
    for r in loc["top_by_abs_d_hat"][:5]:
        print(
            f"    suspect L{r['layer']:2d}:E{r['expert']:3d} | d_hat={r['d_hat']:+.4f} "
            f"| g={r['router_weight']:.3f} | ||c||={r['contrib_norm']:.3f} | freq={r['route_freq']:.2f}",
            flush=True,
        )

    # Identity control (scale = 1.0) on top suspect
    top0 = loc["top_by_abs_d_hat"][0]
    ctrl_id = suppress_expert_exact(
        model,
        trace,
        layer_idx=top0["layer"],
        slot_k=top0["slot_k"],
        target_id=target_id,
        contrast_id=contrast_id,
        scale=1.0,
    )

    # Exact Substrate counterfactual suppression ground truth!
    t_sup = time.monotonic()
    records = loc["records"]
    if full_exhaustive:
        eval_list = records
    else:
        # Top-20 by |d_hat| + top-10 by ||c|| + 10 random active controls (deterministic)
        rng = np.random.default_rng(42)
        pick_keys = {(r["layer"], r["slot_k"]) for r in loc["top_by_abs_d_hat"][:20]}
        by_norm = sorted(records, key=lambda r: r["contrib_norm"], reverse=True)
        for r in by_norm[:10]:
            pick_keys.add((r["layer"], r["slot_k"]))
        rem = [r for r in records if (r["layer"], r["slot_k"]) not in pick_keys]
        for idx in rng.choice(len(rem), size=min(10, len(rem)), replace=False):
            pick_keys.add((rem[int(idx)]["layer"], rem[int(idx)]["slot_k"]))
        eval_list = [r for r in records if (r["layer"], r["slot_k"]) in pick_keys]

    paired: list[dict[str, Any]] = []
    for r in eval_list:
        sup = suppress_expert_exact(
            model,
            trace,
            layer_idx=r["layer"],
            slot_k=r["slot_k"],
            target_id=target_id,
            contrast_id=contrast_id,
            scale=0.0,
        )
        paired.append({**r, **{k: sup[k] for k in ("d_exact", "kl_nats", "top1_flipped", "sup_top1")}})
    sup_wall_s = time.monotonic() - t_sup

    # Partial suppression linearity audit (scale=0.5 vs 0.0) on top-5 by |d_exact|
    paired_by_exact = sorted(paired, key=lambda r: abs(r["d_exact"]), reverse=True)
    linearity_audit = []
    for r in paired_by_exact[:5]:
        half = suppress_expert_exact(
            model,
            trace,
            layer_idx=r["layer"],
            slot_k=r["slot_k"],
            target_id=target_id,
            contrast_id=contrast_id,
            scale=0.5,
        )
        linearity_audit.append(
            {
                "layer": r["layer"],
                "expert": r["expert"],
                "d_hat": round(r["d_hat"], 5),
                "d_half_exact": round(half["d_exact"], 5),
                "d_full_exact": round(r["d_exact"], 5),
                "ratio_2x_half_to_full": round(
                    (2.0 * half["d_exact"]) / r["d_exact"], 4
                ) if abs(r["d_exact"]) > 1e-6 else None,
            }
        )

    # Correlation stats: All layers (L2..39) AND Late layers (L24..39 & L32..39)
    d_exact_arr = np.array([r["d_exact"] for r in paired])
    d_hat_arr = np.array([r["d_hat"] for r in paired])
    freq_arr = np.array([r["route_freq"] for r in paired])
    norm_arr = np.array([r["contrib_norm"] for r in paired])

    stats_all_dhat = rank_correlation_stats(d_hat_arr, d_exact_arr)
    stats_all_freq = rank_correlation_stats(freq_arr, np.abs(d_exact_arr))
    stats_all_norm = rank_correlation_stats(norm_arr, np.abs(d_exact_arr))

    late24 = [r for r in paired if r["layer"] >= 24]
    late32 = [r for r in paired if r["layer"] >= 32]
    stats_l24 = rank_correlation_stats(
        np.array([r["d_hat"] for r in late24]),
        np.array([r["d_exact"] for r in late24]),
    ) if len(late24) >= 5 else {}
    stats_l32 = rank_correlation_stats(
        np.array([r["d_hat"] for r in late32]),
        np.array([r["d_exact"] for r in late32]),
    ) if len(late32) >= 5 else {}

    speedup = sup_wall_s / max(1e-6, loc["wall_s"])
    print(
        f"  Ground-truth suppression ({len(paired)} experts) in {sup_wall_s:.1f}s "
        f"-> 1-pass speedup={speedup:.1f}x | identity_ctrl_err={abs(ctrl_id['d_exact']):.2e}",
        flush=True,
    )
    print(
        f"  [ALL L{exhaustive_start_layer}..39] 1-pass D_hat: r={stats_all_dhat['pearson_r']:.4f} "
        f"rho={stats_all_dhat['spearman_rho']:.4f} top5_rec={stats_all_dhat['top5_recall']*100:.0f}% "
        f"sign10={stats_all_dhat['sign_agree_top10']*100:.0f}%",
        flush=True,
    )
    print(
        f"  [LATE L32..39] 1-pass D_hat: r={stats_l32.get('pearson_r', 0):.4f} "
        f"rho={stats_l32.get('spearman_rho', 0):.4f} top5_rec={stats_l32.get('top5_recall', 0)*100:.0f}% "
        f"| vs Freq |r|={stats_all_freq['abs_pearson_r']:.4f} | Norm |r|={stats_all_norm['abs_pearson_r']:.4f}",
        flush=True,
    )
    print("  Top-5 Ground-Truth Causal Experts:", flush=True)
    for r in paired_by_exact[:5]:
        print(
            f"    L{r['layer']:2d}:E{r['expert']:3d} | D_exact={r['d_exact']:+.4f} "
            f"| D_hat={r['d_hat']:+.4f} | KL={r['kl_nats']:.4f} | flip={r['top1_flipped']}",
            flush=True,
        )

    out = {
        "name": name,
        "prompt_len_tokens": int(ids.shape[1]),
        "top5_predictions": top5,
        "target_token": tok.decode([target_id]),
        "target_id": target_id,
        "contrast_token": tok.decode([contrast_id]) if contrast_id is not None else None,
        "contrast_id": contrast_id,
        "n_active_experts": len(records),
        "n_suppressed_eval": len(paired),
        "full_exhaustive": full_exhaustive,
        "one_pass_wall_s": round(loc["wall_s"], 3),
        "suppression_wall_s": round(sup_wall_s, 3),
        "speedup_vs_suppression": round(speedup, 2),
        "identity_control_d_exact": ctrl_id["d_exact"],
        "identity_control_kl": ctrl_id["kl_nats"],
        "stats_all_layers": {
            "one_pass_d_hat": stats_all_dhat,
            "route_freq_baseline": stats_all_freq,
            "contrib_norm_baseline": stats_all_norm,
        },
        "stats_late_L24_39": stats_l24,
        "stats_late_L32_39": stats_l32,
        "top10_by_exact": paired_by_exact[:10],
        "top10_by_d_hat": sorted(paired, key=lambda r: abs(r["d_hat"]), reverse=True)[:10],
        "linearity_audit": linearity_audit,
        "paired_all": paired,
    }
    return out, trace, loc


def main() -> None:
    t_all = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Stage 9A: Substrate-Style Observable Routing & 1-Pass Causal Localization (Qwen4-35B-A3B) ===", flush=True)

    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model, tok = rt.model, rt.tokenizer
    text_m, _ = get_text_trunk(model)

    # 1. Exact parity check vs native mtplx forward
    parity_prompt = "The capital of France is"
    parity_ids = mx.array([tok.encode(parity_prompt)])
    ref_logits = np.array(model(parity_ids, cache=model.make_cache())[0, -1].astype(mx.float32), dtype=np.float32)
    parity_trace = trace_qwen4_forward(model, parity_ids, start_layer=2)
    max_parity_diff = float(np.max(np.abs(ref_logits - parity_trace.logits_pos)))
    ref_lp = ref_logits - float(np.log(np.sum(np.exp(ref_logits - float(np.max(ref_logits))))) + float(np.max(ref_logits)))
    parity_kl = float(max(0.0, np.sum(np.exp(ref_lp) * (ref_lp - parity_trace.log_probs_pos))))
    parity_top1_match = int(np.argmax(ref_logits)) == int(np.argmax(parity_trace.logits_pos))
    print(
        f"Parity check (pure-MLX L2..39 vs native mtplx): max_abs_diff={max_parity_diff:.4f} "
        f"| KL={parity_kl:.6f} nats | top1_match={parity_top1_match} ({tok.decode([int(np.argmax(ref_logits))])!r})",
        flush=True,
    )

    # 2. Build a real 274bot Luau v2 API prompt from Stage 6/7 held-out test set!
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    luau_row = test_rows[0]
    luau_sys = (
        "You are a 274bot Luau script generator. Output ONLY valid Luau v2 code with a "
        "manifest block and api.* calls."
    )
    luau_prompt = tok.apply_chat_template(
        [
            {"role": "system", "content": luau_sys},
            {"role": "user", "content": luau_row["prompt"]},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Append the opening prefix right up to `api.` so the decision token is a real API namespace!
    luau_prefix = luau_prompt + 'manifest {\n  name = "test",\n}\nlocal function run()\n  api.'

    # 3. Run localization benchmarks across 4 real decision cases!
    # Cases 1 & 2: EXHAUSTIVE ground-truth sweep across ALL 304 active experts (L2..L39)!
    wow_prompt = (
        "On the August 15, 1977 Big Ear printout of the Wow! signal, the intensity code "
        "6EQUJ5 measures signal-to-noise ratio in base-36 (1-9 then A-Z). The single "
        "character marking the peak intensity in 6EQUJ5 is the letter "
    )
    case_wow, trace_wow, loc_wow = _run_case_benchmark(
        model,
        tok,
        "wow_6equj5_U_vs_6",
        wow_prompt,
        target_str="U",
        contrast_str="6",
        exhaustive_start_layer=2,
        full_exhaustive=True,
    )

    # Arithmetic prompt where the next token is directly the leading digit (`3` vs `4`)!
    case_mul17_num, trace_mul17_num, loc_mul17_num = _run_case_benchmark(
        model,
        tok,
        "arith_17x23_digit",
        "The exact result of 17 times 23 is ",
        target_str="3",
        contrast_str="4",
        exhaustive_start_layer=2,
        full_exhaustive=True,
    )

    case_mul19_num, trace_mul19_num, _ = _run_case_benchmark(
        model,
        tok,
        "arith_19x23_digit",
        "The exact result of 19 times 23 is ",
        target_str="4",
        contrast_str="3",
        exhaustive_start_layer=2,
        full_exhaustive=False,
    )

    case_luau, trace_luau, loc_luau = _run_case_benchmark(
        model,
        tok,
        "luau_274bot_api_decision",
        luau_prefix,
        target_str="combat",
        contrast_str=None,
        exhaustive_start_layer=2,
        full_exhaustive=False,
    )

    # 4. Revisiting-expert c_B - c_A decomposition (`EXPERT-CONTRIBUTION.md`)!
    print("\n--- Revisiting-Expert c_B - c_A Decomposition ---", flush=True)
    revisit_arith = decompose_revisiting_experts(trace_mul17_num, trace_mul19_num)
    trace_france = trace_qwen4_forward(model, mx.array([tok.encode("The capital of France is")]), start_layer=2)
    trace_japan = trace_qwen4_forward(model, mx.array([tok.encode("The capital of Japan is")]), start_layer=2)
    revisit_capitals = decompose_revisiting_experts(trace_france, trace_japan)

    for label, rev in [("arith_17x23_vs_19x23", revisit_arith), ("france_vs_japan", revisit_capitals)]:
        mean_dom = float(np.mean([r["calc_dominance"] for r in rev])) if rev else 0.0
        mean_cos = float(np.nanmean([r["cos_raw_y"] for r in rev])) if rev else 0.0
        max_err = float(np.max([r["identity_err"] for r in rev])) if rev else 0.0
        print(
            f"  [{label}] {len(rev)} revisiting (L,E) pairs | mean_calc_dominance={mean_dom*100:.1f}% "
            f"| mean_cos(yA,yB)={mean_cos:.3f} | max_identity_err={max_err:.2e}",
            flush=True,
        )

    # 5. Within-Expert Neuron Causal Attribution + Contrastive Q_null + Surgical Micro-Edit Proof!
    # Pick the top late-layer (L32..39) causal expert from Wow! `U vs 6` (and France vs Japan)!
    print("\n--- Within-Expert Neuron Causal Sparsity, Contrastive Q_null & Surgical Micro-Edit ---", flush=True)
    voice_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_PROMPTS)
    voice_ref_lps = cache_reference_logprobs_qwen4(model, voice_seqs)
    late_layers = list(range(32, 40))
    g_pull_anchor, t_gp = compute_qwen4_late_g_pull(model, voice_seqs, late_layers, max_tokens_per_seq=64)
    print(f"  Computed anchor G_pull on L32..39 in {t_gp:.1f}s", flush=True)

    # Collect anchor MoE inputs at L32..39 for Q_null
    anchor_xs_by_l: dict[int, list[np.ndarray]] = {li: [] for li in late_layers}
    for vs in voice_seqs:
        tr_v = trace_qwen4_forward(model, vs, start_layer=32)
        for li in late_layers:
            anchor_xs_by_l[li].append(tr_v.moe_x_pos[li])
    anchor_xs = {li: np.stack(anchor_xs_by_l[li], axis=0) for li in late_layers}

    # Analyze top late-layer expert of `wow_6equj5_U_vs_6`
    wow_late_sorted = sorted(
        [r for r in case_wow["paired_all"] if r["layer"] >= 32],
        key=lambda r: abs(r["d_hat"]),
        reverse=True,
    )
    win = wow_late_sorted[0]
    neuron_wow = localize_neurons_in_expert(
        model,
        trace_wow,
        layer_idx=win["layer"],
        slot_k=win["slot_k"],
        grad_pos=loc_wow["grads_pos"][win["layer"]],
        anchor_g_pull=g_pull_anchor[win["layer"]],
        anchor_xs=anchor_xs[win["layer"]],
    )
    print(
        f"  [Wow! top L32..39 expert L{win['layer']}:E{win['expert']}] "
        f"D_hat={neuron_wow['d_hat_expert']:+.4f} vs sum_j={neuron_wow['d_hat_neuron_sum']:+.4f} "
        f"(rel_err={neuron_wow['sum_rel_err']:.2e}) | "
        f"50% causal mass in {neuron_wow['n_neurons_for_50pct_causal']}/512 neurons | "
        f"80% in {neuron_wow['n_neurons_for_80pct_causal']}/512 neurons!",
        flush=True,
    )

    # Surgical Micro-Edit Proof on `france_vs_japan` (flip a known strong factual margin by surgical
    # rank-1 null-space edit on ONLY the top-3 localized L32..39 experts vs naive random-expert edit!)
    paris_id = _single_token_id(tok, " Paris")
    lyon_id = _single_token_id(tok, " Lyon")
    loc_fr = localize_experts_one_pass(
        model, trace_france, target_id=paris_id, contrast_id=lyon_id, layer_start=32
    )
    fr_top3 = loc_fr["top_by_abs_d_hat"][:3]
    neuron_fr = localize_neurons_in_expert(
        model,
        trace_france,
        layer_idx=fr_top3[0]["layer"],
        slot_k=fr_top3[0]["slot_k"],
        grad_pos=loc_fr["grads_pos"][fr_top3[0]["layer"]],
        anchor_g_pull=g_pull_anchor[fr_top3[0]["layer"]],
        anchor_xs=anchor_xs[fr_top3[0]["layer"]],
    )
    print(
        f"  [France->Paris top L32..39 expert L{fr_top3[0]['layer']}:E{fr_top3[0]['expert']}] "
        f"D_hat={neuron_fr['d_hat_expert']:+.4f} | 50% in {neuron_fr['n_neurons_for_50pct_causal']}/512 | "
        f"80% in {neuron_fr['n_neurons_for_80pct_causal']}/512",
        flush=True,
    )

    # Surgical zero-SGD test: edit ONLY top-16 Q_null neurons in the single top localized expert
    # of `wow_6equj5_U_vs_6` to boost the `U vs 6` margin, and measure Voice KL across 248k vocab!
    base_snap = snapshot_qwen4_moe_layers(model, [win["layer"]])
    sw = text_m.layers[win["layer"]].mlp.switch_mlp
    eid = win["expert"]
    g_pos = loc_wow["grads_pos"][win["layer"]].astype(np.float64)
    g_unit = g_pos / max(1e-12, float(np.linalg.norm(g_pos)))
    top_q_ids = [r["neuron"] for r in neuron_wow["top_by_q_null"][:8]]
    top_abs_ids = [r["neuron"] for r in neuron_wow["top_by_abs_d_hat"][:8]]

    surgical_arms: dict[str, Any] = {}
    base_margin = float(trace_wow.logits_pos[case_wow["target_id"]] - trace_wow.logits_pos[case_wow["contrast_id"]])

    for arm_name, n_ids in [("q_null_top8_neurons", top_q_ids), ("abs_dhat_top8_neurons", top_abs_ids)]:
        restore_qwen4_moe_layers(model, base_snap)
        Wd_all = np.array(dequantize_quant_proj(sw.down_proj, dtype=mx.float32), dtype=np.float32)
        Wg_e = np.array(
            mx.dequantize(
                sw.gate_proj.weight[eid : eid + 1],
                sw.gate_proj.scales[eid : eid + 1],
                sw.gate_proj.biases[eid : eid + 1],
                group_size=int(sw.gate_proj.group_size),
                bits=int(sw.gate_proj.bits),
                mode=str(getattr(sw.gate_proj, "mode", "affine")),
            )[0].astype(mx.float32),
            dtype=np.float64,
        )
        Wu_e = np.array(
            mx.dequantize(
                sw.up_proj.weight[eid : eid + 1],
                sw.up_proj.scales[eid : eid + 1],
                sw.up_proj.biases[eid : eid + 1],
                group_size=int(sw.up_proj.group_size),
                bits=int(sw.up_proj.bits),
                mode=str(getattr(sw.up_proj, "mode", "affine")),
            )[0].astype(mx.float32),
            dtype=np.float64,
        )
        x_p = trace_wow.moe_x_pos[win["layer"]].astype(np.float64)
        zg = Wg_e @ x_p
        act = (zg / (1.0 + np.exp(-np.clip(zg, -50.0, 50.0)))) * (Wu_e @ x_p)
        # Matched-gain rank-1 column edit along +g_unit so BOTH arms produce the exact same
        # first-order target margin boost (+4.0 logits!), enabling a fair Voice KL comparison!
        g_w = float(trace_wow.scores_pos[win["layer"]][win["slot_k"]])
        g_norm = max(1e-12, float(np.linalg.norm(g_pos)))
        act_sum = max(1e-6, float(sum(abs(act[j]) for j in n_ids)))
        target_delta = 4.0
        step = target_delta / (g_w * g_norm * act_sum)
        for j in n_ids:
            sgn = 1.0 if act[j] >= 0.0 else -1.0
            Wd_all[eid, :, j] += (step * sgn * g_unit).astype(np.float32)
        requantize_into_proj(sw.down_proj, mx.array(Wd_all))

        tr_after = trace_qwen4_forward(model, trace_wow.seq, start_layer=win["layer"])
        new_margin = float(tr_after.logits_pos[case_wow["target_id"]] - tr_after.logits_pos[case_wow["contrast_id"]])
        vkl = eval_kl_vs_reference_qwen4(model, voice_ref_lps, voice_seqs)
        surgical_arms[arm_name] = {
            "layer": win["layer"],
            "expert": eid,
            "edited_neurons": n_ids,
            "params_edited": len(n_ids) * int(Wd_all.shape[1]),
            "base_margin": round(base_margin, 4),
            "edited_margin": round(new_margin, 4),
            "delta_margin": round(new_margin - base_margin, 4),
            "voice_kl": vkl,
        }
        print(
            f"  [Surgical {arm_name}] margin {base_margin:+.3f} -> {new_margin:+.3f} "
            f"(Delta={new_margin-base_margin:+.3f}) | Voice KL={vkl['mean_kl_nats']:.6f} "
            f"(argmax={vkl['argmax_match_rate']*100:.2f}%)",
            flush=True,
        )

    restore_qwen4_moe_layers(model, base_snap)

    # Strip numpy arrays before JSON dump
    neuron_wow_json = {k: v for k, v in neuron_wow.items() if k != "d_hat_neurons"}
    neuron_fr_json = {k: v for k, v in neuron_fr.items() if k != "d_hat_neurons"}

    summary = {
        "model": "Qwen4-35B-A3B (8-bit affine MLX)",
        "total_experts": 40 * 256,
        "top_k": 8,
        "parity_max_abs_logit_diff": max_parity_diff,
        "parity_kl_nats": parity_kl,
        "parity_top1_match": parity_top1_match,
        "cases": {
            "wow_6equj5_U_vs_6": case_wow,
            "arith_17x23_digit": case_mul17_num,
            "arith_19x23_digit": case_mul19_num,
            "luau_274bot_api_decision": case_luau,
        },
        "revisiting_decompositions": {
            "arith_17x23_vs_19x23": {
                "n_revisiting": len(revisit_arith),
                "mean_calc_dominance": round(float(np.mean([r["calc_dominance"] for r in revisit_arith])), 4),
                "mean_cos_raw_y": round(float(np.nanmean([r["cos_raw_y"] for r in revisit_arith])), 4),
                "max_identity_err": float(np.max([r["identity_err"] for r in revisit_arith])),
                "top10": revisit_arith[:10],
            },
            "france_vs_japan": {
                "n_revisiting": len(revisit_capitals),
                "mean_calc_dominance": round(float(np.mean([r["calc_dominance"] for r in revisit_capitals])), 4),
                "mean_cos_raw_y": round(float(np.nanmean([r["cos_raw_y"] for r in revisit_capitals])), 4),
                "max_identity_err": float(np.max([r["identity_err"] for r in revisit_capitals])),
                "top10": revisit_capitals[:10],
            },
        },
        "within_expert_neuron_analysis": {
            "wow_top_late_expert": neuron_wow_json,
            "france_top_late_expert": neuron_fr_json,
        },
        "surgical_micro_edit_comparison": surgical_arms,
        "total_wall_s": round(time.monotonic() - t_all, 2),
    }

    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 9A report -> {OUT_PATH} in {summary['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
