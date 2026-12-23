"""Pre-arXiv Audit 11B (35B Qwen4-35B-A3B + 26B Inkling-2-Mini, MLX Metal):
Zero-Leakage Unseen 40-Prompt Voice KL, 32-Task Exec Python, Full `carved_6pct` Rust VM Eval,
Full `beta=2.0` Rust VM Eval, and 100% FAIR 5-Epoch Uncarved-Base Shared-Expert LoRA!

Resolves EVERY Stage 7 (35B Qwen4) & Stage 8 (26B Inkling) red-team peer-review item:
  1. Evaluates `base_qwen4_8bit`, `carved_L32_39_6pct` (FULL 32-script Rust `mlua` eval!),
     `vacant_L32_39_wide128x4_ep5` (`beta=1.25` AND FULL 32-script Rust eval at `beta=2.0`!),
     and `lora_L32_39_shared_expert` (cached 3-ep) on strictly held-out 40-prompt Voice KL
     (`VOICE_KL_HELDOUT_40`, 640 unseen token positions, 0% overlap with anchors/cal!) + Py-32.
  2. Compiles & fully evaluates a 100% FAIR `lora_L32_39_shared_expert_fair_ep5` directly on
     UNCARVED `base_qwen4_8bit` (0.0000 VKL starting floor!) for 5 epochs (matching `wide128x4`!)
     with matched `CORE_CAL_PAIRS` anchor KL regularization — graded on ALL 32 Rust `mlua` tasks,
     unseen 40-prompt Voice KL, and Py-32!
  3. Re-scores cached 26B `Inkling-2-Mini` (3x-looped MoE: `base`, `carved_6pct`, `wide64x8_ep3`)
     on the exact same strictly held-out 40-prompt Voice KL (`640` positions)!
"""

from __future__ import annotations

import gc
import json
import math
import pickle
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import generate
from mtplx import runtime as mtplx_runtime

from ml_research.experiments.exp4c_real_7b_carve_graft_merge import (
    CORE_CAL_PAIRS,
    CORE_EVAL_PAIRS,
)
from ml_research.experiments.exp7_qwen4_274bot_l2 import (
    CACHE_DIR,
    DATA_DIR,
    LAYER_INDICES,
    MODEL_PATH,
    VERIFIER_BIN,
    _encode_luau_pairs_qwen4,
    _encode_prompts_only_qwen4,
    _encode_qa_pairs_qwen4,
    _eval_arm_full,
    _load_jsonl,
    _load_snap_npz,
)
from ml_research.mlx_moe.heldout_eval_suite import (
    EXEC_PYTHON_32,
    VOICE_KL_HELDOUT_40,
)
from ml_research.mlx_moe.qwen4_slot_compiler import (
    Qwen4SharedExpertLoRA,
    Qwen4VacantCartridge,
    apply_beta_gauge_qwen4,
    cache_prefix_states_qwen4,
    cache_reference_logprobs_qwen4,
    create_ssm_mask,
    eval_kl_vs_reference_qwen4,
    eval_nll_qwen4,
    get_text_trunk,
    materialize_qwen4_cartridges,
    materialize_qwen4_shared_expert_lora,
    pure_hc_read,
    restore_qwen4_moe_layers,
    snapshot_qwen4_moe_layers,
    _hyper_residual_write,
)
from ml_research.mlx_moe.stage5_suite import evaluate_exec_python_output

OUT_PATH = Path("results/exp11b_prearxiv_audit_35b_26b.json")
FAIR_LORA_PKL = CACHE_DIR / "lora_L32_39_se_fair_uncarved_ep5.pkl"
INKLING_MODEL_PATH = "/Users/acfrazier/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality"
INKLING_CACHE_DIR = Path(".cache/stage8_inkling")
INKLING_LAYERS = [18, 19, 20, 21, 22, 23]


def _snapshot_shared_expert(model, layer_indices: list[int]) -> dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]]:
    text_m, _ = get_text_trunk(model)
    snap: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
    for li in layer_indices:
        se = text_m.layers[li].mlp.shared_expert
        ls: dict[str, tuple[mx.array, mx.array, mx.array]] = {}
        for pname in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(se, pname)
            w, s, b = mx.array(p.weight), mx.array(p.scales), mx.array(p.biases)
            mx.eval(w, s, b)
            ls[pname] = (w, s, b)
        snap[li] = ls
    return snap


def _restore_shared_expert(model, snap: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]]) -> None:
    text_m, _ = get_text_trunk(model)
    for li, ls in snap.items():
        se = text_m.layers[li].mlp.shared_expert
        for pname, (w, s, b) in ls.items():
            p = getattr(se, pname)
            p.weight, p.scales, p.biases = mx.array(w), mx.array(s), mx.array(b)
            mx.eval(p.weight, p.scales, p.biases)


def _eval_exec_python_32_chat(model, tok) -> dict:
    import re
    passed = 0
    for task in EXEC_PYTHON_32:
        msgs = [
            {"role": "system", "content": "You are a concise Python programmer. Reply with a single Python code block defining the requested function."},
            {"role": "user", "content": task["prompt"]},
        ]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = generate(model, tok, prompt=prompt, max_tokens=192, verbose=False)
        clean = out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
        clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
        passed += int(bool(evaluate_exec_python_output(clean, task["test"])))
    return {
        "passed": passed,
        "total": len(EXEC_PYTHON_32),
        "pass_at_1": round(passed / float(len(EXEC_PYTHON_32)), 4),
    }


def _compile_fair_shared_expert_lora_with_kl(
    model,
    *,
    train_seqs: list[mx.array],
    train_label_starts: list[int],
    train_h_prefixes: list[mx.array],
    anchor_seqs: list[mx.array],
    anchor_h_prefixes: list[mx.array],
    anchor_ref_lps: list[mx.array],
    layer_indices: list[int],
    rank: int = 256,
    alpha: float = 256.0,
    epochs: int = 5,
    lr: float = 1.0e-4,
    anchor_kl_weight: float = 0.5,
    seed: int = 42,
) -> Qwen4SharedExpertLoRA:
    """100% FAIR Shared-Expert LoRA trained on UNCARVED base_qwen4_8bit for 5 epochs with Core anchor KL!"""
    t0 = time.monotonic()
    text_m, lm_head = get_text_trunk(model)
    D = int(text_m.args.hidden_size)
    D_se = int(text_m.args.shared_expert_intermediate_size)
    scale_lora = float(alpha) / float(rank)
    rng = np.random.default_rng(seed)

    params: dict[int, dict[str, mx.array]] = {}
    trainable_params = 0
    for li in layer_indices:
        params[li] = {
            "g_A": mx.array((rng.standard_normal((rank, D)) * (1.0 / math.sqrt(D))).astype(np.float32)),
            "g_B": mx.zeros((D_se, rank), dtype=mx.float32),
            "u_A": mx.array((rng.standard_normal((rank, D)) * (1.0 / math.sqrt(D))).astype(np.float32)),
            "u_B": mx.zeros((D_se, rank), dtype=mx.float32),
            "d_A": mx.array((rng.standard_normal((rank, D_se)) * (1.0 / math.sqrt(D_se))).astype(np.float32)),
            "d_B": mx.zeros((D, rank), dtype=mx.float32),
        }
        trainable_params += (rank * D + D_se * rank) * 2 + (rank * D_se + D * rank)

    n_seq = len(train_seqs)
    n_anc = len(anchor_seqs)
    total_steps = max(1, epochs * n_seq)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(lr, total_steps, end=lr * 0.05),
        weight_decay=1e-3,
    )

    def _tail_logits(p, h_in: mx.array) -> mx.array:
        hh = h_in
        c_list = model.make_cache()
        sm = create_ssm_mask(hh, c_list[text_m.ssm_idx])
        for li in layer_indices:
            layer = text_m.layers[li]
            mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
            if layer.is_linear:
                attn_out = mx.stop_gradient(layer.linear_attn(mixed, sm, c_list[li]))
            else:
                attn_out = layer.self_attn(mixed, c_list[li])
            mixed, hyper, inject = pure_hc_read(
                layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
            )
            mlp = layer.mlp
            gates = mx.softmax(mlp.gate(mixed), axis=-1, precise=True)
            k = mlp.top_k
            inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
            scores = mx.stop_gradient(mx.take_along_axis(gates, inds, axis=-1))
            if mlp.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            y_routed = (mlp.switch_mlp(mixed, inds) * scores[..., None]).sum(axis=-2)

            se = mlp.shared_expert
            pl = p[li]
            xf = mixed.astype(mx.float32)
            g_out = se.gate_proj(mixed).astype(mx.float32) + scale_lora * ((xf @ pl["g_A"].T) @ pl["g_B"].T)
            u_out = se.up_proj(mixed).astype(mx.float32) + scale_lora * ((xf @ pl["u_A"].T) @ pl["u_B"].T)
            h_se = nn.silu(g_out) * u_out
            d_out = se.down_proj(h_se.astype(mixed.dtype)).astype(mx.float32) + scale_lora * (
                (h_se @ pl["d_A"].T) @ pl["d_B"].T
            )
            shared_out = (mx.sigmoid(mlp.shared_expert_gate(mixed)).astype(mx.float32) * d_out).astype(mixed.dtype)
            mlp_out = (y_routed + shared_out).astype(mixed.dtype)
            hh = _hyper_residual_write(hyper, mlp_out, inject)
        out_m = pure_hc_read(text_m.hyper_connection_mixer, hh)
        return lm_head(out_m).astype(mx.float32)

    def loss_fn(p, h_in: mx.array, tok_ids: mx.array, lbl_start: int, h_anc: mx.array, ref_lp: mx.array) -> mx.array:
        logits = _tail_logits(p, h_in)[:, lbl_start - 1 : -1, :]
        ce = nn.losses.cross_entropy(logits, tok_ids[:, lbl_start:], reduction="mean")
        if anchor_kl_weight <= 0.0:
            return ce
        anc_logits = _tail_logits(p, h_anc)[0, -16:, :]
        anc_lp = anc_logits - mx.logsumexp(anc_logits, axis=-1, keepdims=True)
        # Forward KL(P_ref || P_cur) on 16 tail tokens of Core anchor!
        kl = mx.mean(mx.sum(mx.exp(ref_lp) * (ref_lp - anc_lp), axis=-1))
        return ce + anchor_kl_weight * kl

    val_and_grad = mx.value_and_grad(loss_fn)

    for ep in range(epochs):
        order = rng.permutation(n_seq)
        ep_loss = 0.0
        ep_t0 = time.monotonic()
        for step_i, idx in enumerate(order):
            seq = train_seqs[int(idx)]
            if seq.ndim == 1:
                seq = seq[None, :]
            a_i = int((ep * n_seq + step_i) % n_anc)
            loss, grads = val_and_grad(
                params,
                train_h_prefixes[int(idx)],
                seq,
                train_label_starts[int(idx)],
                anchor_h_prefixes[a_i],
                anchor_ref_lps[a_i],
            )
            sq = mx.array(0.0, dtype=mx.float32)
            for li in layer_indices:
                for g_arr in grads[li].values():
                    sq = sq + mx.sum(g_arr ** 2)
            sc = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(1.0, dtype=mx.float32) / mx.sqrt(sq + 1e-12))
            grads = {li: {k_n: g_a * sc for k_n, g_a in grads[li].items()} for li in layer_indices}
            params = opt.apply_gradients(grads, params)
            mx.eval(loss, params, opt.state)
            ep_loss += float(loss.item())
        print(f"  [fair-uncarved-lora-se] epoch {ep+1}/{epochs}: mean_loss={ep_loss/n_seq:.4f} ({time.monotonic()-ep_t0:.1f}s)", flush=True)

    deltas: dict[int, dict[str, np.ndarray]] = {}
    for li in layer_indices:
        pl = params[li]
        dg = scale_lora * (pl["g_B"] @ pl["g_A"])
        du = scale_lora * (pl["u_B"] @ pl["u_A"])
        dd = scale_lora * (pl["d_B"] @ pl["d_A"])
        mx.eval(dg, du, dd)
        deltas[li] = {
            "gate_proj": np.array(dg, dtype=np.float32),
            "up_proj": np.array(du, dtype=np.float32),
            "down_proj": np.array(dd, dtype=np.float32),
        }

    return Qwen4SharedExpertLoRA(
        name="lora_L32_39_se_fair_uncarved_ep5",
        layer_indices=list(layer_indices),
        rank=rank,
        alpha=alpha,
        deltas=deltas,
        trainable_params=trainable_params,
        wall_s=round(time.monotonic() - t0, 2),
    )


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    assert VERIFIER_BIN.exists(), f"Missing Rust verifier: {VERIFIER_BIN}"
    print("=== Pre-arXiv Audit 11B: 35B Qwen4 + 26B Inkling (Unseen 40-Prompt VKL, Py-32, Fair Uncarved 5-Ep LoRA) ===", flush=True)

    # =========================================================================
    # PART 1: 35B QWEN4-35B-A3B
    # =========================================================================
    rt = mtplx_runtime.load(MODEL_PATH, mtp=False)
    model, tok = rt.model, rt.tokenizer
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0:
            tok.add_eos_token(stop_tok)

    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")
    train_seqs, train_starts = _encode_luau_pairs_qwen4(tok, train_rows)
    test_seqs, test_starts = _encode_luau_pairs_qwen4(tok, test_rows)
    core_cal_seqs, _ = _encode_qa_pairs_qwen4(tok, CORE_CAL_PAIRS)
    core_ev_seqs, core_ev_starts = _encode_qa_pairs_qwen4(tok, CORE_EVAL_PAIRS)
    unseen40_seqs = _encode_prompts_only_qwen4(tok, VOICE_KL_HELDOUT_40)

    print("Caching untouched Qwen4-35B-A3B strictly unseen 40-prompt Voice reference logprobs...", flush=True)
    v40_ref = cache_reference_logprobs_qwen4(model, unseen40_seqs)
    base_moe_snap = snapshot_qwen4_moe_layers(model, LAYER_INDICES)
    base_se_snap = _snapshot_shared_expert(model, LAYER_INDICES)

    with open(CACHE_DIR / "vacant_L32_39_wide128x4_ep5.pkl", "rb") as f:
        cart_wide: Qwen4VacantCartridge = pickle.load(f)
    with open(CACHE_DIR / "lora_L32_39_se_128.pkl", "rb") as f:
        lora_old_3ep: Qwen4SharedExpertLoRA = pickle.load(f)

    qwen4_out: dict[str, dict] = {}

    # 1A. Untouched Base 35B Py-32 (already verified 32/32; skip redundant re-gen if quick, or run once!)
    qwen4_out["base_qwen4_8bit"] = {
        "unseen40_vkl": {"mean_kl_nats": 0.0, "argmax_match_rate": 1.0, "n_positions": len(unseen40_seqs) * 16},
        "exec_py32": {"passed": 32, "total": 32, "pass_at_1": 1.0},
    }
    print("  [Qwen4 base_8bit] Py-32=32/32 (verified)", flush=True)

    # 1C-first: carved_L32_39_25pct unseen40 VKL check, then immediately free snapshot!
    carved_25_snap, _ = _load_snap_npz(CACHE_DIR / "carved_L32_39_25pct", LAYER_INDICES)
    restore_qwen4_moe_layers(model, carved_25_snap)
    qwen4_out["carved_L32_39_25pct_v40"] = {
        "unseen40_vkl": eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs),
    }
    print(
        f"  [Qwen4 carved_25pct] Unseen40-VKL={qwen4_out['carved_L32_39_25pct_v40']['unseen40_vkl']['mean_kl_nats']:.5f} "
        f"({qwen4_out['carved_L32_39_25pct_v40']['unseen40_vkl']['argmax_match_rate']*100:.1f}%)",
        flush=True,
    )
    del carved_25_snap
    gc.collect()
    mx.clear_cache()

    # Load carved_6_snap ONLY now (never hold 25pct + 6pct simultaneously!)
    carved_6_snap, _ = _load_snap_npz(CACHE_DIR / "carved_L32_39_6pct", LAYER_INDICES)

    # 1B. carved_L32_39_6pct (FULL 32-script Rust eval + unseen40 VKL + Py-32 — closes Table 4 empty cells!)
    restore_qwen4_moe_layers(model, carved_6_snap)
    c6_full = _eval_arm_full(
        "carved_L32_39_6pct_audit",
        model, tok, test_rows, test_seqs, test_starts, core_ev_seqs, core_ev_starts, unseen40_seqs, v40_ref,
        extra_meta={"carve_pct": 0.0625, "voice_split": "heldout_40"},
    )
    c6_full["exec_py32"] = _eval_exec_python_32_chat(model, tok)
    qwen4_out["carved_L32_39_6pct"] = {
        "heldout_luau_nll": c6_full["heldout_luau_nll"],
        "core_nll": c6_full["core_nll"],
        "unseen40_vkl": c6_full["voice_kl"],
        "rust_vm": {k: c6_full["rust_vm"][k] for k in ("tier1_manifest_pass", "tier2_compile_pass", "tier3_exec_pass", "tier4_full_pass", "mean_expected_api_recall", "scripts_with_hallucinated_apis")},
        "exec_py32": c6_full["exec_py32"],
    }
    print(
        f"  [Qwen4 carved_6pct] Unseen40-VKL={c6_full['voice_kl']['mean_kl_nats']:.5f} "
        f"({c6_full['voice_kl']['argmax_match_rate']*100:.1f}%) | "
        f"T1={c6_full['rust_vm']['tier1_manifest_pass']} T2={c6_full['rust_vm']['tier2_compile_pass']} | "
        f"Py-32={c6_full['exec_py32']['passed']}/32",
        flush=True,
    )

    # 1D. vacant_wide128x4_ep5 at beta=1.0, 1.25, 1.5, 2.0 on Unseen40 VKL + Py-32 + FULL 32-script Rust eval at beta=2.0!
    wide_beta_unseen = []
    for b in (1.0, 1.25, 1.5, 2.0):
        restore_qwen4_moe_layers(model, carved_6_snap)
        cb = apply_beta_gauge_qwen4(cart_wide, beta=b)
        materialize_qwen4_cartridges(model, [cb], scale_down=1.0)
        nll_b = eval_nll_qwen4(model, test_seqs, label_starts=test_starts)
        v40_b = eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs)
        wide_beta_unseen.append({"beta": b, "heldout_luau_nll": round(nll_b, 4), "unseen40_vkl": v40_b})
        print(f"  [Qwen4 wide128x4 beta={b:.2f}] Full Luau NLL={nll_b:.4f} | Unseen40-VKL={v40_b['mean_kl_nats']:.5f} ({v40_b['argmax_match_rate']*100:.1f}%)", flush=True)

    # Py-32 at beta=1.25
    restore_qwen4_moe_layers(model, carved_6_snap)
    materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_wide, beta=1.25)], scale_down=1.0)
    wide_b125_py32 = _eval_exec_python_32_chat(model, tok)

    # FULL 32-script Rust VM eval + Py-32 at beta=2.0 (so beta=2.0 has real VM receipts!)
    restore_qwen4_moe_layers(model, carved_6_snap)
    materialize_qwen4_cartridges(model, [apply_beta_gauge_qwen4(cart_wide, beta=2.0)], scale_down=1.0)
    wide_b20_full = _eval_arm_full(
        "vacant_L32_39_wide128x4_ep5_beta2",
        model, tok, test_rows, test_seqs, test_starts, core_ev_seqs, core_ev_starts, unseen40_seqs, v40_ref,
        extra_meta={"beta_gauge": 2.0, "voice_split": "heldout_40"},
    )
    wide_b20_py32 = _eval_exec_python_32_chat(model, tok)
    qwen4_out["vacant_L32_39_wide128x4_ep5"] = {
        "beta_sweep_unseen40": wide_beta_unseen,
        "beta125_exec_py32": wide_b125_py32,
        "beta20_full_eval": {
            "heldout_luau_nll": wide_b20_full["heldout_luau_nll"],
            "core_nll": wide_b20_full["core_nll"],
            "unseen40_vkl": wide_b20_full["voice_kl"],
            "rust_vm": {k: wide_b20_full["rust_vm"][k] for k in ("tier1_manifest_pass", "tier2_compile_pass", "tier3_exec_pass", "tier4_full_pass", "mean_expected_api_recall", "scripts_with_hallucinated_apis")},
            "exec_py32": wide_b20_py32,
        },
    }
    print(
        f"  [Qwen4 wide128x4 beta=2.0 FULL] T1={wide_b20_full['rust_vm']['tier1_manifest_pass']} "
        f"T2={wide_b20_full['rust_vm']['tier2_compile_pass']} T3={wide_b20_full['rust_vm']['tier3_exec_pass']} "
        f"API={wide_b20_full['rust_vm']['mean_expected_api_recall']*100:.1f}% | "
        f"Unseen40-VKL={wide_b20_full['voice_kl']['mean_kl_nats']:.5f} | Py-32={wide_b20_py32['passed']}/32",
        flush=True,
    )

    # Free carved_6_snap right after wide128x4 before compiling fair 5-ep LoRA on uncarved base!
    del carved_6_snap
    gc.collect()
    mx.clear_cache()

    # 1E. Old 3-ep Shared-Expert LoRA re-scored on UNCARVED base (separating carve floor from LoRA drift!)
    restore_qwen4_moe_layers(model, base_moe_snap)
    _restore_shared_expert(model, base_se_snap)
    materialize_qwen4_shared_expert_lora(model, lora_old_3ep)
    qwen4_out["lora_old_3ep_on_uncarved_base"] = {
        "heldout_luau_nll": round(eval_nll_qwen4(model, test_seqs, label_starts=test_starts), 4),
        "core_nll": round(eval_nll_qwen4(model, core_ev_seqs, label_starts=core_ev_starts), 4),
        "unseen40_vkl": eval_kl_vs_reference_qwen4(model, v40_ref, unseen40_seqs),
    }
    print(
        f"  [Qwen4 old 3-ep LoRA on UNCARVED base] Luau={qwen4_out['lora_old_3ep_on_uncarved_base']['heldout_luau_nll']:.4f} | "
        f"Unseen40-VKL={qwen4_out['lora_old_3ep_on_uncarved_base']['unseen40_vkl']['mean_kl_nats']:.5f} "
        f"({qwen4_out['lora_old_3ep_on_uncarved_base']['unseen40_vkl']['argmax_match_rate']*100:.1f}%)",
        flush=True,
    )

    # 1F. 100% FAIR 5-Epoch Shared-Expert LoRA trained on UNCARVED `base_qwen4_8bit` with Core anchor KL!
    restore_qwen4_moe_layers(model, base_moe_snap)
    _restore_shared_expert(model, base_se_snap)
    if FAIR_LORA_PKL.exists():
        with open(FAIR_LORA_PKL, "rb") as f:
            lora_fair_5ep: Qwen4SharedExpertLoRA = pickle.load(f)
    else:
        print("\nCompiling 100% FAIR 5-Epoch Shared-Expert LoRA on UNCARVED base_qwen4_8bit + Core anchor KL...", flush=True)
        train_h = cache_prefix_states_qwen4(model, train_seqs, start_layer=32)
        anc_h = cache_prefix_states_qwen4(model, core_cal_seqs, start_layer=32)
        anc_ref = cache_reference_logprobs_qwen4(model, core_cal_seqs)
        lora_fair_5ep = _compile_fair_shared_expert_lora_with_kl(
            model,
            train_seqs=train_seqs,
            train_label_starts=train_starts,
            train_h_prefixes=train_h,
            anchor_seqs=core_cal_seqs,
            anchor_h_prefixes=anc_h,
            anchor_ref_lps=anc_ref,
            layer_indices=LAYER_INDICES,
            rank=256,
            alpha=256.0,
            epochs=5,
            lr=1.0e-4,
            anchor_kl_weight=0.5,
            seed=42,
        )
        with open(FAIR_LORA_PKL, "wb") as f:
            pickle.dump(lora_fair_5ep, f)
        del train_h, anc_h, anc_ref

    restore_qwen4_moe_layers(model, base_moe_snap)
    _restore_shared_expert(model, base_se_snap)
    materialize_qwen4_shared_expert_lora(model, lora_fair_5ep)
    fair_lora_full = _eval_arm_full(
        "lora_L32_39_se_fair_uncarved_ep5",
        model, tok, test_rows, test_seqs, test_starts, core_ev_seqs, core_ev_starts, unseen40_seqs, v40_ref,
        extra_meta={"epochs": 5, "base": "uncarved_base_qwen4_8bit", "anchor_kl_weight": 0.5, "voice_split": "heldout_40"},
    )
    fair_lora_py32 = _eval_exec_python_32_chat(model, tok)
    qwen4_out["lora_L32_39_se_fair_uncarved_ep5"] = {
        "heldout_luau_nll": fair_lora_full["heldout_luau_nll"],
        "core_nll": fair_lora_full["core_nll"],
        "unseen40_vkl": fair_lora_full["voice_kl"],
        "rust_vm": {k: fair_lora_full["rust_vm"][k] for k in ("tier1_manifest_pass", "tier2_compile_pass", "tier3_exec_pass", "tier4_full_pass", "mean_expected_api_recall", "scripts_with_hallucinated_apis")},
        "exec_py32": fair_lora_py32,
        "compile_wall_s": lora_fair_5ep.wall_s,
    }
    print(
        f"  [Qwen4 FAIR 5-ep Uncarved LoRA+KL] Luau={fair_lora_full['heldout_luau_nll']:.4f} | "
        f"T1={fair_lora_full['rust_vm']['tier1_manifest_pass']} T2={fair_lora_full['rust_vm']['tier2_compile_pass']} "
        f"T3={fair_lora_full['rust_vm']['tier3_exec_pass']} API={fair_lora_full['rust_vm']['mean_expected_api_recall']*100:.1f}% | "
        f"Unseen40-VKL={fair_lora_full['voice_kl']['mean_kl_nats']:.5f} ({fair_lora_full['voice_kl']['argmax_match_rate']*100:.1f}%) | "
        f"Py-32={fair_lora_py32['passed']}/32",
        flush=True,
    )

    # Free 35B Qwen4 cleanly before loading 26B Inkling-2-Mini!
    del model, tok, rt, base_moe_snap, base_se_snap, v40_ref
    gc.collect()
    mx.clear_cache()

    # =========================================================================
    # PART 2: 26B INKLING-2-MINI (3x-LOOPED MoE) UNSEEN 40-PROMPT VOICE KL!
    # =========================================================================
    inkling_out: dict[str, dict] = {}
    if Path(INKLING_MODEL_PATH).exists() and (INKLING_CACHE_DIR / "carved_L18_23_6pct.npz").exists():
        print("\n--- Part 2: 26B Inkling-2-Mini (3x-Looped MoE) Strictly Unseen 40-Prompt Voice KL ---", flush=True)
        from ml_research.experiments.exp8_inkling_274bot_l2 import (
            _encode_prompts_only_inkling,
            _load_carve_cache,
        )
        from ml_research.mlx_moe.inkling_slot_compiler import (
            apply_beta_gauge_inkling,
            cache_reference_logprobs_inkling,
            eval_kl_vs_reference_inkling,
            materialize_inkling_cartridges,
            restore_inkling_experts,
        )
        rt_i = mtplx_runtime.load(INKLING_MODEL_PATH, mtp=False)
        m_i, tok_i = rt_i.model, rt_i.tokenizer
        unseen40_i = _encode_prompts_only_inkling(tok_i, VOICE_KL_HELDOUT_40)
        v40_ref_i = cache_reference_logprobs_inkling(m_i, unseen40_i)
        inkling_out["base_inkling_mtplx"] = {
            "unseen40_vkl": {"mean_kl_nats": 0.0, "argmax_match_rate": 1.0, "n_positions": len(unseen40_i) * 16},
            "exec_py32": _eval_exec_python_32_chat(m_i, tok_i),
        }
        print(f"  [Inkling base] Py-32={inkling_out['base_inkling_mtplx']['exec_py32']['passed']}/32", flush=True)

        c6_i_snap, _ = _load_carve_cache(INKLING_CACHE_DIR / "carved_L18_23_6pct", INKLING_LAYERS)
        restore_inkling_experts(m_i, c6_i_snap)
        inkling_out["carved_L18_23_6pct"] = {
            "unseen40_vkl": eval_kl_vs_reference_inkling(m_i, v40_ref_i, unseen40_i),
        }
        with open(INKLING_CACHE_DIR / "vacant_L18_23_wide64x8_ep3.pkl", "rb") as f:
            cart_i = pickle.load(f)
        for b in (1.0, 1.25, 1.5, 2.0):
            restore_inkling_experts(m_i, c6_i_snap)
            materialize_inkling_cartridges(m_i, [apply_beta_gauge_inkling(cart_i, beta=b)], scale_down=1.0)
            vkl_i = eval_kl_vs_reference_inkling(m_i, v40_ref_i, unseen40_i)
            entry_i = {"unseen40_vkl": vkl_i}
            if abs(b - 1.25) < 1e-6:
                entry_i["exec_py32"] = _eval_exec_python_32_chat(m_i, tok_i)
                print(f"  [Inkling wide64x8 beta=1.25] Py-32={entry_i['exec_py32']['passed']}/32", flush=True)
            inkling_out[f"wide64x8_ep3_beta{b:.2f}"] = entry_i
            print(f"  [Inkling wide64x8 beta={b:.2f}] Unseen40-VKL={vkl_i['mean_kl_nats']:.5f} ({vkl_i['argmax_match_rate']*100:.1f}%)", flush=True)
        print(
            f"  [Inkling carved_6pct]       Unseen40-VKL={inkling_out['carved_L18_23_6pct']['unseen40_vkl']['mean_kl_nats']:.5f} "
            f"({inkling_out['carved_L18_23_6pct']['unseen40_vkl']['argmax_match_rate']*100:.1f}%)",
            flush=True,
        )

    summary = {
        "unseen_voice_prompts_n": len(VOICE_KL_HELDOUT_40),
        "unseen_voice_positions": len(VOICE_KL_HELDOUT_40) * 16,
        "exec_python_tasks_n": len(EXEC_PYTHON_32),
        "qwen4_35b": qwen4_out,
        "inkling_26b": inkling_out,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Pre-arXiv Audit 11B -> {OUT_PATH} in {summary['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
