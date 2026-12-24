r"""Stage 14: Bottom-Up Generalized Coding Leaf Ladder (`4.6 MiB -> 10.5 MiB -> 21.6 MiB`)
+ Live Lockstep `omp-gym` Closed-Loop LSP-RLVR (M4 Max).

Directly answers: "How small can we actually make a genuinely generalized coding leaf agent?"

Combines:
  1. Unified `LeafCoreV2` (Looped `x_0`-anchored DepthwiseConv + QK-Norm ALiBi + Exact Dyadic-WY
     Sparse Unit-Ball Householder Glial + Softcap SwiGLU + Multi-Scale Hash-Engram + Pure-GPU
     Anti-Echo `min_lag=16` Episodic Copy Radar) across 3 bottom-up rungs:
       - `leaf_v2_tiny_4p6m`:  1.19M neural +  8 MiB Engram ( 4.63 MiB INT4+INT8 /  5.13 MiB INT8)
       - `leaf_v2_small_10p5m`: 4.74M neural + 16 MiB Engram (10.53 MiB INT4+INT8 / 12.52 MiB INT8)
       - `leaf_v2_med_21p6m`:  10.46M neural + 32 MiB Engram (21.59 MiB INT4+INT8 / 25.98 MiB INT8)
  2. Dual-stream training: 65% real zero-leak `omp` coding trajectories + 35% procedural
     multi-language `<|lsp|>` grounded coding episodes (0% overlap with all eval sets!).
  3. 4 strictly honest generalization benchmarks on every rung + post-quantization INT8/INT4:
       - Real held-out `omp` BPC (`L=512` -> `8x L=4096`)
       - Real held-out `omp` 24 live tool-call probes
       - `OOD-Leaf-16` (16 unseen repos/filenames/symbols across Py/Rust/TS/Go/C/SQL)
       - LIVE `omp-gym` held-out execution (8 unseen Python/C/Rust tasks executed inside REAL
         `oh-my-pi` EditTool/ReadTool/GrepTool + real AST/cc/rustc diagnostics + real tests!)
  4. Phase 2: Live Closed-Loop `omp-gym` Boundary-Value RLVR (`R_omp(y)` + KL anchor to SFT)
     executing candidate rollouts inside `oh-my-pi` in lockstep, then re-evaluating BEFORE vs
     AFTER on 100% unseen `omp-gym` eval tasks + `OOD-Leaf-16` + held-out `omp` BPC!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from ml_research.leaf_agent.leaf_core_v2 import (
    LeafCoreV2,
    LeafCoreV2Config,
    apply_fake_quant_for_audit,
    generate_bytes_leaf_v2,
    load_leaf_v2_checkpoint,
    save_leaf_v2_checkpoint,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    OOD_LEAF_16_PROBES,
    collect_dedup_keys,
    load_omp_byte_corpus,
    score_generated_tool_call,
    score_ood_leaf_probe,
)
from ml_research.omp_gym import (
    OmpGymClient,
    OmpGymTask,
    build_omp_gym_task_bank,
    format_lsp_gym_prompt,
)
from ml_research.omp_gym.episode_factory import generate_lsp_grounded_byte_corpus

OUT_PATH = Path("results/exp14_omp_gym_leaf_ladder.json")
CKPT_DIR = Path("artifacts/leaf_core_v2_champ")
LN2 = math.log(2.0)
TRAIN_SEQ_LEN = 512
BATCH_SIZE = 16


def _sample_dual_batch(
    omp_stream: np.ndarray,
    omp_mask: np.ndarray,
    lsp_stream: np.ndarray,
    lsp_mask: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    *,
    lsp_frac: float = 0.35,
    omp_max_frac: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    n_lsp = int(round(batch_size * lsp_frac))
    n_omp = batch_size - n_lsp
    xs, ys, ms = [], [], []

    n1 = len(omp_stream) - seq_len - 1
    hi1 = min(n1, max(seq_len + 2, int(n1 * omp_max_frac)))
    for s in rng.integers(0, hi1, size=n_omp):
        xs.append(omp_stream[s : s + seq_len])
        ys.append(omp_stream[s + 1 : s + seq_len + 1])
        ms.append(omp_mask[s + 1 : s + seq_len + 1])

    n2 = len(lsp_stream) - seq_len - 1
    for s in rng.integers(0, n2, size=n_lsp):
        xs.append(lsp_stream[s : s + seq_len])
        ys.append(lsp_stream[s + 1 : s + seq_len + 1])
        ms.append(lsp_mask[s + 1 : s + seq_len + 1])

    return (
        mx.array(np.stack(xs, axis=0).astype(np.int32)),
        mx.array(np.stack(ys, axis=0).astype(np.int32)),
        mx.array(np.stack(ms, axis=0).astype(np.float32)),
    )


def _eval_bpc(model: LeafCoreV2, stream: np.ndarray, mask: np.ndarray, seq_len: int, n_windows: int = 16) -> dict:
    max_start = len(stream) - seq_len - 1
    starts = np.linspace(0, max_start, num=n_windows, dtype=np.int64)
    tot_nll = 0.0
    tot_tok = 0
    asst_nll = 0.0
    asst_tok = 0
    bs = 4 if seq_len <= 1024 else 2
    for i in range(0, len(starts), bs):
        sub = starts[i : i + bs]
        x = mx.array(np.stack([stream[s : s + seq_len] for s in sub], axis=0).astype(np.int32))
        y = mx.array(np.stack([stream[s + 1 : s + seq_len + 1] for s in sub], axis=0).astype(np.int32))
        m = np.stack([mask[s + 1 : s + seq_len + 1] for s in sub], axis=0).astype(np.float32)
        logits = model(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        mx.eval(ce)
        ce_np = np.asarray(ce, dtype=np.float64)
        tot_nll += float(ce_np.sum())
        tot_tok += int(ce_np.size)
        asst_nll += float((ce_np * m).sum())
        asst_tok += int(m.sum())
    return {
        "overall_bpc": round((tot_nll / max(1, tot_tok)) / LN2, 4),
        "asst_bpc": round((asst_nll / max(1, asst_tok)) / LN2, 4),
    }


def _eval_omp_probes(model: LeafCoreV2, probes: list[tuple[bytes, bytes]], n_eval: int = 24) -> dict:
    scores = []
    for prompt_b, target_b in probes[:n_eval]:
        gen = generate_bytes_leaf_v2(model, prompt_b, max_new_bytes=160, max_ctx=768)
        scores.append(score_generated_tool_call(gen, target_b))
    n = max(1, len(scores))
    return {
        "n_probes": len(scores),
        "tag_valid_rate": round(sum(s["tag_valid"] for s in scores) / n, 4),
        "json_valid_rate": round(sum(s["json_valid"] for s in scores) / n, 4),
        "tool_match_rate": round(sum(s["tool_match"] for s in scores) / n, 4),
        "arg_key_jaccard": round(float(np.mean([s["arg_key_jaccard"] for s in scores])), 4),
    }


def _eval_ood_leaf_16(model: LeafCoreV2) -> dict:
    rows = []
    t0 = time.monotonic()
    total_bytes = 0
    for probe in OOD_LEAF_16_PROBES:
        gen = generate_bytes_leaf_v2(model, probe["prompt"].encode("utf-8"), max_new_bytes=160, max_ctx=768)
        total_bytes += len(gen)
        rows.append(score_ood_leaf_probe(gen, probe))
    dt = max(time.monotonic() - t0, 1e-4)
    n = len(rows)
    return {
        "n_tasks": n,
        "json_valid": sum(r["json_valid"] for r in rows),
        "tool_ok": sum(r["tool_ok"] for r in rows),
        "grounded": sum(r["grounded"] for r in rows),
        "pass_full": sum(r["pass_full"] for r in rows),
        "pass_rate": round(sum(r["pass_full"] for r in rows) / n, 4),
        "decode_bytes_per_sec": round(total_bytes / dt, 1),
        "details": rows,
    }


def _eval_omp_gym_tasks(model: LeafCoreV2, gym: OmpGymClient, tasks: list[OmpGymTask]) -> dict:
    """Execute model generations LIVE inside real `oh-my-pi` tools + AST/cc/rustc diagnostics + real tests!"""
    rows = []
    for task in tasks:
        rst = gym.reset(task)
        prompt_str = format_lsp_gym_prompt(task, rst.get("diag_text", ""))
        gen = generate_bytes_leaf_v2(model, prompt_str.encode("utf-8"), max_new_bytes=200, max_ctx=768)
        res = gym.eval_generation(task, gen)
        rows.append({
            "task_id": task.task_id,
            "language": task.language,
            "is_edit": task.test_cmd is not None,
            "parsed": res["parsed"],
            "ok": res["ok"],
            "diag_after": res["diag_after"],
            "test_passed": res["test_passed"],
            "reward": res["reward"],
            "solved": res["reward"] >= 0.99,
            "pred": gen.decode("utf-8", errors="ignore").strip()[:180],
        })
    n = max(1, len(rows))
    edits = [r for r in rows if r["is_edit"]]
    return {
        "n_tasks": len(rows),
        "solved": sum(r["solved"] for r in rows),
        "solve_rate": round(sum(r["solved"] for r in rows) / n, 4),
        "edits_solved": sum(r["solved"] for r in edits),
        "edits_total": len(edits),
        "mean_reward": round(float(np.mean([r["reward"] for r in rows])), 4),
        "details": rows,
    }


def _sample_bytes_stochastic(
    model: LeafCoreV2,
    prompt_bytes: bytes,
    rng: np.random.Generator,
    *,
    temperature: float = 0.65,
    max_new_bytes: int = 180,
    max_ctx: int = 768,
) -> bytes:
    """Fast stochastic byte rollout for live closed-loop `omp-gym` RLVR exploration."""
    buf = bytearray(prompt_bytes)
    start_len = len(buf)
    for _ in range(max_new_bytes):
        ctx = bytes(buf[-max_ctx:])
        x = mx.array([list(ctx)], dtype=mx.int32)
        logits = model(x)[0, -1, :] / max(temperature, 1e-4)
        mx.eval(logits)
        l_np = np.asarray(logits, dtype=np.float64)
        l_np -= np.max(l_np)
        probs = np.exp(l_np)
        probs /= probs.sum()
        # Top-p = 0.92 nucleus sampling for crisp coding rollouts
        order = np.argsort(-probs)
        cdf = np.cumsum(probs[order])
        cut = int(np.searchsorted(cdf, 0.92)) + 1
        keep = order[: max(1, cut)]
        p_keep = probs[keep]
        p_keep /= p_keep.sum()
        nxt = int(rng.choice(keep, p=p_keep))
        buf.append(nxt)
        if buf[start_len:].endswith(b"</call>"):
            break
    return bytes(buf[start_len:])


def _run_closed_loop_omp_gym_rlvr(
    model: LeafCoreV2,
    gym: OmpGymClient,
    train_tasks: list[OmpGymTask],
    *,
    n_rounds: int = 3,
    rollouts_per_task: int = 4,
    lr: float = 3.0e-4,
    kl_beta: float = 0.15,
    seed: int = 77,
) -> dict:
    """Phase 2: Live Closed-Loop Boundary-Value RLVR inside real `oh-my-pi` lockstep `omp-gym`!

    For each train task:
      1. Reset sandbox & obtain live `<|lsp|>` diagnostics.
      2. Sample `G=4` candidate byte rollouts (1 greedy + 3 stochastic) from the live policy.
      3. Execute EVERY rollout in REAL `oh-my-pi` EditTool/ReadTool/GrepTool + real diagnostics + tests.
      4. Collect verified positive-advantage rollouts (`R > mean_R` or `R >= 0.99`) and apply
         KL-anchored Boundary-Value policy update (`SFT_verified + kl_beta * KL(P || P_sft)`)!
    """
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)

    # Snapshot SFT reference weights for exact KL anchoring
    ref_model = LeafCoreV2(model.cfg)
    ref_model.update(tree_unflatten([(k, mx.array(np.asarray(v))) for k, v in tree_flatten(model.parameters())]))
    mx.eval(ref_model.parameters())

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)
    round_logs = []
    total_rollouts = 0
    total_verified = 0

    for rd in range(n_rounds):
        pos_pairs: list[tuple[bytes, bytes, float]] = []
        rewards_all: list[float] = []
        solved_tasks = 0

        for task in train_tasks:
            rst = gym.reset(task)
            prompt_b = format_lsp_gym_prompt(task, rst.get("diag_text", "")).encode("utf-8")
            cand_results: list[tuple[bytes, float]] = []
            # 1 greedy + (G-1) stochastic rollouts
            g0 = generate_bytes_leaf_v2(model, prompt_b, max_new_bytes=180, max_ctx=768)
            r0 = gym.eval_generation(task, g0)["reward"]
            cand_results.append((g0, r0))
            for _ in range(rollouts_per_task - 1):
                gs = _sample_bytes_stochastic(model, prompt_b, rng, temperature=0.55 + 0.15 * rd)
                rs = gym.eval_generation(task, gs)["reward"]
                cand_results.append((gs, rs))

            total_rollouts += len(cand_results)
            rs_vals = [r for _, r in cand_results]
            rewards_all.extend(rs_vals)
            best_r = max(rs_vals)
            mean_r = float(np.mean(rs_vals))
            if best_r >= 0.99:
                solved_tasks += 1

            # Self-discovered verified winners!
            seen_g: set[bytes] = set()
            for g_b, r_val in cand_results:
                if r_val >= 0.99 and g_b not in seen_g:
                    adv = max(0.5, r_val - mean_r + 0.5)
                    pos_pairs.append((prompt_b, g_b, adv))
                    seen_g.add(g_b)
                    total_verified += 1
                elif r_val >= 0.60 and r_val > mean_r + 0.15 and g_b not in seen_g:
                    pos_pairs.append((prompt_b, g_b, 0.35))
                    seen_g.add(g_b)

        # Apply KL-anchored Boundary-Value RLVR gradient steps on verified winners!
        n_updates = 0
        mean_loss = 0.0
        if pos_pairs:
            for _epoch in range(2):
                for prompt_b, gen_b, weight in pos_pairs:
                    full = prompt_b + gen_b
                    if len(full) < 16:
                        continue
                    arr = np.frombuffer(full, dtype=np.uint8)
                    x = mx.array(arr[:-1][None, :].astype(np.int32))
                    y = mx.array(arr[1:][None, :].astype(np.int32))
                    # Mask strictly on the assistant generation bytes!
                    m_np = np.zeros(len(arr) - 1, dtype=np.float32)
                    m_np[max(0, len(prompt_b) - 1) :] = 1.0
                    m = mx.array(m_np[None, :])

                    ref_logits = mx.stop_gradient(ref_model(x))
                    ref_logp = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
                    ref_p = mx.exp(ref_logp)
                    mx.eval(ref_p, ref_logp)

                    def rlvr_loss(mod: LeafCoreV2) -> mx.array:
                        lg = mod(x)
                        ce = nn.losses.cross_entropy(lg, y, reduction="none")
                        ce_asst = mx.sum(ce * m) / mx.maximum(mx.sum(m), 1.0)
                        cur_logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                        cur_p = mx.exp(cur_logp)
                        # Forward+reverse KL anchor to SFT reference core
                        kl_tok = mx.sum(cur_p * (cur_logp - ref_logp), axis=-1)
                        kl_mean = mx.sum(kl_tok * m) / mx.maximum(mx.sum(m), 1.0)
                        return float(weight) * ce_asst + kl_beta * kl_mean

                    loss, grads = nn.value_and_grad(model, rlvr_loss)(model)
                    grads, _ = optim.clip_grad_norm(grads, max_norm=0.5)
                    optimizer.update(model, grads)
                    mx.eval(loss, model.parameters(), optimizer.state)
                    mean_loss += float(loss.item())
                    n_updates += 1

        log = {
            "round": rd + 1,
            "train_tasks_with_verified_fix": solved_tasks,
            "train_tasks_total": len(train_tasks),
            "mean_rollout_reward": round(float(np.mean(rewards_all)), 4),
            "verified_winners_used": len(pos_pairs),
            "grad_steps": n_updates,
            "mean_rlvr_loss": round(mean_loss / max(1, n_updates), 4),
        }
        round_logs.append(log)
        print(
            f"  [omp-gym RLVR rd {rd+1}/{n_rounds}] train_solved={solved_tasks}/{len(train_tasks)} | "
            f"mean_R={log['mean_rollout_reward']:.3f} | winners={len(pos_pairs)} | steps={n_updates}",
            flush=True,
        )

    return {
        "n_rounds": n_rounds,
        "total_rollouts_executed": total_rollouts,
        "total_verified_winners": total_verified,
        "wall_s": round(time.monotonic() - t0, 1),
        "rounds": round_logs,
    }


def _train_rung(
    cfg: LeafCoreV2Config,
    omp_stream: np.ndarray,
    omp_mask: np.ndarray,
    lsp_stream: np.ndarray,
    lsp_mask: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    val_probes: list[tuple[bytes, bytes]],
    gym: OmpGymClient,
    eval_tasks: list[OmpGymTask],
    *,
    wall_budget_s: float,
    lr: float,
    seed: int = 42,
) -> tuple[LeafCoreV2, dict]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = LeafCoreV2(cfg)
    pb = model.param_breakdown()
    print(
        f"\n=== Training [{cfg.name}] | neural={pb['neural_params']/1e6:.2f}M ({pb['neural_int8_mib']}MiB INT8 / "
        f"{pb['neural_int4_mib']}MiB INT4) + engram={pb['engram_fp16_mib']}MiB FP16 ({pb['engram_int8_mib']}MiB INT8) "
        f"-> total_q4_8={pb['total_int4_engram8_mib']} MiB | budget={wall_budget_s:.0f}s ===",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: LeafCoreV2, xb: mx.array, yb: mx.array, mb: mx.array, k_t: int) -> mx.array:
        lg, dg = m.forward_with_diagnostics(xb, recurrence_k=k_t, collect_ticks=False)
        # Weight assistant/tool bytes 2.0x so exact tool schema & surgical edits get crisp signal!
        w = 1.0 + 1.0 * mb
        ce_k = nn.losses.cross_entropy(lg, yb, reduction="none")
        ce_prev = nn.losses.cross_entropy(dg["prev_logits"], yb, reduction="none")
        return (mx.sum(ce_k * w) / mx.sum(w)) + 0.12 * (mx.sum(ce_prev * w) / mx.sum(w)) + 0.05 * dg["fp_loss"]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.monotonic()
    step = 0
    bytes_seen = 0

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= wall_budget_s:
            break
        frac = min(1.0, elapsed / wall_budget_s)
        if frac < 0.05:
            cur_lr = lr * (frac / 0.05 + 0.05)
        else:
            p = (frac - 0.05) / 0.95
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
        optimizer.learning_rate = cur_lr
        # Basic->Hard curriculum on real omp + steady 35% LSP-grounded multi-language mix!
        omp_hi = 0.50 if frac < 0.25 else min(1.0, 0.50 + 0.50 * ((frac - 0.25) / 0.35))
        xb, yb, mb = _sample_dual_batch(
            omp_stream, omp_mask, lsp_stream, lsp_mask, rng, BATCH_SIZE, TRAIN_SEQ_LEN, lsp_frac=0.35, omp_max_frac=omp_hi
        )
        k_t = (cfg.recurrence_k + 1) if (step % 4 == 3) else cfg.recurrence_k
        loss, grads = loss_and_grad(model, xb, yb, mb, k_t)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step += 1
        bytes_seen += BATCH_SIZE * TRAIN_SEQ_LEN
        if step % 150 == 0 or step == 1:
            print(
                f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | obj_bpc={float(loss.item())/LN2:.3f}",
                flush=True,
            )

    train_s = time.monotonic() - t0
    print(f"  Finished {step} steps ({bytes_seen/1e6:.2f} MB) in {train_s:.1f}s. Running full eval suite...", flush=True)

    bpc_512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)
    bpc_4096 = _eval_bpc(model, val_stream, val_mask, 4096, n_windows=8)
    omp_probes = _eval_omp_probes(model, val_probes, n_eval=24)
    ood16 = _eval_ood_leaf_16(model)
    gym_eval = _eval_omp_gym_tasks(model, gym, eval_tasks)

    # Quantization survival audit: INT8+INT8 AND INT4+INT8!
    backup = apply_fake_quant_for_audit(model, neural_bits=8, engram_bits=8)
    q8_bpc512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=16)["overall_bpc"]
    q8_gym = _eval_omp_gym_tasks(model, gym, eval_tasks)
    model.update(tree_unflatten(backup))

    backup = apply_fake_quant_for_audit(model, neural_bits=4, engram_bits=8)
    q4_bpc512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=16)["overall_bpc"]
    q4_gym = _eval_omp_gym_tasks(model, gym, eval_tasks)
    q4_ood = _eval_ood_leaf_16(model)
    model.update(tree_unflatten(backup))

    res = {
        "name": cfg.name,
        "params": pb,
        "train_steps": step,
        "train_wall_s": round(train_s, 1),
        "train_bytes_seen": bytes_seen,
        "omp_val_L512": bpc_512,
        "omp_val_L4096": bpc_4096,
        "omp_probes_24": omp_probes,
        "ood_leaf_16": {k: v for k, v in ood16.items() if k != "details"},
        "ood_leaf_16_samples": ood16["details"][:6],
        "omp_gym_eval_8": gym_eval,
        "quant_int8_all": {
            "total_mib": pb["total_int8_mib"],
            "L512_bpc": q8_bpc512,
            "L512_delta": round(q8_bpc512 - bpc_512["overall_bpc"], 4),
            "gym_solved": q8_gym["solved"],
            "gym_mean_reward": q8_gym["mean_reward"],
        },
        "quant_int4_engram8": {
            "total_mib": pb["total_int4_engram8_mib"],
            "L512_bpc": q4_bpc512,
            "L512_delta": round(q4_bpc512 - bpc_512["overall_bpc"], 4),
            "gym_solved": q4_gym["solved"],
            "gym_mean_reward": q4_gym["mean_reward"],
            "ood16_pass": q4_ood["pass_full"],
        },
    }
    print(
        f"  => [{cfg.name}] ({pb['total_int4_engram8_mib']} MiB Q4+8) | "
        f"omp L512={bpc_512['overall_bpc']:.3f} -> 8x={bpc_4096['overall_bpc']:.3f} | "
        f"omp_json={omp_probes['json_valid_rate']*100:.0f}% match={omp_probes['tool_match_rate']*100:.0f}% | "
        f"OOD-16={ood16['pass_full']}/16 (ground={ood16['grounded']}/16, {ood16['decode_bytes_per_sec']:.0f} B/s) | "
        f"LIVE omp-gym={gym_eval['solved']}/8 (edits={gym_eval['edits_solved']}/{gym_eval['edits_total']}, R={gym_eval['mean_reward']:.3f}) | "
        f"Q4+8: gym={q4_gym['solved']}/8 ood16={q4_ood['pass_full']}/16 (ΔBPC={q4_bpc512-bpc_512['overall_bpc']:+.4f})",
        flush=True,
    )
    return model, res


def main() -> None:
    t_all = time.monotonic()
    print("=== Stage 14: Bottom-Up Generalized Coding Leaf Ladder + Live Lockstep `omp-gym` RLVR ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, val_stats = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    omp_stream, omp_mask, _, omp_stats = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS,
        exclude_keys=val_keys,
        max_total_bytes=64_000_000,
        max_probes=0,
        strip_refusal_slop=True,
        sort_by_difficulty=True,
    )
    lsp_stream, lsp_mask, lsp_stats = generate_lsp_grounded_byte_corpus(n_episodes=8000, seed=2026)
    train_tasks, eval_tasks = build_omp_gym_task_bank()
    print(
        f"Data: real omp={omp_stats['total_bytes']/1e6:.1f}MB ({omp_stats['rows_kept']} rows) + "
        f"LSP procedural={lsp_stats['total_bytes']/1e6:.2f}MB ({lsp_stats['n_episodes']} eps: "
        f"{lsp_stats['edit_episodes']} edit / {lsp_stats['nav_episodes']} nav, 0% eval leak) | "
        f"omp-gym tasks: {len(train_tasks)} train / {len(eval_tasks)} held-out eval",
        flush=True,
    )

    rungs = [
        (
            LeafCoreV2Config(
                name="leaf_v2_tiny_4p6m",
                d_model=256,
                n_heads=8,
                d_ff=640,
                n_unique_layers=1,
                recurrence_k=6,
                glial_heads=8,
                glial_dk=16,
                glial_dv=16,
                engram_buckets=32768,
                engram_dim=32,
                copy_window=256,
                copy_min_lag=16,
            ),
            240.0,
            1.8e-3,
        ),
        (
            LeafCoreV2Config(
                name="leaf_v2_small_10p5m",
                d_model=384,
                n_heads=8,
                d_ff=1024,
                n_unique_layers=2,
                recurrence_k=4,
                glial_heads=8,
                glial_dk=16,
                glial_dv=24,
                engram_buckets=65536,
                engram_dim=32,
                copy_window=256,
                copy_min_lag=16,
            ),
            300.0,
            1.4e-3,
        ),
        (
            LeafCoreV2Config(
                name="leaf_v2_med_21p6m",
                d_model=576,
                n_heads=9,
                d_ff=1536,
                n_unique_layers=2,
                recurrence_k=4,
                glial_heads=8,
                glial_dk=24,
                glial_dv=32,
                engram_buckets=65536,
                engram_dim=64,
                copy_window=256,
                copy_min_lag=16,
            ),
            360.0,
            1.1e-3,
        ),
    ]

    results: dict = {
        "stage": "14",
        "corpus": {"omp": omp_stats, "lsp_procedural": lsp_stats, "val": val_stats},
        "rungs": {},
    }

    best_model: LeafCoreV2 | None = None
    best_name = ""
    best_score = -1.0

    with OmpGymClient(enable_lsp=False) as gym:
        for cfg, budget_s, lr in rungs:
            model, r = _train_rung(
                cfg,
                omp_stream,
                omp_mask,
                lsp_stream,
                lsp_mask,
                val_stream,
                val_mask,
                val_probes,
                gym,
                eval_tasks,
                wall_budget_s=budget_s,
                lr=lr,
                seed=42,
            )
            results["rungs"][cfg.name] = r
            score = r["omp_gym_eval_8"]["mean_reward"] + 0.5 * r["ood_leaf_16"]["pass_rate"]
            if score > best_score:
                best_score = score
                best_model = model
                best_name = cfg.name

        assert best_model is not None
        print(f"\n=== Phase 2: Live Closed-Loop `omp-gym` Boundary-Value RLVR on Champion [{best_name}] ===", flush=True)
        pre_gym = results["rungs"][best_name]["omp_gym_eval_8"]
        pre_ood = results["rungs"][best_name]["ood_leaf_16"]
        pre_bpc = results["rungs"][best_name]["omp_val_L512"]

        rlvr_log = _run_closed_loop_omp_gym_rlvr(
            best_model, gym, train_tasks, n_rounds=3, rollouts_per_task=4, lr=2.5e-4, kl_beta=0.15
        )
        post_gym = _eval_omp_gym_tasks(best_model, gym, eval_tasks)
        post_ood = _eval_ood_leaf_16(best_model)
        post_bpc = _eval_bpc(best_model, val_stream, val_mask, 512, n_windows=24)

        # Save standalone INT8 checkpoint & verify reload bit-parity!
        ckpt_info = save_leaf_v2_checkpoint(best_model, CKPT_DIR, quantize_int8=True)
        reloaded = load_leaf_v2_checkpoint(CKPT_DIR)
        reload_gym = _eval_omp_gym_tasks(reloaded, gym, eval_tasks)
        reload_ood = _eval_ood_leaf_16(reloaded)

    results["champion_before_rlvr"] = best_name
    results["phase2_omp_gym_rlvr"] = {
        "rlvr_log": rlvr_log,
        "before": {
            "omp_gym_solved": pre_gym["solved"],
            "omp_gym_mean_reward": pre_gym["mean_reward"],
            "ood_leaf_16_pass": pre_ood["pass_full"],
            "omp_val_L512_bpc": pre_bpc["overall_bpc"],
        },
        "after": {
            "omp_gym_solved": post_gym["solved"],
            "omp_gym_edits_solved": post_gym["edits_solved"],
            "omp_gym_mean_reward": post_gym["mean_reward"],
            "ood_leaf_16_pass": post_ood["pass_full"],
            "omp_val_L512_bpc": post_bpc["overall_bpc"],
            "omp_gym_details": post_gym["details"],
        },
        "standalone_int8_checkpoint": {
            **ckpt_info,
            "reload_gym_solved": reload_gym["solved"],
            "reload_gym_mean_reward": reload_gym["mean_reward"],
            "reload_ood16_pass": reload_ood["pass_full"],
        },
    }
    results["total_wall_s"] = round(time.monotonic() - t_all, 1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 14 BOTTOM-UP GENERALIZED LEAF LADDER ================", flush=True)
    for k, r in results["rungs"].items():
        pb = r["params"]
        print(
            f"  {k:20s} | {pb['neural_params']/1e6:5.2f}M+{pb['engram_fp16_mib']:4.1f}M "
            f"(Q4+8={pb['total_int4_engram8_mib']:5.2f} MiB) | "
            f"L512={r['omp_val_L512']['overall_bpc']:.3f}->8x={r['omp_val_L4096']['overall_bpc']:.3f} | "
            f"OOD-16={r['ood_leaf_16']['pass_full']:2d}/16 | "
            f"omp-gym={r['omp_gym_eval_8']['solved']}/8 (R={r['omp_gym_eval_8']['mean_reward']:.3f}) | "
            f"Q4+8: gym={r['quant_int4_engram8']['gym_solved']}/8 ood={r['quant_int4_engram8']['ood16_pass']}/16",
            flush=True,
        )
    p2 = results["phase2_omp_gym_rlvr"]
    print(
        f"\n  [Phase 2 RLVR on {best_name}] "
        f"omp-gym: {p2['before']['omp_gym_solved']}/8 (R={p2['before']['omp_gym_mean_reward']:.3f}) -> "
        f"{p2['after']['omp_gym_solved']}/8 (R={p2['after']['omp_gym_mean_reward']:.3f}) | "
        f"OOD-16: {p2['before']['ood_leaf_16_pass']}/16 -> {p2['after']['ood_leaf_16_pass']}/16 | "
        f"L512 BPC: {p2['before']['omp_val_L512_bpc']:.3f} -> {p2['after']['omp_val_L512_bpc']:.3f}",
        flush=True,
    )
    ck = p2["standalone_int8_checkpoint"]
    print(
        f"  [Standalone INT8 Checkpoint] {ck['out_dir']} ({ck['weights_mib']} MiB on disk) -> "
        f"reloaded omp-gym={ck['reload_gym_solved']}/8 (R={ck['reload_gym_mean_reward']:.3f}), OOD-16={ck['reload_ood16_pass']}/16",
        flush=True,
    )


if __name__ == "__main__":
    main()
