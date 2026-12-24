r"""Stage 15A: Testing `@cirnosad`'s Boundary-Value Marginal-Depth Pondering Free-Energy Functional.

Exact equation tested on our `4.67 MiB` Q4+8 `LeafCoreV2 + PointerCopyHead` (`1.25M` neural + `4.0 MiB` Engram):
    F_BV = sum_n alpha_n * ( -ln sum_{r=0}^{K-1} q_{n,r} * p_out(x_n | s_{n,r}) )
           + beta_ponder * D_KL(q_n || Geom(p_prior))

Clean 3-arm matched-compute (`300s`/arm, seed 42, identical open-vocab `<|lsp|>` + zero-leak `omp` stream) shootout:
  1. `fixed_k6_control`   : Exact Stage 14-v4 baseline (fixed K=6 ticks/byte).
  2. `bv_marginal_pure`   : Exact marginal-depth likelihood with ZERO depth prior (beta_ponder=0.0).
                            Tests whether pure marginal likelihood differentiates easy vs hard bytes
                            or collapses to all-deep (E[depth] -> 6.0).
  3. `bv_marginal_prior`  : Exact marginal-depth likelihood + mild variational geometric prior
                            (beta_ponder=0.025, p_prior=0.30 -> prior E[depth]=2.94 ticks).
                            Tests:
                              (a) Quality parity/gain on L512, 8x L4096, OOD-16, and LIVE `omp-gym`
                              (b) Emergent easy-vs-hard compute allocation (Spearman rho(depth, NLL/H))
                              (c) TRUE wall-clock early-exit speedup on LIVE `oh-my-pi` `omp-gym`!
                              (d) Byte-by-byte depth trace on a real solved unseen bug fix!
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


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman rank correlation in pure NumPy (handles ties via average ranks)."""
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    def _rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), dtype=np.float64)
        ranks[order] = np.arange(len(x), dtype=np.float64)
        # Average tied ranks
        sx = x[order]
        i = 0
        n = len(sx)
        while i < n:
            j = i + 1
            while j < n and sx[j] == sx[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    ra, rb = _rank(a), _rank(b)
    ra -= np.mean(ra)
    rb -= np.mean(rb)
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-12 else 0.0

from ml_research.experiments.exp14_omp_gym_leaf_ladder import (
    BATCH_SIZE,
    LN2,
    TRAIN_SEQ_LEN,
    _eval_bpc,
)
from ml_research.experiments.exp14_v2_induction_omp_gym import (
    _find_episode_starts,
    _sample_aligned_dual_batch,
)
from ml_research.experiments.exp14_v3_pointer_omp_gym import (
    _eval_ood_16_full,
)
from ml_research.leaf_agent.leaf_core_v2 import (
    LeafCoreV2,
    LeafCoreV2Config,
    generate_bytes_leaf_v2,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
)
from ml_research.omp_gym import OmpGymClient, OmpGymTask, build_omp_gym_task_bank, format_lsp_gym_prompt
from ml_research.omp_gym.episode_factory import generate_lsp_grounded_byte_corpus

OUT_PATH = Path("results/exp15a_bv_marginal_ponder.json")
WALL_BUDGET_S = 300.0


def _make_cfg(name: str, *, use_ponder: bool, prior_p: float = 0.30) -> LeafCoreV2Config:
    return LeafCoreV2Config(
        name=name,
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
        use_pointer_head=True,
        pointer_heads=4,
        pointer_dh=32,
        pointer_min_lag=8,
        use_ponder_marginal=use_ponder,
        ponder_prior_p=prior_p,
    )


def _eval_gym_with_exit(
    model: LeafCoreV2,
    gym: OmpGymClient,
    tasks: list[OmpGymTask],
    *,
    exit_threshold: float | None = None,
) -> dict:
    """Evaluate LIVE `omp-gym` tasks measuring both solve rate AND real wall-clock speed & ticks/byte."""
    t0 = time.monotonic()
    details = []
    solved = 0
    edits_solved = 0
    edits_total = 0
    rewards = []
    total_bytes = 0
    total_ticks = 0

    for task in tasks:
        rst = gym.reset(task)
        prompt = format_lsp_gym_prompt(task, rst.get("diag_text", ""))
        gen_b, st = generate_bytes_leaf_v2(
            model,
            prompt.encode("utf-8"),
            max_new_bytes=240,
            max_ctx=768,
            exit_threshold=exit_threshold,
            return_stats=True,
        )
        total_bytes += st["n_bytes"]
        total_ticks += int(sum(st["ticks_per_byte"]))
        ev = gym.eval_generation(task, gen_b)
        is_solved = bool(ev["reward"] >= 0.99)
        is_edit = task.test_cmd is not None
        rewards.append(ev["reward"])
        if is_solved:
            solved += 1
        if is_edit:
            edits_total += 1
            if is_solved:
                edits_solved += 1
        details.append(
            {
                "task_id": task.task_id,
                "language": task.language,
                "is_edit": is_edit,
                "reward": ev["reward"],
                "solved": is_solved,
                "mean_ticks": st["mean_ticks"],
                "n_bytes": st["n_bytes"],
                "pred": gen_b.decode("utf-8", errors="replace")[:220],
            }
        )

    dt = max(1e-6, time.monotonic() - t0)
    return {
        "exit_threshold": exit_threshold,
        "n_tasks": len(tasks),
        "solved": solved,
        "solve_rate": round(solved / max(1, len(tasks)), 4),
        "edits_solved": edits_solved,
        "edits_total": edits_total,
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_ticks_per_byte": round(total_ticks / max(1, total_bytes), 3),
        "total_bytes": total_bytes,
        "wall_s": round(dt, 2),
        "decode_bytes_per_sec": round(total_bytes / dt, 1),
        "details": details,
    }


def _eval_ponder_introspection(
    model: LeafCoreV2,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    *,
    seq_len: int = 512,
    n_windows: int = 24,
) -> dict:
    """Deep introspection of learned halting distribution q_{n,r} on held-out `omp` coding bytes."""
    K = model.cfg.recurrence_k
    max_start = max(1, len(val_stream) - seq_len - 2)
    stride = max(1, max_start // max(1, n_windows))

    all_depths = []
    all_nlls = []
    all_entropies = []
    all_asst = []
    q_hist = np.zeros(K, dtype=np.float64)
    tick_nll_sum = np.zeros(K, dtype=np.float64)
    mix_nll_sum = 0.0
    total_toks = 0

    tau_grid = [0.50, 0.70, 0.85, 0.95, 1.00]
    tau_nll = {t: 0.0 for t in tau_grid}
    tau_ticks = {t: 0.0 for t in tau_grid}

    for i in range(n_windows):
        s = min(max_start - 1, i * stride)
        xb = mx.array(val_stream[s : s + seq_len][None, :].astype(np.int32))
        yb = mx.array(val_stream[s + 1 : s + 1 + seq_len][None, :].astype(np.int32))
        mb = val_mask[s + 1 : s + 1 + seq_len].astype(np.float32)

        lg, dg = model.forward_with_diagnostics(xb, collect_ticks=False)
        # Marginal NLL & entropy
        ce_mix = nn.losses.cross_entropy(lg, yb, reduction="none")[0]  # [T]
        logp_mix = lg[0] - mx.logsumexp(lg[0], axis=-1, keepdims=True)
        ent = -mx.sum(mx.exp(logp_mix) * logp_mix, axis=-1)  # [T]

        q_np = np.asarray(dg["q_probs"][:, 0, :], dtype=np.float64)  # [K, T]
        ed_np = np.asarray(dg["expected_depth_per_tok"][0], dtype=np.float64)  # [T]
        nll_np = np.asarray(ce_mix, dtype=np.float64)  # [T]
        ent_np = np.asarray(ent, dtype=np.float64)  # [T]

        # Per-tick NLLs [K, T]
        all_lg = dg["all_logits"][:, 0, :, :]  # [K, T, 256]
        tick_ce_list = []
        for k in range(K):
            tk_ce = nn.losses.cross_entropy(all_lg[k], yb[0], reduction="none")
            tick_ce_list.append(np.asarray(tk_ce, dtype=np.float64))
        tick_ce = np.stack(tick_ce_list, axis=0)  # [K, T]

        q_hist += np.sum(q_np, axis=1)
        tick_nll_sum += np.sum(tick_ce, axis=1)
        mix_nll_sum += float(np.sum(nll_np))
        total_toks += seq_len

        all_depths.append(ed_np)
        all_nlls.append(nll_np)
        all_entropies.append(ent_np)
        all_asst.append(mb)

        # Hard early-exit evaluation at each threshold tau
        cum_q = np.cumsum(q_np, axis=0)  # [K, T]
        for tau in tau_grid:
            if tau >= 1.0:
                exit_idx = np.full(seq_len, K - 1, dtype=np.int32)
            else:
                reached = cum_q >= tau  # [K, T]
                # First tick where cum_q >= tau, else K-1
                has_hit = np.any(reached, axis=0)
                first_hit = np.argmax(reached, axis=0)
                exit_idx = np.where(has_hit, first_hit, K - 1)
            chosen_nll = tick_ce[exit_idx, np.arange(seq_len)]
            tau_nll[tau] += float(np.sum(chosen_nll))
            tau_ticks[tau] += float(np.sum(exit_idx + 1))

    depths_v = np.concatenate(all_depths)
    nlls_v = np.concatenate(all_nlls)
    ents_v = np.concatenate(all_entropies)
    asst_v = np.concatenate(all_asst)

    rho_nll = _spearman_rho(depths_v, nlls_v)
    rho_ent = _spearman_rho(depths_v, ents_v)

    # Top-20% easiest vs top-20% hardest bytes by NLL
    q20, q80 = np.quantile(nlls_v, [0.20, 0.80])
    easy_depth = float(np.mean(depths_v[nlls_v <= q20]))
    hard_depth = float(np.mean(depths_v[nlls_v >= q80]))
    asst_mask = asst_v > 0.5
    asst_depth = float(np.mean(depths_v[asst_mask])) if np.any(asst_mask) else 0.0
    prompt_depth = float(np.mean(depths_v[~asst_mask])) if np.any(~asst_mask) else 0.0

    return {
        "expected_depth_mean": round(float(np.mean(depths_v)), 3),
        "expected_depth_std": round(float(np.std(depths_v)), 3),
        "expected_depth_quantiles_p10_p50_p90": [round(float(x), 3) for x in np.quantile(depths_v, [0.10, 0.50, 0.90])],
        "q_mass_by_tick": [round(float(x / total_toks), 4) for x in q_hist],
        "per_tick_bpc_ladder": [round(float(x / (total_toks * LN2)), 4) for x in tick_nll_sum],
        "marginal_mix_bpc": round(float(mix_nll_sum / (total_toks * LN2)), 4),
        "spearman_depth_vs_nll": round(rho_nll, 4),
        "spearman_depth_vs_entropy": round(rho_ent, 4),
        "easy_20pct_mean_depth": round(easy_depth, 3),
        "hard_20pct_mean_depth": round(hard_depth, 3),
        "hard_minus_easy_ticks": round(hard_depth - easy_depth, 3),
        "prompt_mean_depth": round(prompt_depth, 3),
        "assistant_mean_depth": round(asst_depth, 3),
        "hard_exit_sweep_L512": [
            {
                "tau": tau,
                "mean_ticks": round(tau_ticks[tau] / total_toks, 3),
                "bpc": round(tau_nll[tau] / (total_toks * LN2), 4),
                "delta_vs_mix_bpc": round((tau_nll[tau] - mix_nll_sum) / (total_toks * LN2), 4),
            }
            for tau in tau_grid
        ],
    }


def _trace_live_bugfix_depths(
    model: LeafCoreV2,
    gym: OmpGymClient,
    task: OmpGymTask,
    *,
    exit_threshold: float = 0.70,
) -> dict:
    """Record byte-by-byte expected depth and early-exit ticks on a concrete live `omp-gym` bug fix."""
    rst = gym.reset(task)
    prompt = format_lsp_gym_prompt(task, rst.get("diag_text", ""))
    prompt_b = prompt.encode("utf-8")
    gen_b, st = generate_bytes_leaf_v2(
        model, prompt_b, max_new_bytes=200, max_ctx=768, exit_threshold=exit_threshold, return_stats=True
    )
    ev = gym.eval_generation(task, gen_b)

    # Also compute exact full-pass E[depth] on every generated byte for clean visualization!
    full_b = prompt_b + gen_b
    x = mx.array([list(full_b[:-1])], dtype=mx.int32)
    _, dg = model.forward_with_diagnostics(x)
    ed = np.asarray(dg["expected_depth_per_tok"][0], dtype=np.float64)
    gen_start = len(prompt_b) - 1
    gen_ed = ed[gen_start : gen_start + len(gen_b)]

    chars = [chr(b) if 32 <= b < 127 else f"\\x{b:02x}" for b in gen_b]
    pairs = [
        {"ch": ch, "exp_depth": round(float(d), 2), "exit_ticks": int(tk)}
        for ch, d, tk in zip(chars, gen_ed, st["ticks_per_byte"])
    ]
    return {
        "task_id": task.task_id,
        "solved": bool(ev["reward"] >= 0.99),
        "reward": ev["reward"],
        "mean_exit_ticks": st["mean_ticks"],
        "mean_expected_depth": round(float(np.mean(gen_ed)), 3) if len(gen_ed) else 0.0,
        "pred": gen_b.decode("utf-8", errors="replace"),
        "byte_trace": pairs,
    }


def _train_arm(
    arm_name: str,
    *,
    use_ponder: bool,
    beta_ponder: float,
    prior_p: float,
    omp_stream: np.ndarray,
    omp_mask: np.ndarray,
    lsp_stream: np.ndarray,
    lsp_mask: np.ndarray,
    lsp_starts: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    gym: OmpGymClient,
    eval_tasks: list[OmpGymTask],
) -> dict:
    print(f"\n================ ARM: {arm_name} (ponder={use_ponder}, beta_kl={beta_ponder}, p={prior_p}) ================", flush=True)
    cfg = _make_cfg(arm_name, use_ponder=use_ponder, prior_p=prior_p)
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    model = LeafCoreV2(cfg)
    pb = model.param_breakdown()
    lr = 2.2e-3
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: LeafCoreV2, xb: mx.array, yb: mx.array, mb: mx.array, k_t: int) -> mx.array:
        lg, dg = m.forward_with_diagnostics(xb, recurrence_k=k_t, collect_ticks=False)
        w = 1.0 + 2.5 * mb
        if use_ponder:
            # Exact `@cirnosad` Boundary-Value Marginal-Depth Free-Energy:
            #   sum_n alpha_n * (-ln sum_r q_{n,r} p_out(x_n | s_{n,r})) + beta_ponder * D_KL(q_n || Geom(p))
            ce_marg = nn.losses.cross_entropy(lg, yb, reduction="none")
            base_loss = mx.sum(ce_marg * w) / mx.sum(w)
            if beta_ponder > 0.0:
                kl_loss = mx.sum(dg["ponder_kl_per_tok"] * w) / mx.sum(w)
            else:
                kl_loss = mx.array(0.0, dtype=mx.float32)
            return base_loss + beta_ponder * kl_loss + 0.04 * dg["fp_loss"]
        else:
            ce_k = nn.losses.cross_entropy(lg, yb, reduction="none")
            ce_prev = nn.losses.cross_entropy(dg["prev_logits"], yb, reduction="none")
            return (mx.sum(ce_k * w) / mx.sum(w)) + 0.10 * (mx.sum(ce_prev * w) / mx.sum(w)) + 0.04 * dg["fp_loss"]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.monotonic()
    step = 0
    bytes_seen = 0

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= WALL_BUDGET_S:
            break
        frac = min(1.0, elapsed / WALL_BUDGET_S)
        cur_lr = lr * (frac / 0.05 + 0.05) if frac < 0.05 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.05) / 0.95)))
        optimizer.learning_rate = cur_lr
        omp_hi = 0.50 if frac < 0.20 else min(1.0, 0.50 + 0.50 * ((frac - 0.20) / 0.35))
        xb, yb, mb = _sample_aligned_dual_batch(
            omp_stream, omp_mask, lsp_stream, lsp_mask, lsp_starts, rng, BATCH_SIZE, TRAIN_SEQ_LEN,
            lsp_frac=0.50, omp_max_frac=omp_hi,
        )
        # Keep K=6 fixed during marginal-ponder training so q_r prior matches exactly; K+1 on 1/4 for control
        k_t = cfg.recurrence_k if use_ponder else ((cfg.recurrence_k + 1) if (step % 4 == 3) else cfg.recurrence_k)
        loss, grads = loss_and_grad(model, xb, yb, mb, k_t)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step += 1
        bytes_seen += BATCH_SIZE * TRAIN_SEQ_LEN
        if step % 300 == 0 or step == 1:
            extra = ""
            if use_ponder:
                _, dg_chk = model.forward_with_diagnostics(xb[:2])
                mx.eval(dg_chk["expected_depth_mean"], dg_chk["ponder_kl"])
                extra = f" | E[d]={float(dg_chk['expected_depth_mean'].item()):.2f} | kl={float(dg_chk['ponder_kl'].item()):.3f}"
            print(f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | obj_bpc={float(loss.item())/LN2:.3f}{extra}", flush=True)

    train_s = time.monotonic() - t0
    bpc_512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)
    bpc_4096 = _eval_bpc(model, val_stream, val_mask, 4096, n_windows=8)

    # Test-time depth extrapolation K=6 -> K=8 on L512
    # (Temporarily bump recurrence_k in forward)
    orig_k = model.cfg.recurrence_k
    model.cfg.recurrence_k = 8
    bpc_512_k8 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)
    model.cfg.recurrence_k = orig_k

    ood16 = _eval_ood_16_full(model)
    gym_full = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=None)

    arm_res: dict = {
        "arm": arm_name,
        "use_ponder": use_ponder,
        "beta_ponder": beta_ponder,
        "prior_p": prior_p,
        "params": pb,
        "train_steps": step,
        "train_wall_s": round(train_s, 1),
        "train_bytes_seen": bytes_seen,
        "omp_val_L512": bpc_512,
        "omp_val_L512_K8_extrap": bpc_512_k8,
        "omp_val_L4096": bpc_4096,
        "ood_leaf_16": {k: v for k, v in ood16.items() if k != "details"},
        "omp_gym_full": gym_full,
    }

    print(
        f"  [{arm_name}] steps={step} ({bytes_seen/1e6:.2f} MB) | "
        f"L512={bpc_512['overall_bpc']:.3f} (K8={bpc_512_k8['overall_bpc']:.3f}) -> 8x={bpc_4096['overall_bpc']:.3f} | "
        f"OOD-16={ood16['pass_full']}/16 | LIVE omp-gym={gym_full['solved']}/8 "
        f"(edits={gym_full['edits_solved']}/6, R={gym_full['mean_reward']:.3f}, {gym_full['decode_bytes_per_sec']:.0f} B/s)",
        flush=True,
    )

    if use_ponder:
        intro = _eval_ponder_introspection(model, val_stream, val_mask, seq_len=512, n_windows=24)
        arm_res["ponder_introspection"] = intro
        print(
            f"  [{arm_name} INTRO] E[depth]={intro['expected_depth_mean']:.2f}±{intro['expected_depth_std']:.2f} "
            f"| q_ticks={intro['q_mass_by_tick']} | rho(d,NLL)={intro['spearman_depth_vs_nll']:+.3f} "
            f"| rho(d,H)={intro['spearman_depth_vs_entropy']:+.3f} | easy={intro['easy_20pct_mean_depth']:.2f} vs hard={intro['hard_20pct_mean_depth']:.2f} (+{intro['hard_minus_easy_ticks']:.2f} ticks!)",
            flush=True,
        )

        # TRUE wall-clock early-exit sweep on LIVE `omp-gym`!
        gym_exit_sweep = []
        for tau in [0.50, 0.70, 0.85]:
            g_ex = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=tau)
            speedup = g_ex["decode_bytes_per_sec"] / max(1e-6, gym_full["decode_bytes_per_sec"])
            row = {
                "tau": tau,
                "solved": g_ex["solved"],
                "edits_solved": g_ex["edits_solved"],
                "mean_reward": g_ex["mean_reward"],
                "mean_ticks_per_byte": g_ex["mean_ticks_per_byte"],
                "decode_bytes_per_sec": g_ex["decode_bytes_per_sec"],
                "speedup_vs_full": round(speedup, 2),
                "wall_s": g_ex["wall_s"],
            }
            gym_exit_sweep.append(row)
            print(
                f"    [TRUE Early-Exit tau={tau:.2f}] omp-gym={row['solved']}/8 (edits={row['edits_solved']}/6, R={row['mean_reward']:.3f}) "
                f"| ticks/byte={row['mean_ticks_per_byte']:.2f}/6.0 | {row['decode_bytes_per_sec']:.0f} B/s ({row['speedup_vs_full']:.2f}x speedup!)",
                flush=True,
            )
        arm_res["omp_gym_early_exit_sweep"] = gym_exit_sweep

        # Concrete byte-by-byte trace on `ev_py_sign_bug` (`finance/fee.py`)!
        target_task = next((t for t in eval_tasks if t.task_id == "ev_py_sign_bug"), eval_tasks[0])
        trace = _trace_live_bugfix_depths(model, gym, target_task, exit_threshold=0.70)
        arm_res["sample_bugfix_depth_trace"] = trace

    return arm_res


def main() -> None:
    t_all = time.monotonic()
    print("=== Stage 15A: Boundary-Value Marginal-Depth Pondering Free-Energy Shootout (`4.67 MiB` LeafCoreV2) ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, _, _ = load_omp_byte_corpus(DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=0)
    omp_stream, omp_mask, _, _ = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS,
        exclude_keys=val_keys,
        max_total_bytes=64_000_000,
        max_probes=0,
        strip_refusal_slop=True,
        sort_by_difficulty=True,
    )
    lsp_stream, lsp_mask, _ = generate_lsp_grounded_byte_corpus(n_episodes=16000, seed=2026)
    lsp_starts = _find_episode_starts(lsp_stream)
    _, eval_tasks = build_omp_gym_task_bank()

    arms_spec = [
        ("fixed_k6_control", False, 0.0, 0.30),
        ("bv_marginal_pure", True, 0.0, 0.30),
        ("bv_marginal_prior", True, 0.025, 0.30),
    ]

    results = []
    with OmpGymClient(enable_lsp=False) as gym:
        for arm_name, use_p, beta_kl, p_pr in arms_spec:
            r = _train_arm(
                arm_name,
                use_ponder=use_p,
                beta_ponder=beta_kl,
                prior_p=p_pr,
                omp_stream=omp_stream,
                omp_mask=omp_mask,
                lsp_stream=lsp_stream,
                lsp_mask=lsp_mask,
                lsp_starts=lsp_starts,
                val_stream=val_stream,
                val_mask=val_mask,
                gym=gym,
                eval_tasks=eval_tasks,
            )
            results.append(r)

    out = {
        "stage": "15A",
        "wall_budget_per_arm_s": WALL_BUDGET_S,
        "arms": results,
        "total_wall_s": round(time.monotonic() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 15A SUMMARY TABLE (4.67 MiB Q4+8, 300s/arm) ================", flush=True)
    for r in results:
        g = r["omp_gym_full"]
        line = (
            f"  {r['arm']:18s} | steps={r['train_steps']:4d} | "
            f"L512={r['omp_val_L512']['overall_bpc']:.3f} -> 8x={r['omp_val_L4096']['overall_bpc']:.3f} | "
            f"OOD-16={r['ood_leaf_16']['pass_full']:2d}/16 | "
            f"LIVE omp-gym={g['solved']}/8 (edits={g['edits_solved']}/6, R={g['mean_reward']:.3f}, {g['decode_bytes_per_sec']:.0f} B/s)"
        )
        if "ponder_introspection" in r:
            pi = r["ponder_introspection"]
            line += f" | E[d]={pi['expected_depth_mean']:.2f} rho(NLL)={pi['spearman_depth_vs_nll']:+.3f} (+{pi['hard_minus_easy_ticks']:.2f}t)"
        print(line, flush=True)


if __name__ == "__main__":
    main()
