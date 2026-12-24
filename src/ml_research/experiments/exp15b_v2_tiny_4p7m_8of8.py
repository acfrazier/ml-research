r"""Stage 15B-v2: Chasing `8/8` LIVE `omp-gym` (Python + C + Rust) in the TINY `4.67 MiB` `1x6` Pure Depth-MoE!

Synthesizes the EXACT mechanistic lessons of Stages 15A + 15B:
  1. `1x6` looped `4.67 MiB` Q4+8 (`1.25M` neural + `4.0 MiB` INT8 Engram) beats `2x4` for spontaneous
     Depth-MoE (`rho(d,H)=+0.42`, `+1.11` hard-vs-easy ticks!) because a thinner single tick forces
     genuine depth stratification instead of collapsing into Tick 1.
  2. Upgraded open-vocab `episode_factory.py` (realistic multi-line Apple Clang `cc` & `rustc` E0425
     diagnostics + `SEQ_LEN=768` so 100% of episodes fit unclipped!) just unlocked `2/2` (`100%`)
     unseen C & Rust edits (`codec/crc.c` and `raft/quorum.rs`) on the very first run!
  3. Skipping fixed-12-task RLVR eliminates the `train_tasks` overfitting (`R: 0.844 -> 0.631`) seen
     in 15B, giving all `540s` (~1,800 steps) to pure open-vocab (`>10^9` IDs) Boundary-Value SFT!
  4. Sweeps TRUE wall-clock early-exit (`tau in {0.50, 0.70, 0.85, Full}`), verifies `Q8` (`5.20 MiB`)
     & `Q4+8` (`4.67 MiB`) LIVE inside `oh-my-pi`, and exports the standalone INT8 champion!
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
from mlx.utils import tree_unflatten

from ml_research.experiments.exp14_omp_gym_leaf_ladder import (
    CKPT_DIR,
    LN2,
    _eval_bpc,
)
from ml_research.experiments.exp14_v2_induction_omp_gym import (
    _find_episode_starts,
    _sample_aligned_dual_batch,
)
from ml_research.experiments.exp14_v3_pointer_omp_gym import (
    _eval_ood_16_full,
)
from ml_research.experiments.exp15a_bv_marginal_ponder import (
    _eval_gym_with_exit,
    _eval_ponder_introspection,
    _trace_live_bugfix_depths,
)
from ml_research.leaf_agent.leaf_core_v2 import (
    LeafCoreV2,
    LeafCoreV2Config,
    apply_fake_quant_for_audit,
    load_leaf_v2_checkpoint,
    save_leaf_v2_checkpoint,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
)
from ml_research.omp_gym import OmpGymClient, build_omp_gym_task_bank
from ml_research.omp_gym.episode_factory import generate_lsp_grounded_byte_corpus

OUT_PATH = Path("results/exp15b_v2_tiny_4p7m_8of8.json")
SEQ_LEN = 768
BATCH_SIZE = 10
WALL_BUDGET_S = 540.0


def main() -> None:
    t_all = time.monotonic()
    print("=== Stage 15B-v2: TINY `4.67 MiB` `1x6` Pure Depth-MoE Chasing `8/8` LIVE `omp-gym` (Py+C+Rust) ===", flush=True)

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
    lsp_stream, lsp_mask, lsp_stats = generate_lsp_grounded_byte_corpus(n_episodes=20000, seed=2028)
    lsp_starts = _find_episode_starts(lsp_stream)
    _, eval_tasks = build_omp_gym_task_bank()
    print(f"Open-vocab `<|lsp|>` corpus: {lsp_stats}", flush=True)

    cfg = LeafCoreV2Config(
        name="leaf_v2_tiny_4p7m_depth_moe_polyglot",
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
        use_ponder_marginal=True,
        ponder_prior_p=0.30,
    )
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    model = LeafCoreV2(cfg)
    pb = model.param_breakdown()
    lr = 2.2e-3
    print(
        f"Model [{cfg.name}]: neural={pb['neural_params']/1e6:.2f}M ({pb['neural_int8_mib']}MiB INT8 / "
        f"{pb['neural_int4_mib']}MiB INT4) + engram={pb['engram_int8_mib']}MiB INT8 "
        f"-> total_q4_8={pb['total_int4_engram8_mib']} MiB (Q8={pb['total_int8_mib']} MiB) | budget={WALL_BUDGET_S:.0f}s",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: LeafCoreV2, xb: mx.array, yb: mx.array, mb: mx.array) -> mx.array:
        lg, dg = m.forward_with_diagnostics(xb, collect_ticks=False)
        w = 1.0 + 2.5 * mb
        ce_marg = nn.losses.cross_entropy(lg, yb, reduction="none")
        return (mx.sum(ce_marg * w) / mx.sum(w)) + 0.04 * dg["fp_loss"]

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
            omp_stream, omp_mask, lsp_stream, lsp_mask, lsp_starts, rng, BATCH_SIZE, SEQ_LEN,
            lsp_frac=0.55, omp_max_frac=omp_hi,
        )
        loss, grads = loss_and_grad(model, xb, yb, mb)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step += 1
        bytes_seen += BATCH_SIZE * SEQ_LEN
        if step % 300 == 0 or step == 1:
            _, dg_chk = model.forward_with_diagnostics(xb[:2])
            mx.eval(dg_chk["expected_depth_mean"])
            print(
                f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | "
                f"obj_bpc={float(loss.item())/LN2:.3f} | E[d]={float(dg_chk['expected_depth_mean'].item()):.2f}/6.0",
                flush=True,
            )

    train_s = time.monotonic() - t0
    print(f"  Finished SFT: {step} steps ({bytes_seen/1e6:.2f} MB) in {train_s:.1f}s. Evaluating...", flush=True)

    with OmpGymClient(enable_lsp=False) as gym:
        bpc_512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)
        bpc_4096 = _eval_bpc(model, val_stream, val_mask, 4096, n_windows=8)
        ood16 = _eval_ood_16_full(model)
        gym_full = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=None)
        intro = _eval_ponder_introspection(model, val_stream, val_mask, seq_len=512, n_windows=24)

        exit_sweep = []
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
                "details": g_ex["details"],
            }
            exit_sweep.append(row)
            print(
                f"  [TRUE Early-Exit tau={tau:.2f}] LIVE omp-gym={row['solved']}/8 (edits={row['edits_solved']}/6, R={row['mean_reward']:.3f}) "
                f"| ticks/byte={row['mean_ticks_per_byte']:.2f}/6.0 | {row['decode_bytes_per_sec']:.0f} B/s ({row['speedup_vs_full']:.2f}x speedup!)",
                flush=True,
            )

        backup = apply_fake_quant_for_audit(model, neural_bits=8, engram_bits=8)
        q8_bpc = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
        q8_gym = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=None)
        q8_gym_fast = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=0.70)
        q8_ood = _eval_ood_16_full(model)
        model.update(tree_unflatten(backup))

        backup = apply_fake_quant_for_audit(model, neural_bits=4, engram_bits=8)
        q4_bpc = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
        q4_gym = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=None)
        q4_gym_fast = _eval_gym_with_exit(model, gym, eval_tasks, exit_threshold=0.70)
        q4_ood = _eval_ood_16_full(model)
        model.update(tree_unflatten(backup))

        ckpt_info = save_leaf_v2_checkpoint(model, CKPT_DIR, quantize_int8=True)
        reloaded = load_leaf_v2_checkpoint(CKPT_DIR)
        reload_gym = _eval_gym_with_exit(reloaded, gym, eval_tasks, exit_threshold=None)
        reload_gym_fast = _eval_gym_with_exit(reloaded, gym, eval_tasks, exit_threshold=0.70)
        reload_ood = _eval_ood_16_full(reloaded)

        # Concrete byte-by-byte traces on BOTH Rust & C unseen bug fixes!
        rs_task = next(t for t in eval_tasks if t.task_id == "ev_rs_undef_var")
        c_task = next(t for t in eval_tasks if t.task_id == "ev_c_missing_semi")
        rs_trace = _trace_live_bugfix_depths(model, gym, rs_task, exit_threshold=0.70)
        c_trace = _trace_live_bugfix_depths(model, gym, c_task, exit_threshold=0.70)

    res = {
        "stage": "15B-v2",
        "model": cfg.name,
        "params": pb,
        "train_steps": step,
        "train_wall_s": round(train_s, 1),
        "train_bytes_seen": bytes_seen,
        "omp_val_L512": bpc_512,
        "omp_val_L4096": bpc_4096,
        "ood_leaf_16": {k: v for k, v in ood16.items() if k != "details"},
        "ood_leaf_16_details": ood16["details"],
        "omp_gym_full": gym_full,
        "ponder_introspection": intro,
        "omp_gym_early_exit_sweep": exit_sweep,
        "quant_int8_all": {
            "total_mib": pb["total_int8_mib"],
            "L512_bpc": q8_bpc,
            "L512_delta": round(q8_bpc - bpc_512["overall_bpc"], 4),
            "gym_solved": q8_gym["solved"],
            "gym_edits_solved": q8_gym["edits_solved"],
            "gym_mean_reward": q8_gym["mean_reward"],
            "gym_tau070_solved": q8_gym_fast["solved"],
            "gym_tau070_bps": q8_gym_fast["decode_bytes_per_sec"],
            "ood16_pass": q8_ood["pass_full"],
        },
        "quant_int4_engram8": {
            "total_mib": pb["total_int4_engram8_mib"],
            "L512_bpc": q4_bpc,
            "L512_delta": round(q4_bpc - bpc_512["overall_bpc"], 4),
            "gym_solved": q4_gym["solved"],
            "gym_edits_solved": q4_gym["edits_solved"],
            "gym_mean_reward": q4_gym["mean_reward"],
            "gym_tau070_solved": q4_gym_fast["solved"],
            "gym_tau070_bps": q4_gym_fast["decode_bytes_per_sec"],
            "ood16_pass": q4_ood["pass_full"],
        },
        "standalone_int8_checkpoint": {
            **ckpt_info,
            "reload_gym_solved": reload_gym["solved"],
            "reload_gym_edits_solved": reload_gym["edits_solved"],
            "reload_gym_mean_reward": reload_gym["mean_reward"],
            "reload_gym_fast_tau070_solved": reload_gym_fast["solved"],
            "reload_gym_fast_tau070_bps": reload_gym_fast["decode_bytes_per_sec"],
            "reload_ood16_pass": reload_ood["pass_full"],
        },
        "rust_bugfix_depth_trace": rs_trace,
        "c_bugfix_depth_trace": c_trace,
        "total_wall_s": round(time.monotonic() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 15B-v2: TINY `4.67 MiB` `1x6` POLYGLOT DEPTH-MOE ================", flush=True)
    print(
        f"  FP32 Full: L512={bpc_512['overall_bpc']:.3f}->8x={bpc_4096['overall_bpc']:.3f} | "
        f"OOD-16={ood16['pass_full']}/16 (ground={ood16['grounded']}/16) | "
        f"LIVE omp-gym={gym_full['solved']}/8 (edits={gym_full['edits_solved']}/6, R={gym_full['mean_reward']:.3f}, {gym_full['decode_bytes_per_sec']:.0f} B/s)",
        flush=True,
    )
    print(
        f"  Depth-MoE: E[d]={intro['expected_depth_mean']:.2f}±{intro['expected_depth_std']:.2f}/6.0 | "
        f"rho(d,H)={intro['spearman_depth_vs_entropy']:+.3f} | easy={intro['easy_20pct_mean_depth']:.2f} vs hard={intro['hard_20pct_mean_depth']:.2f} (+{intro['hard_minus_easy_ticks']:.2f}t) | "
        f"mix={intro['marginal_mix_bpc']:.3f} vs ticks={intro['per_tick_bpc_ladder']}",
        flush=True,
    )
    print(
        f"  Q8 ({pb['total_int8_mib']} MiB): ΔBPC={res['quant_int8_all']['L512_delta']:+.4f} | "
        f"omp-gym={q8_gym['solved']}/8 (tau=0.70: {q8_gym_fast['solved']}/8 @ {q8_gym_fast['decode_bytes_per_sec']:.0f} B/s) | OOD-16={q8_ood['pass_full']}/16",
        flush=True,
    )
    print(
        f"  Q4+8 ({pb['total_int4_engram8_mib']} MiB): ΔBPC={res['quant_int4_engram8']['L512_delta']:+.4f} | "
        f"omp-gym={q4_gym['solved']}/8 (tau=0.70: {q4_gym_fast['solved']}/8 @ {q4_gym_fast['decode_bytes_per_sec']:.0f} B/s) | OOD-16={q4_ood['pass_full']}/16",
        flush=True,
    )
    print(
        f"  Standalone INT8 ({ckpt_info['weights_mib']} MiB): reload={reload_gym['solved']}/8 | "
        f"tau=0.70={reload_gym_fast['solved']}/8 @ {reload_gym_fast['decode_bytes_per_sec']:.0f} B/s | OOD-16={reload_ood['pass_full']}/16",
        flush=True,
    )
    print("\n--- LIVE `omp-gym` Unseen Eval Details (Full vs tau=0.70 Early-Exit) ---", flush=True)
    for row in gym_full["details"]:
        print(f"  [Full] {row['task_id']:20s} ({row['language']:6s}) | R={row['reward']:.2f} solved={row['solved']} | {row['pred'][:135]}", flush=True)
    tau70 = next(x for x in exit_sweep if abs(x["tau"] - 0.70) < 1e-6)
    for row in tau70["details"]:
        print(f"  [0.70] {row['task_id']:20s} ({row['language']:6s}) | R={row['reward']:.2f} solved={row['solved']} | {row['pred'][:135]}", flush=True)


if __name__ == "__main__":
    main()
