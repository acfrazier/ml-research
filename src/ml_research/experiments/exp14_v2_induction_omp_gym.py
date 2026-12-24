r"""Stage 14-v2: Open-Vocabulary Anti-Memorization Induction Proof + Live Lockstep `omp-gym` RLVR!

Directly tests our Round-1 mechanistic discovery:
  - Round 1 (closed 24-word vocab): `leaf_v2_tiny_4p6m` (1.19M + 8 MiB -> 4.63 MiB Q4+8) learned
    valid JSON (13/16 OOD) & exact bug-class edits (adding `:`, fixing `abss->abs`), but took the
    memorization shortcut (`"vector/split.py"`) -> 0/16 OOD grounded, 0/8 `omp-gym` solved!
  - Round 2 (THIS SCRIPT — Open-Vocabulary >10^9 random identifiers, memorization impossible!):
    Forces genuine byte-level ALiBi induction heads + `EpisodicCopyRadar` to form!
    Tests TWO ultra-compact rungs (`4.63 MiB` `1.19M` AND `10.53 MiB` `4.74M`) trained cleanly on
    50% real `omp` + 50% open-vocab `<|lsp|>` episodes (aligned episode-boundary sampling so
    position 0 matches live inference!), followed by **Live Closed-Loop `omp-gym` RLVR**!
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
    BATCH_SIZE,
    CKPT_DIR,
    LN2,
    TRAIN_SEQ_LEN,
    _eval_bpc,
    _eval_omp_gym_tasks,
    _eval_omp_probes,
    _eval_ood_leaf_16,
    _run_closed_loop_omp_gym_rlvr,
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

OUT_PATH = Path("results/exp14_v2_induction_omp_gym.json")


def _find_episode_starts(stream: np.ndarray) -> np.ndarray:
    """Locate `<|user|>\n` offsets so training batches also see position-0 aligned episodes!"""
    raw = stream.tobytes()
    needle = b"<|user|>\n"
    starts = []
    pos = 0
    while True:
        idx = raw.find(needle, pos)
        if idx == -1:
            break
        starts.append(idx)
        pos = idx + len(needle)
    return np.array(starts, dtype=np.int64)


def _sample_aligned_dual_batch(
    omp_stream: np.ndarray,
    omp_mask: np.ndarray,
    lsp_stream: np.ndarray,
    lsp_mask: np.ndarray,
    lsp_starts: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    *,
    lsp_frac: float = 0.50,
    omp_max_frac: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Mix 50% real `omp` + 50% open-vocab `<|lsp|>` episodes (half aligned to position 0!)."""
    n_lsp = int(round(batch_size * lsp_frac))
    n_omp = batch_size - n_lsp
    xs, ys, ms = [], [], []

    n1 = len(omp_stream) - seq_len - 1
    hi1 = min(n1, max(seq_len + 2, int(n1 * omp_max_frac)))
    for s in rng.integers(0, hi1, size=n_omp):
        xs.append(omp_stream[s : s + seq_len])
        ys.append(omp_stream[s + 1 : s + seq_len + 1])
        ms.append(omp_mask[s + 1 : s + seq_len + 1])

    valid_starts = lsp_starts[lsp_starts < (len(lsp_stream) - seq_len - 1)]
    for i in range(n_lsp):
        if i % 2 == 0 and len(valid_starts) > 0:
            s = int(valid_starts[int(rng.integers(len(valid_starts)))])
        else:
            s = int(rng.integers(0, len(lsp_stream) - seq_len - 1))
        xs.append(lsp_stream[s : s + seq_len])
        ys.append(lsp_stream[s + 1 : s + seq_len + 1])
        ms.append(lsp_mask[s + 1 : s + seq_len + 1])

    return (
        mx.array(np.stack(xs, axis=0).astype(np.int32)),
        mx.array(np.stack(ys, axis=0).astype(np.int32)),
        mx.array(np.stack(ms, axis=0).astype(np.float32)),
    )


def _train_induction_rung(
    cfg: LeafCoreV2Config,
    omp_stream: np.ndarray,
    omp_mask: np.ndarray,
    lsp_stream: np.ndarray,
    lsp_mask: np.ndarray,
    lsp_starts: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    val_probes: list[tuple[bytes, bytes]],
    gym: OmpGymClient,
    eval_tasks: list,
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
        f"\n=== Training [{cfg.name}] (Open-Vocab Induction!) | neural={pb['neural_params']/1e6:.2f}M "
        f"(Q4+8={pb['total_int4_engram8_mib']} MiB / Q8={pb['total_int8_mib']} MiB) | budget={wall_budget_s:.0f}s ===",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: LeafCoreV2, xb: mx.array, yb: mx.array, mb: mx.array, k_t: int) -> mx.array:
        lg, dg = m.forward_with_diagnostics(xb, recurrence_k=k_t, collect_ticks=False)
        # Weight assistant/tool bytes 3.0x to drive razor-sharp induction copying!
        w = 1.0 + 2.0 * mb
        ce_k = nn.losses.cross_entropy(lg, yb, reduction="none")
        ce_prev = nn.losses.cross_entropy(dg["prev_logits"], yb, reduction="none")
        return (mx.sum(ce_k * w) / mx.sum(w)) + 0.10 * (mx.sum(ce_prev * w) / mx.sum(w)) + 0.04 * dg["fp_loss"]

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
        omp_hi = 0.50 if frac < 0.25 else min(1.0, 0.50 + 0.50 * ((frac - 0.25) / 0.35))
        xb, yb, mb = _sample_aligned_dual_batch(
            omp_stream, omp_mask, lsp_stream, lsp_mask, lsp_starts, rng, BATCH_SIZE, TRAIN_SEQ_LEN,
            lsp_frac=0.50, omp_max_frac=omp_hi,
        )
        k_t = (cfg.recurrence_k + 1) if (step % 4 == 3) else cfg.recurrence_k
        loss, grads = loss_and_grad(model, xb, yb, mb, k_t)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step += 1
        bytes_seen += BATCH_SIZE * TRAIN_SEQ_LEN
        if step % 200 == 0 or step == 1:
            print(
                f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | obj_bpc={float(loss.item())/LN2:.3f}",
                flush=True,
            )

    train_s = time.monotonic() - t0
    print(f"  Finished {step} steps ({bytes_seen/1e6:.2f} MB) in {train_s:.1f}s. Running full eval...", flush=True)

    # Strictly identical n_windows=24 across FP32, Q8, and Q4!
    bpc_512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)
    bpc_4096 = _eval_bpc(model, val_stream, val_mask, 4096, n_windows=8)
    omp_probes = _eval_omp_probes(model, val_probes, n_eval=24)
    ood16 = _eval_ood_leaf_16(model)
    gym_eval = _eval_omp_gym_tasks(model, gym, eval_tasks)

    backup = apply_fake_quant_for_audit(model, neural_bits=8, engram_bits=8)
    q8_bpc512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
    q8_gym = _eval_omp_gym_tasks(model, gym, eval_tasks)
    q8_ood = _eval_ood_leaf_16(model)
    model.update(tree_unflatten(backup))

    backup = apply_fake_quant_for_audit(model, neural_bits=4, engram_bits=8)
    q4_bpc512 = _eval_bpc(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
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
        "ood_leaf_16_details": ood16["details"],
        "omp_gym_eval_8": gym_eval,
        "quant_int8_all": {
            "total_mib": pb["total_int8_mib"],
            "L512_bpc": q8_bpc512,
            "L512_delta": round(q8_bpc512 - bpc_512["overall_bpc"], 4),
            "gym_solved": q8_gym["solved"],
            "gym_mean_reward": q8_gym["mean_reward"],
            "ood16_pass": q8_ood["pass_full"],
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
        f"Q8: gym={q8_gym['solved']}/8 ood={q8_ood['pass_full']}/16 (Δ={q8_bpc512-bpc_512['overall_bpc']:+.4f}) | "
        f"Q4+8: gym={q4_gym['solved']}/8 ood={q4_ood['pass_full']}/16 (Δ={q4_bpc512-bpc_512['overall_bpc']:+.4f})",
        flush=True,
    )
    return model, res


def main() -> None:
    t_all = time.monotonic()
    print("=== Stage 14-v2: Open-Vocabulary Induction Proof + Live `omp-gym` RLVR ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, _ = load_omp_byte_corpus(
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
    lsp_stream, lsp_mask, lsp_stats = generate_lsp_grounded_byte_corpus(n_episodes=14000, seed=2026)
    lsp_starts = _find_episode_starts(lsp_stream)
    train_tasks, eval_tasks = build_omp_gym_task_bank()
    print(
        f"Data: omp={omp_stats['total_bytes']/1e6:.1f}MB + open-vocab LSP={lsp_stats['total_bytes']/1e6:.2f}MB "
        f"({lsp_stats['n_episodes']} unique eps, {len(lsp_starts)} aligned starts, 0% eval overlap)",
        flush=True,
    )

    rungs = [
        (
            LeafCoreV2Config(
                name="leaf_v2_tiny_4p6m_ind",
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
            300.0,
            2.0e-3,
        ),
        (
            LeafCoreV2Config(
                name="leaf_v2_small_10p5m_ind",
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
            420.0,
            1.6e-3,
        ),
    ]

    results: dict = {"stage": "14-v2", "lsp_stats": lsp_stats, "rungs": {}}
    best_model: LeafCoreV2 | None = None
    best_name = ""
    best_score = -1.0

    with OmpGymClient(enable_lsp=False) as gym:
        for cfg, budget_s, lr in rungs:
            model, r = _train_induction_rung(
                cfg,
                omp_stream,
                omp_mask,
                lsp_stream,
                lsp_mask,
                lsp_starts,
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

        ckpt_info = save_leaf_v2_checkpoint(best_model, CKPT_DIR, quantize_int8=True)
        reloaded = load_leaf_v2_checkpoint(CKPT_DIR)
        reload_gym = _eval_omp_gym_tasks(reloaded, gym, eval_tasks)
        reload_ood = _eval_ood_leaf_16(reloaded)

    results["champion_before_rlvr"] = best_name
    results["phase2_omp_gym_rlvr"] = {
        "rlvr_log": rlvr_log,
        "before": {
            "omp_gym_solved": pre_gym["solved"],
            "omp_gym_edits_solved": pre_gym["edits_solved"],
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
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 14-v2 OPEN-VOCAB INDUCTION RESULTS ================", flush=True)
    for k, r in results["rungs"].items():
        pb = r["params"]
        print(
            f"  {k:24s} | {pb['neural_params']/1e6:4.2f}M (Q4+8={pb['total_int4_engram8_mib']:5.2f}MiB / Q8={pb['total_int8_mib']:5.2f}MiB) | "
            f"L512={r['omp_val_L512']['overall_bpc']:.3f}->8x={r['omp_val_L4096']['overall_bpc']:.3f} | "
            f"OOD-16={r['ood_leaf_16']['pass_full']:2d}/16 (ground={r['ood_leaf_16']['grounded']:2d}/16) | "
            f"LIVE omp-gym={r['omp_gym_eval_8']['solved']}/8 (edits={r['omp_gym_eval_8']['edits_solved']}/6, R={r['omp_gym_eval_8']['mean_reward']:.3f}) | "
            f"Q8 Δ={r['quant_int8_all']['L512_delta']:+.4f} gym={r['quant_int8_all']['gym_solved']}/8 | "
            f"Q4+8 Δ={r['quant_int4_engram8']['L512_delta']:+.4f} gym={r['quant_int4_engram8']['gym_solved']}/8 ood={r['quant_int4_engram8']['ood16_pass']}/16",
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
    print("\n--- Post-RLVR Live `omp-gym` Unseen Eval Details ---", flush=True)
    for row in p2["after"]["omp_gym_details"]:
        print(f"  {row['task_id']:20s} ({row['language']:6s}) | R={row['reward']:.2f} solved={row['solved']} | {row['pred'][:130]}", flush=True)


if __name__ == "__main__":
    main()
