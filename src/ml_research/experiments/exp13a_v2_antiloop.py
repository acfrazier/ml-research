r"""Stage 13A-v2: Surgical Diagnosis Verification (Anti-Echo `min_lag=16` Copy Radar + Stronger FP Contraction).

Tests our two exact root-cause fixes diagnosed from Stage 13A Round 1:
  1. `copy_min_lag=16` prevents greedy self-echo loops (`stage\|stage\|`) while preserving
     verbatim prompt/filepath/symbol copying from earlier turns (`d in [16..256]`)!
  2. Stronger fixed-point contraction (`fp_weight=0.25`) + random depth sampling (`K in {4, 5}`)
     locks the SU(2) LLG loop onto a tighter contracting attractor (`K=4 -> 8` depth stability!).
Merges directly into `results/exp13a_su2_llg_leaf_proof.json` and runs Stage 13B SVD audit!
"""

from __future__ import annotations

import json
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ml_research.experiments.exp13a_su2_llg_leaf_proof import (
    BATCH_SIZE,
    LN2,
    OUT_PATH,
    STAGE12A_PATH,
    TRAIN_SEQ_LEN,
    WALL_BUDGET_S,
    _eval_bpc_at_len,
    _eval_depth_and_physics_audit,
    _eval_tool_probes,
    _run_stage13b_svd_s0comp_audit,
    _sample_batch,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
)
from ml_research.leaf_agent.su2_llg_brain import SU2LeafConfig, SU2LLGLeafBrain


def main() -> None:
    print("=== Stage 13A-v2: Anti-Echo Copy Radar (min_lag=16) + Stronger Contraction (fp=0.25) ===", flush=True)
    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, _ = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    train_stream, train_mask, _, _ = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS,
        exclude_keys=val_keys,
        max_total_bytes=64_000_000,
        max_probes=0,
        strip_refusal_slop=True,
        sort_by_difficulty=True,
    )

    mx.random.seed(42)
    rng = np.random.default_rng(42)
    cfg = SU2LeafConfig(
        name="su2_llg_3tier_v2_antiloop",
        n_spinors=128,
        d_mix=512,
        glial_heads=8,
        glial_dk=16,
        glial_dv=24,
        short_window=32,
        chunk_size=32,
        recurrence_k=4,
        use_engram=True,
        engram_ns=(2, 3, 4, 6),
        engram_buckets=32768,
        engram_dim=32,
        use_copy_radar=True,
        copy_window=256,
        copy_min_lag=16,
    )
    model = SU2LLGLeafBrain(cfg)
    pinfo = model.param_breakdown()
    lr = 2.2e-3
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: SU2LLGLeafBrain, xb: mx.array, yb: mx.array, mb: mx.array, k_ticks: int) -> mx.array:
        logits, diag = m.forward_with_diagnostics(xb, recurrence_k=k_ticks, collect_ticks=False)
        w = 1.0 + 0.5 * mb
        ce_k = nn.losses.cross_entropy(logits, yb, reduction="none")
        ce_prev = nn.losses.cross_entropy(diag["prev_logits"], yb, reduction="none")
        main_loss = mx.sum(ce_k * w) / mx.sum(w)
        prev_loss = mx.sum(ce_prev * w) / mx.sum(w)
        return main_loss + 0.20 * prev_loss + 0.25 * diag["fp_loss"]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    t_start = time.monotonic()
    step = 0
    bytes_seen = 0
    history = []

    while True:
        elapsed = time.monotonic() - t_start
        if elapsed >= WALL_BUDGET_S:
            break
        frac = min(1.0, elapsed / WALL_BUDGET_S)
        if frac < 0.05:
            cur_lr = lr * (frac / 0.05 + 0.05)
        else:
            p = (frac - 0.05) / 0.95
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
        optimizer.learning_rate = cur_lr
        # Gentle Basic->Hard curriculum (first 25% easy -> ramp to full by 60%)
        max_frac = 0.50 if frac < 0.25 else min(1.0, 0.50 + 0.50 * ((frac - 0.25) / 0.35))
        xb, yb, mb = _sample_batch(train_stream, train_mask, rng, BATCH_SIZE, TRAIN_SEQ_LEN, max_start_frac=max_frac)
        # Randomly train K=4 (75%) or K=5 (25%) for rock-solid K-extrapolation!
        k_t = 5 if (step % 4 == 3) else 4
        loss, grads = loss_and_grad(model, xb, yb, mb, k_t)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step += 1
        bytes_seen += BATCH_SIZE * TRAIN_SEQ_LEN
        if step % 150 == 0 or step == 1:
            bpc_tr = float(loss.item()) / LN2
            print(f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | train_obj_bpc={bpc_tr:.3f}", flush=True)
            history.append({"step": step, "t_s": round(elapsed, 1), "train_obj_bpc": round(bpc_tr, 4)})

    train_s = time.monotonic() - t_start
    val_lengths = {}
    for L in (512, 1024, 2048, 4096):
        n_w = 24 if L <= 1024 else (12 if L == 2048 else 8)
        val_lengths[f"L{L}"] = _eval_bpc_at_len(model, val_stream, val_mask, L, n_windows=n_w)
    physics = _eval_depth_and_physics_audit(model, val_stream, val_mask)
    tool_eval = _eval_tool_probes(model, val_probes, n_eval=24)
    spec_v2 = _run_stage13b_svd_s0comp_audit(model, val_stream, val_mask)

    arm_res = {
        "name": cfg.name,
        "params": pinfo,
        "curriculum": True,
        "use_copy_radar": True,
        "copy_min_lag": 16,
        "fp_weight": 0.25,
        "train_steps": step,
        "train_wall_s": round(train_s, 1),
        "train_bytes_seen": bytes_seen,
        "bytes_per_sec": round(bytes_seen / max(train_s, 1e-3), 1),
        "val_lengths": val_lengths,
        "drift_1x_to_8x_bpc": round(val_lengths["L4096"]["overall_bpc"] - val_lengths["L512"]["overall_bpc"], 4),
        "physics_audit": physics,
        "live_tool_probes": tool_eval,
        "history": history,
    }

    prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    prev["arms"][cfg.name] = arm_res
    prev["stage13b_v2_spectroscopy"] = spec_v2
    OUT_PATH.write_text(json.dumps(prev, indent=2) + "\n", encoding="utf-8")

    print("\n================ COMPLETE STAGE 13A vs STAGE 12A (220s/arm, M4 Max) ================", flush=True)
    if STAGE12A_PATH.exists():
        s12 = json.loads(STAGE12A_PATH.read_text(encoding="utf-8"))
        for k in ("vanilla_6L_1.6m", "vanilla_6L_engram8m", "looped_2x3_engram8m_v2", "looped_1x6_engram8m_v2"):
            if k in s12.get("arms", {}):
                r = s12["arms"][k]
                l5, l40, tp = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"]
                jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
                print(
                    f"  [12A] {k:25s} | {r['params']['neural_params']/1e6:.2f}M+{r['params']['engram_fp16_mb']:.0f}MiB | "
                    f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} (asst={l40['asst_bpc']:.3f}) | "
                    f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
                    flush=True,
                )
    for k, r in prev["arms"].items():
        l5, l40, tp, ph = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"], r["physics_audit"]
        jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
        print(
            f"  [13A] {k:25s} | {r['params']['neural_params']/1e6:.2f}M+{r['params']['engram_fp16_mb']:.0f}MiB | "
            f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} (asst={l40['asst_bpc']:.3f}) | "
            f"K4->8={ph['k4_to_k8_bpc_delta']:+.4f} lyap={ph['lyapunov_lambda_L']:+.3f} ({ph['kick_recovery_pct']:.0f}%) "
            f"W8={ph['w8_bpc_delta']:+.4f} tau={ph['tension_error_spearman']:+.3f} | "
            f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
            flush=True,
        )
    print("\n--- Stage 13B S0Comp Low-Rank Truncation (v2) ---", flush=True)
    for k, tr in spec_v2["s0comp_truncation"].items():
        print(
            f"  {k}: {tr['core_compression_ratio']}x core | "
            f"L512={tr['L512_bpc']:.4f} ({tr['L512_delta']:+.4f}) | L4096={tr['L4096_bpc']:.4f} ({tr['L4096_delta']:+.4f})",
            flush=True,
        )
    print("\n--- v2 Sample Live Generations ---", flush=True)
    for s in tool_eval["samples"]:
        print(f"  json={s['json_valid']} match={s['tool_match']} | PRED: {s['pred'][:140]}", flush=True)


if __name__ == "__main__":
    main()
