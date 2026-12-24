"""Stage 13A + 13B: Norm-Free 3-Tier SU(2) Bounded LLG + Causal Ewald Integral +
Sparse Unit-Ball Householder Glial + Episodic Copy Radar + 8 MiB Engram (220s/arm, M4 Max).

Apples-to-apples benchmark against Stage 12A (`results/exp12a_from_scratch_leaf_proof.json`)
on our exact zero-leak multi-turn `omp` coding trajectory byte stream (~1.53M neural + 8.00 MiB FP16):
  1. `su2_llg_3tier_nocopy` — Pure Norm-Free/RoPE-Free SU(2)+LLG+Ewald+Glial+8MiB Engram
  2. `su2_llg_3tier_full`   — + Tier 3b Pure-MLX Episodic Copy Radar (`g_copy`)
  3. `su2_llg_3tier_curr`   — + Refusal-Slop Stripping + Basic->Hard Curriculum (Exp 1 Variant A)

Full diagnostic suite per arm:
  - Length extrapolation L=512, 1024, 2048, 4096 (8x) overall + assistant BPC
  - Depth extrapolation K=4 -> K=6 -> K=8 anytime BPC & rho_term
  - Geodesic kick recovery & empirical Lyapunov exponent lambda_L
  - Activation outlier ratio S_act & lossless per-tensor W8 quantization delta
  - Final-tick spinor tension Spearman correlation with next-byte error
  - Live held-out `omp` tool-call generation (24 unseen probes)
  - Stage 13B: SVD Spectroscopy & low-rank S0Comp truncation audit on the champion!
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
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
    score_generated_tool_call,
)
from ml_research.leaf_agent.su2_llg_brain import (
    SU2LeafConfig,
    SU2LLGLeafBrain,
    svd_spectroscopy_report,
)

OUT_PATH = Path("results/exp13a_su2_llg_leaf_proof.json")
STAGE12A_PATH = Path("results/exp12a_from_scratch_leaf_proof.json")
WALL_BUDGET_S = 220.0
TRAIN_SEQ_LEN = 512
BATCH_SIZE = 16
LN2 = math.log(2.0)


def _sample_batch(
    stream: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    *,
    max_start_frac: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    n = len(stream) - seq_len - 1
    hi = max(seq_len + 2, int(n * max_start_frac))
    hi = min(hi, n)
    starts = rng.integers(0, hi, size=batch_size)
    x = np.stack([stream[s : s + seq_len] for s in starts], axis=0).astype(np.int32)
    y = np.stack([stream[s + 1 : s + seq_len + 1] for s in starts], axis=0).astype(np.int32)
    m = np.stack([mask[s + 1 : s + seq_len + 1] for s in starts], axis=0).astype(np.float32)
    return mx.array(x), mx.array(y), mx.array(m)


def _eval_bpc_at_len(
    model: SU2LLGLeafBrain,
    stream: np.ndarray,
    mask: np.ndarray,
    seq_len: int,
    *,
    n_windows: int = 16,
    recurrence_k: int | None = None,
) -> dict:
    max_start = len(stream) - seq_len - 1
    if max_start <= 0:
        return {"overall_bpc": float("nan"), "asst_bpc": float("nan")}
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
        logits, _ = model.forward_with_diagnostics(x, recurrence_k=recurrence_k, collect_ticks=False)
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
        "n_bytes": tot_tok,
    }


def _eval_depth_and_physics_audit(
    model: SU2LLGLeafBrain,
    stream: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Measure K=4->6->8 depth extrapolation, geodesic kick Lyapunov lambda_L, S_act, tension Spearman, and W8 delta."""
    seq_len = 512
    max_start = len(stream) - seq_len - 1
    starts = np.linspace(0, max_start, num=8, dtype=np.int64)
    x = mx.array(np.stack([stream[s : s + seq_len] for s in starts], axis=0).astype(np.int32))
    y = mx.array(np.stack([stream[s + 1 : s + seq_len + 1] for s in starts], axis=0).astype(np.int32))

    # 1. Depth extrapolation K=8 (gives anytime BPC for EVERY tick k=1..8!)
    l8, d8 = model.forward_with_diagnostics(x, recurrence_k=8, collect_ticks=True)
    mx.eval(l8, d8["s_final"], d8["tension_per_tok"])
    tick_bpcs = []
    for tl in d8["tick_logits"]:
        ce_k = nn.losses.cross_entropy(tl, y, reduction="mean")
        mx.eval(ce_k)
        tick_bpcs.append(round(float(ce_k.item()) / LN2, 4))

    # 2. Geodesic kick recovery & empirical Lyapunov exponent lambda_L (kick at k=3, read at k=7 -> 4 ticks)
    rng = np.random.default_rng(123)
    kick = mx.array(rng.normal(0.0, 0.15, size=d8["s_final"].shape).astype(np.float32))
    _, d8_kick = model.forward_with_diagnostics(x, recurrence_k=8, collect_ticks=False, kick_tick=3, kick_noise=kick)
    _, d3_clean = model.forward_with_diagnostics(x, recurrence_k=3, collect_ticks=False)
    _, d3_kicked = model.forward_with_diagnostics(x, recurrence_k=4, collect_ticks=False, kick_tick=3, kick_noise=kick)
    _, d4_clean = model.forward_with_diagnostics(x, recurrence_k=4, collect_ticks=False)
    mx.eval(d8_kick["s_final"], d3_clean["s_final"], d3_kicked["s_final"], d4_clean["s_final"])

    dist_after_1 = float(mx.sqrt(mx.mean(mx.sum((d3_kicked["s_final"] - d4_clean["s_final"]) ** 2, axis=-1))).item())
    dist_after_5 = float(mx.sqrt(mx.mean(mx.sum((d8_kick["s_final"] - d8["s_final"]) ** 2, axis=-1))).item())
    kick_init = float(mx.sqrt(mx.mean(mx.sum(kick ** 2, axis=-1))).item())
    lyap_l = math.log(max(dist_after_5, 1e-9) / max(dist_after_1, 1e-9)) / 4.0
    kick_recovery_pct = max(0.0, (1.0 - dist_after_5 / max(kick_init, 1e-9)) * 100.0)

    # 3. Activation outlier ratio S_act = max(|act|) / rms(act) on final state & logits
    s_np = np.asarray(d8["s_final"], dtype=np.float32)
    s_act = float(np.max(np.abs(s_np)) / (np.sqrt(np.mean(s_np ** 2)) + 1e-9))
    # Also check logit outlier ratio
    l_np = np.asarray(l8, dtype=np.float32)
    l_act = float(np.max(np.abs(l_np)) / (np.sqrt(np.mean(l_np ** 2)) + 1e-9))

    # 4. Final-tick spinor tension Spearman correlation with next-byte CE error at K=4
    l4, d4 = model.forward_with_diagnostics(x, recurrence_k=4, collect_ticks=True)
    ce4 = nn.losses.cross_entropy(l4, y, reduction="none")
    mx.eval(ce4, d4["tension_per_tok"])
    t_flat = np.asarray(d4["tension_per_tok"], dtype=np.float64).ravel()
    e_flat = np.asarray(ce4, dtype=np.float64).ravel()
    # Spearman rank correlation without scipy dependency
    r_t = np.argsort(np.argsort(t_flat)).astype(np.float64)
    r_e = np.argsort(np.argsort(e_flat)).astype(np.float64)
    r_t -= r_t.mean()
    r_e -= r_e.mean()
    spearman = float((r_t @ r_e) / (np.linalg.norm(r_t) * np.linalg.norm(r_e) + 1e-12))

    # 5. Per-tensor W8 quantization survival audit (quantize all 2D neural weights to INT8 & evaluate!)
    bpc_fp32 = float(mx.mean(ce4).item()) / LN2
    orig_flat = tree_flatten(model.parameters())
    q_flat = []
    for k, arr in orig_flat:
        if "engram.tables" in k or arr.ndim < 2:
            q_flat.append((k, arr))
        else:
            w = np.asarray(arr, dtype=np.float32)
            scale = float(np.max(np.abs(w))) / 127.0 + 1e-12
            wq = np.round(w / scale).clip(-127, 127) * scale
            q_flat.append((k, mx.array(wq, dtype=arr.dtype)))
    model.update(tree_unflatten(q_flat))
    lq, _ = model.forward_with_diagnostics(x, recurrence_k=4, collect_ticks=False)
    ceq = nn.losses.cross_entropy(lq, y, reduction="mean")
    mx.eval(ceq)
    bpc_w8 = float(ceq.item()) / LN2
    model.update(tree_unflatten(orig_flat))  # Restore exact FP32 weights!

    return {
        "k4_rho_term": d4["rho_term"],
        "k4_g_copy_mean": d4.get("g_copy_mean", 0.0),
        "k8_tick_bpcs": tick_bpcs,
        "k4_to_k8_bpc_delta": round(tick_bpcs[7] - tick_bpcs[3], 4),
        "k8_tick_rms_deltas": d8["tick_rms_deltas"],
        "lyapunov_lambda_L": round(lyap_l, 4),
        "kick_recovery_pct": round(kick_recovery_pct, 1),
        "state_S_act": round(s_act, 3),
        "logit_S_act": round(l_act, 3),
        "tension_error_spearman": round(spearman, 4),
        "w8_bpc_delta": round(bpc_w8 - bpc_fp32, 5),
    }


def _generate_bytes_greedy(
    model: SU2LLGLeafBrain,
    prompt_bytes: bytes,
    *,
    max_new_bytes: int = 160,
    max_ctx: int = 768,
    stop_seq: bytes | None = b"</call>",
) -> bytes:
    buf = bytearray(prompt_bytes)
    start_len = len(buf)
    for _ in range(max_new_bytes):
        ctx = bytes(buf[-max_ctx:])
        x = mx.array([list(ctx)], dtype=mx.int32)
        logits = model(x)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        buf.append(nxt)
        if stop_seq and buf[start_len:].endswith(stop_seq):
            break
    return bytes(buf[start_len:])


def _eval_tool_probes(model: SU2LLGLeafBrain, probes: list[tuple[bytes, bytes]], n_eval: int = 24) -> dict:
    sub = probes[:n_eval]
    scores = []
    samples = []
    for i, (prompt_b, target_b) in enumerate(sub):
        gen = _generate_bytes_greedy(model, prompt_b, max_new_bytes=160, max_ctx=768)
        sc = score_generated_tool_call(gen, target_b)
        scores.append(sc)
        if i < 4:
            samples.append({
                "target": target_b.decode("utf-8", errors="ignore")[:180],
                "pred": gen.decode("utf-8", errors="ignore")[:180],
                "json_valid": sc["json_valid"],
                "tool_match": sc["tool_match"],
            })
    n = max(1, len(scores))
    return {
        "n_probes": len(scores),
        "tag_valid_rate": round(sum(s["tag_valid"] for s in scores) / n, 4),
        "known_tool_rate": round(sum(s["known_tool"] for s in scores) / n, 4),
        "json_valid_rate": round(sum(s["json_valid"] for s in scores) / n, 4),
        "tool_match_rate": round(sum(s["tool_match"] for s in scores) / n, 4),
        "arg_key_jaccard_mean": round(float(np.mean([s["arg_key_jaccard"] for s in scores])), 4),
        "samples": samples,
    }


def _train_arm(
    cfg: SU2LeafConfig,
    train_stream: np.ndarray,
    train_mask: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    val_probes: list[tuple[bytes, bytes]],
    *,
    wall_budget_s: float = WALL_BUDGET_S,
    lr: float = 2.0e-3,
    curriculum: bool = False,
    seed: int = 42,
) -> tuple[SU2LLGLeafBrain, dict]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SU2LLGLeafBrain(cfg)
    pinfo = model.param_breakdown()
    print(
        f"\n--- Training [{cfg.name}] | neural={pinfo['neural_params']:,} ({pinfo['neural_int8_mb']} MiB INT8) "
        f"+ engram={pinfo['engram_fp16_mb']} MiB FP16 | copy={cfg.use_copy_radar} | curr={curriculum} | budget={wall_budget_s:.0f}s ---",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: SU2LLGLeafBrain, xb: mx.array, yb: mx.array, mb: mx.array) -> mx.array:
        logits, diag = m.forward_with_diagnostics(xb, collect_ticks=False)
        # Weight assistant/tool turns 1.5x (exact Stage 12A parity!)
        w = 1.0 + 0.5 * mb
        ce_k = nn.losses.cross_entropy(logits, yb, reduction="none")
        ce_prev = nn.losses.cross_entropy(diag["prev_logits"], yb, reduction="none")
        main_loss = mx.sum(ce_k * w) / mx.sum(w)
        prev_loss = mx.sum(ce_prev * w) / mx.sum(w)
        # Fixed-point contraction penalty forces true contracting attractor!
        return main_loss + 0.12 * prev_loss + 0.05 * diag["fp_loss"]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    t_start = time.monotonic()
    step = 0
    bytes_seen = 0
    history: list[dict] = []

    while True:
        elapsed = time.monotonic() - t_start
        if elapsed >= wall_budget_s:
            break
        frac = min(1.0, elapsed / wall_budget_s)
        # Warmup 5% -> cosine decay to 0.1*lr
        if frac < 0.05:
            cur_lr = lr * (frac / 0.05 + 0.05)
        else:
            p = (frac - 0.05) / 0.95
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))
        optimizer.learning_rate = cur_lr

        # Experiment 1 Variant A curriculum: Basic-only first 40% -> ramp to full difficulty!
        if curriculum:
            max_frac = 0.45 if frac < 0.35 else min(1.0, 0.45 + 0.55 * ((frac - 0.35) / 0.40))
        else:
            max_frac = 1.0

        xb, yb, mb = _sample_batch(
            train_stream, train_mask, rng, BATCH_SIZE, TRAIN_SEQ_LEN, max_start_frac=max_frac
        )
        loss, grads = loss_and_grad(model, xb, yb, mb)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)

        step += 1
        bytes_seen += BATCH_SIZE * TRAIN_SEQ_LEN
        if step % 150 == 0 or step == 1:
            bpc_tr = float(loss.item()) / LN2
            print(
                f"  step={step:4d} | t={elapsed:5.1f}s | MB={bytes_seen/1e6:5.2f} | "
                f"train_obj_bpc={bpc_tr:.3f} | lr={cur_lr:.2e} | curr_hi={max_frac:.2f}",
                flush=True,
            )
            history.append({"step": step, "t_s": round(elapsed, 1), "train_obj_bpc": round(bpc_tr, 4)})

    train_s = time.monotonic() - t_start
    print(f"  Finished {step} steps ({bytes_seen/1e6:.2f} MB) in {train_s:.1f}s. Evaluating 1x..8x + physics + tools...", flush=True)

    val_lengths = {}
    for L in (512, 1024, 2048, 4096):
        n_w = 24 if L <= 1024 else (12 if L == 2048 else 8)
        val_lengths[f"L{L}"] = _eval_bpc_at_len(model, val_stream, val_mask, L, n_windows=n_w)

    physics = _eval_depth_and_physics_audit(model, val_stream, val_mask)
    tool_eval = _eval_tool_probes(model, val_probes, n_eval=24)

    res = {
        "name": cfg.name,
        "params": pinfo,
        "curriculum": curriculum,
        "use_copy_radar": cfg.use_copy_radar,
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
    print(
        f"  => [{cfg.name}] L512={val_lengths['L512']['overall_bpc']:.3f} (asst={val_lengths['L512']['asst_bpc']:.3f}) "
        f"-> 8x L4096={val_lengths['L4096']['overall_bpc']:.3f} (asst={val_lengths['L4096']['asst_bpc']:.3f}) | "
        f"K4->8={physics['k4_to_k8_bpc_delta']:+.4f} | lyap={physics['lyapunov_lambda_L']:+.3f} ({physics['kick_recovery_pct']:.0f}% rec) | "
        f"S_act={physics['state_S_act']:.2f} | W8={physics['w8_bpc_delta']:+.4f} | tau_rho={physics['tension_error_spearman']:+.3f} | "
        f"json={tool_eval['json_valid_rate']*100:.1f}% match={tool_eval['tool_match_rate']*100:.1f}% jacc={tool_eval['arg_key_jaccard_mean']:.3f}",
        flush=True,
    )
    return model, res


def _run_stage13b_svd_s0comp_audit(
    model: SU2LLGLeafBrain,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
) -> dict:
    """Stage 13B: SVD Spectroscopy + Low-Rank S0Comp Compression Audit on the Champion."""
    spec = svd_spectroscopy_report(model)
    orig_flat = tree_flatten(model.parameters())
    base_l512 = _eval_bpc_at_len(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
    base_l4096 = _eval_bpc_at_len(model, val_stream, val_mask, 4096, n_windows=8)["overall_bpc"]

    trunc_results = {}
    for energy_thr in (0.90, 0.95, 0.98):
        new_flat = []
        orig_2d_params = 0
        factored_2d_params = 0
        for k, arr in orig_flat:
            if "engram.tables" in k or arr.ndim != 2 or min(arr.shape) < 16 or "lm_head" in k or "embed" in k:
                new_flat.append((k, arr))
                continue
            W = np.asarray(arr, dtype=np.float32)
            orig_2d_params += W.size
            U, s, Vt = np.linalg.svd(W, full_matrices=False)
            cum = np.cumsum(s ** 2) / (float(np.sum(s ** 2)) + 1e-12)
            r = int(np.searchsorted(cum, energy_thr) + 1)
            r = max(1, min(r, len(s)))
            W_rec = (U[:, :r] * s[:r]) @ Vt[:r, :]
            factored_2d_params += (W.shape[0] + W.shape[1]) * r
            new_flat.append((k, mx.array(W_rec, dtype=arr.dtype)))
        model.update(tree_unflatten(new_flat))
        l5 = _eval_bpc_at_len(model, val_stream, val_mask, 512, n_windows=24)["overall_bpc"]
        l40 = _eval_bpc_at_len(model, val_stream, val_mask, 4096, n_windows=8)["overall_bpc"]
        trunc_results[f"energy_{int(energy_thr*100)}pct"] = {
            "core_2d_orig_params": orig_2d_params,
            "core_2d_factored_params": factored_2d_params,
            "core_compression_ratio": round(orig_2d_params / max(1, factored_2d_params), 2),
            "L512_bpc": l5,
            "L512_delta": round(l5 - base_l512, 4),
            "L4096_bpc": l40,
            "L4096_delta": round(l40 - base_l4096, 4),
        }
        model.update(tree_unflatten(orig_flat))

    return {
        "base_L512_bpc": base_l512,
        "base_L4096_bpc": base_l4096,
        "layer_spectroscopy": spec,
        "s0comp_truncation": trunc_results,
    }


def main() -> None:
    t0 = time.monotonic()
    print("=== Stage 13A + 13B: Norm-Free 3-Tier SU(2) Bounded LLG + Glial + Copy Radar + SVD Spectroscopy ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, val_stats = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    train_stream_std, train_mask_std, _, std_stats = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS, exclude_keys=val_keys, max_total_bytes=64_000_000, max_probes=0
    )
    train_stream_curr, train_mask_curr, _, curr_stats = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS,
        exclude_keys=val_keys,
        max_total_bytes=64_000_000,
        max_probes=0,
        strip_refusal_slop=True,
        sort_by_difficulty=True,
    )
    print(
        f"Corpus: std={std_stats['rows_kept']} rows ({std_stats['total_bytes']/1e6:.2f} MB) | "
        f"curr={curr_stats['rows_kept']} rows (refusals_stripped={curr_stats['rows_skipped_refusal']}, "
        f"sorted Basic->Hard) | val={val_stats['total_bytes']/1e6:.2f} MB ({val_stats['n_probes']} probes)",
        flush=True,
    )

    arms_cfg = [
        (
            SU2LeafConfig(
                name="su2_llg_3tier_nocopy",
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
                use_copy_radar=False,
            ),
            train_stream_std,
            train_mask_std,
            False,
        ),
        (
            SU2LeafConfig(
                name="su2_llg_3tier_full",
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
            ),
            train_stream_std,
            train_mask_std,
            False,
        ),
        (
            SU2LeafConfig(
                name="su2_llg_3tier_curr",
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
            ),
            train_stream_curr,
            train_mask_curr,
            True,
        ),
    ]

    results: dict = {
        "stage": "13A+13B",
        "wall_budget_s_per_arm": WALL_BUDGET_S,
        "corpus": {"std": std_stats, "curr": curr_stats, "val": val_stats},
        "arms": {},
    }

    best_model: SU2LLGLeafBrain | None = None
    best_l4096 = 1e9
    best_name = ""

    for cfg, tr_s, tr_m, use_curr in arms_cfg:
        model, arm_res = _train_arm(
            cfg,
            tr_s,
            tr_m,
            val_stream,
            val_mask,
            val_probes,
            wall_budget_s=WALL_BUDGET_S,
            lr=2.2e-3,
            curriculum=use_curr,
            seed=42,
        )
        results["arms"][cfg.name] = arm_res
        if arm_res["val_lengths"]["L4096"]["overall_bpc"] < best_l4096:
            best_l4096 = arm_res["val_lengths"]["L4096"]["overall_bpc"]
            best_model = model
            best_name = cfg.name

    assert best_model is not None
    print(f"\n=== Stage 13B: SVD Spectroscopy & S0Comp Truncation Audit on Champion [{best_name}] ===", flush=True)
    spec_audit = _run_stage13b_svd_s0comp_audit(best_model, val_stream, val_mask)
    results["stage13b_champion"] = best_name
    results["stage13b_spectroscopy"] = spec_audit
    results["total_wall_s"] = round(time.monotonic() - t0, 1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Print side-by-side summary vs Stage 12A Euclidean champions!
    print("\n================ STAGE 13A vs STAGE 12A (220s/arm, M4 Max) ================", flush=True)
    if STAGE12A_PATH.exists():
        s12 = json.loads(STAGE12A_PATH.read_text(encoding="utf-8"))
        for k in ("vanilla_6L_1.6m", "vanilla_6L_engram8m", "looped_2x3_engram8m_v2", "looped_1x6_engram8m_v2"):
            if k in s12.get("arms", {}):
                r = s12["arms"][k]
                l5, l40, tp = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"]
                jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
                print(
                    f"  [12A] {k:23s} | {r['params']['neural_params']/1e6:.2f}M+{r['params']['engram_fp16_mb']:.0f}MiB | "
                    f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} (asst={l40['asst_bpc']:.3f}) | "
                    f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
                    flush=True,
                )
    for k, r in results["arms"].items():
        l5, l40, tp, ph = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"], r["physics_audit"]
        print(
            f"  [13A] {k:23s} | {r['params']['neural_params']/1e6:.2f}M+{r['params']['engram_fp16_mb']:.0f}MiB | "
            f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} (asst={l40['asst_bpc']:.3f}) | "
            f"K4->8={ph['k4_to_k8_bpc_delta']:+.4f} lyap={ph['lyapunov_lambda_L']:+.3f} W8={ph['w8_bpc_delta']:+.4f} | "
            f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={tp['arg_key_jaccard_mean']:.3f}",
            flush=True,
        )
    print("\n--- Stage 13B S0Comp Low-Rank Truncation ---", flush=True)
    for k, tr in spec_audit["s0comp_truncation"].items():
        print(
            f"  {k}: {tr['core_compression_ratio']}x core compression | "
            f"L512={tr['L512_bpc']:.4f} ({tr['L512_delta']:+.4f}) | L4096={tr['L4096_bpc']:.4f} ({tr['L4096_delta']:+.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
