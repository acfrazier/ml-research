r"""Stage 13C: Grand Synthesis — Norm-Free Hybrid W=64 Spherical Window Attention +
SU(2) Bounded LLG + Causal Ewald + Dyadic WY Householder Glial + Anti-Echo Copy Radar + 8 MiB Engram.

Directly tests the exact hypothesis uncovered by Stage 13A's ablation:
  - Stage 12A's Euclidean ALiBi looped core had sharp local JSON/bracket accuracy (75% JSON)
    but needed RMSNorm/QK-Norm/softcaps and degraded at 8x (1.732 BPC).
  - Stage 13A's pure-integral SU(2)+LLG+Glial+Copy core hit 1.527 BPC at 8x with ZERO Norm,
    ZERO RoPE, lossless W8 (-0.0001), S_act=1.732, and contracting lambda_L=-0.099, but
    `nocopy` lagged (2.201 BPC, 0% JSON) because smooth integrals miss exact local bracket nesting.

Stage 13C fuses BOTH into ONE Norm-Free, RoPE-Free 1.57M (1.50 MiB INT8) + 8.00 MiB Engram model:
  1. `hybrid_su2_w64_nocopy` — W=64 spherical local attention + SU(2)/LLG + Ewald + Glial (NO Copy Radar)
  2. `hybrid_su2_w64_full`   — + Anti-Echo (min_lag=16) Episodic Copy Radar + Basic->Hard Curriculum
Plus:
  - Balanced fixed-point weight (`fp_weight=0.10`, random `K in {4, 5}`) targeting BOTH tight
    K=4->8 contraction AND live spinor-tension uncertainty sensing!
  - Tension-Gated Speculative Escalation Audit (50% / 70% / 85% local bytes vs escalated tail)
  - Zero-SGD SVD `S0Comp` low-rank compression audit!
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

from ml_research.experiments.exp13a_su2_llg_leaf_proof import (
    BATCH_SIZE,
    LN2,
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

OUT_PATH = Path("results/exp13c_hybrid_su2_leaf.json")
STAGE13A_PATH = Path("results/exp13a_su2_llg_leaf_proof.json")


def _eval_tension_escalation_curve(
    model: SU2LLGLeafBrain,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
) -> dict:
    """Audit how cleanly spinor tension `tau` and predictive entropy separate easy vs hard bytes."""
    seq_len = 512
    max_start = len(val_stream) - seq_len - 1
    starts = np.linspace(0, max_start, num=16, dtype=np.int64)
    all_ce, all_acc, all_tau, all_ent = [], [], [], []
    for i in range(0, len(starts), 4):
        sub = starts[i : i + 4]
        x = mx.array(np.stack([val_stream[s : s + seq_len] for s in sub], axis=0).astype(np.int32))
        y = mx.array(np.stack([val_stream[s + 1 : s + seq_len + 1] for s in sub], axis=0).astype(np.int32))
        logits, diag = model.forward_with_diagnostics(x, recurrence_k=4, collect_ticks=False)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        probs = mx.softmax(logits, axis=-1)
        ent = -mx.sum(probs * mx.log(mx.maximum(probs, 1e-9)), axis=-1) / LN2
        pred = mx.argmax(logits, axis=-1)
        acc = (pred == y).astype(mx.float32)
        mx.eval(ce, ent, acc, diag["tension_per_tok"])
        all_ce.append(np.asarray(ce, dtype=np.float64).ravel() / LN2)
        all_acc.append(np.asarray(acc, dtype=np.float64).ravel())
        all_tau.append(np.asarray(diag["tension_per_tok"], dtype=np.float64).ravel())
        all_ent.append(np.asarray(ent, dtype=np.float64).ravel())

    ce_v = np.concatenate(all_ce)
    acc_v = np.concatenate(all_acc)
    tau_v = np.concatenate(all_tau)
    ent_v = np.concatenate(all_ent)

    def _spearman(a: np.ndarray, b: np.ndarray) -> float:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra -= ra.mean()
        rb -= rb.mean()
        return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))

    # Note: lower entropy = more confident. For spinor tension, check sign automatically so router uses best direction!
    tau_rho = _spearman(tau_v, ce_v)
    ent_rho = _spearman(ent_v, ce_v)
    # Score where HIGHER means "escalate to big model"
    tau_hard = tau_v if tau_rho >= 0 else -tau_v

    curve = {}
    for local_frac in (0.50, 0.70, 0.85):
        n_loc = int(len(ce_v) * local_frac)
        ord_ent = np.argsort(ent_v)
        ord_tau = np.argsort(tau_hard)
        curve[f"local_{int(local_frac*100)}pct"] = {
            "by_entropy_local_bpc": round(float(ce_v[ord_ent[:n_loc]].mean()), 4),
            "by_entropy_local_acc": round(float(acc_v[ord_ent[:n_loc]].mean()), 4),
            "by_entropy_escalated_bpc": round(float(ce_v[ord_ent[n_loc:]].mean()), 4),
            "by_tension_local_bpc": round(float(ce_v[ord_tau[:n_loc]].mean()), 4),
            "by_tension_local_acc": round(float(acc_v[ord_tau[:n_loc]].mean()), 4),
            "by_tension_escalated_bpc": round(float(ce_v[ord_tau[n_loc:]].mean()), 4),
        }
    return {
        "overall_bpc": round(float(ce_v.mean()), 4),
        "overall_byte_acc": round(float(acc_v.mean()), 4),
        "tension_error_spearman": round(tau_rho, 4),
        "entropy_error_spearman": round(ent_rho, 4),
        "routing_curve": curve,
    }


def _train_hybrid_arm(
    cfg: SU2LeafConfig,
    train_stream: np.ndarray,
    train_mask: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    val_probes: list[tuple[bytes, bytes]],
    *,
    curriculum: bool,
    fp_weight: float = 0.10,
    lr: float = 2.2e-3,
    seed: int = 42,
) -> tuple[SU2LLGLeafBrain, dict]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SU2LLGLeafBrain(cfg)
    pinfo = model.param_breakdown()
    print(
        f"\n--- Training [{cfg.name}] | neural={pinfo['neural_params']:,} ({pinfo['neural_int8_mb']} MiB INT8) "
        f"+ engram={pinfo['engram_fp16_mb']} MiB | W_attn={cfg.local_attn_window} | copy={cfg.use_copy_radar} "
        f"(min_lag={cfg.copy_min_lag}) | fp={fp_weight} | curr={curriculum} ---",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(m: SU2LLGLeafBrain, xb: mx.array, yb: mx.array, mb: mx.array, k_ticks: int) -> mx.array:
        logits, diag = m.forward_with_diagnostics(xb, recurrence_k=k_ticks, collect_ticks=False)
        w = 1.0 + 0.5 * mb
        ce_k = nn.losses.cross_entropy(logits, yb, reduction="none")
        ce_prev = nn.losses.cross_entropy(diag["prev_logits"], yb, reduction="none")
        return (mx.sum(ce_k * w) / mx.sum(w)) + 0.15 * (mx.sum(ce_prev * w) / mx.sum(w)) + fp_weight * diag["fp_loss"]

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

        max_frac = 1.0
        if curriculum:
            max_frac = 0.50 if frac < 0.25 else min(1.0, 0.50 + 0.50 * ((frac - 0.25) / 0.35))

        xb, yb, mb = _sample_batch(train_stream, train_mask, rng, BATCH_SIZE, TRAIN_SEQ_LEN, max_start_frac=max_frac)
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
    print(f"  Finished {step} steps ({bytes_seen/1e6:.2f} MB) in {train_s:.1f}s. Evaluating...", flush=True)

    val_lengths = {}
    for L in (512, 1024, 2048, 4096):
        n_w = 24 if L <= 1024 else (12 if L == 2048 else 8)
        val_lengths[f"L{L}"] = _eval_bpc_at_len(model, val_stream, val_mask, L, n_windows=n_w)

    physics = _eval_depth_and_physics_audit(model, val_stream, val_mask)
    tool_eval = _eval_tool_probes(model, val_probes, n_eval=24)
    routing = _eval_tension_escalation_curve(model, val_stream, val_mask)

    res = {
        "name": cfg.name,
        "params": pinfo,
        "local_attn_window": cfg.local_attn_window,
        "use_copy_radar": cfg.use_copy_radar,
        "copy_min_lag": cfg.copy_min_lag,
        "fp_weight": fp_weight,
        "curriculum": curriculum,
        "train_steps": step,
        "train_wall_s": round(train_s, 1),
        "train_bytes_seen": bytes_seen,
        "bytes_per_sec": round(bytes_seen / max(train_s, 1e-3), 1),
        "val_lengths": val_lengths,
        "drift_1x_to_8x_bpc": round(val_lengths["L4096"]["overall_bpc"] - val_lengths["L512"]["overall_bpc"], 4),
        "physics_audit": physics,
        "live_tool_probes": tool_eval,
        "escalation_routing": routing,
        "history": history,
    }
    print(
        f"  => [{cfg.name}] L512={val_lengths['L512']['overall_bpc']:.3f} (asst={val_lengths['L512']['asst_bpc']:.3f}) "
        f"-> 8x L4096={val_lengths['L4096']['overall_bpc']:.3f} (asst={val_lengths['L4096']['asst_bpc']:.3f}) | "
        f"K4->8={physics['k4_to_k8_bpc_delta']:+.4f} lyap={physics['lyapunov_lambda_L']:+.3f} ({physics['kick_recovery_pct']:.0f}%) | "
        f"S_act={physics['state_S_act']:.2f} W8={physics['w8_bpc_delta']:+.4f} tau={physics['tension_error_spearman']:+.3f} | "
        f"json={tool_eval['json_valid_rate']*100:.1f}% match={tool_eval['tool_match_rate']*100:.1f}% jacc={tool_eval['arg_key_jaccard_mean']:.3f}",
        flush=True,
    )
    return model, res


def main() -> None:
    t0 = time.monotonic()
    print("=== Stage 13C: Norm-Free Hybrid W=64 Spherical Attention + SU(2)/LLG + Glial + Anti-Echo Copy ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, val_stats = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    train_std, mask_std, _, _ = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS, exclude_keys=val_keys, max_total_bytes=64_000_000, max_probes=0
    )
    train_curr, mask_curr, _, _ = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS,
        exclude_keys=val_keys,
        max_total_bytes=64_000_000,
        max_probes=0,
        strip_refusal_slop=True,
        sort_by_difficulty=True,
    )

    arms_spec = [
        (
            SU2LeafConfig(
                name="hybrid_su2_w64_nocopy",
                n_spinors=128,
                d_mix=288,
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
                local_attn_window=64,
                local_attn_heads=8,
                local_attn_dh=24,
            ),
            train_std,
            mask_std,
            False,
        ),
        (
            SU2LeafConfig(
                name="hybrid_su2_w64_full",
                n_spinors=128,
                d_mix=288,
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
                local_attn_window=64,
                local_attn_heads=8,
                local_attn_dh=24,
            ),
            train_curr,
            mask_curr,
            True,
        ),
    ]

    results: dict = {
        "stage": "13C",
        "wall_budget_s_per_arm": WALL_BUDGET_S,
        "arms": {},
    }
    champ_model: SU2LLGLeafBrain | None = None
    champ_name = ""
    best_l4096 = 1e9

    for cfg, tr_s, tr_m, use_curr in arms_spec:
        model, arm_res = _train_hybrid_arm(
            cfg,
            tr_s,
            tr_m,
            val_stream,
            val_mask,
            val_probes,
            curriculum=use_curr,
            fp_weight=0.10,
            lr=2.2e-3,
            seed=42,
        )
        results["arms"][cfg.name] = arm_res
        if arm_res["val_lengths"]["L4096"]["overall_bpc"] < best_l4096:
            best_l4096 = arm_res["val_lengths"]["L4096"]["overall_bpc"]
            champ_model = model
            champ_name = cfg.name

    assert champ_model is not None
    print(f"\n=== Stage 13C SVD Spectroscopy & S0Comp Audit on Champion [{champ_name}] ===", flush=True)
    spec_audit = _run_stage13b_svd_s0comp_audit(champ_model, val_stream, val_mask)
    results["champion"] = champ_name
    results["s0comp_audit"] = spec_audit
    results["total_wall_s"] = round(time.monotonic() - t0, 1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n================ GRAND TABLE: STAGE 12A vs 13A vs 13C (220s/arm, M4 Max) ================", flush=True)
    if STAGE12A_PATH.exists():
        s12 = json.loads(STAGE12A_PATH.read_text(encoding="utf-8"))
        for k in ("vanilla_6L_engram8m", "looped_2x3_engram8m_v2", "looped_1x6_engram8m_v2"):
            if k in s12.get("arms", {}):
                r = s12["arms"][k]
                l5, l40, tp = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"]
                jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
                print(
                    f"  [12A] {k:25s} | {r['params']['neural_params']/1e6:.2f}M+8M | "
                    f"L512={l5['overall_bpc']:.3f} ({l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} ({l40['asst_bpc']:.3f}) | "
                    f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
                    flush=True,
                )
    if STAGE13A_PATH.exists():
        s13 = json.loads(STAGE13A_PATH.read_text(encoding="utf-8"))
        for k in ("su2_llg_3tier_nocopy", "su2_llg_3tier_v2_antiloop"):
            if k in s13.get("arms", {}):
                r = s13["arms"][k]
                l5, l40, tp, ph = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"], r["physics_audit"]
                jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
                print(
                    f"  [13A] {k:25s} | {r['params']['neural_params']/1e6:.2f}M+8M | "
                    f"L512={l5['overall_bpc']:.3f} ({l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} ({l40['asst_bpc']:.3f}) | "
                    f"K4->8={ph['k4_to_k8_bpc_delta']:+.3f} W8={ph['w8_bpc_delta']:+.4f} | "
                    f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
                    flush=True,
                )
    for k, r in results["arms"].items():
        l5, l40, tp, ph = r["val_lengths"]["L512"], r["val_lengths"]["L4096"], r["live_tool_probes"], r["physics_audit"]
        jacc = tp.get("arg_key_jaccard_mean", tp.get("arg_key_jaccard", 0.0))
        print(
            f"  [13C] {k:25s} | {r['params']['neural_params']/1e6:.2f}M+8M | "
            f"L512={l5['overall_bpc']:.3f} ({l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} ({l40['asst_bpc']:.3f}) | "
            f"K4->8={ph['k4_to_k8_bpc_delta']:+.3f} lyap={ph['lyapunov_lambda_L']:+.3f} W8={ph['w8_bpc_delta']:+.4f} | "
            f"json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}% jacc={jacc:.3f}",
            flush=True,
        )
    print(f"\n--- Champion [{champ_name}] Escalation Routing Curve ---", flush=True)
    er = results["arms"][champ_name]["escalation_routing"]
    print(
        f"  overall={er['overall_bpc']:.4f} BPC ({er['overall_byte_acc']*100:.1f}% byte acc) | "
        f"ent_rho={er['entropy_error_spearman']:+.3f} | tau_rho={er['tension_error_spearman']:+.3f}",
        flush=True,
    )
    for lk, rv in er["routing_curve"].items():
        print(
            f"  {lk}: by_ent local={rv['by_entropy_local_bpc']:.3f} BPC ({rv['by_entropy_local_acc']*100:.1f}% acc) vs esc={rv['by_entropy_escalated_bpc']:.3f} | "
            f"by_tau local={rv['by_tension_local_bpc']:.3f} BPC ({rv['by_tension_local_acc']*100:.1f}% acc) vs esc={rv['by_tension_escalated_bpc']:.3f}",
            flush=True,
        )
    print("\n--- Stage 13C S0Comp Low-Rank Truncation ---", flush=True)
    for k, tr in spec_audit["s0comp_truncation"].items():
        print(
            f"  {k}: {tr['core_compression_ratio']}x core | "
            f"L512={tr['L512_bpc']:.4f} ({tr['L512_delta']:+.4f}) | L4096={tr['L4096_bpc']:.4f} ({tr['L4096_delta']:+.4f})",
            flush=True,
        )
    print("\n--- Champion Sample Live Tool Calls ---", flush=True)
    for s in results["arms"][champ_name]["live_tool_probes"]["samples"]:
        print(f"  json={s['json_valid']} match={s['tool_match']} | PRED: {s['pred'][:150]}", flush=True)


if __name__ == "__main__":
    main()
