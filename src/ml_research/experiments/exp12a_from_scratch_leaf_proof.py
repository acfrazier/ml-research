"""Stage 12A: 220-Second M4 Max From-Scratch Lab Proof — Open-Top Looped Recurrent Core
+ 8 MiB Multi-Scale Hash-Engram Side-Table on Real Multi-Turn `omp` General-Coding Trajectories.

Directly tests @cirnosad's CarbonBrain / Othello unburying hypotheses (Dec 2026) under a
strictly matched ~1.68M neural-parameter budget and a strict 220s wall-clock budget per arm
on Apple M4 Max (MLX Metal), trained & evaluated on real multi-turn general-coding & `omp`
worker trajectories (`v3_worker`, `qwen4-omp-main`, `wolfiesch` SWE, `v2_polish`, `harvested`,
`inkling-run2`) with 0% train/validation session_group leakage:

  Arm 1: vanilla_6L_1.6m        — Standard 6-layer non-looped ALiBi byte Transformer (~1.69M)
  Arm 2: looped_k6_1.6m         — Open-Top Looped Recurrent Core (K=6 ticks, ~1.68M, no Engram)
  Arm 3: looped_k6_engram8m     — OURS: Open-Top Looped Core (K=6, ~1.67M) + 8.00 MiB Hash-Engram
  Arm 4: looped_k8_engram8m     — OURS: Deeper Recurrence (K=8, ~1.67M) + 8.00 MiB Hash-Engram

Evaluates:
  1. Strictly held-out overall & Assistant/Tool-Call Bits-Per-Byte (BPC)
  2. Zero-shot 8x context-length extrapolation (train L=512 -> eval L=512, 1024, 2048, 4096 bytes!)
  3. Final-tick relaxation torque `rho_term` + per-tick anytime BPC (k = 1..K)
  4. Live held-out ReAct / `omp` tool-call generation (valid `<call>` syntax, valid JSON, valid
     tool names, tool match vs teacher, arg-key Jaccard, and qualitative semantic floor samples).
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

from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
    score_generated_tool_call,
)
from ml_research.leaf_agent.recurrent_engram import (
    LeafModelConfig,
    OpenTopRecurrentEngramLM,
    generate_bytes_greedy,
)

OUT_PATH = Path("results/exp12a_from_scratch_leaf_proof.json")
CKPT_DIR = Path(".cache/stage12a")

WALL_BUDGET_S = 220.0
TRAIN_SEQ_LEN = 512
BATCH_SIZE = 16


def _sample_batch(
    stream: np.ndarray,
    mask: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[mx.array, mx.array, mx.array]:
    max_start = len(stream) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([stream[s : s + seq_len] for s in starts]).astype(np.int32)
    y = np.stack([stream[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int32)
    m = np.stack([mask[s + 1 : s + seq_len + 1] for s in starts]).astype(np.float32)
    return mx.array(x), mx.array(y), mx.array(m)


def _eval_bpc_at_lengths(
    model: OpenTopRecurrentEngramLM,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    lengths: tuple[int, ...] = (512, 1024, 2048, 4096),
) -> dict:
    """Evaluate strictly held-out BPC across 1x -> 8x context lengths + torque + anytime ticks."""
    rng = np.random.default_rng(1234)
    inv_ln2 = 1.0 / math.log(2.0)
    out: dict = {}
    torque_report: dict | None = None

    for L in lengths:
        n_win = 16 if L <= 1024 else (8 if L == 2048 else 4)
        max_start = len(val_stream) - L - 1
        starts = np.linspace(0, max_start, n_win, dtype=np.int64)
        tot_nll = 0.0
        tot_cnt = 0.0
        asst_nll = 0.0
        asst_cnt = 0.0
        tail_nll = 0.0
        tail_cnt = 0.0

        tick_nlls: list[float] | None = None
        rhos: list[float] = []
        rms_lists: list[list[float]] = []

        for w_i, st in enumerate(starts):
            x = mx.array(val_stream[st : st + L][None, :].astype(np.int32))
            y = mx.array(val_stream[st + 1 : st + L + 1][None, :].astype(np.int32))
            m = mx.array(val_mask[st + 1 : st + L + 1][None, :].astype(np.float32))

            do_ticks = (L == 512 and w_i < 6 and model.cfg.recurrence_k > 1)
            logits, diag = model.forward_with_diagnostics(x, collect_ticks=do_ticks)
            per_tok = nn.losses.cross_entropy(logits, y, reduction="none")  # [1, L]
            mx.eval(per_tok)

            tot_nll += float(mx.sum(per_tok).item())
            tot_cnt += float(L)
            # Last 256 bytes measure genuine long-range context benefit!
            tail_nll += float(mx.sum(per_tok[:, -256:]).item())
            tail_cnt += 256.0
            a_sum = float(mx.sum(m).item())
            if a_sum > 0:
                asst_nll += float(mx.sum(per_tok * m).item())
                asst_cnt += a_sum

            if do_ticks and "tick_logits" in diag:
                rhos.append(diag["rho_term"])
                rms_lists.append(diag["tick_rms_deltas"])
                if tick_nlls is None:
                    tick_nlls = [0.0] * len(diag["tick_logits"])
                for k_i, tl in enumerate(diag["tick_logits"]):
                    ce_k = float(nn.losses.cross_entropy(tl, y, reduction="mean").item())
                    tick_nlls[k_i] += ce_k

        out[f"L{L}"] = {
            "overall_bpc": round((tot_nll / tot_cnt) * inv_ln2, 4),
            "tail256_bpc": round((tail_nll / tail_cnt) * inv_ln2, 4),
            "asst_bpc": round((asst_nll / max(asst_cnt, 1.0)) * inv_ln2, 4),
        }
        if tick_nlls is not None and rhos:
            n_t = len(rhos)
            torque_report = {
                "rho_term_mean": round(float(np.mean(rhos)), 4),
                "tick_rms_deltas_mean": [round(float(x), 5) for x in np.mean(np.array(rms_lists), axis=0)],
                "anytime_tick_bpc": [round((v / n_t) * inv_ln2, 4) for v in tick_nlls],
            }

    return {"lengths": out, "recurrence_diag": torque_report}


def _eval_live_tool_probes(
    model: OpenTopRecurrentEngramLM,
    probes: list[tuple[bytes, bytes]],
    *,
    n_eval: int = 24,
) -> dict:
    sub = probes[:n_eval]
    scores = []
    samples = []
    t0 = time.monotonic()
    total_gen_bytes = 0
    for idx, (prompt_b, target_b) in enumerate(sub):
        gen = generate_bytes_greedy(model, prompt_b, max_new_bytes=180, max_ctx=768, stop_seq=b"</call>")
        total_gen_bytes += len(gen)
        sc = score_generated_tool_call(gen, target_b)
        scores.append(sc)
        if idx < 4:
            samples.append({
                "prompt_tail": prompt_b[-160:].decode("utf-8", errors="ignore"),
                "target": target_b.decode("utf-8", errors="ignore"),
                "generated": gen.decode("utf-8", errors="ignore"),
                "score": sc,
            })
    wall = max(time.monotonic() - t0, 1e-6)
    n = max(len(scores), 1)
    return {
        "n_probes": len(scores),
        "tag_valid_rate": round(sum(s["tag_valid"] for s in scores) / n, 4),
        "known_tool_rate": round(sum(s["known_tool"] for s in scores) / n, 4),
        "json_valid_rate": round(sum(s["json_valid"] for s in scores) / n, 4),
        "tool_match_rate": round(sum(s["tool_match"] for s in scores) / n, 4),
        "mean_arg_key_jaccard": round(float(np.mean([s["arg_key_jaccard"] for s in scores])), 4),
        "bytes_per_sec": round(total_gen_bytes / wall, 1),
        "samples": samples,
    }


def _train_arm(
    cfg: LeafModelConfig,
    train_stream: np.ndarray,
    train_mask: np.ndarray,
    val_stream: np.ndarray,
    val_mask: np.ndarray,
    val_probes: list[tuple[bytes, bytes]],
    *,
    wall_budget_s: float = WALL_BUDGET_S,
    lr: float = 3.0e-3,
    seed: int = 42,
) -> dict:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = OpenTopRecurrentEngramLM(cfg)
    mx.eval(model.parameters())
    pinfo = model.param_breakdown()
    print(
        f"\n--- Arm: {cfg.name} | neural={pinfo['neural_params']:,} ({pinfo['neural_int8_mb']} MiB INT8) "
        f"| engram={pinfo['engram_fp16_mb']} MiB FP16 | K={cfg.recurrence_k} ---",
        flush=True,
    )

    opt = optim.AdamW(learning_rate=lr, weight_decay=0.02)

    def loss_fn(m: OpenTopRecurrentEngramLM, x: mx.array, y: mx.array, amask: mx.array) -> mx.array:
        logits = m(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        # Gentle 1.5x focus on assistant/tool-call bytes while training full sequence cleanly!
        w = 1.0 + 0.5 * amask
        return mx.sum(ce * w) / mx.sum(w)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    t0 = time.monotonic()
    step = 0
    last_log_t = t0
    loss_ema = 5.5
    inv_ln2 = 1.0 / math.log(2.0)

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= wall_budget_s:
            break
        # Smooth cosine LR schedule over wall-clock progress
        prog = min(1.0, elapsed / wall_budget_s)
        if step < 30:
            cur_lr = lr * ((step + 1) / 30.0)
        else:
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.learning_rate = cur_lr

        x, y, am = _sample_batch(
            train_stream, train_mask, batch_size=BATCH_SIZE, seq_len=TRAIN_SEQ_LEN, rng=rng
        )
        loss, grads = loss_and_grad(model, x, y, am)
        # Global grad clip 1.0 for clean recurrent stability
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)

        l_val = float(loss.item())
        loss_ema = l_val if step == 0 else (0.95 * loss_ema + 0.05 * l_val)
        step += 1

        now = time.monotonic()
        if now - last_log_t >= 35.0 or step == 1:
            bps = (step * BATCH_SIZE * TRAIN_SEQ_LEN) / max(now - t0, 1e-6)
            print(
                f"  [{cfg.name}] t={now-t0:5.1f}s step={step:4d} ema_bpc={loss_ema*inv_ln2:.4f} "
                f"lr={cur_lr:.2e} ({bps/1e3:.1f} kB/s)",
                flush=True,
            )
            last_log_t = now

    train_wall = round(time.monotonic() - t0, 2)
    bytes_seen = step * BATCH_SIZE * TRAIN_SEQ_LEN

    eval_res = _eval_bpc_at_lengths(model, val_stream, val_mask)
    tool_res = _eval_live_tool_probes(model, val_probes, n_eval=24)

    # Save weights cleanly for downstream inspection / generation
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(CKPT_DIR / f"{cfg.name}.safetensors"))

    l512 = eval_res["lengths"]["L512"]
    l4096 = eval_res["lengths"]["L4096"]
    rdiag = eval_res["recurrence_diag"]
    rho_s = f"rho_term={rdiag['rho_term_mean']:.3f}" if rdiag else "rho_term=N/A"
    print(
        f"  [DONE {cfg.name}] steps={step} ({bytes_seen/1e6:.1f} MB seen in {train_wall:.1f}s) | "
        f"Val BPC L512={l512['overall_bpc']:.4f} (asst={l512['asst_bpc']:.4f}) -> "
        f"8x L4096={l4096['overall_bpc']:.4f} (tail256={l4096['tail256_bpc']:.4f}) | {rho_s} | "
        f"Tool tag={tool_res['tag_valid_rate']*100:.1f}% json={tool_res['json_valid_rate']*100:.1f}% "
        f"match={tool_res['tool_match_rate']*100:.1f}% jacc={tool_res['mean_arg_key_jaccard']:.3f}",
        flush=True,
    )

    return {
        "config": cfg.__dict__,
        "params": pinfo,
        "train_steps": step,
        "train_wall_s": train_wall,
        "train_bytes_seen": bytes_seen,
        "val_lengths": eval_res["lengths"],
        "extrapolation_delta_L512_to_L4096": round(
            l4096["overall_bpc"] - l512["overall_bpc"], 4
        ),
        "tail256_delta_L512_to_L4096": round(
            l4096["tail256_bpc"] - l512["tail256_bpc"], 4
        ),
        "recurrence_diag": rdiag,
        "live_tool_probes": tool_res,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Stage 12A: 220s M4 Max From-Scratch Recurrent + 8 MiB Engram Leaf Proof ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, val_stats = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    train_stream, train_mask, _, train_stats = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS, exclude_keys=val_keys, max_total_bytes=64_000_000, max_probes=0
    )
    print(
        f"Loaded ZERO-LEAK corpus: train={train_stats['total_bytes']/1e6:.2f} MB "
        f"({train_stats['rows_kept']} rows, {train_stats['rows_skipped_leak']} leak-skipped, "
        f"{train_stats['asst_bytes']/train_stats['total_bytes']*100:.1f}% asst) | "
        f"val={val_stats['total_bytes']/1e6:.2f} MB ({val_stats['rows_kept']} rows, {len(val_probes)} tool probes)",
        flush=True,
    )

    # All 4 arms matched to ~1.67M-1.69M neural params (~1.6 MiB INT8)!
    arms = [
        LeafModelConfig(
            name="vanilla_6L_1.6m",
            d_model=144,
            n_heads=6,
            d_ff=384,
            n_unique_layers=6,
            recurrence_k=1,
            use_engram=False,
        ),
        LeafModelConfig(
            name="looped_k6_1.6m",
            d_model=336,
            n_heads=8,
            d_ff=928,
            n_unique_layers=1,
            recurrence_k=6,
            use_engram=False,
        ),
        LeafModelConfig(
            name="looped_k6_engram8m",
            d_model=320,
            n_heads=8,
            d_ff=864,
            n_unique_layers=1,
            recurrence_k=6,
            use_engram=True,
            engram_ns=(2, 3, 4, 6),
            engram_buckets=32768,
            engram_dim=32,  # Exact 8.00 MiB in FP16!
        ),
        LeafModelConfig(
            name="looped_k8_engram8m",
            d_model=320,
            n_heads=8,
            d_ff=864,
            n_unique_layers=1,
            recurrence_k=8,
            use_engram=True,
            engram_ns=(2, 3, 4, 6),
            engram_buckets=32768,
            engram_dim=32,  # Exact 8.00 MiB in FP16!
        ),
    ]

    results = {}
    for cfg in arms:
        results[cfg.name] = _train_arm(
            cfg,
            train_stream,
            train_mask,
            val_stream,
            val_mask,
            val_probes,
            wall_budget_s=WALL_BUDGET_S,
            lr=3.0e-3,
            seed=42,
        )

    summary = {
        "experiment": "exp12a_from_scratch_leaf_proof",
        "device": str(mx.default_device()),
        "wall_budget_s_per_arm": WALL_BUDGET_S,
        "train_seq_len": TRAIN_SEQ_LEN,
        "corpus": {"train": train_stats, "val": val_stats},
        "arms": results,
        "total_wall_s": round(time.monotonic() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 12A SUMMARY (220s/arm on M4 Max) ================", flush=True)
    for name, r in results.items():
        l5 = r["val_lengths"]["L512"]
        l40 = r["val_lengths"]["L4096"]
        tp = r["live_tool_probes"]
        rho = r["recurrence_diag"]["rho_term_mean"] if r["recurrence_diag"] else float("nan")
        print(
            f"  {name:22s} | neural={r['params']['neural_params']/1e6:.2f}M + {r['params']['engram_fp16_mb']:.0f}MiB | "
            f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x L4096={l40['overall_bpc']:.3f} | "
            f"rho={rho:.3f} | tag={tp['tag_valid_rate']*100:4.1f}% json={tp['json_valid_rate']*100:4.1f}% "
            f"match={tp['tool_match_rate']*100:4.1f}%",
            flush=True,
        )
    print(f"Saved -> {OUT_PATH} in {summary['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
