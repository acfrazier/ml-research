"""Stage 12A-v2: Stabilized 220s M4 Max From-Scratch Proof (QK-Norm + Softcap SwiGLU + Input-Anchored Loop).

Fixes the Tick-0 265-RMS SwiGLU blowup diagnosed in `exp12a_from_scratch_leaf_proof.json`
(`tick_rms_deltas_mean[0] = 214.0` -> `rho_term = 0.064` collapse!) and benchmarks:
  1. `vanilla_6L_engram8m`     — Vanilla 6L (1.66M) + 8.00 MiB Hash-Engram (apples-to-apples Engram lift!)
  2. `looped_2x3_engram8m_v2`  — Stabilized 2-layer x 3-pass looped core (1.66M, Inkling-style!) + 8 MiB Engram
  3. `looped_1x6_engram8m_v2`  — Stabilized 1-layer x 6-pass looped core (1.66M, pure CarbonBrain!) + 8 MiB Engram
Merges directly into `results/exp12a_from_scratch_leaf_proof.json` alongside the Round-1 arms!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ml_research.experiments.exp12a_from_scratch_leaf_proof import (
    OUT_PATH,
    WALL_BUDGET_S,
    _train_arm,
)
from ml_research.leaf_agent.omp_byte_corpus import (
    DEFAULT_TRAIN_PATHS,
    DEFAULT_VAL_PATHS,
    collect_dedup_keys,
    load_omp_byte_corpus,
)
from ml_research.leaf_agent.recurrent_engram import LeafModelConfig


def main() -> None:
    t0 = time.monotonic()
    print("=== Stage 12A-v2: Stabilized QK-Norm + Softcap + Input-Anchored Looped Core + 8 MiB Engram ===", flush=True)

    val_keys = collect_dedup_keys(DEFAULT_VAL_PATHS)
    val_stream, val_mask, val_probes, _ = load_omp_byte_corpus(
        DEFAULT_VAL_PATHS, max_total_bytes=4_000_000, max_probes=48
    )
    train_stream, train_mask, _, _ = load_omp_byte_corpus(
        DEFAULT_TRAIN_PATHS, exclude_keys=val_keys, max_total_bytes=64_000_000, max_probes=0
    )

    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {"arms": {}}
    arms_v2 = [
        (
            LeafModelConfig(
                name="vanilla_6L_engram8m",
                d_model=144,
                n_heads=6,
                d_ff=368,
                n_unique_layers=6,
                recurrence_k=1,
                use_engram=True,
                engram_ns=(2, 3, 4, 6),
                engram_buckets=32768,
                engram_dim=32,
            ),
            2.5e-3,
        ),
        (
            LeafModelConfig(
                name="looped_2x3_engram8m_v2",
                d_model=240,
                n_heads=8,
                d_ff=624,
                n_unique_layers=2,
                recurrence_k=3,
                use_engram=True,
                engram_ns=(2, 3, 4, 6),
                engram_buckets=32768,
                engram_dim=32,
            ),
            1.8e-3,
        ),
        (
            LeafModelConfig(
                name="looped_1x6_engram8m_v2",
                d_model=320,
                n_heads=8,
                d_ff=864,
                n_unique_layers=1,
                recurrence_k=6,
                use_engram=True,
                engram_ns=(2, 3, 4, 6),
                engram_buckets=32768,
                engram_dim=32,
            ),
            1.5e-3,
        ),
    ]

    for cfg, lr in arms_v2:
        prev["arms"][cfg.name] = _train_arm(
            cfg,
            train_stream,
            train_mask,
            val_stream,
            val_mask,
            val_probes,
            wall_budget_s=WALL_BUDGET_S,
            lr=lr,
            seed=42,
        )

    prev["v2_wall_s"] = round(time.monotonic() - t0, 1)
    OUT_PATH.write_text(json.dumps(prev, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 12A COMPLETE COMPARISON (220s/arm, M4 Max) ================", flush=True)
    for name, r in prev["arms"].items():
        l5 = r["val_lengths"]["L512"]
        l40 = r["val_lengths"]["L4096"]
        tp = r["live_tool_probes"]
        rho = r["recurrence_diag"]["rho_term_mean"] if r["recurrence_diag"] else float("nan")
        print(
            f"  {name:24s} | {r['params']['neural_params']/1e6:.2f}M+{r['params']['engram_fp16_mb']:.0f}MiB | "
            f"L512={l5['overall_bpc']:.3f} (asst={l5['asst_bpc']:.3f}) -> 8x={l40['overall_bpc']:.3f} (asst={l40['asst_bpc']:.3f}) | "
            f"rho={rho:.3f} | tag={tp['tag_valid_rate']*100:4.1f}% json={tp['json_valid_rate']*100:4.1f}% match={tp['tool_match_rate']*100:4.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
