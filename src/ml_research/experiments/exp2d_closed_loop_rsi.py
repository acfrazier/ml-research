"""Door C (Stage 2D): Full Autonomous Closed-Loop Black-Box RSI on Real 701k-Param 274bot RLG3.

Starts strictly from untouched `pve_general_gru_pre_ws.rlg` (`42.5%` win rate across 4 boss
encounters) and a black-box combat simulator (`ObsV3CombatSim`) — with ZERO human rule labels,
ZERO target-action hints, ZERO feature lists, and ZERO temporal-lag hints!

Compares 5 regimes on the exact same strictly held-out 400-fight evaluation suite:
  1. `pre_ws_base`         — Untouched 701,556-param PPO checkpoint (`42.5%`)
  2. `hand_compiled`       — Production human-compiled 2-circuit binary (`77.5%`, no sniper guard!)
  3. `blackbox_ppo_rl`     — Standard on-policy RL policy-gradient fine-tuning + KL anchor
  4. `blackbox_adam_rsi`   — Identical autonomous failure discovery + full BPTT AdamW compilation
  5. `autonomous_ws_rsi`   — Our full closed-loop black-box Weight-Space RSI engine!

Exports the autonomously self-improved 2,806,240-byte `.rlg` binary to
`results/rsi_self_improved_pve.rlg` and verifies bit-exact round-trip + NaN-free integrity.

Usage:
    uv run python -m ml_research.experiments.exp2d_closed_loop_rsi
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ml_research.models.rlg3_loader import RLG3Policy
from ml_research.rsi.autonomous_loop import (
    evaluate_policy_in_sim,
    run_autonomous_rsi_loop,
    run_blackbox_ppo_baseline,
)
from ml_research.worlds.pve_combat_sim import ENCOUNTER_NAMES, ObsV3CombatSim


def main() -> None:
    parser = argparse.ArgumentParser(description="Door C: Closed-Loop Black-Box Weight-Space RSI on Real RLG3")
    parser.add_argument("--pre-ws", type=Path, default=Path("artifacts/pve_general_gru_pre_ws.rlg"))
    parser.add_argument("--hand-ws", type=Path, default=Path("artifacts/pve_general_gru_ws_ppot_eat.rlg"))
    parser.add_argument("--export-rlg", type=Path, default=Path("results/rsi_self_improved_pve.rlg"))
    parser.add_argument("--out", type=Path, default=Path("results/exp2d_closed_loop_rsi.json"))
    args = parser.parse_args()

    pre_model = RLG3Policy.from_file(args.pre_ws)
    hand_model = RLG3Policy.from_file(args.hand_ws)

    sim = ObsV3CombatSim(seq_len=16, sniper_delay=2)
    # Disjoint training arena (240 eps), gatekeeper validation arena (200 eps), and final unseen test arena (400 eps)!
    train_specs = sim.sample_specs(240, seed=1001)
    gate_specs = sim.sample_specs(200, seed=2002)
    test_specs = sim.sample_specs(400, seed=42)

    print(f"\n{'=' * 116}")
    print("DOOR C: AUTONOMOUS CLOSED-LOOP BLACK-BOX RSI ON REAL 701,556-PARAM 274bot RLG3 (ZERO HUMAN LABELS!)")
    print("  Environments: 240 train | 200 gatekeeper val | 400 strictly unseen held-out test fights")

    # 1. Run our full Autonomous Weight-Space RSI loop!
    ws_model, ws_summary = run_autonomous_rsi_loop(
        sim, pre_model, train_specs, gate_specs, use_slot_compiler=True, max_rounds=5, target_win_rate=0.96, seed=2026
    )

    # 2. Run controlled ablation: IDENTICAL autonomous discovery + Full BPTT AdamW!
    adam_model, adam_summary = run_autonomous_rsi_loop(
        sim, pre_model, train_specs, gate_specs, use_slot_compiler=False, max_rounds=5, target_win_rate=0.96, seed=2026
    )

    # 3. Run standard black-box on-policy RL (REINFORCE/PPO + KL anchor)!
    ppo_model, ppo_summary = run_blackbox_ppo_baseline(
        sim, pre_model, train_specs, gate_specs, n_iters=25, lr=3e-4, kl_coef=0.4, seed=2026_9
    )

    # Evaluate ALL 5 models on the strictly unseen 400-fight test suite!
    base_test_ro = sim.rollout(pre_model, test_specs)
    base_test_won = base_test_ro.won.clone()

    candidates = [
        ("pre_ws_base", pre_model, 0.0, 0.0, 0, 0),
        ("hand_compiled", hand_model, 0.0, 0.0, 64, 0),
        ("blackbox_ppo_rl", ppo_model, ppo_summary.total_compile_gflops, ppo_summary.total_wall_sec, ppo_summary.total_params_touched, ppo_summary.total_sim_rollouts),
        ("blackbox_adam_rsi", adam_model, adam_summary.total_compile_gflops, adam_summary.total_wall_sec, adam_summary.total_params_touched, adam_summary.total_sim_rollouts),
        ("autonomous_ws_rsi", ws_model, ws_summary.total_compile_gflops, ws_summary.total_wall_sec, ws_summary.total_params_touched, ws_summary.total_sim_rollouts),
    ]

    print(f"\n{'=' * 124}")
    print("DOOR C FINAL HELD-OUT TEST SHOWDOWN (400 STRICTLY UNSEEN BOSS FIGHTS — 4 ENCOUNTERS)")
    print(
        f"  {'Method':<19} | {'TOTAL%':>6} | {'Normal':>6} | {'PDrain':>6} | {'Burst':>6} | {'Sniper':>6} | "
        f"{'Ret%':>5} | {'V(s)Dr':>6} | {'GFLOPs':>7} | {'Wall':>6} | {'Params':>8} | {'SimR'}"
    )
    print(f"  {'-' * 122}")

    test_table: dict[str, dict] = {}
    for label, mod, gf, wall, params, sim_r in candidates:
        win, ret, vd, per = evaluate_policy_in_sim(sim, mod, pre_model, test_specs, base_test_won)
        test_table[label] = {
            "total_win": win,
            "per_encounter": per,
            "base_won_retention": ret,
            "critic_v_max_drift": vd,
            "compile_gflops": gf,
            "wall_sec": wall,
            "params_touched": params,
            "sim_rollouts": sim_r,
        }
        print(
            f"  {label:<19} | {win*100:5.1f}% | "
            f"{per['normal_melee_boss']*100:5.1f}% | {per['prayer_drain_boss']*100:5.1f}% | "
            f"{per['unprot_burst_boss']*100:5.1f}% | {per['telegraphed_sniper_boss']*100:5.1f}% | "
            f"{ret*100:4.1f}% | {vd:6.4f} | {gf:7.1f} | {wall:5.2f}s | {params:>8} | {sim_r}"
        )

    # Export autonomously self-improved RLG3 binary & verify bit-exact round-trip!
    args.export_rlg.parent.mkdir(parents=True, exist_ok=True)
    raw_out = ws_model.to_bytes()
    args.export_rlg.write_bytes(raw_out)
    reloaded = RLG3Policy.from_file(args.export_rlg)
    assert reloaded.to_bytes() == raw_out
    n_nan = sum(int(torch.isnan(x).sum() + torch.isinf(x).sum()) for x in reloaded.parameters())
    assert n_nan == 0
    sha = hashlib.sha256(raw_out).hexdigest()
    print(
        f"\n  Exported autonomously self-improved RLG3 binary -> {args.export_rlg} "
        f"({len(raw_out):,} B, sha256={sha[:12]}..., NaN/Inf=0, bit-exact round-trip verified!)"
    )

    payload = {
        "experiment": "exp2d_closed_loop_rsi",
        "test_400_showdown": test_table,
        "autonomous_ws_rsi": asdict(ws_summary),
        "blackbox_adam_rsi": asdict(adam_summary),
        "blackbox_ppo_rl": asdict(ppo_summary),
        "exported_sha256": sha,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Saved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
