"""Door C tests: autonomous black-box RSI loop, gatekeeper rollback safety, and binary round-trip."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from ml_research.models.rlg3_loader import RLG3Policy
from ml_research.rsi.autonomous_loop import (
    evaluate_policy_in_sim,
    gatekeeper_verify,
    run_autonomous_rsi_loop,
)
from ml_research.worlds.pve_combat_sim import ObsV3CombatSim

PRE_WS_PATH = Path("artifacts/pve_general_gru_pre_ws.rlg")


@pytest.mark.skipif(not PRE_WS_PATH.exists(), reason="Real RLG3 checkpoint not in artifacts/")
def test_gatekeeper_rejects_corrupted_or_regressing_candidate() -> None:
    """Safety invariant: the RSI gatekeeper MUST reject candidates that regress or corrupt V(s)."""
    pre = RLG3Policy.from_file(PRE_WS_PATH)
    sim = ObsV3CombatSim(seq_len=16, sniper_delay=2)
    val_specs = sim.sample_specs(120, seed=555)
    base_ro = sim.rollout(pre, val_specs)
    cur_win = float(base_ro.won.to(torch.float32).mean().item())

    # 1. Corrupt candidate weights (breaks normal fights -> must be REJECTED!)
    bad = copy.deepcopy(pre)
    with torch.no_grad():
        bad.head.weight.mul_(-1.0)
    gk_bad = gatekeeper_verify(sim, bad, pre, pre, val_specs, base_ro.won, cur_win)
    assert not gk_bad.accepted

    # 2. Critic-corrupted candidate (even if actions were identical, V(s) drift > 0.35 -> REJECTED!)
    bad_v = copy.deepcopy(pre)
    with torch.no_grad():
        bad_v.critic_out.bias.add_(2.5)
    gk_v = gatekeeper_verify(
        sim, bad_v, pre, pre, val_specs, base_ro.won, cur_win - 0.10, max_critic_drift=0.35
    )
    assert not gk_v.accepted
    assert "critic_drift" in gk_v.reason


@pytest.mark.skipif(not PRE_WS_PATH.exists(), reason="Real RLG3 checkpoint not in artifacts/")
def test_autonomous_closed_loop_rsi_discovers_and_fixes_all_3_blind_spots(tmp_path: Path) -> None:
    """Zero human labels/hints: autonomous RSI discovers ppot, eat, & 2-tick sniper guard on real RLG3!"""
    pre = RLG3Policy.from_file(PRE_WS_PATH)
    sim = ObsV3CombatSim(seq_len=16, sniper_delay=2)
    train_specs = sim.sample_specs(200, seed=101)
    gate_specs = sim.sample_specs(160, seed=202)
    test_specs = sim.sample_specs(200, seed=303)

    improved, summary = run_autonomous_rsi_loop(
        sim,
        pre,
        train_specs,
        gate_specs,
        use_slot_compiler=True,
        max_rounds=5,
        target_win_rate=0.95,
        seed=404,
        verbose=False,
    )

    base_test_ro = sim.rollout(pre, test_specs)
    init_win = float(base_test_ro.won.to(torch.float32).mean().item())
    fin_win, ret, v_drift, per = evaluate_policy_in_sim(
        sim, improved, pre, test_specs, base_test_ro.won
    )

    # Must make massive held-out win jump (> +40%!) while preserving normal combat & critic V(s)!
    assert fin_win >= 0.88, f"Expected >=88% held-out win rate, got {fin_win:.3f} ({per})"
    assert fin_win >= init_win + 0.40, f"Insufficient RSI gain: {init_win:.3f} -> {fin_win:.3f}"
    assert ret >= 0.94, f"Regressed on base-won fights: retention={ret:.3f}"
    assert v_drift < 0.35, f"Critic V(s) drift too large: {v_drift:.3f}"

    # Must have autonomously discovered a strictly temporal lag=2 circuit in one of its committed rounds!
    committed = [r for r in summary.rounds if r.gatekeeper.accepted]
    assert len(committed) >= 3, f"Expected >=3 committed RSI rounds, got {len(committed)}"
    assert any(r.detected_lag == 2 for r in committed), "Did not auto-discover 2-tick temporal lag!"

    # Bit-exact 2,806,240-byte `.rlg` round-trip check
    out_file = tmp_path / "rsi_improved.rlg"
    improved.to_file(out_file)
    assert out_file.stat().st_size == 2_806_240
    assert RLG3Policy.from_file(out_file).to_bytes() == improved.to_bytes()
