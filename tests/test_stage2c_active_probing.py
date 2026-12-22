"""Stage 2C tests: active counterfactual causal probing, 0-flip safety, and 3-circuit temporal RLG3."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from ml_research.editing.rlg3_editors import FastRlg3SlotEditor
from ml_research.experiments.exp2b_real_rlg3 import evaluate_rlg3_candidate
from ml_research.experiments.exp2c_active_probing_and_temporal import evaluate_temporal_c3
from ml_research.localization.input_probing import (
    active_counterfactual_probe_coupled,
    active_counterfactual_probe_exact,
)
from ml_research.models.rlg3_loader import RLG3Policy
from ml_research.worlds.obsv3_probe import (
    circuit1_ppot_mask,
    circuit2_eat_mask,
    circuit3_temporal_mask,
    sample_pve_combat_episodes,
    sample_temporal_c3_projectile_episodes,
)

PRE_WS_PATH = Path("artifacts/pve_general_gru_pre_ws.rlg")


def test_active_counterfactual_screens_exact_causal_features_and_zero_walk_grid() -> None:
    """Black-box single-channel & coupled-lever screens recover exact causal sets with 0 noise."""
    gen = torch.Generator().manual_seed(909)
    c1_pos = sample_pve_combat_episodes(40, seq_len=10, generator=gen, scenario="circuit1_ppot")
    c2_pos = sample_pve_combat_episodes(40, seq_len=10, generator=gen, scenario="circuit2_eat")
    probe = sample_pve_combat_episodes(64, seq_len=10, generator=gen, scenario="diverse")

    r1 = active_counterfactual_probe_exact(
        c1_pos, probe, lambda o, _i, _g: circuit1_ppot_mask(o), seed=101
    )
    r2 = active_counterfactual_probe_exact(
        c2_pos, probe, lambda o, _i, _g: circuit2_eat_mask(o), seed=102
    )

    assert set(r1.causal_feature_cols) == {20, 21, 22, 43, 268, 269}
    assert set(r2.causal_feature_cols) == {20, 21, 22, 40, 172, 268, 280}
    assert all(c < 288 for c in r1.causal_feature_cols)  # 0/225 walk_grid false positives!
    assert all(c < 288 for c in r2.causal_feature_cols)

    # Coupled simulator screen MUST reject walk_grid and account_tier while finding true physical levers!
    c1_cpl = active_counterfactual_probe_coupled(
        c1_pos, probe, lambda o, _i, _g: circuit1_ppot_mask(o), seed=201
    )
    c2_cpl = active_counterfactual_probe_coupled(
        c2_pos, probe, lambda o, _i, _g: circuit2_eat_mask(o), seed=202
    )
    assert "walk_grid" not in c1_cpl.causal_levers
    assert "account_tier" not in c1_cpl.causal_levers
    assert {"hp_ratio", "pray_ratio", "overhead_prayer", "supplies_ppot"}.issubset(set(c1_cpl.causal_levers))

    assert "walk_grid" not in c2_cpl.causal_levers
    assert "account_tier" not in c2_cpl.causal_levers
    assert {"hp_ratio", "overhead_prayer", "npc_present", "boss_max_hit", "supplies_food"}.issubset(
        set(c2_cpl.causal_levers)
    )


@pytest.mark.skipif(not PRE_WS_PATH.exists(), reason="Real RLG3 checkpoint not in artifacts/")
def test_real_rlg3_active_cf_and_3circuit_temporal_gru_memory(tmp_path: Path) -> None:
    """Real 701k-param RLG3: Active CF closes C1+C2 near 0 flips, and C3 proves 2-tick GRU memory."""
    pre = RLG3Policy.from_file(PRE_WS_PATH)
    gen = torch.Generator().manual_seed(777)

    c1_tr = sample_pve_combat_episodes(56, seq_len=12, generator=gen, scenario="circuit1_ppot")
    c2_tr = sample_pve_combat_episodes(56, seq_len=12, generator=gen, scenario="circuit2_eat")
    pr_div = sample_pve_combat_episodes(64, seq_len=12, generator=gen, scenario="diverse")
    pr_nrm = sample_pve_combat_episodes(48, seq_len=12, generator=gen, scenario="normal_600")
    from ml_research.worlds.obsv3_probe import PvECombatBatch

    probe = PvECombatBatch(
        obs_f32=torch.cat([pr_div.obs_f32, pr_nrm.obs_f32], dim=0),
        inv_tokens=torch.cat([pr_div.inv_tokens, pr_nrm.inv_tokens], dim=0),
        walk_grid=torch.cat([pr_div.walk_grid, pr_nrm.walk_grid], dim=0),
    )

    c1_val = sample_pve_combat_episodes(40, seq_len=12, generator=gen, scenario="circuit1_ppot")
    c2_val = sample_pve_combat_episodes(40, seq_len=12, generator=gen, scenario="circuit2_eat")
    norm_val = sample_pve_combat_episodes(40, seq_len=12, generator=gen, scenario="normal_600")
    c3_tr, c3_tr_m, _ = sample_temporal_c3_projectile_episodes(64, seq_len=12, delay_ticks=2, generator=gen)
    c3_val, c3_val_m, _ = sample_temporal_c3_projectile_episodes(40, seq_len=12, delay_ticks=2, generator=gen)

    p1 = active_counterfactual_probe_exact(c1_tr, probe, lambda o, _i, _g: circuit1_ppot_mask(o), seed=31)
    p2 = active_counterfactual_probe_exact(c2_tr, probe, lambda o, _i, _g: circuit2_eat_mask(o), seed=32)

    m = copy.deepcopy(pre)
    ed = FastRlg3SlotEditor(enc_pairs=1, gru_slots=2, actor_pairs=1, max_steps=100)
    st1 = ed.apply_circuit(
        m,
        circuit_idx=0,
        circuit_name="C1_ppot",
        target_head_group=1,
        target_class=3,
        feat_patch=p1.pos_episodes.to_features(pre),
        feat_probe=p1.neg_episodes.to_features(pre),
        safe_tick_mask=p1.neg_safe_mask,
        causal_input_cols=p1.causal_feature_cols,
    )
    st2 = ed.apply_circuit(
        m,
        circuit_idx=1,
        circuit_name="C2_unprot_eat",
        target_head_group=1,
        target_class=1,
        feat_patch=p2.pos_episodes.to_features(pre),
        feat_probe=p2.neg_episodes.to_features(pre),
        safe_tick_mask=p2.neg_safe_mask,
        causal_input_cols=p2.causal_feature_cols,
    )
    st3 = ed.apply_circuit(
        m,
        circuit_idx=2,
        circuit_name="C3_2t_missile_guard",
        target_head_group=2,
        target_class=2,
        feat_patch=c3_tr.to_features(m),
        feat_probe=probe.to_features(m),
        safe_tick_mask=~circuit3_temporal_mask(probe.obs_f32, delay_ticks=2),
        patch_tick_mask=c3_tr_m,
    )

    assert st1.detected_lag == 0 and st2.detected_lag == 0 and st3.detected_lag == 2
    ev = evaluate_rlg3_candidate(m, pre, c1_val_batch=c1_val, c2_val_batch=c2_val, normal_600_batch=norm_val)
    ev3 = evaluate_temporal_c3(m, pre, c3_val, c3_val_m)

    assert ev["c1_ppot_acc"] >= 0.95, f"C1 acc too low: {ev}"
    assert ev["c2_eat_acc"] >= 0.98, f"C2 acc too low: {ev}"
    assert ev["normal600_mean_drift"] < 0.08, f"Mean drift across 3 circuits too high: {ev}"
    assert ev["normal600_consume_flips"] <= 20, f"Too many normal consume flips: {ev}"
    assert ev["critic_max_drift"] < 0.25, f"Critic drift too large: {ev}"
    assert ev3["c3_trigger_acc"] >= 0.95, f"C3 2-tick temporal acc too low: {ev3}"

    # Recurrence ablation MUST collapse C3 (proving genuine 2-tick GRU state, not 1-tick shortcut!)
    m_no_hh = copy.deepcopy(m)
    assert st3.allocated_units is not None
    with torch.no_grad():
        for gate in range(3):
            rows = [g + gate * m_no_hh.hidden_dim for g in st3.allocated_units["gru"]]
            m_no_hh.gru.weight_hh.data[rows, :] = 0.0
    ev3_abl = evaluate_temporal_c3(m_no_hh, pre, c3_val, c3_val_m)
    assert ev3_abl["c3_trigger_acc"] < 0.20, f"C3 survived weight_hh ablation?! {ev3_abl}"

    # Bit-exact 2,806,240-byte `.rlg` round-trip check
    out_rlg = tmp_path / "pve_3circuit.rlg"
    m.to_file(out_rlg)
    assert out_rlg.stat().st_size == 2_806_240
    assert RLG3Policy.from_file(out_rlg).to_bytes() == m.to_bytes()
