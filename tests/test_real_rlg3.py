"""Unit tests for Stage 2B real 274bot RLG3 loader, exporter, and automated circuit compiler."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from ml_research.editing.rlg3_editors import FastRlg3SlotEditor
from ml_research.models.rlg3_loader import RLG3Policy
from ml_research.worlds.obsv3_probe import circuit1_ppot_mask, sample_pve_combat_episodes

PRE_WS_PATH = Path("artifacts/pve_general_gru_pre_ws.rlg")


def test_rlg3_synthetic_roundtrip_and_circuit_boundaries() -> None:
    model = RLG3Policy(hidden_dim=32)
    raw = model.to_bytes()
    reloaded = RLG3Policy.from_bytes(raw)
    assert reloaded.to_bytes() == raw

    gen = torch.Generator().manual_seed(11)
    b1 = sample_pve_combat_episodes(8, seq_len=6, generator=gen, scenario="diverse")
    b2 = sample_pve_combat_episodes(8, seq_len=6, generator=gen, scenario="diverse")
    f1 = b1.to_features(model)
    f2 = b2.to_features(model)
    with torch.no_grad():
        l1, c1 = model.forward_with_cache(f1)
        l2, c2 = model.forward_with_cache(f2)
        all_ones = torch.ones(32, dtype=torch.bool)
        all_zeros = torch.zeros(32, dtype=torch.bool)
        assert float((model.forward_circuit_gru(f1, c2["gru_h"], all_ones) - l1).abs().max().item()) < 1e-5
        assert float((model.forward_circuit_gru(f1, c2["gru_h"], all_zeros) - l2).abs().max().item()) < 1e-5


@pytest.mark.skipif(not PRE_WS_PATH.exists(), reason="Real RLG3 checkpoint not in artifacts/")
def test_real_pve_rlg3_roundtrip_and_auto_circuit1_invariants(tmp_path: Path) -> None:
    raw_orig = PRE_WS_PATH.read_bytes()
    assert len(raw_orig) == 2_806_240
    pre = RLG3Policy.from_bytes(raw_orig)
    assert pre.to_bytes() == raw_orig

    gen = torch.Generator().manual_seed(321)
    c1_tr = sample_pve_combat_episodes(32, seq_len=8, generator=gen, scenario="circuit1_ppot")
    c1_val = sample_pve_combat_episodes(32, seq_len=8, generator=gen, scenario="circuit1_ppot")
    probe = sample_pve_combat_episodes(48, seq_len=8, generator=gen, scenario="diverse")

    m = copy.deepcopy(pre)
    ed = FastRlg3SlotEditor(enc_pairs=1, gru_slots=2, actor_pairs=1, max_steps=100)
    st = ed.apply_circuit(
        m,
        circuit_idx=0,
        circuit_name="C1_ppot",
        target_head_group=1,
        target_class=3,
        feat_patch=c1_tr.to_features(pre),
        feat_probe=probe.to_features(pre),
        safe_tick_mask=~circuit1_ppot_mask(probe.obs_f32),
    )

    # Anti-symmetric pair sums in enc & actor MUST be 0, non-target head cols MUST be 0!
    assert st.allocated_units is not None
    enc_u = st.allocated_units["enc"]
    act_u = st.allocated_units["actor"]
    assert float(m.enc_fc.weight[enc_u].sum(dim=0).abs().max().item()) < 1e-5
    assert float(m.actor_fc.weight[act_u].sum(dim=0).abs().max().item()) < 1e-5
    for col in range(51):
        if col != 21:
            assert float(m.head.weight[col, act_u].abs().max().item()) == 0.0

    # Export & bit-exact round-trip check
    out_file = tmp_path / "auto_c1.rlg"
    m.to_file(out_file)
    assert out_file.stat().st_size == 2_806_240
    assert RLG3Policy.from_file(out_file).to_bytes() == m.to_bytes()

    with torch.no_grad():
        acc_c1 = float(
            (m(c1_val.to_features(m))[..., 18:23].argmax(dim=-1) == 3).to(torch.float32).mean().item()
        )
    assert acc_c1 > 0.90, f"Auto Circuit #1 failed on held-out ppot ticks: {acc_c1:.3f}"
