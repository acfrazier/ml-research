"""Unit tests for Stage 2A RLG3-style GRU Lab Rat, Mini-GRU bit-exactness, and anti-symmetric LN."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from ml_research.editing.gru_editors import FastGruSlotEditor, _mini_gru_unroll
from ml_research.localization.gru_localization import (
    GruCausalOracle,
    gru_eap_search,
    gru_hybrid_eap_refine_search,
    gru_subspace_search,
)
from ml_research.models import GruConfig, RLG3StyleGRU, train_gru_lab_rat
from ml_research.worlds import TemporalCombatWorld


def test_temporal_counterfactuals_and_gru_circuit_boundaries() -> None:
    world = TemporalCombatWorld(seq_len=12)
    gen = torch.Generator().manual_seed(12)
    for r_idx, rule in enumerate(world.base_rules):
        xc, xr, t_eval = world.sample_counterfactual_episodes(r_idx, n_pairs=32, generator=gen)
        assert rule.eval_fn(xc)[:, t_eval].all()
        assert (~rule.eval_fn(xr)[:, t_eval]).all()
        for c in range(world.input_dim):
            if c not in rule.sensor_indices:
                assert torch.equal(xc[:, :, c], xr[:, :, c])

    cfg = GruConfig(name="tiny_gru", hidden_dim=32, train_steps=400, batch_size=64, seed=7)
    model, metrics = train_gru_lab_rat(world, cfg)
    assert metrics["mean_acc"] > 0.90

    xc, xr, t_eval = world.sample_counterfactual_episodes(1, n_pairs=48, generator=gen)  # 2-tick temporal!
    xv, yv = world.sample_episodes(64, generator=gen)
    oracle = GruCausalOracle(model, world, 1, xc, xr, t_eval, xv, yv)

    all_ones = torch.ones(cfg.hidden_dim, dtype=torch.bool)
    all_zeros = torch.zeros(cfg.hidden_dim, dtype=torch.bool)
    assert abs(oracle.eval_mask_recovery(all_ones) - 1.0) < 1e-5
    assert abs(oracle.eval_mask_recovery(all_zeros) - 0.0) < 1e-5

    rand_m = torch.rand(cfg.hidden_dim, generator=gen) > 0.5
    assert abs(oracle.eval_mask_recovery(rand_m) - oracle.eval_subspace_recovery(oracle.mask_to_basis(rand_m))) < 1e-5

    for res in (
        gru_eap_search(oracle, target_recovery=0.90, symmetric=True),
        gru_hybrid_eap_refine_search(oracle, target_recovery=0.90),
        gru_subspace_search(oracle, target_recovery=0.90),
    ):
        assert res.metrics.recovery >= 0.899


def test_mini_gru_unroll_matches_pytorch_grucell_bit_closely() -> None:
    """Verify _mini_gru_unroll matches isolated full nn.GRUCell to < 1e-5 across all T ticks."""
    torch.manual_seed(42)
    h = 32
    m = 6
    seq_len = 16
    bsz = 16
    picks = [2, 7, 11, 18, 25, 30]
    frozen = [j for j in range(h) if j not in picks]
    idx_g = torch.tensor(picks, dtype=torch.long)
    idx_f = torch.tensor(frozen, dtype=torch.long)

    cell = torch.nn.GRUCell(h, h)
    # Zero outgoing recurrent weights W_hh[frozen, S_gru] to enforce exact temporal isolation!
    with torch.no_grad():
        for gate in range(3):
            rows_f = idx_f + gate * h
            cell.weight_hh.data[rows_f[:, None], idx_g[None, :]] = 0.0

        enc = torch.randn(bsz, seq_len, h)
        # Full GRUCell forward
        cur = torch.zeros(bsz, h)
        hs = []
        for t in range(seq_len):
            cur = cell(enc[:, t], cur)
            hs.append(cur)
        full_h = torch.stack(hs, dim=1)

        # Build h_frozen_prev (shifted right by 1 tick, 0 at S_gru)
        hf_prev = torch.zeros_like(full_h)
        hf_prev[:, 1:] = full_h[:, :-1]
        hf_prev[:, :, idx_g] = 0.0

        # Extract exact Mini-GRU slices for S_gru
        w_ih_s = torch.cat([cell.weight_ih[idx_g + g * h] for g in range(3)], dim=0)
        b_ih_s = torch.cat([cell.bias_ih[idx_g + g * h] for g in range(3)], dim=0)
        w_hh_rows = torch.cat([cell.weight_hh[idx_g + g * h] for g in range(3)], dim=0)
        w_hh_ss = w_hh_rows[:, idx_g]
        w_hh_sf = w_hh_rows.clone()
        w_hh_sf[:, idx_g] = 0.0
        b_hh_s = torch.cat([cell.bias_hh[idx_g + g * h] for g in range(3)], dim=0)

        mini_h = _mini_gru_unroll(enc, hf_prev, w_ih_s, b_ih_s, w_hh_ss, w_hh_sf, b_hh_s)

    max_diff = float((mini_h - full_h[:, :, idx_g]).abs().max().item())
    assert max_diff < 1e-5, f"Mini-GRU diverged from PyTorch GRUCell: max_diff={max_diff}"


def test_fast_gru_slot_compiles_multi_tick_temporal_latch_and_preserves_enc() -> None:
    """Verify FastGruSlotEditor compiles a strictly 2-tick temporal patch (p2_cd2t) cleanly!"""
    world = TemporalCombatWorld(seq_len=16)
    cfg = GruConfig(
        name="gru_slot_test",
        hidden_dim=64,
        train_steps=800,
        batch_size=96,
        weight_decay=0.05,
        h_l1_coeff=5e-3,
        seed=19,
    )
    base_model, tm = train_gru_lab_rat(world, cfg)
    assert tm["mean_acc"] > 0.93

    model = copy.deepcopy(base_model)
    gen = torch.Generator().manual_seed(190)
    x_probe, _ = world.sample_episodes(128, generator=gen)
    # p2_cd2t_mage_guard: strictly 2-tick temporal delay latch (impossible for any 1-tick MLP!)
    xp_tr, pm_tr = world.sample_patch_episodes(2, 96, generator=gen)
    xp_val, pm_val = world.sample_patch_episodes(2, 128, generator=gen)
    safe = world.safe_anchor_mask(x_probe, 2)

    with torch.no_grad():
        pre_acc = float((model(xp_val)[:, :, 1][pm_val] > 0.0).to(torch.float32).mean().item())
        assert pre_acc < 0.05

    ed = FastGruSlotEditor(enc_pairs=3, gru_slots=6, actor_pairs=2, max_steps=120)
    st = ed.apply_patch(
        model,
        round_idx=0,
        patch_name=world.patches[2].name,
        head_idx=world.patches[2].head_idx,
        target_value=1.0,
        x_patch=xp_tr,
        patch_mask=pm_tr,
        x_probe=x_probe,
        safe_mask=safe,
    )

    # LayerNorm params & ALL unallocated encoder rows MUST remain bit-exact untouched!
    assert torch.equal(model.enc_ln.weight, base_model.enc_ln.weight)
    assert torch.equal(model.actor_ln.weight, base_model.actor_ln.weight)
    unclaimed_e = [j for j in range(cfg.hidden_dim) if j not in ed.claimed_enc]
    assert torch.equal(model.enc_fc.weight[unclaimed_e], base_model.enc_fc.weight[unclaimed_e])

    # Anti-symmetric pair sums in BOTH enc and actor MUST be strictly 0!
    claimed_e = sorted(ed.claimed_enc)
    assert float(model.enc_fc.weight[claimed_e].sum(dim=0).abs().max().item()) < 1e-5
    claimed_a = sorted(ed.claimed_actor)
    w_sum = model.actor_fc.weight[claimed_a].sum(dim=0)
    assert float(w_sum.abs().max().item()) < 1e-5, f"Actor pairs not anti-symmetric: {w_sum.abs().max()}"

    # Non-target head columns on claimed actor slots must be exact 0.0!
    for h_other in range(world.num_heads):
        if h_other != 1:
            assert float(model.head.weight[h_other, claimed_a].abs().max().item()) == 0.0

    with torch.no_grad():
        post_acc = float((model(xp_val)[:, :, 1][pm_val] > 0.0).to(torch.float32).mean().item())
    assert post_acc > 0.85, f"FastGruSlotEditor failed on 2-tick temporal patch p2: {post_acc:.3f}"
    assert st.eff_equiv_fwd < 30.0
