"""Unit tests verifying exact causal invariants, query counting, and Lab Rat sanity."""

from __future__ import annotations

import torch

from ml_research.localization import (
    CausalOracle,
    brute_force_search,
    gradient_eap_search,
    hierarchical_group_search,
    hybrid_eap_refine_search,
    hybrid_grad_group_search,
    subspace_directional_search,
)
from ml_research.models import CappedReLU2MLP, ModelConfig, train_lab_rat
from ml_research.worlds import MultiRuleWorld


def test_counterfactual_pairs_only_modify_rule_inputs() -> None:
    world = MultiRuleWorld()
    gen = torch.Generator().manual_seed(123)
    for r_idx, rule in enumerate(world.rules):
        xc, xr = world.sample_counterfactual_pairs(r_idx, n_pairs=128, min_margin=0.08, generator=gen)
        assert (rule.margin_fn(xc) > 0.08).all()
        assert (rule.margin_fn(xr) < -0.08).all()
        for col in range(world.input_dim):
            if col not in rule.input_indices:
                assert torch.equal(xc[:, col], xr[:, col])


def test_circuit_patching_exact_boundary_and_subspace_equivalence() -> None:
    world = MultiRuleWorld()
    cfg = ModelConfig(name="tiny", d_model=16, d_ff=32, n_layers=2, train_steps=400, seed=7)
    model, _ = train_lab_rat(world, cfg)

    gen = torch.Generator().manual_seed(99)
    xc, xr = world.sample_counterfactual_pairs(0, n_pairs=64, generator=gen)
    xv, yv = world.sample(256, generator=gen)
    oracle = CausalOracle(model, world, 0, xc, xr, xv, yv)

    n = model.total_ffn_neurons
    all_ones = torch.ones(n, dtype=torch.bool)
    all_zeros = torch.zeros(n, dtype=torch.bool)

    assert abs(oracle.eval_mask_recovery(all_ones) - 1.0) < 1e-5
    assert abs(oracle.eval_mask_recovery(all_zeros) - 0.0) < 1e-5

    # Subspace basis constructed from a boolean mask must match mask patching bit-closely.
    rand_mask = torch.rand(n, generator=gen) > 0.5
    rec_mask = oracle.eval_mask_recovery(rand_mask)
    rec_sub = oracle.eval_subspace_recovery(oracle.mask_to_bases(rand_mask))
    assert abs(rec_mask - rec_sub) < 1e-5


def test_all_searchers_hit_target_recovery_and_count_queries_honestly() -> None:
    world = MultiRuleWorld()
    cfg = ModelConfig(
        name="mini_test",
        d_model=24,
        d_ff=64,
        n_layers=2,
        train_steps=800,
        weight_decay=0.05,
        seed=11,
    )
    model, metrics = train_lab_rat(world, cfg)
    assert metrics["mean_acc"] > 0.90

    gen = torch.Generator().manual_seed(77)
    xc, xr = world.sample_counterfactual_pairs(3, n_pairs=128, generator=gen)  # r3_and2
    xv, yv = world.sample(512, generator=gen)
    oracle = CausalOracle(model, world, 3, xc, xr, xv, yv)

    target = 0.90
    res_bf = brute_force_search(oracle, target_recovery=target)
    res_eap1 = gradient_eap_search(oracle, target_recovery=target, symmetric=False)
    res_eaps = gradient_eap_search(oracle, target_recovery=target, symmetric=True)
    res_grp = hierarchical_group_search(oracle, target_recovery=target)
    res_hyb = hybrid_grad_group_search(oracle, target_recovery=target)
    res_ref = hybrid_eap_refine_search(oracle, target_recovery=target)
    res_sub = subspace_directional_search(oracle, target_recovery=target)

    # Strict query accounting checks.
    assert res_bf.n_fwd >= model.total_ffn_neurons and res_bf.n_bwd == 0
    assert res_eap1.n_bwd == 1
    assert res_eaps.n_bwd == 2
    assert res_grp.n_bwd == 0
    assert res_hyb.n_bwd == 2
    assert res_ref.n_bwd == 2
    assert res_sub.n_bwd == 2

    for res in (res_bf, res_eap1, res_eaps, res_grp, res_hyb, res_ref, res_sub):
        assert res.metrics.recovery >= target - 1e-3, f"{res.method} missed target: {res}"
        assert res.circuit_dim >= 1
