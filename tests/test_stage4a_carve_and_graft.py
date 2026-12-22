"""Unit tests for Stage 4A: Consumer-Pullback Cholesky Core Carving, Self-Repair & Cartridge Merging."""

from __future__ import annotations

import copy

import torch

from ml_research.editing.core_carver import (
    GraftCartridgeCompiler,
    autonomous_self_repair,
    carve_reasoning_core,
    merge_weight_deltas,
)
from ml_research.editing.moe_editors import MoELoRAEditor
from ml_research.experiments.exp4a_carve_and_graft import _count_core_weights_changed, _eval_core_and_trivia
from ml_research.models.moe_lab_rat import MoELabRat, train_moe_lab_rat
from ml_research.worlds.core_encyclopedia import CoreEncyclopediaWorld


def _build_small_core_encyclopedia_parent(seed: int = 17) -> tuple[CoreEncyclopediaWorld, MoELabRat, dict]:
    world = CoreEncyclopediaWorld()
    gen = torch.Generator().manual_seed(seed)
    x_tr = torch.rand((24576, world.input_dim), generator=gen) * 2.0 - 1.0
    y_tr = world.evaluate_all(x_tr)
    x_val = torch.rand((1536, world.input_dim), generator=gen) * 2.0 - 1.0
    y_val = world.evaluate_all(x_val)
    x_cal_A = torch.rand((1024, world.input_dim), generator=gen) * 2.0 - 1.0
    x_cal_B = torch.rand((1024, world.input_dim), generator=gen) * 2.0 - 1.0
    x_harv = torch.rand((3072, world.input_dim), generator=gen) * 2.0 - 1.0
    x_dev = torch.rand((1024, world.input_dim), generator=gen) * 2.0 - 1.0
    x_probe = torch.rand((768, world.input_dim), generator=gen) * 2.0 - 1.0

    torch.manual_seed(seed)
    parent = MoELabRat(
        in_dim=world.input_dim,
        d_model=64,
        n_experts=8,
        d_ff_expert=64,
        top_k=2,
        out_dim=world.num_heads,
    )
    train_moe_lab_rat(
        parent,
        x_tr,
        y_tr,
        x_val,
        y_val,
        steps=1000,
        batch_size=384,
        lr=5e-3,
        weight_decay=0.04,
        aux_weight=0.005,
        z_loss_weight=2e-3,
        seed=seed,
    )
    return world, parent, {
        "x_val": x_val,
        "y_val": y_val,
        "x_cal_A": x_cal_A,
        "x_cal_B": x_cal_B,
        "x_harv": x_harv,
        "x_dev": x_dev,
        "x_probe": x_probe,
    }


def test_pullback_cholesky_carving_separates_reasoning_core_from_trivia() -> None:
    """Proves exact autograd G_pull + FP64 Cholesky beats magnitude & unweighted Cholesky on
    Reasoning Core while aggressively shedding the Trivia Encyclopedia."""
    world, parent, ctx = _build_small_core_encyclopedia_parent(seed=17)
    p_core, p_triv, _ = _eval_core_and_trivia(parent, world, ctx["x_val"], ctx["y_val"])
    assert p_core >= 0.88 and p_triv >= 0.80

    # Carve 92% of MoE neurons (keep_frac = 0.08)
    s_mag, _ = carve_reasoning_core(
        parent,
        ctx["x_cal_A"],
        ctx["x_cal_B"],
        target_heads=world.core_heads,
        keep_frac=0.08,
        selector="magnitude",
        refit_w2=False,
        min_live_experts=4,
        min_ch_per_expert=1,
    )
    s_unw, _ = carve_reasoning_core(
        parent,
        ctx["x_cal_A"],
        ctx["x_cal_B"],
        target_heads=world.core_heads,
        keep_frac=0.08,
        selector="unweighted_energy",
        refit_w2=True,
        min_live_experts=4,
        min_ch_per_expert=1,
    )
    s_pb, rep_pb = carve_reasoning_core(
        parent,
        ctx["x_cal_A"],
        ctx["x_cal_B"],
        target_heads=world.core_heads,
        keep_frac=0.08,
        selector="pullback_energy",
        refit_w2=True,
        min_live_experts=4,
        min_ch_per_expert=1,
    )

    c_mag, _, _ = _eval_core_and_trivia(s_mag, world, ctx["x_val"], ctx["y_val"])
    c_unw, t_unw, _ = _eval_core_and_trivia(s_unw, world, ctx["x_val"], ctx["y_val"])
    c_pb, t_pb, _ = _eval_core_and_trivia(s_pb, world, ctx["x_val"], ctx["y_val"])

    assert c_pb > c_mag + 0.02, f"Expected pullback+Cholesky ({c_pb:.3f}) > magnitude ({c_mag:.3f})"
    assert c_pb > c_unw, f"Expected pullback ({c_pb:.3f}) > unweighted ({c_unw:.3f}) on Core"
    assert t_pb < t_unw - 0.03, f"Expected pullback ({t_pb:.3f}) to drop more Trivia than unweighted ({t_unw:.3f})"
    assert t_pb < p_triv - 0.15, f"Expected pullback to shed Trivia ({p_triv:.3f} -> {t_pb:.3f})"
    assert rep_pb.neurons_kept < rep_pb.neurons_total * 0.10


def test_autonomous_self_repair_closes_extreme_carve_cliff_with_zero_core_mutation() -> None:
    """Verifies PC1-splitting autonomous self-repair recovers Core accuracy on an extreme carved
    core while keeping 100.0% of surviving Carved Core weights bit-exact."""
    world, parent, ctx = _build_small_core_encyclopedia_parent(seed=23)
    # Extreme 98% cut (~20 / 1024 neurons) opens a real 1-yard-line pruning cliff
    carved, rep = carve_reasoning_core(
        parent,
        ctx["x_cal_A"],
        ctx["x_cal_B"],
        target_heads=world.core_heads,
        keep_frac=0.02,
        selector="pullback_energy",
        refit_w2=True,
        min_live_experts=3,
        min_ch_per_expert=1,
    )
    c_before, _, _ = _eval_core_and_trivia(carved, world, ctx["x_val"], ctx["y_val"])

    repaired = copy.deepcopy(carved)
    comp = GraftCartridgeCompiler(
        core_keep_masks=rep.keep_masks,
        active_heads=world.core_heads,
        slots_per_expert=4,
        max_cover_experts=7,
        max_steps=95,
    )
    sr = autonomous_self_repair(
        repaired,
        comp,
        x_harvest=ctx["x_harv"],
        y_core_harvest=world.evaluate_core(ctx["x_harv"]),
        x_dev=ctx["x_dev"],
        y_core_dev=world.evaluate_core(ctx["x_dev"]),
        core_heads=world.core_heads,
        max_repairs=6,
    )
    c_after, _, _ = _eval_core_and_trivia(repaired, world, ctx["x_val"], ctx["y_val"])

    assert len(sr["accepted_repairs"]) >= 1
    assert c_after >= c_before + 0.015, f"Expected >=1.5% Core repair gain ({c_before:.4f} -> {c_after:.4f})"
    assert _count_core_weights_changed(carved, repaired, rep.keep_masks) == 0


def test_disjoint_graft_cartridge_merge_zero_retraining_beats_lora_merge() -> None:
    """Compiles Cartridge A & B independently on separate forks of a frozen 94%-carved core,
    merges via pure tensor addition (0 retraining), and proves disjoint graft merge beats LoRA merge."""
    world, parent, ctx = _build_small_core_encyclopedia_parent(seed=31)
    carved, rep = carve_reasoning_core(
        parent,
        ctx["x_cal_A"],
        ctx["x_cal_B"],
        target_heads=world.core_heads,
        keep_frac=0.06,
        selector="pullback_energy",
        refit_w2=True,
        min_live_experts=4,
        min_ch_per_expert=1,
    )

    x_sk_tr = [world.sample_cartridge_region(s, 256, generator=torch.Generator().manual_seed(500 + s)) for s in range(4)]
    x_sk_te = [world.sample_cartridge_region(s, 320, generator=torch.Generator().manual_seed(950 + s)) for s in range(4)]
    unp_4 = world.unpatched_core_mask(ctx["x_val"], [0, 1, 2, 3])
    y_val_core = ctx["y_val"][:, world.core_heads]

    pool_A, pool_B = {}, {}
    l1_keep = rep.keep_masks[-1]
    for e in range(carved.n_experts):
        vac = [j for j in range(carved.d_ff_expert) if not bool(l1_keep[e, j].item())]
        pool_A[e] = vac[0::2]
        pool_B[e] = vac[1::2]

    # 1. Disjoint Graft Cartridge Merge
    gA, gB = copy.deepcopy(carved), copy.deepcopy(carved)
    edA = GraftCartridgeCompiler(
        core_keep_masks=rep.keep_masks,
        active_heads=world.core_heads,
        slots_per_expert=6,
        max_cover_experts=7,
        allowed_slot_pool=pool_A,
    )
    edB = GraftCartridgeCompiler(
        core_keep_masks=rep.keep_masks,
        active_heads=world.core_heads,
        slots_per_expert=6,
        max_cover_experts=7,
        allowed_slot_pool=pool_B,
    )
    for s in [0, 1]:
        p = world.cartridges[s]
        edA.apply_patch(
            gA, round_idx=s, patch_name=p.name, head_idx=p.head_idx, target_value=p.target_value,
            x_patch=x_sk_tr[s], x_probe=ctx["x_probe"], safe_mask=world.safe_core_anchor_mask(ctx["x_probe"], s),
        )
    for s in [2, 3]:
        p = world.cartridges[s]
        edB.apply_patch(
            gB, round_idx=s, patch_name=p.name, head_idx=p.head_idx, target_value=p.target_value,
            x_patch=x_sk_tr[s], x_probe=ctx["x_probe"], safe_mask=world.safe_core_anchor_mask(ctx["x_probe"], s),
        )
    gM = merge_weight_deltas(carved, [gA, gB])

    # 2. LoRA Merge baseline
    lA, lB = copy.deepcopy(carved), copy.deepcopy(carved)
    for s in [0, 1]:
        p = world.cartridges[s]
        MoELoRAEditor(rank=4, lr=8e-3, max_steps=50, active_heads=world.core_heads).apply_patch(
            lA, round_idx=s, patch_name=p.name, head_idx=p.head_idx, target_value=p.target_value,
            x_patch=x_sk_tr[s], x_probe=ctx["x_probe"], safe_mask=world.safe_core_anchor_mask(ctx["x_probe"], s),
        )
    for s in [2, 3]:
        p = world.cartridges[s]
        MoELoRAEditor(rank=4, lr=8e-3, max_steps=50, active_heads=world.core_heads).apply_patch(
            lB, round_idx=s, patch_name=p.name, head_idx=p.head_idx, target_value=p.target_value,
            x_patch=x_sk_tr[s], x_probe=ctx["x_probe"], safe_mask=world.safe_core_anchor_mask(ctx["x_probe"], s),
        )
    lM = merge_weight_deltas(carved, [lA, lB])

    with torch.no_grad():
        g_solo = (
            sum((gA(x_sk_te[s])[:, world.cartridges[s].head_idx] > 0).float().mean().item() for s in [0, 1])
            + sum((gB(x_sk_te[s])[:, world.cartridges[s].head_idx] > 0).float().mean().item() for s in [2, 3])
        ) / 4.0
        g_merged = sum(
            (gM(x_sk_te[s])[:, world.cartridges[s].head_idx] > 0).float().mean().item() for s in range(4)
        ) / 4.0
        l_merged = sum(
            (lM(x_sk_te[s])[:, world.cartridges[s].head_idx] > 0).float().mean().item() for s in range(4)
        ) / 4.0
        g_core = float(((gM(ctx["x_val"])[:, world.core_heads][unp_4] > 0).float() == y_val_core[unp_4]).float().mean().item())
        l_core = float(((lM(ctx["x_val"])[:, world.core_heads][unp_4] > 0).float() == y_val_core[unp_4]).float().mean().item())

    assert (g_solo - g_merged) < 0.03, f"Expected <3% merge drop for disjoint graft merge, got {g_solo - g_merged:.3f}"
    assert g_merged > l_merged + 0.05, f"Expected graft merge ({g_merged:.3f}) > LoRA merge ({l_merged:.3f})"
    assert g_core > l_core, f"Expected graft merge Core ({g_core:.3f}) > LoRA merge Core ({l_core:.3f})"
    assert _count_core_weights_changed(carved, gM, rep.keep_masks) == 0
