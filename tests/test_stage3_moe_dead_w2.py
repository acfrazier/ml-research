"""Unit tests for Stage 3: Sparse Top-K MoE Dead-`w2` Forensics & E8M0-Safe Weight-Space Compilation."""

from __future__ import annotations

import copy

import torch

from ml_research.editing.moe_editors import (
    FastMoEDeadW2Editor,
    MoEAdamReplayEditor,
)
from ml_research.models.moe_lab_rat import (
    MoELabRat,
    audit_dead_w2_neurons,
    quantize_mxfp4_e2m1_per_column_control,
    train_moe_lab_rat,
)
from ml_research.worlds.patch_stream import SequentialPatchWorld


def _build_small_mxfp4_moe(seed: int = 7) -> tuple[SequentialPatchWorld, MoELabRat, dict]:
    world = SequentialPatchWorld()
    gen = torch.Generator().manual_seed(seed)
    x_tr = torch.rand((8192, world.input_dim), generator=gen) * 2.0 - 1.0
    y_tr = world.base_world.evaluate_all(x_tr)
    x_val = torch.rand((1024, world.input_dim), generator=gen) * 2.0 - 1.0
    y_val = world.base_world.evaluate_all(x_val)
    x_probe = torch.rand((768, world.input_dim), generator=gen) * 2.0 - 1.0

    torch.manual_seed(seed)
    model = MoELabRat(
        in_dim=world.input_dim,
        d_model=64,
        n_experts=8,
        d_ff_expert=64,
        top_k=2,
        out_dim=world.num_heads,
    )
    tr = train_moe_lab_rat(
        model,
        x_tr,
        y_tr,
        x_val,
        y_val,
        steps=650,
        batch_size=256,
        lr=5e-3,
        weight_decay=3.2,
        aux_weight=0.005,
        z_loss_weight=3e-3,
        seed=seed,
    )
    return world, model, {"x_val": x_val, "y_val": y_val, "x_probe": x_probe, "tr": tr}


def test_mxfp4_block_axis_asymmetry_reproduces_basalt3690_dead_w2_signature() -> None:
    """Proves exact-zero `w2` dead columns with 0 dead `w1` rows & ~50/50 ±0.0 sign bits emerge
    under standard GEMM-axis MXFP4 and vanish completely under the per-column control."""
    _world, model, ctx = _build_small_mxfp4_moe(seed=7)

    # Before MXFP4: FP32 checkpoint has 0 exact-zero w2 columns and strong base accuracy
    aud_fp32 = audit_dead_w2_neurons(model)
    assert ctx["tr"]["val_acc"] >= 0.90
    assert aud_fp32.dead_w2_exact_zero == 0
    assert aud_fp32.dead_w1_exact_zero == 0

    # Causal counterfactual control: quantizing w2 along per-neuron axis yields 0 dead w2!
    ctrl = copy.deepcopy(model)
    with torch.no_grad():
        for blk in ctrl.blocks:
            blk.w2.data.copy_(quantize_mxfp4_e2m1_per_column_control(blk.w2.data, block_size=32))
    assert audit_dead_w2_neurons(ctrl).dead_w2_exact_zero == 0

    # Standard GEMM-axis MXFP4 reproduces every basalt#3690 signature!
    model.apply_mxfp4_quantization_(block_size=32)
    aud_q = audit_dead_w2_neurons(model)
    with torch.no_grad():
        acc_q = float(
            ((model(ctx["x_val"]) > 0.0).to(torch.float32) == ctx["y_val"]).to(torch.float32).mean().item()
        )

    assert aud_q.dead_w2_frac >= 0.05, f"Expected >=5% exact-zero w2 dead slots, got {aud_q.dead_w2_frac:.2%}"
    assert aud_q.dead_w1_exact_zero == 0, f"Expected 0 exact-zero w1 rows, got {aud_q.dead_w1_exact_zero}"
    assert 0.35 <= aud_q.pos_zero_frac <= 0.65, f"Expected ~50/50 +-0.0 sign split, got {aud_q.pos_zero_frac:.3f}"
    assert abs(acc_q - ctx["tr"]["val_acc"]) < 0.025


def test_fast_moe_dead_w2_e8m0_safe_zero_frozen_corruption_and_exact_zero_collateral() -> None:
    """Verifies bit-exact E8M0 shared-block preservation, 0.000000 collateral on unrouted tokens,
    and demonstrates that unclamped FP32 editing corrupts frozen neighbors on MXFP4 re-quant."""
    world, base, ctx = _build_small_mxfp4_moe(seed=11)
    base.apply_mxfp4_quantization_(block_size=32)
    with torch.no_grad():
        base_logits, base_cache = base.forward_with_cache(ctx["x_val"])
        gates_val = base_cache["blocks"][-1]["gates"]

    patch_idx = 0
    patch = world.patches[patch_idx]
    xp_tr = world.sample_patch_region(patch_idx, 256, generator=torch.Generator().manual_seed(201))
    sm = world.safe_anchor_mask(ctx["x_probe"], patch_idx)

    # 1. E8M0-safe STE MXFP4 editor (restrict to max_cover_experts=3 so unrouted tokens exist cleanly)
    m_safe = copy.deepcopy(base)
    w2_orig = m_safe.blocks[-1].w2.detach().clone()
    w1_l0_orig = m_safe.blocks[0].w1.detach().clone()
    router_orig = m_safe.blocks[-1].router.weight.detach().clone()

    ed_safe = FastMoEDeadW2Editor(
        slots_per_expert=4,
        max_cover_experts=3,
        mxfp4_e8m0_safe=True,
        max_steps=80,
        ste_steps=16,
    )
    st_safe = ed_safe.apply_patch(
        m_safe,
        round_idx=0,
        patch_name=patch.name,
        head_idx=patch.head_idx,
        target_value=patch.target_value,
        x_patch=xp_tr,
        x_probe=ctx["x_probe"],
        safe_mask=sm,
    )

    with torch.no_grad():
        # Layer 0 and Layer 1 router stay 100% bit-identical
        assert torch.equal(m_safe.blocks[0].w1.detach(), w1_l0_orig)
        assert torch.equal(m_safe.blocks[-1].router.weight.detach(), router_orig)

        # Every token NOT routed to `experts_touched` has BIT-EXACT 0.0 logit change!
        cover_t = torch.tensor(list(st_safe.experts_touched), dtype=torch.long)
        unrouted_mask = (gates_val.index_select(1, cover_t) == 0.0).all(dim=1)
        assert int(unrouted_mask.sum().item()) > 100
        logits_before_requant = m_safe(ctx["x_val"])
        max_unrouted_diff = float(
            (logits_before_requant[unrouted_mask] - base_logits[unrouted_mask]).abs().max().item()
        )
        assert max_unrouted_diff == 0.0, f"Expected bit-exact 0.0 on unrouted tokens, got {max_unrouted_diff}"

        # Full-model MXFP4 re-quantization corrupts ZERO frozen weights and changes ZERO logits!
        w2_pre = m_safe.blocks[-1].w2.detach().clone()
        modified_mask = w2_pre != w2_orig
        m_safe.apply_mxfp4_quantization_(block_size=32)
        frozen_corrupted = int(
            ((m_safe.blocks[-1].w2.detach() != w2_orig) & (~modified_mask)).sum().item()
        )
        assert frozen_corrupted == 0, f"E8M0-safe editor corrupted {frozen_corrupted} frozen neighbor weights!"
        logits_after_requant = m_safe(ctx["x_val"])
        assert torch.equal(logits_before_requant, logits_after_requant)

    # 2. Contrast: unclamped FP32 editor DOES blow shared E8M0 scales and corrupt frozen neighbors!
    m_fp32 = copy.deepcopy(base)
    ed_fp32 = FastMoEDeadW2Editor(
        slots_per_expert=4,
        max_cover_experts=3,
        mxfp4_e8m0_safe=False,
        max_steps=80,
    )
    ed_fp32.apply_patch(
        m_fp32,
        round_idx=0,
        patch_name=patch.name,
        head_idx=patch.head_idx,
        target_value=patch.target_value,
        x_patch=xp_tr,
        x_probe=ctx["x_probe"],
        safe_mask=sm,
    )
    with torch.no_grad():
        w2_pre_f = m_fp32.blocks[-1].w2.detach().clone()
        mod_f = w2_pre_f != w2_orig
        m_fp32.apply_mxfp4_quantization_(block_size=32)
        frozen_corrupted_fp32 = int(
            ((m_fp32.blocks[-1].w2.detach() != w2_orig) & (~mod_f)).sum().item()
        )
    assert frozen_corrupted_fp32 > 0, "Expected unclamped FP32 edit to perturb shared E8M0 block neighbors"


def test_fast_moe_dead_w2_beats_single_expert_and_is_faster_than_adam() -> None:
    """Verifies multi-expert covering beats naive single-expert on a split-routed patch while
    using strictly fewer effective equivalent forward passes than AdamW replay."""
    world, base, ctx = _build_small_mxfp4_moe(seed=19)
    base.apply_mxfp4_quantization_(block_size=32)

    # Pick a genuinely split-routed patch (top-1 expert covers < 70% of patch tokens)
    chosen_r = 0
    for r in range(world.num_patches):
        xp_cand = world.sample_patch_region(r, 256, generator=torch.Generator().manual_seed(300 + r))
        with torch.no_grad():
            _, c = base.forward_with_cache(xp_cand)
            top1_cov = float((c["blocks"][-1]["gates"] > 0).float().mean(dim=0).max().item())
        if top1_cov < 0.70:
            chosen_r = r
            break

    patch = world.patches[chosen_r]
    xp_tr = world.sample_patch_region(chosen_r, 320, generator=torch.Generator().manual_seed(401))
    xp_te = world.sample_patch_region(chosen_r, 384, generator=torch.Generator().manual_seed(801))
    sm = world.safe_anchor_mask(ctx["x_probe"], chosen_r)

    m_single = copy.deepcopy(base)
    FastMoEDeadW2Editor(single_expert_only=True, slots_per_expert=6, mxfp4_e8m0_safe=True).apply_patch(
        m_single,
        round_idx=0,
        patch_name=patch.name,
        head_idx=patch.head_idx,
        target_value=patch.target_value,
        x_patch=xp_tr,
        x_probe=ctx["x_probe"],
        safe_mask=sm,
    )

    m_multi = copy.deepcopy(base)
    st_multi = FastMoEDeadW2Editor(
        single_expert_only=False, slots_per_expert=6, max_cover_experts=7, mxfp4_e8m0_safe=True
    ).apply_patch(
        m_multi,
        round_idx=0,
        patch_name=patch.name,
        head_idx=patch.head_idx,
        target_value=patch.target_value,
        x_patch=xp_tr,
        x_probe=ctx["x_probe"],
        safe_mask=sm,
    )

    m_adam = copy.deepcopy(base)
    st_adam = MoEAdamReplayEditor(lr=3e-3, max_steps=45).apply_patch(
        m_adam,
        round_idx=0,
        patch_name=patch.name,
        head_idx=patch.head_idx,
        target_value=patch.target_value,
        x_patch=xp_tr,
        x_probe=ctx["x_probe"],
        safe_mask=sm,
    )

    with torch.no_grad():
        acc_single = float((m_single(xp_te)[:, patch.head_idx] > 0.0).to(torch.float32).mean().item())
        acc_multi = float((m_multi(xp_te)[:, patch.head_idx] > 0.0).to(torch.float32).mean().item())

    assert acc_multi >= acc_single + 0.15, (
        f"Expected multi-expert cover ({acc_multi:.3f}) to beat single-expert ({acc_single:.3f}) by >=15%"
    )
    assert acc_multi >= 0.72, f"Expected multi-expert held-out patch acc >= 72%, got {acc_multi:.3f}"
    assert st_multi.eff_equiv_fwd < st_adam.eff_equiv_fwd * 0.4, (
        f"Expected >2.5x FLOP reduction vs Adam ({st_multi.eff_equiv_fwd:.1f} vs {st_adam.eff_equiv_fwd:.1f})"
    )
    assert st_multi.dead_slots_used > 0
