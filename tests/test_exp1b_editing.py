"""Unit tests for Experiment 1B sequential patch world and weight-space editing invariants."""

from __future__ import annotations

import copy

import torch

from ml_research.editing import (
    HybridSlotNullspaceEditor,
    LoRAEditor,
    NullspaceOGDEditor,
    SlotCompileEditor,
)
from ml_research.models import ModelConfig, train_lab_rat
from ml_research.worlds import SequentialPatchWorld


def test_patch_stream_regions_are_disjoint_and_inside_neg_base() -> None:
    world = SequentialPatchWorld()
    gen = torch.Generator().manual_seed(101)
    x, y_base = world.base_world.sample(16384, generator=gen)

    for p_idx, patch in enumerate(world.patches):
        xp = world.sample_patch_region(p_idx, n=128, min_margin=0.03, generator=gen)
        # Every sampled point in C_t must currently have base_rule[head] == 0.
        base_vals = world.base_rules[patch.head_idx].evaluate(xp)
        assert (base_vals == 0.0).all(), f"Patch {patch.name} overlapped base==1"

    # Revisit patches on same heads (p0 vs p8 on Head 0; p1 vs p9 on Head 1) must be disjoint.
    m0 = world.patches[0].in_region(x)
    m8 = world.patches[8].in_region(x)
    assert not bool((m0 & m8).any().item())

    m1 = world.patches[1].in_region(x)
    m9 = world.patches[9].in_region(x)
    assert not bool((m1 & m9).any().item())


def test_slot_compile_bit_exact_preservation_of_unallocated_weights() -> None:
    world = SequentialPatchWorld()
    cfg = ModelConfig(
        name="slot_test",
        input_dim=16,
        output_dim=8,
        d_model=24,
        d_ff=64,
        n_layers=2,
        train_steps=800,
        weight_decay=0.1,
        l1_act_coeff=5e-3,
        seed=5,
    )
    base_model, _ = train_lab_rat(world.base_world, cfg)
    model = copy.deepcopy(base_model)

    gen = torch.Generator().manual_seed(55)
    x_probe, _ = world.base_world.sample(512, generator=gen)
    x_patch = world.sample_patch_region(0, 128, generator=gen)
    x_patch_val = world.sample_patch_region(0, 256, generator=gen)

    editor = SlotCompileEditor(slots_per_layer=(4, 4), max_steps=100)
    editor.apply_patch(
        model,
        round_idx=0,
        patch_name=world.patches[0].name,
        head_idx=world.patches[0].head_idx,
        target_value=1.0,
        x_patch=x_patch,
        x_probe=x_probe,
        safe_mask=world.safe_anchor_mask(x_probe, 0),
    )

    # Embed, norms, and head MUST be bit-exact untouched.
    assert torch.equal(model.embed.weight, base_model.embed.weight)
    assert torch.equal(model.head.weight, base_model.head.weight)
    assert torch.equal(model.final_norm.weight, base_model.final_norm.weight)

    # Every non-claimed neuron in w1 and w2 MUST be bit-exact untouched!
    for l_idx, (b_new, b_old) in enumerate(zip(model.blocks, base_model.blocks)):
        claimed = editor.claimed[l_idx]
        unclaimed = [j for j in range(cfg.d_ff) if j not in claimed]
        assert torch.equal(b_new.w1.weight[unclaimed], b_old.w1.weight[unclaimed])
        assert torch.equal(b_new.w1.bias[unclaimed], b_old.w1.bias[unclaimed])
        assert torch.equal(b_new.w2.weight[:, unclaimed], b_old.w2.weight[:, unclaimed])

    # And held-out accuracy on patch 0 must actually jump high!
    with torch.no_grad():
        acc_after = float((model(x_patch_val)[:, 0] > 0.0).to(torch.float32).mean().item())
    assert acc_after > 0.85, f"SlotCompile failed to generalize on p0: {acc_after:.3f}"


def test_nullspace_ogd_orthonormal_basis_and_lora_merge_smoke() -> None:
    world = SequentialPatchWorld()
    cfg = ModelConfig(
        name="ogd_test",
        input_dim=16,
        output_dim=8,
        d_model=16,
        d_ff=48,
        n_layers=2,
        train_steps=1000,
        weight_decay=0.002,
        seed=9,
    )
    base_model, _ = train_lab_rat(world.base_world, cfg)
    gen = torch.Generator().manual_seed(99)
    x_probe, _ = world.base_world.sample(512, generator=gen)
    x_patch0 = world.sample_patch_region(0, 128, generator=gen)
    x_patch0_val = world.sample_patch_region(0, 256, generator=gen)

    # Test NullspaceOGD basis orthonormality and patch generalization.
    m_ogd = copy.deepcopy(base_model)
    ogd = NullspaceOGDEditor(max_steps=80)
    ogd.apply_patch(
        m_ogd,
        round_idx=0,
        patch_name=world.patches[0].name,
        head_idx=0,
        target_value=1.0,
        x_patch=x_patch0,
        x_probe=x_probe,
        safe_mask=world.safe_anchor_mask(x_probe, 0),
    )
    assert ogd.basis is not None and ogd.basis.shape[1] >= 10
    gram = ogd.basis.T @ ogd.basis
    eye = torch.eye(gram.shape[0], dtype=gram.dtype)
    assert float((gram - eye).abs().max().item()) < 1e-4

    with torch.no_grad():
        acc_ogd = float((m_ogd(x_patch0_val)[:, 0] > 0.0).to(torch.float32).mean().item())
    assert acc_ogd > 0.80, f"NullspaceOGD failed on p0: {acc_ogd:.3f}"

    # Quick smoke on LoRA and Hybrid editor.
    for editor in (LoRAEditor(rank=4, max_steps=60), HybridSlotNullspaceEditor()):
        m = copy.deepcopy(base_model)
        stats = editor.apply_patch(
            m,
            round_idx=0,
            patch_name=world.patches[0].name,
            head_idx=0,
            target_value=1.0,
            x_patch=x_patch0,
            x_probe=x_probe,
            safe_mask=world.safe_anchor_mask(x_probe, 0),
        )
        assert stats.equiv_fwd > 0
