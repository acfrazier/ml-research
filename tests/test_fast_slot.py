"""Unit tests for Door A cached sparse slot compilers (bit-exactness, isolation, FLOP speedup)."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from ml_research.editing import (
    FastSlot2LEditor,
    FastSlotL1Editor,
    SlotCompileEditor,
    estimate_dense_editor_macs,
)
from ml_research.models import ModelConfig, capped_relu2, train_lab_rat
from ml_research.worlds import SequentialPatchWorld


def test_cached_frozen_residual_decomposition_is_bit_exact() -> None:
    """Verify h_frozen + W2[:, S] @ a_new[:, S] matches full dense forward pass to < 1e-4."""
    world = SequentialPatchWorld()
    cfg = ModelConfig(
        name="exact_check",
        input_dim=16,
        output_dim=8,
        d_model=32,
        d_ff=128,
        n_layers=2,
        train_steps=300,
        seed=3,
    )
    model, _ = train_lab_rat(world.base_world, cfg)
    gen = torch.Generator().manual_seed(33)
    x, _ = world.base_world.sample(128, generator=gen)

    with torch.no_grad():
        _, cache = model.forward_with_cache(x)
        b1 = model.blocks[1]
        picks = [2, 17, 41, 88, 103, 119]
        idx_t = torch.tensor(picks, dtype=torch.long)

        xn1 = b1.norm(cache["resid"][1])
        h2_frozen = cache["resid"][2] - F.linear(
            cache["ffn"][1][:, idx_t], b1.w2.weight[:, idx_t]
        )

        # Mutate ONLY the 6 chosen slots with arbitrary new weights.
        new_w1 = torch.randn((len(picks), cfg.d_model), generator=gen)
        new_b1 = torch.randn((len(picks),), generator=gen)
        new_w2 = torch.randn((cfg.d_model, len(picks)), generator=gen)

        # Cached sparse forward pass:
        a_s = capped_relu2(F.linear(xn1, new_w1, new_b1), b1.cap)
        logits_sparse = model.head(model.final_norm(h2_frozen + F.linear(a_s, new_w2)))

        # Mutate model and run full dense forward pass:
        b1.w1.weight.index_copy_(0, idx_t, new_w1)
        b1.w1.bias.index_copy_(0, idx_t, new_b1)
        b1.w2.weight.index_copy_(1, idx_t, new_w2)
        logits_dense = model(x)

    max_diff = float((logits_sparse - logits_dense).abs().max().item())
    assert max_diff < 1e-4, f"Cached sparse kernel diverged from dense pass: max_diff={max_diff}"


def test_fast_slot_editors_preserve_unallocated_weights_and_crush_dense_flops() -> None:
    world = SequentialPatchWorld()
    cfg = ModelConfig(
        name="fast_test",
        input_dim=16,
        output_dim=8,
        d_model=32,
        d_ff=256,
        n_layers=2,
        train_steps=1000,
        weight_decay=0.12,
        l1_act_coeff=6e-3,
        seed=17,
    )
    base_model, _ = train_lab_rat(world.base_world, cfg)
    gen = torch.Generator().manual_seed(170)
    x_probe, _ = world.base_world.sample(512, generator=gen)
    x_patch = world.sample_patch_region(0, 128, generator=gen)
    x_patch_val = world.sample_patch_region(0, 256, generator=gen)
    safe = world.safe_anchor_mask(x_probe, 0)

    # Dense reference FLOPs
    m_dense = copy.deepcopy(base_model)
    dense_ed = SlotCompileEditor(slots_per_layer=(4, 4), max_steps=60)
    dense_st = dense_ed.apply_patch(
        m_dense,
        round_idx=0,
        patch_name=world.patches[0].name,
        head_idx=0,
        target_value=1.0,
        x_patch=x_patch,
        x_probe=x_probe,
        safe_mask=safe,
    )
    dense_macs, _ = estimate_dense_editor_macs(
        m_dense,
        method=dense_ed.name,
        n_fwd=dense_st.n_fwd,
        n_bwd=dense_st.n_bwd,
        n_patch=128,
        n_probe=512,
    )

    for editor in (FastSlotL1Editor(slots=8, max_steps=80), FastSlot2LEditor(slots_per_layer=(4, 6), max_steps=80)):
        m = copy.deepcopy(base_model)
        st = editor.apply_patch(
            m,
            round_idx=0,
            patch_name=world.patches[0].name,
            head_idx=0,
            target_value=1.0,
            x_patch=x_patch,
            x_probe=x_probe,
            safe_mask=safe,
        )
        # Embed, norms, head bit-exact untouched.
        assert torch.equal(m.embed.weight, base_model.embed.weight)
        assert torch.equal(m.head.weight, base_model.head.weight)
        assert torch.equal(m.final_norm.weight, base_model.final_norm.weight)

        # Unallocated neurons bit-exact untouched.
        claimed_per_layer = (
            [set(), editor.claimed]
            if isinstance(editor, FastSlotL1Editor)
            else editor.claimed
        )
        for l_idx, (b_new, b_old) in enumerate(zip(m.blocks, base_model.blocks)):
            unclaimed = [j for j in range(cfg.d_ff) if j not in claimed_per_layer[l_idx]]
            assert torch.equal(b_new.w1.weight[unclaimed], b_old.w1.weight[unclaimed])
            assert torch.equal(b_new.w1.bias[unclaimed], b_old.w1.bias[unclaimed])
            assert torch.equal(b_new.w2.weight[:, unclaimed], b_old.w2.weight[:, unclaimed])

        # Generalizes cleanly on held-out patch slice!
        with torch.no_grad():
            acc = float((m(x_patch_val)[:, 0] > 0.0).to(torch.float32).mean().item())
        assert acc > 0.80, f"{editor.name} failed held-out acc: {acc:.3f}"

        # Massively fewer MACs than dense uncached SlotCompile!
        assert st.total_macs < 0.15 * dense_macs, (
            f"{editor.name} did not achieve expected FLOP reduction: "
            f"{st.total_macs:.2e} vs dense {dense_macs:.2e}"
        )
