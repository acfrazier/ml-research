"""Self-contained unit tests for Stage 4C MLX OLMoE G_pull Carver & Vacant-Expert Cartridge Compiler."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx_lm.models import olmoe

from ml_research.mlx_moe.carver import carve_olmoe_pullback_cholesky, count_nonzero_moe_params
from ml_research.mlx_moe.slot_compiler import (
    cache_reference_logprobs,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    eval_kl_vs_reference,
    eval_nll,
    materialize_backbone_lora,
    materialize_vacant_cartridge,
)


def _make_mini_olmoe(seed: int = 7) -> olmoe.Model:
    mx.random.seed(seed)
    args = olmoe.ModelArgs(
        model_type="olmoe",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    m = olmoe.Model(args)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    return m


def test_olmoe_pullback_cholesky_carve_and_disjoint_cartridge_merge() -> None:
    model = _make_mini_olmoe(seed=11)
    rng = np.random.default_rng(11)
    cal_seqs = [mx.array(rng.integers(1, 127, size=(1, 24), dtype=np.int32)) for _ in range(4)]

    # 1. Zero-SGD G_pull + FP64 Cholesky carving (75% MoE neurons cut -> exact-zero vacant slots!)
    rep = carve_olmoe_pullback_cholesky(
        model,
        cal_seqs,
        prune_frac=0.75,
        method="g_pull_cholesky",
        verbose=False,
    )
    assert rep.k_keep_per_expert == 8
    assert rep.carved_vacant_neurons == 4 * 8 * 24
    assert rep.moe_shrink_ratio >= 3.8
    assert rep.mean_rel_recon_err < 0.99

    # Snapshot carved core weights on surviving keep_mask == True + all attention weights
    core_w_down = [
        np.array(layer.mlp.switch_mlp.down_proj.weight.astype(mx.float32))
        for layer in model.model.layers
    ]
    core_q = [
        np.array(layer.self_attn.q_proj.weight.astype(mx.float32))
        for layer in model.model.layers
    ]
    # Verify carved vacant slots are EXACTLY zero
    for li, layer in enumerate(model.model.layers):
        wd = np.array(layer.mlp.switch_mlp.down_proj.weight.astype(mx.float32))
        vac = ~rep.keep_masks[li]
        # wd is [E, D, d_ff]; check all vacant columns are exact zero
        for e in range(8):
            assert np.max(np.abs(wd[e, :, vac[e]])) == 0.0

    # 2. Compile TWO independent Vacant-Expert Cartridges on disjoint vacant slots (late layers L2-L3!)
    skill_a = [mx.array(rng.integers(1, 60, size=(1, 20), dtype=np.int32)) for _ in range(4)]
    skill_b = [mx.array(rng.integers(61, 126, size=(1, 20), dtype=np.int32)) for _ in range(4)]
    starts = [8] * 4
    nll_a_before = eval_nll(model, skill_a, label_starts=starts)
    nll_b_before = eval_nll(model, skill_b, label_starts=starts)
    ref_lps = cache_reference_logprobs(model, cal_seqs, positions_tail=8)

    occupied = rep.keep_masks.copy()
    cart_a = compile_vacant_expert_cartridge(
        model,
        occupied,
        skill_a,
        starts,
        cal_seqs,
        name="skill_a",
        layer_indices=[2, 3],
        experts_per_layer=4,
        slots_per_expert=6,
        steps=18,
        lr=2e-2,
        anchor_kl_weight=0.2,
        verbose=False,
    )
    cart_b = compile_vacant_expert_cartridge(
        model,
        occupied,
        skill_b,
        starts,
        cal_seqs,
        name="skill_b",
        layer_indices=[2, 3],
        experts_per_layer=4,
        slots_per_expert=6,
        steps=18,
        lr=2e-2,
        anchor_kl_weight=0.2,
        verbose=False,
    )

    # Verify strict disjointness of allocated vacant slots across Cartridges A and B AND carved core!
    for li in (2, 3):
        a_map = {e: set(cart_a.slot_indices[li][m].tolist()) for m, e in enumerate(cart_a.expert_ids[li])}
        b_map = {e: set(cart_b.slot_indices[li][m].tolist()) for m, e in enumerate(cart_b.expert_ids[li])}
        for e in set(a_map) & set(b_map):
            assert a_map[e].isdisjoint(b_map[e])
        for e, sls in a_map.items():
            assert all(not rep.keep_masks[li, e, s] for s in sls)
        for e, sls in b_map.items():
            assert all(not rep.keep_masks[li, e, s] for s in sls)

    # 3. Materialize Cartridge A + verify exact bit-level preservation of carved core & attention!
    materialize_vacant_cartridge(model, cart_a, sign=1.0)
    nll_a_after = eval_nll(model, skill_a, label_starts=starts)
    assert nll_a_after < nll_a_before - 0.5

    for li, layer in enumerate(model.model.layers):
        # Attention weights MUST be bit-for-bit untouched
        assert np.array_equal(
            np.array(layer.self_attn.q_proj.weight.astype(mx.float32)), core_q[li]
        )
        # Surviving carved core neurons MUST be bit-for-bit untouched
        wd_now = np.array(layer.mlp.switch_mlp.down_proj.weight.astype(mx.float32))
        for e in range(8):
            km = rep.keep_masks[li, e]
            assert np.array_equal(wd_now[e, :, km], core_w_down[li][e, :, km])

    # 4. Zero-retraining composable merge (add Cartridge B right on top of Cartridge A!)
    materialize_vacant_cartridge(model, cart_b, sign=1.0)
    nll_a_merged = eval_nll(model, skill_a, label_starts=starts)
    nll_b_merged = eval_nll(model, skill_b, label_starts=starts)
    assert nll_a_merged < nll_a_before - 0.3
    assert nll_b_merged < nll_b_before - 0.3

    # Unmerge both cleanly and verify bit-exact return to carved core (KL == 0.0)!
    materialize_vacant_cartridge(model, cart_b, sign=-1.0)
    materialize_vacant_cartridge(model, cart_a, sign=-1.0)
    kl_back = eval_kl_vs_reference(model, ref_lps, cal_seqs, positions_tail=8)
    assert kl_back["mean_kl_nats"] < 1e-4

    # 5. Smoke-test Backbone LoRA baseline + exact materialize/unmaterialize
    lora_a = compile_backbone_lora(
        model,
        skill_a,
        starts,
        cal_seqs,
        name="lora_a",
        layer_indices=[2, 3],
        rank=4,
        alpha=8.0,
        steps=12,
        lr=5e-3,
        anchor_kl_weight=0.2,
        verbose=False,
    )
    materialize_backbone_lora(model, lora_a, sign=1.0)
    assert eval_nll(model, skill_a, label_starts=starts) < nll_a_before - 0.3
    materialize_backbone_lora(model, lora_a, sign=-1.0)
    kl_back2 = eval_kl_vs_reference(model, ref_lps, cal_seqs, positions_tail=8)
    assert kl_back2["mean_kl_nats"] < 1e-4
    _, nz_end, _, _ = count_nonzero_moe_params(model)
    assert nz_end == rep.nonzero_params_after
