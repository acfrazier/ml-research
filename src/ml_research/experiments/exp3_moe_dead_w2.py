"""Experiment 3 (Stage 3): Sparse Top-K MoE Dead-`w2` Forensics & E8M0-Safe Weight-Space Compilation.

Three-part scientific investigation directly inspired by `jesdga95/basalt#3690` (Mistral 5 Nano 95B's
1,273,614 exact-zero `w2` dead neurons, 0 exact-zero `w1` rows, 50/50 `+0.0/-0.0` sign bits) and
scaling toward frontier sparse MoEs (e.g. Mistral 5 Nano 95B & Thinking Machines Inkling-2-Mini E=128):

  Part 1 — Mechanistic Forensics & Causal Control of `basalt#3690`:
    Sweeps dimensionless AdamW weight-decay exposure `I = sum(lr_t * wd)` across the exact MXFP4
    E2M1 block-underflow phase transition (~ln(12..24) ≈ 2.5..3.2) and runs the per-neuron-axis
    counterfactual control (`dim=-2` vs standard GEMM `dim=-1`) proving the axis asymmetry causally.

  Part 2 — 10-Round Sequential Routed Skill Compilation Showdown (E=16, d_ff=128, top_k=2):
    Head-to-head comparison of `moe_adam_replay`, `moe_lora_r4`, `moe_dead_w2_single`,
    `fast_moe_dead_w2_fp32` (unclamped), and `fast_moe_dead_w2` (router-aware minimal cover +
    shared-detector broadcast + E8M0-ceiling-safe STE MXFP4), evaluating BOTH pre-requant and
    post-MXFP4-roundtrip accuracy, exact-zero-collateral tokens, and frozen-neighbor corruption.

  Part 3 — Expert-Count Scaling (E = 8 -> 16 -> 32 -> 64, top_k = 2):
    Demonstrates how MoE sparsity amplifies dead-`w2` weight-space compilation as `E` grows:
    `% params touched` shrinks as O(1/E), exact-zero-collateral tokens rise cleanly, and
    frozen-neighbor MXFP4 corruption stays strictly 0 across all scales.

Usage:
    uv run python -m ml_research.experiments.exp3_moe_dead_w2
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ml_research.editing.moe_editors import (
    FastMoEDeadW2Editor,
    MoEAdamReplayEditor,
    MoEEditStats,
    MoELoRAEditor,
)
from ml_research.models.moe_lab_rat import (
    MoELabRat,
    audit_dead_w2_neurons,
    count_moe_params,
    quantize_mxfp4_e2m1_per_column_control,
    train_moe_lab_rat,
)
from ml_research.worlds.patch_stream import SequentialPatchWorld


def _make_datasets(
    world: SequentialPatchWorld,
    *,
    n_train: int = 16384,
    n_val: int = 4096,
    n_probe: int = 1536,
    n_patch_train: int = 384,
    n_patch_test: int = 512,
    seed: int = 42,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    x_train = torch.rand((n_train, world.input_dim), generator=gen) * 2.0 - 1.0
    y_train = world.base_world.evaluate_all(x_train)
    x_val = torch.rand((n_val, world.input_dim), generator=gen) * 2.0 - 1.0
    y_val = world.base_world.evaluate_all(x_val)
    x_probe = torch.rand((n_probe, world.input_dim), generator=gen) * 2.0 - 1.0
    x_patches_tr = [
        world.sample_patch_region(r, n_patch_train, generator=torch.Generator().manual_seed(100 + r))
        for r in range(world.num_patches)
    ]
    x_patches_te = [
        world.sample_patch_region(r, n_patch_test, generator=torch.Generator().manual_seed(700 + r))
        for r in range(world.num_patches)
    ]
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_probe": x_probe,
        "x_patches_tr": x_patches_tr,
        "x_patches_te": x_patches_te,
    }


def run_part1_basalt3690_forensics(world: SequentialPatchWorld, data: dict) -> list[dict]:
    print("\n" + "=" * 102)
    print("PART 1: MECHANISTIC FORENSICS OF jesdga95/basalt#3690 (MXFP4 BLOCK-AXIS PHASE TRANSITION)")
    print("=" * 102)
    print(
        f"{'WD':>5} {'∫lr·wd':>7} | {'FP32 Acc':>8} {'FP32 dW2':>8} | "
        f"{'MXFP4 Acc':>9} {'Dead w2':>15} {'Dead w1':>7} {'+0 / -0':>11} "
        f"{'L0 / L1':>13} {'Exp [min,max]':>15} | {'Ctrl(col) dW2':>13}"
    )
    print("-" * 102)

    rows: list[dict] = []
    for wd in [0.15, 0.80, 1.40, 1.80, 2.20]:
        torch.manual_seed(42)
        model = MoELabRat(
            in_dim=world.input_dim,
            d_model=64,
            n_experts=16,
            d_ff_expert=128,
            top_k=2,
            out_dim=world.num_heads,
        )
        tr = train_moe_lab_rat(
            model,
            data["x_train"],
            data["y_train"],
            data["x_val"],
            data["y_val"],
            steps=1200,
            lr=4e-3,
            weight_decay=wd,
            aux_weight=0.005,
            z_loss_weight=3e-3,
            seed=42,
        )
        aud_fp32 = audit_dead_w2_neurons(model)

        # Counterfactual control: quantize exact same w2 along per-neuron axis (dim=-2)
        ctrl = copy.deepcopy(model)
        with torch.no_grad():
            for blk in ctrl.blocks:
                blk.w2.data.copy_(quantize_mxfp4_e2m1_per_column_control(blk.w2.data, block_size=32))
        aud_ctrl = audit_dead_w2_neurons(ctrl)

        # Standard GEMM-axis MXFP4 quantization (dim=-1)
        model.apply_mxfp4_quantization_(block_size=32)
        aud_q = audit_dead_w2_neurons(model)
        with torch.no_grad():
            acc_q = float(
                ((model(data["x_val"]) > 0.0).to(torch.float32) == data["y_val"])
                .to(torch.float32)
                .mean()
                .item()
            )

        print(
            f"{wd:5.2f} {tr['wd_integral']:7.2f} | "
            f"{tr['val_acc']:8.4f} {aud_fp32.dead_w2_exact_zero:8d} | "
            f"{acc_q:9.4f} {aud_q.dead_w2_exact_zero:4d}/{aud_q.total_neurons:<4d} ({aud_q.dead_w2_frac:5.1%}) "
            f"{aud_q.dead_w1_exact_zero:7d} "
            f"{aud_q.pos_zero_frac:5.2f}/{aud_q.neg_zero_frac:5.2f} "
            f"{aud_q.per_layer_dead_frac[0]:5.1%}/{aud_q.per_layer_dead_frac[1]:5.1%}   "
            f"[{aud_q.per_expert_min_dead_frac:5.1%},{aud_q.per_expert_max_dead_frac:5.1%}] | "
            f"{aud_ctrl.dead_w2_exact_zero:13d}"
        )
        rows.append(
            {
                "weight_decay": wd,
                "wd_integral": tr["wd_integral"],
                "fp32_val_acc": tr["val_acc"],
                "fp32_dead_w2": aud_fp32.dead_w2_exact_zero,
                "mxfp4_val_acc": acc_q,
                "mxfp4_dead_w2": aud_q.dead_w2_exact_zero,
                "total_neurons": aud_q.total_neurons,
                "mxfp4_dead_w2_frac": aud_q.dead_w2_frac,
                "mxfp4_dead_w1": aud_q.dead_w1_exact_zero,
                "pos_zero_frac": aud_q.pos_zero_frac,
                "neg_zero_frac": aud_q.neg_zero_frac,
                "per_layer_dead_frac": list(aud_q.per_layer_dead_frac),
                "per_expert_min_dead_frac": aud_q.per_expert_min_dead_frac,
                "per_expert_max_dead_frac": aud_q.per_expert_max_dead_frac,
                "per_column_control_dead_w2": aud_ctrl.dead_w2_exact_zero,
            }
        )
    return rows


@torch.no_grad()
def _eval_patches(
    model: MoELabRat,
    world: SequentialPatchWorld,
    x_patches_te: list[torch.Tensor],
    indices: list[int],
) -> list[float]:
    accs = []
    for r in indices:
        p = world.patches[r]
        logits = model(x_patches_te[r])[:, p.head_idx]
        acc = float(((logits > 0.0).to(torch.float32) == p.target_value).to(torch.float32).mean().item())
        accs.append(acc)
    return accs


def run_part2_10round_showdown(world: SequentialPatchWorld, data: dict) -> dict:
    print("\n" + "=" * 116)
    print("PART 2: 10-ROUND SEQUENTIAL ROUTED SKILL COMPILATION SHOWDOWN (E=16, d_ff=128, top_k=2, MXFP4)")
    print("=" * 116)

    torch.manual_seed(42)
    base = MoELabRat(
        in_dim=world.input_dim,
        d_model=64,
        n_experts=16,
        d_ff_expert=128,
        top_k=2,
        out_dim=world.num_heads,
    )
    tr = train_moe_lab_rat(
        base,
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"],
        steps=1500,
        lr=4e-3,
        weight_decay=1.8,
        aux_weight=0.005,
        z_loss_weight=3e-3,
        seed=42,
    )
    base.apply_mxfp4_quantization_(block_size=32)
    aud_base = audit_dead_w2_neurons(base)
    with torch.no_grad():
        base_val_logits = base(data["x_val"])
        base_mxfp4_acc = float(
            ((base_val_logits > 0.0).to(torch.float32) == data["y_val"]).to(torch.float32).mean().item()
        )
    print(
        f"Base MXFP4 Checkpoint: params={count_moe_params(base):,} | "
        f"FP32={tr['val_acc']:.4f} -> MXFP4={base_mxfp4_acc:.4f} | "
        f"dead_w2={aud_base.dead_w2_exact_zero}/{aud_base.total_neurons} ({aud_base.dead_w2_frac:.1%}) | "
        f"dead_w1={aud_base.dead_w1_exact_zero} | +0/-0={aud_base.pos_zero_frac:.3f}/{aud_base.neg_zero_frac:.3f}"
    )

    # Identify the most router-aligned patch for isolated exact-0-collateral measurement
    with torch.no_grad():
        best_aligned_r = 0
        best_top2_cov = -1.0
        for r in range(world.num_patches):
            _, c = base.forward_with_cache(data["x_patches_tr"][r])
            g1 = c["blocks"][-1]["gates"]
            top2_e = torch.topk((g1 > 0).sum(dim=0), k=2).indices
            cov2 = float((g1.index_select(1, top2_e).sum(dim=1) >= 0.20).to(torch.float32).mean().item())
            if cov2 > best_top2_cov:
                best_top2_cov = cov2
                best_aligned_r = r
    print(
        f"Most router-aligned patch: R{best_aligned_r} ({world.patches[best_aligned_r].name}, "
        f"top-2 expert coverage = {best_top2_cov:.1%})\n"
    )

    contenders = [
        ("moe_adam_replay", lambda: MoEAdamReplayEditor(lr=3e-3, max_steps=60)),
        ("moe_lora_r4", lambda: MoELoRAEditor(rank=4, lr=8e-3, max_steps=60)),
        ("moe_dead_w2_single", lambda: FastMoEDeadW2Editor(single_expert_only=True, slots_per_expert=6, mxfp4_e8m0_safe=True)),
        ("fast_moe_dead_w2_fp32", lambda: FastMoEDeadW2Editor(single_expert_only=False, slots_per_expert=6, mxfp4_e8m0_safe=False)),
        ("fast_moe_dead_w2", lambda: FastMoEDeadW2Editor(single_expert_only=False, slots_per_expert=6, mxfp4_e8m0_safe=True)),
    ]

    print(
        f"{'Method':<22} | {'Base (Q)':>14} {'Drift':>6} | {'All10 (Q)':>14} {'MinP (Q)':>13} | "
        f"{'R0 0-Col':>8} {'Algn 0-Col':>10} | {'L1 w2 Mod':>9} {'Frz Cor':>7} | "
        f"{'Dead/FB':>7} {'%Par/R':>6} {'EqFwd':>6} {'GFLOP':>6} {'Wall':>6}"
    )
    print("-" * 155)

    results = []
    unpatched_10 = world.unpatched_base_mask(data["x_val"], world.num_patches)

    for name, factory in contenders:
        # First measure isolated single-round router-aligned exact-0-collateral fraction
        m_iso = copy.deepcopy(base)
        ed_iso = factory()
        p_al = world.patches[best_aligned_r]
        ed_iso.apply_patch(
            m_iso,
            round_idx=best_aligned_r,
            patch_name=p_al.name,
            head_idx=p_al.head_idx,
            target_value=p_al.target_value,
            x_patch=data["x_patches_tr"][best_aligned_r],
            x_probe=data["x_probe"],
            safe_mask=world.safe_anchor_mask(data["x_probe"], best_aligned_r),
        )
        with torch.no_grad():
            aligned_exact0 = float(
                ((m_iso(data["x_val"]) - base_val_logits).abs().amax(dim=-1) == 0.0)
                .to(torch.float32)
                .mean()
                .item()
            )
            aligned_acc = _eval_patches(m_iso, world, data["x_patches_te"], [best_aligned_r])[0]

        # Full 10-round sequential run
        m = copy.deepcopy(base)
        ed = factory()
        w2_orig = m.blocks[-1].w2.detach().clone()
        stats_list: list[MoEEditStats] = []
        r0_exact0 = 0.0

        for r in range(world.num_patches):
            p = world.patches[r]
            st = ed.apply_patch(
                m,
                round_idx=r,
                patch_name=p.name,
                head_idx=p.head_idx,
                target_value=p.target_value,
                x_patch=data["x_patches_tr"][r],
                x_probe=data["x_probe"],
                safe_mask=world.safe_anchor_mask(data["x_probe"], r),
            )
            stats_list.append(st)
            if r == 0:
                with torch.no_grad():
                    r0_exact0 = float(
                        ((m(data["x_val"]) - base_val_logits).abs().amax(dim=-1) == 0.0)
                        .to(torch.float32)
                        .mean()
                        .item()
                    )

        with torch.no_grad():
            val_logits = m(data["x_val"])
            base_acc = float(
                ((val_logits[unpatched_10] > 0.0).to(torch.float32) == data["y_val"][unpatched_10])
                .to(torch.float32)
                .mean()
                .item()
            )
            drift = float((val_logits[unpatched_10] - base_val_logits[unpatched_10]).abs().mean().item())
            p_accs = _eval_patches(m, world, data["x_patches_te"], list(range(world.num_patches)))

            # Full-model native MXFP4 re-quantization roundtrip check!
            w2_pre = m.blocks[-1].w2.detach().clone()
            modified_mask = w2_pre != w2_orig
            w2_modified_cnt = int(modified_mask.sum().item())

            m.apply_mxfp4_quantization_(block_size=32)
            frozen_corrupted = int(
                ((m.blocks[-1].w2.detach() != w2_orig) & (~modified_mask)).sum().item()
            )
            val_logits_q = m(data["x_val"])
            base_acc_q = float(
                ((val_logits_q[unpatched_10] > 0.0).to(torch.float32) == data["y_val"][unpatched_10])
                .to(torch.float32)
                .mean()
                .item()
            )
            p_accs_q = _eval_patches(m, world, data["x_patches_te"], list(range(world.num_patches)))

        dead_tot = sum(s.dead_slots_used for s in stats_list)
        fb_tot = sum(s.fallback_slots_used for s in stats_list)
        pct_par = 100.0 * sum(s.params_touched for s in stats_list) / (
            world.num_patches * stats_list[0].total_params
        )
        avg_eqfwd = sum(s.eff_equiv_fwd for s in stats_list) / world.num_patches
        tot_gflops = 2.0 * sum(s.total_macs for s in stats_list) / 1e9
        tot_wall = sum(s.wall_s for s in stats_list)
        avg_exp = sum(len(s.experts_touched) for s in stats_list) / world.num_patches

        print(
            f"{name:<22} | {base_acc:6.2%}->{base_acc_q:6.2%} {drift:6.3f} | "
            f"{sum(p_accs)/10:6.2%}->{sum(p_accs_q)/10:6.2%} "
            f"{min(p_accs):5.1%}->{min(p_accs_q):5.1%} | "
            f"{r0_exact0:7.1%}  {aligned_exact0:9.1%} | "
            f"{w2_modified_cnt:9d} {frozen_corrupted:7d} | "
            f"{dead_tot:3d}/{fb_tot:<3d} {pct_par:5.2f}% {avg_eqfwd:6.1f} {tot_gflops:6.2f} {tot_wall:5.2f}s"
        )

        results.append(
            {
                "method": name,
                "base_acc_pre_q": base_acc,
                "base_acc_post_q": base_acc_q,
                "base_drift": drift,
                "mean10_pre_q": sum(p_accs) / 10.0,
                "mean10_post_q": sum(p_accs_q) / 10.0,
                "minp_pre_q": min(p_accs),
                "minp_post_q": min(p_accs_q),
                "per_patch_post_q": p_accs_q,
                "r0_exact_zero_col_frac": r0_exact0,
                "aligned_patch_idx": best_aligned_r,
                "aligned_exact_zero_col_frac": aligned_exact0,
                "aligned_patch_acc": aligned_acc,
                "l1_w2_weights_modified": w2_modified_cnt,
                "frozen_neighbors_corrupted_on_requant": frozen_corrupted,
                "dead_slots_used": dead_tot,
                "fallback_slots_used": fb_tot,
                "avg_experts_touched": avg_exp,
                "pct_params_touched_per_round": pct_par,
                "avg_eff_equiv_fwd": avg_eqfwd,
                "total_gflops": tot_gflops,
                "total_wall_s": tot_wall,
                "round_stats": [asdict(s) for s in stats_list],
            }
        )

    return {
        "base_fp32_acc": tr["val_acc"],
        "base_mxfp4_acc": base_mxfp4_acc,
        "base_dead_w2": aud_base.dead_w2_exact_zero,
        "base_total_neurons": aud_base.total_neurons,
        "base_dead_w1": aud_base.dead_w1_exact_zero,
        "base_pos_zero_frac": aud_base.pos_zero_frac,
        "aligned_patch_idx": best_aligned_r,
        "aligned_top2_cov": best_top2_cov,
        "contenders": results,
    }


def run_part3_expert_scaling(world: SequentialPatchWorld, data: dict) -> list[dict]:
    print("\n" + "=" * 116)
    print("PART 3: EXPERT-COUNT SCALING (E = 8 -> 16 -> 32 -> 64, top_k = 2, d_ff_expert = 128, MXFP4)")
    print("=" * 116)
    print(
        f"{'E':>4} {'Params':>9} {'Dead w2':>13} | "
        f"{'Adam EqFwd':>10} {'LoRA EqFwd':>10} {'Ours EqFwd':>10} {'FLOP Spdup':>10} | "
        f"{'Ours %Par':>9} {'Algn E_cov':>10} {'Algn 0-Col':>10} {'Algn Acc':>8} {'3P Mean':>7} {'FrzCor':>6}"
    )
    print("-" * 116)

    rows: list[dict] = []
    for n_exp in [8, 16, 32, 64]:
        torch.manual_seed(42)
        base = MoELabRat(
            in_dim=world.input_dim,
            d_model=64,
            n_experts=n_exp,
            d_ff_expert=128,
            top_k=2,
            out_dim=world.num_heads,
        )
        # Scale steps gently so E=64 still trains fast (~15s) while hitting >95% base acc + MXFP4 dead w2
        steps = 1000 if n_exp <= 16 else 900
        wd = 2.0 if n_exp <= 16 else 2.2
        train_moe_lab_rat(
            base,
            data["x_train"],
            data["y_train"],
            data["x_val"],
            data["y_val"],
            steps=steps,
            lr=4.5e-3,
            weight_decay=wd,
            aux_weight=0.005,
            z_loss_weight=3e-3,
            seed=42,
        )
        base.apply_mxfp4_quantization_(block_size=32)
        aud = audit_dead_w2_neurons(base)

        with torch.no_grad():
            base_val_logits = base(data["x_val"])
            base_acc = float(
                ((base_val_logits > 0.0).to(torch.float32) == data["y_val"]).to(torch.float32).mean().item()
            )
            # Pick most router-aligned patch at this E (mirrors domain/tool-localized real MoE skills)
            best_r = 0
            best_cov = -1.0
            for r in range(8):
                _, c = base.forward_with_cache(data["x_patches_tr"][r])
                g1 = c["blocks"][-1]["gates"]
                top3 = torch.topk((g1 > 0).sum(dim=0), k=min(3, n_exp)).indices
                cov3 = float((g1.index_select(1, top3).sum(dim=1) >= 0.20).to(torch.float32).mean().item())
                if cov3 > best_cov:
                    best_cov = cov3
                    best_r = r

        # Compare Adam, LoRA, and FastMoEDeadW2 on the router-aligned patch
        p_al = world.patches[best_r]
        sm_al = world.safe_anchor_mask(data["x_probe"], best_r)

        m_adam = copy.deepcopy(base)
        st_adam = MoEAdamReplayEditor(lr=3e-3, max_steps=60).apply_patch(
            m_adam,
            round_idx=0,
            patch_name=p_al.name,
            head_idx=p_al.head_idx,
            target_value=p_al.target_value,
            x_patch=data["x_patches_tr"][best_r],
            x_probe=data["x_probe"],
            safe_mask=sm_al,
        )

        m_lora = copy.deepcopy(base)
        st_lora = MoELoRAEditor(rank=4, lr=8e-3, max_steps=60).apply_patch(
            m_lora,
            round_idx=0,
            patch_name=p_al.name,
            head_idx=p_al.head_idx,
            target_value=p_al.target_value,
            x_patch=data["x_patches_tr"][best_r],
            x_probe=data["x_probe"],
            safe_mask=sm_al,
        )

        m_ours = copy.deepcopy(base)
        w2_orig = m_ours.blocks[-1].w2.detach().clone()
        st_ours = FastMoEDeadW2Editor(
            slots_per_expert=6,
            max_cover_experts=max(6, int(0.65 * n_exp)),
            mxfp4_e8m0_safe=True,
        ).apply_patch(
            m_ours,
            round_idx=0,
            patch_name=p_al.name,
            head_idx=p_al.head_idx,
            target_value=p_al.target_value,
            x_patch=data["x_patches_tr"][best_r],
            x_probe=data["x_probe"],
            safe_mask=sm_al,
        )
        with torch.no_grad():
            al_exact0 = float(
                ((m_ours(data["x_val"]) - base_val_logits).abs().amax(dim=-1) == 0.0)
                .to(torch.float32)
                .mean()
                .item()
            )
            w2_pre = m_ours.blocks[-1].w2.detach().clone()
            mod_mask = w2_pre != w2_orig
            m_ours.apply_mxfp4_quantization_(block_size=32)
            frz_cor = int(((m_ours.blocks[-1].w2.detach() != w2_orig) & (~mod_mask)).sum().item())
            al_acc = _eval_patches(m_ours, world, data["x_patches_te"], [best_r])[0]

        # Also run 3-patch sequential average (p0, p1, p2) with FastMoEDeadW2Editor
        m_3p = copy.deepcopy(base)
        ed_3p = FastMoEDeadW2Editor(
            slots_per_expert=6,
            max_cover_experts=max(8, int(0.65 * n_exp)),
            mxfp4_e8m0_safe=True,
        )
        for r in range(3):
            pr = world.patches[r]
            ed_3p.apply_patch(
                m_3p,
                round_idx=r,
                patch_name=pr.name,
                head_idx=pr.head_idx,
                target_value=pr.target_value,
                x_patch=data["x_patches_tr"][r],
                x_probe=data["x_probe"],
                safe_mask=world.safe_anchor_mask(data["x_probe"], r),
            )
        m_3p.apply_mxfp4_quantization_(block_size=32)
        p3_accs = _eval_patches(m_3p, world, data["x_patches_te"], [0, 1, 2])
        p3_mean = sum(p3_accs) / 3.0

        flop_speedup = st_adam.total_macs / max(1.0, st_ours.total_macs)
        pct_par = 100.0 * st_ours.params_touched / st_ours.total_params
        print(
            f"{n_exp:4d} {count_moe_params(base):9,d} {aud.dead_w2_exact_zero:5d} ({aud.dead_w2_frac:4.1%}) | "
            f"{st_adam.eff_equiv_fwd:10.1f} {st_lora.eff_equiv_fwd:10.1f} {st_ours.eff_equiv_fwd:10.2f} "
            f"{flop_speedup:9.1f}x | "
            f"{pct_par:8.3f}% {len(st_ours.experts_touched):4d}/{n_exp:<5d} "
            f"{al_exact0:9.1%} {al_acc:8.1%} {p3_mean:7.1%} {frz_cor:6d}"
        )

        rows.append(
            {
                "n_experts": n_exp,
                "total_params": count_moe_params(base),
                "base_mxfp4_acc": base_acc,
                "dead_w2_exact_zero": aud.dead_w2_exact_zero,
                "dead_w2_frac": aud.dead_w2_frac,
                "dead_w1_exact_zero": aud.dead_w1_exact_zero,
                "aligned_patch_idx": best_r,
                "adam_eff_equiv_fwd": st_adam.eff_equiv_fwd,
                "lora_eff_equiv_fwd": st_lora.eff_equiv_fwd,
                "ours_eff_equiv_fwd": st_ours.eff_equiv_fwd,
                "flop_speedup_vs_adam": flop_speedup,
                "adam_wall_s": st_adam.wall_s,
                "lora_wall_s": st_lora.wall_s,
                "ours_wall_s": st_ours.wall_s,
                "ours_pct_params_touched": pct_par,
                "ours_experts_touched": len(st_ours.experts_touched),
                "aligned_exact_zero_col_frac": al_exact0,
                "aligned_patch_acc_post_q": al_acc,
                "p3_mean_post_q": p3_mean,
                "frozen_corrupted_on_requant": frz_cor,
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    world = SequentialPatchWorld()
    data = _make_datasets(world)

    part1 = run_part1_basalt3690_forensics(world, data)
    part2 = run_part2_10round_showdown(world, data)
    part3 = run_part3_expert_scaling(world, data)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp3_moe_dead_w2.json"
    payload = {
        "part1_basalt3690_forensics": part1,
        "part2_10round_showdown": part2,
        "part3_expert_scaling": part3,
        "total_wall_s": time.perf_counter() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full Stage 3 results to {out_path} ({payload['total_wall_s']:.1f}s total).")


if __name__ == "__main__":
    main()
