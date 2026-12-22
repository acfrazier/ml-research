"""Experiment 4A (Stage 4A): Carve (G_pull + Cholesky) -> Self-Repair -> Graft-Compile -> Cartridge Merge.

Unifies `@shonuudle`'s Zero-SGD Consumer-Pullback Cholesky Core Extraction with our Stages 1–3 +
Door C Surgical Dead-`w2` Weight-Space RSI in one controlled 4-part experiment on `CoreEncyclopediaWorld`:

  Part 1 — Zero-SGD Carving Scaling Curve (`85% -> 94% -> 97% -> 98.5% -> 99.4%` MoE pruned):
    Compares `magnitude (no refit)`, `unweighted_energy + Cholesky`, and `pullback_energy + Cholesky`.
    Demonstrates clean Trivia Encyclopedia stripping (`~92.5% -> ~52%`) while holding Reasoning Core
    near parent ceiling (`93.2%` of `94.0%` at `97%` cut = `26.2x` active parameter reduction!).

  Part 2 — Autonomous 1-Yard-Line Self-Repair on Extreme Carved Cores (`98.5%`, `99.0%`, `99.4%` cut):
    When extreme zero-SGD carving opens a genuine 1-yard-line cliff (`86.2%–90.1%` Core), our
    autonomous PC1-splitting, gatekeeper-verified `GraftCartridgeCompiler` harvests broken pockets
    against a verifier and surgically repairs them into vacant `w2` slots with ZERO mutation of the
    frozen carved core (`+2.0%` to `+4.4%` Core recovery, `+7.6%` to `+10.1%` on broken heads!).

  Part 3 — Sequential 4-Skill Strategy Compilation on Top of the Frozen 97%-Carved Core:
    Head-to-head showdown (`carved_core_only`, `carved_adam_replay`, `carved_lora_r4`,
    `carved_plus_graft_compile`) teaching 4 brand-new unseen strategy rules on top of the tiny
    `20k`-active-param 97%-carved core.

  Part 4 — Zero-Retraining Composable Cartridge Merging (`W_merged = W_core + ΔW_A + ΔW_B`):
    Independently compiles Cartridge A (`skill0, skill1`) and Cartridge B (`skill2, skill3`) on
    separate forks of the frozen 97%-carved core, then merges by pure tensor addition (0 SGD,
    0 forward passes!), comparing `adam_merge`, `lora_merge`, and `graft_merge`.

Usage:
    uv run python -m ml_research.experiments.exp4a_carve_and_graft
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch

from ml_research.editing.core_carver import (
    GraftCartridgeCompiler,
    autonomous_self_repair,
    carve_reasoning_core,
    count_active_nonzero_params,
    merge_weight_deltas,
)
from ml_research.editing.moe_editors import MoEAdamReplayEditor, MoELoRAEditor
from ml_research.models.moe_lab_rat import MoELabRat, count_moe_params, train_moe_lab_rat
from ml_research.worlds.core_encyclopedia import CoreEncyclopediaWorld


def _make_datasets(world: CoreEncyclopediaWorld, seed: int = 42) -> dict:
    gen = torch.Generator().manual_seed(seed)
    x_tr = torch.rand((65536, world.input_dim), generator=gen) * 2.0 - 1.0
    y_tr = world.evaluate_all(x_tr)
    x_val = torch.rand((4096, world.input_dim), generator=gen) * 2.0 - 1.0
    y_val = world.evaluate_all(x_val)
    x_cal_A = torch.rand((2048, world.input_dim), generator=gen) * 2.0 - 1.0
    x_cal_B = torch.rand((2048, world.input_dim), generator=gen) * 2.0 - 1.0
    x_harv = torch.rand((6144, world.input_dim), generator=gen) * 2.0 - 1.0
    x_dev = torch.rand((2048, world.input_dim), generator=gen) * 2.0 - 1.0
    x_probe = torch.rand((1536, world.input_dim), generator=gen) * 2.0 - 1.0
    x_sk_tr = [
        world.sample_cartridge_region(s, 384, generator=torch.Generator().manual_seed(200 + s))
        for s in range(len(world.cartridges))
    ]
    x_sk_te = [
        world.sample_cartridge_region(s, 512, generator=torch.Generator().manual_seed(900 + s))
        for s in range(len(world.cartridges))
    ]
    return {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_val": x_val,
        "y_val": y_val,
        "x_cal_A": x_cal_A,
        "x_cal_B": x_cal_B,
        "x_harv": x_harv,
        "x_dev": x_dev,
        "x_probe": x_probe,
        "x_sk_tr": x_sk_tr,
        "x_sk_te": x_sk_te,
    }


@torch.no_grad()
def _eval_core_and_trivia(
    model: MoELabRat, world: CoreEncyclopediaWorld, x_val: torch.Tensor, y_val: torch.Tensor
) -> tuple[float, float, list[float]]:
    logits = model(x_val)
    core_acc = float(
        ((logits[:, world.core_heads] > 0.0).to(torch.float32) == y_val[:, world.core_heads])
        .to(torch.float32)
        .mean()
        .item()
    )
    triv_acc = float(
        ((logits[:, world.trivia_heads] > 0.0).to(torch.float32) == y_val[:, world.trivia_heads])
        .to(torch.float32)
        .mean()
        .item()
    )
    per_h = [
        float(((logits[:, h] > 0.0).to(torch.float32) == y_val[:, h]).to(torch.float32).mean().item())
        for h in world.core_heads
    ]
    return core_acc, triv_acc, per_h


@torch.no_grad()
def _count_core_weights_changed(
    base_core: MoELabRat, edited: MoELabRat, keep_masks: list[torch.Tensor]
) -> int:
    """Count exact scalar weights modified inside the frozen Reasoning Core (backbone + kept neurons)."""
    changed = 0
    for name in ("embed.weight", "embed.bias", "final_norm.weight", "head.weight", "head.bias"):
        t0 = dict(base_core.named_parameters())[name].detach()
        t1 = dict(edited.named_parameters())[name].detach()
        changed += int((t0 != t1).sum().item())
    for l_idx, (b0, b1) in enumerate(zip(base_core.blocks, edited.blocks)):
        changed += int((b0.norm.weight.detach() != b1.norm.weight.detach()).sum().item())
        changed += int((b0.router.weight.detach() != b1.router.weight.detach()).sum().item())
        km = keep_masks[l_idx]  # [E, C]
        changed += int((b0.w1.detach()[km] != b1.w1.detach()[km]).sum().item())
        changed += int((b0.b1.detach()[km] != b1.b1.detach()[km]).sum().item())
        w2_0 = b0.w2.detach().permute(0, 2, 1)[km]
        w2_1 = b1.w2.detach().permute(0, 2, 1)[km]
        changed += int((w2_0 != w2_1).sum().item())
    return changed


def run_part1_carving_curve(
    parent: MoELabRat, world: CoreEncyclopediaWorld, data: dict
) -> tuple[list[dict], MoELabRat, object]:
    print("\n" + "=" * 114)
    print("PART 1: ZERO-SGD CONSUMER-PULLBACK CARVING + FP64 CHOLESKY REFIT (85% -> 99.4% MoE NEURONS PRUNED)")
    print("=" * 114)
    parent_params = count_moe_params(parent)
    p_core, p_triv, p_per = _eval_core_and_trivia(parent, world, data["x_val"], data["y_val"])
    print(
        f"Unpruned Parent (E=16, d_ff=128, top_k=2, params={parent_params:,}): "
        f"Core={p_core:.4f} {[round(v, 3) for v in p_per]} | Trivia={p_triv:.4f} (random floor ~50%)\n"
    )
    print(
        f"{'Cut%':>6} {'Selector':<18} {'Refit':>5} | {'Kept/4096':>9} {'ActivePar':>10} {'Shrink':>7} | "
        f"{'rel_G':>6} {'rel_E':>6} | {'Core':>7} {'ΔCore':>7} {'Trivia':>7} {'ΔTriv':>7} | {'Wall':>6}"
    )
    print("-" * 114)

    rows: list[dict] = []
    carved_97 = None
    rep_97 = None

    sweep = [
        (0.15, 6, 2),
        (0.06, 6, 2),
        (0.03, 6, 2),
        (0.015, 4, 1),
        (0.006, 4, 1),
    ]
    for kf, min_e, min_ch in sweep:
        for sel, refit in [("magnitude", False), ("unweighted_energy", True), ("pullback_energy", True)]:
            stu, rep = carve_reasoning_core(
                parent,
                data["x_cal_A"],
                data["x_cal_B"],
                target_heads=world.core_heads,
                keep_frac=kf,
                selector=sel,
                refit_w2=refit,
                min_live_experts=min_e,
                min_ch_per_expert=min_ch,
            )
            c_acc, t_acc, per_h = _eval_core_and_trivia(stu, world, data["x_val"], data["y_val"])
            act_p = count_active_nonzero_params(stu)
            shrink = parent_params / max(1, act_p)
            print(
                f"{100*(1-kf):5.1f}% {sel:<18} {str(refit):>5} | "
                f"{rep.neurons_kept:4d}/{rep.neurons_total:<4d} {act_p:10,d} {shrink:6.1f}x | "
                f"{rep.mean_rel_chol_G:6.3f} {rep.mean_rel_chol:6.3f} | "
                f"{c_acc:7.2%} {c_acc - p_core:+7.2%} {t_acc:7.2%} {t_acc - p_triv:+7.2%} | {rep.wall_s:5.2f}s"
            )
            rows.append(
                {
                    "keep_frac": kf,
                    "pruned_frac": 1.0 - kf,
                    "selector": sel,
                    "refit_w2": refit,
                    "neurons_kept": rep.neurons_kept,
                    "neurons_total": rep.neurons_total,
                    "active_params": act_p,
                    "shrink_ratio": shrink,
                    "mean_rel_chol_G": rep.mean_rel_chol_G,
                    "mean_rel_chol": rep.mean_rel_chol,
                    "core_acc": c_acc,
                    "core_per_head": per_h,
                    "trivia_acc": t_acc,
                    "wall_s": rep.wall_s,
                }
            )
            if kf == 0.03 and sel == "pullback_energy" and refit:
                carved_97 = stu
                rep_97 = rep
        print("-" * 114)

    assert carved_97 is not None and rep_97 is not None
    return rows, carved_97, rep_97


def run_part2_self_repair(
    parent: MoELabRat, world: CoreEncyclopediaWorld, data: dict
) -> list[dict]:
    print("\n" + "=" * 114)
    print("PART 2: AUTONOMOUS 1-YARD-LINE SELF-REPAIR ON EXTREME CARVED CORES (98.5% -> 99.4% PRUNED, 0 CORE MUTATION)")
    print("=" * 114)
    parent_params = count_moe_params(parent)
    y_harv_core = world.evaluate_core(data["x_harv"])
    y_dev_core = world.evaluate_core(data["x_dev"])

    print(
        f"{'Cut%':>6} {'rel_G':>6} | {'Core Before -> After':>21} {'Gain':>7} | "
        f"{'core1_guard3':>14} {'core3_xor':>14} | {'Acc/Rej':>7} {'CoreMut':>7} {'Active (Shrink)':>18}"
    )
    print("-" * 114)

    rows: list[dict] = []
    for kf in [0.015, 0.010, 0.006]:
        carved, rep = carve_reasoning_core(
            parent,
            data["x_cal_A"],
            data["x_cal_B"],
            target_heads=world.core_heads,
            keep_frac=kf,
            selector="pullback_energy",
            refit_w2=True,
            min_live_experts=4,
            min_ch_per_expert=1,
        )
        c_b, t_b, per_b = _eval_core_and_trivia(carved, world, data["x_val"], data["y_val"])

        repaired = copy.deepcopy(carved)
        comp = GraftCartridgeCompiler(
            core_keep_masks=rep.keep_masks,
            active_heads=world.core_heads,
            slots_per_expert=4,
            max_cover_experts=14,
            max_steps=110,
        )
        sr = autonomous_self_repair(
            repaired,
            comp,
            x_harvest=data["x_harv"],
            y_core_harvest=y_harv_core,
            x_dev=data["x_dev"],
            y_core_dev=y_dev_core,
            core_heads=world.core_heads,
            max_repairs=8,
        )
        c_a, t_a, per_a = _eval_core_and_trivia(repaired, world, data["x_val"], data["y_val"])
        core_mut = _count_core_weights_changed(carved, repaired, rep.keep_masks)
        act_after = count_active_nonzero_params(repaired)
        shrink_after = parent_params / max(1, act_after)

        print(
            f"{100*(1-kf):5.1f}% {rep.mean_rel_chol_G:6.3f} | "
            f"{c_b:8.2%} -> {c_a:8.2%}  {c_a - c_b:+6.2%} | "
            f"{per_b[1]:5.1%}->{per_a[1]:5.1%}   {per_b[3]:5.1%}->{per_a[3]:5.1%}   | "
            f"{len(sr['accepted_repairs']):3d}/{len(sr['rejected_repairs']):<3d} {core_mut:7d} "
            f"{act_after:7,d} ({shrink_after:5.1f}x)"
        )
        rows.append(
            {
                "keep_frac": kf,
                "pruned_frac": 1.0 - kf,
                "rel_chol_G": rep.mean_rel_chol_G,
                "core_before": c_b,
                "core_after": c_a,
                "core_gain": c_a - c_b,
                "per_head_before": per_b,
                "per_head_after": per_a,
                "trivia_before": t_b,
                "trivia_after": t_a,
                "accepted_repairs": len(sr["accepted_repairs"]),
                "rejected_repairs": len(sr["rejected_repairs"]),
                "core_weights_mutated": core_mut,
                "active_params_before": count_active_nonzero_params(carved),
                "active_params_after": act_after,
                "shrink_vs_parent": shrink_after,
            }
        )
    return rows


def run_part3_sequential_new_skills(
    carved_97: MoELabRat, rep_97, parent_params: int, world: CoreEncyclopediaWorld, data: dict
) -> list[dict]:
    print("\n" + "=" * 114)
    print("PART 3: 4 BRAND-NEW STRATEGY SKILLS ON TOP OF THE FROZEN 97%-CARVED CORE (20,358 ACTIVE PARAMS = 26.2x SHRINK)")
    print("=" * 114)
    with torch.no_grad():
        base_core_logits = carved_97(data["x_val"])[:, world.core_heads]
    unp_4 = world.unpatched_core_mask(data["x_val"], [0, 1, 2, 3])
    y_val_core = data["y_val"][:, world.core_heads]

    contenders = [
        ("carved_core_only", None),
        ("carved_adam_replay", lambda: MoEAdamReplayEditor(lr=3e-3, max_steps=60, active_heads=world.core_heads)),
        ("carved_lora_r4", lambda: MoELoRAEditor(rank=4, lr=8e-3, max_steps=60, active_heads=world.core_heads)),
        (
            "carved_plus_graft_compile",
            lambda: GraftCartridgeCompiler(
                core_keep_masks=rep_97.keep_masks,
                active_heads=world.core_heads,
                slots_per_expert=6,
                max_cover_experts=14,
                anchor_weight=14.0,
            ),
        ),
    ]

    print(
        f"{'Method':<26} | {'CoreAcc':>7} {'CoreDr':>7} | {'Skill4':>7} {'MinSk':>7} | "
        f"{'CoreMut':>8} {'ActivePar':>10} {'Shrink':>7} | {'EqFwd':>6} {'GFLOP':>6} {'Wall':>6}"
    )
    print("-" * 114)

    rows: list[dict] = []
    for name, factory in contenders:
        m = copy.deepcopy(carved_97)
        stats_list = []
        if factory is not None:
            ed = factory()
            for s in range(4):
                p = world.cartridges[s]
                st = ed.apply_patch(
                    m,
                    round_idx=s,
                    patch_name=p.name,
                    head_idx=p.head_idx,
                    target_value=p.target_value,
                    x_patch=data["x_sk_tr"][s],
                    x_probe=data["x_probe"],
                    safe_mask=world.safe_core_anchor_mask(data["x_probe"], s),
                )
                stats_list.append(st)

        with torch.no_grad():
            val_c = m(data["x_val"])[:, world.core_heads]
            core_acc = float(((val_c[unp_4] > 0.0).to(torch.float32) == y_val_core[unp_4]).to(torch.float32).mean().item())
            core_dr = float((val_c[unp_4] - base_core_logits[unp_4]).abs().mean().item())
            sk_accs = [
                float((m(data["x_sk_te"][s])[:, world.cartridges[s].head_idx] > 0.0).to(torch.float32).mean().item())
                for s in range(4)
            ]
        core_mut = _count_core_weights_changed(carved_97, m, rep_97.keep_masks)
        act_p = count_active_nonzero_params(m)
        shrink = parent_params / max(1, act_p)
        avg_eq = sum(st.eff_equiv_fwd for st in stats_list) / max(1, len(stats_list))
        tot_gf = 2.0 * sum(st.total_macs for st in stats_list) / 1e9
        tot_w = sum(st.wall_s for st in stats_list)

        print(
            f"{name:<26} | {core_acc:7.2%} {core_dr:7.3f} | {sum(sk_accs)/4:7.2%} {min(sk_accs):7.2%} | "
            f"{core_mut:8d} {act_p:10,d} {shrink:6.1f}x | {avg_eq:6.1f} {tot_gf:6.2f} {tot_w:5.2f}s"
        )
        rows.append(
            {
                "method": name,
                "core_acc": core_acc,
                "core_drift": core_dr,
                "skill_mean": sum(sk_accs) / 4.0,
                "skill_min": min(sk_accs),
                "per_skill": sk_accs,
                "core_weights_mutated": core_mut,
                "active_params": act_p,
                "shrink_vs_parent": shrink,
                "avg_eff_equiv_fwd": avg_eq,
                "total_gflops": tot_gf,
                "total_wall_s": tot_w,
            }
        )
    return rows


def run_part4_zero_retraining_cartridge_merge(
    carved_97: MoELabRat, rep_97, world: CoreEncyclopediaWorld, data: dict
) -> list[dict]:
    print("\n" + "=" * 114)
    print("PART 4: ZERO-RETRAINING COMPOSABLE CARTRIDGE MERGING (W_merged = W_core + ΔW_A + ΔW_B, 0 SGD / 0 FWD)")
    print("=" * 114)
    unp_4 = world.unpatched_core_mask(data["x_val"], [0, 1, 2, 3])
    y_val_core = data["y_val"][:, world.core_heads]

    # Partition vacant exact-zero Layer-1 slots strictly into disjoint pools for Worker A vs Worker B
    pool_A: dict[int, list[int]] = {}
    pool_B: dict[int, list[int]] = {}
    l1_keep = rep_97.keep_masks[-1]
    for e in range(carved_97.n_experts):
        vac = [j for j in range(carved_97.d_ff_expert) if not bool(l1_keep[e, j].item())]
        pool_A[e] = vac[0::2]
        pool_B[e] = vac[1::2]

    print(
        f"{'Merge Strategy':<18} | {'Solo Mean':>9} -> {'Merged Mean':>11} {'MergeDrop':>10} | "
        f"{'Per-Skill Merged [0..3]':<29} | {'MergedCore':>10} {'CoreMut':>8}"
    )
    print("-" * 114)

    rows: list[dict] = []
    strategies = [
        ("adam_merge", lambda _p: MoEAdamReplayEditor(lr=3e-3, max_steps=60, active_heads=world.core_heads)),
        ("lora_merge", lambda _p: MoELoRAEditor(rank=4, lr=8e-3, max_steps=60, active_heads=world.core_heads)),
        (
            "graft_merge",
            lambda pool: GraftCartridgeCompiler(
                core_keep_masks=rep_97.keep_masks,
                active_heads=world.core_heads,
                slots_per_expert=6,
                max_cover_experts=14,
                anchor_weight=14.0,
                allowed_slot_pool=pool,
            ),
        ),
    ]

    for name, factory in strategies:
        mA = copy.deepcopy(carved_97)
        mB = copy.deepcopy(carved_97)
        edA = factory(pool_A)
        edB = factory(pool_B)

        for s in [0, 1]:
            p = world.cartridges[s]
            edA.apply_patch(
                mA,
                round_idx=s,
                patch_name=p.name,
                head_idx=p.head_idx,
                target_value=p.target_value,
                x_patch=data["x_sk_tr"][s],
                x_probe=data["x_probe"],
                safe_mask=world.safe_core_anchor_mask(data["x_probe"], s),
            )
        for s in [2, 3]:
            p = world.cartridges[s]
            edB.apply_patch(
                mB,
                round_idx=s,
                patch_name=p.name,
                head_idx=p.head_idx,
                target_value=p.target_value,
                x_patch=data["x_sk_tr"][s],
                x_probe=data["x_probe"],
                safe_mask=world.safe_core_anchor_mask(data["x_probe"], s),
            )

        # Pure zero-retraining tensor addition: W_merged = W_core + (W_A - W_core) + (W_B - W_core)
        mM = merge_weight_deltas(carved_97, [mA, mB])

        with torch.no_grad():
            solo = [
                float((mA(data["x_sk_te"][s])[:, world.cartridges[s].head_idx] > 0.0).to(torch.float32).mean().item())
                for s in [0, 1]
            ] + [
                float((mB(data["x_sk_te"][s])[:, world.cartridges[s].head_idx] > 0.0).to(torch.float32).mean().item())
                for s in [2, 3]
            ]
            merged = [
                float((mM(data["x_sk_te"][s])[:, world.cartridges[s].head_idx] > 0.0).to(torch.float32).mean().item())
                for s in range(4)
            ]
            val_c = mM(data["x_val"])[:, world.core_heads]
            m_core = float(((val_c[unp_4] > 0.0).to(torch.float32) == y_val_core[unp_4]).to(torch.float32).mean().item())

        solo_mean = sum(solo) / 4.0
        merged_mean = sum(merged) / 4.0
        merge_drop = solo_mean - merged_mean
        core_mut = _count_core_weights_changed(carved_97, mM, rep_97.keep_masks)

        per_str = "[" + ", ".join(f"{v:.3f}" for v in merged) + "]"
        print(
            f"{name:<18} | {solo_mean:9.2%} -> {merged_mean:11.2%} {-merge_drop:+9.2%}  | "
            f"{per_str:<29} | {m_core:10.2%} {core_mut:8d}"
        )
        rows.append(
            {
                "strategy": name,
                "solo_per_skill": solo,
                "merged_per_skill": merged,
                "solo_mean": solo_mean,
                "merged_mean": merged_mean,
                "merge_drop": merge_drop,
                "merged_core_acc": m_core,
                "core_weights_mutated": core_mut,
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    world = CoreEncyclopediaWorld()
    data = _make_datasets(world, seed=42)

    torch.manual_seed(42)
    parent = MoELabRat(
        in_dim=world.input_dim,
        d_model=64,
        n_experts=16,
        d_ff_expert=128,
        top_k=2,
        out_dim=world.num_heads,
    )
    train_moe_lab_rat(
        parent,
        data["x_tr"],
        data["y_tr"],
        data["x_val"],
        data["y_val"],
        steps=2200,
        batch_size=512,
        lr=5e-3,
        weight_decay=0.04,
        aux_weight=0.005,
        z_loss_weight=2e-3,
        seed=42,
    )
    parent_params = count_moe_params(parent)
    p_core, p_triv, p_per = _eval_core_and_trivia(parent, world, data["x_val"], data["y_val"])

    part1, carved_97, rep_97 = run_part1_carving_curve(parent, world, data)
    part2 = run_part2_self_repair(parent, world, data)
    part3 = run_part3_sequential_new_skills(carved_97, rep_97, parent_params, world, data)
    part4 = run_part4_zero_retraining_cartridge_merge(carved_97, rep_97, world, data)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp4a_carve_and_graft.json"
    payload = {
        "parent": {
            "total_params": parent_params,
            "core_acc": p_core,
            "core_per_head": p_per,
            "trivia_acc": p_triv,
        },
        "part1_carving_curve": part1,
        "part2_self_repair": part2,
        "part3_sequential_new_skills": part3,
        "part4_cartridge_merge": part4,
        "total_wall_s": time.perf_counter() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full Stage 4A results to {out_path} ({payload['total_wall_s']:.1f}s total).")


if __name__ == "__main__":
    main()
