"""Stage 2A: Controlled Recurrent GRU Lab Rat #2 (Exp 2A Localization + Exp 2B Editing).

Mirrors 274bot's RLG3 architecture (Linear -> LayerNorm -> Tanh -> GRUCell -> Linear ->
LayerNorm -> Tanh -> Head) on the 16-tick Temporal Combat-Lite World, testing:
  - Exp 2A: Temporal causal localization across reactive + multi-tick memory rules (H=128).
  - Exp 2B: 6-round sequential reactive & stateful temporal editing showdown comparing
            gru_adam_no_replay, gru_adam_replay, gru_lora_r4, and fast_gru_slot (automated
            bias-folding + recurrent isolation + anti-symmetric LayerNorm pairs + exact
            cached Mini-GRU BPTT) at BOTH H=128 and RLG3-scale H=256!

Usage:
    uv run python -m ml_research.experiments.exp2a_gru_lab_rat
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml_research.editing.gru_editors import (
    FastGruSlotEditor,
    GruAdamEditor,
    GruLoRAEditor,
)
from ml_research.localization.gru_localization import (
    GruCausalOracle,
    gru_brute_force_search,
    gru_eap_search,
    gru_hybrid_eap_refine_search,
    gru_subspace_search,
)
from ml_research.models import GruConfig, RLG3StyleGRU, train_gru_lab_rat
from ml_research.worlds import TemporalCombatWorld


@torch.no_grad()
def evaluate_gru_state(
    model: RLG3StyleGRU,
    world: TemporalCombatWorld,
    *,
    active_rounds: int,
    x_val_base: torch.Tensor,
    y_val_base: torch.Tensor,
    base_ref_logits: torch.Tensor,
    patch_val_sets: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict:
    logits_base = model(x_val_base)
    unpatched_mask = world.unpatched_base_mask(x_val_base, active_rounds)
    base_correct = ((logits_base > 0.0) == (y_val_base > 0.5))[unpatched_mask]
    base_acc = float(base_correct.to(torch.float32).mean().item())

    abs_drift = (logits_base - base_ref_logits).abs()[unpatched_mask]
    base_mean_drift = float(abs_drift.mean().item())
    base_p99_drift = float(torch.quantile(abs_drift, 0.99).item())

    per_patch_acc: list[float] = []
    for p_idx in range(active_rounds):
        patch = world.patches[p_idx]
        x_pv, m_pv = patch_val_sets[p_idx]
        lp = model(x_pv)
        vals = lp[:, :, patch.head_idx][m_pv]
        per_patch_acc.append(float((vals > 0.0).to(torch.float32).mean().item()))

    return {
        "new_patch_acc": per_patch_acc[-1] if per_patch_acc else 0.0,
        "mean_all_patches_acc": float(np.mean(per_patch_acc)) if per_patch_acc else 0.0,
        "min_patch_acc": float(np.min(per_patch_acc)) if per_patch_acc else 0.0,
        "base_acc": base_acc,
        "base_mean_drift": base_mean_drift,
        "base_p99_drift": base_p99_drift,
        "per_patch_acc": per_patch_acc,
    }


def run_exp2a_localization(
    world: TemporalCombatWorld,
    model: RLG3StyleGRU,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    n_pairs: int = 128,
    target_recovery: float = 0.90,
    device: str = "cpu",
) -> dict:
    print(f"\n{'=' * 96}")
    print(
        f"EXP 2A — TEMPORAL CAUSAL LOCALIZATION ON RLG3-STYLE GRU "
        f"(H={model.hidden_dim}, T={world.seq_len}, target_rec={target_recovery})"
    )
    pair_gen = torch.Generator().manual_seed(80_000)
    results = []
    for r_idx in range(world.num_heads):
        xc, xr, t_eval = world.sample_counterfactual_episodes(
            r_idx, n_pairs=n_pairs, generator=pair_gen, device=device
        )
        oracle = GruCausalOracle(model, world, r_idx, xc, xr, t_eval, x_val, y_val)
        for fn in (
            lambda o: gru_brute_force_search(o, target_recovery=target_recovery),
            lambda o: gru_eap_search(o, target_recovery=target_recovery, symmetric=False),
            lambda o: gru_eap_search(o, target_recovery=target_recovery, symmetric=True),
            lambda o: gru_hybrid_eap_refine_search(o, target_recovery=target_recovery),
            lambda o: gru_subspace_search(o, target_recovery=target_recovery),
        ):
            results.append(fn(oracle))

    methods = [
        "brute_force",
        "grad_eap_1pt",
        "grad_eap_sym",
        "hybrid_eap_refine",
        "subspace_grad_svd",
    ]
    print(
        f"  {'Method':<19} | {'EqFwd':>7} | {'Fwd/Bwd':>9} | {'Dim':>6} | "
        f"{'Rec':>6} | {'Flip%':>6} | {'ValDrop':>7} | {'DisjDrift':>9}"
    )
    print(f"  {'-' * 86}")
    summary = {}
    for m in methods:
        rows = [r for r in results if r.method == m]
        s = {
            "mean_equiv_fwd": float(np.mean([r.equiv_fwd for r in rows])),
            "mean_fwd": float(np.mean([r.n_fwd for r in rows])),
            "mean_bwd": float(np.mean([r.n_bwd for r in rows])),
            "mean_dim": float(np.mean([r.circuit_dim for r in rows])),
            "mean_rec": float(np.mean([r.metrics.recovery for r in rows])),
            "mean_flip_pct": float(np.mean([r.metrics.flip_acc for r in rows])) * 100.0,
            "mean_val_drop_pct": float(np.mean([r.metrics.target_val_drop for r in rows])) * 100.0,
            "mean_disjoint_drift": float(np.mean([r.metrics.disjoint_val_drift for r in rows])),
        }
        summary[m] = s
        print(
            f"  {m:<19} | {s['mean_equiv_fwd']:7.1f} | {s['mean_fwd']:5.1f}/{s['mean_bwd']:<3.1f} | "
            f"{s['mean_dim']:6.1f} | {s['mean_rec']:6.3f} | {s['mean_flip_pct']:5.1f}% | "
            f"{s['mean_val_drop_pct']:6.1f}% | {s['mean_disjoint_drift']:9.4f}"
        )

    print("\n  Per-Rule Dim (EqFwd) [brute | eap1 | eapS | hRef | sub]:")
    for r_idx, rule in enumerate(world.base_rules):
        by_m = {r.method: r for r in results if r.rule_idx == r_idx}
        parts = [f"{by_m[m].circuit_dim:>3}({by_m[m].equiv_fwd:>3})" for m in methods]
        print(
            f"    {rule.name:<18} ({rule.kind:<8}) : "
            + " | ".join(parts)
            + f"  | ddrift ref={by_m['hybrid_eap_refine'].metrics.disjoint_val_drift:.3f} vs sub={by_m['subspace_grad_svd'].metrics.disjoint_val_drift:.3f}"
        )

    return {"summary": summary, "per_rule": [asdict(r) for r in results]}


def run_exp2b_editing(
    world: TemporalCombatWorld,
    base_model: RLG3StyleGRU,
    *,
    n_patch_train_eps: int = 96,
    n_patch_val_eps: int = 192,
    n_probe_eps: int = 192,
    n_val_base_eps: int = 384,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    h = base_model.hidden_dim
    gen = torch.Generator().manual_seed(90_000 + seed + h)
    x_probe, _ = world.sample_episodes(n_probe_eps, generator=gen, device=device)
    x_val_base, y_val_base = world.sample_episodes(n_val_base_eps, generator=gen, device=device)
    patch_train_sets = [
        world.sample_patch_episodes(i, n_patch_train_eps, generator=gen, device=device)
        for i in range(world.num_patches)
    ]
    patch_val_sets = [
        world.sample_patch_episodes(i, n_patch_val_eps, generator=gen, device=device)
        for i in range(world.num_patches)
    ]

    with torch.no_grad():
        base_ref_logits = base_model(x_val_base)
        audit = base_model.audit_dormancy(x_probe)
        pre_accs = [
            float(
                (base_model(xv)[:, :, world.patches[i].head_idx][mv] > 0.0)
                .to(torch.float32)
                .mean()
                .item()
            )
            for i, (xv, mv) in enumerate(patch_val_sets)
        ]

    print(f"\n{'=' * 102}")
    print(
        f"EXP 2B — 6-ROUND REACTIVE + TEMPORAL GRU EDITING SHOWDOWN (H={h}, T={world.seq_len})"
    )
    print(
        f"  Pre-patch acc on 6 override slices: mean={np.mean(pre_accs)*100:.2f}% (max={np.max(pre_accs)*100:.2f}%) | "
        f"Dormancy: gru_std<0.05={audit.dormant_gru_units}/{h}, near_zero={audit.near_zero_gru_units}, "
        f"actor_std<0.15={audit.low_var_actor_units}/{h}"
    )
    print(
        f"  {'Editor':<19} | {'All6%':>6} | {'MinP%':>6} | {'Base%':>6} | {'Drift':>6} | "
        f"{'EffEqF':>7} | {'GFLOPs':>7} | {'Wall(s)':>7} | {'FLOP x':>6} | {'%W/R':>5}"
    )
    print(f"  {'-' * 100}")

    editors = [
        GruAdamEditor(use_replay=False),
        GruAdamEditor(use_replay=True),
        GruLoRAEditor(rank=4),
        FastGruSlotEditor(enc_pairs=3, gru_slots=6, actor_pairs=2),
    ]

    results: dict[str, dict] = {}
    for ed in editors:
        model = copy.deepcopy(base_model)
        tot_macs = 0.0
        tot_eqf = 0.0
        w_pcts: list[float] = []
        rounds_log = []
        t0 = time.perf_counter()
        for r_idx, patch in enumerate(world.patches):
            xp_tr, pm_tr = patch_train_sets[r_idx]
            safe_mask = world.safe_anchor_mask(x_probe, r_idx)
            st = ed.apply_patch(
                model,
                round_idx=r_idx,
                patch_name=patch.name,
                head_idx=patch.head_idx,
                target_value=patch.target_value,
                x_patch=xp_tr,
                patch_mask=pm_tr,
                x_probe=x_probe,
                safe_mask=safe_mask,
            )
            ev = evaluate_gru_state(
                model,
                world,
                active_rounds=r_idx + 1,
                x_val_base=x_val_base,
                y_val_base=y_val_base,
                base_ref_logits=base_ref_logits,
                patch_val_sets=patch_val_sets,
            )
            tot_macs += st.total_macs
            tot_eqf += st.eff_equiv_fwd
            w_pcts.append(st.params_touched / st.total_params * 100.0)
            rounds_log.append({"stats": asdict(st), "eval": ev})
        wall_sec = time.perf_counter() - t0
        results[ed.name] = {
            "wall_sec": wall_sec,
            "total_gflops": (2.0 * tot_macs) / 1e9,
            "total_eff_eqf": tot_eqf,
            "mean_params_pct": float(np.mean(w_pcts)),
            "final_eval": rounds_log[-1]["eval"],
            "rounds": rounds_log,
        }

    adam_gf = results["gru_adam_replay"]["total_gflops"]
    for ed in editors:
        r = results[ed.name]
        ev = r["final_eval"]
        fx = adam_gf / max(1e-9, r["total_gflops"])
        print(
            f"  {ed.name:<19} | {ev['mean_all_patches_acc']*100:5.1f}% | "
            f"{ev['min_patch_acc']*100:5.1f}% | {ev['base_acc']*100:5.2f}% | "
            f"{ev['base_mean_drift']:6.3f} | {r['total_eff_eqf']:7.1f} | "
            f"{r['total_gflops']:7.2f} | {r['wall_sec']:6.2f}s | {fx:5.1f}x | {r['mean_params_pct']:4.1f}%"
        )

    print("\n  Per-Patch Final Held-Out Accuracy [p0_eat | p1_pois1t | p2_cd2t | p3_frz1t | p4_spec | p5_ppot1t]:")
    for ed in editors:
        accs = [f"{a*100:5.1f}%" for a in results[ed.name]["final_eval"]["per_patch_acc"]]
        print(f"    {ed.name:<19} : " + " | ".join(accs))

    return {
        "hidden_dim": h,
        "dormancy_audit": asdict(audit),
        "pre_patch_accs": pre_accs,
        "methods": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2A: Controlled Recurrent GRU Lab Rat #2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/exp2a_gru_lab_rat.json"),
    )
    args = parser.parse_args()

    world = TemporalCombatWorld(seq_len=16)

    # 1. Train H=128 Lab Rat for BOTH Exp 2A (Localization) and Exp 2B (Editing).
    cfg128 = GruConfig(
        name="gru_h128",
        hidden_dim=128,
        lr=3e-3,
        weight_decay=0.06,
        h_l1_coeff=5e-3,
        train_steps=1600,
        batch_size=128,
        seed=42,
    )
    t0 = time.perf_counter()
    model128, tm128 = train_gru_lab_rat(world, cfg128, device=args.device)
    print(
        f"Trained gru_h128 in {time.perf_counter()-t0:.1f}s: "
        f"mean_acc={tm128['mean_acc']*100:.2f}%, min_rule={tm128['min_rule_acc']*100:.2f}%"
    )
    val_gen = torch.Generator().manual_seed(77_777)
    x_val, y_val = world.sample_episodes(256, generator=val_gen, device=args.device)

    exp2a_res = run_exp2a_localization(world, model128, x_val, y_val, device=args.device)
    exp2b_128 = run_exp2b_editing(world, model128, seed=42, device=args.device)

    # 2. Train RLG3-scale H=256 Lab Rat to test exact 274bot width scaling!
    cfg256 = GruConfig(
        name="gru_h256",
        hidden_dim=256,
        lr=2.5e-3,
        weight_decay=0.06,
        h_l1_coeff=5e-3,
        train_steps=1500,
        batch_size=128,
        seed=42,
    )
    t1 = time.perf_counter()
    model256, tm256 = train_gru_lab_rat(world, cfg256, device=args.device)
    print(
        f"\nTrained gru_h256 (RLG3 width!) in {time.perf_counter()-t1:.1f}s: "
        f"mean_acc={tm256['mean_acc']*100:.2f}%, min_rule={tm256['min_rule_acc']*100:.2f}%"
    )
    exp2b_256 = run_exp2b_editing(world, model256, seed=42, device=args.device)

    out = {
        "experiment": "exp2a_gru_lab_rat",
        "h128_train_metrics": tm128,
        "exp2a_localization_h128": exp2a_res,
        "exp2b_editing_h128": exp2b_128,
        "h256_train_metrics": tm256,
        "exp2b_editing_h256": exp2b_256,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
