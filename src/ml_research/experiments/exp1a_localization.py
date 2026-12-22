"""Experiment 1A: Fast Causal Activation Localization Search Benchmark.

Compares 6 localization algorithms across two controlled capacity regimes on the
exact same 12-rule synthetic world:
  - Regime A (Spare / Dead-Slot): d_model=48, d_ff=256 x 2 layers (512 neurons)
  - Regime B (Squeezed / Superposed): d_model=12, d_ff=32 x 2 layers (64 neurons)

Usage:
    uv run python -m ml_research.experiments.exp1a_localization
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml_research.localization import (
    CausalOracle,
    SearchResult,
    brute_force_search,
    gradient_eap_search,
    hierarchical_group_search,
    hybrid_eap_refine_search,
    hybrid_grad_group_search,
    subspace_directional_search,
)
from ml_research.models import ModelConfig, train_lab_rat
from ml_research.worlds import MultiRuleWorld


REGIMES: list[ModelConfig] = [
    ModelConfig(
        name="regime_a_spare",
        d_model=48,
        d_ff=256,
        n_layers=2,
        lr=3e-3,
        weight_decay=0.15,
        l1_act_coeff=8e-3,
        train_steps=3500,
        batch_size=512,
        seed=42,
    ),
    ModelConfig(
        name="regime_b_superposed",
        d_model=16,
        d_ff=48,
        n_layers=2,
        lr=4e-3,
        weight_decay=0.002,
        l1_act_coeff=0.0,
        train_steps=6000,
        batch_size=512,
        seed=42,
    ),
]


def run_regime(
    world: MultiRuleWorld,
    cfg: ModelConfig,
    *,
    n_pairs: int = 512,
    n_val: int = 4096,
    target_recovery: float = 0.90,
    device: str = "cpu",
) -> dict:
    t0 = time.perf_counter()
    model, train_metrics = train_lab_rat(world, cfg, device=device)
    train_sec = time.perf_counter() - t0

    probe_gen = torch.Generator().manual_seed(cfg.seed + 10_000)
    x_val, y_val = world.sample(n_val, generator=probe_gen, device=device)
    audit = model.audit_dead_neurons(x_val)

    print(f"\n{'=' * 88}")
    print(
        f"REGIME: {cfg.name}  "
        f"(d_model={cfg.d_model}, d_ff={cfg.d_ff}x{cfg.n_layers} = {model.total_ffn_neurons} neurons, "
        f"trained in {train_sec:.2f}s)"
    )
    print(
        f"  Val Acc: mean={train_metrics['mean_acc']*100:.2f}%, "
        f"min_rule={train_metrics['min_rule_acc']*100:.2f}%, "
        f"loss={train_metrics['val_loss']:.4f}"
    )
    print(
        f"  Dead Neuron Audit ({audit.total_neurons} total): "
        f"exact_act_dead={audit.exact_act_dead} ({audit.exact_act_dead/audit.total_neurons*100:.1f}%, per-layer={audit.per_layer_exact_dead}), "
        f"near_dead={audit.near_act_dead}, "
        f"w2_small={audit.w2_small_norm}, "
        f"sim_mxfp4_zeroed={audit.mxfp4_zeroed_w2_cols} (per-layer={audit.per_layer_mxfp4_zeroed})"
    )

    all_results: list[SearchResult] = []
    pair_gen = torch.Generator().manual_seed(cfg.seed + 20_000)

    for rule_idx in range(world.num_rules):
        x_clean, x_corrupt = world.sample_counterfactual_pairs(
            rule_idx, n_pairs=n_pairs, min_margin=0.08, generator=pair_gen, device=device
        )
        oracle = CausalOracle(model, world, rule_idx, x_clean, x_corrupt, x_val, y_val)

        runners = [
            lambda o: brute_force_search(o, target_recovery=target_recovery),
            lambda o: gradient_eap_search(o, target_recovery=target_recovery, symmetric=False),
            lambda o: gradient_eap_search(o, target_recovery=target_recovery, symmetric=True),
            lambda o: hierarchical_group_search(o, target_recovery=target_recovery),
            lambda o: hybrid_grad_group_search(o, target_recovery=target_recovery),
            lambda o: hybrid_eap_refine_search(o, target_recovery=target_recovery),
            lambda o: subspace_directional_search(o, target_recovery=target_recovery),
        ]
        for fn in runners:
            all_results.append(fn(oracle))

    # Aggregate summary by method.
    methods = [
        "brute_force",
        "grad_eap_1pt",
        "grad_eap_sym",
        "group_testing",
        "hybrid_grad_group",
        "hybrid_eap_refine",
        "subspace_grad_svd",
    ]
    print(
        f"\n  {'Method':<19} | {'EqFwd':>7} | {'Fwd/Bwd':>9} | {'Dim':>6} | "
        f"{'Rec':>6} | {'Flip%':>6} | {'ValDrop':>7} | {'DisjDrift':>9}"
    )
    print(f"  {'-' * 84}")

    summary_by_method: dict[str, dict[str, float]] = {}
    for m in methods:
        rows = [r for r in all_results if r.method == m]
        eq_fwd = float(np.mean([r.equiv_fwd for r in rows]))
        n_fwd = float(np.mean([r.n_fwd for r in rows]))
        n_bwd = float(np.mean([r.n_bwd for r in rows]))
        dim = float(np.mean([r.circuit_dim for r in rows]))
        rec = float(np.mean([r.metrics.recovery for r in rows]))
        flip = float(np.mean([r.metrics.flip_acc for r in rows])) * 100.0
        vdrop = float(np.mean([r.metrics.target_val_drop for r in rows])) * 100.0
        ddrift = float(np.mean([r.metrics.disjoint_val_drift for r in rows]))
        summary_by_method[m] = {
            "mean_equiv_fwd": eq_fwd,
            "mean_fwd": n_fwd,
            "mean_bwd": n_bwd,
            "mean_circuit_dim": dim,
            "mean_recovery": rec,
            "mean_flip_acc_pct": flip,
            "mean_target_val_drop_pct": vdrop,
            "mean_disjoint_val_drift": ddrift,
        }
        print(
            f"  {m:<19} | {eq_fwd:7.1f} | {n_fwd:5.1f}/{n_bwd:<3.1f} | {dim:6.1f} | "
            f"{rec:6.3f} | {flip:5.1f}% | {vdrop:6.1f}% | {ddrift:9.4f}"
        )

    # Polysemanticity audit: across rules, how many distinct rules use each neuron in hybrid_eap_refine?
    neuron_rule_counts = np.zeros(model.total_ffn_neurons, dtype=int)
    for r in all_results:
        if r.method == "hybrid_eap_refine":
            for idx in r.selected_indices:
                neuron_rule_counts[idx] += 1
    used = neuron_rule_counts[neuron_rule_counts > 0]
    poly_frac = float((used > 1).mean()) if len(used) > 0 else 0.0
    mean_rules_per_used = float(used.mean()) if len(used) > 0 else 0.0
    print(
        f"\n  Polysemanticity (hybrid_eap_refine circuits): "
        f"{len(used)}/{model.total_ffn_neurons} neurons used across 12 rules, "
        f"{poly_frac*100:.1f}% shared by >=2 rules (mean {mean_rules_per_used:.2f} rules/used neuron)"
    )

    # Compact per-rule highlight across all methods
    print(
        f"\n  Per-Rule Circuit Dim (and EqFwd): "
        f"[brute | eap1 | eapS | grp | hGrp | hRef | sub]"
    )
    for rule_idx, rule in enumerate(world.rules):
        by_m = {r.method: r for r in all_results if r.rule_idx == rule_idx}
        acc = train_metrics[f"acc/{rule.name}"] * 100.0
        parts = [
            f"{by_m[m].circuit_dim:>3}({by_m[m].equiv_fwd:>3})"
            for m in methods
        ]
        print(
            f"    {rule.name:<14} ({acc:5.1f}%) : "
            + " | ".join(parts)
            + f"  | ddrift ref={by_m['hybrid_eap_refine'].metrics.disjoint_val_drift:.3f} vs sub={by_m['subspace_grad_svd'].metrics.disjoint_val_drift:.3f}"
        )

    return {
        "config": asdict(cfg),
        "train_sec": train_sec,
        "train_metrics": train_metrics,
        "dead_neuron_audit": asdict(audit),
        "polysemanticity": {
            "used_neurons": int(len(used)),
            "total_neurons": model.total_ffn_neurons,
            "shared_fraction": poly_frac,
            "mean_rules_per_used_neuron": mean_rules_per_used,
        },
        "summary_by_method": summary_by_method,
        "per_rule_results": [asdict(r) for r in all_results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1A: Fast Causal Localization")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu, mps, cuda)")
    parser.add_argument("--n-pairs", type=int, default=512, help="Counterfactual pairs per rule")
    parser.add_argument("--target-recovery", type=float, default=0.90)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/exp1a_localization.json"),
        help="Path to write JSON results",
    )
    args = parser.parse_args()

    world = MultiRuleWorld()
    output = {
        "experiment": "exp1a_localization",
        "target_recovery": args.target_recovery,
        "n_pairs": args.n_pairs,
        "regimes": {},
    }

    for cfg in REGIMES:
        output["regimes"][cfg.name] = run_regime(
            world,
            cfg,
            n_pairs=args.n_pairs,
            target_recovery=args.target_recovery,
            device=args.device,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2))
    print(f"\nSaved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
