"""Experiment 1B: 10-Round Sequential Weight-Space Editing vs. Fine-Tuning Showdown.

Trains a base Lab Rat on 8 rules spanning all 16 inputs in two capacity regimes:
  - Regime A (Spare / Idle-Slot): d_model=48, d_ff=256x2 = 512 neurons
  - Regime B (Squeezed / Superposed): d_model=16, d_ff=48x2 = 96 neurons

Then sequentially applies 10 localized corner-case override patches (including two
rounds that revisit Heads 0 and 1 on disjoint quadrants) and compares 6 editors:
  1. adam_no_replay    - Naive full AdamW fine-tuning (catastrophic forgetting floor)
  2. adam_replay       - Full AdamW fine-tuning + preserved-behavior probe anchor
  3. lora_r4_replay    - Rank-4 LoRA adapters merged after each round + probe anchor
  4. slot_compile      - Dead/idle-slot localization + analytical wakeup + silent-on-probe ReLU^2
  5. nullspace_ogd     - Growing orthonormal Jacobian/gradient nullspace projection
  6. hybrid_slot_ogd   - Auto-routes to dead/idle slots when available, NullspaceOGD when full

Usage:
    uv run python -m ml_research.experiments.exp1b_weight_edit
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

from ml_research.editing import (
    FullAdamEditor,
    HybridSlotNullspaceEditor,
    LoRAEditor,
    NullspaceOGDEditor,
    SlotCompileEditor,
)
from ml_research.models import CappedReLU2MLP, ModelConfig, train_lab_rat
from ml_research.worlds import SequentialPatchWorld


REGIMES_1B: list[ModelConfig] = [
    ModelConfig(
        name="regime_a_spare",
        input_dim=16,
        output_dim=8,
        d_model=48,
        d_ff=256,
        n_layers=2,
        lr=3e-3,
        weight_decay=0.15,
        l1_act_coeff=8e-3,
        train_steps=3000,
        batch_size=512,
        seed=42,
    ),
    ModelConfig(
        name="regime_b_superposed",
        input_dim=16,
        output_dim=8,
        d_model=16,
        d_ff=48,
        n_layers=2,
        lr=4e-3,
        weight_decay=0.002,
        l1_act_coeff=0.0,
        train_steps=5000,
        batch_size=512,
        seed=42,
    ),
]


@torch.no_grad()
def evaluate_state(
    model: CappedReLU2MLP,
    world: SequentialPatchWorld,
    *,
    active_rounds: int,
    x_val_base: torch.Tensor,
    y_val_base: torch.Tensor,
    base_ref_logits: torch.Tensor,
    patch_val_sets: list[torch.Tensor],
) -> dict[str, float]:
    """Evaluate strictly held-out generalization, retention, and collateral logit drift."""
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
        x_pv = patch_val_sets[p_idx]
        lp = model(x_pv)
        acc = float((lp[:, patch.head_idx] > 0.0).to(torch.float32).mean().item())
        per_patch_acc.append(acc)

    return {
        "new_patch_acc": per_patch_acc[-1] if per_patch_acc else 0.0,
        "mean_all_patches_acc": float(np.mean(per_patch_acc)) if per_patch_acc else 0.0,
        "min_patch_acc": float(np.min(per_patch_acc)) if per_patch_acc else 0.0,
        "prev_patches_acc": (
            float(np.mean(per_patch_acc[:-1])) if len(per_patch_acc) > 1 else 1.0
        ),
        "base_acc": base_acc,
        "base_mean_drift": base_mean_drift,
        "base_p99_drift": base_p99_drift,
        "per_patch_acc": per_patch_acc,
    }


def run_regime_1b(
    world: SequentialPatchWorld,
    cfg: ModelConfig,
    *,
    n_patch_train: int = 256,
    n_patch_val: int = 512,
    n_probe: int = 1024,
    n_val_base: int = 4096,
    device: str = "cpu",
) -> dict:
    t0 = time.perf_counter()
    base_model, train_metrics = train_lab_rat(world.base_world, cfg, device=device)
    train_sec = time.perf_counter() - t0

    # Strictly separate probe buffer (visible to editors) vs held-out validation sets!
    gen = torch.Generator().manual_seed(cfg.seed + 50_000)
    x_probe, _ = world.base_world.sample(n_probe, generator=gen, device=device)
    x_val_base, y_val_base = world.base_world.sample(n_val_base, generator=gen, device=device)
    patch_train_sets = [
        world.sample_patch_region(i, n_patch_train, min_margin=0.03, generator=gen, device=device)
        for i in range(world.num_patches)
    ]
    patch_val_sets = [
        world.sample_patch_region(i, n_patch_val, min_margin=0.03, generator=gen, device=device)
        for i in range(world.num_patches)
    ]

    with torch.no_grad():
        base_ref_logits = base_model(x_val_base)
        audit = base_model.audit_dead_neurons(x_val_base)
        # Verify base model genuinely fails on the 10 unpatched override regions (~0-2% acc).
        pre_patch_accs = [
            float(
                (base_model(patch_val_sets[i])[:, world.patches[i].head_idx] > 0.0)
                .to(torch.float32)
                .mean()
                .item()
            )
            for i in range(world.num_patches)
        ]

    # Check free-slot distribution on base model for diagnostic transparency.
    slot_probe = SlotCompileEditor()
    ranked_slots = slot_probe.audit_free_slots(base_model, x_probe)
    idle_counts = [
        sum(1 for fp, _ in layer_list if fp < 0.08) for layer_list in ranked_slots
    ]

    print(f"\n{'=' * 98}")
    print(
        f"REGIME 1B: {cfg.name}  "
        f"(d_model={cfg.d_model}, d_ff={cfg.d_ff}x{cfg.n_layers} = {base_model.total_ffn_neurons} neurons, "
        f"trained in {train_sec:.2f}s)"
    )
    print(
        f"  Base Val Acc: mean={train_metrics['mean_acc']*100:.2f}%, "
        f"min_rule={train_metrics['min_rule_acc']*100:.2f}% | "
        f"Pre-patch acc on 10 override slices: mean={np.mean(pre_patch_accs)*100:.2f}% "
        f"(max={np.max(pre_patch_accs)*100:.2f}%)"
    )
    print(
        f"  Free-Slot Audit: exact_dead={audit.exact_act_dead}/{audit.total_neurons} "
        f"per_layer={audit.per_layer_exact_dead}, "
        f"idle(fp<0.08) per_layer={tuple(idle_counts)}"
    )

    editor_factories = [
        lambda: FullAdamEditor(use_replay=False),
        lambda: FullAdamEditor(use_replay=True),
        lambda: LoRAEditor(rank=4),
        lambda: SlotCompileEditor(slots_per_layer=(4, 4)),
        lambda: NullspaceOGDEditor(),
        lambda: HybridSlotNullspaceEditor(idle_footprint_threshold=0.08, slots_per_layer=(4, 4)),
    ]

    print(
        f"\n  {'Editor':<17} | {'All10%':>7} | {'MinP%':>6} | {'Base%':>6} | "
        f"{'MeanDr':>6} | {'P99Dr':>6} | {'TotEqF':>7} | {'%W/Rnd':>6} | {'Modes'}"
    )
    print(f"  {'-' * 96}")

    method_results: dict[str, dict] = {}
    for make_editor in editor_factories:
        editor = make_editor()
        model = copy.deepcopy(base_model)
        rounds_log: list[dict] = []
        t_ed = time.perf_counter()

        for r_idx, patch in enumerate(world.patches):
            safe_mask = world.safe_anchor_mask(x_probe, r_idx)
            stats = editor.apply_patch(
                model,
                round_idx=r_idx,
                patch_name=patch.name,
                head_idx=patch.head_idx,
                target_value=patch.target_value,
                x_patch=patch_train_sets[r_idx],
                x_probe=x_probe,
                safe_mask=safe_mask,
            )
            ev = evaluate_state(
                model,
                world,
                active_rounds=r_idx + 1,
                x_val_base=x_val_base,
                y_val_base=y_val_base,
                base_ref_logits=base_ref_logits,
                patch_val_sets=patch_val_sets,
            )
            rounds_log.append({"stats": asdict(stats), "eval": ev})

        wall_sec = time.perf_counter() - t_ed
        final_ev = rounds_log[-1]["eval"]
        tot_eqf = sum(r["stats"]["equiv_fwd"] for r in rounds_log)
        mean_pct_params = float(
            np.mean(
                [
                    r["stats"]["params_touched"] / r["stats"]["total_params"] * 100.0
                    for r in rounds_log
                ]
            )
        )
        modes_summary = {}
        for r in rounds_log:
            m = r["stats"]["mode_used"]
            key = m.split("(")[0]
            modes_summary[key] = modes_summary.get(key, 0) + 1
        mode_str = ",".join(f"{k}:{v}" for k, v in modes_summary.items())

        print(
            f"  {editor.name:<17} | {final_ev['mean_all_patches_acc']*100:6.2f}% | "
            f"{final_ev['min_patch_acc']*100:5.1f}% | {final_ev['base_acc']*100:5.2f}% | "
            f"{final_ev['base_mean_drift']:6.3f} | {final_ev['base_p99_drift']:6.2f} | "
            f"{tot_eqf:7d} | {mean_pct_params:5.1f}% | {mode_str} ({wall_sec:.2f}s)"
        )

        method_results[editor.name] = {
            "wall_sec": wall_sec,
            "total_equiv_fwd": tot_eqf,
            "mean_params_touched_pct": mean_pct_params,
            "final_eval": final_ev,
            "rounds": rounds_log,
        }

    # Print compounding trajectory (Round 1 -> Round 5 -> Round 10) for clarity.
    print("\n  Compounding Trajectory (Round 1 -> Round 5 -> Round 10) [AllPatches% / Base% / MeanDrift]:")
    for name, data in method_results.items():
        pts = []
        for r_i in (0, 4, 9):
            ev = data["rounds"][r_i]["eval"]
            pts.append(
                f"R{r_i+1}:{ev['mean_all_patches_acc']*100:5.1f}%/{ev['base_acc']*100:5.1f}%/{ev['base_mean_drift']:.3f}"
            )
        print(f"    {name:<17} : " + "  ->  ".join(pts))

    return {
        "config": asdict(cfg),
        "train_sec": train_sec,
        "train_metrics": train_metrics,
        "pre_patch_accs": pre_patch_accs,
        "dead_neuron_audit": asdict(audit),
        "idle_slot_counts_fp_lt_0_08": idle_counts,
        "methods": method_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1B: 10-Round Sequential Editing Showdown")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/exp1b_weight_edit.json"),
    )
    args = parser.parse_args()

    world = SequentialPatchWorld()
    output = {
        "experiment": "exp1b_weight_edit",
        "num_base_rules": world.num_heads,
        "num_patches": world.num_patches,
        "regimes": {},
    }
    for cfg in REGIMES_1B:
        output["regimes"][cfg.name] = run_regime_1b(world, cfg, device=args.device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2))
    print(f"\nSaved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
