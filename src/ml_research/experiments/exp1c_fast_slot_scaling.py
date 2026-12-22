"""Door A: Exact Cached Sparse Slot Compilation & Width-Scaling Benchmark (Exp 1C).

Part 1 (Regime A, d_ff=256, 10 rounds):
  Apples-to-apples showdown on Held-Out Accuracy, Base Preservation, Exact FLOPs (GFLOPs
  and FLOP-equivalent full passes), AND Real Wall-Clock Seconds comparing:
    - adam_replay
    - lora_r4_replay
    - slot_compile (dense uncached reference from Exp 1B)
    - fast_slot_L1 (exact cached sparse Block-1 compiler)
    - fast_slot_2L (exact cached sparse 2-layer compiler with active-W1 nullspace private bus)

Part 2 (Width-Scaling Study: d_ff = 256 -> 1024 -> 4096, Mistral 5 expert width!):
  Proves empirically that Adam/LoRA cost scales O(d_ff) while cached sparse slot
  compilation scales O(1) in optimization steps, unlocking massive FLOP & wall-clock speedups.

Usage:
    uv run python -m ml_research.experiments.exp1c_fast_slot_scaling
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
    FastSlot2LEditor,
    FastSlotL1Editor,
    FullAdamEditor,
    LoRAEditor,
    SlotCompileEditor,
    estimate_dense_editor_macs,
)
from ml_research.experiments.exp1b_weight_edit import evaluate_state
from ml_research.models import CappedReLU2MLP, ModelConfig, train_lab_rat
from ml_research.worlds import SequentialPatchWorld


def _run_editor_stream(
    base_model: CappedReLU2MLP,
    world: SequentialPatchWorld,
    editor,
    *,
    num_rounds: int,
    patch_train_sets: list[torch.Tensor],
    patch_val_sets: list[torch.Tensor],
    x_probe: torch.Tensor,
    x_val_base: torch.Tensor,
    y_val_base: torch.Tensor,
    base_ref_logits: torch.Tensor,
) -> dict:
    model = copy.deepcopy(base_model)
    n_patch = patch_train_sets[0].shape[0]
    n_probe = x_probe.shape[0]
    is_fast = isinstance(editor, (FastSlotL1Editor, FastSlot2LEditor))

    total_macs = 0.0
    total_eff_eqf = 0.0
    params_pcts: list[float] = []
    modes: dict[str, int] = {}
    rounds_log: list[dict] = []

    t0 = time.perf_counter()
    for r_idx in range(num_rounds):
        patch = world.patches[r_idx]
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
        if is_fast:
            macs = stats.total_macs
            eff_eqf = stats.eff_equiv_fwd
        else:
            macs, eff_eqf = estimate_dense_editor_macs(
                model,
                method=editor.name,
                n_fwd=stats.n_fwd,
                n_bwd=stats.n_bwd,
                n_patch=n_patch,
                n_probe=n_probe,
                lora_rank=getattr(editor, "rank", 4),
            )
        total_macs += macs
        total_eff_eqf += eff_eqf
        params_pcts.append(stats.params_touched / stats.total_params * 100.0)
        modes[stats.mode_used] = modes.get(stats.mode_used, 0) + 1
        rounds_log.append(
            {"round_idx": r_idx, "macs": macs, "eff_eqf": eff_eqf, "mode": stats.mode_used}
        )
    wall_sec = time.perf_counter() - t0

    final_ev = evaluate_state(
        model,
        world,
        active_rounds=num_rounds,
        x_val_base=x_val_base,
        y_val_base=y_val_base,
        base_ref_logits=base_ref_logits,
        patch_val_sets=patch_val_sets,
    )
    return {
        "method": editor.name,
        "wall_sec": wall_sec,
        "total_gflops": (2.0 * total_macs) / 1e9,  # 1 MAC = 2 FLOPs
        "total_eff_eqf": total_eff_eqf,
        "mean_params_pct": float(np.mean(params_pcts)),
        "modes": modes,
        "final_eval": final_ev,
        "rounds": rounds_log,
    }


def run_part1_regime_a(world: SequentialPatchWorld, device: str = "cpu") -> dict:
    cfg = ModelConfig(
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
    )
    t0 = time.perf_counter()
    base_model, train_metrics = train_lab_rat(world.base_world, cfg, device=device)
    train_sec = time.perf_counter() - t0

    gen = torch.Generator().manual_seed(42 + 50_000)
    x_probe, _ = world.base_world.sample(1024, generator=gen, device=device)
    x_val_base, y_val_base = world.base_world.sample(4096, generator=gen, device=device)
    patch_train_sets = [
        world.sample_patch_region(i, 256, min_margin=0.03, generator=gen, device=device)
        for i in range(world.num_patches)
    ]
    patch_val_sets = [
        world.sample_patch_region(i, 512, min_margin=0.03, generator=gen, device=device)
        for i in range(world.num_patches)
    ]
    with torch.no_grad():
        base_ref_logits = base_model(x_val_base)

    editors = [
        FullAdamEditor(use_replay=True),
        LoRAEditor(rank=4),
        SlotCompileEditor(slots_per_layer=(4, 4)),
        FastSlotL1Editor(slots=8),
        FastSlot2LEditor(slots_per_layer=(4, 4)),
    ]

    print(f"\n{'=' * 102}")
    print(
        f"DOOR A — PART 1: Regime A 10-Round Accuracy vs. Exact FLOPs vs. Wall-Clock "
        f"(d_model=48, d_ff=256x2, base={train_metrics['mean_acc']*100:.2f}%, {train_sec:.1f}s train)"
    )
    print(
        f"  {'Editor':<16} | {'All10%':>7} | {'MinP%':>6} | {'Base%':>6} | {'Drift':>6} | "
        f"{'EffEqF':>7} | {'GFLOPs':>7} | {'Wall(s)':>7} | {'%W/R':>5} | Modes"
    )
    print(f"  {'-' * 100}")

    results: dict[str, dict] = {}
    for ed in editors:
        res = _run_editor_stream(
            base_model,
            world,
            ed,
            num_rounds=10,
            patch_train_sets=patch_train_sets,
            patch_val_sets=patch_val_sets,
            x_probe=x_probe,
            x_val_base=x_val_base,
            y_val_base=y_val_base,
            base_ref_logits=base_ref_logits,
        )
        results[ed.name] = res
        ev = res["final_eval"]
        mode_str = ",".join(f"{k}:{v}" for k, v in res["modes"].items())
        print(
            f"  {ed.name:<16} | {ev['mean_all_patches_acc']*100:6.2f}% | "
            f"{ev['min_patch_acc']*100:5.1f}% | {ev['base_acc']*100:5.2f}% | "
            f"{ev['base_mean_drift']:6.3f} | {res['total_eff_eqf']:7.1f} | "
            f"{res['total_gflops']:7.3f} | {res['wall_sec']:6.2f}s | "
            f"{res['mean_params_pct']:4.1f}% | {mode_str}"
        )

    adam_gf = results["adam_replay"]["total_gflops"]
    adam_s = results["adam_replay"]["wall_sec"]
    for name in ("fast_slot_L1", "fast_slot_2L"):
        gf_x = adam_gf / max(1e-9, results[name]["total_gflops"])
        wall_x = adam_s / max(1e-9, results[name]["wall_sec"])
        print(
            f"  --> {name} vs adam_replay: {gf_x:.1f}x fewer FLOPs, {wall_x:.1f}x faster wall-clock!"
        )

    return {"config": asdict(cfg), "train_metrics": train_metrics, "methods": results}


def run_part2_width_scaling(
    world: SequentialPatchWorld, widths: tuple[int, ...] = (256, 1024, 4096), device: str = "cpu"
) -> dict:
    print(f"\n{'=' * 102}")
    print(
        f"DOOR A — PART 2: Width-Scaling Study (d_model=64, d_ff={widths}, 5 sequential patches)"
    )
    print(
        f"  {'d_ff':>5} | {'Editor':<14} | {'All5%':>6} | {'Base%':>6} | {'Drift':>6} | "
        f"{'EffEqF':>7} | {'GFLOPs':>8} | {'Wall(s)':>7} | {'FLOP x':>7} | {'Wall x':>7}"
    )
    print(f"  {'-' * 100}")

    scaling_out: dict[str, dict] = {}
    num_rounds = 5

    for d_ff in widths:
        # Train a clean base model at width d_ff (shorter steps at 4096 still hit >99% acc).
        train_steps = 2000 if d_ff <= 1024 else 1200
        cfg = ModelConfig(
            name=f"width_{d_ff}",
            input_dim=16,
            output_dim=8,
            d_model=64,
            d_ff=d_ff,
            n_layers=2,
            lr=2.5e-3 if d_ff <= 1024 else 1.5e-3,
            weight_decay=0.15,
            l1_act_coeff=6e-3,
            train_steps=train_steps,
            batch_size=256,
            seed=42,
        )
        t_tr = time.perf_counter()
        base_model, tm = train_lab_rat(world.base_world, cfg, device=device)
        tr_sec = time.perf_counter() - t_tr

        gen = torch.Generator().manual_seed(70_000 + d_ff)
        x_probe, _ = world.base_world.sample(1024, generator=gen, device=device)
        x_val_base, y_val_base = world.base_world.sample(2048, generator=gen, device=device)
        patch_train_sets = [
            world.sample_patch_region(i, 256, min_margin=0.03, generator=gen, device=device)
            for i in range(num_rounds)
        ]
        patch_val_sets = [
            world.sample_patch_region(i, 512, min_margin=0.03, generator=gen, device=device)
            for i in range(num_rounds)
        ]
        with torch.no_grad():
            base_ref_logits = base_model(x_val_base)

        editors = [
            FullAdamEditor(use_replay=True),
            LoRAEditor(rank=4),
            FastSlotL1Editor(slots=8),
            FastSlot2LEditor(slots_per_layer=(4, 4)),
        ]
        w_res: dict[str, dict] = {}
        for ed in editors:
            w_res[ed.name] = _run_editor_stream(
                base_model,
                world,
                ed,
                num_rounds=num_rounds,
                patch_train_sets=patch_train_sets,
                patch_val_sets=patch_val_sets,
                x_probe=x_probe,
                x_val_base=x_val_base,
                y_val_base=y_val_base,
                base_ref_logits=base_ref_logits,
            )

        adam_gf = w_res["adam_replay"]["total_gflops"]
        adam_s = w_res["adam_replay"]["wall_sec"]
        for ed in editors:
            r = w_res[ed.name]
            ev = r["final_eval"]
            fx = adam_gf / max(1e-9, r["total_gflops"])
            wx = adam_s / max(1e-9, r["wall_sec"])
            print(
                f"  {d_ff:5d} | {ed.name:<14} | {ev['mean_all_patches_acc']*100:5.1f}% | "
                f"{ev['base_acc']*100:5.2f}% | {ev['base_mean_drift']:6.3f} | "
                f"{r['total_eff_eqf']:7.1f} | {r['total_gflops']:8.3f} | "
                f"{r['wall_sec']:6.2f}s | {fx:6.1f}x | {wx:6.1f}x"
            )
        print(
            f"  (d_ff={d_ff} base val acc={tm['mean_acc']*100:.2f}%, min={tm['min_rule_acc']*100:.2f}%, trained in {tr_sec:.1f}s)"
        )
        print(f"  {'-' * 100}")

        scaling_out[str(d_ff)] = {
            "train_sec": tr_sec,
            "train_metrics": tm,
            "methods": w_res,
        }

    return scaling_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Door A: Cached Sparse Slot Compilation & Width Scaling")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/exp1c_fast_slot_scaling.json"),
    )
    args = parser.parse_args()

    world = SequentialPatchWorld()
    output = {
        "experiment": "exp1c_fast_slot_scaling",
        "part1_regime_a": run_part1_regime_a(world, device=args.device),
        "part2_width_scaling": run_part2_width_scaling(
            world, widths=(256, 1024, 4096), device=args.device
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2))
    print(f"\nSaved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
