"""Render camera-ready Stage 7 figure (`fig4b_stage7_qwen4_35b.{png,svg}`) from saved Stage 7 JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY = Path("results/stage7_qwen4_l2/summary.json")
OUT_DIRS = [Path("results/figures"), Path("paper/figures")]


def main() -> None:
    d = json.loads(SUMMARY.read_text())
    arms = d["arms"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), constrained_layout=True)
    fig.suptitle(
        "Stage 7: Scaling Vacant-Slot Cartridges to Real 35B Qwen4-35B-A3B (256 Experts, 0% DeltaNet/L0–31 Mutated)",
        fontsize=12.2,
        fontweight="bold",
    )

    # Panel A: Micro-Carving Law (25% vs 6.25% Delta-Ridge on 256-expert Qwen4)
    ax = axes[0, 0]
    c25_vkl = arms["carved_L32_39_25pct"]["voice_kl"]["mean_kl_nats"]
    c6_vkl = d["carve_6pct_report"]["empty_voice_kl"]["mean_kl_nats"]
    c25_am = arms["carved_L32_39_25pct"]["voice_kl"]["argmax_match_rate"] * 100.0
    c6_am = d["carve_6pct_report"]["empty_voice_kl"]["argmax_match_rate"] * 100.0
    c25_err = d["carve_report"]["mean_rel_recon_err"] * 100.0
    c6_err = d["carve_6pct_report"]["mean_rel_recon_err"] * 100.0

    cats = ["25% Carve\n(262k slots, 384/512 kept)", "6.25% Micro-Carve\n(65.5k slots, 480/512 kept)"]
    vkls = [c25_vkl, c6_vkl]
    colors = ["#ef4444", "#059669"]
    bars = ax.bar(cats, vkls, width=0.48, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(0.001, 0.35)
    ax.set_ylabel("Empty-Core Voice KL vs. Untouched 35B (nats, log)")
    ax.set_title("A. Micro-Carving Law (41× Cleaner Voice Floor)")
    for b, v, am, er in zip(bars, vkls, [c25_am, c6_am], [c25_err, c6_err]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v * 1.25,
            f"{v:.5f} nats\n({am:.1f}% argmax, {er:.2f}% err)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Wide-Allocation Routing Coverage Law (128x4 vs 32x16 vs Shared-Expert LoRA)
    ax = axes[0, 1]
    order = [
        ("base_qwen4_8bit", "Base 35B\n(zero-shot)"),
        ("vacant_L32_39_monolithic", "Vacant 32×16\n(63.8% cov)"),
        ("lora_L32_39_shared_expert", "Shared-Exp\nLoRA (100%)"),
        ("vacant_L32_39_wide128x4_ep5", "Vacant 128×4\n(94.7% cov)"),
    ]
    x = np.arange(len(order))
    w = 0.27
    t1 = [100.0 * arms[k]["rust_vm"]["tier1_manifest_pass"] / 32.0 for k, _ in order]
    t2 = [100.0 * arms[k]["rust_vm"]["tier2_compile_pass"] / 32.0 for k, _ in order]
    api = [100.0 * arms[k]["rust_vm"]["mean_expected_api_recall"] for k, _ in order]
    b1 = ax.bar(x - w, t1, w, color="#3b82f6", label="T1 Manifest Pass (%)")
    b2 = ax.bar(x, t2, w, color="#059669", label="T2 Real mlua Compile (%)")
    b3 = ax.bar(x + w, api, w, color="#f5960b", label="Expected API Recall (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.3)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Held-Out 274bot L2 Score (%)")
    ax.set_title("B. Wide 128×4 Allocation Beats Matched-Budget LoRA")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    # Panel C: Zero-Retraining beta-Gauge Pareto Frontier vs Shared-Expert LoRA
    ax = axes[1, 0]
    sweep = arms["vacant_L32_39_wide128x4_ep5"]["meta"]["beta_sweep"]
    betas = [s["beta"] for s in sweep]
    svkl = [s["vkl"] for s in sweep]
    snll = [s["nll_16"] for s in sweep]
    lora_vkl = arms["lora_L32_39_shared_expert"]["voice_kl"]["mean_kl_nats"]
    lora_nll = arms["lora_L32_39_shared_expert"]["heldout_luau_nll"]

    ax.plot(svkl, snll, "-o", color="#2563eb", linewidth=2.2, markersize=7, label="Vacant 128×4 β-Gauge Dial (0s retrain)")
    for b, vx, ny in zip(betas, svkl, snll):
        off_y = 0.014 if b != 1.25 else -0.022
        ax.annotate(f"β={b:.2f}", (vx, ny), xytext=(0, 8 if off_y > 0 else -14), textcoords="offset points",
                    ha="center", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    ax.scatter([lora_vkl], [lora_nll], color="#dc2626", marker="X", s=110, zorder=5,
               label=f"Shared-Expert LoRA (VKL={lora_vkl:.3f})")
    ax.annotate("LoRA: 18×–140×\nhigher Voice KL", (lora_vkl, lora_nll), xytext=(-58, 12),
                textcoords="offset points", fontsize=8.0, color="#b91c1c", fontweight="bold")
    ax.axvline(c6_vkl, linestyle="--", color="#059669", linewidth=1.1, label=f"6.25% Empty Core Floor ({c6_vkl:.5f})")
    ax.set_xscale("log")
    ax.set_xlim(0.0018, 0.85)
    ax.set_ylim(0.44, 0.72)
    ax.set_xlabel("Off-Domain Voice KL vs. Untouched 35B (nats, log — lower is cleaner)")
    ax.set_ylabel("Held-Out Luau NLL (nats — lower is better)")
    ax.set_title("C. Zero-Retraining β-Gauge Pareto Dial vs. Shared-Expert LoRA")
    ax.legend(fontsize=7.6, loc="lower left", frameon=True)
    ax.grid(alpha=0.22)

    # Panel D: Coherent-Ensemble 1/K Scaling Law (0s retraining on cached K=8 cartridges!)
    ax = axes[1, 1]
    k8_sqrt = arms["vacant_L32_39_modular_k8_coop"]
    k8_coh = arms["vacant_L32_39_modular_k8_coh1_8"]
    metrics = ["T1 Manifest\n(%)", "T2 Compile\n(%)", "API Recall\n(%)", "Exec Python\n(%)"]
    v_sqrt = [
        100.0 * k8_sqrt["rust_vm"]["tier1_manifest_pass"] / 32.0,
        100.0 * k8_sqrt["rust_vm"]["tier2_compile_pass"] / 32.0,
        100.0 * k8_sqrt["rust_vm"]["mean_expected_api_recall"],
        100.0 * k8_sqrt["exec_python"]["pass_at_1"],
    ]
    v_coh = [
        100.0 * k8_coh["rust_vm"]["tier1_manifest_pass"] / 32.0,
        100.0 * k8_coh["rust_vm"]["tier2_compile_pass"] / 32.0,
        100.0 * k8_coh["rust_vm"]["mean_expected_api_recall"],
        100.0 * k8_coh["exec_python"]["pass_at_1"],
    ]
    xd = np.arange(len(metrics))
    w2 = 0.35
    b_sq = ax.bar(xd - w2 / 2, v_sqrt, w2, color="#94a3b8", label="Incoherent 1/√8 (NLL 0.955 — overshoots 2.83×)")
    b_ch = ax.bar(xd + w2 / 2, v_coh, w2, color="#7c3aed", label="Coherent 1/8, 0s retrain (NLL 0.613!)")
    for bars in (b_sq, b_ch):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold" if bars is b_ch else "normal")
    ax.set_xticks(xd)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Score (%)")
    ax.set_title("D. Coherent-Ensemble 1/K Law on K=8 Luau Cartridges (0s Retrain)")
    ax.legend(fontsize=7.7, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg"):
            p = out_dir / f"fig4b_stage7_qwen4_35b.{ext}"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            print(f"Saved {p}")


if __name__ == "__main__":
    main()
