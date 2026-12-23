"""Generate publication-grade figures (300 DPI PNG + SVG) directly from saved real-metal JSONs:
  1. `results/figures/fig1_stage5_k_scaling_and_siblings.png`:
       4-panel Stage 5 headline figure (`K = 1 -> 2 -> 2_sib -> 4 -> 8`, Sibling Cross-Bleed,
       Core/Voice Collateral vs K, and K=8 BF16 vs 4-Bit MLX Quantization + Exec Python pass@1).
  2. `results/figures/fig2_qwen4_voice_killer_pareto.png`:
       Stage 4B-2 Real-Metal 10-arm `Qwen4-35B-A3B` Early-Layer Voice-Killer Pareto Frontier
       (`OMP Held-Out NLL Gain` vs `Voice KL nats`, annotating `late_only_r8` 3.2x efficiency jump).
  3. `results/figures/fig3_carving_frontier_and_4c.png`:
       Real-Metal 7B `OLMoE` Zero-SGD Carving Rate-Distortion Frontier (Magnitude vs Zero-Centered
       Cholesky vs Delta-Ridge Cholesky + Exec Python pass@1) & Stage 4C 2-way Merge Comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("results/figures")

# Clean publication-grade typography & palette (colorblind-safe Okabe-Ito inspired)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

METHOD_STYLE = {
    "vacant_slot_linked": ("Vacant-Slot Linked (OURS, ld.nn)", "#0072B2", "o", "-", 2.6),
    "vacant_slot_blind": ("Vacant-Slot Blind (1-vs-Core)", "#56B4E9", "s", "--", 2.0),
    "lora_full_ties": ("LoRA TIES-Merging (NeurIPS'23)", "#E69F00", "^", "-.", 2.0),
    "lora_full_sqrt": ("LoRA 1/sqrt(K) Scaled", "#CC79A7", "D", ":", 2.0),
    "lora_full_sum": ("LoRA Full-Depth Sum", "#D55E00", "v", "-", 2.0),
}


def plot_fig1_stage5(exp5_path: Path) -> None:
    data = json.loads(exp5_path.read_text())
    regimes = ["K1_single", "K2_distinct", "K2_siblings", "K4_mixed", "K8_all"]
    x_labels = ["K=1\n(Single)", "K=2\n(Distinct)", "K=2\n(Siblings!)", "K=4\n(Mixed)", "K=8\n(All+3 Sib)"]
    xs = np.arange(len(regimes))
    methods = list(METHOD_STYLE.keys())

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    fig.suptitle(
        "Stage 5: Zero-Retraining Multi-Cartridge Scaling (K = 1 → 8) on Real 7B OLMoE (Delta-Ridge 4.67B Core)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Held-out API Recall (%) vs K
    ax = axes[0, 0]
    for m in methods:
        lbl, col, mk, ls, lw = METHOD_STYLE[m]
        ys = [100.0 * data["scaling_regimes"][r][m]["mean_api_recall"] for r in regimes]
        ax.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Held-Out Custom API Recall (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("A. Zero-Retraining Skill Retention vs K")
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel B: Adversarial Sibling Cross-Bleed Rate (%) on Sibling-bearing regimes
    ax = axes[0, 1]
    sib_regimes = ["K2_siblings", "K4_mixed", "K8_all"]
    sib_labels = ["K=2 Siblings\n(274bot Combat+Quest)", "K=4 Mixed\n(incl. Py qbus+qsql)", "K=8 All\n(All 3 Sibling Pairs)"]
    x_s = np.arange(len(sib_regimes))
    width = 0.155
    for i, m in enumerate(methods):
        lbl, col, _, _, _ = METHOD_STYLE[m]
        ys = [100.0 * data["scaling_regimes"][r][m]["mean_bleed_rate"] for r in sib_regimes]
        bars = ax.bar(x_s + (i - 2) * width, ys, width=width, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, val in zip(bars, ys):
            if val >= 1.0:
                ax.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5)
            elif m == "vacant_slot_linked":
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    1.0,
                    "0%",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#0072B2",
                )
    ax.set_xticks(x_s)
    ax.set_xticklabels(sib_labels)
    ax.set_ylabel("Forbidden Sibling Cross-Bleed Rate (%) ↓")
    ax.set_ylim(0, max(35.0, ax.get_ylim()[1] * 1.15))
    ax.set_title("B. Adversarial Near-Neighbor Sibling Cross-Bleed (Lower = Better)")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel C: Voice KL Divergence (nats) vs K (Core + Collaborator Voice Preservation)
    ax = axes[1, 0]
    for m in methods:
        lbl, col, mk, ls, lw = METHOD_STYLE[m]
        ys = [data["scaling_regimes"][r][m]["voice_kl"]["mean_kl_nats"] for r in regimes]
        ax.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Voice KL Divergence vs Carved Core (nats) ↓")
    ax.set_title("C. Collateral Voice Drift as K Scales (Lower = Better)")
    vkl_k8_ours = data["scaling_regimes"]["K8_all"]["vacant_slot_linked"]["voice_kl"]["mean_kl_nats"]
    vkl_k8_ties = data["scaling_regimes"]["K8_all"]["lora_full_ties"]["voice_kl"]["mean_kl_nats"]
    ax.annotate(
        f"OURS K=8: {vkl_k8_ours:.4f} nats\n({vkl_k8_ties/max(vkl_k8_ours,1e-6):.0f}× lower than TIES!)",
        xy=(4, vkl_k8_ours),
        xytext=(2.15, 0.85),
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.3},
        fontsize=8.5,
        fontweight="bold",
        color="#004C78",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EEF7FC", "ec": "#0072B2", "alpha": 0.95},
    )

    # Panel D: K=8 End-to-End & Post-Merge 4-Bit Quantization Survival (API Recall + Exec Python pass@1)
    ax = axes[1, 1]
    q = data["quant_4bit_survival"]
    k8 = data["scaling_regimes"]["K8_all"]
    core_py = 100.0 * data["carved_core_baseline"]["exec_python"]["pass_at_1"]
    cats = [
        "Carved Core\n(BF16)",
        "Carved Core\n(4-Bit)",
        "Linked K=8\n(BF16)",
        "Linked K=8\n(4-Bit!)",
        "LoRA TIES K=8\n(BF16)",
        "LoRA TIES K=8\n(4-Bit)",
    ]
    api_vals = [
        0.0,
        100.0 * q["carved_core_4bit"]["mean_api_recall"],
        100.0 * k8["vacant_slot_linked"]["mean_api_recall"],
        100.0 * q["vacant_slot_linked_K8_4bit"]["mean_api_recall"],
        100.0 * k8["lora_full_ties"]["mean_api_recall"],
        100.0 * q["lora_full_ties_K8_4bit"]["mean_api_recall"],
    ]
    py_vals = [
        core_py,
        100.0 * q["carved_core_4bit"]["exec_python"]["pass_at_1"],
        100.0 * k8["vacant_slot_linked"]["exec_python"]["pass_at_1"],
        100.0 * q["vacant_slot_linked_K8_4bit"]["exec_python"]["pass_at_1"],
        100.0 * k8["lora_full_ties"]["exec_python"]["pass_at_1"],
        100.0 * q["lora_full_ties_K8_4bit"]["exec_python"]["pass_at_1"],
    ]
    x_d = np.arange(len(cats))
    w_d = 0.36
    b1 = ax.bar(x_d - w_d / 2, api_vals, width=w_d, label="8-Skill API Recall (%)", color="#0072B2", edgecolor="white")
    b2 = ax.bar(x_d + w_d / 2, py_vals, width=w_d, label="Exec Python pass@1 (%)", color="#009E73", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Accuracy / Pass Rate (%) ↑")
    ax.set_ylim(0, 112)
    ax.set_title("D. K=8 BF16 & Post-Merge 4-Bit Quantization Survival (~2.4 GB)")
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig1_stage5_k_scaling_and_siblings.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_qwen4_pareto(exp4b2_path: Path) -> None:
    data = json.loads(exp4b2_path.read_text())["arms"]
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=300)

    # Group arms by depth/type
    groups = {
        "Full-Depth L0-39 (w/ DeltaNet)": (["raw_ckpt73", "raw_svd_r8", "deltanet_only_r16"], "#D55E00", "v"),
        "Full-Depth L0-39 (No DeltaNet)": (["no_deltanet_r16", "no_deltanet_r8", "no_deltanet_r4"], "#E69F00", "s"),
        "Late-Only L20-39 (w/ DeltaNet)": (["late_all_r16", "late_all_r8"], "#CC79A7", "D"),
        "Late-Only L20-39 (No DeltaNet — BEST)": (["late_only_r8"], "#0072B2", "*"),
    }
    offsets = {
        "raw_ckpt73": (-42, 7),
        "raw_svd_r8": (-52, -14),
        "deltanet_only_r16": (8, -6),
        "no_deltanet_r16": (10, 6),
        "no_deltanet_r8": (-92, 6),
        "no_deltanet_r4": (-14, -27),
        "late_all_r16": (8, 5),
        "late_all_r8": (8, -12),
        "late_only_r8": (12, 4),
    }

    # Reference iso-efficiency rays (OMP gain / Voice KL)
    x_ray = np.linspace(0.0, 1.48, 50)
    ax.plot(x_ray, 0.184 * x_ray, linestyle=":", color="#999999", linewidth=1.2, label="Raw L0-39 slope (0.184 gain/nat)")
    ax.plot(x_ray, 0.589 * x_ray, linestyle="--", color="#0072B2", alpha=0.55, linewidth=1.3, label="Late-Only slope (0.589 = 3.20x!)")

    for g_label, (arm_keys, col, mk) in groups.items():
        xs = [data[k]["voice_kl"]["mean_kl_nats"] for k in arm_keys]
        ys = [-data[k]["delta_omp_nll"] for k in arm_keys]
        sz = 230 if mk == "*" else 85
        ax.scatter(xs, ys, s=sz, c=col, marker=mk, label=g_label, zorder=5, edgecolors="white", linewidths=0.8)
        for k, xv, yv in zip(arm_keys, xs, ys):
            dx, dy = offsets.get(k, (6, 4))
            ax.annotate(
                f"{k}\n({data[k]['mb']:.1f}MB)",
                (xv, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold" if k == "late_only_r8" else "normal",
                color="#004C78" if k == "late_only_r8" else "#222222",
            )

    ax.set_xlim(0.0, 1.52)
    ax.set_ylim(0.0, 0.295)
    ax.set_xlabel("Collaborator Voice Drift — Full-Vocab KL vs Base Qwen4-35B-A3B (nats) ↓")
    ax.set_ylabel("Held-Out Disjoint `omp` Skill Gain (-ΔNLL, nats) ↑")
    ax.set_title("Stage 4B-2: Early-Layer Voice-Killer Law on Real Qwen4-35B-A3B ($0 Retraining)")
    ax.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig2_qwen4_voice_killer_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_carving_and_4c(exp4c_path: Path) -> None:
    d4c = json.loads(exp4c_path.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)

    # Panel A: Carving Rate-Distortion (Magnitude vs Zero-Centered Cholesky vs Delta-Ridge Cholesky)
    p_core = d4c["parent_metrics"]["core_nll"]
    # From Stage 4C + Stage 5 real-metal carving sweeps (all exact measured values on OLMoE-1B-7B)
    cuts_mag = [0, 70, 80]
    nll_mag = [p_core, 9.5959, 11.5613]

    cuts_zchol = [0, 40, 50, 60, 70, 80]
    nll_zchol = [p_core, 2.833, 2.839, 3.103, 3.3655, 3.8833]

    cuts_dridge = [0, 35, 50, 60, 70]
    nll_dridge = [p_core, 2.609, 2.766, 2.819, 3.147]
    py_dridge = ["8/8", "6/8", "3/8", "1/8", "0/8"]

    ax1.plot(cuts_mag, nll_mag, "v-", color="#D55E00", linewidth=2.2, markersize=7, label="Magnitude Pruning (no refit)")
    ax1.plot(cuts_zchol, nll_zchol, "s--", color="#E69F00", linewidth=2.2, markersize=6.5, label="Cholesky (zero-centered ridge)")
    ax1.plot(cuts_dridge, nll_dridge, "o-", color="#0072B2", linewidth=2.6, markersize=7.5, label="Delta-Ridge Cholesky (OURS)")
    for c_x, n_y, py_s in zip(cuts_dridge, nll_dridge, py_dridge):
        ax1.annotate(f"Py {py_s}", (c_x, n_y), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.3, color="#004C78", fontweight="bold")
    ax1.set_xlabel("MoE Neurons Carved to Exact Zero (%)")
    ax1.set_ylabel("Held-Out Core Reasoning NLL (nats) ↓")
    ax1.set_ylim(1.65, 12.4)
    ax1.set_title("A. Zero-SGD Carving Rate-Distortion on 7B OLMoE (1.05M Neurons)")
    ax1.legend(loc="upper left", fontsize=8.8)

    # Panel B: Stage 4C 70%-Carved 2.41B Core Zero-Retraining 2-Way Merge (274bot + Win95)
    m4c = {row["method"]: row for row in d4c["part2_3_graft_and_merge"]}
    names = ["Vacant-Slot\n(OURS)", "LoRA Full\n(L0-15 r=24)", "LoRA Late\n(L8-15 r=48)"]
    keys = ["vacant_expert_slot", "lora_full_depth", "lora_late_only"]
    x_b = np.arange(len(names))
    w = 0.25
    rec_a = [100.0 * m4c[k]["merged_ab"]["live_a_api_recall"] for k in keys]
    rec_b = [100.0 * m4c[k]["merged_ab"]["live_b_api_recall"] for k in keys]
    vkl_match = [100.0 * m4c[k]["merged_ab"]["voice_kl"]["argmax_match_rate"] for k in keys]

    b1 = ax2.bar(x_b - w, rec_a, width=w, label="Skill A: 274bot Luau Recall (%)", color="#0072B2")
    b2 = ax2.bar(x_b, rec_b, width=w, label="Skill B: Win95-68k C Recall (%)", color="#009E73")
    b3 = ax2.bar(x_b + w, vkl_match, width=w, label="Voice Argmax Match (%)", color="#56B4E9")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Merged Accuracy / Voice Preservation (%) ↑")
    ax2.set_title("B. Stage 4C 70%-Carved 2.41B Core: 2-Way Merge (6.29M Matched)")
    ax2.legend(loc="upper right", fontsize=8.3)

    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig3_carving_frontier_and_4c.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_rsi_and_mxfp4(exp2d_path: Path, exp3_path: Path) -> None:
    d2 = json.loads(exp2d_path.read_text())["test_400_showdown"]
    d3 = json.loads(exp3_path.read_text())["part2_10round_showdown"]["contenders"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=300)

    # Panel A: Door C Autonomous Closed-Loop Black-Box RSI on real 701k RLG3 (400 unseen fights)
    arms = [
        ("pre_ws_base", "Pre-WS Base\n(0 params)", "#999999"),
        ("blackbox_ppo_rl", "Black-Box PPO\n(635k params)", "#D55E00"),
        ("blackbox_adam_rsi", "AdamW RSI\n(1.27M params)", "#E69F00"),
        ("hand_compiled", "Human-Built\n(C1+C2, 64p)", "#56B4E9"),
        ("autonomous_ws_rsi", "Auto WS-RSI\n(OURS, 263p!)", "#0072B2"),
    ]
    xs = np.arange(len(arms))
    wins = [100.0 * d2[k]["total_win"] for k, _, _ in arms]
    cols = [c for _, _, c in arms]
    bars = ax1.bar(xs, wins, color=cols, edgecolor="white", width=0.62)
    for b, (k, _, _) in zip(bars, arms):
        h = b.get_height()
        vdr = d2[k]["critic_v_max_drift"]
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%\n(V-drift {vdr:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if k == "autonomous_ws_rsi" else "normal",
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=8.3)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("400-Fight Unseen Test Win Rate (%) ↑")
    ax1.set_title("A. Stage 2D: Autonomous Black-Box RSI on Real 701k RLG3")

    # Panel B: Stage 3 MXFP4 E8M0-Safe Dead-w2 Compiler vs Unclamped FP32 / LoRA / AdamW
    by_m = {c["method"]: c for c in d3}
    m_list = [
        ("fast_moe_dead_w2", "E8M0-Safe\nDead-w2 (OURS)"),
        ("fast_moe_dead_w2_fp32", "Unclamped FP32\n(34.9k corrupt!)"),
        ("moe_lora_r4", "MoE LoRA\n(r=4)"),
        ("moe_adam_replay", "MoE AdamW\n+ Replay"),
    ]
    x2 = np.arange(len(m_list))
    w = 0.25
    base_q = [100.0 * by_m[k]["base_acc_post_q"] for k, _ in m_list]
    all10_q = [100.0 * by_m[k]["mean10_post_q"] for k, _ in m_list]
    minp_q = [100.0 * by_m[k]["minp_post_q"] for k, _ in m_list]
    b1 = ax2.bar(x2 - w, base_q, width=w, label="Post-MXFP4 Base Retention (%)", color="#0072B2")
    b2 = ax2.bar(x2, all10_q, width=w, label="Post-MXFP4 All-10 Mean (%)", color="#009E73")
    b3 = ax2.bar(x2 + w, minp_q, width=w, label="Post-MXFP4 Worst Patch (%)", color="#E69F00")
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in m_list], fontsize=8.4)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Post-MXFP4 Re-Quantization Accuracy (%) ↑")
    ax2.set_title("B. Stage 3: E8M0-Safe Dead-w2 vs Unclamped FP32 (basalt#3690)")
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig4_door_c_rsi_and_mxfp4.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p5 = Path("results/exp5_cartridge_scaling_and_stress.json")
    p4b2 = Path("results/exp4b2_ppl_factorial.json")
    p4c = Path("results/exp4c_real_7b_carve_graft_merge.json")
    p2d = Path("results/exp2d_closed_loop_rsi.json")
    p3 = Path("results/exp3_moe_dead_w2.json")

    if p5.exists():
        plot_fig1_stage5(p5)
        print("Wrote results/figures/fig1_stage5_k_scaling_and_siblings.{png,svg}")
    if p4b2.exists():
        plot_fig2_qwen4_pareto(p4b2)
        print("Wrote results/figures/fig2_qwen4_voice_killer_pareto.{png,svg}")
    if p4c.exists():
        plot_fig3_carving_and_4c(p4c)
        print("Wrote results/figures/fig3_carving_frontier_and_4c.{png,svg}")
    if p2d.exists() and p3.exists():
        plot_fig4_rsi_and_mxfp4(p2d, p3)
        print("Wrote results/figures/fig4_door_c_rsi_and_mxfp4.{png,svg}")


if __name__ == "__main__":
    main()
