"""Render camera-ready Stage 10 figure (`fig8_stage10_pde_cartridge_jepa.{png,svg}`).

Combines Door 1 (Stage 10A: 2D Tactical Tile Grid JEPA + Online M4 Self-Repair) and Door 2
(Stage 10B: Real 274bot 600ms Tick-World Self-Repairing JEPA + Heavy-Tailed Stochastic RNG
Boundary-Value Branching) into a 4-panel publication-grade summary figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P10A = Path("results/exp10a_pde_cartridge_jepa.json")
P10B = Path("results/exp10b_274bot_tick_jepa.json")
OUT_DIR = Path("results/figures")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d10a = json.loads(P10A.read_text())
    d10b = json.loads(P10B.read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2), constrained_layout=True)
    fig.suptitle(
        "Stage 10: Open-Top Analytical PDE + Frozen-Core SwiGLU β-Gauge Cartridge JEPA World Models",
        fontsize=12.6,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel A: Door 1 (2D Grid JEPA) — Post-M4-Repair Latent MPC Planning
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m10a = d10a["models"]
    labels_a = [
        "EMA+VICReg\nJEPA",
        "Recon\nWorld Model",
        "Monolithic\nSeq-FT",
        "Monolithic\n+50% Replay",
        "PDE-Cartridge\nJEPA (Ours)",
    ]
    keys_a = [
        "ema_vicreg_jepa",
        "recon_world_model",
        "monolithic_opentop_seq_ft",
        "monolithic_opentop_replay50",
        "pde_cartridge_jepa_ours",
    ]
    orig_win = [m10a[k]["p2_plan_orig"]["win_rate"] * 100.0 for k in keys_a]
    m4_win = [m10a[k]["p2_plan_m4"]["win_rate"] * 100.0 for k in keys_a]
    pre_m4 = d10a["surprise_detection_m4"]["pre_repair_m4_plan"]["win_rate"] * 100.0

    x = np.arange(len(labels_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, orig_win, w, label="Original Mechanics (Retained)", color="#2563eb", alpha=0.88)
    b2 = ax.bar(x + w / 2, m4_win, w, label="Unseen M4 Surge Pad (Post-Repair)", color="#10b981", alpha=0.92)
    ax.axhline(pre_m4, color="#f59e0b", ls="--", lw=1.4, label=f"Pre-Repair M4 Baseline ({pre_m4:.1f}%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylabel("Pure Latent-MPC Win Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("A. Door 1 (2D Grid): Online M4 Self-Repair vs. Forgetting")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)
    ax.text(
        0.02,
        0.65,
        f"Ours: 0.03s online repair\n6.2x surprise | 100% TPR@1%FPR\n0.0 core drift | 0.0 unmount",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel B: Door 1 — Transition & 8-Step Rollout MSE (Log Scale)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    labels_b = [
        "EMA+VICReg",
        "Recon WM",
        "Monolithic\nSeq-FT",
        "Monolithic\n+50% Replay",
        "PDE-Cartridge\n(Ours)",
    ]
    base_mse = [
        m10a["ema_vicreg_jepa"]["p2_eval"]["step1_mse"]["smooth_base"],
        m10a["recon_world_model"]["p2_eval"]["step1_mse"]["smooth_base"],
        m10a["monolithic_opentop_seq_ft"]["p2_step1_mse"]["smooth_base"],
        m10a["monolithic_opentop_replay50"]["p2_step1_mse"]["smooth_base"],
        m10a["pde_cartridge_jepa_ours"]["p2_step1_mse"]["smooth_base"],
    ]
    m1_mse = [
        m10a["ema_vicreg_jepa"]["p2_eval"]["step1_mse"]["m1_portal"],
        m10a["recon_world_model"]["p2_eval"]["step1_mse"]["m1_portal"],
        m10a["monolithic_opentop_seq_ft"]["p2_step1_mse"]["m1_portal"],
        m10a["monolithic_opentop_replay50"]["p2_step1_mse"]["m1_portal"],
        m10a["pde_cartridge_jepa_ours"]["p2_step1_mse"]["m1_portal"],
    ]
    m4_mse = [
        m10a["ema_vicreg_jepa"]["p2_eval"]["step1_mse"]["m4_surge"],
        m10a["recon_world_model"]["p2_eval"]["step1_mse"]["m4_surge"],
        m10a["monolithic_opentop_seq_ft"]["p2_step1_mse"]["m4_surge"],
        m10a["monolithic_opentop_replay50"]["p2_step1_mse"]["m4_surge"],
        m10a["pde_cartridge_jepa_ours"]["p2_step1_mse"]["m4_surge"],
    ]

    xb = np.arange(len(labels_b))
    wb = 0.25
    ax.bar(xb - wb, base_mse, wb, label="Smooth Base (Retained)", color="#3b82f6", alpha=0.88)
    ax.bar(xb, m1_mse, wb, label="M1 Portal (Retained)", color="#8b5cf6", alpha=0.88)
    ax.bar(xb + wb, m4_mse, wb, label="Unseen M4 Surge (New)", color="#10b981", alpha=0.90)

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 4.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylabel("Phase 2 Transition MSE (Log Scale, Lower = Better)")
    ax.set_title("B. Door 1: Phase 2 Latent Prediction Accuracy (0.00026 Base)")
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax.annotate(
        "0.00044 P2 8-step roll\n(2.6x < 50% Replay,\n1,120x < Seq-FT;\n0 replay | 0.0 drift)",
        xy=(4 - wb, base_mse[-1] * 1.15),
        xytext=(2.90, 0.42),
        fontsize=7.3,
        fontweight="bold",
        color="#047857",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#10b981", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel C: Door 2 (Real 274bot 4-Boss Arena) — Zero-RL Pure MPC vs Stage 2D RL/RSI
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ref = d10b["stage2d_reference_win_rates"]
    det = d10b["deterministic_4boss"]
    rows_c = [
        ("Stage 2D Pre-WS PPO (RL)", ref["pre_ws_base_ppo"] * 100.0, "#94a3b8"),
        ("Stage 2D Black-Box PPO (RL)", ref["blackbox_ppo_rl"] * 100.0, "#94a3b8"),
        ("Base JEPA (E0 Only, 0 RL)", det["base_jepa_e0_only"]["total_win_rate"] * 100.0, "#cbd5e1"),
        ("Monolithic Seq-FT JEPA (0 RL)", det["monolithic_seq_ft_jepa"]["total_win_rate"] * 100.0, "#ef4444"),
        ("Stage 2D Manual Agent C1+C2", ref["hand_compiled_c1c2"] * 100.0, "#64748b"),
        ("Stage 2D Auto WS-RSI Policy", ref["autonomous_ws_rsi_policy"] * 100.0, "#3b82f6"),
        ("Monolithic +50% Replay JEPA", det["monolithic_replay50_jepa"]["total_win_rate"] * 100.0, "#f59e0b"),
        ("RS274-Cartridge-JEPA (Ours, 0 RL)", det["ours_self_repaired_jepa_mpc"]["total_win_rate"] * 100.0, "#059669"),
    ]
    yc = np.arange(len(rows_c))
    vals_c = [r[1] for r in rows_c]
    cols_c = [r[2] for r in rows_c]
    bars_c = ax.barh(yc, vals_c, height=0.66, color=cols_c, alpha=0.92, edgecolor="#1e293b", linewidth=0.5)
    for bar, val in zip(bars_c, vals_c):
        ax.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.3)
    ax.set_xlabel("400-Fight Unseen 4-Boss Win Rate (%)")
    ax.set_xlim(0, 114)
    ax.set_title("C. Door 2 (Real 274bot ObsV3): Pure Latent MPC vs. RL/RSI")
    ax.grid(axis="x", alpha=0.25)
    ax.text(
        0.58,
        0.04,
        "Ours per-boss (0 RL weights):\nNorm 100% | Pray 100%\nUnpr 93.3% | Sniper 100%\n0.18s repair | 0.75ms link",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel D: Door 2 — Heavy-Tailed Stochastic RNG Crit Stress Test
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    st = d10b["stochastic_rng_4boss"]
    sm = st["single_mean_jepa"]["per_encounter"]
    sb = st["boundary_value_2branch_jepa"]["per_encounter"]
    labels_d = [
        "Normal\nBoss",
        "Prayer\nDrain",
        "Sniper\n(Lag=2)",
        "Unprot Crit\n(4-Boss)",
        "Unprot Crit\n(200-Fight)",
        "4-Boss\nTotal",
    ]
    mean_d = [
        sm["normal_melee_boss"]["win_rate"] * 100.0,
        sm["prayer_drain_boss"]["win_rate"] * 100.0,
        sm["telegraphed_sniper_boss"]["win_rate"] * 100.0,
        sm["unprot_burst_boss"]["win_rate"] * 100.0,
        st["focused_200_unprot_crit_single_mean"]["win_rate"] * 100.0,
        st["single_mean_jepa"]["total_win_rate"] * 100.0,
    ]
    bv_d = [
        sb["normal_melee_boss"]["win_rate"] * 100.0,
        sb["prayer_drain_boss"]["win_rate"] * 100.0,
        sb["telegraphed_sniper_boss"]["win_rate"] * 100.0,
        sb["unprot_burst_boss"]["win_rate"] * 100.0,
        st["focused_200_unprot_crit_bv_2branch"]["win_rate"] * 100.0,
        st["boundary_value_2branch_jepa"]["total_win_rate"] * 100.0,
    ]

    xd = np.arange(len(labels_d))
    wd = 0.36
    bd1 = ax.bar(xd - wd / 2, mean_d, wd, label="Single-Mean JEPA", color="#64748b", alpha=0.85)
    bd2 = ax.bar(xd + wd / 2, bv_d, wd, label="Boundary-Value 2-Branch JEPA (Ours)", color="#7c3aed", alpha=0.92)
    for sign, bars in ((-1, bd1), (1, bd2)):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0 + sign * 0.03,
                h + 1.4,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
            )

    # Highlight the survival lifts dynamically directly from saved JSON values!
    ax.annotate(
        f"+{bv_d[3] - mean_d[3]:.1f}pp",
        xy=(3 + wd / 2, bv_d[3] + 5.8),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color="#6d28d9",
    )
    ax.annotate(
        f"+{bv_d[4] - mean_d[4]:.1f}pp",
        xy=(4 + wd / 2, bv_d[4] + 5.8),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color="#6d28d9",
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=8.2)
    ax.set_ylabel("Heavy-Tail Stochastic RNG Win Rate (%)")
    ax.set_ylim(0, 126)
    ax.set_title("D. Door 2 Stochastic RNG Crits (25% 1.55–1.95x): Mean vs. BV-2Branch")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95)

    for ext in ("png", "svg"):
        out = OUT_DIR / f"fig8_stage10_pde_cartridge_jepa.{ext}"
        fig.savefig(out, dpi=300)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
