"""Render camera-ready Stage 9 figure (`fig7_stage9_causal_localization.{png,svg}`).

Combines Stage 9A (`Qwen4-35B-A3B`, 10,240 experts) and Stage 9B (`DeepSeek-V4.1-Flash-1214`,
~550B, 15,360 FP4 UE8M0 experts) into a 4-panel publication-grade summary figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P9A = Path("results/exp9a_qwen4_causal_localization.json")
P9B = Path("results/exp9b_deepseek_v41_550b_localization.json")
OUT_DIR = Path("results/figures")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d9a = json.loads(P9A.read_text())
    d9b = json.loads(P9B.read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8), constrained_layout=True)
    fig.suptitle(
        "Stage 9: Substrate-Style Layer-Major Streaming & 1-Pass Causal Localization (35B Qwen4 → 550B DeepSeek-V4.1)",
        fontsize=12.5,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel A: 1-Pass D_hat vs Exact Counterfactual Suppression D_exact
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    luau_pts = [r for r in d9a["cases"]["luau_274bot_api_decision"]["paired_all"] if r["layer"] >= 32]
    wow_q_pts = [r for r in d9a["cases"]["wow_6equj5_U_vs_6"]["paired_all"] if r["layer"] >= 32]
    ds_fr_pts = d9b["cases"]["capital_france_Paris_vs_Lyon"]["paired_verified"]
    ds_wow_pts = d9b["cases"]["wow_6equj5_U_vs_6"]["paired_verified"]

    ax.scatter(
        [r["d_hat"] for r in wow_q_pts],
        [r["d_exact"] for r in wow_q_pts],
        c="#2563eb",
        alpha=0.72,
        s=36,
        label=f"35B Qwen4 Wow! L32..39 (r={d9a['cases']['wow_6equj5_U_vs_6']['stats_late_L32_39']['pearson_r']:.3f})",
        zorder=3,
    )
    ax.scatter(
        [r["d_hat"] for r in luau_pts],
        [r["d_exact"] for r in luau_pts],
        c="#059669",
        marker="^",
        alpha=0.85,
        s=46,
        label=f"35B Qwen4 274bot Luau L32..39 (r={d9a['cases']['luau_274bot_api_decision']['stats_late_L32_39']['pearson_r']:.3f})",
        zorder=4,
    )
    ax.scatter(
        [r["d_hat"] for r in ds_fr_pts],
        [r["d_exact"] for r in ds_fr_pts],
        c="#dc2626",
        marker="s",
        alpha=0.85,
        s=42,
        label=f"550B DeepSeek France L0..39 (r={d9b['cases']['capital_france_Paris_vs_Lyon']['stats_verified']['one_pass_d_hat']['pearson_r']:.3f})",
        zorder=5,
    )
    ax.scatter(
        [r["d_hat"] for r in ds_wow_pts],
        [r["d_exact"] for r in ds_wow_pts],
        c="#d97706",
        marker="D",
        alpha=0.85,
        s=42,
        label=f"550B DeepSeek Wow! L0..39 (r={d9b['cases']['wow_6equj5_U_vs_6']['stats_verified']['one_pass_d_hat']['pearson_r']:.3f})",
        zorder=5,
    )

    all_vals = (
        [r["d_hat"] for r in luau_pts + wow_q_pts + ds_fr_pts + ds_wow_pts]
        + [r["d_exact"] for r in luau_pts + wow_q_pts + ds_fr_pts + ds_wow_pts]
    )
    lo, hi = min(all_vals) * 1.15, max(all_vals) * 1.15
    ax.plot([lo, hi], [lo, hi], "--", color="#64748b", linewidth=1.2, alpha=0.8, label="Exact Identity (D_hat = D_exact)")
    ax.axhline(0, color="#cbd5e1", linewidth=0.8)
    ax.axvline(0, color="#cbd5e1", linewidth=0.8)
    ax.set_xlabel("1-Pass Reverse Pullback Estimate  D_hat(l, e)")
    ax.set_ylabel("Exact Substrate Counterfactual Drop  D_exact(l, e)")
    ax.set_title("A. 1-Pass Pullback vs. Exact Counterfactual Suppression")
    ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, loc="upper left")
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel B: Localization Accuracy vs. Baselines (1-Pass D_hat vs Norm vs Freq)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    labels = [
        "35B Qwen4\nWow! (L32..39)",
        "35B Qwen4\n19x23 (L32..39)",
        "35B Qwen4\nLuau (L32..39)",
        "550B DeepSeek\nFrance (L0..39)",
        "550B DeepSeek\nWow! (L0..39)",
    ]
    r_dhat = [
        d9a["cases"]["wow_6equj5_U_vs_6"]["stats_late_L32_39"]["pearson_r"],
        d9a["cases"]["arith_19x23_digit"]["stats_late_L32_39"]["pearson_r"],
        d9a["cases"]["luau_274bot_api_decision"]["stats_late_L32_39"]["pearson_r"],
        d9b["cases"]["capital_france_Paris_vs_Lyon"]["stats_verified"]["one_pass_d_hat"]["pearson_r"],
        d9b["cases"]["wow_6equj5_U_vs_6"]["stats_verified"]["one_pass_d_hat"]["pearson_r"],
    ]
    r_norm = [
        d9a["cases"]["wow_6equj5_U_vs_6"]["stats_all_layers"]["contrib_norm_baseline"]["abs_pearson_r"],
        d9a["cases"]["arith_19x23_digit"]["stats_all_layers"]["contrib_norm_baseline"]["abs_pearson_r"],
        d9a["cases"]["luau_274bot_api_decision"]["stats_all_layers"]["contrib_norm_baseline"]["abs_pearson_r"],
        d9b["cases"]["capital_france_Paris_vs_Lyon"]["stats_verified"]["contrib_norm_baseline"]["abs_pearson_r"],
        d9b["cases"]["wow_6equj5_U_vs_6"]["stats_verified"]["contrib_norm_baseline"]["abs_pearson_r"],
    ]
    r_freq = [
        d9a["cases"]["wow_6equj5_U_vs_6"]["stats_all_layers"]["route_freq_baseline"]["abs_pearson_r"],
        d9a["cases"]["arith_19x23_digit"]["stats_all_layers"]["route_freq_baseline"]["abs_pearson_r"],
        d9a["cases"]["luau_274bot_api_decision"]["stats_all_layers"]["route_freq_baseline"]["abs_pearson_r"],
        d9b["cases"]["capital_france_Paris_vs_Lyon"]["stats_verified"]["route_freq_baseline"]["abs_pearson_r"],
        d9b["cases"]["wow_6equj5_U_vs_6"]["stats_verified"]["route_freq_baseline"]["abs_pearson_r"],
    ]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, r_dhat, w, color="#2563eb", label="1-Pass Pullback D_hat (100x+ faster)")
    b2 = ax.bar(x, r_norm, w, color="#94a3b8", label="Output Norm ||c|| baseline")
    b3 = ax.bar(x + w, r_freq, w, color="#ef4444", alpha=0.8, label="Naive Route Frequency baseline")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.02 if h >= 0 else -0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + off,
                f"{h:.2f}",
                ha="center",
                va=va,
                fontsize=7.2,
                fontweight="bold" if bars is b1 else "normal",
            )
    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(-0.56, 1.24)
    ax.set_ylabel("Correlation with Exact Suppression D_exact")
    ax.set_title("B. 1-Pass Causal Localization vs. Frequency & Norm Baselines")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    # ------------------------------------------------------------------
    # Panel C: 550B Out-of-Core Streaming Footprint + Revisiting c_B - c_A
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    rev_q_ar = d9a["revisiting_decompositions"]["arith_17x23_vs_19x23"]["mean_calc_dominance"] * 100.0
    rev_q_fr = d9a["revisiting_decompositions"]["france_vs_japan"]["mean_calc_dominance"] * 100.0
    rev_ds_fr = d9b["revisiting_france_vs_japan"]["mean_calc_dominance"] * 100.0

    cat = [
        f"35B Qwen4\n17x23 vs 19x23\n(n={d9a['revisiting_decompositions']['arith_17x23_vs_19x23']['n_revisiting']})",
        f"35B Qwen4\nFrance vs Japan\n(n={d9a['revisiting_decompositions']['france_vs_japan']['n_revisiting']})",
        f"550B DeepSeek\nFrance vs Japan\n(n={d9b['revisiting_france_vs_japan']['n_revisiting']})",
    ]
    calc_pcts = [rev_q_ar, rev_q_fr, rev_ds_fr]
    gate_pcts = [100.0 - v for v in calc_pcts]
    xc = np.arange(len(cat))
    ax.bar(xc, calc_pcts, 0.52, color="#0f766e", label="Computation Shift  g_B (y_B - y_A)")
    ax.bar(xc, gate_pcts, 0.52, bottom=calc_pcts, color="#f59e0b", label="Router-Gain Shift  (g_B - g_A) y_A")
    for i, (cp, gp) in enumerate(zip(calc_pcts, gate_pcts)):
        ax.text(i, cp / 2.0, f"{cp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(i, cp + gp / 2.0, f"{gp:.1f}%", ha="center", va="center", color="#1e293b", fontweight="bold", fontsize=8.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cat, fontsize=8.3)
    ax.set_ylim(0, 146)
    ax.set_ylabel("Share of Revisiting Expert Shift  ||c_B - c_A|| (%)")
    ax.set_title("C. Revisiting-Expert Decomposition & 550B Streaming Footprint")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    # Callout box neatly above bars in the top headroom!
    c_fr = d9b["cases"]["capital_france_Paris_vs_Lyon"]
    stream_txt = (
        f"550B DeepSeek-V4.1 Out-of-Core Streaming (510.3 GB Ckpt):\n"
        f"• France fwd: {c_fr['forward_bytes_read_gb']:.1f} GB ({c_fr['forward_pct_of_510gb_ckpt']:.1f}% of disk), "
        f"{c_fr['experts_loaded']}/15,360 experts\n"
        f"• France 1-pass bwd: {c_fr['one_pass_bwd_wall_s']:.1f}s (0.00 GB SMB, {c_fr['est_speedup_vs_240_replays']:.0f}× faster!)\n"
        f"• Japan fwd: 93.7% RAM cache hit (1.43 GB SMB) | Peak RSS: {d9b['peak_rss_gb']:.1f} GB"
    )
    ax.text(
        0.02,
        0.97,
        stream_txt,
        transform=ax.transAxes,
        fontsize=7.2,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.96),
    )

    # ------------------------------------------------------------------
    # Panel D: Within-Expert Neuron Sparsity & Zero-Write Surgical Micro-Edit
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    nw_q = d9a["within_expert_neuron_analysis"]["wow_top_late_expert"]
    nf_q = d9a["within_expert_neuron_analysis"]["france_top_late_expert"]
    nw_ds = d9b["within_expert_fp4_neuron_audit"]

    ex_labels = [
        f"35B Qwen4\nWow! L{nw_q['layer']}:E{nw_q['expert']}\n(d_ff={nw_q['d_ff']})",
        f"35B Qwen4\nFrance L{nf_q['layer']}:E{nf_q['expert']}\n(d_ff={nf_q['d_ff']})",
        f"550B DeepSeek FP4\nWow! L{nw_ds['layer']}:E{nw_ds['expert']}\n(d_ff={nw_ds['d_ff']})",
    ]
    p50 = [
        100.0 * nw_q["n_neurons_for_50pct_causal"] / nw_q["d_ff"],
        100.0 * nf_q["n_neurons_for_50pct_causal"] / nf_q["d_ff"],
        100.0 * nw_ds["n_neurons_for_50pct_causal"] / nw_ds["d_ff"],
    ]
    p80 = [
        100.0 * nw_q["n_neurons_for_80pct_causal"] / nw_q["d_ff"],
        100.0 * nf_q["n_neurons_for_80pct_causal"] / nf_q["d_ff"],
        100.0 * nw_ds["n_neurons_for_80pct_causal"] / nw_ds["d_ff"],
    ]
    xd = np.arange(len(ex_labels))
    w2 = 0.34
    ax.bar(xd - w2 / 2, p50, w2, color="#7c3aed", label="% of expert neurons carrying 50% causal mass")
    ax.bar(xd + w2 / 2, p80, w2, color="#c4b5fd", edgecolor="#6d28d9", label="% of expert neurons carrying 80% causal mass")
    for i in range(len(xd)):
        ax.text(xd[i] - w2 / 2, p50[i] + 1.2, f"{p50[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.text(xd[i] + w2 / 2, p80[i] + 1.2, f"{p80[i]:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(xd)
    ax.set_xticklabels(ex_labels, fontsize=8.2)
    ax.set_ylim(0, 68)
    ax.set_ylabel("Fraction of Single Expert's Neurons (%)")
    ax.set_title("D. Within-Expert Causal Sparsity & 8-Neuron Surgical Edits")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    sq = d9a["surgical_micro_edit_comparison"]["q_null_top8_neurons"]
    sds = d9b["surgical_zero_write_edit"]
    surg_txt = (
        f"Zero-SGD 8-Neuron Surgical Micro-Edits (1 winning expert only):\n"
        f"• 35B Qwen4 (8/512 in L{sq['layer']}:E{sq['expert']} = 0.00005% of 35B): "
        f"Δmargin={sq['delta_margin']:+.2f} | Voice KL={sq['voice_kl']['mean_kl_nats']:.5f}\n"
        f"• 550B DeepSeek (8/2304 in L{sds['layer']}:E{sds['expert']} = 0.000007% of 550B): "
        f"Δmargin={sds['target_delta_margin']:+.2f} | Japan KL={sds['control_japan_kl_nats']:.6f}"
    )
    ax.text(
        0.02,
        0.61,
        surg_txt,
        transform=ax.transAxes,
        fontsize=7.2,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#fdf4ff", edgecolor="#d8b4fe", alpha=0.96),
    )

    for ext in ("png", "svg"):
        p = OUT_DIR / f"fig7_stage9_causal_localization.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
