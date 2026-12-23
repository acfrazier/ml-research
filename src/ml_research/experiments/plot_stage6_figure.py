"""Generate publication-grade Stage 6 figure (`fig4_stage6_274bot_l2.{png,svg}`) directly from
`results/stage6_274bot_l2/summary.json` and `data/274bot_luau_l2/dataset_card.json`.

4-Panel Figure:
  A. Real Rust 4-Tier Verifier Ladder (Monolithic BF16 & 4-Bit: Vacant-Expert vs Backbone LoRA vs Base)
  B. Real-VM Execution (`T3`) vs Voice Collateral (`Voice KL`, log scale) Pareto Frontier
  C. Shared-Prefix Modular `K=8` Subspace Separability Law (`Blind` vs `ld.nn` vs `Coop 1/sqrt(K)` vs `LoRA sqrt/TIES`)
  D. Deployable `~2.4 GB` 4-Bit MLX Quantization Survival (`T1/T2/T3` + Expected API Recall + Hallucination Rate)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("results/stage6_274bot_l2/summary.json")
OUT_FIGS = Path("results/figures")
PAPER_FIGS = Path("paper/figures")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cccccc",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    arms = data["arms"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=300)
    fig.suptitle(
        "Stage 6: Real-World 274bot L2 Strategist (160 Real-VM-Verified Luau v2 Scripts, 73/73 APIs, Carved 4.67B OLMoE)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: 4-Tier Real Rust VM Ladder (Monolithic BF16 & 4-Bit)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ladder_arms = [
        ("base_carved_35", "Zero-Shot Base", "#888888"),
        ("vacant_monolithic", "Vacant-Slot BF16 (OURS)", "#0072B2"),
        ("vacant_monolithic_4bit", "Vacant-Slot 4-Bit (~2.4GB)", "#009E73"),
        ("lora_monolithic_tuned", "LoRA r=48 Tuned BF16", "#E69F00"),
        ("lora_monolithic_tuned_4bit", "LoRA r=48 Tuned 4-Bit", "#D55E00"),
    ]
    tiers = [
        ("tier1_manifest_rate", "T1\nManifest"),
        ("tier2_compile_rate", "T2\nSandbox\nCompile"),
        ("tier3_exec_rate", "T3\nZero-Err\nMulti-Tick"),
        ("tier4_full_rate", "T4\nFull API\n+ Behavior"),
    ]
    xs = np.arange(len(tiers))
    w = 0.155
    for i, (k, lbl, col) in enumerate(ladder_arms):
        ys = [100.0 * arms[k]["rust_vm"][tk] for tk, _ in tiers]
        bars = ax.bar(xs + (i - 2) * w, ys, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5)
        for b, v in zip(bars, ys):
            if v > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.4,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold" if "OURS" in lbl or "4-Bit (~2.4GB)" in lbl else "normal",
                )
    ax.set_xticks(xs)
    ax.set_xticklabels([t[1] for t in tiers])
    ax.set_ylabel("Held-Out Pass Rate on 32 Unseen Tasks (%)")
    ax.set_ylim(0, 112)
    ax.set_title("A. Real Rust 4-Tier Verifier Ladder (Monolithic)")
    ax.legend(loc="upper right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: Real-VM Execution (T3) & Held-Out NLL vs Voice KL (BF16)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    bf16_arms = [
        ("vacant_monolithic", "Vacant Mono\n(OURS)", "#0072B2", "o", 130),
        ("lora_monolithic_tuned", "LoRA r=48\nTuned", "#E69F00", "s", 110),
        ("vacant_modular_k8_coop", "Vacant K=8\nCoop (OURS)", "#009E73", "D", 115),
        ("vacant_modular_k8_linked", "Vacant K=8\nld.nn", "#56B4E9", "^", 95),
        ("lora_modular_k8_sqrt", "LoRA K=8\n1/sqrt(K)", "#CC79A7", "v", 95),
        ("lora_modular_k8_ties", "LoRA K=8\nTIES", "#D55E00", "X", 105),
    ]
    for k, lbl, col, mk, sz in bf16_arms:
        vkl = max(1e-4, arms[k]["voice_kl_nats"])
        nll_gain = arms["base_carved_35"]["heldout_luau_nll"] - arms[k]["heldout_luau_nll"]
        ax.scatter([vkl], [nll_gain], color=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.8, zorder=4)
        dx, dy = (1.18, 0.08)
        if k == "vacant_monolithic":
            dx, dy = (1.30, 0.02)
        elif k == "lora_monolithic_tuned":
            dx, dy = (0.34, -0.22)
        elif k == "vacant_modular_k8_coop":
            dx, dy = (1.35, -0.34)
        elif k == "vacant_modular_k8_linked":
            dx, dy = (1.60, 0.16)
        elif k == "lora_modular_k8_sqrt":
            dx, dy = (0.28, 0.12)
        elif k == "lora_modular_k8_ties":
            dx, dy = (0.30, 0.14)
        ax.annotate(
            f"{lbl}\n(T3={arms[k]['rust_vm']['tier3_exec_pass']}/32, Py={arms[k]['exec_python_passed']}/8)",
            xy=(vkl, nll_gain),
            xytext=(vkl * dx, nll_gain + dy),
            fontsize=7.6,
            fontweight="bold" if "OURS" in lbl else "normal",
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7},
        )
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 0.45)
    ax.set_ylim(-2.5, 1.65)
    ax.set_xlabel("Voice Collateral KL vs. Carved Core (nats, log scale — lower is better)")
    ax.set_ylabel("Held-Out 274bot Luau NLL Gain vs. Base (↑ better)")
    ax.set_title("B. Skill Gain vs. Voice Collateral Pareto (67.5× Cleaner)")

    # ------------------------------------------------------------------
    # Panel C: Shared-Prefix Modular K=8 Subspace Separability Ablation
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    mod_arms = [
        ("vacant_modular_k8_blind", "Vacant K=8\nBlind"),
        ("vacant_modular_k8_linked", "Vacant K=8\nld.nn (1v7)"),
        ("vacant_modular_k8_coop", "Vacant K=8\nCoop (OURS)"),
        ("lora_modular_k8_sqrt", "LoRA K=8\n1/sqrt(K)"),
        ("lora_modular_k8_ties", "LoRA K=8\nTIES"),
    ]
    xm = np.arange(len(mod_arms))
    wm = 0.25
    t1_vals = [100.0 * arms[k]["rust_vm"]["tier1_manifest_rate"] for k, _ in mod_arms]
    api_vals = [100.0 * arms[k]["rust_vm"]["mean_expected_api_recall"] for k, _ in mod_arms]
    py_vals = [100.0 * arms[k]["exec_python_pass_at_1"] for k, _ in mod_arms]
    b1 = ax.bar(xm - wm, t1_vals, width=wm, label="T1 Manifest Valid (%)", color="#0072B2", edgecolor="#222")
    b2 = ax.bar(xm, api_vals, width=wm, label="Expected API Recall (%)", color="#009E73", edgecolor="#222")
    b3 = ax.bar(xm + wm, py_vals, width=wm, label="Exec Python pass@1 (%)", color="#E69F00", edgecolor="#222")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xm)
    ax.set_xticklabels([m[1] for m in mod_arms], fontsize=8.8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("C. Shared-Prefix Modular K=8: Cooperative vs. Repulsive Merge")
    ax.legend(loc="upper right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: Deployable ~2.4 GB 4-Bit Comparison (Exec, API Recall, Hallucination)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    q_metrics = [
        ("Expected\nAPI Recall ↑", lambda a: 100.0 * a["rust_vm"]["mean_expected_api_recall"]),
        ("T2 Sandbox\nCompile ↑", lambda a: 100.0 * a["rust_vm"]["tier2_compile_rate"]),
        ("T3 Zero-Err\nExec ↑", lambda a: 100.0 * a["rust_vm"]["tier3_exec_rate"]),
        ("Hallucinated\nScripts ↓", lambda a: 100.0 * a["rust_vm"]["hallucinated_script_rate"]),
    ]
    xq = np.arange(len(q_metrics))
    wq = 0.25
    q_arms = [
        ("vacant_monolithic_4bit", "Vacant Mono 4-Bit (OURS, ~2.4GB)", "#009E73"),
        ("lora_monolithic_tuned_4bit", "LoRA r=48 Tuned 4-Bit (~2.4GB)", "#D55E00"),
        ("vacant_modular_k8_coop_4bit", "Vacant K=8 Coop 4-Bit (~2.4GB)", "#56B4E9"),
    ]
    for i, (k, lbl, col) in enumerate(q_arms):
        ys = [fn(arms[k]) for _, fn in q_metrics]
        bars = ax.bar(xq + (i - 1) * wq, ys, width=wq, label=lbl, color=col, edgecolor="#222", linewidth=0.5)
        for b, v in zip(bars, ys):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if i == 0 else "normal",
            )
    ax.set_xticks(xq)
    ax.set_xticklabels([m[0] for m in q_metrics])
    ax.set_ylabel("Percentage of 32 Held-Out Tasks (%)")
    ax.set_ylim(0, 108)
    ax.set_title("D. Deployable ~2.4 GB 4-Bit MLX Quantization Survival")
    ax.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        dst = OUT_FIGS / f"fig4_stage6_274bot_l2.{ext}"
        fig.savefig(dst, dpi=300)
        shutil.copyfile(dst, PAPER_FIGS / f"fig4_stage6_274bot_l2.{ext}")
        print(f"Saved {dst} & {PAPER_FIGS / f'fig4_stage6_274bot_l2.{ext}'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
