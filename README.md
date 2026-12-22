# ml-research

An indie empirical lab built to test one core idea:

> **Fast causal localization** (figuring out *which* inputs trigger a bug, *which* neurons compute what, and *which* slots are vacant) turns neural network improvement into **surgical weight-space programming** — orders of magnitude faster, cleaner, and less destructive than blind global gradient fine-tuning or RL.

If you just want the plain-English story of everything we built, proved, broke, and learned (plus a practical guide on when to use RAG/tools vs. LoRA vs. dead-slot grafting), start with **[docs/RESEARCH_SYNTHESIS.md](docs/RESEARCH_SYNTHESIS.md)**.

## What We Built & Verified (Stages 1A → 4A)

Every claim below is backed by runnable code, saved JSON logs in `results/`, and **23/23 passing pytest unit tests**:

| Stage | Specimen | What We Proved | Headline Numbers | Script |
| :---: | :--- | :--- | :--- | :--- |
| **1A–1C** | Synthetic Capped-ReLU² MLP (`d_ff=256→4096`) | Gradient-SVD localizes circuits fast; cached frozen-residual + `Q_null` private-bus slot compilation scales as `O(1)` in FFN width. | `fast_slot_2L` at `d_ff=4096`: **`46.1×` fewer FLOPs** than AdamW (`26.7` vs `1,231` GFLOPs), `97.7%` base vs `93.2%`. | `exp1c_fast_slot_scaling.py` |
| **2A–2B** | Controlled GRU → Real 701k-param `274bot` `RLG3` | Real PPO GRUs have `31/256` dormant units; 3-stage Op-Amp law (`enc` compact, gain in LN-free GRU, unity-RMS actor) compiles circuits into real weights. | `62.5` vs `964.6` GFLOPs (`15.4×` fewer than AdamW); bit-exact `.rlg` binary export. | `exp2b_real_rlg3.py` |
| **2C** | Real 701k-param `274bot` `RLG3` | **Active counterfactual boundary probing** eliminates spurious `walk_grid` shortcuts (`18ms`, `33` lever queries); 3rd strictly 2-tick temporal GRU circuit compiles cleanly on top of C1+C2. | **`98.5%` C1 / `100.0%` C2**, `0.60` MaxDr (`25×` tighter than passive), `0.12` V(s)Dr (`38×` tighter than AdamW); C3 `100% → 0%` on recurrence ablation. | `exp2c_active_probing_and_temporal.py` |
| **2D (Door C)** | Real 701k-param `RLG3` in 4-Boss Combat Sim | **Autonomous closed-loop black-box RSI**: zero rule labels, action hints, feature lists, or lag hints. Autonomously discovers blind spots, probes levers, compiles circuits, and gatekeeps itself. | 400 unseen test fights: **`42.5% → 89.75%`** (beats hand-compiled `77.5%`, PPO `43.5%`, AdamW RSI `48.25%`) at **`11.7×` fewer FLOPs** than AdamW RSI (`263` active params). | `exp2d_closed_loop_rsi.py` |
| **3** | Sparse Top-K MoE + exact MXFP4 E2M1 (`E=8→64`) | Causally reproduced `jesdga95/basalt#3690` (exact-zero `w2`, `0` dead `w1`, `50/50 ±0.0`). Built **E8M0-ceiling-safe** shared-detector dead-`w2` compiler. | **`0` frozen neighbor weights corrupted** on MXFP4 re-quant (vs `34,887` for unclamped FP32!); `92.8%` base / `83.3%` All-10 / `74.2%` MinP (vs AdamW `84.4%` / `76.2%` / `49.4%`); **`10.2×` FLOP speedup** at `E=64`. | `exp3_moe_dead_w2.py` |
| **4A** | Sparse MoE (`Reasoning Core + Trivia Encyclopedia`) | Unified Zero-SGD Consumer-Pullback Cholesky Core Carving (`@shonuudle`) + Autonomous 1-Yard-Line Self-Repair + **Zero-Retraining Cartridge Merging** (`W_core + ΔW_A + ΔW_B`). | **`97%` cut (`26.2×` smaller)**: Trivia wiped `92.5% → 54.0%`, Core held `93.2%`. Self-repair recovers `+4.4%` at `99.4%` cut (`0` Core mutated). **Cartridge Merge drop: `-0.44%`** (vs `-9.81%` LoRA, `-12.35%` AdamW!). | `exp4a_carve_and_graft.py` |

## Quickstart

```bash
uv sync
uv run pytest -v                                             # Run all 23 unit tests (~70s on CPU)
uv run python -m ml_research.experiments.exp3_moe_dead_w2    # Stage 3: basalt#3690 forensics + E8M0-safe MoE compiler
uv run python -m ml_research.experiments.exp4a_carve_and_graft # Stage 4A: Carve -> Self-Repair -> Cartridge Merge
```

*(Real `274bot` `.rlg` checkpoints for Stages 2B–2D live in `artifacts/` and are gitignored; synthetic & MoE experiments run standalone with zero external assets.)*
