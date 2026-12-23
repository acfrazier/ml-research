# ml-research

An indie empirical lab built to test one core idea:

> **Fast causal localization** (figuring out *which* inputs trigger a bug, *which* neurons compute what, and *which* slots are vacant) turns neural network improvement into **surgical weight-space programming** — orders of magnitude faster, cleaner, and less destructive than blind global gradient fine-tuning or RL.

If you just want the plain-English story of everything we built, proved, broke, and learned (plus a practical guide on when to use RAG/tools vs. LoRA vs. dead-slot grafting), start with **[docs/RESEARCH_SYNTHESIS.md](docs/RESEARCH_SYNTHESIS.md)**.

## What We Built & Verified (Stages 1A → 4C)

Every claim below is backed by runnable code, saved JSON logs in `results/`, and **29/29 passing pytest unit tests**:

| Stage | Specimen | What We Proved | Headline Numbers | Script |
| :---: | :--- | :--- | :--- | :--- |
| **1A–1C** | Synthetic Capped-ReLU² MLP (`d_ff=256→4096`) | Gradient-SVD localizes circuits fast; cached frozen-residual + `Q_null` private-bus slot compilation scales as `O(1)` in FFN width. | `fast_slot_2L` at `d_ff=4096`: **`46.1×` fewer FLOPs** than AdamW (`26.7` vs `1,231` GFLOPs), `97.7%` base vs `93.2%`. | `exp1c_fast_slot_scaling.py` |
| **2A–2B** | Controlled GRU → Real 701k-param `274bot` `RLG3` | Real PPO GRUs have `31/256` dormant units; 3-stage Op-Amp law (`enc` compact, gain in LN-free GRU, unity-RMS actor) compiles circuits into real weights. | `62.5` vs `964.6` GFLOPs (`15.4×` fewer than AdamW); bit-exact `.rlg` binary export. | `exp2b_real_rlg3.py` |
| **2C** | Real 701k-param `274bot` `RLG3` | **Active counterfactual boundary probing** eliminates spurious `walk_grid` shortcuts (`18ms`, `33` lever queries); 3rd strictly 2-tick temporal GRU circuit compiles cleanly on top of C1+C2. | **`98.5%` C1 / `100.0%` C2**, `0.60` MaxDr (`25×` tighter than passive), `0.12` V(s)Dr (`38×` tighter than AdamW); C3 `100% → 0%` on recurrence ablation. | `exp2c_active_probing_and_temporal.py` |
| **2D (Door C)** | Real 701k-param `RLG3` in 4-Boss Combat Sim | **Autonomous closed-loop black-box RSI**: zero rule labels, action hints, feature lists, or lag hints. Autonomously discovers blind spots, probes levers, compiles circuits, and gatekeeps itself. | 400 unseen test fights: **`42.5% → 89.75%`** (beats hand-compiled `77.5%`, PPO `43.5%`, AdamW RSI `48.25%`) at **`11.7×` fewer FLOPs** than AdamW RSI (`263` active params). | `exp2d_closed_loop_rsi.py` |
| **3** | Sparse Top-K MoE + exact MXFP4 E2M1 (`E=8→64`) | Causally reproduced `jesdga95/basalt#3690` (exact-zero `w2`, `0` dead `w1`, `50/50 ±0.0`). Built **E8M0-ceiling-safe** shared-detector dead-`w2` compiler. | **`0` frozen neighbor weights corrupted** on MXFP4 re-quant (vs `34,887` for unclamped FP32!); `92.8%` base / `83.3%` All-10 / `74.2%` MinP (vs AdamW `84.4%` / `76.2%` / `49.4%`); **`10.2×` FLOP speedup** at `E=64`. | `exp3_moe_dead_w2.py` |
| **4A** | Sparse MoE (`Reasoning Core + Trivia Encyclopedia`) | Unified Zero-SGD Consumer-Pullback Cholesky Core Carving (`@shonuudle`) + Autonomous 1-Yard-Line Self-Repair + **Zero-Retraining Cartridge Merging** (`W_core + ΔW_A + ΔW_B`). | **`97%` cut (`26.2×` smaller)**: Trivia wiped `92.5% → 54.0%`, Core held `93.2%`. Self-repair recovers `+4.4%` at `99.4%` cut (`0` Core mutated). **Cartridge Merge drop: `-0.44%`** (vs `-9.81%` LoRA, `-12.35%` AdamW!). | `exp4a_carve_and_graft.py` |
| **4B** | Real Frontier FP4 Silicon (`3.83M` MoE neurons) + 3 Real `omp` LoRAs | Streaming forensics on `DeepSeek-V4.1-Flash` (MXFP4) & `Inkling-2-Mini` (NVFP4, 3× looped) + exact QR-SVD X-ray of real `Qwen4-35B-A3B` & `Inkling-2-Mini` `omp` LoRAs. | **Two-factor `basalt#3690` law:** `0` dead `w2` across `3.83M` SwiGLU FP4 neurons (needs *both* shared-neuron FP4 *and* hard-zero ReLU²). `Qwen4` LoRA puts `100%` energy on sacred backbone (`30.5%` fragile DeltaNet, `54.6%` Rank-1, `60%` in `L20–39`); `Inkling` pushes `66.8%` energy out of 3×-looped layers into `L18–23`. | `exp4b_real_metal_forensics.py` |
| **4B-2** | Live `Qwen4-35B-A3B` on Apple Silicon Metal (10-arm surgical LoRA factorial) | Scale-preserving GGUF LoRA surgery (`Depth × DeltaNet × Rank`) + zero-reload hot-swap eval on real held-out `omp/19.8.6`, 45-needle/6k-token Copy-Memory, Voice KL, and disjoint `llama-perplexity`. | **`raw_svd_r8`** keeps **`99.8%`** `omp` NLL gain at **`2.76×` smaller** (`50.2 → 18.2 MB`). **`no_deltanet_r8`** (`15.3 MB`) hits **`100%` (`12/12`) clean `omp`** & halves tokens (`538 → 275`, `45/45` CopyMem). **`late_only_r8`** (`L20–39`, no DeltaNet, `7.6 MB`) slashes Voice KL **`6.26×`** (`1.365 → 0.218 nats`, `0` loops, `3.20×` higher `OMP/VKL` efficiency!). | `exp4b2_qwen4_ab_surgery.py`, `exp4b2_ppl_factorial.py` |
| **4C (Real 7B PoC)** | Real Pretrained BF16 `OLMoE-1B-7B-0125-Instruct` (`6.92B`, `1.05M` MoE neurons) on MLX Metal | **End-to-End Real-Metal Proof-of-Concept:** Zero-SGD cascading FP64 Cholesky carving (`6.92B → 2.41B / 1.77B`) + **Zero-SGD Virtual-Bias `SwiGLU` Hardware Gate** + disjoint vacant-expert cartridge compilation (`274bot_luau` + `win95_68k`) + **zero-retraining A+B merge** vs matched-budget (`6.29M`) full/late Backbone LoRA. | **Carving (`0` SGD):** `70%` cut (`2.41B`) beats magnitude by **`500×` Core PPL** (`+3.21` nat Trivia selectivity); `80%` (`1.77B`) beats magnitude by **`2,160×`**. **Merged `A+B` (`0` SGD, `0` core weights mutated):** `vacant_expert_slot` sweeps every metric — **`69.2%` Luau / `63.6%` Win95 API** (vs LoRA `19.2%/36.4%` & `3.9%/36.4%`), **`7.2×–8.8×` less merge NLL interference** (`+0.079/+0.096`), **`6.9×` less Core forgetting** (`+0.083`), **`8.3×` less Voice KL** (`0.068`, `93.0%` argmax), **`2×` faster compile**! | `exp4c_real_7b_carve_graft_merge.py` |

## Quickstart

```bash
uv sync
uv run pytest -v                                             # Run all 29 unit tests (~110s on CPU/Metal)
uv run python -m ml_research.experiments.exp3_moe_dead_w2    # Stage 3: basalt#3690 forensics + E8M0-safe MoE compiler
uv run python -m ml_research.experiments.exp4a_carve_and_graft # Stage 4A: Carve -> Self-Repair -> Cartridge Merge
```

*(Real `274bot` `.rlg` checkpoints for Stages 2B–2D live in `artifacts/` and are gitignored; synthetic & MoE experiments run standalone with zero external assets.)*
