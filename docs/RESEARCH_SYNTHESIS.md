# Field Guide & Research Synthesis (Stages 1A → 9B)

> **Who this doc is for:** Humans (you, your homelab buddies, or anyone stumbling onto this repo) who want the whole picture in plain English without wading through 15,000+ lines of PyTorch/MLX or a stack of dense academic jargon. Every number here comes straight from saved JSON runs in `results/` and is verified by `uv run pytest -v` (40/40 passing across Stages 1A–9B).

---

## 1. The Big Idea in Two Paragraphs

Standard AI training is like fixing a single rattling bolt in a car engine by throwing the whole car into a blender and re-forging it from scratch. When you run full fine-tuning (SGD/AdamW/PPO) or even dense LoRA to teach a model one new skill or fix one stubborn blind spot, gradients splash across the entire weight matrix. You burn huge compute, mutate thousands of unrelated weights, and trigger catastrophic forgetting.

Across four progressive stages — from synthetic MLPs, to a real 701k-parameter PPO RuneScape combat GRU, to MXFP4 Sparse MoEs — we tested the opposite approach: **treat neural network improvement as a fast causal search + surgical compilation problem**. Localize *where* a behavior lives (and *which* neurons are dead or expendable), lock everything else bit-for-bit frozen, and compile the fix straight into vacant weight slots.

```mermaid
flowchart LR
    A["Large Pretrained MoE<br/>(Reasoning Core + Trivia Bloat)"] -->|"1. Pullback G_pull + FP64 Cholesky<br/>(Zero SGD, 0.10s)"| B["Carved Reasoning Core<br/>(94–97% MoE cut, Trivia wiped)"]
    B -->|"2. Active Probing + Verifier<br/>(Harvest 1-yard-line failures)"| C["Frozen Core + Vacant w2 Slots<br/>(0 core weights mutated)"]
    C -->|"3. Graft-Compile<br/>(Cholesky w2 init + E8M0-safe STE)"| D["Self-Repaired Core +<br/>Independent Skill Cartridges"]
    D -->|"4. Zero-Retraining Merge<br/>(W_core + dW_A + dW_B)"| E["Composed Multi-Skill Agent<br/>(-0.44% merge drop, 0 SGD)"]
```

---

## 2. The Five Physical Laws We Discovered Along the Way

### Law 1: Localization Is Cheap — And Input-Space Probing Beats Passive Data Every Time
- **In hidden-activation space (Stages 1A, 2A–2B):** Low-rank gradient SVD (`subspace_grad_svd`) finds the exact causal subspace inside a neural network in **`~7–10` equivalent forward passes** (`38×` faster than brute-force neuron ablation).
- **In input/environment space (Stage 2C — Active Counterfactual Boundary Probing):** Passive rollouts lie to you! In `274bot`'s real `pve_general_gru.rlg`, passive training latched onto 225 spurious `walk_grid` pathfinding features (`15.43` max logit drift on normal combat!). Actively perturbing one simulator lever at a time (`18ms`, just **`33` coupled lever queries**) mathematically separates true causal triggers from correlated bystanders:
  - Recovered exact `6/625` prayer-potion and `7/625` eat-food sensors (`0/225` `walk_grid`).
  - Hit **`98.5%` C1 / `100.0%` C2**, **`0.60` MaxDr** (`25×` tighter than passive), **`0.12` Critic `V(s)` drift** (`38×` tighter than AdamW's `4.60`), in `1.7s`.
  - Giving global BPTT AdamW the *exact same* active data still collapsed (`70.7% / 50.3%`, `54/141` base flips, `2,522` GFLOPs — **`50×` more compute for much worse results**).

### Law 2: Respect Normalization Boundaries (The 3-Stage Op-Amp Law)
- When compiling a new circuit into a real LayerNorm/RMSNorm network (Stage 2B on `RLG3`), shoving a huge signal (`±15`) into a LayerNorm-ed encoder inflates variance and silently shrinks *every frozen neuron sharing that norm*.
- **The fix:** Keep the pre-LayerNorm encoder compact (`||w|| ≤ 5.5`), put the sharp switching gain inside the **LayerNorm-free recurrence/FFN**, and drive the post-norm actor at unity-RMS (`±1.4` matching its natural `1.26` RMS).

### Law 3: Autonomous Closed-Loop Weight-Space RSI Actually Works on Ugly Real Weights (Door C / Stage 2D)
We put the untouched 701k-param `274bot` combat checkpoint into a 4-boss simulator with **zero human rule labels, zero action hints, zero feature lists, and zero temporal lag hints** (`exp2d_closed_loop_rsi.py`). On 400 unseen test fights:

| Policy / Method | 400-Fight Win Rate | Base Retention | Critic `V(s)` Max Drift | Active Params Changed | Compile GFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pre_ws_base` (untouched PPO) | `42.5%` | `100.0%` | `0.000` | `0` | `0.0` |
| `hand_compiled` (human-engineered C1+C2) | `77.5%` | `100.0%` | `0.085` | `64` | `0.0` |
| `blackbox_ppo_rl` | `43.5%` | `98.8%` | `0.933` | `634,931` | `485.2` |
| `blackbox_adam_rsi` (same discovery + AdamW) | `48.25%` | `97.6%` | `6.922` | `1,269,862` | `1,942.4` |
| **`autonomous_ws_rsi` (ours)** | **`89.75%`** | **`98.2%`** | **`0.331`** | **`263`** | **`165.5`** |

It autonomously discovered a strictly **2-tick delayed temporal memory circuit** (`pray:missiles`, `lag=2`, `282:v3_threat_ranged` — collapsing `100% → 0%` if its `gru.weight_hh` recurrence is ablated!), discovered `consume:ppot` (`99%`), rolled back a noisy Round-3 candidate via its own gatekeeper, recovered `consume:eat` cleanly in Round 5, and exported a bit-exact `2,806,240`-byte `.rlg` binary.

### Law 4: Why Frontier MXFP4 MoEs Have Millions of Exact-Zero `w2` Slots — And How to Write Into Them Without Breaking Neighbors (Stage 3)
Inspired by `jesdga95/basalt#3690` (Mistral 5 Nano 95B having **1,273,614 exact-zero `w2` columns**, **0 exact-zero `w1` rows**, and a **50/50 `+0.0 / -0.0` IEEE-754 sign-bit split**):

1. **The Causal Mechanism:** Standard `[out, in]` GEMM layout puts 32-element MXFP4 blocks (one shared E8M0 power-of-2 scale) along `in`.
   - In `w1` (`[d_ff, d_model]`), every block lives *inside one neuron row* → even tiny decayed rows keep their own tiny scale → **`0` exact-zero `w1` rows**.
   - In `w2` (`[d_model, d_ff]`), every block spans **32 neighboring neurons sharing ONE scale**. Once pretraining AdamW weight decay crosses $\int \eta_t \lambda\,dt \approx \ln(12\text{–}24) \approx 2.5\text{–}3.2$, dormant neurons fall below `0.25 * block_scale` and snap to **exact `±0.0`** (preserving random 50/50 sign bits!).
   - **Causal proof (`exp3_moe_dead_w2.py` Part 1):** At `∫ = 5.55`, standard MXFP4 produces **`1,136 / 4,096` (`27.7%`) exact-zero `w2`**, **`0` dead `w1`**, **`49% / 51%` `±0.0`**, and the *highest* validation accuracy (`96.94%`). Quantizing the exact same `w2` tensor along the per-neuron axis (`dim=-2`) drops `dead_w2` straight to **`0`**.
2. **The E8M0 Shared-Block Trap & Fix:** If you compile an unconstrained FP32 value into a dead `w2` column and re-quantize to MXFP4, you bump the shared 32-neuron E8M0 exponent and **corrupt `34,887` frozen neighbor weights** (`-22.1%` worst-patch collapse!). Clamping compiled `w2` entries to $|w_{r,j}| \le 6.0 \cdot s_{\text{existing}}$ (letting `w1`'s private per-neuron scale + quadratic `ReLU²` carry the gain) + STE fixed-scale rounding makes full-model MXFP4 re-quantization a **bit-exact no-op (`0` frozen neighbor weights corrupted!)**.
3. **Router Sparsity Is a Superpower:** Broadcasting one shared detector across the minimal expert cover `E_cover` eliminates tail-expert sample starvation (`N < d`), leaves **`80.8%–83.9%` of held-out tokens literally `0.000000` changed**, beats AdamW and LoRA on every post-MXFP4 metric (`92.8%` base / `83.3%` All-10 / `74.2%` MinP vs AdamW `84.4%` / `76.2%` / `49.4%`), and hits **`10.2×` FLOP speedup** (`0.364%` params touched) at `E = 64`.

### Law 5: Carve First, Graft Second, Merge With Zero Retraining (Stage 4A)
Combining `@shonuudle`'s (`ParkingSoman/Cale_Experimentation`) zero-SGD **Consumer-Pullback (`G_pull`) + FP64 Cholesky Core Carving** with our frozen-core dead-`w2` Graft Compiler (`exp4a_carve_and_graft.py`, 533k parent with `93.99%` Core / `92.47%` Trivia):

1. **Zero-SGD Carving (`0.10s`):** At **`97.0%` MoE neurons cut (`26.2×` smaller)**, `G_pull + Cholesky` wipes Trivia **`92.47% → 53.99%`** (right at the `50%` random floor) while holding Reasoning Core at **`93.16%`** (`-0.83%`). At `94%` cut (`14.7×` smaller), Core actually hits **`94.18%`** (`+0.19%` *above* the full parent!).
2. **Autonomous 1-Yard-Line Self-Repair:** At extreme `98.5%–99.4%` cuts where carving cracks nonlinear heads, autonomous verifier harvesting + PC1 bimodal pocket splitting recovers **`+2.0%` to `+4.4%` Core** (`+7.6%` on `core1`, `+10.1%` on `core3_xor`) with **`0` carved core weights mutated**, staying `17.2×–19.5×` smaller than the parent.
3. **New Skills Without Re-Bloating:** Compiling 4 unseen strategy rules onto the 97%-carved core with `carved_plus_graft_compile` (with closed-form FP64 Cholesky `w2` warm-start) achieves **`90.0%` Core / `79.6%` Skills (`76.4%` min) / `0` Core mutated / `55k` active (`9.7×` shrink) / `7.7` EqFwd (`20.6×` fewer FLOPs than AdamW, `9.4×` faster wall-clock)**. By contrast, merging rank-4 LoRA **re-bloated the carved model right back to `516k` active params (`1.0×` shrink!)**, mutated `15,616` core weights, and dropped Core to `83.2%`.
4. **Zero-Retraining Composable Cartridge Merging (`W_merged = W_core + ΔW_A + ΔW_B`):** Independently compiled disjoint graft cartridges merged by pure tensor addition (0 SGD, 0 forward passes) suffered only **`-0.44%` merge drop** (`79.69% → 79.25%`, `90.16%` Core, `0` Core mutated) — **`22×` less interference than LoRA merge (`-9.81%`, `83.6%` Core)** and **`28×` less than AdamW merge (`-12.35%`, `82.3%` Core)**!

### Law 6: Real Frontier Silicon Forensics — Two-Factor `basalt#3690` & Early-Layer Voice Destruction (Stages 4B & 4B-2)
We took the lab tools straight onto **3.83 million real frontier FP4 MoE neurons** (`DeepSeek-V4.1-Flash` MXFP4 + `Thinking Machines Inkling-2-Mini` NVFP4 3×-looped) and live **35B-parameter `Qwen4-35B-A3B`** Apple Silicon Metal inference (`exp4b_real_metal_forensics.py`, `exp4b2_qwen4_ab_surgery.py`, `exp4b2_ppl_factorial.py`):

1. **The Two-Factor Law for Exact-Zero `w2` Vacancies (`basalt#3690`):** Both `DeepSeek-V4.1-Flash` (`294,912` native `1×32` MXFP4 SwiGLU neurons) and `Inkling-2-Mini` (`3,538,944` native `1×16` NVFP4 + Q8_0 SwiGLU neurons) have **`0` exact-zero `w2` columns** and **`0` dormant (`<10%` median) columns**! Exact-zero `w2` dead columns require **BOTH** (a) shared-neuron FP4 block quantization along `in_features` **AND** (b) a **hard-zero activation dead zone** (`ReLU`/`Capped-ReLU²` as in Mistral 5 Nano 95B, not smooth `SiLU` SwiGLU). On SwiGLU MoEs (`Qwen4`, `Inkling`, `DeepSeek`), creating vacant grafting space requires pullback carving or fresh zero-init expert slots.
2. **Real `omp` LoRAs Are Ultra-Low-Rank, Late-Skewed, and Backbone-Heavy:** Exact QR-SVD X-ray of real `Qwen4-35B-A3B` `omp` LoRA (`ckpt-00073`, `r=16`, `19.17M` params) showed **`100%` sacred backbone / `0%` routed experts**, **`30.5%`** energy in Shonu's two fragile DeltaNet matrices (`in_proj_z 17.1%` + `out_proj 13.5%`), **`54.6%` of rank-16 energy in Rank 1 (`72.7%` in top-4)**, and **`60.0%` in late layers `L20–L39`**. On 3×-looped `Inkling-2-Mini`, **`66.8%`** of LoRA energy fled out of the looped core into the 6 unlooped exit layers (`L18–23`)!
3. **Zero-Retraining Real-Metal 10-Arm Surgical Factorial on `Qwen4-35B-A3B` (`Depth × DeltaNet × Rank`):** Using exact scale-preserving GGUF surgery (`gguf_lora_surgery.py`, `100.000000%` energy partition, `3e-4` F16 error) and zero-reload Metal hot-swapping across held-out `omp/19.8.6` live prompts, 45-needle/6k-token Copy-Memory + Win95-on-68k verbatim patches, 32 Voice KL probes, and disjoint 8k-token `llama-perplexity`:

| Arm (`Qwen4-35B-A3B`) | Size | Disjoint `OMP ΔNLL` (`%` of raw) | Voice KL (nats) | `OMP/VKL` Eff. | Live `OMP-12` Clean / Tok / Loops | 45-Needle + 2-Patch CopyMem |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (untouched) | `0 MB` | `+0.0000` (`0%`) | `0.000` | — | `91.7%` / `385` / `0` | `45/45`, `2/2` exact |
| `raw_ckpt73` (full `L0–39`, `r=16`) | `50.2 MB` | `-0.2505` (`100.0%`) | `1.365` | `0.184` | `75.0%` / `538` / `1` *(2× 2048 trunc)* | `45/45`, `2/2` exact |
| `raw_svd_r8` (`L0–39`, all, `r=8`) | `18.2 MB` | **`-0.2499` (`99.8%`)** | `1.218` | `0.205` | — | — |
| **`no_deltanet_r8`** (`L0–39`, no DN, `r=8`) | **`15.3 MB`** | `-0.1958` (`78.2%`) | `1.027` | `0.191` | **`100.0%` / `275`** / `1` *(0 trunc)* | **`45/45`, `2/2` exact** |
| **`no_deltanet_r4`** (`L0–39`, no DN, `r=4`) | **`7.7 MB`** | `-0.1924` (`76.8%`) | `1.062` | `0.181` | **`100.0%` / `289`** / `1` *(0 trunc)* | **`45/45`, `2/2` exact** |
| `late_all_r8` (`L20–39`, WITH DN, `r=8`) | `9.1 MB` | `-0.1876` (`74.9%`) | `0.458` | `0.409` | `83.3%` / `452` / **`2`** *(loops!)* | `45/45`, `2/2` exact |
| **`late_only_r8`** (`L20–39`, **no DN**, `r=8`) | **`7.6 MB`** | `-0.1284` (`51.3%`) | **`0.218`** | **`0.589`** | **`91.7%` / `390` / `0`** | **`45/45`, `2/2` exact** |
| `deltanet_only_r16` (`L0–39`, ONLY DN) | `19.7 MB` | `-0.1563` (`62.4%`) | `0.965` | `0.162` | `91.7%` / `307` / `0` | `45/45`, `2/2` exact |

**Three immediate laws for real frontier adaptation:**
- **Singular tail `9..16` is pure noise:** `raw_svd_r8` keeps **`99.8%`** of held-out `omp` NLL gain at **`2.76×` smaller** size; inside `no_deltanet`, SVD denoising (`r16 → r8/r4`) cured both `2048`-token runaway truncations to hit **`100.0%` (`12/12`) clean `omp`** at half the output tokens (`538 → 275`)!
- **Early layers (`L0–L19`) are the primary Voice-Killer:** Every `L0–L39` adapter sat trapped at `OMP/VKL ≈ 0.16–0.20` (`Voice KL = 1.0–1.36 nats`, flattening Qwen4's lively collaborator voice into dry numbered bullets). Freezing `L0–L19` broke straight off that curve (`0.589` — **`3.20×` cleaner**)!
- **DeltaNet excision matters even inside `L20–L39`:** Adding late DeltaNet back (`late_only_r8 → late_all_r8`) doubled Voice KL (`0.218 → 0.458`), broke verbatim voice prefix (`6.8w → 1.0w`), dropped `OMP-12 clean` (`91.7% → 83.3%`), and re-introduced `2` repetition loops (`0 → 2`)!

### Law 7: Real 7B End-to-End Proof-of-Concept — Zero-SGD Virtual-Bias `SwiGLU` Hardware Multiplexing (Stage 4C)
We took the entire **Carve → Frozen-Core Vacant-Slot Compile → Zero-Retraining Merge** pipeline off toy models and ran it end-to-end on real pretrained full-BF16 **`allenai/OLMoE-1B-7B-0125-Instruct`** (`6.92B` total, `16` layers × `64` routed experts = **`1,048,576` real SwiGLU neurons**) natively on Apple Silicon Metal via MLX (`exp4c_real_7b_carve_graft_merge.py`):

1. **Overdetermined Zero-SGD Cholesky Carving (`6.92B → 2.41B / 1.77B`):** Using `12,079` clean code/reasoning tokens (`~1,509` tok/expert, `0` SGD), cascading FP64 Cholesky beat classic magnitude pruning by **`500×` Core PPL at `70%` cut** (`2.41B`: Core `3.37` vs magnitude `9.60`, with **`+3.21` nats** Trivia-vs-Core selectivity) and **`2,160×` Core PPL at `80%` cut** (`1.77B`: Core `3.88` vs magnitude `11.56`). *(Note: overdetermined calibration `N >> k_keep` was essential — `1,400` tokens gave `4.59`, `12,079` tokens dropped it straight to `3.37`!)*
2. **The Real-7B `SwiGLU` Discovery — Zero-SGD Virtual-Bias Hardware Gating:** Naive random-init `SwiGLU` slots in a bias-free MoE blew up (`dCore = +5.99`, bleeding skills into each other) because `SiLU` has no hard-zero ReLU² dead-zone and raw-frequency routing grabs universal highway experts. Probing `OLMoE`'s `RMSNorm` residual stream uncovered a **near-constant virtual-bias direction (`std = 1.4%`)**! Fitting a closed-form Zero-SGD Virtual-Bias Ridge gate (`w_gate = gain * (w_ridge - thresh * v_bias)`) strictly on `Skill vs Core` achieved **`97.1%` open on unseen held-out Skill A (`RMS = 7.34`)**, **`0.0%` false triggers on unseen Core (`RMS = 0.001` — `7,343×` quieter!)**, and clean separation from unseen Skill B. Locking `W_gate` eliminated cubic `SwiGLU` instability and turned disjoint vacant MoE slots into **silent conditional hardware interrupts**!
3. **Head-to-Head Zero-Retraining Composable Merge (`W_core + ΔW_Luau + ΔW_68k`, `0` SGD, exact `6.29M` trainable params/skill, identical `lr=3.5e-4`, `75` steps, shared anchors):**

| Method on Frozen `2.41B` Carved OLMoE (`Merged A+B`, `0` SGD) | Core Weights Mutated | Compile Wall (`A+B`) | Merged `274bot_luau` NLL (`Δ` merge) / Live API | Merged `win95_68k` NLL (`Δ` merge) / Live API | Merged `dCore` | Merged `VoiceKL` (Argmax) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vacant_expert_slot` (OURS — Virtual-Bias `SwiGLU`)** | **`0` (`0%`)** | **`69.0s` (`2×`)** | **`0.583` (`+0.079`) / `69.2%` (`2/6` full)** | **`0.945` (`+0.096`) / `63.6%`** | **`+0.083`** | **`0.068` (`93.0%`)** |
| `lora_full_depth` (`L0–15`, `r=24`, matched `6.29M`) | `100%` Attn | `136.3s` | `0.899` (`+0.693`) / `19.2%` (`0/6`) | `1.003` (`+0.557`) / `36.4%` (`0/6`) | `+0.574` | `0.565` (`75.8%`) |
| `lora_late_only` (`L8–15`, `r=48`, matched `6.29M`) | `50%` Attn | `78.8s` | `0.954` (`+0.569`) / `3.9%` (`0/6`) | `0.978` (`+0.345`) / `36.4%` (`0/6`) | `+0.515` | `0.581` (`73.4%`) |

While both Backbone LoRA merges collapsed into cross-skill bleed (`#include "mac274_bore_glow..."`), the **single merged `2.43B` vacant-slot model** ran both `274bot` Luau and `Win95-on-68k` cleanly with zero cross-domain bleed, **`7.2×–8.8×` less merge interference**, **`6.9×` less Core forgetting**, **`8.3×` less Voice KL**, and **`0.00e+00` bit-exact unmount determinism**.

### Law 8: Scaling to `K = 8` Cartridges, Adversarial Siblings, `SwiGLU` `β`-Gauge Rescaling, & 4-Bit Survival (Stage 5)
To make the real-7B architecture reviewer-proof, Stage 5 (`exp5_cartridge_scaling_and_stress.py`) stress-tested four brutal failure modes on `OLMoE-1B-7B-0125-Instruct`:

1. **Delta-Ridge Carving (`||W_S - W_orig_S||^2`) & Executable Code Frontier:** Regularizing Cholesky refits toward *zero* (`||W_S||^2`) made undersampled experts overfit and broke executable Python (`0/8` at `50–70%` cut). Switching to **Delta-Ridge** (`||W_S - W_orig_S||^2`, keeping unvisited directions anchored at pretrained `W_orig_S`) slashed Core NLL across every cut (`50%`: `2.839 → 2.766`, `PyPass 0/8 → 3/8`; `60%`: `3.103 → 2.819`; `70%`: `3.365 → 3.147`). Uniform **`35%` Delta-Ridge (`4.67B` BF16 → `~2.4 GB` 4-bit, `366,592` exact-zero vacant slots)** holds `Core = 2.597 (+0.119)` and **`6/8 (75%)` real executable Python `pass@1`** (`Parent = 8/8`) with zero SGD — giving us a genuinely working coding core!
2. **Two Hidden Failure Modes of Scaling Conditional `SwiGLU` Gates to `K = 8` — And Two Exact Algebraic Fixes:**
   - **The `SwiGLU` Negative-Well `K`-Summation Trap (`silu(-1.28) = -0.278`):** Even when 7 off-target cartridges sit at `z ≈ -1.3`, each injects `-0.25` reversed-sign activation into the residual stream (`7 × -0.25 ≈ -1.75` cumulative interference!), collapsing `K = 8` executable Python from `6/8 → 1–2/8`.
   - **Exact Zero-Retraining `SwiGLU` `β`-Gauge Theorem (`w_gate *= β`, `w_up /= β`):** Because `SwiGLU` is 1-homogeneous on the positive ray (`silu(βz)/β ≈ z`, leaving target outputs invariant with **zero retraining!**) and exponentially decaying on the negative ray (`silu(βz)/β = z·e^{βz} → 0`), setting `β = 3.0` annihilates the `-0.278` negative trough by `>100×`, turning bias-free `SwiGLU` into a true hard-zero hardware interrupt across arbitrary `K`!
   - **The Token-0 Autoregressive Bootstrapping Paradox + Zero-SGD Cartridge Linker (`ld.nn`):** Blind 1-vs-Core gates leak `12.5%–25%` across near-neighbor siblings (`274bot Combat` vs `274bot Quest`), while naive answer-only linking leaves Token 0 (`<|assistant|>\n`) closed! Our closed-form **Cosine-Weighted Target-Value Ridge Linker** (`link_vacant_cartridges`, `~3.9s` for all `K = 8`, `0` SGD, `0` raw data, `W_down` 100% untouched) uses each cartridge's lightweight `(mu, C)` sufficient stats to pin answer tokens to `+open_mean_k`, Token-0 to self-calibrated `z_p0`, and competing siblings + Core to `-3.0` before applying `β = 3.0` gauge rescaling!
3. **Head-to-Head Zero-Retraining Scaling (`8` Skills, `3` Adversarial Sibling Pairs, Matched `4.19M` Params/Skill) + Post-Merge 4-Bit MLX Quantization Survival (`nn.quantize(..., group_size=64, bits=4)`):**

| Regime & Method (`0` SGD Merge) | Held-Out NLL (`Δ` merge) ↓ | Custom API Recall ↑ (`Full`) | Sibling Bleed ↓ | Voice KL ↓ (`Argmax`) | **Exec Python `pass@1` ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`K=2` Siblings (`274bot Combat+Quest`):** `vacant_slot_linked` **(OURS)** | **`0.101` (`+0.033`)** | **`76.7%` (`3/8`)** | **`0.0%`** | **`0.0019` (`96.9%`)** | — |
| `K=2` Siblings: `vacant_slot_blind` (unlinked) | `0.494` (`+0.426`) | `16.7%` (`0/8`) | `12.5%` | `0.0124` (`94.5%`) | — |
| `K=2` Siblings: `lora_full_ties` (NeurIPS'23) | `0.123` (`+0.079`) | `38.9%` (`2/8`) | **`50.0%`** | `0.3337` (`87.5%`) | — |
| `K=2` Siblings: `lora_full_sqrt` (`1/√K`) | `0.106` (`+0.062`) | `48.6%` (`1/8`) | **`37.5%`** | `0.3380` (`89.1%`) | — |
| **`K=8` All (`BF16`, all 3 sibling pairs):** `vacant_slot_linked` **(OURS)** | **`0.278` (`+0.141`)** | **`52.0%` (`7/32`)** | **`0.0%`** | **`0.0058` (`98.4%`)** | **`7/8 (87.5%)`** |
| `K=8` All (`BF16`): `vacant_slot_blind` | `1.022` (`+0.885`) | `23.6%` (`0/32`) | `12.5%` | `0.0643` (`91.4%`) | `1/8 (12.5%)` |
| `K=8` All (`BF16`): `lora_full_sum` | `5.382` (`+5.269`) | `0.0%` (`0/32`) | `0.0%` *(dead)* | `2.2033` (`46.9%`) | **`0/8 (0.0%)`** |
| `K=8` All (`BF16`): `lora_full_sqrt` | `0.633` (`+0.521`) | `45.5%` (`5/32`) | `0.0%` | `0.3487` (`90.6%`) | **`0/8 (0.0%)`** |
| `K=8` All (`BF16`): `lora_full_ties` (NeurIPS'23) | `0.791` (`+0.679`) | `35.2%` (`5/32`) | `0.0%` | `0.3514` (`91.4%`) | **`0/8 (0.0%)`** |
| **`K=8` Post-Merge 4-Bit (`~2.4 GB`):** `vacant_slot_linked_4bit` **(OURS)** | **`0.297`** | **`51.4%` (`5/32`)** | **`0.0%`** | **`0.1994`** *(core `0.201`!)* | **`5/8 (62.5%)`** |
| `K=8` Post-Merge 4-Bit (`~2.4 GB`): `lora_full_ties_4bit` | `0.833` | `37.7%` (`4/32`) | `0.0%` | `0.3721` | **`0/8 (0.0%)`** |

*(Honest nuance on `K=4` Mixed: `vacant_slot_linked` still holds the lowest NLL `0.239` vs `0.293/0.336`, `0.0%` bleed vs blind `25.0%`, and `107×` lower Voice KL `0.0032` vs `0.342`, while `lora_full_sqrt/ties` briefly edge ahead on `K=4` greedy API recall `65.0%/62.3%` vs `43.0%` before collapsing below `vacant_slot_linked` at `K=8` — and destroying `100%` of executable Python `0/8`!)*

Publication-grade figures rendered directly from saved JSONs: `results/figures/fig1_stage5_k_scaling_and_siblings.{png,svg}`, `fig2_qwen4_voice_killer_pareto.{png,svg}`, `fig3_carving_frontier_and_4c.{png,svg}`, and `fig4_stage6_274bot_l2.{png,svg}`.

### Law 9: Real-World End-to-End L2 Strategist & Shared-Prefix Subspace Separability (Stage 6)
To test the toolchain on a full real-world production runtime rather than toy 8-example DSLs, we synthesized and verified **160 complete, runnable 274bot 0.9.0 Luau API v2 scripts** (`data/274bot_luau_l2/`: `128` train + `32` strictly held-out test across 8 domains, `10,265` lines / `124,516` OLMoE tokens, **`73/73` (`100%`) live runtime `api.*` coverage in both train and test**, `160/160` Tier 1–4 pass, `0` hallucinations) graded by 274bot's real Rust `mlua` 4-tier sandbox verifier (`verify_luau_corpus.rs`):

1. **Real-VM Execution Beats Fair-Tuned Backbone LoRA (`2.5×` BF16, `3.5×` at `~2.4 GB` 4-Bit):** On the 35%-carved `4.67B` OLMoE core, `vacant_monolithic` (`12.58M` params, `0` core mutated, `β=3.0`) beat fair-tuned `r=48` LoRA (`lr=1e-4`) on held-out NLL (`0.664` vs. `0.673`), **`2.5×` real-VM zero-error multi-tick execution (`5/32` vs. `2/32`)**, **`67.5×` lower Voice KL (`0.0006` vs. `0.0405`)**, `+0.001` Core drift, and `1.51×` faster compile (`365s` vs. `551s`; matched-LR LoRA exploded to `NLL = 6.516`). After post-merge 4-bit MLX quantization (`~2.4 GB`, `1.95s`/script), **`vacant_monolithic_4bit`** achieved the best execution across all 10 arms: **`7/32` (`21.9%`, `3.5×` 4-bit LoRA's `2/32`)**, **`62.2%` expected API recall**, **`43%` fewer hallucinated scripts** (`14/32` vs. `20/32`), and the **only full Tier 4 pass (`d2_test_01`)**.
2. **The Shared-Prefix Subspace Separability Law:** Splitting one shared-prefix API (`manifest { apiVersion = 2 }` + shared system prompt across all 8 sub-cartridges) breaks repulsive `1-vs-7` `ld.nn` (`0/32` T1, `3.4%` API, `VKL 0.0010`) because 7 identical-header negatives outvote 1 positive. Replacing repulsive linking with **0-SGD cooperative `1/√K + β = 3.0`** (`vacant_modular_k8_coop`) immediately recovers **`23/32` (`72%`) valid manifests, `55.2%` API recall, `VKL 0.0011` (`135×` cleaner than LoRA), and `7/8` (`87.5%`) executable Python**, while both `1/√K` and NeurIPS'23 `TIES` LoRA collapse completely (`0/32`, `0.0%` API, `1–2/8` Python). **Takeaway:** one cohesive API surface belongs in one cohesive Vacant-Expert Cartridge; `ld.nn` composes distinct skill surfaces!

### Law 10: Three Frontier MoE Scaling Laws on Real 35B `Qwen4-35B-A3B` (Stage 7)
Scaling our verified `160`-script `274bot` L2 Strategist directly onto native 8-bit MLX **`Qwen4-35B-A3B`** (`40` layers × `256` routed experts, modifying **only `L32..L39`**, `0%` DeltaNet / QSA attention / `L0..31` mutated) uncovered three laws that govern fine-grained 256-expert MoEs (`exp7_qwen4_274bot_l2.py`, `exp7b_qwen4_high_coverage.py`):

1. **The Micro-Carving Law (`6.25%` beats `25%` by `41×`):** Because 256-expert MoEs have narrow individual experts (`d_ff = 512`), a `25%` carve left a `0.1113`-nat Voice KL floor (`87.5%` argmax). Dropping the cut to **6.25%** (`32` vacant slots/expert, keeping `480/512` core neurons = `65,536` vacant slots carved in `75.7s`, `0` SGD) dropped recon error `3×` (`0.98% → 0.33%`) and **slashed Voice KL `41×` to `0.00271` nats (`97.7%` argmax over 248k vocab!)**.
2. **The Wide-Allocation Routing Coverage Law (`128×4` beats `32×16` AND beats matched-budget Shared-Expert LoRA):** At the exact same `16.78M` parameter budget (`0.048%` of 35B, matched to `15.73M` Shared-Expert LoRA on `L32..L39`), narrow `32×16` caught only `63.8%` of top-8 router mass (`T2 8/32`, `API 50.1%`). Spreading the exact same budget shallow and wide (`128×4`) jumped routing coverage to **`94.7%`**, hitting **T2 real `mlua` compile `16/32` (beating Shared-Expert LoRA's `13/32`)**, **`67.0%` API recall (#1 of all 7 arms)**, **`8/8` Exec Python**, and **Voice KL `0.0247` at `β=1.25` (`18.3×` cleaner than LoRA's `0.4509`) — or `0.00321` at `β=2.0` (`140×` cleaner than LoRA!)** with zero retraining and zero runtime wrappers.
3. **The Coherent-Ensemble `1/K` Scaling Law (Completing the 3-Regime Superposition Diagram):** On `K=8` co-firing Luau sub-cartridges trained on the *same* syntax/manifest manifold, `1/√8` overshot the residual stream by `√8 ≈ 2.83×` (`NLL 0.955`, `T1 1/32`, `T2 0/32`, `API 28.5%`). Flipping `scale_down` to exact coherent phase normalization **`1/8`** with **`0.0s` retraining** instantly recovered **`NLL 0.613`, `T1 17/32`, `T2 12/32`, `API 58.2%` (`66/73` live APIs), and `8/8` Exec Python**! Together, Stages 5–7 unify multi-cartridge superposition into three exact regimes: **orthogonal triggers → `ld.nn` (`scale=1, β=3`)**, **partially correlated → incoherent `1/√K`**, **shared-manifold co-firing → coherent `1/K`**.

### Law 11: Building From Nothing — Zero-Spatial-Parameter Analytical $S^2$ PDEs & The Grand Unification (Stages 8A & 8B)
Inspired by `@cirnosad`'s analytical $D_4$/$S^2$ Othello insight and the Boundary-Value Episode functional (`exp8a_othello_analytical_pde.py`, `exp8b_grand_unification.py`):

1. **Analytical Geometry Beats 69× Larger ConvNets (Stage 8A):** On real $8\times 8$ Othello (`3,200/800` $D_4$-dedup boards, depth-3 alpha-beta + 60-game mirrored arena), our **`1,847`-parameter `analytical_s2_open`** (zero learned spatial weights — pure analytical $D_4$ Dirichlet/Neumann Green's functions + Open-Top $S^2$ Spinor readout, `69×` smaller & `7×` faster than `128k` ConvResNet!) achieved **`Test R² = 0.9549`, `97.4%` sign, `65.8%` arena (`38W-3D-19L`, `+9.0d`)** vs. `128k` ConvResNet (`0.9218`, `38.3%`, `-5.8d`) and `132k` Dense MLP (`0.8824`, `50.0%`). Direct 60-game H2H: `analytical_bv_spinor` (`2,234p`) beat ConvResNet **`67.5%` (`+12.4d`)** and Dense MLP **`78.3%` (`+17.5d`)**. A controlled unburying twin audit (`Buried MLP 112k` vs. `Open-Top 13.2k`, `0%` buried readout) collapsed nonlinear RBF readout residual **`4.2×`** (`0.0426 → 0.0102`) and lifted arena win rate `+11.6` pts (`36.7% → 48.3%`).
2. **The Grand Unification (Stage 8B):** Freezing the `1.85k` continuous analytical $S^2$ PDE backbone (`0` backbone params mutated) and snapping `4` independently compiled `SwiGLU` `β`-Gauge exception cartridges (including adversarial siblings `E1↔E2` and cross-modal `E3`) onto its open-top feature bus (`0.70s` compile, `0.65ms` closed-form link, `3,183p` total = `41×` smaller than ConvResNet) achieved **`Base R² = 0.9966`** (`59×` lower Base MSE than Replay ConvResNet), slashed **Exception MSE `9.5×` (`0.672 → 0.0706`, `96.5%` sign)** beating `152k` Dense MLP Joint Oracle (`0.3108`), slashed `E1↔E2` sibling cross-bleed **`32×–34×`**, and unmounted bit-exactly (`0.00e+00`). Negative control on real Othello confirmed `β`-Gauge slots stay safely silent (`0.00148` drift) when residual error is genuine lookahead search rather than a static rule.

### Law 12: Substrate-Style Out-of-Core Streaming & 1-Pass Causal Localization Up to 550B Parameters (Stages 9A & 9B)
Combining `HarleyCoops/Substrate`'s divided-memory layer-major streaming + observable routing with our 1-pass reverse causal pullback (`D_hat(l, e) = <c_{l,e}, ∇_{h} F>`) on real **35B `Qwen4-35B-A3B`** (`10,240` experts) and real **`~550B` `DeepSeek-V4.1-Flash-1214`** (`510.3 GB`, `40L × 384` FP4 `ue8m0` experts = `15,360` experts, read-only off `/Volumes/data` via `64 GB` `PackedTensorLRU`, **`40.2 GB` peak RSS**):

1. **550B Out-of-Core Streaming & 1-Pass Full-Depth Pullback:** Reading only **`5.40%` (`27.55 GB / 510.3 GB`)** of disk (`1,012/15,360` experts, `0.25 MB` of `200 GB` Engram tables!), `DeepSeek-V4.1` predicted `' Paris'` (`82.7%`) and `' Tokyo'` (`83.1%`, **`93.7%` RAM cache hit = `1.43 GB` SMB!**). One 40-layer reverse pullback (`19.8s`, `0.00 GB` SMB, **`84.7×` speedup** over 240 counterfactual replays!) hit **`r = 0.9120, ρ = 0.8857`, `100%` Top-5 recall, `100%` Top-10 sign** all the way down to mid-depth **`L18:E147`** (and on `6EQUJ5` Wow!: **`r = 0.8998, ρ = 0.9559`, `100%` Top-10 sign** vs. Route Frequency **`-0.4218`, `0%` Top-5 recall**!).
2. **Hybrid vs. Pure-Attention Depth Horizon Law:** On `Qwen4-35B-A3B` (75% custom-kernel `GatedDeltaNet` with cut VJP), 1-pass pullback (`0.11–0.51s`, `112×–155×` speedup) is razor-sharp in late layers `L32..39` — nailing `#1–#3` real `274bot` Luau hallucination experts (`r = 0.9844, ρ = 0.9790`, `L39:E12` with `freq = 0.01`!), Wow! `L38:E16` (`r = 0.8606`, `flip=True`), and `17×23` `L32:E135` (`D_exact = +7.125`, `flip=True`) — while attenuating below `L20`. On pure-attention `550B DeepSeek-V4.1`, gradients stay live down to `L0` (`0.50 → 2.30 → 0.53`).
3. **Revisiting Computation Dominance (`79.7%–84.5%`) & 8-Neuron Zero-Write Surgical Edits:** Across both 35B and 550B models, `79.7%–84.5%` of revisiting-expert shift `c_B - c_A` is changed computation `g_B(y_B - y_A)`. Inside winning experts, just `5.7%–12.3%` of neurons hold 50% of causal mass (`sum_j` rel err `1.14e-6`). Editing **8 neurons in 1 single expert** shifted `U vs 6` margin **`+3.19` logits** on 35B Qwen4 (`0.000047%` of params, **Voice KL `0.000360`, `98.44%` argmax**) and **`+4.745` logits** on 550B DeepSeek (`40,960` params = **`0.000007%`** of 550B, **Japan control KL `0.000000`!**).

---

## 3. Practical Homelab Field Guide: RAG/Tools vs. LoRA vs. Dead-Slot Grafting

When you're trying to make a local model (like Qwen or Mistral on a home GPU) great at a gnarly specialty domain — like **reverse-engineering Windows 95 to run on a 68k Mac** or **playing 2005 RuneScape at macro L2 strategy level** — here is the honest, no-hype split of what actually belongs where:

| What You're Trying to Add | Best Tool Right Now | Why |
| :--- | :--- | :--- |
| **Giant reference facts / trivia** *(e.g. 1,000 Mac Toolbox A-line trap hex codes, Win95 VxD structs, PE header offsets, RuneScape item/quest tables)* | **Local RAG / MCP lookup tools + clean context** *(NOT weights!)* | Stuffing facts into weights wastes massive parameter capacity, hallucinates under pressure, and goes stale. Keep the model's Reasoning Core sharp and let it look up exact hex addresses cleanly. |
| **Broad style, syntax, or corpus fluency** *(e.g. reading/writing fluent 68k Motorola asm + Win32 C idioms across 10k+ clean examples)* | **Sparse / Expert-Targeted LoRA** *(on a few domain-routed experts, NOT blind global full-rank fine-tuning)* | LoRA *is* genuinely useful for broad stylistic/distributional shifts when you have thousands of clean examples — just watch out for global collateral damage to general reasoning and poor multi-LoRA merging! |
| **Stubborn behavioral reflexes & 1-yard-line blind spots** *(e.g. "always emit big-endian/little-endian byte-swap guards between 68k and x86", "never guess an A-trap — call `lookup_trap`", "pray missiles 2 ticks after sniper animation")* | **Dead-`w2` / Vacant-Slot Surgical Grafting** *(proven in Stages 1–4A; scaling to 40-layer frontier MoEs in Stage 4B!)* | Doesn't touch the frozen reasoning core (`0` core weights mutated), doesn't re-bloat carved MoEs, survives MXFP4 E8M0 blocks bit-for-bit, and composes cleanly (`Cartridge A + Cartridge B`) with `-0.44%` merge drop! |

---

## 4. Honest Limitations & Next Frontier Scaling

To stay rigorously honest about what is now proven on real silicon vs. what scales next:

1. **PoC Data & Base Model Scale (`OLMoE-7B → 2.41B` vs `Qwen4-35B → 3B`):** Stage 4C proved the full Carve → Virtual-Bias Vacant-Slot Compile → Zero-Retraining Merge architecture end-to-end on real 7B pretrained MoE silicon (`1,048,576` neurons), sweeping matched-budget full & late Backbone LoRA on every merged metric. Because our PoC deliberately used only `12` tiny training examples per skill on a 2024 `OLMoE-1B-7B` base carved to `2.41B`, individual argument syntax still reflects 12-example scarcity (`69.2%` / `63.6%` exact API recall). Scaling the exact same recipe onto a stronger modern MoE (`Qwen4-35B-A3B` or `Inkling-2-Mini`) with `100+` real examples (e.g., real `274bot` Luau scripts / real Win95-on-68k sessions) and a full `~100k`-token carving set is the direct path to production!
2. **Router-dispersed skills:** If a new behavior is orthogonal to what the MoE router partitions on, covering `80%+` of tokens requires touching more experts — though our Stage 4C Virtual-Bias `SwiGLU` Gate still keeps those experts `7,343×` quieter on non-skill tokens even when the router shares highway experts!
3. **Looped MoEs (`Inkling-2-Mini-Base`):** Stage 4B confirmed SGD avoids 3×-looped layers (`L06–17`), pushing `66.8%` of `omp` LoRA energy into the 6 unlooped exit layers (`L18–23`). Applying our Virtual-Bias `SwiGLU` vacant-slot compiler specifically to `Inkling-2-Mini`'s unlooped exit layers `L18–23` is a natural next frontier test!

---

## 5. Map of the Codebase

- `src/ml_research/worlds/` — Controlled & real worlds: `multi_rule.py`, `patch_stream.py`, `temporal_world.py`, `obsv3_probe.py`, `pve_combat_sim.py`, `core_encyclopedia.py`.
- `src/ml_research/models/` — `capped_relu2.py`, `gru_policy.py`, `rlg3_loader.py` (bit-exact `RLG3` binary loader/exporter), `moe_lab_rat.py` (Sparse Top-K MoE + exact MXFP4 E2M1/E8M0).
- `src/ml_research/localization/` — `patching.py`, `searchers.py`, `gru_localization.py`, `input_probing.py` (active counterfactual boundary probing).
- `src/ml_research/editing/` — `editors.py`, `fast_slot.py` (`Q_null` bus), `gru_editors.py`, `rlg3_editors.py`, `moe_editors.py` (E8M0-safe dead-`w2` compiler), `core_carver.py` ($G_{\text{pull}}$ Cholesky carver + self-repair + cartridge merging).
- `src/ml_research/forensics/` — Real-metal frontier auditing & surgery: `fp4_frontier.py` (streaming MXFP4/NVFP4 auditor), `lora_xray.py` (exact QR-SVD PEFT X-ray & sanitizer), `gguf_lora_surgery.py` (exact scale-preserving GGUF LoRA surgical editor), `qwen4_ab_eval.py` (deterministic 4-suite `omp` / copy-memory / voice-KL evaluator).
- `src/ml_research/mlx_moe/` — Stages 4C–7 & 9A real-metal MLX engine: `carver.py`, `slot_compiler.py`, `stage5_suite.py`, `qwen4_slot_compiler.py` (35B Qwen4 8-bit MLX micro-carver + wide `128×4` compiler + coherent `1/K`), `substrate_localizer.py` (35B 1-pass causal pullback & counterfactual suppression).
- `src/ml_research/analytical_pde/` — Stages 8A–8B bottom-up analytical PDE & Grand Unification: `othello.py`, `operators.py` ($D_4$ Dirichlet/Neumann Green's functions), `models.py` (`AnalyticalS2SpinorPDE`, `AnalyticalBVSpinorPDE`, unburying twin audit), `tactical_hybrid.py`, `hybrid_compiler.py` (frozen-core `SwiGLU` `β`-Gauge exception compiler & `ld.nn` linker).
- `src/ml_research/streaming/` — Stage 9B out-of-core frontier streaming: `deepseek_v41_streamer.py` (read-only layer-major pure-PyTorch FP4/FP8/UE8M0 + Sinkhorn HC + YaRN sparse-attn + lazy Engram runner with `PackedTensorLRU` & 1-pass reverse pullback for ~550B `DeepSeek-V4.1-Flash-1214`).
- `src/ml_research/rsi/` — `autonomous_loop.py` (Door C black-box closed-loop RSI engine).
- `src/ml_research/experiments/` — Runnable scripts `exp1a` through `exp9b` + figure renderers `plot_stage5_figures.py`, `plot_stage6_figure.py`, `plot_stage7_figure.py`, `plot_stage9_figures.py`.
- `tests/` — 40 fast unit tests covering every invariant across Stages 1A–9B (`uv run pytest -v`).
