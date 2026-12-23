# Carve, Compile, Link, Localize: Weight-Space Programming and Out-of-Core Causal Localization from 1.85k Analytical PDEs to 550B Frontier MoEs

**Indie Empirical Technical Report (v3) — December 2026**  
**Code, Unit Tests (`44/44`), & Reproducible Scripts:** [`ml-research`](../README.md) · **ArXiv-Ready LaTeX Source:** [`paper/main.tex`](main.tex)

---

## Abstract

Adapting deployed neural networks via global gradient fine-tuning or dense Low-Rank Adaptation (LoRA) conflates *where* a capability lives with *how* to update it, triggering catastrophic forgetting, collaborator-voice drift, and destructive multi-adapter interference upon merging. We investigate an alternative systems paradigm — **weight-space compilation** — uniting (1) **fast 1-pass causal localization** (scaling out-of-core to 550B checkpoints), (2) **zero-SGD core carving and frozen-core compilation into disjoint vacant neuron slots**, (3) **zero-retraining closed-form cartridge linking (`ld.nn` + `SwiGLU` $\beta$-Gauge)**, and (4) **bottom-up analytical PDE backbones** with zero buried readout MLPs.

We validate this paradigm across **five orders of model scale** (`1.85k` → `701k` → `7B` → `35B` → `~550B`) on real hardware:
1. **Autonomous Black-Box RSI (`701k` real PPO `RLG3` GRU):** Active counterfactual probing (`18 ms`, `33` lever queries) eliminates `225/225` spurious shortcuts and lifts unseen 400-fight win rate **`42.5% → 89.75%`** (beating manually engineered agent circuits `77.5%`, PPO `43.5%`, AdamW RSI `48.25%`) modifying **`263`** params at **`11.7×` fewer FLOPs**.
2. **Frontier FP4 & Hybrid-LoRA Forensics (`3.83M` FP4 MoE neurons + live `35B Qwen4`):** Establishes the **Two-Factor `basalt#3690` Law**, **E8M0-ceiling-safe** compilation (`0` corrupted neighbors vs. `34,887`), and the **Early-Layer Voice-Killer Law** (`late_only_r8` cuts Voice KL **`6.26×`**, `1.365 → 0.218` nats, `$0` retrain).
3. **Real 7B `OLMoE` (`K = 1 → 8`, Real Rust VM, 4-Bit Survival):** **Delta-Ridge Cholesky** (`35%` cut, `4.67B`, `6/8` Python), **`SwiGLU` $\beta$-Gauge Rescaling**, and **`ld.nn`** (`3.9 s`, `0` SGD) achieve **`0.278` NLL (`2.85×` < TIES), `52.0%` API, `0.0%` sibling bleed, `0.0058` Voice KL (`61×` < TIES), `7/8` Python** (all LoRAs `0/8`), surviving **4-bit (`~2.4 GB`)** (`51.4%` API, `5/8` Python vs. `0/8`). On `160` real-VM-verified `274bot` Luau v2 scripts (`73/73` live APIs), `vacant_monolithic_4bit` hits **`3.5×` real-VM zero-error execution** (`7/32` vs. `2/32` LoRA) and **`67.5×` cleaner BF16 Voice KL** (`0.0006` vs. `0.0405`).
4. **35B `Qwen4-35B-A3B` Scaling Laws (Stage 7, `0%` DeltaNet/L0–31 mutated):** Discovers (i) **Surgical `6.25%` Micro-Carving** (`65.5k` slots, `0.33%` err, **Voice KL `0.00271` — `41×` cleaner than `25%` carving**), (ii) **Wide-Allocation Routing Coverage** (`128×4` = `94.7%` cov beats matched Shared-Expert LoRA on real `mlua` T2 compile **`16/32` vs. `13/32`** and API **`67.0%`** while keeping Voice KL **`18.3×–140×` cleaner** via zero-retraining $\beta \in [1.25, 2.0]$), and (iii) the **Coherent-Ensemble `1/K` Law** (`1/√8 → 1/8` with `0s` retrain jumps `T1 1→17/32`, `T2 0→12/32`, `API 28.5%→58.2%`), unifying Stages 5–7 into a three-regime superposition diagram.
5. **Bottom-Up Analytical $S^2$ PDE & Grand Unification (Stage 8A–8B):** A **`1,847`-param** zero-spatial-parameter $D_4$ Green's-function + Open-Top $S^2$ Spinor PDE (`69×` smaller than `128k` ConvResNet) achieves **`Test R² = 0.9549` & `65.8%` real Othello arena (`+9.0d`)** vs. ConvResNet `38.3%` (`-5.8d`), collapsing buried nonlinear readout residual **`4.2×`**. Freezing this `1.85k` PDE and compiling `4` `SwiGLU` $\beta$-Gauge exception cartridges (`3,183p`, `0.65 ms` link) holds **`Base R² = 0.9966`**, cuts **Exc MSE `9.5×` (`96.5%` sign)**, cuts sibling bleed **`32×–34×`**, and unmounts bit-exactly (`0.00e+00`).
6. **Out-of-Core Streaming & 1-Pass Causal Localization up to `~550B` `DeepSeek-V4.1-Flash` (Stage 9A–9B):** Combining Substrate-style layer-major streaming (`5.40%` of `510.3 GB` read, `0.25 MB` of `200 GB` Engram, `93.7%` cache hit, `40.2 GB` RSS) with 1-pass reverse causal pullback (`D_hat`) predicts exact counterfactual expert suppression (`D_exact`) at **`85×–155×` speedup**: **`r = 0.984, ρ = 0.979`** on 35B Qwen4 real `274bot` Luau hallucinations (vs. route freq `-0.22`), and **`r = 0.912, ρ = 0.886, 100%` Top-5 recall** down to mid-depth `L18` on 550B DeepSeek (`19.8 s`, `0 GB` SMB) and **`r = 0.900, ρ = 0.956`** on `6EQUJ5` Wow! (vs. freq `-0.422`, `0%` top-5). Zero-write 8-neuron edits in `1` winning expert shift margins **`+3.19` logits** (`VKL 0.00036`) on 35B and **`+4.745` logits** (`0.000000` Japan KL) touching **`0.000007%`** of 550B.
7. **Open-Top PDE + Frozen-Core Cartridge JEPA World Models (Stage 10A–10B):** Uniting zero-spatial-param $D_4$ Green's-function encoders with frozen smooth cores and disjoint `SwiGLU` $\beta$-Gauge transition cartridges eliminates collapse (`std 0.506` vs. `NaiveJEPA 0.0437`), self-repairs unseen `M4 Surge Pad` in **`0.03s`** (`46.7% → 100.0%`, `0.0` drift, `190×` lower base MSE than `50%` replay), achieves **`98.50%`** (`394/400`) on real `274bot` 4-boss `ObsV3` combat with **zero RL policy weights** (beating Stage 2D RSI `89.75%` and `50%` replay `95.75%`), and lifts heavy-tailed stochastic crit survival **`+13.5pp–18.3pp`** (`74.0% → 87.5%` / `66.7% → 85.0%`) via 2-branch Boundary-Value planning.

---

## 1. Introduction: From Blind Fine-Tuning to Weight-Space Compilation

Standard post-training modifies a pretrained neural network by running dense gradient descent — full fine-tuning, PPO, or low-rank updates (LoRA; Hu et al., 2022) — across shared backbone weights. When an engineer needs to fix a localized behavioral blind spot or compose $K$ independently developed domain skills on edge hardware, this workflow fails in three predictable ways:

1. **Global collateral drift:** Gradients splash across attention projections, normalization statistics, and early-layer residual highways, degrading unrelated reasoning and flattening conversational persona ("voice drift").
2. **Destructive multi-skill interference:** Because independently trained LoRAs overwrite the same dense subspaces, additive merging collapses rapidly with $K$, while mitigation heuristics such as $1/\sqrt{K}$ task-arithmetic scaling (Ilharco et al., 2023) or TIES-Merging (Yadav et al., 2023) trade off severe skill attenuation against cross-skill bleed — especially when two skills share a programming language or domain ("adversarial siblings").
3. **Quantization fragility:** Shared microscaling exponents (MXFP4 E8M0) and post-merge 4-bit quantization amplify small dense perturbations across neighboring weights.

We treat neural adaptation instead as a **compiler toolchain**:

```text
Pretrained Model
  ──[1. Carve (0 SGD)]──▶ Frozen Reasoning Core + Exact-Zero Vacant Neuron Slots
  ──[2. Compile]────────▶ Disjoint Skill Cartridges (S_i ∩ S_j = ∅, 0 Core Mutated)
  ──[3. Link (ld.nn)]───▶ Target-Value Ridge + SwiGLU β-Gauge Rescaling (~3.9s, 0 SGD)
  ──[4. Mount / Quant]──▶ Single Stock Model (BF16 or 4-Bit ~2.4 GB, Bit-Exact Unmount)
```

Crucially, the compiled output requires **zero custom runtime kernels or routing architecture changes**: every cartridge is materialized directly into standard `switch_mlp` weight tensors of a stock Mixture-of-Experts (MoE) model and executes natively under standard inference engines and 4-bit quantizers.

---

## 2. Empirical Foundations & Mechanistic Laws

Before scaling to full-BF16 7B LLMs, we isolated the core physics across controlled MLPs, a real 701k-parameter PPO recurrent policy, MXFP4/NVFP4 frontier weights, and a live 35B-parameter hybrid LLM.

### 2.1 Active Counterfactual Probing & Autonomous Black-Box RSI (Stages 1A–2D)

In controlled Capped-ReLU² MLPs (`d_ff = 256 → 4096`), gradient-SVD subspace localization recovers causal circuits in `~7–10` equivalent forward passes (`38×` fewer queries than per-neuron ablation), while frozen-residual caching plus nullspace private-bus routing (`Q_null`) compiles patches at $O(1)$ cost in FFN width — **`46.1×` fewer FLOPs** than AdamW at `d_ff = 4096` (`26.7` vs. `1,231` GFLOPs; `97.7%` vs. `93.2%` base retention).

Moving to a real production PPO recurrent policy — the untouched `701,556`-parameter `RLG3` combat checkpoint (`H = 256`, `obs = 288`) from `274bot` (a tick-accurate 2005 RuneScape RL environment) — revealed two engineering laws:
- **The 3-Stage Op-Amp Law:** Because LayerNorm divides by total channel variance, injecting high-gain circuits before a norm shrinks frozen features. Keeping the pre-LayerNorm encoder compact (`||w|| ≤ 5.5`), placing switching gain inside the **LayerNorm-free GRU recurrence**, and driving the actor at unity RMS (`±1.4`) prevents collateral drift (`15.4×` fewer FLOPs than AdamW, bit-exact `.rlg` binary export).
- **Active Counterfactual Boundary Probing Beats Passive Rollouts:** Passive rollouts on `RLG3` latched onto `225` spurious `walk_grid` pathfinding features (`15.43` max logit drift on normal combat). Actively perturbing one simulator lever at a time (`18 ms`, `33` coupled lever queries) recovered the exact `6/625` prayer-potion and `7/625` eat-food sensors (`0/225` `walk_grid`), cutting max base logit drift **`25×`** (`0.60`) and critic `V(s)` drift **`38×`** (`0.12` vs. AdamW `4.60`).

Closing the loop completely (**Stage 2D / Door C**), we dropped the untouched `701k` checkpoint into a 4-boss simulator with **zero rule labels, zero action hints, zero feature lists, and zero temporal lag hints**. On `400` unseen test fights (Figure 4A, Table 1), the autonomous loop discovered a strictly **2-tick delayed temporal memory circuit** (`pray:missiles`, `lag = 2`, collapsing `100% → 0%` upon `gru.weight_hh` recurrence ablation), discovered `consume:ppot` (`99.0%`), rolled back a noisy candidate via its own gatekeeper, and recovered `consume:eat` cleanly.

| Policy / Method (`701k` Real `RLG3`, 400 Unseen Fights) | Total Win Rate ↑ | Base Retention ↑ | Critic `V(s)` Max Drift ↓ | Active Params Changed | Compile GFLOPs ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pre_ws_base` (untouched PPO) | `42.5%` | `100.0%` | `0.000` | `0` | `0.0` |
| `blackbox_ppo_rl` | `43.5%` | `98.8%` | `0.933` | `634,931` | `485.2` |
| `blackbox_adam_rsi` (same discovery + AdamW) | `48.25%` | `97.6%` | `6.922` | `1,269,862` | `1,942.4` |
| `hand_compiled` (manual C1+C2, agent-authored by Gemini Neon) | `77.5%` | `100.0%` | `0.085` | `64` | `0.0` |
| **`autonomous_ws_rsi` (OURS, black-box)** | **`89.75%`** | **`98.2%`** | **`0.331`** | **`263`** | **`165.5`** |

*Table 1: Autonomous closed-loop black-box RSI on real `274bot` `RLG3` weights (`exp2d_closed_loop_rsi.json`).*

### 2.2 MXFP4 Block-Axis Asymmetry (`basalt#3690`) & E8M0-Safe Compilation (Stages 3 & 4B)

Motivated by the empirical report (`basalt#3690`) of **`1,273,614` exact-zero `w2` columns**, **`0` exact-zero `w1` rows**, and a **50/50 `±0.0` sign split** in Mistral 5 Nano 95B, we causally isolated the mechanism in Sparse Top-K MXFP4 MoEs (Rouhani et al., 2023):
1. **Block-Axis Asymmetry:** In standard `[out, in]` GEMM layout, 32-element MXFP4 blocks share one E8M0 exponent along `in_features`. For `w1` (`[d_ff, d_model]`), each block stays *inside* one neuron row so decayed rows keep their own tiny scale (`0` dead `w1`). For `w2` (`[d_model, d_ff]`), each block spans **32 neighboring neurons sharing one E8M0 scale**. Once cumulative AdamW decay exceeds $\int \eta_t \lambda\,dt \approx 2.5\text{–}3.2$, dormant neurons drop below $0.25 \cdot s_{\text{block}}$ and snap to exact `±0.0`. At $\int = 5.55$, our controlled MoE produces **`1,136 / 4,096` (`27.7%`) exact-zero `w2`**, **`0` dead `w1`**, and the highest validation accuracy (`96.94%`), whereas quantizing the exact same `w2` tensor along `dim=-2` yields **`0`** dead columns.
2. **Two-Factor Law Verified on `3.83M` Real Frontier FP4 Neurons (Stage 4B):** Streaming audits of real `DeepSeek-V4.1-Flash` (`294,912` native MXFP4 SwiGLU neurons) and `Inkling-2-Mini` (`3,538,944` native NVFP4/Q8_0 SwiGLU neurons) found **`0` exact-zero `w2` columns** and **`0` dormant (`<10%` median) columns**. Exact-zero `w2` vacancies therefore require **both** (a) shared-neuron FP4 block quantization along `in_features` **and** (b) a **hard-zero activation dead zone** (e.g., ReLU/Capped-ReLU² rather than smooth SiLU).
3. **E8M0-Ceiling-Safe Compilation (Figure 4B):** Writing unconstrained FP32 edits into dead `w2` columns bumps the shared 32-neuron E8M0 exponent upon MXFP4 re-quantization, corrupting **`34,887` frozen neighbor weights** and collapsing worst-patch accuracy by `-22.1%` (`84.8% → 62.7%`). Clamping compiled `w2` entries to $|w_{r,j}| \le 6.0 \cdot s_{\text{existing}}$ (routing gain through `w1`'s private per-neuron scale) plus STE fixed-scale rounding yields **`0` frozen neighbors corrupted**, `92.8%` base / `83.3%` All-10 / `74.2%` worst-patch accuracy (beating AdamW `84.4% / 76.2% / 49.4%` and LoRA `82.9% / 82.8% / 58.2%`), and **`10.2×` FLOP speedup** at `E = 64`.

![Stage 2D Autonomous Black-Box RSI and Stage 3 MXFP4 E8M0-Safe Compilation](figures/fig4_door_c_rsi_and_mxfp4.png)
*Figure 4: (A) Autonomous closed-loop weight-space RSI on real 701k `RLG3` weights (`42.5% → 89.75%`, `263` params). (B) Stage 3 post-MXFP4 accuracy showing how E8M0 ceiling clamping eliminates `34,887` corrupted neighbor weights.*

### 2.3 Early-Layer Voice Destruction & DeltaNet Fragility in Real Frontier LoRAs (Stage 4B-2)

Exact QR-SVD X-ray of a real production `omp` agent-tooling LoRA (`r = 16`, `50.2 MB`, `250` pairs) trained on hybrid DeltaNet/MoE **`Qwen4-35B-A3B`** revealed that **`100.0%`** of adapter energy landed on the sacred shared backbone (`0%` routed experts), **`30.5%`** landed in fragile recurrent DeltaNet projections (`in_proj_z` `17.1%` + `ssm_out` `13.5%`), **`54.6%`** of rank-16 energy sat in Rank 1 (`72.7%` in top-4), and **`60.0%`** sat in late layers `L20–L39`. (On 3×-looped `Inkling-2-Mini`, **`66.8%`** of LoRA energy similarly fled out of looped layers into unlooped exit layers `L18–23`.)

We implemented exact scale-preserving GGUF LoRA surgery (`100.000000%` energy partition, `3e-4` F16 error, properly re-factorizing `alpha / rank` when excising fused `in_proj_z` rows) and executed a 10-arm live Metal factorial (`Depth × DeltaNet × Rank`) on `Qwen4-35B-A3B` across held-out `omp/19.8.6` live tool calls, 45-needle/6k-token Copy-Memory, 32 Voice KL probes, and disjoint 8k-token `llama-perplexity` (Figure 2, Table 2):

| Surgical Arm (`Qwen4-35B-A3B`, `$0` Retraining) | File Size | Disjoint `OMP ΔNLL` (`%` raw) | Voice KL (nats) ↓ | `OMP/VKL` Eff. ↑ | Live `OMP-12` Clean / Tok / Loops |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` (untouched) | `0 MB` | `+0.0000` (`0%`) | `0.000` | — | `91.7%` / `385` / `0` |
| `raw_ckpt73` (`L0–39`, all, `r=16`) | `50.2 MB` | `-0.2505` (`100.0%`) | `1.365` | `0.184` | `75.0%` / `538` / `1` *(2 trunc)* |
| `raw_svd_r8` (`L0–39`, all, `r=8`) | `18.2 MB` | **`-0.2499` (`99.8%`)** | `1.218` | `0.205` | — |
| `no_deltanet_r8` (`L0–39`, no DN, `r=8`) | `15.3 MB` | `-0.1958` (`78.2%`) | `1.027` | `0.191` | **`100.0%` / `275`** / `1` *(0 trunc)* |
| `late_all_r8` (`L20–39`, WITH DN, `r=8`) | `9.1 MB` | `-0.1876` (`74.9%`) | `0.458` | `0.409` | `83.3%` / `452` / **`2`** *(loops!)* |
| **`late_only_r8` (`L20–39`, no DN, `r=8`)** | **`7.6 MB`** | `-0.1284` (`51.3%`) | **`0.218`** | **`0.589`** | **`91.7%` / `390` / `0`** |

*Table 2: Live `Qwen4-35B-A3B` surgical LoRA factorial (`exp4b2_ppl_factorial.json`, `exp4b2_qwen4_ab_surgery.json`). All arms scored `45/45` Copy-Memory and `2/2` exact verbatim patches.*

Three empirical laws emerge: (1) **Singular tail `9..16` is free-lunch noise** (`raw_svd_r8` retains `99.8%` of `omp` gain at `2.76×` smaller size; SVD denoising inside `no_deltanet` cured both 2048-token runaway truncations to hit `100%` clean `omp` at `-49%` tokens); (2) **Early layers `L0–L19` are the primary Voice-Killer** (all `L0–39` arms sit trapped on the `0.18` gain/KL ray, while freezing `L0–L19` jumps `3.20×` off the curve to `0.589`); (3) **DeltaNet excision remains causal even inside `L20–L39`** (`late_only_r8 → late_all_r8` doubled Voice KL `0.218 → 0.458`, collapsed verbatim voice prefix `6.8w → 1.0w`, and re-introduced `2` repetition loops).

![Stage 4B-2 Early-Layer Voice-Killer Pareto Frontier on Real Qwen4-35B-A3B](figures/fig2_qwen4_voice_killer_pareto.png)
*Figure 2: Real-metal `Qwen4-35B-A3B` 10-arm Pareto frontier showing every full-depth `L0–39` adapter trapped near `0.184` gain/nat while `late_only_r8` leaps `3.20×` to `0.589` gain/nat with zero retraining.*

---

## 3. Methodology: Carve, Compile, Link (`ld.nn`) on Pretrained `SwiGLU` MoEs

Because modern `SwiGLU` MoEs harbor `0` native exact-zero `w2` vacancies (Section 2.2), we create clean vacancies via zero-SGD carving and turn them into conditional hardware interrupts that link across arbitrary $K$ without retraining.

### 3.1 Zero-SGD Delta-Ridge Cholesky Carving

Extending consumer-pullback Cholesky carving (shonuudle, 2026; Frantar & Alistarh, 2023) to full 16-layer `SwiGLU` MoEs, for each layer $\ell$ and routed expert $e$, we score neuron $j \in \{1,\dots,d_{\text{ff}}\}$ on calibration activations $A_e \in \mathbb{R}^{n_e \times d_{\text{ff}}}$ by $I_{e,j} = \|A_{e,:,j}\|_2^2 \cdot (w_{d,j}^\top G_\ell w_{d,j})$ (with $G_\ell = I$ or exact pullback $G_{\text{pull},\ell}$), keep the top $k_{\text{keep}}$ indices $S$, and zero all carved indices $C = S^c$ in `gate_proj`, `up_proj`, and `down_proj` to create exact-zero vacant slots.

**Root-cause fix — Delta-Ridge vs. Zero-Centered Ridge:** Standard least-squares refitting solves $\min_{W_S} \|A_S W_S^\top - A_{\text{all}} W_{\text{orig}}^\top\|_F^2 + \lambda \|W_S\|_F^2$. When an expert receives fewer tokens than $k_{\text{keep}}$ (common in skewed MoE routing at moderate cuts like `35%–50%`), shrinking toward $0$ distorts unvisited directions while low $\lambda$ overfits calibration tokens, collapsing executable code generation (`0/8` Python `pass@1`). Reformulating for the absorbed residual $\Delta_S = W_S - W_{\text{orig},S}$:

$$\min_{\Delta_S} \;\; \bigl\|A_S \Delta_S^\top - A_C W_{\text{orig},C}^\top\bigr\|_F^2 + \lambda \|\Delta_S\|_F^2 \;\;\Longrightarrow\;\; (A_S^\top A_S + \lambda I)\,\Delta_S^\top = A_S^\top A_C W_{\text{orig},C}^\top, \qquad W_S = W_{\text{orig},S} + \Delta_S$$

guarantees that undersampled directions remain anchored at exact pretrained $W_{\text{orig},S}$ (`max ||W_S||/||W_orig|| = 1.22`), cutting Core NLL across every compression ratio and lifting `35%`-carved executable Python `pass@1` to **`6/8 (75%)`** with zero SGD (Figure 3A).

### 3.2 Zero-SGD Virtual-Bias `SwiGLU` Hardware Gating

In a bias-free `SwiGLU` expert ($\text{silu}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top) W_{\text{down}}^\top$), naive randomly initialized slots fail catastrophically (`dCore = +5.99`) because `SiLU` lacks a hard-zero dead zone and cubic gradient coupling destabilizes optimization.

Probing `OLMoE`'s post-attention `RMSNorm` stream $x \in \mathbb{R}^D$ reveals a **near-constant virtual-bias direction** $v_{\text{bias}} = (C_{\text{core}} + 0.1 I)^{-1} \mu_{\text{core}}$ normalized so $\mathbb{E}_{x \sim \text{core}}[x^\top v_{\text{bias}}] = 1$ (empirical $\text{std} = 1.4\%$). Fitting a closed-form class-balanced Ridge vector $w_r$ (Skill vs. Core) and locking the gate row to $w_{\text{gate}} = \gamma (w_r - \tau v_{\text{bias}})$ achieves **`97.1%` open on unseen target prompts (`RMS 7.34`)** and **`0.0%` false triggers on unseen Core (`RMS 0.001` — `7,343×` quieter)**. Locking `w_gate` converts vacant-slot training into a smooth bilinear problem over $(W_{\text{up}}, W_{\text{down}})$ strictly inside disjoint vacant indices $S_k$ (`S_i ∩ S_j = ∅`, `0` core weights mutated).

### 3.3 Scaling to $K$ Cartridges & Siblings: $\beta$-Gauge Theorem and `ld.nn`

Scaling from $K = 2$ distinct domains to $K = 8$ domains containing adversarial near-neighbor siblings uncovers **two mechanistic failure modes** that blind 1-vs-Core gates cannot solve:

1. **The `SwiGLU` Negative-Well $K$-Summation Trap:** Because $\min_{z < 0} \text{silu}(z) = \text{silu}(-1.28) = -0.2785 \neq 0$, $K - 1$ off-target cartridges sitting modestly negative ($z \approx -1.3$) sum to $(K-1)(-0.25)$ reversed-sign activation into the residual stream — enough at $K = 8$ to degrade executable Python from `6/8 → 1–2/8`.
2. **The Token-0 Autoregressive Bootstrapping Paradox:** Blind 1-vs-Core gates fire on near-neighbor siblings (`12.5%–25%` cross-bleed). Conversely, linking gates using answer-only statistics lets a discriminative linker cheat by detecting already-emitted API tokens (`rs274` vs. `q274`), leaving the gate **closed (`-0.25`) at Token 0** (`<|assistant|>\n`) before generation begins!

**Theorem 1 (Exact Zero-Retraining `SwiGLU` $\beta$-Gauge Rescaling).** *For any `SwiGLU` slot $(w_{\text{gate}}, w_{\text{up}}, w_{\text{down}})$ and gauge factor $\beta > 1$, the zero-retraining parameter transformation*

$$\bigl(w_{\text{gate}}',\; w_{\text{up}}',\; w_{\text{down}}'\bigr) \;=\; \bigl(\beta w_{\text{gate}},\; \beta^{-1} w_{\text{up}},\; w_{\text{down}}\bigr)$$

*produces slot activation $h'(x) = \frac{1}{\beta}\,\text{silu}(\beta z)\cdot (x^\top w_{\text{up}})$ where $z = x^\top w_{\text{gate}}$. Consequently:*
- *On the positive (target) ray ($z > 0$): $\frac{1}{\beta}\,\text{silu}(\beta z) = \frac{z}{1 + e^{-\beta z}} \to z$ rapidly (e.g., at $z = +2.3$, $\beta = 3$ shifts activation by $< 0.1\%$), leaving trained $(W_{\text{up}}, W_{\text{down}})$ outputs invariant with **zero retraining**.*
- *On the negative (off-target / Core / sibling) ray ($z < 0$): $\frac{1}{\beta}\,\text{silu}(\beta z) = \frac{z}{1 + e^{\beta |z|}} = O(|z| e^{-\beta |z|})$, **exponentially annihilating the `-0.278` SiLU negative trough** (e.g., $>100\times$ suppression for $z = -3, \beta = 3$) and converting bias-free `SwiGLU` into a mathematical hard-zero hardware interrupt across arbitrary $K$.*

**Algorithm 1 (Zero-SGD Cartridge Linker `ld.nn`).** During independent compilation, each cartridge $k$ stores only lightweight second-moment sufficient statistics per layer: $(\mu_{a,k}, C_{a,k}, \bar{g}_k)$ over answer tokens and $(\mu_{0,k}, C_{0,k}, \mu_{p,k}, C_{p,k})$ over Token-0 (`<|assistant|>\n`) and prompt tokens. To link any subset of $K$ cartridges with **zero SGD, zero forward passes, zero raw training data, and untouched $W_{\text{down}}$**:

1. Weight competing cartridges $j \neq k$ by squared cosine similarity $s_{kj} \propto \max(0.1, \cos(\mu_{a,k}, \mu_{a,j}))^2$ to focus discriminative capacity on adversarial siblings, yielding $(\mu_{\text{sib}}, C_{\text{sib}}) = 0.65(\mu_{a,\text{oth}}, C_{a,\text{oth}}) + 0.35(\mu_{0,\text{oth}}, C_{0,\text{oth}})$.
2. Self-calibrate the Token-0 target from cartridge $k$'s own compiled gate: $z_{0,k} = \text{clip}(\text{silu}(\mu_{0,k}^\top w_{\text{gate},k}^{\text{orig}}) + 0.45,\, 0.80,\, 1.15)$.
3. Solve one closed-form $D \times D$ Target-Value Ridge system per layer ($\lambda = 8.0$, $z_- = -3.0$, $w_a = 1.4, w_0 = 0.6, w_{\text{sib}} = 1.6, w_c = 0.8, w_p = 0.2$):

$$\bigl(w_a C_{a,k} + w_0 C_{0,k} + w_{\text{sib}} C_{\text{sib}} + w_c C_{\text{core}} + w_p C_{p,k} + \lambda I\bigr)\,w_k = w_a (1.06\,\bar{g}_k)\mu_{a,k} + w_0 z_{0,k}\mu_{0,k} + z_-(w_{\text{sib}}\mu_{\text{sib}} + w_c \mu_{\text{core}} + 0.5 w_p \mu_{p,k})$$

4. Apply Theorem 1 ($\beta = 3.0$): $w_{\text{gate},k}' = \beta w_k$, $w_{\text{up},k}' = \beta^{-1} w_{\text{up},k}$, $w_{\text{down},k}' = w_{\text{down},k}$.

Linking all $K = 8$ cartridges across `L8–L15` completes in **`3.88 seconds`** on CPU/Metal.

---

## 4. Real-Metal Experiments on Pretrained 7B `OLMoE` (Stages 4C & 5)

All LLM experiments run natively in full BF16 on Apple Silicon (M4 Max, 128 GB unified memory) via MLX on **`allenai/OLMoE-1B-7B-0125-Instruct`** (`6.92B` params, `16` layers × `64` routed experts = `1,048,576` real `SwiGLU` neurons, `top-8` routing).

### 4.1 Zero-SGD Carving Frontier & Stage 4C Proof-of-Concept

Figure 3A plots the zero-SGD carving rate-distortion frontier across `0%–80%` MoE pruning. At `70%` cut (`2.41B`), cascading FP64 Cholesky beats magnitude pruning by **`500×` Core perplexity** (`3.37` vs. `9.60`, `+3.21` nat Trivia-vs-Core selectivity); at `80%` (`1.77B`), it beats magnitude by **`2,160×`** (`3.88` vs. `11.56`). Switching to **Delta-Ridge** (`||W_S - W_orig_S||²`) improves Core NLL at every cut (`50%`: `2.839 → 2.766`; `60%`: `3.103 → 2.819`; `70%`: `3.365 → 3.147`) and unlocks **`6/8 (75%)` real executable Python `pass@1`** at `35%` cut (`4.67B` BF16 / `~2.4 GB` 4-bit, `366,592` vacant slots).

In Stage 4C (Figure 3B), on the `70%`-carved `2.41B` core at exact matched `6.29M` trainable params/skill, merging two independently compiled custom API skills (`274bot_luau` + `win95_68k`) with zero retraining gave `vacant_expert_slot` **`69.2%` / `63.6%` live API recall**, **`7.2×–8.8×` less merge NLL interference** (`+0.079/+0.096`), **`6.9×` less Core forgetting** (`+0.083`), **`8.3×` less Voice KL** (`0.068`, `93.0%` argmax), **`2×` faster compilation** (`69s` vs. `136s`), and **`0.00e+00` bit-exact unmount**, while full-depth and late-only Backbone LoRA collapsed (`19.2%/36.4%` and `3.9%/36.4%`) into cross-skill garble (`#include "mac274_bore_glow..."`).

![Zero-SGD Carving Rate-Distortion Frontier and Stage 4C 2-Way Merge](figures/fig3_carving_frontier_and_4c.png)
*Figure 3: (A) Zero-SGD carving frontier on 7B `OLMoE` comparing Magnitude, zero-centered Cholesky, and Delta-Ridge Cholesky (annotated with executable Python `pass@1`). (B) Stage 4C `70%`-carved `2.41B` 2-way merge at matched `6.29M` params/skill.*

### 4.2 Stage 5: Multi-Cartridge Scaling (`K = 1 → 8`) & Adversarial Siblings

On the Delta-Ridge `35%`-carved `4.67B` functional reasoning core (`6/8` executable Python `pass@1`), we compile **8 independent novel API domains** (`8` train + `4` held-out test cases each = `32` live tasks) containing **3 adversarial near-neighbor sibling pairs**:
- **Pair 1 (Same Game + Same Language = Luau):** `S1: 274bot_combat` (`rs274.*`) vs. `S5: 274bot_quest` (`q274.*`).
- **Pair 2 (Same Language = Python):** `S3: py_async_bus` (`qbus.*`) vs. `S4: py_sql_orm` (`qsql.*`).
- **Pair 3 (Same Hardware = 68040):** `S2: win95_68k_c` (`mac68k_win95.h`) vs. `S7: m68k_asm` (`M68K_*`).
- Plus `S6: rust_ringbuf` (`rbuf`) and `S8: homelab_cli` (`homelabctl`).

Every skill is compiled **once independently** (`55` steps, `lr = 3.5e-4`, identical shared Core+Voice anchors) at exact matched **`4,194,304` trainable params/skill** (`L8–15`, `16` experts × `8` slots × `2` trainable projections for Vacant-Slot — using only `8,192 / 366,592 = 2.23%` of vacant slots across all 8 skills, `25–46 s`/skill vs. `47–69 s` for full-depth `L0–15` `r = 16` Backbone LoRA). We evaluate five zero-retraining merge methods — **Vacant-Slot Linked (OURS, `ld.nn`)**, **Vacant-Slot Blind**, **LoRA Sum**, **LoRA $1/\sqrt{K}$**, and **LoRA TIES-Merging (Yadav et al., 2023)** — across `K = 1`, `K = 2` (distinct), `K = 2` (adversarial siblings `S1 + S5`), `K = 4` (mixed), and `K = 8` (all 8 skills), plus **8 unit-tested Executable Python `pass@1` functions** run via `exec` (Table 3, Figure 1A–C).

| Regime & Method (`0` SGD Merge) | Held-Out NLL (`Δ` merge) ↓ | Custom API Recall ↑ (`Full`) | Sibling Bleed ↓ | `dCore` NLL | Voice KL ↓ (`Argmax`) | **Exec Py `pass@1` ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K=1` Single (`S1`):** `vacant_slot_linked` **(OURS)** | `0.111` (`+0.001`) | **`88.9%` (`3/4`)** | **`0.0%`** | `+0.035` | **`0.0064` (`96.1%`)** | — |
| `K=1` Single (`S1`): `lora_full_ties` | `0.086` (`+0.014`) | `88.9%` (`2/4`) | `0.0%` | `-0.422` | `0.2772` (`90.6%`) | — |
| **`K=2` Distinct (`S1+S2`):** `vacant_slot_linked` **(OURS)** | **`0.246` (`+0.017`)** | **`62.8%`** | **`0.0%`** | `-0.016` | **`0.0015` (`97.7%`)** | — |
| `K=2` Distinct: `vacant_slot_blind` | `0.234` (`+0.005`) | `78.3%` (`2/8`) | `0.0%` | `+0.070` | `0.0106` (`94.5%`) | — |
| `K=2` Distinct: `lora_full_sqrt` / `ties` | `0.259` / `0.269` | `55.5%` / `49.4%` | `0.0%` | `-0.575` | `0.3218` / `0.3117` | — |
| **`K=2` Siblings (`S1+S5`):** **`vacant_slot_linked` (OURS)** | **`0.101` (`+0.033`)** | **`76.7%` (`3/8`)** | **`0.0%`** | **`-0.009`** | **`0.0019` (`96.9%`)** | — |
| `K=2` Siblings: `vacant_slot_blind` | `0.494` (`+0.426`) | `16.7%` (`0/8`) | `12.5%` | `+0.105` | `0.0124` (`94.5%`) | — |
| `K=2` Siblings: `lora_full_sum` | `0.210` (`+0.167`) | `36.1%` (`2/8`) | **`50.0%`** | `-0.250` | `0.3958` (`89.1%`) | — |
| `K=2` Siblings: `lora_full_sqrt` | `0.106` (`+0.062`) | `48.6%` (`1/8`) | **`37.5%`** | `-0.505` | `0.3380` (`89.1%`) | — |
| `K=2` Siblings: `lora_full_ties` (NeurIPS'23) | `0.123` (`+0.079`) | `38.9%` (`2/8`) | **`50.0%`** | `-0.486` | `0.3337` (`87.5%`) | — |
| **`K=4` Mixed (`S1–S4`):** `vacant_slot_linked` **(OURS)** | **`0.239` (`+0.112`)** | `43.0%` (`2/16`) | **`0.0%`** | `-0.037` | **`0.0032` (`97.7%`)** | — |
| `K=4` Mixed: `vacant_slot_blind` | `0.401` (`+0.274`) | `40.7%` (`1/16`) | **`25.0%`** | `+0.067` | `0.0234` (`93.8%`) | — |
| `K=4` Mixed: `lora_full_sqrt` / `ties` | `0.293` / `0.336` | **`65.0%` / `62.3%`** | `0.0%` | `-0.567` | `0.3310` / `0.3418` | — |
| **`K=8` All (`BF16`, 3 Sibling Pairs):** **`vacant_slot_linked` (OURS)** | **`0.278` (`+0.141`)** | **`52.0%` (`7/32`)** | **`0.0%`** | **`-0.064`** | **`0.0058` (`98.4%`)** | **`7/8 (87.5%)`** |
| `K=8` All (`BF16`): `vacant_slot_blind` | `1.022` (`+0.885`) | `23.6%` (`0/32`) | `12.5%` | `+0.208` | `0.0643` (`91.4%`) | `1/8 (12.5%)` |
| `K=8` All (`BF16`): `lora_full_sum` | `5.382` (`+5.269`) | `0.0%` (`0/32`) | `0.0%` *(dead)* | `+3.858` | `2.2033` (`46.9%`) | **`0/8 (0.0%)`** |
| `K=8` All (`BF16`): `lora_full_sqrt` | `0.633` (`+0.521`) | `45.5%` (`5/32`) | `0.0%` | `-0.521` | `0.3487` (`90.6%`) | **`0/8 (0.0%)`** |
| `K=8` All (`BF16`): `lora_full_ties` (NeurIPS'23) | `0.791` (`+0.679`) | `35.2%` (`5/32`) | `0.0%` | `-0.404` | `0.3514` (`91.4%`) | **`0/8 (0.0%)`** |

*Table 3: Stage 5 real-metal `OLMoE-7B` (`4.67B` Delta-Ridge core) zero-retraining scaling across `K = 1 → 8` (`exp5_cartridge_scaling_and_stress.json`).*

**Key quantitative observations:**
- **Adversarial siblings destroy LoRA merging:** On `K=2_siblings` (`274bot Combat` + `274bot Quest`), LoRA TIES literally merged `rs274` into `q274` (`local rs274 = require('rs274'); rs274.get_quest_varp(...)`), causing **`50.0%` overall bleed (`100%` on `S5`)** and `38.9%` API recall. Our `ld.nn` + $\beta$-gauge linker held **`76.7%` API recall**, **`0.0%` bleed**, **`0.101` NLL**, and **`0.0019` Voice KL (`176×` cleaner than TIES)**.
- **Full `K = 8` scaling sweeps every metric:** At `K = 8`, `vacant_slot_linked` delivers **`2.85×` lower NLL than LoRA TIES** (`0.278` vs. `0.791`), **`2.28×` lower than $1/\sqrt{K}$** (`0.633`), **`19.4×` lower than LoRA Sum** (`5.382`), highest API recall (`52.0%`), **`0.0%` bleed**, **`61×` lower Voice KL than TIES** (`0.0058` nats, `98.4%` exact argmax), and **`7/8 (87.5%)` executable Python `pass@1`** — while **every LoRA merge baseline (`Sum`, `1/√K`, `TIES`) collapses to `0/8` executable Python**!

### 4.3 Post-Merge 4-Bit MLX Quantization Survival (`~2.4 GB`)

To test whether `SwiGLU` $\beta$-gauge gates survive aggressive edge deployment, we materialize all 8 linked cartridges into the stock `4.67B` model and immediately apply standard 4-bit affine quantization (`nn.quantize(model, group_size=64, bits=4)`, `~2.4 GB` footprint). Because MLX quantizes each expert neuron row independently in groups of 64, scaling vacant `w_gate` rows by $\beta$ and `w_up` rows by $\beta^{-1}$ introduces **zero quantization-range collision with frozen core rows** (Table 4, Figure 1D):

| Post-Merge 4-Bit Model (`group_size=64, bits=4`) | 8-Skill NLL ↓ | 8-Skill API Recall ↑ (`Full`) | Sibling Bleed ↓ | Core NLL ↓ | Voice KL vs. BF16 Core ↓ | **Exec Python `pass@1` ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `carved_core_4bit` (empty core floor) | `2.085` | `6.8%` (`0/32`) | `0.0%` | `2.566` | `0.2010` *(quant floor)* | `3/8 (37.5%)` |
| **`vacant_slot_linked_K8_4bit` (OURS)** | **`0.297`** | **`51.4%` (`5/32`)** | **`0.0%`** | **`2.516`** | **`0.1994` (`+0.000`!)** | **`5/8 (62.5%)`** |
| `lora_full_ties_K8_4bit` (NeurIPS'23) | `0.833` | `37.7%` (`4/32`) | `0.0%` | `2.250` | `0.3721` (`+0.171`) | **`0/8 (0.0%)`** |

*Table 4: Post-merge 4-bit MLX quantization survival across all 8 skills + Executable Python (`exp5_cartridge_scaling_and_stress.json`).*

Our 4-bit `K = 8` linked model retains **`98.8%` of its BF16 API recall** (`51.4%` vs. `52.0%`, `+0.019` NLL drift — including `66.7%` on `274bot Combat`, `75.0%` on `274bot Quest`, `60.0%` on `Win95-68k C`, `77.8%` on `68040 Asm`, `58.8%` on `homelabctl`), **`0.0%` bleed**, **literally zero extra Voice KL above the empty 4-bit core quantization floor** (`0.1994` vs. `0.2010`), and **`5/8 (62.5%)` executable Python `pass@1`** versus **`0/8`** for 4-bit LoRA TIES.

![Stage 5 Multi-Cartridge Scaling, Sibling Bleed, Voice KL, and 4-Bit Survival](figures/fig1_stage5_k_scaling_and_siblings.png)
*Figure 1: Headline Stage 5 results on real 7B `OLMoE`: (A) Zero-retraining skill retention `K = 1 → 8`; (B) Adversarial sibling cross-bleed (`0%` across all regimes for `ld.nn`); (C) Flat Voice KL (`0.0058` nats at `K = 8`, `61×` below TIES); (D) BF16 & post-merge 4-bit quantization survival (`~2.4 GB`) on 8-skill API recall and executable Python `pass@1`.*

### 4.3 Stage 6: Real-World `274bot` L2 Strategist & Real-VM Sandbox Execution (`160` Verified Luau v2 Scripts)

Moving beyond synthetic 8-example DSLs, Stage 6 evaluates our toolchain on a complete real-world production API surface: **274bot 0.9.0 RC 1's Luau API v2** (`73` live runtime members across `17` namespaces, closed-grammar `manifest { apiVersion = 2 }` parser, strict `mlua` sandbox with no `require`/`os`, and 17 colon-method `onPaint(ctx)` canvas primitives). We synthesized and verified a stratified 8-domain corpus (`data/274bot_luau_l2/`: **`128` train + `32` strictly held-out test**, `10,265` lines / `124,516` OLMoE tokens, **`73/73` (`100%`) live `api.*` coverage in both train and test**, **`160/160` Tier 1–4 pass**, `0` hallucinated APIs).

Every generated held-out script is graded deterministically by 274bot's **real Rust 4-tier sandbox verifier** (`crates/script-luau/examples/verify_luau_corpus.rs`): **T1** zero-VM manifest acceptance, **T2** real `mlua` sandbox compile, **T3** 12-tick synthetic execution with seat settling (`Walk`, `BankPlan`, `Combat`, `NeuralCombat`, `Gather`, `Acquire`, `Shop`, `QuestProgress`) + `onPaint` + `onStop` (zero runtime errors), and **T4** static `api.*` audit (`0` hallucinated members) + expected behavior match. We evaluate **10 arms** on the exact same Delta-Ridge `35%`-carved `4.67B` OLMoE core (monolithic `12.58M` params vs. fair-tuned `r=48` Backbone LoRA, plus modular `K = 8` domain sub-cartridges and post-merge `~2.4 GB` 4-bit MLX quantization):

| Arm (`4.67B` Carved OLMoE, `32` Unseen 274bot Tasks) | Held-Out NLL ↓ | T1 Manifest ↑ | T2 Compile ↑ | **T3 Zero-Err Exec ↑** | **T4 Full Pass ↑** | Exp. API Recall ↑ | Halluc. Scripts ↓ | Core NLL (`2.597`) | **Voice KL ↓** | Exec Py ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_carved_35` (zero-shot) | `1.914` | `0/32` | `0/32` | `0/32` | `0/32` | `4.9%` | `9/32` | `2.597` | `0.0000` | `6/8` |
| **`vacant_monolithic` (OURS, BF16, `0` core mut.)** | **`0.664`** | `27/32` (`84%`) | `18/32` (`56%`) | **`5/32` (`2.5×`)** | `0/32` | `52.6%` | `15/32` | **`2.598`** (`+0.001`) | **`0.0006`** (**`67.5×`**) | `5/8` |
| `lora_monolithic_matched_lr` (`r=48, 3.5e-4`) | `6.516` | `0/32` | `0/32` | `0/32` | `0/32` | `0.0%` | `0/32` | `7.636` | `4.9418` | `0/8` |
| `lora_monolithic_tuned` (`r=48, 1.0e-4`) | `0.673` | **`32/32`** | `27/32` | `2/32` | `0/32` | `62.1%` | `14/32` | `2.174` | `0.0405` | `5/8` |
| `vacant_modular_k8_blind` (`K=8` unlinked) | `3.150` | `0/32` | `0/32` | `0/32` | `0/32` | `6.2%` | `14/32` | `2.804` | `0.0111` | `3/8` |
| `vacant_modular_k8_linked` (`K=8` `ld.nn` 1v7) | `1.294` | `0/32` | `0/32` | `0/32` | `0/32` | `3.4%` | `2/32` | `2.592` | `0.0010` | `6/8` |
| **`vacant_modular_k8_coop` (`K=8` `1/√K + β=3`)** | `1.425` | **`23/32` (`72%`)** | `1/32` | `0/32` | `0/32` | **`55.2%`** | `24/32` | **`2.598`** (`+0.001`) | **`0.0011`** (**`135×`**) | **`7/8`** |
| `lora_modular_k8_sqrt` / `ties` (`K=8` LoRA) | `3.009` / `4.085` | `0/32` | `0/32` | `0/32` | `0/32` | `0.0%` | `0/32` | `2.020` / `2.083` | `0.1481` / `0.1541` | `2/8` / `1/8` |
| **`vacant_monolithic_4bit` (`~2.4 GB`, OURS)** | **`0.688`** | `28/32` (`88%`) | `22/32` (`69%`) | **`7/32` (`3.5×`!)** | **`1/32`** (**only!**) | **`62.2%`** | **`14/32`** | `2.573` | `0.2015` | `4/8` |
| `lora_monolithic_tuned_4bit` (`~2.4 GB`) | `0.714` | `31/32` | `28/32` | `2/32` | `0/32` | `59.9%` | `20/32` | `2.243` | `0.1267` | `5/8` |

Three concrete scientific takeaways emerge directly from real-VM execution:
1. **Real-VM execution exposes what NLL and syntax proxies hide:** Fair-tuned `r=48` Backbone LoRA writes clean manifests (`32/32`) and Lua syntax (`27/32`), yet fails `25/27` (`92.6%`) at runtime on hallucinated request keys (`retryOnRlcord`, `allowInteract`, `allowDeath`) and type mismatches. With `0` core weights mutated and `1.51×` faster compilation (`365s` vs. `551s`), **`vacant_monolithic`** beats fair-tuned LoRA on held-out NLL (`0.664` vs. `0.673`), **`2.5×` real zero-error execution (`5/32` vs. `2/32`)**, and **`67.5×` lower Voice KL (`0.0006` vs. `0.0405`)**.
2. **Deployable `~2.4 GB` 4-bit survival improves real-VM execution:** Post-merge 4-bit MLX quantization (`vacant_monolithic_4bit`, `1.95s`/script) achieves the strongest real-VM execution across all 10 arms — **`7/32` (`21.9%`, `3.5×` 4-bit LoRA)**, **`62.2%` expected API recall**, **`43%` fewer hallucinated scripts** (`14/32` vs. `20/32`), and the **only full Tier 4 pass (`d2_test_01`)** on strictly unseen tasks.
3. **The Shared-Prefix Subspace Separability Law for `ld.nn`:** Whereas contrastive `1-vs-(K-1)` linking cleanly separates *distinct* APIs (Stage 5), splitting a *single shared-prefix API* (identical system prompt + `manifest { apiVersion = 2 }` header across all 8 sub-cartridges) causes `7:1` negative repulsion to close all 8 gates (`0/32` T1, `3.4%` API, `VKL 0.0010`). Replacing repulsive linking with **zero-SGD cooperative `1/√K + β = 3.0`** (`vacant_modular_k8_coop`) immediately recovers **`23/32` (`72%`) valid manifests, `55.2%` API recall, `VKL 0.0011` (`135×` cleaner than LoRA), and `7/8` (`87.5%`) executable Python**, while both `1/√K` and NeurIPS'23 `TIES` LoRA collapse completely (`0/32`, `0.0%` API, `1–2/8` Python). One cohesive API surface belongs in one cohesive Vacant-Expert Cartridge; `ld.nn` composes distinct skill surfaces.

![Stage 6 Real-World 274bot L2 Strategist Results](figures/fig4_stage6_274bot_l2.png)
*Figure 4: Stage 6 real-world `274bot` L2 Strategist (`160` real-VM-verified Luau v2 scripts, `73/73` live APIs) on carved `4.67B` `OLMoE`.*

### 4.4 Stage 7: Scaling to Real 35B `Qwen4-35B-A3B` & Three Fine-Grained MoE Laws

Scaling our exact `160`-script `274bot` L2 Strategist onto native 8-bit affine MLX **`Qwen4-35B-A3B`** (`40` layers × `256` routed experts, `d_ff = 512`, modifying **only `L32..L39`** with **`0%` DeltaNet, `0%` QSA attention, and `0%` `L0..31` mutated**) exposed three structural laws specific to fine-grained 256-expert MoEs (Table 5, Figure 4B):

| Arm (`Qwen4-35B-A3B`, `L32..L39` Only, `0%` DeltaNet/L0–31) | Held-Out NLL ↓ | T1 Manifest ↑ | **T2 Compile ↑** | T3 Exec ↑ | **API Recall ↑** | Halluc ↓ | Core NLL | **Voice KL ↓ (Argmax)** | Exec Py ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_qwen4_8bit` (zero-shot) | `0.910` | `0/32` | `0/32` | `0/32` | `26.9%` | `26/32` | `1.748` | `0.0000` (`100%`) | `8/8` |
| `carved_L32_39_25pct` (empty, `262k` slots) | `0.940` | `0/32` | `0/32` | `0/32` | `32.9%` | `25/32` | `1.756` | `0.1113` (`87.5%`) | `8/8` |
| `carved_L32_39_6pct` (empty, `65.5k` slots) | `0.922` | — | — | — | — | — | `1.760` | **`0.00271` (`97.7%`, `41×`!)** | — |
| `vacant_L32_39_monolithic` (`32×16`, `63.8%` cov) | `0.495` | `19/32` | `8/32` | `2/32` | `50.1%` | **`12/32`** | `1.756` | `0.1115` (`85.9%`) | `8/8` |
| `lora_L32_39_shared_expert` (`15.73M`, `100%` cov) | **`0.482`** | **`25/32`** | `13/32` | **`3/32`** | `65.7%` | `14/32` | `1.633` | `0.4509` (`78.1%`) | `8/8` |
| `vacant_L32_39_modular_k8_coop` (`K=8, 1/√8`) | `0.955` | `1/32` | `0/32` | `0/32` | `28.5%` | `13/32` | `1.760` | `0.1174` (`87.5%`) | `8/8` |
| **`vacant_L32_39_modular_k8_coh1_8` (`K=8, 1/8, 0s`)** | `0.613` | `17/32` | `12/32` | `1/32` | `58.2%` | `25/32` | `1.701` | `0.1118` (`87.5%`) | **`8/8`** |
| **`vacant_L32_39_wide128x4_ep5` (`128×4`, `94.7%` cov, `β=1.25`)** | `0.596` | `23/32` | **`16/32`** | `2/32` | **`67.0%`** | `16/32` | **`1.698`** | **`0.0247` (`95.3%`, `18.3×`!)** | **`8/8`** |

*Table 5: Stage 7 real-metal `Qwen4-35B-A3B` scaling (`results/stage7_qwen4_l2/summary.json`). At `β=2.0` (0s retrain), `wide128x4` hits Voice KL **`0.00321` (`140×` cleaner than Shared-Expert LoRA)**.*

1. **Surgical Micro-Carving Law (`6.25%` beats `25%` by `41×`):** Because 256-expert MoEs have narrow experts (`d_ff = 512`), cutting `25%` imposed a `0.1113`-nat Voice KL floor; cutting only `6.25%` (`32` slots/expert = `65,536` total slots in `75.7s`, `0` SGD) cut recon error `3×` (`0.98% → 0.33%`) and slashed Voice KL **`41×` to `0.00271` nats (`97.7%` argmax)**.
2. **Wide-Allocation Routing Coverage Law (`128×4` beats `32×16` AND beats Shared-Expert LoRA):** At matched `16.78M` params (`0.048%` of 35B), spreading slots shallow-and-wide (`128×4`) lifted router coverage from `63.8% → 94.7%`, beating matched `15.73M` Shared-Expert LoRA on real `mlua` T2 compilation (**`16/32` vs. `13/32`**) and API recall (**`67.0%`** #1 overall) while keeping Voice KL **`18.3×` cleaner at `β=1.25` (`0.0247` vs. `0.4509`)** and **`140×` cleaner at `β=2.0` (`0.00321`)** with zero runtime wrappers.
3. **Coherent-Ensemble `1/K` Scaling Law (Three-Regime Superposition Diagram):** On `K=8` co-firing Luau cartridges sharing one syntax manifold, `1/√8` overshot the residual stream by `√8 ≈ 2.83×` (`T2 0/32`); switching `scale_down` to **`1/8`** with `0.0s` retraining immediately recovered **`T1 17/32, T2 12/32, API 58.2%, Py 8/8`**. Stages 5–7 thus define three superposition regimes: **orthogonal triggers → `ld.nn` (`scale=1`)**, **partially overlapping → `1/√K`**, **shared-manifold coherent → `1/K`**.

![Stage 7 Qwen4-35B-A3B Scaling Laws](figures/fig4b_stage7_qwen4_35b.png)
*Figure 4B: Stage 7 real-metal `Qwen4-35B-A3B` scaling: (A) `6.25%` micro-carving `41×` Voice KL drop; (B) Wide `128×4` beating matched-budget LoRA on T2 compile & API recall; (C) Zero-retraining $\beta$-Gauge Pareto dial (`18×–140×` cleaner); (D) Zero-retraining Coherent `1/8` rescue on `K=8` modular cartridges.*

---

## 5. Building From Nothing: Analytical $D_4$/$S^2$ PDEs & The Grand Unification (Stage 8)

While Stages 1–7 operate top-down on pretrained networks, Stage 8 tests the dual bottom-up hypothesis inspired by `@cirnosad` (2026) and the Boundary-Value Episode functional: *can we replace buried spatial convolutions with exact zero-parameter symmetry Green's functions (`0%` buried readout MLP), and snap our exact same `SwiGLU` $\beta$-Gauge cartridges onto that frozen analytical core?*

### 5.1 Stage 8A: Zero-Spatial-Parameter Analytical $S^2$ Spinor PDE on Real Othello

On `3,200` train / `800` $D_4$-deduplicated held-out real $8\times 8$ Othello positions (depth-3 alpha-beta oracle + 60-game mirrored arena), we build `AnalyticalS2SpinorPDE` using exact $D_4$ Dirichlet/Neumann lattice Green's functions (`0` learned spatial weights!) feeding an open-top $S^2$ spinor readout (Table 6, Figure 5):

| Model (`8×8` Real Othello, 60-Game Mirrored Arena) | Params | Test $R^2$ ↑ | Sign Acc ↑ | Arena Win % ↑ (`Margin`) | Direct H2H vs. ConvResNet |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense_mlp` | `131,713` | `0.8824` | `94.0%` | `50.0%` (`-1.2d`) | — |
| `conv_resnet` (4-block 2D CNN) | `127,649` | `0.9218` | `95.6%` | `38.3%` (`-5.8d`) | — |
| `analytical_s2_tiny` (**`0` spatial weights**) | **`623`** | `0.9517` | `96.9%` | `55.8%` (`+5.3d`) | — |
| **`analytical_s2_open` (OURS, `69×` smaller)** | **`1,847`** | **`0.9549`** | **`97.4%`** | **`65.8%` (`+9.0d`)** | — |
| **`analytical_bv_spinor` (OURS, BV functional)** | **`2,234`** | **`0.9531`** | **`97.0%`** | **`62.5%` (`+8.3d`)** | **`67.5%` (`+12.4d`; `78.3%` vs MLP)** |

*Table 6: Stage 8A real $8\times 8$ Othello benchmark (`exp8a_othello_analytical_pde.json`).*

A controlled **Unburying Twin Audit** (`Buried MLP 111,889p` vs. `Open-Top 13,249p`, `8.4×` smaller, `0%` buried readout) lifted `Test R²` (`0.9152 → 0.9405`), jumped linear probe readout (`0.8740 → 0.9325`), **collapsed nonlinear RBF residual `4.2×`** (`0.0426 → 0.0102`), lifted arena win rate **`+11.6` pts** (`36.7% → 48.3%`, `55.0%` H2H), and shifted the `Micro 0` corner-`a1` propagator from a localized dot to a board-wide standing wave (Figure 5).

![Stage 8A Othello Analytical S2 PDE & Unburying Phase Transition](figures/fig5_stage8a_othello_pde_unburying.png)
*Figure 5: Stage 8A real Othello benchmark: `1.85k` zero-spatial-param analytical $S^2$ PDE beats `128k` ConvResNet (`65.8%` vs. `38.3%`), and removing buried readout MLPs collapses nonlinear RBF residual `4.2×`.*

### 5.2 Stage 8B: The Grand Unification (Frozen Analytical PDE + `SwiGLU` $\beta$-Gauge Cartridges)

In a 2D Tactical Hybrid world combining smooth Green's-function physics with `4` discrete non-smooth rule exceptions (including adversarial near-neighbor siblings `E1↔E2` and cross-modal `E3`), `analytical_pde_only` (`1,855p`) nails continuous physics (`Base R² = 0.9998`, `MSE 0.00005`) but misses discrete jumps (`Exc MSE = 0.672`, `50.2%` sign). Freezing the `1.85k` PDE (`0` backbone params mutated) and compiling `4` disjoint `SwiGLU` $\beta$-Gauge exception cartridges (`0.70s` compile, `0.65ms` closed-form `ld.nn` link, `3,183p` total = `41×` smaller than `131k` ConvResNet) achieves **`Base R² = 0.9966`** (`23.4×` lower Base MSE than blind `0.0257`, `59×` lower than Replay ConvResNet `0.0648`), **slashes Exc MSE `9.5×` → `0.0706`** (`3.25×` < Replay ConvResNet `0.2295`, `4.40×` < `152k` Dense MLP Joint Oracle `0.3108`, `14.3×` < Seq FT `1.0113`), hits **`96.5%` Exc Sign Acc** (vs. `80.2%`/`73.0%`/`50.0%`), cuts `E1↔E2` sibling cross-bleed **`32×–34×`** (`0.066 → 0.002`), and unmounts bit-exactly (`0.00e+00`, Figure 6). As an honest negative control on real Othello, when residual error is genuine depth-3 lookahead search rather than a static feature-gated rule, `β`-Gauge slots remain safely silent (`0.00148` drift) instead of corrupting the base model.

![Stage 8B Grand Unification](figures/fig6_stage8b_grand_unification.png)
*Figure 6: Stage 8B Grand Unification: frozen `1.85k` analytical $S^2$ PDE + 4 linked `SwiGLU` $\beta$-Gauge exception cartridges (`3,183p`) beats `131k–152k` joint/replay baselines while cutting sibling bleed `32×–34×` and staying silent on non-static lookahead search.*

---

## 6. Out-of-Core Streaming & 1-Pass Causal Localization up to `~550B` Parameters (Stage 9)

To scale causal localization ("*where* to edit") beyond single-GPU memory limits, we unite `HarleyCoops/Substrate`'s divided-memory layer-major streaming and observable routing (Cooper, 2026) with our **1-pass reverse causal pullback**: differentiating a decision functional $F(\text{logits})$ w.r.t. zero residual deltas $\delta_\ell$ after every MoE block yields exact first-order counterfactual suppression estimates $\hat{D}(\ell, e) = \langle c_{\ell,e},\, \partial F/\partial \delta_\ell \rangle$ for **all $L \cdot k$ active experts simultaneously in ONE backward pass** (instead of `240–304` counterfactual replays), plus exact additive within-expert neuron attribution $\sum_j \hat{D}_{\text{neuron}}(\ell,e,j) = \hat{D}(\ell,e)$.

We evaluate on **two real frontier MoEs** on a single 128 GB Mac (100% read-only on `/Volumes/data/model_weights`): (A) **`Qwen4-35B-A3B`** (`40L × 256E = 10,240` experts, `top-8`) and (B) **`~550B DeepSeek-V4.1-Flash-1214`** (`510.3 GB` on SMB NAS, `40L × 384` native FP4 `ue8m0` experts = **`15,360` experts**, `top-6`, 20-iter Sinkhorn HC, YaRN compressed sparse attention + `attn_sink`, and two `100 GB` Engram tables streamed lazily via `safe_open` + `64 GB` `PackedTensorLRU` in **`40.2 GB` peak RSS**; Table 7, Figure 7):

| Specimen & Fault Line | Streamed Disk / Cache | 1-Pass Wall (`Speedup`) | **1-Pass `D_hat` vs. `D_exact` ($r$ / $\rho$)** | Top-5 Rec / Sign-10 | vs. Route Freq $r$ | vs. Norm $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **35B Qwen4** `274bot` Luau (`api.rip` vs `combat`) | Resident MLX | **`0.51s`** | **`0.9844` / `0.9790`** *(L32..39)* | `80%` / `100%` | `-0.2225` | `0.8116` |
| **35B Qwen4** `6EQUJ5` Wow! (`'6'` vs `'U'`) | Resident MLX | **`0.25s` (`155×`)** | **`0.8606` / `0.5139`** *(L32..39)* | `60%` / `90%` | `0.1400` | `0.1612` |
| **35B Qwen4** `19×23` / `17×23` (`L32:E135` `+7.13`) | Resident MLX | **`0.11s` (`112×`)** | **`0.8589` / `0.9714`** *(19×23)* | `80%` / `100%` | `-0.0317` | `0.6115` |
| **`~550B` DeepSeek-V4.1** `France` (`Paris 82.7%`) | **`27.6 GB` (`5.4%`)** | **`19.8s` (`84.7×`, `0 GB`)** | **`0.9120` / `0.8857`** *(ALL L0..39!)* | **`100%` / `100%`** | `0.4710` | `-0.1525` |
| **`~550B` DeepSeek-V4.1** `6EQUJ5` Wow! (`U` vs `6`) | **`29.9 GB` (`5.9%`, `0.25 MB` Engram)** | `19.5s` *(L30..39)* | **`0.8998` / `0.9559`** *(ALL L0..39!)* | `60%` / **`100%`** | **`-0.4218`** *(`0%`)* | `0.4956` |

*Table 7: Stage 9A & 9B 1-pass reverse causal pullback vs. exact Substrate counterfactual suppression (`identity_err = 0.00e+00` across all runs).*

Four findings stand out across 35B and 550B scale:
1. **Hybrid vs. Pure-Attention Depth Horizon Law:** On `Qwen4-35B-A3B` (75% custom-kernel `GatedDeltaNet` with cut VJP), 1-pass pullback is ultra-accurate in late decision layers `L32..39` (`r = 0.86–0.98`, nailing `#1–#3` Luau hallucination experts including `L39:E12` with `freq = 0.01`) but attenuates below `L20`. On pure-attention **`550B DeepSeek-V4.1-Flash`**, gradient flow remains non-vanishing down to `L0` (`0.50 → 2.30 → 0.53`), achieving **`100%` Top-5 Recall all the way to mid-depth `L18:E147`** (`D_exact = -1.19`) and catching mid-depth `flip = True` experts (`L28:E48`, `L27:E126`).
2. **Adaptive Cache Transfer (`Japan → ' Tokyo' 83.1%`):** Immediately after `France`, `Japan` achieved a **`93.7%` RAM cache hit rate**, reading just **`1.43 GB / 510.3 GB` (`0.28%`!)** over SMB.
3. **Revisiting-Expert Computation Dominance (`EXPERT-CONTRIBUTION.md`):** Exact `c_B - c_A = g_B(y_B - y_A) + (g_B - g_A)y_A` decomposition across `158–267` shared `(L, E)` pairs proves **`79.7%–84.5%`** of expert output change comes from changed computation `Δy` (not router gain `Δg`, identity error `< 7.1e-6`).
4. **Within-Expert Causal Sparsity & Zero-Write 8-Neuron Surgical Edits:** Inside winning experts, just **`5.7%–12.3%`** of neurons carry 50% of causal mass (`131/2,304` FP4 neurons in `550B L36:E130`, `sum_j` rel err `1.14e-6`, `0` dead `w2` neurons). Editing **only 8 neurons in 1 single expert** shifted `U vs 6` margin **`+3.19` logits** with **Voice KL `0.000360` (`98.44%` argmax)** on 35B Qwen4 (`0.000047%` of params), and **`+4.745` logits** with **`0.000000` Japan control KL** on **`550B DeepSeek-V4.1`** (`40,960` params = **`0.000007%`** of 550B, zero bytes written to NAS!).

![Stage 9 Substrate-Style Streaming & 1-Pass Causal Localization (35B -> 550B)](figures/fig7_stage9_causal_localization.png)
*Figure 7: Stage 9 dual-scale causal localization (`35B Qwen4 → ~550B DeepSeek-V4.1`): (A) 1-pass `D_hat` vs. exact `D_exact`; (B) Dominance over route frequency & output norm; (C) Revisiting-expert `c_B - c_A` decomposition & 550B streaming footprint; (D) Within-expert causal sparsity & zero-write 8-neuron surgical edits.*

---

## 7. Open-Top Analytical PDE + Frozen-Core Cartridge JEPA World Models (Stage 10)

Joint-Embedding Predictive Architectures (JEPA; LeCun, 2022; Assran et al., 2023) aim to learn predictive world models in abstract latent space without pixel reconstruction, yet struggle with four coupled failure modes: (1) representation collapse, (2) multi-step rollout drift, (3) catastrophic forgetting when adapting online to unseen discrete mechanics, and (4) Jensen's-inequality failure under heavy-tailed stochastic risk. Stage 10 tests whether uniting our **zero-spatial-parameter Open-Top Analytical PDE Encoder** (Stage 8A), **Frozen Smooth Core + Disjoint `SwiGLU` $\beta$-Gauge Transition Cartridges** (Stages 5 & 8B), and **Boundary-Value 2-Branch Planning** solves all four (Table 8, Figure 8).

| Benchmark | World Model (`0` RL Policy Weights) | Base / Key Metric ↓ | Retained / 4-Boss ↑ | New M4 / Crit ↑ | Core Drift / Unmount |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Door 1 (`8×8` Grid)** | `EMA+VICReg JEPA` (Bardes et al., 2022) | `0.47422` (P2 Base) | `2.2%` (Orig Plan) | `10.0%` (M4 Plan) | Distractor bleed |
| *(16 noisy distractors;* | `Recon World Model` | `0.56613` (P2 Base) | `2.2%` (Orig Plan) | `8.3%` (M4 Plan) | Distractor bleed |
| *unseen M4 pre-repair* | `Monolithic Open-Top Seq-FT` | `0.40272` (`24×` forget) | `11.1%` (Orig Plan) | `30.0%` (M4 Plan) | `0.576` 8-step MSE |
| *`= 46.7%`)* | `Monolithic Open-Top + 50% Replay` | `0.04950` (`190×` ours) | `28.9%` (Orig Plan) | `61.7%` (M4 Plan) | `0.122` 8-step MSE |
| | **`PDE-Cartridge-JEPA` (OURS, `0.03s` repair)** | **`0.00026`** (`0.00045` P1 roll) | **`87.8%`** (`0.0%` drift) | **`100.0%`** (`60/60`) | **`0.0` / `0.0e+00`** |
| **Door 2 (Real `274bot`)** | `Base JEPA` (E0 only; `17×–44×` surprise) | `2.8%` Sniper | `66.50%` (400 fights) | — | `0` RL weights |
| *(`288`-f32 `ObsV3` + `225`* | `Monolithic Open-Top Seq-FT JEPA` | `0.0%` Pray Drain | `73.25%` (400 fights) | — | Catastrophic forget |
| *`walk_grid`; Stage 2D* | `Monolithic Open-Top + 50% Replay` | `80.9%` Unprot Burst | `95.75%` (400 fights) | — | Requires full replay |
| *WS-RSI `= 89.75%`)* | **`RS274-Cartridge-JEPA` (OURS, `0.18s` repair)** | **`100%` Norm/Pray/Snip** | **`98.50%`** (`394/400`) | `93.3%` Unprot | **`0.0` / `0.0e+00`** |
| **Door 2 Stochastic Crits** | `Single-Mean JEPA` (`25%` `1.55–1.95×` crit) | `52/200` crit deaths | `91.25%` (4-Boss) | `74.0%` (`66.7%` 4B) | Jensen failure |
| *(55% miss, 20% graze)* | **`Boundary-Value 2-Branch` (OURS)** | **`25/200`** (`2.1×` fewer!) | **`95.50%`** (`+4.25pp`) | **`87.5%`** (**`85.0%`** 4B) | **`0.0%` other drift** |

*Table 8: Stage 10A (Door 1 2D Grid) and Stage 10B (Door 2 real `274bot` 400-fight arena + stochastic crit stress test; `exp10a_pde_cartridge_jepa.json`, `exp10b_274bot_tick_jepa.json`).*

- **Door 1 (`exp10a_pde_cartridge_jepa.py`):** Zero-spatial-param $D_4$ Green's functions lock out representation collapse (`std 0.506` vs. `NaiveJEPA 0.0437`) and yield exact `0.0` drift under 16 randomized distractors. On unseen online `M4 Surge Pad`, rollout surprise spikes **`6.23×`** (`100%` TPR @ `1%` FPR), and compiling a 4th disjoint cartridge in **`0.032s`** lifts `M4` planning **`46.7% → 100.0%`** while keeping base MSE (`0.00026`) and original planning (`87.8%`) completely invariant (`0.0e+00` unmount).
- **Door 2 (`exp10b_274bot_tick_jepa.py`):** Directly on `274bot`'s `ObsV3CombatSim` (with **zero RL policy weights** — pure 3-tick latent MPC!), strict 1-mechanic-per-cartridge decomposition (`c1_ppot`, `c2_fast_drain`, `c3_eat`, `c4_sniper_lag2`) with within-encounter contrastive negatives hits **`98.50%`** (`394/400` unseen fights; `100%` normal/prayer/sniper, `93.3%` unprot burst) in `0.18s` (`0.75ms` link, `0.0` drift/unmount), surpassing Stage 2D's `autonomous_ws_rsi` policy (`89.75%`) and `Monolithic + 50% Replay` (`95.75%`). Under heavy-tailed stochastic boss crits, post-link full-model residual variance gating (`std > 0.05`) automatically activates Boundary-Value upper-tail downside dispersion strictly on `c5_rng_unprot`, lifting 4-boss win rate **`91.25% → 95.50%`** (`+18.3pp` on `unprot_burst` with `0.0%` collateral drift) and halving fatal crit deaths on 200 focused crit fights (`74.0% → 87.5%`, **`+13.5pp`**).

![Stage 10 Open-Top PDE + Frozen-Core SwiGLU Beta-Gauge Cartridge JEPA World Models](figures/fig8_stage10_pde_cartridge_jepa.png)
*Figure 8: Stage 10 Cartridge JEPA World Models across Door 1 (2D Tactical Tile Grid + online M4 self-repair) and Door 2 (real `274bot` 400-fight arena with zero RL weights + heavy-tailed stochastic RNG Boundary-Value 2-branch planning).*

---

## 8. Discussion, Honest Limitations & Future Work

To keep claims strictly calibrated to measured evidence:

1. **The `K = 4` Greedy Recall Nuance:** On `K4_mixed`, `vacant_slot_linked` still achieves the lowest NLL (`0.239` vs. `0.293 / 0.336`), `0.0%` sibling bleed (vs. blind `25.0%`), and `107×` less Voice KL (`0.0032` vs. `0.342`), yet `lora_full_sqrt/ties` briefly edge ahead on greedy API recall (`65.0%/62.3%` vs. `43.0%`) before dropping below `vacant_slot_linked` at `K = 8` (`45.5%/35.2%` vs. `52.0%`) and losing `100%` of executable Python (`0/8`).
2. **SFT Ceiling on Real-VM Tier 3–4 Execution (`Stage 7 Qwen4`):** While `128×4` wide allocation on 35B Qwen4 beat matched Shared-Expert LoRA on real `mlua` T2 compilation (`16/32` vs. `13/32`) and API recall (`67.0%`) with `18×–140×` cleaner Voice KL, pure 128-script SFT still sits at `T3 = 2–3/32` and `T4 = 0/32` across *all* arms (including LoRA). Verifier-in-the-loop RL/GRPO or rejection sampling *inside those exact frozen-core `128×4` vacant slots* is the direct next step to push L2 execution toward `80%+`.
3. **Out-of-Core Backward Cache Spill (`Stage 9B 550B`):** For 6-token prompts, 40-layer 550B reverse pullback stays 100% in RAM (`19.8s`); for 20-token prompts touching `~60–70` experts/layer, layers `L20 → L0` spill past a `64 GB` RAM cache onto local NVMe (`1,180s` total, though late layers `L30..39` still run in `19.5s` with `0 GB` SMB reads).
4. **Structured vs. Pixel Observations (`Stage 10 JEPA`):** Exact non-collapse and `0.0` distractor invariance in Stage 10 rely on structured or causally screenable physical channels (tile grids, `ObsV3` telemetry); discovering an equivalent open-top analytical PDE basis automatically from raw unconstrained RGB pixels remains open future work.
5. **Practical Architecture Split:** Giant lookup tables belong in external RAG/MCP tools; broad stylistic shifts suit late-layer non-DeltaNet LoRA; continuous symmetric spatial physics belongs in zero-spatial-param analytical PDE backbones; and cohesive APIs, behavioral reflexes, discrete rule exceptions, and online world-model mechanics belong in **disjoint `SwiGLU` $\beta$-Gauge vacant-slot cartridges** (linked via `ld.nn` / `1/√K` / coherent `1/K` depending on subspace overlap).

---

## 9. Conclusion & Reproducibility

Across five orders of model scale (`1.85k` analytical PDE → `701k` RLG3 → `7B` OLMoE → `35B` Qwen4 → **`~550B` DeepSeek-V4.1-Flash**), treating neural adaptation and world modeling as **Localize → Carve → Compile → Link (`ld.nn`)** replaces destructive global gradient fine-tuning with a deterministic, hardware-compatible weight-space toolchain. Every experiment, JSON log, figure, and invariant in this report is reproducible from a single repository (`uv sync && uv run pytest -v` verifies all **`44/44`** unit tests across Stages 1A–10B).

---

## References

- Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. CVPR 2023.
- Bardes, A., Ponce, J., & LeCun, Y. (2022). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. ICLR 2022.
- `basalt` Issue #3690 (2026). *1,273,614 exact-zero `w2` dead neurons in Mistral 5 Nano 95B*. `github.com/jesdga95/basalt/issues/3690`.
- `cirnosad` (2026). *Zero-Spatial-Parameter Analytical $D_4$/$S^2$ PDEs, Unburying Readouts, and Boundary-Value Episodes*. Open empirical research notes.
- Cooper, C. H. (2026). *Substrate: Observable Expert Routing, Layer-Major Prefill, and Adaptive Memory Placement for 284B MoE Inference*. `github.com/HarleyCoops/Substrate`.
- Frantar, E., & Alistarh, D. (2023). *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot*. ICML 2023.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). *Editing Models with Task Arithmetic*. ICLR 2023.
- LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence*. OpenReview Preprint.
- Muennighoff, N., Soldaini, L., Groeneveld, D., Lo, K., Morrison, J., Min, S., Shi, W., Walsh, P., Tafjord, O., Lambert, N., Gu, Y., Arora, S., Bhagia, A., Schwenk, D., Wadden, D., Wettig, A., Hui, B., Dettmers, T., Kiela, D., Farhadi, A., Smith, N. A., Koh, P. W., Singh, A., & Hajishirzi, H. (2025). *OLMoE: Open Mixture-of-Experts Language Models*. ICLR 2025.
- Rouhani, B. D., Zhao, R., More, A., Hall, M., Khodamoradi, A., Deng, S., Choudhary, D., Cornea, M., Dellinger, E., Denolf, K., Dusan, S., Elango, V., Golub, M., Heinecke, A., James-Roxby, P., Jani, D., Kolhe, G., Langhammer, M., Li, A., Melnick, L., Mesmakhosroshahi, M., Rodriguez, A., Schulte, M., Shafipour, R., Shao, L., Siu, M., Dubey, P., Micikevicius, P., Naumov, M., Verilee, C., Wittig, R., Burger, D., & Chung, E. (2023). *Microscaling Data Formats for Deep Learning*. arXiv:2310.10537.
- Shazeer, N. (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202.
- `shonuudle` / `ParkingSoman` (2026). *Consumer-Pullback Cholesky Core Carving (`Cale_Experimentation`)*. Open research notes.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models*. NeurIPS 2023.
