# Field Guide & Research Synthesis (Stages 1A → 4A)

> **Who this doc is for:** Humans (you, your homelab buddies, or anyone stumbling onto this repo) who want the whole picture in plain English without wading through 5,000 lines of PyTorch or a stack of dense academic jargon. Every number here comes straight from saved JSON runs in `results/` and is verified by `uv run pytest -v` (23/23 passing).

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

---

## 3. Practical Homelab Field Guide: RAG/Tools vs. LoRA vs. Dead-Slot Grafting

When you're trying to make a local model (like Qwen or Mistral on a home GPU) great at a gnarly specialty domain — like **reverse-engineering Windows 95 to run on a 68k Mac** or **playing 2005 RuneScape at macro L2 strategy level** — here is the honest, no-hype split of what actually belongs where:

| What You're Trying to Add | Best Tool Right Now | Why |
| :--- | :--- | :--- |
| **Giant reference facts / trivia** *(e.g. 1,000 Mac Toolbox A-line trap hex codes, Win95 VxD structs, PE header offsets, RuneScape item/quest tables)* | **Local RAG / MCP lookup tools + clean context** *(NOT weights!)* | Stuffing facts into weights wastes massive parameter capacity, hallucinates under pressure, and goes stale. Keep the model's Reasoning Core sharp and let it look up exact hex addresses cleanly. |
| **Broad style, syntax, or corpus fluency** *(e.g. reading/writing fluent 68k Motorola asm + Win32 C idioms across 10k+ clean examples)* | **Sparse / Expert-Targeted LoRA** *(on a few domain-routed experts, NOT blind global full-rank fine-tuning)* | LoRA *is* genuinely useful for broad stylistic/distributional shifts when you have thousands of clean examples — just watch out for global collateral damage to general reasoning and poor multi-LoRA merging! |
| **Stubborn behavioral reflexes & 1-yard-line blind spots** *(e.g. "always emit big-endian/little-endian byte-swap guards between 68k and x86", "never guess an A-trap — call `lookup_trap`", "pray missiles 2 ticks after sniper animation")* | **Dead-`w2` / Vacant-Slot Surgical Grafting** *(proven in Stages 1–4A; scaling to 40-layer frontier MoEs in Stage 4B!)* | Doesn't touch the frozen reasoning core (`0` core weights mutated), doesn't re-bloat carved MoEs, survives MXFP4 E8M0 blocks bit-for-bit, and composes cleanly (`Cartridge A + Cartridge B`) with `-0.44%` merge drop! |

---

## 4. Honest Limitations & What Still Needs Proving (Stage 4B: Real Metal!)

To stay rigorously honest about what is proven vs. what is still ahead:

1. **Scale gap on the compiler:** Our real-specimen closed-loop RSI (Door C) is proven on a real 701k-param PPO GRU (`274bot`), and our MoE Carving + E8M0-safe Grafting + Cartridge Merging (Stages 3–4A) are proven on controlled 2-layer Sparse MoEs up to `2.12M` params (`E = 64`). Scaling the **Graft Compiler itself** to a **40-layer autoregressive Transformer/DeltaNet MoE** (`Qwen3.5/4-35B-A3B`, `thinkingmachines/Inkling-2-Mini-Base`, or `Mistral 5 Nano 95B`) is **Stage 4B**.
2. **Router-dispersed skills:** If a new behavior is orthogonal to what the MoE router partitions on, covering `99%` of tokens requires touching more experts (lower exact-zero-collateral fraction). On domain-localized skills (like 68k assembly, Win95 kernel RE, or RuneScape macro planning), MoE routers naturally concentrate traffic onto a narrow subset of experts — making dead-`w2` grafting shine brightest.
3. **Looped MoEs (`Inkling-2-Mini-Base`):** A looped MoE reuses the same middle layers 3× per token — compiling a dead `w2` slot inside a looped expert means it fires across multiple passes, which is either a super-interesting compute amplifier or something we'll need pass-selective gating for. Fun Stage 4B question!

---

## 5. Map of the Codebase

- `src/ml_research/worlds/` — Controlled & real worlds: `multi_rule.py`, `patch_stream.py`, `temporal_world.py`, `obsv3_probe.py`, `pve_combat_sim.py`, `core_encyclopedia.py`.
- `src/ml_research/models/` — `capped_relu2.py`, `gru_policy.py`, `rlg3_loader.py` (bit-exact `RLG3` binary loader/exporter), `moe_lab_rat.py` (Sparse Top-K MoE + exact MXFP4 E2M1/E8M0).
- `src/ml_research/localization/` — `patching.py`, `searchers.py`, `gru_localization.py`, `input_probing.py` (active counterfactual boundary probing).
- `src/ml_research/editing/` — `editors.py`, `fast_slot.py` (`Q_null` bus), `gru_editors.py`, `rlg3_editors.py`, `moe_editors.py` (E8M0-safe dead-`w2` compiler), `core_carver.py` ($G_{\text{pull}}$ Cholesky carver + self-repair + cartridge merging).
- `src/ml_research/rsi/` — `autonomous_loop.py` (Door C black-box closed-loop RSI engine).
- `src/ml_research/experiments/` — Runnable scripts `exp1a` through `exp4a` (outputs written to gitignored `results/`).
- `tests/` — 23 fast unit tests covering every invariant across all stages (`uv run pytest -v`).
