# ml-research

Empirical workbench testing a core hypothesis:

> **Fast causal activation localization** ("which activations/directions compute what, and which slots/subspaces are free?") turns weight-space programming into an automated **circuit-space search loop** that can improve models faster and with less collateral drift than blind global gradient fine-tuning.

## Roadmap

1. **Stage 1 — Synthetic Lab Rat (Controlled Ground Truth)**
   - **Experiment 1A (`exp1a_localization`)**: Fast causal localization search across a spare/dead-slot regime (Regime A, Capped-ReLU² + RMSNorm matching Mistral 5's FFN activation) and a squeezed/superposed regime (Regime B).
   - **Experiment 1B (`exp1b_weight_edit`)**: 10-round sequential behavioral editing showdown — full Adam fine-tuning vs. LoRA vs. dead-slot compilation/search vs. nullspace-projected localized edits.
2. **Stage 2 — Real RL-Trained Specimen**: Graduate winning methods to an ugly PPO-trained recurrent policy.
3. **Stage 3 — Large MoE Scale**: Dead `w2` slots & subspace editing in large Capped-ReLU² MoE models (e.g. Mistral 5 Nano 95B).

## Quickstart

```bash
uv sync
uv run pytest
uv run python -m ml_research.experiments.exp1a_localization
```
