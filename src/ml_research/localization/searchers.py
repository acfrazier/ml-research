"""Causal activation localization search algorithms for Experiment 1A.

Algorithms compared under strict query accounting:
  1. brute_force_search         - O(N) single-neuron ablation sweep + prefix binary search.
  2. gradient_eap_search        - O(1) 1-point or 2-point symmetric activation*gradient ranking + binary search.
  3. hierarchical_group_search  - Zero-gradient adaptive binary group testing with exact complement tracking.
  4. hybrid_grad_group_search   - Gradient-prior reordering + back-first adaptive group testing.
  5. subspace_directional_search - Basis-free SVD/gradient-ranked subspace search (for superposition).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from ml_research.localization.patching import CausalOracle, CircuitEval


@dataclass(frozen=True)
class SearchResult:
    method: str
    rule_idx: int
    rule_name: str
    circuit_dim: int  # number of neurons (mask methods) or total subspace rank (subspace methods)
    total_neurons: int
    n_fwd: int
    n_bwd: int
    equiv_fwd: int
    metrics: CircuitEval
    selected_indices: tuple[int, ...] = ()
    per_layer_dims: tuple[int, ...] = ()


def _binary_search_prefix(
    oracle: CausalOracle,
    ranked_indices: list[int],
    target_recovery: float,
) -> tuple[torch.Tensor, list[int]]:
    """Find smallest prefix k of ranked_indices with recovery >= target_recovery."""
    n = oracle.total_neurons
    lo, hi = 1, len(ranked_indices)
    best_k = hi

    # Exponential galloping probe first: when k << N (e.g. k=8 out of 512),
    # galloping finds an upper bound in ~2*log2(k) instead of log2(N) queries!
    step = 1
    while step < hi:
        mask = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        mask[ranked_indices[:step]] = True
        if oracle.eval_mask_recovery(mask) >= target_recovery:
            hi = step
            best_k = step
            break
        lo = step + 1
        step *= 2

    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == best_k:
            hi = mid - 1
            continue
        mask = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        mask[ranked_indices[:mid]] = True
        if oracle.eval_mask_recovery(mask) >= target_recovery:
            best_k = mid
            hi = mid - 1
        else:
            lo = mid + 1

    final_mask = torch.zeros(n, dtype=torch.bool, device=oracle.device)
    selected = ranked_indices[:best_k]
    final_mask[selected] = True
    return final_mask, selected


def _layer_counts_from_mask(oracle: CausalOracle, mask: torch.Tensor) -> tuple[int, ...]:
    d_ff = oracle.model.cfg.d_ff
    return tuple(
        int(mask[l * d_ff : (l + 1) * d_ff].sum().item())
        for l in range(oracle.model.cfg.n_layers)
    )


def brute_force_search(
    oracle: CausalOracle, target_recovery: float = 0.90
) -> SearchResult:
    """Exact single-neuron ablation sweep over all N neurons, then galloping prefix search."""
    oracle.counter.reset()
    n = oracle.total_neurons
    drops = torch.zeros(n, dtype=torch.float32)

    all_ones = torch.ones(n, dtype=torch.bool, device=oracle.device)
    for i in range(n):
        mask = all_ones.clone()
        mask[i] = False
        drops[i] = 1.0 - oracle.eval_mask_recovery(mask)

    # Sort descending by positive necessity drop (tie-break by magnitude).
    ranked = sorted(range(n), key=lambda i: (float(drops[i]), abs(float(drops[i]))), reverse=True)
    final_mask, selected = _binary_search_prefix(oracle, ranked, target_recovery)

    metrics = oracle.evaluate_final(flat_keep_mask=final_mask)
    return SearchResult(
        method="brute_force",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
        per_layer_dims=_layer_counts_from_mask(oracle, final_mask),
    )


def _compute_eap_scores(oracle: CausalOracle, symmetric: bool) -> torch.Tensor:
    """Compute per-neuron activation*gradient attribution scores across all layers."""
    # Note: clean/corrupt activations already exist in oracle; gradients cost 1 (or 2) fwd+bwd.
    grads_corrupt = oracle.ffn_gradients(use_clean=False)
    if symmetric:
        grads_clean = oracle.ffn_gradients(use_clean=True)
        grads = [0.5 * (gc + gr) for gc, gr in zip(grads_clean, grads_corrupt)]
    else:
        grads = grads_corrupt

    scores: list[torch.Tensor] = []
    for a_c, a_r, g in zip(oracle.clean_ffn, oracle.corrupt_ffn, grads):
        # Attribution of replacing corrupt with clean: sum over batch matches d(mean logit)
        # because g is gradient of mean(logit), so sum_batch((a_c - a_r) * g) ~ Delta logit!
        attr = ((a_c - a_r) * g).sum(dim=0)
        scores.append(attr.detach().cpu())
    return torch.cat(scores, dim=0)


def gradient_eap_search(
    oracle: CausalOracle,
    target_recovery: float = 0.90,
    symmetric: bool = True,
) -> SearchResult:
    """First-order Edge/Activation Attribution Patching (1-pt or 2-pt symmetric) + prefix verification."""
    oracle.counter.reset()
    n = oracle.total_neurons
    scores = _compute_eap_scores(oracle, symmetric=symmetric)

    # Positive attribution contributes toward clean logit; fall back to |score| if needed.
    ranked = sorted(
        range(n),
        key=lambda i: (float(scores[i]), abs(float(scores[i]))),
        reverse=True,
    )
    final_mask, selected = _binary_search_prefix(oracle, ranked, target_recovery)
    metrics = oracle.evaluate_final(flat_keep_mask=final_mask)

    return SearchResult(
        method="grad_eap_sym" if symmetric else "grad_eap_1pt",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
        per_layer_dims=_layer_counts_from_mask(oracle, final_mask),
    )


def _group_prune_order(
    oracle: CausalOracle,
    ordered_indices: list[int],
    target_recovery: float,
    coarse_drop_eps: float = 0.005,
    max_overshoot: float = 1.35,
    back_first: bool = False,
) -> tuple[torch.Tensor, list[int]]:
    """Adaptive hierarchical binary group testing with exact complement tracking.

    Phase 1 (Coarse Group Pruning):
      Test dropping whole blocks from the live keep_mask. If dropping block B loses
      <= size-scaled tolerance (and keeps recovery in [min_safe, max_overshoot]),
      permanently prune all of B in ONE forward pass! Otherwise split B in half.
      Because keep_mask is updated in-place on commit, redundant OR-backups are handled
      automatically without ever dropping below target_recovery.

    Phase 2 (Fine Singleton Tightening):
      Among the small surviving singleton set S, test dropping singletons in increasing
      measured-importance order while keeping recovery >= target_recovery.
    """
    n = oracle.total_neurons
    keep_mask = torch.ones(n, dtype=torch.bool, device=oracle.device)
    cur_rec = 1.0

    queue: deque[list[int]] = deque()
    mid0 = len(ordered_indices) // 2
    left0, right0 = ordered_indices[:mid0], ordered_indices[mid0:]
    if left0:
        queue.append(left0)
    if right0:
        queue.append(right0)

    survivors: list[tuple[int, float]] = []

    while queue:
        block = queue.pop() if back_first else queue.popleft()
        if not block:
            continue

        trial_mask = keep_mask.clone()
        trial_mask[block] = False
        trial_rec = oracle.eval_mask_recovery(trial_mask)
        drop = cur_rec - trial_rec

        # Bulk-prune block if its removal barely hurts recovery and stays safe.
        # Scale tolerance gently for large multi-neuron blocks so tiny O(1e-4) background
        # contributions across 256 irrelevant neurons don't force unnecessary splitting.
        block_tol = (
            coarse_drop_eps + 0.03 * (len(block) / n)
            if len(block) > 1
            else coarse_drop_eps
        )
        min_safe = max(
            target_recovery, target_recovery + (0.015 if len(block) > 1 else 0.0)
        )
        if (
            trial_rec >= min_safe
            and trial_rec <= max_overshoot
            and drop <= block_tol
        ):
            keep_mask = trial_mask
            cur_rec = trial_rec
            continue

        if len(block) == 1:
            survivors.append((block[0], drop))
        else:
            mid = len(block) // 2
            left, right = block[:mid], block[mid:]
            queue.append(left)
            queue.append(right)

    # Phase 2: Tightening pass over surviving singletons (smallest drop first) down to target_recovery.
    if cur_rec > target_recovery and len(survivors) > 1:
        survivors.sort(key=lambda item: item[1])
        for idx, _ in survivors:
            if cur_rec <= target_recovery + 1e-4:
                break
            trial_mask = keep_mask.clone()
            trial_mask[idx] = False
            trial_rec = oracle.eval_mask_recovery(trial_mask)
            if trial_rec >= target_recovery and trial_rec <= max_overshoot:
                keep_mask = trial_mask
                cur_rec = trial_rec

    selected = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).tolist()
    return keep_mask, selected


def hierarchical_group_search(
    oracle: CausalOracle,
    target_recovery: float = 0.90,
    coarse_drop_eps: float = 0.004,
) -> SearchResult:
    """Zero-gradient hierarchical binary group-testing causal search."""
    oracle.counter.reset()
    n = oracle.total_neurons
    natural_order = list(range(n))
    final_mask, selected = _group_prune_order(
        oracle,
        natural_order,
        target_recovery=target_recovery,
        coarse_drop_eps=coarse_drop_eps,
        back_first=False,
    )
    metrics = oracle.evaluate_final(flat_keep_mask=final_mask)
    return SearchResult(
        method="group_testing",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
        per_layer_dims=_layer_counts_from_mask(oracle, final_mask),
    )


def hybrid_grad_group_search(
    oracle: CausalOracle,
    target_recovery: float = 0.90,
    coarse_drop_eps: float = 0.005,
) -> SearchResult:
    """Symmetric EAP |attribution| ordering + back-first adaptive group testing.

    Ordering by |score| puts genuinely dead/irrelevant neurons at the tail (rather than
    strong inhibitory neurons!), so bulk tail-pruning wipes out inactive subtrees in
    O(log(N/k)) exact forward passes while still catching nonlinear stragglers.
    """
    oracle.counter.reset()
    n = oracle.total_neurons
    scores = _compute_eap_scores(oracle, symmetric=True)
    ranked = sorted(range(n), key=lambda i: abs(float(scores[i])), reverse=True)
    final_mask, selected = _group_prune_order(
        oracle,
        ranked,
        target_recovery=target_recovery,
        coarse_drop_eps=coarse_drop_eps,
        back_first=True,
    )
    metrics = oracle.evaluate_final(flat_keep_mask=final_mask)
    return SearchResult(
        method="hybrid_grad_group",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
        per_layer_dims=_layer_counts_from_mask(oracle, final_mask),
    )


def hybrid_eap_refine_search(
    oracle: CausalOracle,
    target_recovery: float = 0.90,
) -> SearchResult:
    """Fast bottom-up symmetric EAP prefix + exact causal backward pruning of false positives."""
    oracle.counter.reset()
    n = oracle.total_neurons
    scores = _compute_eap_scores(oracle, symmetric=True)
    ranked = sorted(
        range(n),
        key=lambda i: (float(scores[i]), abs(float(scores[i]))),
        reverse=True,
    )
    keep_mask, selected = _binary_search_prefix(oracle, ranked, target_recovery)

    # Prune false-positive neurons from the small candidate set (lowest score first).
    if len(selected) > 1:
        for idx in reversed(selected):
            trial_mask = keep_mask.clone()
            trial_mask[idx] = False
            if oracle.eval_mask_recovery(trial_mask) >= target_recovery:
                keep_mask = trial_mask

    final_selected = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).tolist()
    metrics = oracle.evaluate_final(flat_keep_mask=keep_mask)
    return SearchResult(
        method="hybrid_eap_refine",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=len(final_selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(final_selected),
        per_layer_dims=_layer_counts_from_mask(oracle, keep_mask),
    )


def subspace_directional_search(
    oracle: CausalOracle,
    target_recovery: float = 0.90,
) -> SearchResult:
    """Basis-free causal subspace search using gradient-ranked SVD of counterfactual deltas.

    In each layer l, takes the SVD of D_l = a_clean_l - a_corrupt_l (orthonormal directions V_l),
    scores each direction v_k by its symmetric gradient attribution:
        attr_k = sum_batch((D_l @ v_k) * (G_l @ v_k))
    globally ranks all (layer, direction) pairs across layers, and galloping-binary-searches
    the smallest rank r achieving >= target_recovery.
    """
    oracle.counter.reset()
    grads_corrupt = oracle.ffn_gradients(use_clean=False)
    grads_clean = oracle.ffn_gradients(use_clean=True)
    grads = [0.5 * (gc + gr) for gc, gr in zip(grads_clean, grads_corrupt)]

    n_layers = oracle.model.cfg.n_layers
    d_ff = oracle.model.cfg.d_ff
    dtype = oracle.clean_logits.dtype

    layer_vh: list[torch.Tensor] = []
    candidates: list[tuple[float, float, int, int]] = []  # (attr, abs_attr, layer, vec_idx)

    for layer_idx in range(n_layers):
        delta = oracle.clean_ffn[layer_idx] - oracle.corrupt_ffn[layer_idx]  # [B, d_ff]
        # Full right singular vectors Vh: [k, d_ff] where k = min(B, d_ff)
        _, svals, vh = torch.linalg.svd(delta, full_matrices=False)
        # Keep only numerically nonzero delta directions.
        valid = int((svals > 1e-6).sum().item())
        vh = vh[:valid]  # [valid, d_ff]
        layer_vh.append(vh)

        if valid > 0:
            v_cols = vh.transpose(0, 1)  # [d_ff, valid]
            proj_d = delta @ v_cols  # [B, valid]
            proj_g = grads[layer_idx] @ v_cols  # [B, valid]
            attrs = (proj_d * proj_g).sum(dim=0).detach().cpu()
            for k in range(valid):
                val = float(attrs[k].item())
                candidates.append((val, abs(val), layer_idx, k))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    total_dirs = len(candidates)

    def _build_bases(k_rank: int) -> list[torch.Tensor]:
        per_layer_idx: list[list[int]] = [[] for _ in range(n_layers)]
        for _, _, l_idx, v_idx in candidates[:k_rank]:
            per_layer_idx[l_idx].append(v_idx)
        bases: list[torch.Tensor] = []
        for l_idx in range(n_layers):
            idxs = per_layer_idx[l_idx]
            if idxs:
                # Transpose [r_l, d_ff] -> [d_ff, r_l] (already orthonormal rows of Vh)
                bases.append(layer_vh[l_idx][idxs].transpose(0, 1).contiguous())
            else:
                bases.append(torch.zeros((d_ff, 0), device=oracle.device, dtype=dtype))
        return bases

    # Galloping + binary search on total subspace rank.
    lo, hi = 1, max(1, total_dirs)
    best_r = hi
    step = 1
    while step < hi:
        if oracle.eval_subspace_recovery(_build_bases(step)) >= target_recovery:
            hi = step
            best_r = step
            break
        lo = step + 1
        step *= 2

    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == best_r:
            hi = mid - 1
            continue
        if oracle.eval_subspace_recovery(_build_bases(mid)) >= target_recovery:
            best_r = mid
            hi = mid - 1
        else:
            lo = mid + 1

    final_bases = _build_bases(best_r)
    metrics = oracle.evaluate_final(bases_per_layer=final_bases)
    return SearchResult(
        method="subspace_grad_svd",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.rules[oracle.rule_idx].name,
        circuit_dim=best_r,
        total_neurons=oracle.total_neurons,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        per_layer_dims=tuple(b.shape[1] for b in final_bases),
    )
