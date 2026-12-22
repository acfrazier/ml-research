"""Temporal causal activation localization for RLG3StyleGRU (Experiment 2A).

Tests whether our fast Stage-1 localization searchers (2-pt symmetric EAP + backward refine
and gradient-ranked SVD subspace search) hold up under multi-tick BPTT recurrence and
Post-LayerNorm + Tanh dynamics.
"""

from __future__ import annotations

import torch

from ml_research.localization.patching import CircuitEval, QueryCounter
from ml_research.localization.searchers import SearchResult
from ml_research.models.gru_policy import RLG3StyleGRU
from ml_research.worlds.temporal_world import TemporalCombatWorld


class GruCausalOracle:
    """Query-counted temporal causal patching oracle over GRU hidden units [0..H-1]."""

    def __init__(
        self,
        model: RLG3StyleGRU,
        world: TemporalCombatWorld,
        rule_idx: int,
        x_clean: torch.Tensor,
        x_corrupt: torch.Tensor,
        eval_tick: int,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
    ):
        self.model = model
        self.world = world
        self.rule_idx = rule_idx
        self.x_clean = x_clean
        self.x_corrupt = x_corrupt
        self.eval_tick = eval_tick
        self.x_val = x_val
        self.y_val = y_val
        self.device = x_clean.device
        self.disjoint_indices = world.disjoint_rule_indices(rule_idx)
        self.other_indices = [i for i in range(world.num_heads) if i != rule_idx]
        self.counter = QueryCounter()

        with torch.no_grad():
            self.clean_logits, clean_cache = model.forward_with_cache(x_clean)
            self.corrupt_logits, corrupt_cache = model.forward_with_cache(x_corrupt)
            self.clean_gru_h = clean_cache["gru_h"]  # [B, T, H]
            self.corrupt_gru_h = corrupt_cache["gru_h"]

            self.clean_target = float(
                self.clean_logits[:, eval_tick, rule_idx].mean().item()
            )
            self.corrupt_target = float(
                self.corrupt_logits[:, eval_tick, rule_idx].mean().item()
            )
            self.full_delta = self.clean_target - self.corrupt_target
            if abs(self.full_delta) < 1e-4:
                raise ValueError(
                    f"Temporal rule {rule_idx} has near-zero delta ({self.full_delta:.6f})"
                )

            self.val_logits, val_cache = model.forward_with_cache(x_val)
            self.val_mean_gru = val_cache["gru_h"].mean(dim=(0, 1), keepdim=False).unsqueeze(0)
            self.val_target_acc = float(
                (
                    (self.val_logits[:, :, rule_idx] > 0.0)
                    == (y_val[:, :, rule_idx] > 0.5)
                )
                .to(torch.float32)
                .mean()
                .item()
            )

    @property
    def total_neurons(self) -> int:
        return self.model.hidden_dim

    def mask_to_basis(self, keep_mask: torch.Tensor) -> torch.Tensor:
        h = self.model.hidden_dim
        idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        basis = torch.zeros(
            (h, idx.numel()), device=self.device, dtype=self.clean_logits.dtype
        )
        if idx.numel() > 0:
            basis[idx, torch.arange(idx.numel(), device=self.device)] = 1.0
        return basis

    @torch.no_grad()
    def eval_mask_recovery(self, keep_mask: torch.Tensor) -> float:
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_gru(
            self.x_clean, self.corrupt_gru_h, keep_mask
        )
        cur = float(logits[:, self.eval_tick, self.rule_idx].mean().item())
        return (cur - self.corrupt_target) / self.full_delta

    @torch.no_grad()
    def eval_subspace_recovery(self, basis: torch.Tensor) -> float:
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_gru_subspace(
            self.x_clean, self.corrupt_gru_h, basis
        )
        cur = float(logits[:, self.eval_tick, self.rule_idx].mean().item())
        return (cur - self.corrupt_target) / self.full_delta

    def gru_gradients(self, use_clean: bool) -> torch.Tensor:
        """Counted BPTT pass: d(mean target logit at eval_tick) / d(gru_h) of shape [B, T, H]."""
        self.counter.n_fwd += 1
        self.counter.n_bwd += 1
        x = self.x_clean if use_clean else self.x_corrupt
        bsz, seq_len, _ = x.shape
        enc = torch.tanh(self.model.enc_ln(self.model.enc_fc(x)))
        h = torch.zeros((bsz, self.model.hidden_dim), device=x.device, dtype=x.dtype)
        h_states: list[torch.Tensor] = []
        for t in range(seq_len):
            h = self.model.gru(enc[:, t], h)
            h_states.append(h)
        h_eval = h_states[self.eval_tick]
        actor_eval = torch.tanh(self.model.actor_ln(self.model.actor_fc(h_eval)))
        obj = self.model.head(actor_eval)[:, self.rule_idx].mean()
        grads = torch.autograd.grad(obj, h_states[: self.eval_tick + 1], retain_graph=False)
        full_g = torch.zeros((bsz, seq_len, self.model.hidden_dim), device=x.device, dtype=x.dtype)
        for t, g in enumerate(grads):
            full_g[:, t] = g.detach()
        return full_g

    @torch.no_grad()
    def evaluate_final(
        self,
        *,
        keep_mask: torch.Tensor | None = None,
        basis: torch.Tensor | None = None,
    ) -> CircuitEval:
        if basis is None:
            assert keep_mask is not None
            basis = self.mask_to_basis(keep_mask)

        if keep_mask is not None:
            patch_logits = self.model.forward_circuit_gru(
                self.x_clean, self.corrupt_gru_h, keep_mask
            )
        else:
            patch_logits = self.model.forward_circuit_gru_subspace(
                self.x_clean, self.corrupt_gru_h, basis
            )

        rec = (
            float(patch_logits[:, self.eval_tick, self.rule_idx].mean().item())
            - self.corrupt_target
        ) / self.full_delta
        flip_acc = float(
            (patch_logits[:, self.eval_tick, self.rule_idx] > 0.0)
            .to(torch.float32)
            .mean()
            .item()
        )
        if self.disjoint_indices:
            disjoint_patch_drift = float(
                (
                    patch_logits[:, self.eval_tick, self.disjoint_indices]
                    - self.corrupt_logits[:, self.eval_tick, self.disjoint_indices]
                )
                .abs()
                .mean()
                .item()
            )
        else:
            disjoint_patch_drift = 0.0

        abl_logits = self.model.forward_ablate_gru_subspace(
            self.x_val, self.val_mean_gru, basis
        )
        abl_target_acc = float(
            (
                (abl_logits[:, :, self.rule_idx] > 0.0)
                == (self.y_val[:, :, self.rule_idx] > 0.5)
            )
            .to(torch.float32)
            .mean()
            .item()
        )
        target_val_drop = self.val_target_acc - abl_target_acc
        disjoint_val_drift = (
            float(
                (
                    abl_logits[:, :, self.disjoint_indices]
                    - self.val_logits[:, :, self.disjoint_indices]
                )
                .abs()
                .mean()
                .item()
            )
            if self.disjoint_indices
            else 0.0
        )
        all_other_val_drift = float(
            (
                abl_logits[:, :, self.other_indices]
                - self.val_logits[:, :, self.other_indices]
            )
            .abs()
            .mean()
            .item()
        )
        return CircuitEval(
            recovery=rec,
            flip_acc=flip_acc,
            disjoint_patch_drift=disjoint_patch_drift,
            target_val_drop=target_val_drop,
            disjoint_val_drift=disjoint_val_drift,
            all_other_val_drift=all_other_val_drift,
        )


def _gallop_prefix_gru(
    oracle: GruCausalOracle, ranked: list[int], target_recovery: float
) -> tuple[torch.Tensor, list[int]]:
    n = oracle.total_neurons
    lo, hi = 1, len(ranked)
    best_k = hi
    step = 1
    while step < hi:
        m = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        m[ranked[:step]] = True
        if oracle.eval_mask_recovery(m) >= target_recovery:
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
        m = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        m[ranked[:mid]] = True
        if oracle.eval_mask_recovery(m) >= target_recovery:
            best_k = mid
            hi = mid - 1
        else:
            lo = mid + 1

    final_mask = torch.zeros(n, dtype=torch.bool, device=oracle.device)
    selected = ranked[:best_k]
    final_mask[selected] = True
    return final_mask, selected


def _gru_eap_scores(oracle: GruCausalOracle, symmetric: bool) -> torch.Tensor:
    g_corr = oracle.gru_gradients(use_clean=False)
    if symmetric:
        g_clean = oracle.gru_gradients(use_clean=True)
        g = 0.5 * (g_clean + g_corr)
    else:
        g = g_corr
    # Sum causal attribution across BOTH batch and all time steps t <= eval_tick!
    delta = oracle.clean_gru_h - oracle.corrupt_gru_h
    return (delta * g).sum(dim=(0, 1)).detach().cpu()


def gru_brute_force_search(
    oracle: GruCausalOracle, target_recovery: float = 0.90
) -> SearchResult:
    oracle.counter.reset()
    n = oracle.total_neurons
    drops = torch.zeros(n, dtype=torch.float32)
    all_ones = torch.ones(n, dtype=torch.bool, device=oracle.device)
    for i in range(n):
        m = all_ones.clone()
        m[i] = False
        drops[i] = 1.0 - oracle.eval_mask_recovery(m)
    ranked = sorted(range(n), key=lambda i: (float(drops[i]), abs(float(drops[i]))), reverse=True)
    mask, selected = _gallop_prefix_gru(oracle, ranked, target_recovery)
    metrics = oracle.evaluate_final(keep_mask=mask)
    return SearchResult(
        method="brute_force",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.base_rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
    )


def gru_eap_search(
    oracle: GruCausalOracle, target_recovery: float = 0.90, symmetric: bool = True
) -> SearchResult:
    oracle.counter.reset()
    n = oracle.total_neurons
    scores = _gru_eap_scores(oracle, symmetric=symmetric)
    ranked = sorted(range(n), key=lambda i: (float(scores[i]), abs(float(scores[i]))), reverse=True)
    mask, selected = _gallop_prefix_gru(oracle, ranked, target_recovery)
    metrics = oracle.evaluate_final(keep_mask=mask)
    return SearchResult(
        method="grad_eap_sym" if symmetric else "grad_eap_1pt",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.base_rules[oracle.rule_idx].name,
        circuit_dim=len(selected),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(selected),
    )


def gru_hybrid_eap_refine_search(
    oracle: GruCausalOracle, target_recovery: float = 0.90
) -> SearchResult:
    oracle.counter.reset()
    n = oracle.total_neurons
    scores = _gru_eap_scores(oracle, symmetric=True)
    ranked = sorted(range(n), key=lambda i: (float(scores[i]), abs(float(scores[i]))), reverse=True)
    mask, selected = _gallop_prefix_gru(oracle, ranked, target_recovery)
    if len(selected) > 1:
        for idx in reversed(selected):
            trial = mask.clone()
            trial[idx] = False
            if oracle.eval_mask_recovery(trial) >= target_recovery:
                mask = trial
    final_sel = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
    metrics = oracle.evaluate_final(keep_mask=mask)
    return SearchResult(
        method="hybrid_eap_refine",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.base_rules[oracle.rule_idx].name,
        circuit_dim=len(final_sel),
        total_neurons=n,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
        selected_indices=tuple(final_sel),
    )


def gru_subspace_search(
    oracle: GruCausalOracle, target_recovery: float = 0.90
) -> SearchResult:
    """Gradient-ranked SVD subspace search across ALL ticks (B*T, H) of GRU hidden state."""
    oracle.counter.reset()
    g_corr = oracle.gru_gradients(use_clean=False)
    g_clean = oracle.gru_gradients(use_clean=True)
    g = 0.5 * (g_clean + g_corr)

    t_end = oracle.eval_tick + 1
    delta = (oracle.clean_gru_h[:, :t_end] - oracle.corrupt_gru_h[:, :t_end]).reshape(
        -1, oracle.total_neurons
    )
    g_flat = g[:, :t_end].reshape(-1, oracle.total_neurons)

    _, svals, vh = torch.linalg.svd(delta, full_matrices=False)
    valid = int((svals > 1e-6).sum().item())
    vh = vh[:valid]
    v_cols = vh.transpose(0, 1)  # [H, valid]
    attrs = ((delta @ v_cols) * (g_flat @ v_cols)).sum(dim=0).detach().cpu()
    order = sorted(
        range(valid), key=lambda k: (float(attrs[k]), abs(float(attrs[k]))), reverse=True
    )

    lo, hi = 1, max(1, valid)
    best_r = hi
    step = 1
    while step < hi:
        if oracle.eval_subspace_recovery(v_cols[:, order[:step]]) >= target_recovery:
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
        if oracle.eval_subspace_recovery(v_cols[:, order[:mid]]) >= target_recovery:
            best_r = mid
            hi = mid - 1
        else:
            lo = mid + 1

    final_basis = v_cols[:, order[:best_r]].contiguous()
    metrics = oracle.evaluate_final(basis=final_basis)
    return SearchResult(
        method="subspace_grad_svd",
        rule_idx=oracle.rule_idx,
        rule_name=oracle.world.base_rules[oracle.rule_idx].name,
        circuit_dim=best_r,
        total_neurons=oracle.total_neurons,
        n_fwd=oracle.counter.n_fwd,
        n_bwd=oracle.counter.n_bwd,
        equiv_fwd=oracle.counter.equiv_fwd,
        metrics=metrics,
    )
