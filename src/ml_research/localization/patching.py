"""Exact query-counted causal patching oracle and held-out ablation evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ml_research.models.capped_relu2 import CappedReLU2MLP
from ml_research.worlds.multi_rule import MultiRuleWorld


@dataclass
class QueryCounter:
    n_fwd: int = 0
    n_bwd: int = 0

    @property
    def equiv_fwd(self) -> int:
        """Standardized compute cost: 1 backward pass ~= 2 forward passes."""
        return self.n_fwd + 2 * self.n_bwd

    def reset(self) -> None:
        self.n_fwd = 0
        self.n_bwd = 0


@dataclass(frozen=True)
class CircuitEval:
    recovery: float
    flip_acc: float
    disjoint_patch_drift: float
    target_val_drop: float
    disjoint_val_drift: float
    all_other_val_drift: float


class CausalOracle:
    """Evaluates candidate neuron-mask or subspace circuits with strict query counting."""

    def __init__(
        self,
        model: CappedReLU2MLP,
        world: MultiRuleWorld,
        rule_idx: int,
        x_clean: torch.Tensor,
        x_corrupt: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
    ):
        self.model = model
        self.world = world
        self.rule_idx = rule_idx
        self.x_clean = x_clean
        self.x_corrupt = x_corrupt
        self.x_val = x_val
        self.y_val = y_val
        self.device = x_clean.device
        self.disjoint_indices = world.disjoint_rule_indices(rule_idx)
        self.other_indices = [i for i in range(world.num_rules) if i != rule_idx]
        self.counter = QueryCounter()

        # Precompute reference clean/corrupt caches and fresh validation baselines.
        with torch.no_grad():
            self.clean_logits, clean_cache = model.forward_with_cache(x_clean)
            self.corrupt_logits, corrupt_cache = model.forward_with_cache(x_corrupt)
            self.clean_ffn = clean_cache["ffn"]
            self.corrupt_ffn = corrupt_cache["ffn"]

            self.clean_target = float(self.clean_logits[:, rule_idx].mean().item())
            self.corrupt_target = float(self.corrupt_logits[:, rule_idx].mean().item())
            self.full_delta = self.clean_target - self.corrupt_target
            if abs(self.full_delta) < 1e-4:
                raise ValueError(
                    f"Rule {rule_idx} has near-zero clean/corrupt delta ({self.full_delta:.6f})"
                )

            self.val_logits, val_cache = model.forward_with_cache(x_val)
            self.val_mean_ffn = [a.mean(dim=0, keepdim=True) for a in val_cache["ffn"]]
            self.val_target_acc = float(
                ((self.val_logits[:, rule_idx] > 0.0) == (y_val[:, rule_idx] > 0.5))
                .to(torch.float32)
                .mean()
                .item()
            )

    @property
    def total_neurons(self) -> int:
        return self.model.total_ffn_neurons

    def mask_to_bases(self, flat_keep_mask: torch.Tensor) -> list[torch.Tensor]:
        """Convert a boolean neuron mask [N] into equivalent axis-aligned orthonormal bases."""
        d_ff = self.model.cfg.d_ff
        bases: list[torch.Tensor] = []
        for layer_idx in range(self.model.cfg.n_layers):
            layer_mask = flat_keep_mask[layer_idx * d_ff : (layer_idx + 1) * d_ff]
            idx = torch.nonzero(layer_mask, as_tuple=False).squeeze(-1)
            basis = torch.zeros(
                (d_ff, idx.numel()), device=self.device, dtype=self.clean_logits.dtype
            )
            if idx.numel() > 0:
                basis[idx, torch.arange(idx.numel(), device=self.device)] = 1.0
            bases.append(basis)
        return bases

    @torch.no_grad()
    def eval_mask_recovery(self, flat_keep_mask: torch.Tensor) -> float:
        """Counted forward pass: return fractional logit recovery for flat_keep_mask."""
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_ffn(
            self.x_clean, self.corrupt_ffn, flat_keep_mask
        )
        cur = float(logits[:, self.rule_idx].mean().item())
        return (cur - self.corrupt_target) / self.full_delta

    @torch.no_grad()
    def eval_subspace_recovery(self, bases_per_layer: list[torch.Tensor]) -> float:
        """Counted forward pass: return fractional logit recovery for subspace bases."""
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_subspace(
            self.x_clean, self.corrupt_ffn, bases_per_layer
        )
        cur = float(logits[:, self.rule_idx].mean().item())
        return (cur - self.corrupt_target) / self.full_delta

    def ffn_gradients(self, use_clean: bool) -> list[torch.Tensor]:
        """Counted forward+backward pass: d(mean target logit) / d(ffn_act) per layer."""
        self.counter.n_fwd += 1
        self.counter.n_bwd += 1
        x = self.x_clean if use_clean else self.x_corrupt
        logits, cache = self.model.forward_with_cache(x, retain_grad=True)
        objective = logits[:, self.rule_idx].mean()
        grads = torch.autograd.grad(objective, cache["ffn"], retain_graph=False)
        return [g.detach() for g in grads]

    @torch.no_grad()
    def evaluate_final(
        self,
        *,
        flat_keep_mask: torch.Tensor | None = None,
        bases_per_layer: list[torch.Tensor] | None = None,
    ) -> CircuitEval:
        """Un-counted post-hoc evaluation of a discovered circuit on faithfulness & collateral drift."""
        if bases_per_layer is None:
            assert flat_keep_mask is not None
            bases_per_layer = self.mask_to_bases(flat_keep_mask)

        if flat_keep_mask is not None:
            patch_logits = self.model.forward_circuit_ffn(
                self.x_clean, self.corrupt_ffn, flat_keep_mask
            )
        else:
            patch_logits = self.model.forward_circuit_subspace(
                self.x_clean, self.corrupt_ffn, bases_per_layer
            )

        rec = (
            float(patch_logits[:, self.rule_idx].mean().item()) - self.corrupt_target
        ) / self.full_delta
        flip_acc = float(
            (patch_logits[:, self.rule_idx] > 0.0).to(torch.float32).mean().item()
        )
        if self.disjoint_indices:
            disjoint_patch_drift = float(
                (
                    patch_logits[:, self.disjoint_indices]
                    - self.corrupt_logits[:, self.disjoint_indices]
                )
                .abs()
                .mean()
                .item()
            )
        else:
            disjoint_patch_drift = 0.0

        # Fresh-data mean ablation of the discovered circuit/subspace.
        abl_logits = self.model.forward_ablate_subspace(
            self.x_val, self.val_mean_ffn, bases_per_layer
        )
        abl_target_acc = float(
            ((abl_logits[:, self.rule_idx] > 0.0) == (self.y_val[:, self.rule_idx] > 0.5))
            .to(torch.float32)
            .mean()
            .item()
        )
        target_val_drop = self.val_target_acc - abl_target_acc

        if self.disjoint_indices:
            disjoint_val_drift = float(
                (
                    abl_logits[:, self.disjoint_indices]
                    - self.val_logits[:, self.disjoint_indices]
                )
                .abs()
                .mean()
                .item()
            )
        else:
            disjoint_val_drift = 0.0

        all_other_val_drift = float(
            (
                abl_logits[:, self.other_indices]
                - self.val_logits[:, self.other_indices]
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
