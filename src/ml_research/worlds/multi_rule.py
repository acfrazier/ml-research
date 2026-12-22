"""Synthetic ground-truth multi-rule world with exact counterfactual pair generation.

Each rule depends on a known sparse subset of the 16 continuous inputs in [-1, 1],
spanning linear thresholds, differences, conjunctions (AND), nonlinear products,
scale-invariant ratios (mirroring hp/max_hp), radial norms, pure XOR, and nested OR-of-AND.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class RuleSpec:
    name: str
    category: str
    input_indices: tuple[int, ...]
    margin_fn: Callable[[torch.Tensor], torch.Tensor]

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return (self.margin_fn(x) > 0.0).to(torch.float32)


def _and_margin(*margins: torch.Tensor) -> torch.Tensor:
    return torch.stack(margins, dim=0).amin(dim=0)


def _or_margin(*margins: torch.Tensor) -> torch.Tensor:
    return torch.stack(margins, dim=0).amax(dim=0)


def build_default_rules() -> list[RuleSpec]:
    """Build 12 diverse rules over 16 continuous inputs in [-1, 1].

    Positive margin => label 1; negative margin => label 0.
    The margin magnitude reflects distance from the decision boundary so
    counterfactual pairs can be sampled cleanly away from ambiguous boundary ties.
    """
    return [
        # Linear / threshold / comparison rules
        RuleSpec(
            name="r0_threshold",
            category="linear",
            input_indices=(0,),
            margin_fn=lambda x: x[:, 0] - 0.15,
        ),
        RuleSpec(
            name="r1_diff",
            category="linear",
            input_indices=(1, 2),
            margin_fn=lambda x: (x[:, 1] - x[:, 2]) - 0.15,
        ),
        RuleSpec(
            name="r2_lin3",
            category="linear",
            input_indices=(3, 4, 5),
            margin_fn=lambda x: (x[:, 3] + 0.7 * x[:, 4] - 0.5 * x[:, 5]) - 0.15,
        ),
        # Conjunctions (AND gates — like prayer/eat safety circuits)
        RuleSpec(
            name="r3_and2",
            category="conjunction",
            input_indices=(6, 7),
            margin_fn=lambda x: _and_margin(x[:, 6] + 0.15, 0.15 - x[:, 7]),
        ),
        RuleSpec(
            name="r4_and3",
            category="conjunction",
            input_indices=(8, 9, 10),
            margin_fn=lambda x: _and_margin(
                x[:, 8] + 0.35, x[:, 9] + 0.35, 0.35 - x[:, 10]
            ),
        ),
        RuleSpec(
            name="r5_shared_and",
            category="conjunction",
            input_indices=(0, 1),
            margin_fn=lambda x: _and_margin(0.15 - x[:, 0], x[:, 1] + 0.15),
        ),
        # Nonlinear products, scale-invariant ratios, quadratic radius
        RuleSpec(
            name="r6_product",
            category="nonlinear",
            input_indices=(11, 12),
            margin_fn=lambda x: (x[:, 11] * x[:, 12]) - 0.06,
        ),
        RuleSpec(
            name="r7_ratio",
            category="nonlinear",
            input_indices=(13, 14),
            margin_fn=lambda x: 0.85 - (x[:, 13] + 1.2) / (x[:, 14] + 1.5),
        ),
        RuleSpec(
            name="r8_radial",
            category="nonlinear",
            input_indices=(11, 15),
            margin_fn=lambda x: (x[:, 15].square() + x[:, 11].square()) - 0.65,
        ),
        # Compositional / XOR / nested logic
        RuleSpec(
            name="r9_xor",
            category="compositional",
            input_indices=(2, 3),
            margin_fn=lambda x: -(x[:, 2] * x[:, 3]),
        ),
        RuleSpec(
            name="r10_or_and",
            category="compositional",
            input_indices=(4, 5, 6),
            margin_fn=lambda x: _or_margin(
                x[:, 4] - 0.35, _and_margin(x[:, 5] + 0.10, 0.10 - x[:, 6])
            ),
        ),
        RuleSpec(
            name="r11_comp_prod",
            category="compositional",
            input_indices=(7, 8, 9, 10),
            margin_fn=lambda x: _and_margin(
                x[:, 7] - x[:, 8] + 0.15, 0.10 - (x[:, 9] * x[:, 10])
            ),
        ),
    ]


class MultiRuleWorld:
    """Generator for labeled batches and exact per-rule counterfactual pairs."""

    def __init__(self, input_dim: int = 16, rules: list[RuleSpec] | None = None):
        self.input_dim = input_dim
        self.rules = rules if rules is not None else build_default_rules()
        self.num_rules = len(self.rules)

    def sample(
        self,
        n: int,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample uniform inputs in [-1, 1]^D and exact binary targets [n, K]."""
        x = (
            torch.rand((n, self.input_dim), generator=generator, device="cpu") * 2.0
            - 1.0
        )
        y = self.evaluate_all(x)
        return x.to(device), y.to(device)

    def evaluate_all(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([rule.evaluate(x) for rule in self.rules], dim=-1)

    def disjoint_rule_indices(self, rule_idx: int) -> list[int]:
        """Return indices of rules whose input dependencies do not overlap with rule_idx."""
        target_inputs = set(self.rules[rule_idx].input_indices)
        return [
            j
            for j, r in enumerate(self.rules)
            if j != rule_idx and target_inputs.isdisjoint(r.input_indices)
        ]

    def sample_counterfactual_pairs(
        self,
        rule_idx: int,
        n_pairs: int,
        min_margin: float = 0.08,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (x_clean, x_corrupt) differing ONLY on rule_idx's input indices.

        x_clean has margin > +min_margin (rule fires = 1).
        x_corrupt has identical non-rule inputs and margin < -min_margin (rule off = 0).
        """
        rule = self.rules[rule_idx]
        idx = list(rule.input_indices)

        # Start from shared background features.
        base = (
            torch.rand((n_pairs, self.input_dim), generator=generator, device="cpu")
            * 2.0
            - 1.0
        )
        x_clean = base.clone()
        x_corrupt = base.clone()

        def _resample_until(
            tensor: torch.Tensor, positive: bool, max_iters: int = 200
        ) -> torch.Tensor:
            for _ in range(max_iters):
                m = rule.margin_fn(tensor)
                bad = (m <= min_margin) if positive else (m >= -min_margin)
                n_bad = int(bad.sum().item())
                if n_bad == 0:
                    return tensor
                fresh = (
                    torch.rand((n_bad, len(idx)), generator=generator, device="cpu")
                    * 2.0
                    - 1.0
                )
                tensor[bad[:, None] & _col_mask(self.input_dim, idx)] = fresh.reshape(
                    -1
                )
            raise RuntimeError(
                f"Failed to sample counterfactuals for rule {rule.name} "
                f"(positive={positive}, min_margin={min_margin})"
            )

        x_clean = _resample_until(x_clean, positive=True)
        x_corrupt = _resample_until(x_corrupt, positive=False)
        return x_clean.to(device), x_corrupt.to(device)


def _col_mask(width: int, indices: list[int]) -> torch.Tensor:
    mask = torch.zeros(width, dtype=torch.bool)
    mask[indices] = True
    return mask.unsqueeze(0)
