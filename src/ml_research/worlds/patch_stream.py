"""10-round sequential behavioral patching world for Experiment 1B.

Models realistic iterative weight-space RSI / bugfixing:
  - Base model masters 8 diverse rules covering all 16 continuous inputs (linear,
    differences, ANDs, products, scale-invariant ratio, XOR).
  - Over 10 sequential rounds, the model encounters 10 localized corner-case override
    patches C_0..C_9 (3-way nonlinear conjunctions occupying ~5% of input space where
    an existing output head currently outputs 0 and must be overridden to 1).
  - Rounds 8 & 9 patch Head 0 and Head 1 a SECOND time on disjoint quadrants, directly
    testing multi-patch compounding without overwriting earlier patches or base behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ml_research.worlds.multi_rule import MultiRuleWorld, RuleSpec, _and_margin


@dataclass(frozen=True)
class PatchSpec:
    name: str
    head_idx: int
    target_value: float  # always 1.0 (override from 0 -> 1 inside region)
    region_margin_fn: Callable[[torch.Tensor], torch.Tensor]

    def in_region(self, x: torch.Tensor, min_margin: float = 0.0) -> torch.Tensor:
        return self.region_margin_fn(x) > min_margin


def build_base_rules_8() -> list[RuleSpec]:
    """8 clean base rules spanning all 16 inputs x[:, 0..15]."""
    return [
        RuleSpec(
            name="b0_thresh",
            category="linear",
            input_indices=(0,),
            margin_fn=lambda x: x[:, 0] - 0.15,
        ),
        RuleSpec(
            name="b1_diff",
            category="linear",
            input_indices=(1, 2),
            margin_fn=lambda x: (x[:, 1] - x[:, 2]) - 0.15,
        ),
        RuleSpec(
            name="b2_lin3",
            category="linear",
            input_indices=(3, 4, 5),
            margin_fn=lambda x: (x[:, 3] + 0.7 * x[:, 4] - 0.5 * x[:, 5]) - 0.15,
        ),
        RuleSpec(
            name="b3_and2",
            category="conjunction",
            input_indices=(6, 7),
            margin_fn=lambda x: _and_margin(x[:, 6] + 0.15, 0.15 - x[:, 7]),
        ),
        RuleSpec(
            name="b4_and3",
            category="conjunction",
            input_indices=(8, 9, 10),
            margin_fn=lambda x: _and_margin(
                x[:, 8] + 0.35, x[:, 9] + 0.35, 0.35 - x[:, 10]
            ),
        ),
        RuleSpec(
            name="b5_product",
            category="nonlinear",
            input_indices=(11, 12),
            margin_fn=lambda x: (x[:, 11] * x[:, 12]) - 0.06,
        ),
        RuleSpec(
            name="b6_ratio",
            category="nonlinear",
            input_indices=(13, 14),
            margin_fn=lambda x: 0.85 - (x[:, 13] + 1.2) / (x[:, 14] + 1.5),
        ),
        RuleSpec(
            name="b7_xor",
            category="compositional",
            input_indices=(0, 15),
            margin_fn=lambda x: -(x[:, 0] * x[:, 15]),
        ),
    ]


def build_patch_stream_10(base_rules: list[RuleSpec]) -> list[PatchSpec]:
    """10 sequential override patches (strictly inside base_rule[head] == 0).

    Each patch requires flipping head_idx from 0 -> 1 on a 2D corner conjunction
    combined with base_margin < -0.05 (~5% of total input space).
    Patches p8 and p9 revisit heads 0 and 1 on strictly disjoint quadrants from p0 and p1.
    """
    b = base_rules

    def _neg_base(head_idx: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda x, h=head_idx: -b[h].margin_fn(x) - 0.05

    return [
        PatchSpec(
            name="p0_h0_quadA",
            head_idx=0,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(0)(x), x[:, 11] - 0.35, -0.35 - x[:, 12]
            ),
        ),
        PatchSpec(
            name="p1_h1_quadA",
            head_idx=1,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(1)(x), x[:, 13] - 0.35, x[:, 14] - 0.35
            ),
        ),
        PatchSpec(
            name="p2_h2_corner",
            head_idx=2,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(2)(x), -0.35 - x[:, 0], x[:, 15] - 0.35
            ),
        ),
        PatchSpec(
            name="p3_h3_corner",
            head_idx=3,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(3)(x), x[:, 1] - 0.35, x[:, 2] - 0.35
            ),
        ),
        PatchSpec(
            name="p4_h4_corner",
            head_idx=4,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(4)(x), -0.35 - x[:, 3], -0.35 - x[:, 4]
            ),
        ),
        PatchSpec(
            name="p5_h5_corner",
            head_idx=5,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(5)(x), x[:, 5] - 0.35, -0.35 - x[:, 6]
            ),
        ),
        PatchSpec(
            name="p6_h6_corner",
            head_idx=6,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(6)(x), x[:, 7] - 0.35, -0.35 - x[:, 8]
            ),
        ),
        PatchSpec(
            name="p7_h7_corner",
            head_idx=7,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(7)(x), -0.35 - x[:, 9], x[:, 10] - 0.35
            ),
        ),
        PatchSpec(
            name="p8_h0_quadB",
            head_idx=0,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(0)(x), -0.35 - x[:, 11], x[:, 12] - 0.35
            ),
        ),
        PatchSpec(
            name="p9_h1_quadB",
            head_idx=1,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(
                _neg_base(1)(x), -0.35 - x[:, 13], -0.35 - x[:, 14]
            ),
        ),
    ]


class SequentialPatchWorld:
    """Base 8-rule world paired with 10 sequential override patches."""

    def __init__(self, input_dim: int = 16):
        self.input_dim = input_dim
        self.base_rules = build_base_rules_8()
        self.base_world = MultiRuleWorld(input_dim=input_dim, rules=self.base_rules)
        self.patches = build_patch_stream_10(self.base_rules)
        self.num_heads = len(self.base_rules)
        self.num_patches = len(self.patches)

    def sample_patch_region(
        self,
        patch_idx: int,
        n: int,
        min_margin: float = 0.03,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Rejection-sample n uniform points strictly inside patch region C_{patch_idx}."""
        patch = self.patches[patch_idx]
        collected: list[torch.Tensor] = []
        total = 0
        chunk = max(4096, n * 16)
        for _ in range(100):
            cand = (
                torch.rand((chunk, self.input_dim), generator=generator, device="cpu")
                * 2.0
                - 1.0
            )
            hits = cand[patch.in_region(cand, min_margin=min_margin)]
            if hits.shape[0] > 0:
                collected.append(hits)
                total += hits.shape[0]
                if total >= n:
                    return torch.cat(collected, dim=0)[:n].to(device)
        raise RuntimeError(f"Failed to sample {n} points for patch {patch.name}")

    def safe_anchor_mask(
        self, x: torch.Tensor, patch_idx: int
    ) -> torch.Tensor:
        """Boolean mask [N, K] that is True everywhere EXCEPT (x in C_t and col == h_t)."""
        patch = self.patches[patch_idx]
        mask = torch.ones((x.shape[0], self.num_heads), dtype=torch.bool, device=x.device)
        in_reg = patch.in_region(x, min_margin=-0.02)
        mask[in_reg, patch.head_idx] = False
        return mask

    def unpatched_base_mask(
        self, x: torch.Tensor, active_patch_count: int
    ) -> torch.Tensor:
        """Boolean mask [N, K] that is True for every (sample, head) unaffected by patches 0..k-1."""
        mask = torch.ones((x.shape[0], self.num_heads), dtype=torch.bool, device=x.device)
        for idx in range(active_patch_count):
            patch = self.patches[idx]
            in_reg = patch.in_region(x, min_margin=0.0)
            mask[in_reg, patch.head_idx] = False
        return mask

    def patched_targets(
        self, x: torch.Tensor, active_patch_count: int
    ) -> torch.Tensor:
        """Ground-truth targets [N, K] with patches 0..active_patch_count-1 applied."""
        y = self.base_world.evaluate_all(x).clone()
        for idx in range(active_patch_count):
            patch = self.patches[idx]
            in_reg = patch.in_region(x, min_margin=0.0)
            y[in_reg, patch.head_idx] = patch.target_value
        return y
