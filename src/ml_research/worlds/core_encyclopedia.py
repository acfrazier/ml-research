"""Stage 4A World: Tiny Reasoning Core + Giant Memorized Encyclopedia + New Domain Strategy Cartridges.

Models the exact structural decomposition explored in `@shonuudle`'s Qwen 35B MoE carving
experiments paired with our Stage 1–3 Weight-Space RSI:

  - Inputs `x in [-1, 1]^24` split into two orthogonal subspaces:
      * `x[:, 0:8]`  — Reasoning features (8 dims)
      * `x[:, 8:24]` — Encyclopedia / trivia lookup features (16 dims)

  - 12 Base Output Heads:
      * Heads `0..3`  (Reasoning Core): 4 compositional logic/comparison/ratio/XOR rules on `x[:, 0:8]`.
      * Heads `4..11` (Memorized Encyclopedia): 8 high-capacity multi-cluster lookup tables on
        `x[:, 8:24]` (each head requires memorizing 4 distinct localized "fact prototypes" in
        orthogonal trivia coordinates, soaking up ~80–90% of MoE expert capacity!).

  - 4 Brand-New Domain Strategy Cartridges (`skill_0..skill_3`, NEVER seen during pretraining):
      * Localized corner-case strategic overrides on Reasoning Core heads `0..3` (strictly inside
        `base_core[h] == 0`), cleanly split into Cartridge A (`skill_0, skill_1`) and Cartridge B
        (`skill_2, skill_3`) to test independent compilation + zero-retraining weight merging!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ml_research.worlds.multi_rule import RuleSpec, _and_margin
from ml_research.worlds.patch_stream import PatchSpec


def _make_trivia_lookup_margin_fn(
    dims: tuple[int, int, int, int],
    signs: tuple[float, float, float, float],
    bias: float,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Nonlinear 2-pair lookup table (`(s0*x0)*(s1*x1) + (s2*x2)*(s3*x3) > bias`) on trivia dims.

    Balanced ~50% base rate (random floor = 50%), requires genuine nonlinear MoE capacity to
    memorize across 8 orthogonal tables, and learns cleanly to >94% on the full 32-expert parent.
    """
    d0, d1, d2, d3 = dims
    s0, s1, s2, s3 = signs

    def _fn(x: torch.Tensor) -> torch.Tensor:
        return (s0 * x[:, d0]) * (s1 * x[:, d1]) + (s2 * x[:, d2]) * (s3 * x[:, d3]) - bias

    return _fn


def build_core_and_encyclopedia_rules(seed: int = 2026) -> tuple[list[RuleSpec], list[int], list[int]]:
    """Build 4 Reasoning Core rules (`heads 0..3`) + 8 Memorized Trivia tables (`heads 4..11`)."""
    core_rules = [
        RuleSpec(
            name="core0_diff",
            category="reasoning_linear",
            input_indices=(0, 1),
            margin_fn=lambda x: (x[:, 0] - x[:, 1]) - 0.12,
        ),
        RuleSpec(
            name="core1_guard3",
            category="reasoning_logic",
            input_indices=(2, 3, 4),
            margin_fn=lambda x: _and_margin(x[:, 2] + 0.30, 0.30 - x[:, 3], x[:, 4] + 0.30),
        ),
        RuleSpec(
            name="core2_ratio",
            category="reasoning_arith",
            input_indices=(5, 6),
            margin_fn=lambda x: 0.85 - (x[:, 5] + 1.2) / (x[:, 6] + 1.5),
        ),
        RuleSpec(
            name="core3_xor",
            category="reasoning_contradiction",
            input_indices=(0, 7),
            margin_fn=lambda x: -(x[:, 0] * x[:, 7]),
        ),
    ]

    # 8 nonlinear orthogonal trivia lookup tables spanning x[:, 8..23] (~50% balanced base rate!)
    trivia_specs = [
        ((8, 9, 10, 11), (1.0, 1.0, 1.0, -1.0), 0.02),
        ((12, 13, 14, 15), (1.0, -1.0, 1.0, 1.0), -0.02),
        ((16, 17, 18, 19), (-1.0, 1.0, 1.0, 1.0), 0.03),
        ((20, 21, 22, 23), (1.0, 1.0, -1.0, -1.0), -0.03),
        ((8, 12, 16, 20), (1.0, -1.0, -1.0, 1.0), 0.01),
        ((9, 13, 17, 21), (-1.0, -1.0, 1.0, -1.0), -0.01),
        ((10, 14, 18, 22), (1.0, 1.0, 1.0, 1.0), 0.02),
        ((11, 15, 19, 23), (-1.0, 1.0, -1.0, 1.0), -0.02),
    ]
    trivia_rules: list[RuleSpec] = []
    for t_idx, (dims, signs, bias) in enumerate(trivia_specs):
        trivia_rules.append(
            RuleSpec(
                name=f"trivia{t_idx}_facts",
                category="encyclopedia",
                input_indices=dims,
                margin_fn=_make_trivia_lookup_margin_fn(dims, signs, bias),
            )
        )

    all_rules = core_rules + trivia_rules
    core_heads = [0, 1, 2, 3]
    trivia_heads = list(range(4, 12))
    return all_rules, core_heads, trivia_heads


def build_new_strategy_cartridges(core_rules: list[RuleSpec]) -> list[PatchSpec]:
    """4 brand-new localized domain strategy overrides on Reasoning Core heads 0..3.

    Strictly inside `base_core[h] == 0` (margin < -0.05) and defined purely over reasoning
    coordinates `x[:, 0:8]` so they survive even when trivia inputs `x[:, 8:24]` are ignored!
      - Cartridge A: `skill0_core0_exc` (head 0), `skill1_core1_exc` (head 1)
      - Cartridge B: `skill2_core2_exc` (head 2), `skill3_core3_exc` (head 3)
    """
    def _neg(h: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda x, hi=h: -core_rules[hi].margin_fn(x) - 0.05

    return [
        PatchSpec(
            name="skill0_core0_exc",
            head_idx=0,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(_neg(0)(x), x[:, 2] - 0.35, x[:, 5] - 0.35),
        ),
        PatchSpec(
            name="skill1_core1_exc",
            head_idx=1,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(_neg(1)(x), -0.35 - x[:, 0], x[:, 6] - 0.35),
        ),
        PatchSpec(
            name="skill2_core2_exc",
            head_idx=2,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(_neg(2)(x), x[:, 1] - 0.35, -0.35 - x[:, 7]),
        ),
        PatchSpec(
            name="skill3_core3_exc",
            head_idx=3,
            target_value=1.0,
            region_margin_fn=lambda x: _and_margin(_neg(3)(x), x[:, 3] - 0.35, -0.35 - x[:, 4]),
        ),
    ]


class CoreEncyclopediaWorld:
    """Unified Stage 4A world separating Reasoning Core (heads 0..3) from Trivia (heads 4..11)."""

    def __init__(self, seed: int = 2026):
        self.input_dim = 24
        self.rules, self.core_heads, self.trivia_heads = build_core_and_encyclopedia_rules(seed=seed)
        self.num_heads = len(self.rules)
        self.core_rules = self.rules[: len(self.core_heads)]
        self.cartridges = build_new_strategy_cartridges(self.core_rules)

    def evaluate_all(self, x: torch.Tensor) -> torch.Tensor:
        cols = [(r.margin_fn(x) > 0.0).to(torch.float32) for r in self.rules]
        return torch.stack(cols, dim=-1)

    def evaluate_core(self, x: torch.Tensor) -> torch.Tensor:
        cols = [(r.margin_fn(x) > 0.0).to(torch.float32) for r in self.core_rules]
        return torch.stack(cols, dim=-1)

    def sample_cartridge_region(
        self,
        skill_idx: int,
        n: int,
        min_margin: float = 0.03,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        patch = self.cartridges[skill_idx]
        collected: list[torch.Tensor] = []
        total = 0
        chunk = max(4096, n * 16)
        for _ in range(120):
            cand = torch.rand((chunk, self.input_dim), generator=generator, device="cpu") * 2.0 - 1.0
            hits = cand[patch.in_region(cand, min_margin=min_margin)]
            if hits.shape[0] > 0:
                collected.append(hits)
                total += hits.shape[0]
                if total >= n:
                    return torch.cat(collected, dim=0)[:n].to(device)
        raise RuntimeError(f"Failed to sample {n} points for cartridge {patch.name}")

    def safe_core_anchor_mask(self, x: torch.Tensor, skill_idx: int) -> torch.Tensor:
        """Boolean mask [N, 12] protecting ALL 4 core heads everywhere except (x in C_s, head_s).

        Trivia heads 4..11 are intentionally False (unprotected) because the Carved Reasoning Core
        has deliberately discarded the trivia encyclopedia!
        """
        patch = self.cartridges[skill_idx]
        mask = torch.zeros((x.shape[0], self.num_heads), dtype=torch.bool, device=x.device)
        mask[:, self.core_heads] = True
        in_reg = patch.in_region(x, min_margin=-0.02)
        mask[in_reg, patch.head_idx] = False
        return mask

    def unpatched_core_mask(self, x: torch.Tensor, active_skills: list[int]) -> torch.Tensor:
        """Boolean mask [N, 4] over core heads 0..3 unaffected by `active_skills`."""
        mask = torch.ones((x.shape[0], len(self.core_heads)), dtype=torch.bool, device=x.device)
        for s_idx in active_skills:
            patch = self.cartridges[s_idx]
            in_reg = patch.in_region(x, min_margin=0.0)
            mask[in_reg, patch.head_idx] = False
        return mask
