"""Temporal Combat-Lite World (Stage 2A Controlled GRU Benchmark).

Mirrors 600ms tick-based combat dynamics in a clean, self-contained 16-tick sequential world:
  - 12 per-tick sensors (HP ratio, prayer ratio, boss mage/range telegraphs, sticky overhead,
    boss max hit ratio, in_combat, freeze casts, potion cooldown triggers, special bar,
    style switch, poison ticks).
  - 6 base rules mixing reactive checks and multi-tick temporal memory latches (2-tick boss
    telegraph delays, 3-tick freeze countdowns, consecutive-tick overhead drain).
  - 6 sequential override patches (3 reactive + 3 strictly multi-tick stateful patches requiring
    the GRU to compile real recurrent temporal latches, plus a same-head revisit on Head 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


SENSOR_NAMES: tuple[str, ...] = (
    "hp_ratio",            # 0: continuous in [0, 1]
    "pray_ratio",          # 1: continuous in [0, 1]
    "telegraph_mage",      # 2: sparse spike {0, 1}
    "telegraph_range",     # 3: sparse spike {0, 1}
    "overhead_active",     # 4: sticky binary {0, 1}
    "boss_max_hit",        # 5: continuous in [0.10, 0.50]
    "in_combat",           # 6: sticky binary {0, 1}
    "freeze_cast",         # 7: sparse spike {0, 1}
    "potion_cd_trigger",   # 8: sparse spike {0, 1}
    "special_bar",         # 9: continuous in [0, 1]
    "style_switch",        # 10: sparse spike {0, 1}
    "poison_tick",         # 11: sparse spike {0, 1}
)


def _shift_right(x: torch.Tensor, k: int) -> torch.Tensor:
    """Shift sequence [B, T] right by k ticks, zero-padding early ticks."""
    if k <= 0:
        return x
    out = torch.zeros_like(x)
    if k < x.shape[1]:
        out[:, k:] = x[:, :-k]
    return out


@dataclass(frozen=True)
class TemporalRuleSpec:
    name: str
    kind: str  # "reactive" or "temporal"
    sensor_indices: tuple[int, ...]
    eval_fn: Callable[[torch.Tensor], torch.Tensor]  # [B, T, D] -> bool [B, T]


@dataclass(frozen=True)
class TemporalPatchSpec:
    name: str
    head_idx: int
    kind: str  # "reactive" or "temporal"
    target_value: float
    region_fn: Callable[[torch.Tensor], torch.Tensor]  # [B, T, D] -> bool [B, T]


def build_temporal_base_rules() -> list[TemporalRuleSpec]:
    """6 base combat rules: 2 reactive + 4 genuinely multi-tick temporal rules."""
    return [
        TemporalRuleSpec(
            name="g0_eat_low_hp",
            kind="reactive",
            sensor_indices=(0, 6),
            eval_fn=lambda x: (x[:, :, 0] < 0.35) & (x[:, :, 6] > 0.5),
        ),
        TemporalRuleSpec(
            name="g1_pray_mage_2t",
            kind="temporal",
            sensor_indices=(2,),
            eval_fn=lambda x: (
                (_shift_right(x[:, :, 2], 1) > 0.5)
                | (_shift_right(x[:, :, 2], 2) > 0.5)
            ),
        ),
        TemporalRuleSpec(
            name="g2_pray_range_2t",
            kind="temporal",
            sensor_indices=(3,),
            eval_fn=lambda x: (
                (_shift_right(x[:, :, 3], 1) > 0.5)
                | (_shift_right(x[:, :, 3], 2) > 0.5)
            ),
        ),
        TemporalRuleSpec(
            name="g3_freeze_3t",
            kind="temporal",
            sensor_indices=(7,),
            eval_fn=lambda x: (
                (x[:, :, 7] > 0.5)
                | (_shift_right(x[:, :, 7], 1) > 0.5)
                | (_shift_right(x[:, :, 7], 2) > 0.5)
            ),
        ),
        TemporalRuleSpec(
            name="g4_spec_window",
            kind="reactive",
            sensor_indices=(0, 6, 9),
            eval_fn=lambda x: (
                (x[:, :, 9] > 0.55) & (x[:, :, 0] > 0.35) & (x[:, :, 6] > 0.5)
            ),
        ),
        TemporalRuleSpec(
            name="g5_sustained_ppot",
            kind="temporal",
            sensor_indices=(1, 4),
            eval_fn=lambda x: (
                (x[:, :, 4] > 0.5)
                & (_shift_right(x[:, :, 4], 1) > 0.5)
                & (x[:, :, 1] < 0.45)
            ),
        ),
    ]


def build_temporal_patch_stream(
    base_rules: list[TemporalRuleSpec],
) -> list[TemporalPatchSpec]:
    """6 sequential override patches (strictly inside base_rule[head] == 0).

    Mirrors 274bot weight-space circuits (unprotected boss-hit eat, sustained early ppot)
    plus strictly multi-tick temporal patches requiring recurrent GRU memory latches!
    Patches p0 and p1 both target Head 0 on strictly disjoint slices.
    """
    b = base_rules
    return [
        # p0: Literally WEIGHT-SPACE-EAT-1221 (unprotected low-HP vs boss_max_hit)!
        TemporalPatchSpec(
            name="p0_unprot_eat",
            head_idx=0,
            kind="reactive",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[0].eval_fn(x))
                & (x[:, :, 4] < 0.5)  # overhead == 0
                & (x[:, :, 6] > 0.5)  # in_combat == 1
                & (x[:, :, 0] < x[:, :, 5] + 0.25)  # hp < boss_max_hit + buffer (while hp >= 0.35!)
            ),
        ),
        # p1: Revisit Head 0 on a strictly disjoint slice (overhead==1 + poison last tick!)
        TemporalPatchSpec(
            name="p1_poison_lag_eat",
            head_idx=0,
            kind="temporal",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[0].eval_fn(x))
                & (x[:, :, 4] > 0.5)  # disjoint from p0 (which requires ovh==0)!
                & (_shift_right(x[:, :, 11], 1) > 0.5)  # poison_tick fired at t-1!
                & (x[:, :, 0] < 0.65)
            ),
        ),
        # p2: 2-tick temporal delay latch on Head 1 (potion_cd_trigger at t-2 & high spec)
        TemporalPatchSpec(
            name="p2_cd2t_mage_guard",
            head_idx=1,
            kind="temporal",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[1].eval_fn(x))
                & (_shift_right(x[:, :, 8], 2) > 0.5)  # fired 2 ticks ago!
                & (x[:, :, 9] > 0.40)
            ),
        ),
        # p3: Cross-feature temporal latch on Head 2 (freeze at t-1 while unprotected)
        TemporalPatchSpec(
            name="p3_freeze1t_range",
            head_idx=2,
            kind="temporal",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[2].eval_fn(x))
                & (_shift_right(x[:, :, 7], 1) > 0.5)
                & (x[:, :, 4] < 0.5)
            ),
        ),
        # p4: Reactive corner on Head 4 (style_switch & high boss_max_hit & low spec window)
        TemporalPatchSpec(
            name="p4_panic_spec",
            head_idx=4,
            kind="reactive",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[4].eval_fn(x))
                & (x[:, :, 0] < 0.35)
                & (x[:, :, 9] > 0.55)
                & (x[:, :, 5] > 0.25)
            ),
        ),
        # p5: Literally WEIGHT-SPACE-PPOT-1221 (safe HP + overhead + mage telegraph at t-1)
        TemporalPatchSpec(
            name="p5_early_ppot_1t",
            head_idx=5,
            kind="temporal",
            target_value=1.0,
            region_fn=lambda x: (
                (~b[5].eval_fn(x))
                & (x[:, :, 4] > 0.5)
                & (x[:, :, 1] < 0.72)
                & (x[:, :, 0] > 0.55)
                & (_shift_right(x[:, :, 2], 1) > 0.5)
            ),
        ),
    ]


class TemporalCombatWorld:
    """Generator for 16-tick combat episodes, counterfactuals, and sequential patches."""

    def __init__(self, seq_len: int = 16):
        self.seq_len = seq_len
        self.input_dim = len(SENSOR_NAMES)
        self.base_rules = build_temporal_base_rules()
        self.patches = build_temporal_patch_stream(self.base_rules)
        self.num_heads = len(self.base_rules)
        self.num_patches = len(self.patches)

    def sample_episodes(
        self,
        n_episodes: int,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample realistic 16-tick sensor episodes [B, T, 12] and exact labels [B, T, 6]."""
        T = self.seq_len
        x = torch.zeros((n_episodes, T, self.input_dim), dtype=torch.float32)

        # Smooth-ish random-walk vitals (hp_ratio, pray_ratio, special_bar) in [0, 1]
        for col, step_scale in ((0, 0.25), (1, 0.20), (9, 0.20)):
            init = torch.rand((n_episodes, 1), generator=generator)
            deltas = (torch.rand((n_episodes, T - 1), generator=generator) * 2.0 - 1.0) * step_scale
            seq = torch.cat([init, deltas], dim=1).cumsum(dim=1)
            # Reflect into [0, 1] cleanly so boundary distribution stays well-covered.
            seq = seq.remainder(2.0)
            seq = torch.where(seq > 1.0, 2.0 - seq, seq)
            x[:, :, col] = seq

        # Boss max hit ratio: constant per episode in [0.10, 0.50]
        boss_max = torch.rand((n_episodes, 1), generator=generator) * 0.40 + 0.10
        x[:, :, 5] = boss_max.expand(n_episodes, T)

        # Sticky binary states: overhead_active (col 4), in_combat (col 6)
        for col, p_init, p_flip in ((4, 0.55, 0.18), (6, 0.75, 0.12)):
            state = (torch.rand((n_episodes,), generator=generator) < p_init).to(torch.float32)
            flips = torch.rand((n_episodes, T), generator=generator) < p_flip
            for t in range(T):
                if t > 0:
                    state = torch.where(flips[:, t], 1.0 - state, state)
                x[:, t, col] = state

        # Sparse event spikes: telegraph_mage (2), telegraph_range (3), freeze (7),
        # potion_cd (8), style_switch (10), poison_tick (11)
        for col, rate in ((2, 0.18), (3, 0.18), (7, 0.15), (8, 0.18), (10, 0.20), (11, 0.20)):
            x[:, :, col] = (torch.rand((n_episodes, T), generator=generator) < rate).to(torch.float32)

        y = self.evaluate_base(x)
        return x.to(device), y.to(device)

    def evaluate_base(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([r.eval_fn(x).to(torch.float32) for r in self.base_rules], dim=-1)

    def disjoint_rule_indices(self, rule_idx: int) -> list[int]:
        s = set(self.base_rules[rule_idx].sensor_indices)
        return [
            j
            for j, r in enumerate(self.base_rules)
            if j != rule_idx and s.isdisjoint(r.sensor_indices)
        ]

    def sample_counterfactual_episodes(
        self,
        rule_idx: int,
        n_pairs: int,
        eval_tick: int | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Sample (x_clean, x_corrupt) differing ONLY on rule_idx's sensors across time.

        At tick `eval_tick` (default T-1), rule_idx is guaranteed 1 on x_clean and 0 on x_corrupt,
        while every sensor outside rule_idx.sensor_indices is BIT-EXACT identical across all T ticks!
        """
        t_eval = self.seq_len - 1 if eval_tick is None else eval_tick
        rule = self.base_rules[rule_idx]
        cols = list(rule.sensor_indices)

        base_ep, _ = self.sample_episodes(n_pairs, generator=generator, device="cpu")
        x_clean = base_ep.clone()
        x_corrupt = base_ep.clone()

        def _resample_until(tensor: torch.Tensor, want_one: bool) -> torch.Tensor:
            for _ in range(200):
                val = rule.eval_fn(tensor)[:, t_eval]
                bad = (~val) if want_one else val
                n_bad = int(bad.sum().item())
                if n_bad == 0:
                    return tensor
                fresh, _ = self.sample_episodes(n_bad, generator=generator, device="cpu")
                bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                for c in cols:
                    tensor[bad_idx, :, c] = fresh[:, :, c]
            raise RuntimeError(f"Failed to sample temporal counterfactuals for {rule.name}")

        x_clean = _resample_until(x_clean, want_one=True)
        x_corrupt = _resample_until(x_corrupt, want_one=False)
        return x_clean.to(device), x_corrupt.to(device), t_eval

    def sample_patch_episodes(
        self,
        patch_idx: int,
        n_episodes: int,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample episodes guaranteed to contain >= 1 active tick inside patch region C_t.

        Returns (x_ep [B, T, D], patch_mask [B, T] bool).
        """
        patch = self.patches[patch_idx]
        xs: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        total = 0
        chunk = max(512, n_episodes * 4)
        for _ in range(100):
            cand, _ = self.sample_episodes(chunk, generator=generator, device="cpu")
            m = patch.region_fn(cand)
            has_hit = m.any(dim=1)
            if bool(has_hit.any().item()):
                xs.append(cand[has_hit])
                masks.append(m[has_hit])
                total += int(has_hit.sum().item())
                if total >= n_episodes:
                    return (
                        torch.cat(xs, dim=0)[:n_episodes].to(device),
                        torch.cat(masks, dim=0)[:n_episodes].to(device),
                    )
        raise RuntimeError(f"Failed to sample patch episodes for {patch.name}")

    def safe_anchor_mask(self, x: torch.Tensor, patch_idx: int) -> torch.Tensor:
        """Boolean [B, T, K] True everywhere except (patch region tick, target head)."""
        patch = self.patches[patch_idx]
        mask = torch.ones(
            (x.shape[0], x.shape[1], self.num_heads), dtype=torch.bool, device=x.device
        )
        in_reg = patch.region_fn(x)
        mask[in_reg, patch.head_idx] = False
        return mask

    def unpatched_base_mask(
        self, x: torch.Tensor, active_patch_count: int
    ) -> torch.Tensor:
        """Boolean [B, T, K] True on every (b, t, head) unaffected by patches 0..k-1."""
        mask = torch.ones(
            (x.shape[0], x.shape[1], self.num_heads), dtype=torch.bool, device=x.device
        )
        for idx in range(active_patch_count):
            patch = self.patches[idx]
            mask[patch.region_fn(x), patch.head_idx] = False
        return mask
