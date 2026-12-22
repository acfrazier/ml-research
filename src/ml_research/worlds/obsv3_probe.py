"""Realistic 16-tick ObsV3 PvE combat probe generator for real 274bot RLG3 checkpoints.

Synthesizes canonical 288-float + 28-slot inventory + 225-walk-grid sequences matching
the exact feature indices of 274bot's `obs.rs`, `obs_supplies.rs`, `obs_actors.rs`, and
`obs_v3.rs` across diverse PvE profiles (10-HP quest, Base-40 Black Demon, Base-70 boss,
and Max-99 KQ/KBD/Guardian).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ml_research.models.rlg3_loader import (
    BACKPACK_SLOTS,
    OBS_V3_F32_LEN,
    RLG3Policy,
    WALK_GRID_LEN,
)

# Exact ObsV3 feature names for diagnostic transparency when auditing auto-discovered circuits.
OBSV3_KEY_FEATURES: dict[int, str] = {
    0: "hp/99",
    1: "max_hp/99",
    2: "pray/99",
    3: "max_pray/99",
    4: "atk/99",
    5: "def/99",
    6: "str/99",
    7: "range/99",
    8: "mage/99",
    9: "run_energy",
    20: "prot_melee",
    21: "prot_missiles",
    22: "prot_magic",
    23: "prot_item",
    26: "atk_cd",
    27: "eat_cd",
    29: "pray_cd",
    32: "worn_melee",
    33: "worn_ranged",
    34: "worn_magic",
    40: "std_food_cnt/28",
    41: "total_heal/500",
    43: "pray_doses/32",
    172: "npc0_present",
    175: "npc0_dist",
    177: "npc0_hp_ratio",
    178: "npc0_in_combat",
    179: "npc0_targeting_me",
    180: "npc0_attackable",
    181: "npc0_style_melee",
    182: "npc0_style_rng_mag",
    183: "npc0_splat_or_max",
    268: "v3_hp_ratio",
    269: "v3_pray_ratio",
    270: "v3_missing_hp/99",
    271: "v3_best_heal_ratio",
    279: "v3_ego_targeting",
    280: "v3_max_hit_hp_ratio",
    281: "v3_threat_melee",
    282: "v3_threat_ranged",
    283: "v3_threat_magic",
    287: "v3_is_npc",
}


def feature_label(col_idx: int) -> str:
    if col_idx in OBSV3_KEY_FEATURES:
        return f"{col_idx}:{OBSV3_KEY_FEATURES[col_idx]}"
    if col_idx < OBS_V3_F32_LEN:
        return f"{col_idx}:obs_f32"
    if col_idx < OBS_V3_F32_LEN + BACKPACK_SLOTS * 4:
        slot = (col_idx - OBS_V3_F32_LEN) // 4
        return f"{col_idx}:inv_emb[s{slot}]"
    return f"{col_idx}:walk_grid"


@dataclass(frozen=True)
class PvECombatBatch:
    obs_f32: torch.Tensor      # [B, T, 288]
    inv_tokens: torch.Tensor   # [B, T, 28] int64
    walk_grid: torch.Tensor    # [B, T, 225]

    def to_features(self, model: RLG3Policy) -> torch.Tensor:
        return model.encode_features(self.obs_f32, self.inv_tokens, self.walk_grid)


def sample_pve_combat_episodes(
    n_episodes: int,
    seq_len: int = 12,
    *,
    generator: torch.Generator | None = None,
    scenario: str = "diverse",
    device: torch.device | str = "cpu",
) -> PvECombatBatch:
    """Sample realistic multi-tick PvE ObsV3 combat episodes.

    Scenarios:
      - "diverse": mixes 10-HP quest, Base-40 boss (Black Demon), Base-70 boss, Max-99 boss,
                   including protected/unprotected, low/high prayer, low/high HP, combat/idle.
      - "circuit1_ppot": ticks inside Circuit #1 target condition
                         (ovh==1, pray_ratio in [0.05, 0.28], hp_ratio >= 0.65, has_ppot).
      - "circuit2_eat": ticks inside Circuit #2 target condition
                        (npc0_present==1, ovh==0, hp_ratio <= max_hit_ratio + 0.14, has_food).
      - "normal_600": deterministic 10-scenario x 60-tick (or 50 x 12 = 600 ticks) preservation
                      suite strictly OUTSIDE Circuit #1 & Circuit #2 trigger zones!
    """
    bsz, slen = n_episodes, seq_len
    f = torch.zeros((bsz, slen, OBS_V3_F32_LEN), dtype=torch.float32)
    inv = torch.zeros((bsz, slen, BACKPACK_SLOTS), dtype=torch.long)
    grid = torch.ones((bsz, slen, WALK_GRID_LEN), dtype=torch.float32)

    # Random walkable arena jitter (85-100% walkable tiles, realistic walls)
    wall_mask = torch.rand((bsz, 1, WALK_GRID_LEN), generator=generator) < 0.08
    grid = torch.where(wall_mask.expand(bsz, slen, WALK_GRID_LEN), 0.0, 1.0)

    # Sample character account tier: 10 HP, 40 HP, 70 HP, or 99 HP
    tiers = torch.tensor([10.0, 40.0, 70.0, 99.0])
    tier_idx = torch.randint(0, 4, (bsz,), generator=generator)
    if scenario == "circuit1_ppot":
        # Prayer potion requires protection prayers (Base 40/70/99 accounts)
        tier_idx = torch.randint(1, 4, (bsz,), generator=generator)
    max_hp = tiers[tier_idx].unsqueeze(1).expand(bsz, slen)  # [B, T]
    max_pray = torch.where(
        max_hp <= 15.0,
        torch.full_like(max_hp, 1.0),
        torch.clamp(max_hp * 0.75, min=43.0, max=99.0),
    )

    # Random-walk HP ratio & Prayer ratio across ticks
    hp_init = torch.rand((bsz, 1), generator=generator) * 0.85 + 0.15
    hp_step = (torch.rand((bsz, slen - 1), generator=generator) * 2.0 - 1.0) * 0.10
    hp_ratio = torch.cat([hp_init, hp_step], dim=1).cumsum(dim=1).clamp(0.10, 1.0)

    pray_init = torch.rand((bsz, 1), generator=generator) * 0.90 + 0.10
    pray_step = -torch.rand((bsz, slen - 1), generator=generator) * 0.04
    pray_ratio = torch.cat([pray_init, pray_step], dim=1).cumsum(dim=1).clamp(0.05, 1.0)

    # Boss max hit ratio (relative to max_hp): realistic 0.15 .. 0.45
    boss_max_hit_ratio = (
        torch.rand((bsz, 1), generator=generator) * 0.30 + 0.15
    ).expand(bsz, slen)
    boss_max_hit = boss_max_hit_ratio * max_hp

    # Overhead prayer state (0=none, 1=melee, 2=ranged, 3=magic)
    ovh_kind = torch.randint(0, 4, (bsz, 1), generator=generator).expand(bsz, slen).clone()
    ovh_kind = torch.where(max_hp <= 15.0, torch.zeros_like(ovh_kind), ovh_kind)

    # Combat state (npc0 present ~90% of episodes)
    npc_present = (torch.rand((bsz, 1), generator=generator) < 0.90).to(torch.float32).expand(bsz, slen).clone()

    # Supplies: food count & prayer doses
    has_food = (torch.rand((bsz, 1), generator=generator) < 0.92).to(torch.float32).expand(bsz, slen).clone()
    has_ppot = (torch.rand((bsz, 1), generator=generator) < 0.75).to(torch.float32).expand(bsz, slen).clone()
    has_ppot = torch.where(max_hp <= 15.0, torch.zeros_like(has_ppot), has_ppot)

    # Apply scenario-specific shaping!
    if scenario == "circuit1_ppot":
        # Circuit #1 trigger: ovh active, pray_ratio in [0.05, 0.27], hp_ratio >= 0.68, has_ppot=1
        ovh_kind = torch.randint(1, 4, (bsz, 1), generator=generator).expand(bsz, slen).clone()
        pray_ratio = (torch.rand((bsz, slen), generator=generator) * 0.22 + 0.05)
        hp_ratio = (torch.rand((bsz, slen), generator=generator) * 0.32 + 0.68)
        npc_present = torch.ones((bsz, slen), dtype=torch.float32)
        has_ppot = torch.ones((bsz, slen), dtype=torch.float32)
    elif scenario == "circuit2_eat":
        # Circuit #2 trigger: in combat (npc0=1), ovh=0, hp_ratio <= boss_max_hit_ratio + 0.08, has_food=1
        ovh_kind = torch.zeros((bsz, slen), dtype=torch.long)
        npc_present = torch.ones((bsz, slen), dtype=torch.float32)
        has_food = torch.ones((bsz, slen), dtype=torch.float32)
        # Ensure genuinely inside survival zone (e.g. Base-40 Black Demon 0-ppot & 10-HP!)
        boss_max_hit_ratio = (
            torch.rand((bsz, 1), generator=generator) * 0.25 + 0.22
        ).expand(bsz, slen)
        boss_max_hit = boss_max_hit_ratio * max_hp
        # hp_ratio in [0.15, boss_max_hit_ratio + 0.04]
        u = torch.rand((bsz, slen), generator=generator)
        hp_ratio = (0.14 + u * (boss_max_hit_ratio - 0.10)).clamp(0.12, 0.55)
    elif scenario == "normal_600":
        # Strictly outside BOTH Circuit #1 and Circuit #2 trigger zones (safe normal PvE)!
        # Keep pray_ratio >= 0.42 whenever ovh > 0, and hp_ratio >= max(0.60, boss_max_hit_ratio + 0.30) when ovh == 0!
        pray_ratio = torch.where(
            ovh_kind > 0,
            torch.rand((bsz, slen), generator=generator) * 0.55 + 0.45,
            pray_ratio,
        )
        hp_ratio = torch.where(
            ovh_kind == 0,
            torch.maximum(
                torch.rand((bsz, slen), generator=generator) * 0.35 + 0.65,
                boss_max_hit_ratio + 0.32,
            ).clamp(max=1.0),
            torch.rand((bsz, slen), generator=generator) * 0.45 + 0.55,
        )

    hp = (hp_ratio * max_hp).clamp(min=1.0)
    pray = (pray_ratio * max_pray).clamp(min=0.0)

    # Populate ego vitals f[0..14]
    f[:, :, 0] = hp / 99.0
    f[:, :, 1] = max_hp / 99.0
    f[:, :, 2] = pray / 99.0
    f[:, :, 3] = max_pray / 99.0
    combat_lvl = torch.clamp(max_hp, min=20.0, max=99.0) / 99.0
    for c in range(4, 9):
        f[:, :, c] = combat_lvl
    f[:, :, 9] = 0.85   # run energy
    f[:, :, 11] = 1.0   # run on
    f[:, :, 12] = 0.50  # special bar

    # Populate prayers f[20..24]
    f[:, :, 20] = (ovh_kind == 1).to(torch.float32)
    f[:, :, 21] = (ovh_kind == 2).to(torch.float32)
    f[:, :, 22] = (ovh_kind == 3).to(torch.float32)

    # Worn weapon + supplies f[32..52]
    f[:, :, 32] = 1.0  # melee weapon worn
    f[:, :, 35] = 0.4  # attack rate 4/10
    f[:, :, 36] = 0.1  # range 1/10
    f[:, :, 39] = 1.0  # shield
    food_cnt = has_food * 14.0
    f[:, :, 40] = food_cnt / 28.0
    f[:, :, 41] = (food_cnt * 14.0) / 500.0
    f[:, :, 43] = (has_ppot * 12.0) / 32.0
    f[:, :, 48] = 0.35  # free slots

    # Populate backpack semantic tokens (1=standard food, 3=prayer potion)
    for slot in range(12):
        inv[:, :, slot] = torch.where(has_food > 0.5, 1, 0)
    for slot in range(12, 16):
        inv[:, :, slot] = torch.where(has_ppot > 0.5, 3, 0)

    # Populate NPC slot 0 f[172..184]
    boss_style = torch.randint(0, 3, (bsz, 1), generator=generator).expand(bsz, slen)
    f[:, :, 172] = npc_present
    f[:, :, 173] = npc_present * (1.0 / 15.0)  # dx = 1 tile
    f[:, :, 174] = 0.0
    f[:, :, 175] = npc_present * (1.0 / 15.0)  # dist = 1
    f[:, :, 176] = npc_present * 0.4           # size 2
    f[:, :, 177] = npc_present * (torch.rand((bsz, slen), generator=generator) * 0.8 + 0.2)
    f[:, :, 178] = npc_present                 # npc in combat
    f[:, :, 179] = npc_present                 # targeting me
    f[:, :, 180] = npc_present                 # attackable
    f[:, :, 181] = npc_present * (boss_style == 0).to(torch.float32)
    f[:, :, 182] = npc_present * (boss_style > 0).to(torch.float32)
    f[:, :, 183] = npc_present * (boss_max_hit / 99.0).clamp(0.0, 1.5)

    # Populate ObsV3 tail f[268..288]
    f[:, :, 268] = hp_ratio.clamp(0.0, 1.5)
    f[:, :, 269] = pray_ratio.clamp(0.0, 1.5)
    f[:, :, 270] = ((max_hp - hp).clamp(min=0.0) / 99.0).clamp(0.0, 1.5)
    f[:, :, 271] = (has_food * 14.0 / max_hp).clamp(0.0, 2.0)
    f[:, :, 279] = npc_present                  # ego_targeting
    f[:, :, 280] = npc_present * boss_max_hit_ratio.clamp(0.0, 2.0)
    f[:, :, 281] = npc_present * (boss_style == 0).to(torch.float32)
    f[:, :, 282] = npc_present * (boss_style == 1).to(torch.float32)
    f[:, :, 283] = npc_present * (boss_style == 2).to(torch.float32)
    f[:, :, 287] = npc_present                  # is_npc = 1.0

    return PvECombatBatch(
        obs_f32=f.to(device),
        inv_tokens=inv.to(device),
        walk_grid=grid.to(device),
    )


def circuit1_ppot_mask(obs_f32: torch.Tensor) -> torch.Tensor:
    """Boolean [B, T] trigger mask matching Circuit #1: ovh_active & pray_ratio<=0.30 & hp_ratio>=0.65 & has_ppot."""
    ovh = (obs_f32[:, :, 20] + obs_f32[:, :, 21] + obs_f32[:, :, 22]) > 0.5
    low_pray = obs_f32[:, :, 269] <= 0.30
    safe_hp = obs_f32[:, :, 268] >= 0.65
    has_ppot = obs_f32[:, :, 43] > 0.01
    return ovh & low_pray & safe_hp & has_ppot


def circuit2_eat_mask(obs_f32: torch.Tensor) -> torch.Tensor:
    """Boolean [B, T] trigger mask matching Circuit #2: npc0 & ovh==0 & hp_ratio<=max_hit+0.10 & has_food."""
    in_combat = obs_f32[:, :, 172] > 0.5
    unprot = (obs_f32[:, :, 20] + obs_f32[:, :, 21] + obs_f32[:, :, 22]) < 0.5
    danger_hp = obs_f32[:, :, 268] <= (obs_f32[:, :, 280] + 0.10)
    has_food = obs_f32[:, :, 40] > 0.01
    return in_combat & unprot & danger_hp & has_food


def sample_temporal_c3_projectile_episodes(
    n_episodes: int,
    seq_len: int = 12,
    *,
    delay_ticks: int = 2,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[PvECombatBatch, torch.Tensor, torch.Tensor]:
    """Sample realistic 12-tick PvE sequences for strictly multi-tick Circuit #3.

    Mechanic (2-tick projectile telegraph -> Protect from Missiles, pray_op=2, logit 25):
      - Starts from realistic safe PvE combat episodes where `v3_threat_ranged` (col 282) is
        normally 0 (melee/magic boss or idle), and `prot_missiles` (col 21) is OFF (`0`).
      - At a random cue tick `t_cue in [1, seq_len - 1 - delay_ticks]`, the boss telegraphs a
        1-tick ranged projectile (`obs[t_cue, 282] = 1.0`, cleared back to `0.0` immediately on
        `t_cue + 1` and `t_cue + 2`!).
      - Exactly `delay_ticks = 2` ticks later (`t_hit = t_cue + 2`), the projectile arrives —
        requiring `pray_op = 2` (Protect from Missiles, logit 25) even though `obs[t_hit, 282] == 0.0`!
      - NO 1-tick reactive policy can solve this (at `t_hit`, `obs[t_hit]` is indistinguishable
        from non-cue ticks!): the GRU hidden state MUST store a genuine 2-tick temporal trace!

    Returns:
      (batch, trigger_mask[B, T], cue_mask[B, T])
    """
    base = sample_pve_combat_episodes(
        n_episodes, seq_len=seq_len, generator=generator, scenario="normal_600", device="cpu"
    )
    obs = base.obs_f32.clone()
    # Ensure account has prayer points and isn't already praying missiles; baseline threat_ranged=0
    obs[:, :, 1] = torch.clamp(obs[:, :, 1], min=40.0 / 99.0)
    obs[:, :, 3] = torch.clamp(obs[:, :, 3], min=43.0 / 99.0)
    obs[:, :, 269] = torch.clamp(obs[:, :, 269], min=0.50)
    obs[:, :, 2] = obs[:, :, 269] * obs[:, :, 3]
    obs[:, :, 21] = 0.0   # not yet praying Protect from Missiles
    obs[:, :, 282] = 0.0  # clear baseline ranged threat so the 1-tick telegraph is crisp!
    obs[:, :, 172] = 1.0  # in combat with boss

    trigger_mask = torch.zeros((n_episodes, seq_len), dtype=torch.bool)
    cue_mask = torch.zeros((n_episodes, seq_len), dtype=torch.bool)
    hi_cue = seq_len - delay_ticks
    t_cues = torch.randint(1, hi_cue, (n_episodes,), generator=generator)
    for b_i in range(n_episodes):
        tc = int(t_cues[b_i].item())
        obs[b_i, tc, 282] = 1.0       # 1-tick ranged projectile telegraph at t_cue!
        cue_mask[b_i, tc] = True
        trigger_mask[b_i, tc + delay_ticks] = True

    batch = PvECombatBatch(
        obs_f32=obs.to(device),
        inv_tokens=base.inv_tokens.to(device),
        walk_grid=base.walk_grid.to(device),
    )
    return batch, trigger_mask.to(device), cue_mask.to(device)


def circuit3_temporal_mask(obs_f32: torch.Tensor, delay_ticks: int = 2) -> torch.Tensor:
    """Exact 2-tick temporal trigger oracle: fires at t iff 1-tick pulse on col 282 occurred at t-delay."""
    bsz, slen = obs_f32.shape[:2]
    # Detect rising edge / isolated 1-tick telegraph pulse on col 282 (v3_threat_ranged):
    # (col282[t-2] > 0.5) & (col282[t-1] < 0.5) & (col282[t] < 0.5) & (prot_missiles[t] < 0.5) & (pray[t] > 0.05)
    out = torch.zeros((bsz, slen), dtype=torch.bool, device=obs_f32.device)
    if slen <= delay_ticks:
        return out
    c = obs_f32[:, :, 282] > 0.5
    for t in range(delay_ticks, slen):
        pulse_at_cue = c[:, t - delay_ticks] & (~c[:, t - delay_ticks + 1]) & (~c[:, t])
        if t - delay_ticks > 0:
            pulse_at_cue = pulse_at_cue & (~c[:, t - delay_ticks - 1])
        not_already_praying = obs_f32[:, t, 21] < 0.5
        has_pray = obs_f32[:, t, 269] > 0.05
        out[:, t] = pulse_at_cue & not_already_praying & has_pray
    return out
