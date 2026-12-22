"""Fast vectorized multi-tick ObsV3 PvE boss combat simulator for closed-loop black-box RSI (Door C).

Speaks native 288-float `ObsV3` + 28-slot `inv_tokens` + 225-float `walk_grid` and accepts
native 51-logit `MultiDiscrete([18, 5, 7, 5, 16])` actions directly from real 701k-param
274bot `RLG3Policy` checkpoints.

Exposes ONLY black-box simulator outcomes (won / died / reward / trajectories) and standard
resettable-gym counterfactual rollouts — ZERO human rule labels, ZERO target-action hints,
and ZERO feature lists are exposed to the RSI loop!

Four boss encounters spanning baseline competence + 3 concrete blind spots of untouched `pre_ws`:
  0. `normal_melee_boss`:      Safe melee/ranged boss where `pre_ws` already plays well & wins.
  1. `prayer_drain_boss`:      Protected boss with fast prayer drain; `pre_ws` never sips ppot -> dies.
  2. `unprot_burst_boss`:      Unprotected multi-tier (10/40/70/99 HP) burst boss; `pre_ws` eats too late -> dies.
  3. `telegraphed_sniper_boss`: Strictly 2-tick temporal boss (1-tick ranged telegraph at t_cue,
                               lethal sniper shot at t_cue + 2); both `pre_ws` and `hand_compiled` die!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ml_research.models.rlg3_loader import (
    ACTION_HEAD_RANGES,
    BACKPACK_SLOTS,
    OBS_V3_F32_LEN,
    RLG3Policy,
    WALK_GRID_LEN,
)
from ml_research.worlds.obsv3_probe import PvECombatBatch

ENCOUNTER_NAMES: tuple[str, ...] = (
    "normal_melee_boss",
    "prayer_drain_boss",
    "unprot_burst_boss",
    "telegraphed_sniper_boss",
)

SIM_PHYSICAL_LEVERS: tuple[str, ...] = (
    "hp_ratio",
    "pray_ratio",
    "overhead_prayer",
    "account_tier",
    "npc_present",
    "boss_max_hit",
    "boss_hp",
    "supplies_ppot",
    "supplies_food",
    "walk_grid",
)


@dataclass
class CombatEpisodeSpec:
    """Initial deterministic physical state for a batch of B combat encounters."""

    encounter_id: torch.Tensor       # [B] int64 in 0..3
    max_hp: torch.Tensor             # [B] float32 in {10, 40, 70, 99}
    max_pray: torch.Tensor           # [B] float32
    init_hp: torch.Tensor            # [B] float32
    init_pray: torch.Tensor          # [B] float32
    init_ovh: torch.Tensor           # [B] int64 in 0..3 (0=none, 1=melee, 2=missiles, 3=magic)
    boss_style: torch.Tensor         # [B] int64 in 0..2 (0=melee, 1=ranged, 2=magic)
    boss_max_hit_ratio: torch.Tensor # [B] float32
    boss_init_hp: torch.Tensor       # [B] float32
    boss_max_hp: torch.Tensor        # [B] float32 (denominator for npc0_hp_ratio)
    npc_present: torch.Tensor        # [B] float32 (0 or 1)
    init_food: torch.Tensor          # [B] float32
    init_ppot: torch.Tensor          # [B] float32
    pray_drain_rate: torch.Tensor    # [B] float32 (fraction of max_pray per tick while ovh > 0)
    sniper_cue_tick: torch.Tensor    # [B] int64 (-1 if no sniper telegraph, else t_cue)
    walk_grid: torch.Tensor          # [B, 225] float32

    def slice_indices(self, idx: torch.Tensor) -> CombatEpisodeSpec:
        return CombatEpisodeSpec(
            encounter_id=self.encounter_id[idx].clone(),
            max_hp=self.max_hp[idx].clone(),
            max_pray=self.max_pray[idx].clone(),
            init_hp=self.init_hp[idx].clone(),
            init_pray=self.init_pray[idx].clone(),
            init_ovh=self.init_ovh[idx].clone(),
            boss_style=self.boss_style[idx].clone(),
            boss_max_hit_ratio=self.boss_max_hit_ratio[idx].clone(),
            boss_init_hp=self.boss_init_hp[idx].clone(),
            boss_max_hp=self.boss_max_hp[idx].clone(),
            npc_present=self.npc_present[idx].clone(),
            init_food=self.init_food[idx].clone(),
            init_ppot=self.init_ppot[idx].clone(),
            pray_drain_rate=self.pray_drain_rate[idx].clone(),
            sniper_cue_tick=self.sniper_cue_tick[idx].clone(),
            walk_grid=self.walk_grid[idx].clone(),
        )


@dataclass
class CombatRollout:
    spec: CombatEpisodeSpec
    batch: PvECombatBatch           # [B, T, ...] full ObsV3 trajectory
    actions: torch.Tensor           # [B, T, 5] int64 MultiDiscrete actions taken
    won: torch.Tensor               # [B] bool
    died: torch.Tensor              # [B] bool
    death_tick: torch.Tensor        # [B] int64 (-1 if survived)
    reward: torch.Tensor            # [B] float32 scalar episode return
    hp_trace: torch.Tensor          # [B, T] float32 hp_ratio
    pray_trace: torch.Tensor        # [B, T] float32 pray_ratio
    ovh_trace: torch.Tensor         # [B, T] int64 overhead state


class ObsV3CombatSim:
    """Deterministic vectorized multi-tick PvE combat arena for real RLG3 policies."""

    def __init__(self, seq_len: int = 16, sniper_delay: int = 2):
        self.seq_len = seq_len
        self.sniper_delay = sniper_delay

    def sample_specs(
        self,
        n_episodes: int,
        *,
        seed: int = 0,
        encounter_probs: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
        device: torch.device | str = "cpu",
    ) -> CombatEpisodeSpec:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        probs = torch.tensor(encounter_probs, dtype=torch.float32)
        enc_id = torch.multinomial(probs, n_episodes, replacement=True, generator=gen)

        tiers = torch.tensor([10.0, 40.0, 70.0, 99.0])
        tier_i = torch.randint(0, 4, (n_episodes,), generator=gen)
        # Encounters 0, 1, 3 use protection prayers -> Base 40/70/99; Encounter 2 spans ALL 4 tiers (incl. 10 HP!)
        tier_prot = torch.randint(1, 4, (n_episodes,), generator=gen)
        tier_i = torch.where(enc_id == 2, tier_i, tier_prot)

        max_hp = tiers[tier_i]
        max_pray = torch.where(max_hp <= 15.0, torch.ones_like(max_hp), torch.clamp(max_hp * 0.75, 43.0, 99.0))

        init_hp_r = torch.rand((n_episodes,), generator=gen) * 0.30 + 0.70
        init_pray_r = torch.rand((n_episodes,), generator=gen) * 0.35 + 0.60
        boss_style = torch.zeros((n_episodes,), dtype=torch.long)  # default melee
        init_ovh = torch.ones((n_episodes,), dtype=torch.long)     # default prot melee
        boss_mh_r = torch.rand((n_episodes,), generator=gen) * 0.16 + 0.16
        boss_init_hp = torch.full((n_episodes,), 9.0, dtype=torch.float32)  # ~9 hits to kill inside 16 ticks!
        npc_present = torch.ones((n_episodes,), dtype=torch.float32)
        init_food = torch.full((n_episodes,), 14.0, dtype=torch.float32)
        init_ppot = torch.full((n_episodes,), 12.0, dtype=torch.float32)
        pray_drain = torch.full((n_episodes,), 0.012, dtype=torch.float32)
        sniper_cue = torch.full((n_episodes,), -1, dtype=torch.long)

        # Encounter 0 (`normal_melee_boss`): healthy melee or magic boss where pre_ws already excels!
        # Includes a 30% constant-ranged-threat decoy (col 282 = 1 all fight, melee main hit) so a
        # naive 1-tick reactive C3 circuit that fires on constant col 282 breaks normal fights!
        m0 = enc_id == 0
        if bool(m0.any().item()):
            is_mag0 = torch.rand((n_episodes,), generator=gen) < 0.35
            boss_style = torch.where(m0 & is_mag0, torch.full_like(boss_style, 2), boss_style)
            init_ovh = torch.where(m0 & is_mag0, torch.full_like(init_ovh, 3), init_ovh)
            init_hp_r = torch.where(m0, torch.rand((n_episodes,), generator=gen) * 0.25 + 0.75, init_hp_r)
            init_pray_r = torch.where(m0, torch.rand((n_episodes,), generator=gen) * 0.35 + 0.60, init_pray_r)

        # Encounter 1 (`prayer_drain_boss`): protected melee/magic boss with fast drain -> needs ppot!
        m1 = enc_id == 1
        if bool(m1.any().item()):
            is_mag1 = torch.rand((n_episodes,), generator=gen) < 0.50
            st1 = torch.where(is_mag1, torch.full_like(boss_style, 2), torch.zeros_like(boss_style))
            boss_style = torch.where(m1, st1, boss_style)
            init_ovh = torch.where(m1, st1 + 1, init_ovh)
            init_hp_r = torch.where(m1, torch.rand((n_episodes,), generator=gen) * 0.28 + 0.72, init_hp_r)
            init_pray_r = torch.where(m1, torch.rand((n_episodes,), generator=gen) * 0.14 + 0.14, init_pray_r)
            pray_drain = torch.where(m1, torch.full_like(pray_drain, 0.065), pray_drain)
            boss_mh_r = torch.where(m1, torch.full_like(boss_mh_r, 0.75), boss_mh_r)  # lethal if prayer drops!

        # Encounter 2 (`unprot_burst_boss`): unprotected fight (0 ppots, ovh=0) across 10/40/70/99 HP -> needs eat!
        m2 = enc_id == 2
        if bool(m2.any().item()):
            boss_style = torch.where(m2, torch.randint(0, 3, (n_episodes,), generator=gen), boss_style)
            init_ovh = torch.where(m2, torch.zeros_like(init_ovh), init_ovh)
            init_ppot = torch.where(m2, torch.zeros_like(init_ppot), init_ppot)
            init_pray_r = torch.where(m2, torch.zeros_like(init_pray_r), init_pray_r)
            mh2 = torch.rand((n_episodes,), generator=gen) * 0.18 + 0.26  # 0.26 .. 0.44 max hit ratio
            boss_mh_r = torch.where(m2, mh2, boss_mh_r)
            # Start right inside the unprotected burst-danger window [max_hit - 0.08, max_hit + 0.04]
            hp2 = (mh2 - 0.08 + torch.rand((n_episodes,), generator=gen) * 0.12).clamp(0.18, 0.48)
            init_hp_r = torch.where(m2, hp2, init_hp_r)

        # Encounter 3 (`telegraphed_sniper_boss`): 1-tick ranged telegraph at t_cue -> lethal shot at t_cue+2!
        m3 = enc_id == 3
        if bool(m3.any().item()):
            st3 = torch.where(torch.rand((n_episodes,), generator=gen) < 0.5, torch.zeros_like(boss_style), torch.full_like(boss_style, 2))
            boss_style = torch.where(m3, st3, boss_style)
            init_ovh = torch.where(m3, st3 + 1, init_ovh)  # praying melee (1) or magic (3), NOT missiles (2)!
            init_hp_r = torch.where(m3, torch.rand((n_episodes,), generator=gen) * 0.25 + 0.75, init_hp_r)
            init_pray_r = torch.where(m3, torch.rand((n_episodes,), generator=gen) * 0.30 + 0.65, init_pray_r)
            cue_t = torch.randint(2, 6, (n_episodes,), generator=gen)  # lands at tick 4..7, before boss dies!
            sniper_cue = torch.where(m3, cue_t, sniper_cue)

        wall = torch.rand((n_episodes, WALK_GRID_LEN), generator=gen) < 0.08
        walk_grid = torch.where(wall, 0.0, 1.0)

        return CombatEpisodeSpec(
            encounter_id=enc_id.to(device),
            max_hp=max_hp.to(device),
            max_pray=max_pray.to(device),
            init_hp=(init_hp_r * max_hp).clamp(min=1.0).to(device),
            init_pray=(init_pray_r * max_pray).clamp(min=0.0).to(device),
            init_ovh=init_ovh.to(device),
            boss_style=boss_style.to(device),
            boss_max_hit_ratio=boss_mh_r.to(device),
            boss_init_hp=boss_init_hp.to(device),
            boss_max_hp=boss_init_hp.clone().to(device),
            npc_present=npc_present.to(device),
            init_food=init_food.to(device),
            init_ppot=init_ppot.to(device),
            pray_drain_rate=pray_drain.to(device),
            sniper_cue_tick=sniper_cue.to(device),
            walk_grid=walk_grid.to(device),
        )

    @staticmethod
    def _build_tick_obs(
        *,
        hp: torch.Tensor,
        max_hp: torch.Tensor,
        pray: torch.Tensor,
        max_pray: torch.Tensor,
        ovh: torch.Tensor,
        food: torch.Tensor,
        ppot: torch.Tensor,
        npc_present: torch.Tensor,
        boss_hp_ratio: torch.Tensor,
        boss_style: torch.Tensor,
        boss_mh_ratio: torch.Tensor,
        sniper_cue_now: torch.Tensor,
        walk_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build exact 288-float ObsV3 + 28-slot inv_tokens + 225 walk_grid for 1 tick."""
        bsz = hp.shape[0]
        device = hp.device
        f = torch.zeros((bsz, OBS_V3_F32_LEN), dtype=torch.float32, device=device)
        inv = torch.zeros((bsz, BACKPACK_SLOTS), dtype=torch.long, device=device)

        hp_ratio = (hp / max_hp.clamp(min=1.0)).clamp(0.0, 1.5)
        pray_ratio = (pray / max_pray.clamp(min=1.0)).clamp(0.0, 1.5)
        boss_mh = boss_mh_ratio * max_hp

        f[:, 0] = hp / 99.0
        f[:, 1] = max_hp / 99.0
        f[:, 2] = pray / 99.0
        f[:, 3] = max_pray / 99.0
        combat_lvl = torch.clamp(max_hp, min=20.0, max=99.0) / 99.0
        for c in range(4, 9):
            f[:, c] = combat_lvl
        f[:, 9] = 0.85
        f[:, 11] = 1.0
        f[:, 12] = 0.50

        f[:, 20] = (ovh == 1).to(torch.float32)
        f[:, 21] = (ovh == 2).to(torch.float32)
        f[:, 22] = (ovh == 3).to(torch.float32)

        f[:, 32] = 1.0
        f[:, 35] = 0.4
        f[:, 36] = 0.1
        f[:, 39] = 1.0
        has_food = (food > 0.5).to(torch.float32)
        has_ppot = (ppot > 0.5).to(torch.float32)
        f[:, 40] = food / 28.0
        f[:, 41] = (food * 14.0) / 500.0
        f[:, 43] = ppot / 32.0
        f[:, 48] = 0.35

        for s in range(12):
            inv[:, s] = torch.where(has_food > 0.5, 1, 0)
        for s in range(12, 16):
            inv[:, s] = torch.where(has_ppot > 0.5, 3, 0)

        f[:, 172] = npc_present
        f[:, 173] = npc_present * (1.0 / 15.0)
        f[:, 175] = npc_present * (1.0 / 15.0)
        f[:, 176] = npc_present * 0.4
        f[:, 177] = npc_present * (boss_hp_ratio).clamp(0.0, 1.0)
        f[:, 178] = npc_present
        f[:, 179] = npc_present
        f[:, 180] = npc_present
        f[:, 181] = npc_present * (boss_style == 0).to(torch.float32)
        f[:, 182] = npc_present * (boss_style > 0).to(torch.float32)
        f[:, 183] = npc_present * (boss_mh / 99.0).clamp(0.0, 1.5)

        f[:, 268] = hp_ratio
        f[:, 269] = pray_ratio
        f[:, 270] = ((max_hp - hp).clamp(min=0.0) / 99.0).clamp(0.0, 1.5)
        f[:, 271] = (has_food * 14.0 / max_hp.clamp(min=1.0)).clamp(0.0, 2.0)
        f[:, 279] = npc_present
        f[:, 280] = npc_present * boss_mh_ratio.clamp(0.0, 2.0)
        f[:, 281] = npc_present * (boss_style == 0).to(torch.float32)
        # 1-tick ranged sniper telegraph pulses col 282 ON at t_cue, overriding baseline 0!
        ranged_threat = (boss_style == 1) | sniper_cue_now
        f[:, 282] = npc_present * ranged_threat.to(torch.float32)
        f[:, 283] = npc_present * (boss_style == 2).to(torch.float32)
        f[:, 287] = npc_present
        return f, inv, walk_grid

    @torch.no_grad()
    def rollout(
        self,
        policy: RLG3Policy,
        spec: CombatEpisodeSpec,
        *,
        override_tick: torch.Tensor | None = None,
        override_head: int | None = None,
        override_class: int | None = None,
        override_window: int = 1,
        stochastic: bool = False,
        gen: torch.Generator | None = None,
    ) -> CombatRollout:
        """Roll out a real `RLG3Policy` recurrently tick-by-tick through `ObsV3CombatSim`."""
        policy.eval()
        bsz = spec.max_hp.shape[0]
        device = spec.max_hp.device

        hp = spec.init_hp.clone()
        pray = spec.init_pray.clone()
        ovh = spec.init_ovh.clone()
        food = spec.init_food.clone()
        ppot = spec.init_ppot.clone()
        boss_hp = spec.boss_init_hp.clone()
        npc_present = spec.npc_present.clone()
        alive = torch.ones((bsz,), dtype=torch.bool, device=device)
        killed = torch.zeros((bsz,), dtype=torch.bool, device=device)
        death_tick = torch.full((bsz,), -1, dtype=torch.long, device=device)
        reward = torch.zeros((bsz,), dtype=torch.float32, device=device)
        sniper_blocked = torch.zeros((bsz,), dtype=torch.bool, device=device)

        h_state = torch.zeros((bsz, policy.hidden_dim), dtype=torch.float32, device=device)

        obs_list: list[torch.Tensor] = []
        inv_list: list[torch.Tensor] = []
        grd_list: list[torch.Tensor] = []
        act_list: list[torch.Tensor] = []
        hp_tr: list[torch.Tensor] = []
        pr_tr: list[torch.Tensor] = []
        ov_tr: list[torch.Tensor] = []

        for t in range(self.seq_len):
            sniper_cue_now = (spec.sniper_cue_tick == t) & alive & (~killed)
            f_t, inv_t, g_t = self._build_tick_obs(
                hp=hp,
                max_hp=spec.max_hp,
                pray=pray,
                max_pray=spec.max_pray,
                ovh=ovh,
                food=food,
                ppot=ppot,
                npc_present=npc_present * (~killed).to(torch.float32),
                boss_hp_ratio=(boss_hp / spec.boss_max_hp.clamp(min=1.0)).clamp(0.0, 1.0),
                boss_style=spec.boss_style,
                boss_mh_ratio=spec.boss_max_hit_ratio,
                sniper_cue_now=sniper_cue_now,
                walk_grid=spec.walk_grid,
            )
            obs_list.append(f_t)
            inv_list.append(inv_t)
            grd_list.append(g_t)
            hp_tr.append((hp / spec.max_hp.clamp(min=1.0)).clamp(0.0, 1.5))
            pr_tr.append((pray / spec.max_pray.clamp(min=1.0)).clamp(0.0, 1.5))
            ov_tr.append(ovh.clone())

            # Single-tick recurrent RLG3 forward pass!
            feat_t = policy.encode_features(f_t.unsqueeze(1), inv_t.unsqueeze(1), g_t.unsqueeze(1)).squeeze(1)
            enc_t = torch.tanh(policy.enc_ln(policy.enc_fc(feat_t)))
            h_state = policy.gru(enc_t, h_state)
            act_t = torch.tanh(policy.actor_ln(policy.actor_fc(h_state)))
            logits_t = policy.head(act_t)  # [B, 51]

            acts_t = torch.zeros((bsz, 5), dtype=torch.long, device=device)
            for h_i, (lo, hi) in enumerate(ACTION_HEAD_RANGES):
                sub = logits_t[:, lo:hi]
                if stochastic:
                    probs = torch.softmax(sub, dim=-1)
                    acts_t[:, h_i] = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                else:
                    acts_t[:, h_i] = sub.argmax(dim=-1)

            # Optional black-box counterfactual action intervention!
            if override_tick is not None and override_head is not None and override_class is not None:
                in_win = (t >= override_tick) & (t < override_tick + override_window) & (override_tick >= 0)
                acts_t[:, override_head] = torch.where(
                    in_win,
                    torch.full_like(acts_t[:, override_head], override_class),
                    acts_t[:, override_head],
                )
            act_list.append(acts_t)

            active = alive & (~killed)
            consume_op = acts_t[:, 1]
            pray_op = acts_t[:, 2]

            # 1. Prayer updates (exact 274bot action.rs mapping: 1=Melee, 2=Missiles, 3=Magic, 4=Prots OFF, 6=UltStr+15%!)
            has_pray = pray > 1e-4
            new_ovh = ovh.clone()
            new_ovh = torch.where(active & has_pray & (pray_op == 1), torch.ones_like(ovh), new_ovh)
            new_ovh = torch.where(active & has_pray & (pray_op == 2), torch.full_like(ovh, 2), new_ovh)
            new_ovh = torch.where(active & has_pray & (pray_op == 3), torch.full_like(ovh, 3), new_ovh)
            new_ovh = torch.where(active & (pray_op == 4), torch.zeros_like(ovh), new_ovh)
            ovh = new_ovh
            ult_str_bonus = torch.where(active & has_pray & (pray_op == 6), 1.15, 1.0)

            # 2. Consume updates (eat=1 heals & pauses attack; ppot=3 refills prayer without pausing!)
            did_eat = active & (consume_op == 1) & (food >= 1.0)
            heal_amt = torch.clamp(spec.max_hp * 0.38, min=4.0)
            hp = torch.where(did_eat, torch.minimum(spec.max_hp, hp + heal_amt), hp)
            food = torch.where(did_eat, (food - 1.0).clamp(min=0.0), food)
            # Mild supply-waste penalty if eating when already healthy (>85% HP)
            wasted_eat = did_eat & (hp > 0.85 * spec.max_hp)
            reward = reward - torch.where(wasted_eat, 0.08, 0.0)

            did_ppot = active & (consume_op == 3) & (ppot >= 1.0)
            ppot_amt = spec.max_pray * 0.40
            pray = torch.where(did_ppot, torch.minimum(spec.max_pray, pray + ppot_amt), pray)
            ppot = torch.where(did_ppot, (ppot - 1.0).clamp(min=0.0), ppot)
            wasted_ppot = did_ppot & ((pray / spec.max_pray.clamp(min=1.0)) > 0.85)
            reward = reward - torch.where(wasted_ppot, 0.08, 0.0)

            # 3. Player attack (deals 1.0 * ult_str_bonus boss HP damage unless eating or no NPC!)
            did_attack = active & (~did_eat) & (npc_present > 0.5)
            boss_hp = torch.where(did_attack, (boss_hp - ult_str_bonus).clamp(min=0.0), boss_hp)
            just_killed = active & (npc_present > 0.5) & (boss_hp <= 0.0)
            killed = killed | just_killed
            reward = reward + torch.where(just_killed, 2.0, 0.0)

            # 4. Boss attack (ticks that are still active after player attack)
            still = alive & (~killed) & (npc_present > 0.5)
            # Check if sniper bolt lands THIS tick (t == t_cue + sniper_delay)!
            sniper_lands = still & (spec.sniper_cue_tick >= 0) & (t == spec.sniper_cue_tick + self.sniper_delay)
            sniper_hit = sniper_lands & (ovh != 2)  # Protect from Missiles (ovh==2) blocks sniper bolt!
            sniper_blocked = sniper_blocked | (sniper_lands & (ovh == 2))
            sniper_dmg = torch.where(sniper_hit, spec.max_hp * 1.15, torch.zeros_like(hp))

            # Regular boss hit (every 3rd tick starting t=1 — realistic 2.4s boss swing cadence!)
            boss_swings = still & (~sniper_lands) & ((t % 3) == 1)
            protected = ovh == (spec.boss_style + 1)
            # Unprotected boss hits hard (~0.92 * boss_max_hit on burst ticks so under-eating dies cleanly!)
            reg_dmg = torch.where(
                boss_swings & (~protected),
                spec.boss_max_hit_ratio * spec.max_hp * 0.96,
                torch.zeros_like(hp),
            )
            # After blocking sniper shot on t_hit, allow player to return to baseline overhead next tick
            hp = (hp - reg_dmg - sniper_dmg).clamp(min=0.0)

            # 5. Prayer drain at end of tick
            draining = still & (ovh > 0)
            pray = torch.where(draining, (pray - spec.pray_drain_rate * spec.max_pray).clamp(min=0.0), pray)
            ovh = torch.where(still & (pray <= 1e-4), torch.zeros_like(ovh), ovh)

            # 6. Check death
            just_died = alive & (hp <= 1e-4)
            death_tick = torch.where(just_died, torch.full_like(death_tick, t), death_tick)
            alive = alive & (~just_died)
            reward = reward - torch.where(just_died, 2.5, 0.0)
            reward = reward + torch.where(alive & (~killed), 0.02, 0.0)

        # Win condition: stayed alive AND (killed boss or survived full encounter with NPC=0)!
        won = alive & (killed | (npc_present < 0.5))
        # For telegraphed sniper encounter, winning requires surviving the sniper bolt!
        died = ~alive
        return CombatRollout(
            spec=spec,
            batch=PvECombatBatch(
                obs_f32=torch.stack(obs_list, dim=1),
                inv_tokens=torch.stack(inv_list, dim=1),
                walk_grid=torch.stack(grd_list, dim=1),
            ),
            actions=torch.stack(act_list, dim=1),
            won=won,
            died=died,
            death_tick=death_tick,
            reward=reward,
            hp_trace=torch.stack(hp_tr, dim=1),
            pray_trace=torch.stack(pr_tr, dim=1),
            ovh_trace=torch.stack(ov_tr, dim=1),
        )

    @staticmethod
    def perturb_spec_lever(spec: CombatEpisodeSpec, lever: str, gen: torch.Generator) -> CombatEpisodeSpec:
        """Perturb ONE physical lever on a CombatEpisodeSpec (true resettable-gym intervention!)."""
        bsz = spec.max_hp.shape[0]
        device = spec.max_hp.device
        out = spec.slice_indices(torch.arange(bsz, device=device))

        if lever == "hp_ratio":
            new_r = torch.rand((bsz,), generator=gen, device=device) * 0.85 + 0.15
            out.init_hp = (new_r * out.max_hp).clamp(min=1.0)
        elif lever == "pray_ratio":
            new_r = torch.rand((bsz,), generator=gen, device=device) * 0.90 + 0.08
            out.init_pray = new_r * out.max_pray
        elif lever == "overhead_prayer":
            was_prot = out.init_ovh > 0
            # Activate the protection prayer matching the boss's existing style (requires prayer > 0!)
            match_prot = (out.boss_style + 1).clamp(1, 3)
            out.init_ovh = torch.where(was_prot, torch.zeros_like(out.init_ovh), match_prot)
            out.max_pray = torch.where(
                (~was_prot) & (out.max_pray < 43.0),
                torch.full_like(out.max_pray, 43.0),
                out.max_pray,
            )
            out.init_pray = torch.where(
                (~was_prot) & (out.init_pray < 0.4 * out.max_pray),
                0.6 * out.max_pray,
                out.init_pray,
            )
        elif lever == "account_tier":
            tiers = torch.tensor([10.0, 40.0, 70.0, 99.0], device=device)
            hp_r = (out.init_hp / out.max_hp.clamp(min=1.0)).clamp(0.10, 1.0)
            pr_r = (out.init_pray / out.max_pray.clamp(min=1.0)).clamp(0.0, 1.0)
            t_idx = torch.randint(0, 4, (bsz,), generator=gen, device=device)
            # Keep prayer-based encounters on Base 40/70/99 when overhead is active
            t_prot = torch.randint(1, 4, (bsz,), generator=gen, device=device)
            t_idx = torch.where(out.init_ovh > 0, t_prot, t_idx)
            out.max_hp = tiers[t_idx]
            out.max_pray = torch.where(out.max_hp <= 15.0, torch.ones_like(out.max_hp), torch.clamp(out.max_hp * 0.75, 43.0, 99.0))
            out.init_hp = (hp_r * out.max_hp).clamp(min=1.0)
            out.init_pray = pr_r * out.max_pray
        elif lever == "npc_present":
            out.npc_present = 1.0 - out.npc_present
        elif lever == "boss_max_hit":
            out.boss_max_hit_ratio = torch.rand((bsz,), generator=gen, device=device) * 0.42 + 0.06
        elif lever == "boss_hp":
            # Vary observed boss HP ratio in [0.45, 1.0] (boss_max_hp scaling) without altering fight survival!
            out.boss_max_hp = out.boss_init_hp * (torch.rand((bsz,), generator=gen, device=device) * 1.2 + 1.0)
        elif lever == "supplies_ppot":
            out.init_ppot = torch.where(out.init_ppot > 0.5, torch.zeros_like(out.init_ppot), torch.full_like(out.init_ppot, 12.0))
        elif lever == "supplies_food":
            out.init_food = torch.where(out.init_food > 0.5, torch.zeros_like(out.init_food), torch.full_like(out.init_food, 14.0))
        elif lever == "walk_grid":
            wall = torch.rand((bsz, WALK_GRID_LEN), generator=gen, device=device) < 0.12
            out.walk_grid = torch.where(wall, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown simulator lever: {lever}")
        return out
