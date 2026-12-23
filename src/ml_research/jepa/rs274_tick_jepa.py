"""Stage 10B (Door 2): Structured Open-Top 600ms Tick-World Self-Repairing Cartridge World Model.

Applies the Stage 10A frozen-core `SwiGLU` `beta`-Gauge transition-cartridge world-model
architecture directly to `274bot`'s `ObsV3CombatSim` (288-float `ObsV3` + 225 `walk_grid`
across 4 boss encounters + a heavy-tailed Stochastic RNG Boss Crit stress test).

Key Properties (Explicitly Structured-State, Not Black-Box Discovery):
  1. ZERO RL Policy Weights (`0` PPO, `0` actor-critic!):
     Decisions are made 100% by pure multi-step latent-space imagination (`H = 3` ticks ahead)
     minimizing an open-top combat survival + boss-kill energy `E(s_t)`!
  2. Structured Open-Top 16D Domain State + Explicit Combat Trigger Basis (`_build_rs_trigger_u`):
     Reads physical `ObsV3` telemetry (dropping all 225 spurious `walk_grid` features), tracks
     exact 2-tick rising-edge telegraph memory (`cue_lag1`, `cue_lag2`) and 3-tick swing phase,
     and exposes the identical 35-D trigger basis to BOTH our modular cartridges AND monolithic
     world-model baselines (unlike Stage 2D black-box RSI, which discovers sensors from scratch).
  3. Frozen Base World Model (Encounter 0 ONLY) + Unsupervised Surprise-Harvested `SwiGLU`
     `beta`-Gauge Transition Cartridges (`c1_ppot`, `c2_fast_drain`, `c3_eat`, `c4_sniper_lag2`):
     High-surprise transitions (`||s_{t+1} - s_hat||_2 > tau`) are harvested online without
     simulator oracle event masks and partitioned purely by observable latent outcome residuals
     (`delta_pray`, `delta_hp`), compiling 4 disjoint cartridges (`0` base weights mutated!),
     linked via `ld.nn` (`beta = 3.0`), with `0.00e+00` bit-exact unmount.
  4. Stochastic RNG Boss Stress Test (Boundary-Value Multi-Mode Branching `z in {mean, worst}`):
     Under heavy-tailed boss crits (`55%` miss, `20%` `0.5x` graze, `25%` `1.55x-1.95x` crit),
     post-link full-model residual variance gating (`std > 0.05`) activates upper-tail downside
     dispersion strictly on stochastic `c5_rng_unprot`, letting 2-branch Boundary-Value planning
     (`E_risk = 0.30 * E(s_mean) + 0.70 * E(s_worst)`) anticipate lethal RNG bursts!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.jepa.pde_cartridge_jepa import TransitionCartridge
from ml_research.worlds.pve_combat_sim import (
    CombatEpisodeSpec,
    ENCOUNTER_NAMES,
    ObsV3CombatSim,
)

# 7 clean primitive 600ms tick actions mapping directly to ObsV3CombatSim `(consume_op, pray_op)`:
#   0: ATTACK (keep current prayer)
#   1: ATTACK + ULT_STR (+15% dmg)
#   2: EAT FOOD (heals +0.38*max_hp, pauses attack)
#   3: SIP PPOT (restores +0.40*max_pray, keeps attacking!)
#   4: PRAY MELEE (ovh -> 1)
#   5: PRAY MISSILES (ovh -> 2)
#   6: PRAY MAGIC (ovh -> 3)
N_RS_ACTIONS = 7
RS_ACTION_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),  # 0: attack
    (0, 6),  # 1: attack + ult_str
    (1, 0),  # 2: eat
    (3, 0),  # 3: sip ppot
    (0, 1),  # 4: pray melee
    (0, 2),  # 5: pray missiles
    (0, 3),  # 6: pray magic
)

RS_LATENT_DIM = 16


@dataclass
class RSTickEnvState:
    spec: CombatEpisodeSpec
    hp: torch.Tensor
    pray: torch.Tensor
    ovh: torch.Tensor
    food: torch.Tensor
    ppot: torch.Tensor
    boss_hp: torch.Tensor
    alive: torch.Tensor
    killed: torch.Tensor
    tick: int
    prev_ranged_col: torch.Tensor  # [B] bool for rising-edge telegraph detector
    cue_lag1: torch.Tensor         # [B] float32 (1.0 if rising edge happened at t-1)
    cue_lag2: torch.Tensor         # [B] float32 (1.0 if rising edge happened at t-2 -> lands THIS tick!)


def init_rs_env(spec: CombatEpisodeSpec) -> RSTickEnvState:
    bsz = spec.max_hp.shape[0]
    dev = spec.max_hp.device
    return RSTickEnvState(
        spec=spec,
        hp=spec.init_hp.clone(),
        pray=spec.init_pray.clone(),
        ovh=spec.init_ovh.clone(),
        food=spec.init_food.clone(),
        ppot=spec.init_ppot.clone(),
        boss_hp=spec.boss_init_hp.clone(),
        alive=torch.ones(bsz, dtype=torch.bool, device=dev),
        killed=torch.zeros(bsz, dtype=torch.bool, device=dev),
        tick=0,
        prev_ranged_col=(spec.boss_style == 1),
        cue_lag1=torch.zeros(bsz, dtype=torch.float32, device=dev),
        cue_lag2=torch.zeros(bsz, dtype=torch.float32, device=dev),
    )


def observe_rs_tick(
    env: RSTickEnvState,
    sim: ObsV3CombatSim,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact native `ObsV3` `(obs_f32[B, 288], inv[B, 28], walk_grid[B, 225])` + `s_open[B, 16]`."""
    spec = env.spec
    t = env.tick
    sniper_cue_now = (spec.sniper_cue_tick == t) & env.alive & (~env.killed)
    f_t, inv_t, g_t = sim._build_tick_obs(
        hp=env.hp,
        max_hp=spec.max_hp,
        pray=env.pray,
        max_pray=spec.max_pray,
        ovh=env.ovh,
        food=env.food,
        ppot=env.ppot,
        npc_present=spec.npc_present * (~env.killed).to(torch.float32),
        boss_hp_ratio=(env.boss_hp / spec.boss_max_hp.clamp(min=1.0)).clamp(0.0, 1.0),
        boss_style=spec.boss_style,
        boss_mh_ratio=spec.boss_max_hit_ratio,
        sniper_cue_now=sniper_cue_now,
        walk_grid=spec.walk_grid,
    )
    # Encode directly from native ObsV3 columns (100% open-top, drops all 225 spurious walk_grid cols!)
    # Rising edge of col 282 distinguishes 1-tick sniper telegraph from constant ranged decoy!
    col282 = f_t[:, 282] > 0.5
    rising_cue = (col282 & (~env.prev_ranged_col)).to(torch.float32)

    hp_r = f_t[:, 268].clamp(0.0, 1.0)
    pray_r = f_t[:, 269].clamp(0.0, 1.0)
    ovh_melee = f_t[:, 20]
    ovh_miss = f_t[:, 21]
    ovh_mag = f_t[:, 22]
    boss_hp_r = f_t[:, 177].clamp(0.0, 1.0)
    boss_mh_r = f_t[:, 280].clamp(0.0, 1.5)
    has_food = (f_t[:, 40] > 0.01).to(torch.float32)
    has_ppot = (f_t[:, 43] > 0.01).to(torch.float32)
    b_melee = f_t[:, 281]
    b_mag = f_t[:, 283]
    # Exact 3-tick boss swing cadence indicator: `boss_swings` happens at `t % 3 == 1`!
    swing_now = torch.full_like(hp_r, 1.0 if (t % 3 == 1) else 0.0)
    swing_next = torch.full_like(hp_r, 1.0 if ((t + 1) % 3 == 1) else 0.0)

    s_open = torch.stack(
        [
            hp_r,            # 0
            pray_r,          # 1
            ovh_melee,       # 2
            ovh_miss,        # 3
            ovh_mag,         # 4
            boss_hp_r,       # 5
            boss_mh_r,       # 6
            has_food,        # 7
            has_ppot,        # 8
            b_melee,         # 9
            b_mag,           # 10
            rising_cue,      # 11: cue just pulsed ON at tick t (will land at t+2!)
            env.cue_lag1,    # 12: cue pulsed at t-1 (will land at t+1!)
            env.cue_lag2,    # 13: cue pulsed at t-2 (sniper bolt lands THIS tick t!)
            swing_now,       # 14: regular boss swing happens THIS tick t!
            swing_next,      # 15: regular boss swing happens NEXT tick t+1!
        ],
        dim=-1,
    )
    return f_t, inv_t, g_t, s_open


def step_rs_env(
    env: RSTickEnvState,
    sim: ObsV3CombatSim,
    action_idx: torch.Tensor,
    *,
    stochastic_rng: bool = False,
    rng: torch.Generator | None = None,
) -> tuple[RSTickEnvState, dict[str, torch.Tensor]]:
    """Advance `ObsV3CombatSim` by 1 exact 600ms game tick!"""
    spec = env.spec
    t = env.tick
    bsz = spec.max_hp.shape[0]
    dev = spec.max_hp.device

    consume_tbl = torch.tensor([m[0] for m in RS_ACTION_MAP], dtype=torch.long, device=dev)
    pray_tbl = torch.tensor([m[1] for m in RS_ACTION_MAP], dtype=torch.long, device=dev)
    consume_op = consume_tbl[action_idx]
    pray_op = pray_tbl[action_idx]

    hp = env.hp.clone()
    pray = env.pray.clone()
    ovh = env.ovh.clone()
    food = env.food.clone()
    ppot = env.ppot.clone()
    boss_hp = env.boss_hp.clone()
    alive = env.alive.clone()
    killed = env.killed.clone()

    active = alive & (~killed)
    has_pray = pray > 1e-4

    # 1. Prayer updates
    new_ovh = ovh.clone()
    new_ovh = torch.where(active & has_pray & (pray_op == 1), torch.ones_like(ovh), new_ovh)
    new_ovh = torch.where(active & has_pray & (pray_op == 2), torch.full_like(ovh, 2), new_ovh)
    new_ovh = torch.where(active & has_pray & (pray_op == 3), torch.full_like(ovh, 3), new_ovh)
    ovh = new_ovh
    ult_str_bonus = torch.where(active & has_pray & (pray_op == 6), 1.15, 1.0)

    # 2. Consume updates
    did_eat = active & (consume_op == 1) & (food >= 1.0)
    heal_amt = torch.clamp(spec.max_hp * 0.38, min=4.0)
    hp = torch.where(did_eat, torch.minimum(spec.max_hp, hp + heal_amt), hp)
    food = torch.where(did_eat, (food - 1.0).clamp(min=0.0), food)

    did_ppot = active & (consume_op == 3) & (ppot >= 1.0)
    ppot_amt = spec.max_pray * 0.40
    pray = torch.where(did_ppot, torch.minimum(spec.max_pray, pray + ppot_amt), pray)
    ppot = torch.where(did_ppot, (ppot - 1.0).clamp(min=0.0), ppot)

    # 3. Player attack
    did_attack = active & (~did_eat) & (spec.npc_present > 0.5)
    boss_hp = torch.where(did_attack, (boss_hp - ult_str_bonus).clamp(min=0.0), boss_hp)
    killed = killed | (active & (spec.npc_present > 0.5) & (boss_hp <= 0.0))

    # 4. Boss attack (exact ObsV3CombatSim physics + optional stochastic RNG damage rolls!)
    still = alive & (~killed) & (spec.npc_present > 0.5)
    sniper_lands = still & (spec.sniper_cue_tick >= 0) & (t == spec.sniper_cue_tick + sim.sniper_delay)
    sniper_hit = sniper_lands & (ovh != 2)
    sniper_dmg = torch.where(sniper_hit, spec.max_hp * 1.15, torch.zeros_like(hp))

    boss_swings = still & (~sniper_lands) & ((t % 3) == 1)
    protected = ovh == (spec.boss_style + 1)
    if stochastic_rng:
        # Realistic RuneScape heavy-tailed boss crit RNG (same ~0.54x mean, lethal ~1.85x crit tail!):
        #   55% splash/miss (0 dmg), 20% light graze (0.50x max_hit), 25% heavy crit [1.55x, 1.95x] max_hit!
        roll = torch.rand(bsz, generator=rng, device=dev)
        crit_mult = 1.55 + 0.40 * torch.rand(bsz, generator=rng, device=dev)
        dmg_mult = torch.where(
            roll < 0.55,
            torch.zeros(bsz, device=dev),
            torch.where(roll < 0.75, torch.full((bsz,), 0.50, device=dev), crit_mult),
        )
        reg_dmg = torch.where(
            boss_swings & (~protected),
            spec.boss_max_hit_ratio * spec.max_hp * dmg_mult,
            torch.zeros_like(hp),
        )
    else:
        reg_dmg = torch.where(
            boss_swings & (~protected),
            spec.boss_max_hit_ratio * spec.max_hp * 0.96,
            torch.zeros_like(hp),
        )
    hp = (hp - reg_dmg - sniper_dmg).clamp(min=0.0)

    # 5. Prayer drain
    draining = still & (ovh > 0)
    pray = torch.where(draining, (pray - spec.pray_drain_rate * spec.max_pray).clamp(min=0.0), pray)
    pray_dropped = still & (ovh > 0) & (pray <= 1e-4)
    ovh = torch.where(still & (pray <= 1e-4), torch.zeros_like(ovh), ovh)

    # 6. Death & temporal telegraph shift register
    alive = alive & (hp > 1e-4)
    sniper_cue_now = (spec.sniper_cue_tick == t) & env.alive & (~env.killed)
    col282_now = (spec.boss_style == 1) | sniper_cue_now
    rising_now = (col282_now & (~env.prev_ranged_col)).to(torch.float32)

    nxt = RSTickEnvState(
        spec=spec,
        hp=hp,
        pray=pray,
        ovh=ovh,
        food=food,
        ppot=ppot,
        boss_hp=boss_hp,
        alive=alive,
        killed=killed,
        tick=t + 1,
        prev_ranged_col=col282_now,
        cue_lag1=rising_now,
        cue_lag2=env.cue_lag1.clone(),
    )
    info = {
        "did_eat": did_eat,
        "did_ppot": did_ppot,
        "sniper_lands": sniper_lands,
        "sniper_hit": sniper_hit,
        "unprot_hit": boss_swings & (~protected),
        "pray_dropped": pray_dropped,
        "fast_drain": draining & (spec.pray_drain_rate > 0.03),
    }
    return nxt, info


# ---------------------------------------------------------------------------
# Frozen-Core 274bot Tick-World JEPA Predictor + SwiGLU beta-Gauge Cartridges
# ---------------------------------------------------------------------------


def _build_rs_trigger_u(s: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Open-top quadratic-aware transition trigger vector for 600ms RS combat mechanics!

    Includes explicit physical boundary interactions (e.g., `unprot_swing`, `sniper_unprot`,
    `eat_with_food`, `ppot_with_pot`, `low_pray_draining`) so a single closed-form linear
    Ridge `SwiGLU` hardware gate can fire crisply on sharp combat state-machine transitions!
    """
    B = s.shape[0]
    a_oh = F.one_hot(action.long(), num_classes=N_RS_ACTIONS).to(s.dtype)  # [B, 7]

    # Effective overhead AFTER this tick's prayer action (action 4->melee, 5->miss, 6->mag)
    has_p = (s[:, 1] > 0.005).to(s.dtype)
    ov_melee = torch.where((action == 4) & (has_p > 0.5), torch.ones_like(s[:, 2]),
               torch.where(((action == 5) | (action == 6)) & (has_p > 0.5), torch.zeros_like(s[:, 2]), s[:, 2]))
    ov_miss = torch.where((action == 5) & (has_p > 0.5), torch.ones_like(s[:, 3]),
              torch.where(((action == 4) | (action == 6)) & (has_p > 0.5), torch.zeros_like(s[:, 3]), s[:, 3]))
    ov_mag = torch.where((action == 6) & (has_p > 0.5), torch.ones_like(s[:, 4]),
             torch.where(((action == 4) | (action == 5)) & (has_p > 0.5), torch.zeros_like(s[:, 4]), s[:, 4]))
    any_ov = (ov_melee + ov_miss + ov_mag).clamp(0.0, 1.0)

    # Boss style match check (exact protection logic!)
    b_ranged = (1.0 - s[:, 9] - s[:, 10]).clamp(0.0, 1.0)
    prot_match = (ov_melee * s[:, 9] + ov_miss * b_ranged + ov_mag * s[:, 10]).clamp(0.0, 1.0)
    unprot_swing = s[:, 14] * (1.0 - prot_match) * (1.0 - s[:, 13])  # regular unprotected boss hit!
    unprot_dmg_est = unprot_swing * s[:, 6]
    sniper_unprot = s[:, 13] * (1.0 - ov_miss)                       # lethal lag=2 sniper hit!
    eat_valid = a_oh[:, 2] * s[:, 7]
    ppot_valid = a_oh[:, 3] * s[:, 8]
    fast_drain_sig = any_ov * (s[:, 6] > 0.55).to(s.dtype) * (1.0 - ppot_valid)
    will_drop_pray = any_ov * (s[:, 1] < 0.08).to(s.dtype) * (1.0 - ppot_valid)

    inter = torch.stack(
        [
            ov_melee, ov_miss, ov_mag, prot_match,
            unprot_swing, unprot_dmg_est, sniper_unprot,
            eat_valid, ppot_valid, fast_drain_sig, will_drop_pray,
        ],
        dim=-1,
    )  # [B, 11]
    ones = torch.ones((B, 1), dtype=s.dtype, device=s.device)
    return torch.cat([s, a_oh, inter, ones], dim=-1)  # [B, 16 + 7 + 11 + 1 = 35]


class RS274TickJEPA(nn.Module):
    """Frozen-Core 274bot 600ms Tick-World JEPA + Vacant SwiGLU beta-Gauge Mechanic Bank.

    Predicts BOTH:
      - Mean next open-top latent `s_next_mean` (for standard deterministic & expected planning),
      - Optional Boundary-Value Worst-Case Spike Delta `sigma_risk` (for stochastic RNG bosses!).
    """

    def __init__(self, hidden: int = 48, n_vacant_slots: int = 24) -> None:
        super().__init__()
        self.s_dim = RS_LATENT_DIM
        self.u_dim = RS_LATENT_DIM + N_RS_ACTIONS + 11 + 1  # 35
        self.n_vacant_slots = n_vacant_slots

        # Smooth base combat dynamics (trained ONLY on Encounter 0 `normal_melee_boss`, then FROZEN!)
        self.smooth_net = nn.Sequential(
            nn.Linear(self.u_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),  # predicts delta on the 6 dynamic physical channels `[hp, pray, ov1, ov2, ov3, boss_hp]`
        )

        # Disjoint vacant SwiGLU beta-Gauge transition cartridge bank (predicts residual on dynamic channels `[0..5]`!)
        self.register_buffer("W_gate", torch.zeros(n_vacant_slots, self.u_dim, dtype=torch.float32))
        self.register_buffer("W_up", torch.zeros(n_vacant_slots, self.u_dim, dtype=torch.float32))
        self.register_buffer("W_down", torch.zeros(n_vacant_slots, 6, dtype=torch.float32))
        # Boundary-Value risk-branch dispersion weight (optional worst-case RNG spike magnitude on HP!)
        self.register_buffer("W_risk_down", torch.zeros(n_vacant_slots, dtype=torch.float32))
        self.occupied = np.zeros(n_vacant_slots, dtype=bool)

    @staticmethod
    def _advance_deterministic_clocks(s: torch.Tensor, dyn_next: torch.Tensor) -> torch.Tensor:
        """Advance exact deterministic clock/shift channels (`cue_lag`, `swing_phase`) while taking
        learned+cartridge physical dynamics on `[hp, pray, ov_melee, ov_miss, ov_mag, boss_hp]`."""
        out = s.clone()
        out[:, 0] = dyn_next[:, 0].clamp(0.0, 1.0)
        out[:, 1] = dyn_next[:, 1].clamp(0.0, 1.0)
        out[:, 2:5] = dyn_next[:, 2:5].clamp(0.0, 1.0)
        out[:, 5] = dyn_next[:, 5].clamp(0.0, 1.0)
        # Deterministic 1-tick shift of telegraph register (cue_now -> lag1 -> lag2)
        out[:, 13] = s[:, 12]
        out[:, 12] = s[:, 11]
        out[:, 11] = 0.0  # no phantom future cues invented mid-imagination
        # Deterministic 3-tick swing clock advance: (swing_now, swing_next) -> (swing_next, 1 - swing_now - swing_next)
        out[:, 14] = s[:, 15]
        out[:, 15] = (1.0 - s[:, 14] - s[:, 15]).clamp(0.0, 1.0)
        return out

    def predict_base_dyn(self, s: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        u = _build_rs_trigger_u(s, action)
        return s[:, :6] + self.smooth_net(u)

    def forward(
        self,
        s: torch.Tensor,
        action: torch.Tensor,
        *,
        branch: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = _build_rs_trigger_u(s, action)
        dyn_base = s[:, :6] + self.smooth_net(u)
        g = F.silu(u @ self.W_gate.T)
        up = u @ self.W_up.T
        h_slot = g * up
        delta = h_slot @ self.W_down  # [B, 6]
        if branch == "worst":
            # Boundary-Value worst-case RNG spike branch subtracts learned dispersion from HP (col 0)!
            risk_hp = F.relu(h_slot @ self.W_risk_down)  # [B]
            delta = delta.clone()
            delta[:, 0] = delta[:, 0] - risk_hp
        s_next = self._advance_deterministic_clocks(s, dyn_base + delta)
        return s_next, delta

    def freeze_smooth_core(self) -> None:
        for p in self.smooth_net.parameters():
            p.requires_grad_(False)

    def mount_cartridge(self, cart: TransitionCartridge, risk_down: np.ndarray | None = None, *, sign: float = 1.0) -> None:
        idx = torch.tensor(cart.slot_indices, dtype=torch.long)
        if sign > 0:
            self.W_gate[idx] = torch.tensor(cart.w_gate, dtype=torch.float32)
            self.W_up[idx] = torch.tensor(cart.w_up, dtype=torch.float32)
            self.W_down[idx] = torch.tensor(cart.w_down, dtype=torch.float32)
            if risk_down is not None:
                self.W_risk_down[idx] = torch.tensor(risk_down, dtype=torch.float32)
        else:
            self.W_gate[idx] = 0.0
            self.W_up[idx] = 0.0
            self.W_down[idx] = 0.0
            self.W_risk_down[idx] = 0.0

    def unmount_all(self) -> None:
        self.W_gate.zero_()
        self.W_up.zero_()
        self.W_down.zero_()
        self.W_risk_down.zero_()


def compile_rs_cartridge(
    model: RS274TickJEPA,
    s_exc: torch.Tensor,
    a_exc: torch.Tensor,
    s_next_exc: torch.Tensor,
    s_base: torch.Tensor,
    a_base: torch.Tensor,
    *,
    name: str,
    k_slots: int = 4,
    gate_ridge_lam: float = 0.05,
    z_pos: float = 2.4,
    z_neg: float = -2.4,
    steps: int = 200,
    lr: float = 3.0e-2,
    seed: int = 42,
) -> tuple[TransitionCartridge, np.ndarray]:
    """Compile ONE unseen 274bot combat mechanic into `k_slots` disjoint vacant SwiGLU slots (`0` base mutated!)."""
    free = np.where(~model.occupied)[0]
    if len(free) < k_slots:
        raise RuntimeError(f"Not enough vacant RS-JEPA slots ({len(free)} < {k_slots})")
    chosen = free[:k_slots].astype(np.int32)
    model.occupied[chosen] = True

    model.eval()
    with torch.no_grad():
        dyn_base_exc = model.predict_base_dyn(s_exc, a_exc)
        target_delta = s_next_exc[:, :6] - dyn_base_exc  # [N, 6]
        u_exc = _build_rs_trigger_u(s_exc, a_exc)
        u_base = _build_rs_trigger_u(s_base, a_base)

    U_pos = u_exc.numpy().astype(np.float64)
    U_neg = u_base.numpy().astype(np.float64)
    D = U_pos.shape[1]
    mu_pos = U_pos.mean(axis=0)
    C_pos = (U_pos.T @ U_pos) / float(len(U_pos))
    mu_neg = U_neg.mean(axis=0)
    C_neg = (U_neg.T @ U_neg) / float(len(U_neg))

    H = C_pos + C_neg + gate_ridge_lam * np.eye(D)
    rhs = z_pos * mu_pos + z_neg * mu_neg
    w_gate_1d = np.linalg.solve(H, rhs).astype(np.float32)
    z_p = np.clip(U_pos @ w_gate_1d.astype(np.float64), -20.0, 20.0)
    open_mean = float(np.mean(z_p / (1.0 + np.exp(-z_p))))
    w_gate_mat = np.broadcast_to(w_gate_1d[None, :], (k_slots, D)).copy()

    torch.manual_seed(seed)
    wg_t = torch.tensor(w_gate_mat, dtype=torch.float32)
    wu = nn.Parameter(torch.randn(k_slots, D) * (0.25 / np.sqrt(D)))
    wd = nn.Parameter(torch.zeros(k_slots, 6))
    g_exc = F.silu(u_exc @ wg_t.T)
    g_base = F.silu(u_base @ wg_t.T)

    opt = torch.optim.AdamW([wu, wd], lr=lr, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred_exc = (g_exc * (u_exc @ wu.T)) @ wd
        pred_base = (g_base * (u_base @ wu.T)) @ wd
        loss = F.mse_loss(pred_exc, target_delta) + 2.0 * torch.mean(pred_base * pred_base)
        loss.backward()
        opt.step()

    # Compute raw risk_down placeholder (re-fitted cleanly post-link via `fit_cartridge_risk_down`!)
    w_risk = np.zeros(k_slots, dtype=np.float32)

    cart = TransitionCartridge(
        name=name,
        slot_indices=chosen,
        w_gate=w_gate_mat,
        w_up=wu.detach().numpy().astype(np.float32),
        w_down=wd.detach().numpy().astype(np.float32),
        mu_pos=mu_pos,
        C_pos=C_pos,
        open_mean=open_mean,
        trainable_params=k_slots * (D + 6),
    )
    return cart, w_risk


@torch.no_grad()
def fit_cartridge_risk_down(
    model: RS274TickJEPA,
    cart: TransitionCartridge,
    s_exc: torch.Tensor,
    a_exc: torch.Tensor,
    s_next_exc: torch.Tensor,
    *,
    var_threshold: float = 0.05,
) -> np.ndarray:
    """Fit post-link Boundary-Value upper-tail HP downside dispersion strictly on genuinely
    stochastic cartridges (`std(downside_err) > var_threshold`), evaluating mean residuals
    through the FULL mounted model so additive cartridges never get blamed for sibling RNG."""
    k_slots = len(cart.slot_indices)
    u_exc = _build_rs_trigger_u(s_exc, a_exc)
    wg = torch.tensor(cart.w_gate, dtype=torch.float32)
    wu = torch.tensor(cart.w_up, dtype=torch.float32)

    h_slot = F.silu(u_exc @ wg.T) * (u_exc @ wu.T)  # [N, k_slots]
    pred_hp_next = model(s_exc, a_exc, branch="mean")[0][:, 0]
    downside_err = F.relu(pred_hp_next - s_next_exc[:, 0])  # >0 when reality hit HARDER than mean!
    if float(downside_err.std().item()) < var_threshold:
        return np.zeros(k_slots, dtype=np.float32)
    q75 = torch.quantile(downside_err, 0.75)
    tail_mask = downside_err >= torch.clamp(q75, min=var_threshold)
    if int(tail_mask.sum().item()) < max(8, k_slots):
        return np.zeros(k_slots, dtype=np.float32)
    Hs = h_slot[tail_mask].numpy().astype(np.float64)
    ds = downside_err[tail_mask].numpy().astype(np.float64)
    return np.linalg.solve(Hs.T @ Hs + 0.05 * np.eye(k_slots), Hs.T @ ds).astype(np.float32)


def link_rs_cartridges(
    cartridges: list[TransitionCartridge],
    s_base: torch.Tensor,
    a_base: torch.Tensor,
    *,
    beta: float = 3.0,
    ridge_lam: float = 0.05,
    z_neg: float = -2.6,
) -> list[TransitionCartridge]:
    """Zero-SGD Closed-Form Cartridge Linker (`ld.nn`) + Exact SwiGLU beta-Gauge for 274bot JEPA!"""
    with torch.no_grad():
        U_base = _build_rs_trigger_u(s_base, a_base).numpy().astype(np.float64)
    mu_base = U_base.mean(axis=0)
    C_base = (U_base.T @ U_base) / float(len(U_base))
    D = U_base.shape[1]

    linked: list[TransitionCartridge] = []
    K = len(cartridges)
    for i, ci in enumerate(cartridges):
        if K > 1:
            mu_sib = np.mean([cj.mu_pos for j, cj in enumerate(cartridges) if j != i], axis=0)
            C_sib = np.mean([cj.C_pos for j, cj in enumerate(cartridges) if j != i], axis=0)
            w_pos, w_sib, w_base = 1.0, 0.50, 0.50
            H = w_pos * ci.C_pos + w_sib * C_sib + w_base * C_base + ridge_lam * np.eye(D)
            rhs = w_pos * ci.open_mean * ci.mu_pos + z_neg * (w_sib * mu_sib + w_base * mu_base)
        else:
            H = ci.C_pos + C_base + ridge_lam * np.eye(D)
            rhs = ci.open_mean * ci.mu_pos + z_neg * mu_base

        w_1d = np.linalg.solve(H, rhs)
        cur_pos = float(ci.mu_pos @ w_1d)
        if cur_pos > 1e-4:
            w_1d = w_1d * (ci.open_mean / cur_pos)
        k_s = len(ci.slot_indices)
        wg_new = np.broadcast_to((w_1d * beta).astype(np.float32)[None, :], (k_s, D)).copy()
        wu_new = (ci.w_up / float(beta)).astype(np.float32)
        linked.append(
            TransitionCartridge(
                name=ci.name,
                slot_indices=ci.slot_indices.copy(),
                w_gate=wg_new,
                w_up=wu_new,
                w_down=ci.w_down.copy(),
                mu_pos=ci.mu_pos.copy(),
                C_pos=ci.C_pos.copy(),
                open_mean=ci.open_mean,
                trainable_params=ci.trainable_params,
            )
        )
    return linked


# ---------------------------------------------------------------------------
# Pure Latent-Space Combat MPC Planner (Zero RL Policy Weights!)
# ---------------------------------------------------------------------------


def rs_combat_energy(s: torch.Tensor) -> torch.Tensor:
    """Open-top combat survival + DPS energy directly on 16D latent `s` (lower = better!)."""
    hp = s[:, 0]
    pray = s[:, 1]
    boss_hp = s[:, 5]
    has_ppot = s[:, 8]

    # Sharp survival barrier if HP hits <= 0.04, gentle safety cushion below boss max hit
    death_pen = torch.where(hp <= 0.04, torch.full_like(hp, 40.0), torch.zeros_like(hp))
    low_hp_pen = F.relu(0.30 - hp) * 6.0
    # Prayer drop risk penalty when player has ppots & relies on protection
    low_pray_pen = has_ppot * F.relu(0.18 - pray) * 4.5
    kill_bonus = torch.where((boss_hp <= 0.02) & (hp > 0.04), torch.full_like(hp, -6.0), torch.zeros_like(hp))
    return 4.0 * boss_hp - 1.2 * hp + death_pen + low_hp_pen + low_pray_pen + kill_bonus


@torch.no_grad()
def plan_rs_latent_mpc(
    predict_fn,
    s0: torch.Tensor,
    *,
    horizon: int = 3,
    beam_width: int = 21,
    risk_averse_bv: bool = False,
    predict_worst_fn=None,
) -> torch.Tensor:
    """Vectorized pure latent-space MPC over 7 primitive 600ms RS combat actions (ZERO policy weights!).

    When `risk_averse_bv=True` and `predict_worst_fn` is provided, evaluates BOTH the expected
    latent branch `s_mean` AND the Boundary-Value worst-case RNG spike branch `s_worst`, planning
    against `0.30 * E(s_mean) + 0.70 * E(s_worst)`!
    """
    B = s0.shape[0]
    dev = s0.device
    chosen = torch.zeros(B, dtype=torch.long, device=dev)

    # Beam search across batch cleanly!
    cur_s = s0.unsqueeze(1)  # [B, 1, 16]
    first_act = torch.full((B, 1), -1, dtype=torch.long, device=dev)
    cum_energy = torch.zeros((B, 1), dtype=torch.float32, device=dev)
    dead_mask = torch.zeros((B, 1), dtype=torch.bool, device=dev)

    for t in range(horizon):
        M = cur_s.shape[1]
        s_flat = cur_s.repeat_interleave(N_RS_ACTIONS, dim=1).reshape(B * M * N_RS_ACTIONS, RS_LATENT_DIM)
        acts = torch.arange(N_RS_ACTIONS, dtype=torch.long, device=dev).repeat(B * M)
        fa_rep = first_act.repeat_interleave(N_RS_ACTIONS, dim=1)
        a_grid = torch.arange(N_RS_ACTIONS, dtype=torch.long, device=dev).view(1, 1, N_RS_ACTIONS).expand(B, M, -1).reshape(B, M * N_RS_ACTIONS)
        fa_next = torch.where(fa_rep < 0, a_grid, fa_rep)

        s_next_m = predict_fn(s_flat, acts).view(B, M * N_RS_ACTIONS, RS_LATENT_DIM)
        e_m = rs_combat_energy(s_next_m.reshape(-1, RS_LATENT_DIM)).view(B, M * N_RS_ACTIONS)

        if risk_averse_bv and predict_worst_fn is not None:
            s_next_w = predict_worst_fn(s_flat, acts).view(B, M * N_RS_ACTIONS, RS_LATENT_DIM)
            e_w = rs_combat_energy(s_next_w.reshape(-1, RS_LATENT_DIM)).view(B, M * N_RS_ACTIONS)
            step_e = 0.30 * e_m + 0.70 * e_w
            died_now = (s_next_m[..., 0] <= 0.04) | (s_next_w[..., 0] <= 0.04)
        else:
            step_e = e_m
            died_now = s_next_m[..., 0] <= 0.04

        # Mild action tie-breaker so we don't spam pointless eats/ppots/prayers when healthy!
        s_cur_rep = cur_s.repeat_interleave(N_RS_ACTIONS, dim=1)
        spam_pen = torch.where((a_grid == 2) & (s_cur_rep[..., 0] > 0.78), 0.45, 0.0)
        spam_pen = spam_pen + torch.where((a_grid == 3) & ((s_cur_rep[..., 1] > 0.78) | (s_cur_rep[..., 8] < 0.5)), 0.45, 0.0)

        prev_dead = dead_mask.repeat_interleave(N_RS_ACTIONS, dim=1)
        now_dead = prev_dead | died_now
        prev_cum = cum_energy.repeat_interleave(N_RS_ACTIONS, dim=1)
        # Discount future slightly less than immediate survival
        total_e = prev_cum + torch.where(prev_dead, torch.full_like(step_e, 40.0), step_e + spam_pen)

        k_keep = min(beam_width, M * N_RS_ACTIONS)
        top_idx = torch.topk(-total_e, k=k_keep, dim=1).indices  # [B, k_keep]
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        cur_s = s_next_m[b_idx, top_idx]
        first_act = fa_next[b_idx, top_idx]
        cum_energy = total_e[b_idx, top_idx]
        dead_mask = now_dead[b_idx, top_idx]

    best_i = torch.argmin(cum_energy, dim=1)
    chosen = first_act[torch.arange(B, device=dev), best_i]
    return chosen


class MonolithicRSWorldModel(nn.Module):
    """Same 16D open-top RS state & trigger features, but monolithic MLP fine-tuned sequentially!"""

    def __init__(self, hidden: int = 96) -> None:
        super().__init__()
        self.u_dim = RS_LATENT_DIM + N_RS_ACTIONS + 11 + 1
        self.net = nn.Sequential(
            nn.Linear(self.u_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )

    def forward(self, s: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        u = _build_rs_trigger_u(s, action)
        return RS274TickJEPA._advance_deterministic_clocks(s, s[:, :6] + self.net(u))
