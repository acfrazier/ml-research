"""Stage 8B (Door B) Hybrid Benchmark World:
Smooth 2D Boundary-Value Spatial Physics + 4 Sharp Discrete Non-Smooth Tactical Exceptions!

Combines:
  1. Smooth Global 2D Spatial Arena (`8 x 8` grid):
       - Signed unit/threat field `U in {-1, 0, +1}^{8x8}` (allies `+1`, hostiles `-1`)
       - Wall / safe-spot boundary mask `W in {0, 1}^{8x8}` (`chi_bc` boundaries!)
       - Real 8-direction wall-blocked line-of-sight mobility fields (`los_me`, `los_opp`)
       - True smooth tactical value `V_base`: reflective Neumann safe-spot stability, absorbing
         Dirichlet interior exposure, Four-Leaf Clover flank tension, and LOS mobility differential!
  2. 16-Dim Discrete/Continuous Telemetry Vector `z in R^16` (HP, prayer, venom, boss aggro,
     sniper animation cue, spec bar, supplies + noisy distractors) driving 4 sharp, non-smooth
     discrete exception overrides (impossible for any smooth spatial PDE alone!):
       - `E1` (Prayer Emergency):    `prayer < 0.22 & has_ppot > 0.5 & boss_aggro > 0.3` -> `-0.72`
       - `E2` (Adversarial Sibling — Low-HP Venom Panic, shares `boss_aggro` + low-resource!):
                                     `hp < 0.25 & has_food > 0.5 & boss_aggro > 0.3` -> `+0.68`
       - `E3` (Cross-Modal Spatial+Discrete — Telegraphed Sniper Wall-Peek Counter):
                                     `sniper_cue > 0.65 & spatial_shield < 0.30` -> `-0.75`
       - `E4` (All-In Spec Finish):  `boss_hp < 0.18 & spec_bar > 0.70 & prayer > 0.40` -> `+0.70`
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml_research.analytical_pde.operators import AnalyticalD4Operators, build_d4_grid_operators


_DIRS8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# Telemetry indices (0..7 meaningful tactical sensors, 8..15 correlated/random distractors!)
IDX_PRAYER = 0
IDX_HAS_PPOT = 1
IDX_BOSS_AGGRO = 2
IDX_HP = 3
IDX_HAS_FOOD = 4
IDX_SNIPER_CUE = 5
IDX_BOSS_HP = 6
IDX_SPEC_BAR = 7


def _raycast_los_fields(units: np.ndarray, walls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute wall-blocked 8-direction line-of-sight reach maps for allies (+1) and hostiles (-1)."""
    los_me = np.zeros((8, 8), dtype=np.float32)
    los_opp = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            u = units[r, c]
            if u == 0:
                continue
            target = los_me if u > 0 else los_opp
            for dr, dc in _DIRS8:
                nr, nc = r + dr, c + dc
                step = 1
                while 0 <= nr < 8 and 0 <= nc < 8:
                    if walls[nr, nc] > 0.5:
                        break
                    target[nr, nc] += 1.0 / float(step)
                    if units[nr, nc] != 0:
                        break
                    nr += dr
                    nc += dc
                    step += 1
    return np.tanh(los_me * 0.5), np.tanh(los_opp * 0.5)


def _eval_smooth_spatial_physics(
    units: np.ndarray,
    walls: np.ndarray,
    los_me: np.ndarray,
    los_opp: np.ndarray,
    ops: AnalyticalD4Operators,
) -> tuple[float, float]:
    """Exact ground-truth smooth Boundary-Value PDE tactical value + spatial wall-shield score."""
    u = units.ravel().astype(np.float64)
    w = walls.ravel().astype(np.float64)
    lm = los_me.ravel().astype(np.float64)
    lo = los_opp.ravel().astype(np.float64)

    # Reflective Neumann stability field (corners & wall-adjacent allies strongly stabilized!)
    g_neum = ops.g_neum_raw
    g_dir = ops.g_dir_raw
    idx_clov = ops.names.index("uv_clover")
    q_clov = ops.stack[idx_clov].astype(np.float64)

    u_neum = g_neum @ u
    w_neum = g_neum @ w
    u_dir = g_dir @ u
    # Allies shielded near reflective corners/walls gain stability; interior hostiles exert Dirichlet pressure
    shield_field = (u * (0.4 + 0.9 * w_neum)).mean()
    corner_stab = float(np.mean(u_neum * (0.5 + np.abs(u))))
    interior_press = float(np.mean(u_dir * (1.0 - 0.5 * w)))
    flank_tension = float(np.mean((q_clov @ u) * (lm - lo)))
    mob_diff = float(np.mean(lm - lo))

    raw = 2.6 * corner_stab + 1.8 * shield_field + 1.5 * interior_press + 1.4 * mob_diff + 1.1 * flank_tension
    v_base = float(np.tanh(raw * 0.95))

    # Scalar spatial shield score in [0, 1] used by cross-modal exception E3 (high if allies hug walls/corners)
    ally_mask = (u > 0).astype(np.float64)
    wall_adj = (ops.a_orth_raw @ w) + (np.diag(ops.lap_neum) <= 2.5).astype(np.float64)
    spatial_shield = float(np.sum(ally_mask * (wall_adj > 0.5)) / max(np.sum(ally_mask), 1.0))
    return v_base, spatial_shield


@dataclass
class TacticalHybridBatch:
    x3: np.ndarray            # float32 [N, 3, 8, 8] = (units_minus_wall_hint, los_me, los_opp)
    walls: np.ndarray         # float32 [N, 1, 8, 8]
    telemetry: np.ndarray     # float32 [N, 16]
    v_base: np.ndarray        # float32 [N] pure smooth spatial value
    v_true: np.ndarray        # float32 [N] base + active discrete exception override
    exc_id: np.ndarray        # int32   [N] 0 = pure base, 1..4 = exception E1..E4


def _sample_single_state(
    rng: np.random.Generator,
    ops: AnalyticalD4Operators,
    force_exc: int = 0,  # 0 = strictly base (no exception fires!), 1..4 = strictly exception k!
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    # 1. Sample 8x8 spatial arena (walls + allies + hostiles)
    walls = np.zeros((8, 8), dtype=np.float32)
    n_walls = int(rng.integers(4, 10))
    for _ in range(n_walls):
        walls[int(rng.integers(0, 8)), int(rng.integers(0, 8))] = 1.0

    units = np.zeros((8, 8), dtype=np.float32)
    free = np.argwhere(walls < 0.5)
    rng.shuffle(free)
    n_allies = int(rng.integers(5, 13))
    n_hostiles = int(rng.integers(5, 13))
    for r, c in free[:n_allies]:
        units[r, c] = 1.0
    for r, c in free[n_allies : n_allies + n_hostiles]:
        units[r, c] = -1.0

    los_me, los_opp = _raycast_los_fields(units, walls)
    v_base, spatial_shield = _eval_smooth_spatial_physics(units, walls, los_me, los_opp, ops)

    # 2. Sample 16-dim telemetry cleanly obeying `force_exc` (strictly disjoint regimes!)
    z = rng.uniform(0.0, 1.0, size=16).astype(np.float32)
    # Add correlated distractors in z[8..15] to make naive dense models prone to spurious shortcuts!
    z[8] = np.clip(z[IDX_BOSS_AGGRO] * 0.7 + rng.normal(0.15, 0.12), 0.0, 1.0)
    z[9] = np.clip(1.0 - z[IDX_PRAYER] * 0.6 + rng.normal(0.0, 0.15), 0.0, 1.0)
    z[10] = np.clip(1.0 - z[IDX_HP] * 0.6 + rng.normal(0.0, 0.15), 0.0, 1.0)

    def _clear_all_triggers(vec: np.ndarray) -> None:
        vec[IDX_PRAYER] = float(rng.uniform(0.35, 0.95))
        vec[IDX_HP] = float(rng.uniform(0.38, 0.98))
        vec[IDX_SNIPER_CUE] = float(rng.uniform(0.0, 0.45))
        vec[IDX_BOSS_HP] = float(rng.uniform(0.30, 0.95))
        vec[IDX_BOSS_AGGRO] = float(rng.uniform(0.0, 0.95))
        vec[IDX_HAS_PPOT] = float(rng.choice([0.0, 1.0]))
        vec[IDX_HAS_FOOD] = float(rng.choice([0.0, 1.0]))
        vec[IDX_SPEC_BAR] = float(rng.uniform(0.0, 0.95))

    _clear_all_triggers(z)
    v_true = v_base

    if force_exc == 1:
        # E1: Prayer-Drain Emergency Override (shares boss_aggro > 0.3 & low-resource tension with E2!)
        z[IDX_PRAYER] = float(rng.uniform(0.02, 0.20))
        z[IDX_HAS_PPOT] = 1.0
        z[IDX_BOSS_AGGRO] = float(rng.uniform(0.40, 0.98))
        z[IDX_HP] = float(rng.uniform(0.35, 0.85))  # strictly NOT E2!
        v_true = float(np.clip(v_base * 0.20 - 0.72, -0.98, 0.98))
    elif force_exc == 2:
        # E2: Adversarial Sibling — Low-HP Venom Panic (shares boss_aggro > 0.3 with E1!)
        z[IDX_HP] = float(rng.uniform(0.02, 0.22))
        z[IDX_HAS_FOOD] = 1.0
        z[IDX_BOSS_AGGRO] = float(rng.uniform(0.40, 0.98))
        z[IDX_PRAYER] = float(rng.uniform(0.35, 0.85))  # strictly NOT E1!
        v_true = float(np.clip(v_base * 0.20 + 0.68, -0.98, 0.98))
    elif force_exc == 3:
        # E3: Cross-Modal Spatial + Discrete — Telegraphed Sniper when unshielded!
        # Ensure low spatial_shield if needed by clearing wall-adjacent allies rarely
        if spatial_shield >= 0.30:
            # Move allies slightly toward center so board genuinely lacks wall shield!
            walls[:] = 0.0
            units[:] = 0.0
            center = [(r, c) for r in range(2, 6) for c in range(2, 6)]
            rng.shuffle(center)
            for r, c in center[:6]:
                units[r, c] = 1.0
            for r, c in center[6:12]:
                units[r, c] = -1.0
            los_me, los_opp = _raycast_los_fields(units, walls)
            v_base, spatial_shield = _eval_smooth_spatial_physics(units, walls, los_me, los_opp, ops)
        z[IDX_SNIPER_CUE] = float(rng.uniform(0.70, 0.99))
        v_true = float(np.clip(v_base * 0.15 - 0.75, -0.98, 0.98))
    elif force_exc == 4:
        # E4: All-In Spec Finish Window
        z[IDX_BOSS_HP] = float(rng.uniform(0.02, 0.16))
        z[IDX_SPEC_BAR] = float(rng.uniform(0.74, 0.99))
        z[IDX_PRAYER] = float(rng.uniform(0.45, 0.95))
        v_true = float(np.clip(v_base * 0.20 + 0.70, -0.98, 0.98))

    # Refresh correlated distractors cleanly
    z[8] = np.clip(z[IDX_BOSS_AGGRO] * 0.7 + rng.normal(0.15, 0.10), 0.0, 1.0)
    z[9] = np.clip(1.0 - z[IDX_PRAYER] * 0.6 + rng.normal(0.0, 0.12), 0.0, 1.0)
    z[10] = np.clip(1.0 - z[IDX_HP] * 0.6 + rng.normal(0.0, 0.12), 0.0, 1.0)

    # Encode 3-channel spatial input `[units, los_me, los_opp]` + `walls` channel
    x3 = np.stack([units, los_me, los_opp], axis=0).astype(np.float32)
    return x3, walls[None, :, :].astype(np.float32), z, v_base, v_true, force_exc


def generate_tactical_batch(
    n_samples: int,
    *,
    force_exc: int = 0,
    ops: AnalyticalD4Operators | None = None,
    seed: int = 42,
) -> TacticalHybridBatch:
    ops = ops or build_d4_grid_operators(8)
    rng = np.random.default_rng(seed)
    x3s, ws, zs, vbs, vts, eids = [], [], [], [], [], []
    for _ in range(n_samples):
        x3, w, z, vb, vt, eid = _sample_single_state(rng, ops, force_exc=force_exc)
        x3s.append(x3)
        ws.append(w)
        zs.append(z)
        vbs.append(vb)
        vts.append(vt)
        eids.append(eid)
    return TacticalHybridBatch(
        x3=np.stack(x3s, axis=0),
        walls=np.stack(ws, axis=0),
        telemetry=np.stack(zs, axis=0),
        v_base=np.array(vbs, dtype=np.float32),
        v_true=np.array(vts, dtype=np.float32),
        exc_id=np.array(eids, dtype=np.int32),
    )
