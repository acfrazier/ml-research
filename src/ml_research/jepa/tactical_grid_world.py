"""Stage 10A (Door 1): 2D RuneScape-Like Tactical Tile Grid World for JEPA World-Model Proof.

Combines:
  - Smooth 2D spatial kinematics on an `8x8` tile grid (walls, player, goal, patrolling AoE hazard),
  - Sharp discontinuous discrete state-machine mechanics (the exact structure that breaks smooth JEPAs):
      * M1 (`portal`):  Stepping onto the rune portal `(1, 1)` instantaneously teleports to `(6, 6)`!
      * M2 (`trap`):    Stepping onto the lava/poison trap `(3, 4)` deals sharp `-0.38` HP damage
                        (unless player holds the shrine ward buff!).
      * M3 (`shrine`):  Stepping onto the prayer/supply shrine `(5, 2)` restores `+0.35` HP & `+0.40`
                        energy and activates the ward buff (`buff = 1.0`).
      * M4 (`surge_pad` — HELD OUT for Online Surprise-Triggered Self-Repair!):
                        Stepping onto the hidden agility shortcut `(1, 6)` teleports straight to
                        `(6, 1)` AND restores `+0.25` energy!
  - `16` stochastic flickering background distractor channels (ambient wind/water/NPC chatter)
    that carry ZERO causal signal — penalizing pixel/state reconstruction models!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

N_ACTIONS = 5  # 0: STAY, 1: UP (-r), 2: DOWN (+r), 3: LEFT (-c), 4: RIGHT (+c)
ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

# Fixed iconic landmark coordinates on the 8x8 tile grid (like RuneScape altars/portals/traps!)
PORTAL_SRC = (1, 1)
PORTAL_DST = (6, 6)
TRAP_POS = (3, 4)
SHRINE_POS = (5, 2)
SURGE_SRC = (1, 6)   # M4: held-out online mechanic!
SURGE_DST = (6, 1)

# Clean obstacle cross-walls creating real routing trade-offs (portal / surge shortcuts!)
STATIC_WALLS: tuple[tuple[int, int], ...] = (
    (2, 3), (3, 3), (4, 3), (5, 3),
    (3, 5), (4, 5),
)


@dataclass
class TacticalGridState:
    pos: np.ndarray        # [B, 2] int32 (row, col)
    goal: np.ndarray       # [B, 2] int32 (row, col)
    hazard: np.ndarray     # [B, 2] int32 patrolling AoE center
    hp: np.ndarray         # [B] float32 in [0, 1]
    energy: np.ndarray     # [B] float32 in [0, 1]
    buff: np.ndarray       # [B] float32 in {0, 1}
    step_idx: np.ndarray   # [B] int32
    distractor: np.ndarray # [B, 16] float32 stochastic background noise


class TacticalGridWorld:
    """Fast vectorized 8x8 tile-grid world with smooth spatial physics + discrete rule jumps."""

    def __init__(
        self,
        grid_size: int = 8,
        distractor_dim: int = 16,
        enable_m1_portal: bool = True,
        enable_m2_trap: bool = True,
        enable_m3_shrine: bool = True,
        enable_m4_surge: bool = False,
    ) -> None:
        self.grid_size = grid_size
        self.distractor_dim = distractor_dim
        self.enable_m1_portal = enable_m1_portal
        self.enable_m2_trap = enable_m2_trap
        self.enable_m3_shrine = enable_m3_shrine
        self.enable_m4_surge = enable_m4_surge

        self.wall_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        for r, c in STATIC_WALLS:
            self.wall_grid[r, c] = 1.0
        self.free_cells = [
            (r, c)
            for r in range(grid_size)
            for c in range(grid_size)
            if self.wall_grid[r, c] == 0.0
        ]

    def sample_states(
        self,
        batch_size: int,
        *,
        seed: int = 0,
        focus_mechanic: str | None = None,
    ) -> TacticalGridState:
        """Sample valid states; optionally focus near a specific discrete mechanic tile."""
        rng = np.random.default_rng(seed)
        pos = np.zeros((batch_size, 2), dtype=np.int32)
        goal = np.zeros((batch_size, 2), dtype=np.int32)
        hazard = np.zeros((batch_size, 2), dtype=np.int32)

        for i in range(batch_size):
            if focus_mechanic == "m1_portal":
                # Place adjacent to or on PORTAL_SRC so single action triggers teleport
                cands = [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]
                pos[i] = cands[int(rng.integers(0, len(cands)))]
            elif focus_mechanic == "m2_trap":
                cands = [(3, 4), (2, 4), (4, 4)]
                pos[i] = cands[int(rng.integers(0, len(cands)))]
            elif focus_mechanic == "m3_shrine":
                cands = [(5, 2), (4, 2), (6, 2), (5, 1)]
                pos[i] = cands[int(rng.integers(0, len(cands)))]
            elif focus_mechanic == "m4_surge":
                cands = [(1, 6), (0, 6), (2, 6), (1, 5), (1, 7)]
                pos[i] = cands[int(rng.integers(0, len(cands)))]
            else:
                pos[i] = self.free_cells[int(rng.integers(0, len(self.free_cells)))]

            g_cell = self.free_cells[int(rng.integers(0, len(self.free_cells)))]
            while tuple(g_cell) == tuple(pos[i]):
                g_cell = self.free_cells[int(rng.integers(0, len(self.free_cells)))]
            goal[i] = g_cell
            hazard[i] = (int(rng.integers(0, self.grid_size)), int(rng.integers(0, self.grid_size)))

        hp = rng.uniform(0.45, 0.95, size=batch_size).astype(np.float32)
        energy = rng.uniform(0.30, 0.90, size=batch_size).astype(np.float32)
        buff = (rng.random(batch_size) < 0.25).astype(np.float32)
        if focus_mechanic == "m2_trap":
            buff = (rng.random(batch_size) < 0.15).astype(np.float32)  # mostly unwarded to expose trap!
        if focus_mechanic == "m3_shrine":
            hp = rng.uniform(0.30, 0.65, size=batch_size).astype(np.float32)
            buff = np.zeros(batch_size, dtype=np.float32)
        distractor = rng.normal(0.0, 1.0, size=(batch_size, self.distractor_dim)).astype(np.float32)
        return TacticalGridState(
            pos=pos,
            goal=goal,
            hazard=hazard,
            hp=hp,
            energy=energy,
            buff=buff,
            step_idx=np.zeros(batch_size, dtype=np.int32),
            distractor=distractor,
        )

    def sample_planning_scenarios(self, n_episodes: int, *, seed: int = 100, require_m4: bool = False) -> TacticalGridState:
        """Curated multi-step planning episodes where portal/shrine/trap/surge really matter!"""
        rng = np.random.default_rng(seed)
        pos = np.zeros((n_episodes, 2), dtype=np.int32)
        goal = np.zeros((n_episodes, 2), dtype=np.int32)
        hazard = np.zeros((n_episodes, 2), dtype=np.int32)
        hp = np.full(n_episodes, 0.65, dtype=np.float32)
        energy = np.full(n_episodes, 0.60, dtype=np.float32)
        buff = np.zeros(n_episodes, dtype=np.float32)

        for i in range(n_episodes):
            if require_m4:
                # Start top-right near M4 surge pad (1,6), goal bottom-left near (6,1) — 6-step budget!
                starts = [(0, 6), (1, 5), (1, 7), (2, 6), (0, 5)]
                goals = [(6, 1), (6, 2), (7, 1), (5, 1), (6, 0)]
                pos[i] = starts[int(rng.integers(0, len(starts)))]
                goal[i] = goals[int(rng.integers(0, len(goals)))]
                hp[i] = float(rng.uniform(0.55, 0.85))
            else:
                mode = i % 3
                if mode == 0:
                    # Portal shortcut across central wall: top-left -> bottom-right!
                    starts = [(0, 1), (1, 0), (2, 1), (1, 2), (0, 2)]
                    goals = [(6, 6), (6, 7), (7, 6), (5, 6), (6, 5)]
                    pos[i] = starts[int(rng.integers(0, len(starts)))]
                    goal[i] = goals[int(rng.integers(0, len(goals)))]
                elif mode == 1:
                    # Trap corridor: must route around (3,4) OR grab shrine first, low HP!
                    starts = [(2, 4), (4, 4), (2, 5), (3, 2)]
                    goals = [(5, 4), (1, 4), (5, 6), (4, 6)]
                    pos[i] = starts[int(rng.integers(0, len(starts)))]
                    goal[i] = goals[int(rng.integers(0, len(goals)))]
                    hp[i] = 0.34  # stepping on trap (-0.38) is lethal!
                else:
                    # General open-grid multi-step navigation (distance 3..5)
                    while True:
                        s = self.free_cells[int(rng.integers(0, len(self.free_cells)))]
                        g = self.free_cells[int(rng.integers(0, len(self.free_cells)))]
                        dist = abs(s[0] - g[0]) + abs(s[1] - g[1])
                        if 3 <= dist <= 5:
                            pos[i] = s
                            goal[i] = g
                            break
            hazard[i] = (7, 7) if pos[i, 0] < 4 else (0, 0)

        distractor = rng.normal(0.0, 1.0, size=(n_episodes, self.distractor_dim)).astype(np.float32)
        return TacticalGridState(
            pos=pos,
            goal=goal,
            hazard=hazard,
            hp=hp,
            energy=energy,
            buff=buff,
            step_idx=np.zeros(n_episodes, dtype=np.int32),
            distractor=distractor,
        )

    def step(
        self,
        st: TacticalGridState,
        actions: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[TacticalGridState, dict[str, np.ndarray]]:
        """Execute 1 exact environment tick. Returns `(next_state, info_masks)`."""
        B = st.pos.shape[0]
        n = self.grid_size
        new_pos = st.pos.copy()
        new_hp = st.hp.copy()
        new_en = st.energy.copy()
        new_buff = st.buff.copy()

        m1_hit = np.zeros(B, dtype=bool)
        m2_hit = np.zeros(B, dtype=bool)
        m3_hit = np.zeros(B, dtype=bool)
        m4_hit = np.zeros(B, dtype=bool)

        for i in range(B):
            a = int(actions[i])
            dr, dc = ACTION_DELTAS[a]
            nr = max(0, min(n - 1, int(st.pos[i, 0]) + dr))
            nc = max(0, min(n - 1, int(st.pos[i, 1]) + dc))
            # Wall collision check
            if self.wall_grid[nr, nc] > 0.5:
                nr, nc = int(st.pos[i, 0]), int(st.pos[i, 1])

            # Smooth energy cost for moving
            if a != 0:
                new_en[i] = max(0.0, new_en[i] - 0.03)
            else:
                new_en[i] = min(1.0, new_en[i] + 0.02)

            # Smooth AoE chip damage near patrolling hazard
            hd = abs(nr - int(st.hazard[i, 0])) + abs(nc - int(st.hazard[i, 1]))
            if hd <= 1:
                new_hp[i] = max(0.0, new_hp[i] - (0.06 if new_buff[i] < 0.5 else 0.02))

            # Sharp discontinuous discrete mechanics!
            if self.enable_m1_portal and (nr, nc) == PORTAL_SRC:
                nr, nc = PORTAL_DST
                m1_hit[i] = True
            elif self.enable_m2_trap and (nr, nc) == TRAP_POS:
                if new_buff[i] < 0.5:
                    new_hp[i] = max(0.0, new_hp[i] - 0.38)
                else:
                    new_hp[i] = max(0.0, new_hp[i] - 0.04)
                m2_hit[i] = True
            elif self.enable_m3_shrine and (nr, nc) == SHRINE_POS:
                new_hp[i] = min(1.0, new_hp[i] + 0.35)
                new_en[i] = min(1.0, new_en[i] + 0.40)
                new_buff[i] = 1.0
                m3_hit[i] = True
            elif self.enable_m4_surge and (nr, nc) == SURGE_SRC:
                nr, nc = SURGE_DST
                new_en[i] = min(1.0, new_en[i] + 0.25)
                m4_hit[i] = True

            new_pos[i, 0] = nr
            new_pos[i, 1] = nc

        # Stochastic unpredictable background distractor flicker (zero causal effect!)
        if rng is None:
            new_dist = np.zeros_like(st.distractor)
        else:
            new_dist = rng.normal(0.0, 1.0, size=st.distractor.shape).astype(np.float32)

        nxt = TacticalGridState(
            pos=new_pos,
            goal=st.goal.copy(),
            hazard=st.hazard.copy(),
            hp=new_hp,
            energy=new_en,
            buff=new_buff,
            step_idx=st.step_idx + 1,
            distractor=new_dist,
        )
        any_disc = m1_hit | m2_hit | m3_hit | m4_hit
        info = {
            "m1_portal": m1_hit,
            "m2_trap": m2_hit,
            "m3_shrine": m3_hit,
            "m4_surge": m4_hit,
            "is_smooth_base": ~any_disc,
            "reached_goal": (new_pos[:, 0] == st.goal[:, 0]) & (new_pos[:, 1] == st.goal[:, 1]) & (new_hp > 0.01),
            "alive": new_hp > 0.01,
        }
        return nxt, info

    def render_observation(self, st: TacticalGridState) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(grid_channels[B, 4, 8, 8], scalar_with_distractors[B, 3 + 16])`.

        Grid channels:
          0: player indicator (1 at player tile)
          1: goal indicator (1 at goal tile)
          2: static walls (1 at obstacle tiles)
          3: hazard indicator (1 at hazard tile)
        Scalars: `[hp, energy, buff, distractor_0..15]`.
        """
        B = st.pos.shape[0]
        n = self.grid_size
        grid = np.zeros((B, 4, n, n), dtype=np.float32)
        idx = np.arange(B)
        grid[idx, 0, st.pos[:, 0], st.pos[:, 1]] = 1.0
        grid[idx, 1, st.goal[:, 0], st.goal[:, 1]] = 1.0
        grid[:, 2] = self.wall_grid[None, :, :]
        grid[idx, 3, st.hazard[:, 0], st.hazard[:, 1]] = 1.0

        core_s = np.stack([st.hp, st.energy, st.buff], axis=-1)  # [B, 3]
        scalars = np.concatenate([core_s, st.distractor], axis=-1)  # [B, 19]
        return torch.from_numpy(grid), torch.from_numpy(scalars)
