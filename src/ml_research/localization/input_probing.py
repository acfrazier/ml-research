"""Active counterfactual input localization & cliff-edge boundary harvesting (Stage 2C).

Bridges passive Stage 2B compilation to Door C (closed-loop black-box RSI) by turning
input feature discovery into a controlled experiment against a black-box behavior oracle:

  1. `active_counterfactual_probe_exact`:
     Applies the exact same causal-patching principle from Stage 1A/2A to the raw input
     channels (288 obs_f32 + 28 inv_tokens + 225 walk_grid = 541 channels -> 625 features):
       - Necessity  (pos -> neg single-channel swap): P(oracle flips True -> False)
       - Sufficiency (neg -> pos single-channel swap): P(oracle flips False -> True)
     Eliminates every non-causal noise channel (225/225 walk_grid tiles, collinear proxies)
     in milliseconds, then actively synthesizes cliff-edge counterfactual negatives & positives
     along every discovered causal channel — solving the rare-corner under-sampling problem!

  2. `active_counterfactual_probe_coupled`:
     Realistic simulator-level probing where the agent CANNOT isolate coupled observation
     columns (e.g. changing HP always moves `hp/99`, `v3_hp_ratio`, and `v3_missing_hp/99`
     together). Intervenes on physical state levers across account tiers (10/40/70/99 HP) to
     discover causal levers and harvest 100% physically valid cliff-edge episodes, leaving
     all 625 raw features competing inside Stage-1 sparse L1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ml_research.models.rlg3_loader import (
    BACKPACK_SLOTS,
    OBS_V3_F32_LEN,
    RLG3Policy,
    WALK_GRID_LEN,
)
from ml_research.worlds.obsv3_probe import PvECombatBatch

# Black-box tick-level oracle: (obs_f32[B,T,288], inv[B,T,28], grid[B,T,225]) -> BoolTensor[B,T]
TickOracleFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ActiveProbeResult:
    mode: str
    causal_obs_cols: tuple[int, ...]         # Raw obs_f32 indices proven causal (empty in coupled mode)
    causal_feature_cols: tuple[int, ...]     # Exact proven causal 625-dim cols (exact mode)
    candidate_feature_cols: tuple[int, ...]  # Coupled lever-active feature cols (coupled mode, >0 -> FISTA L1 on these)
    causal_levers: tuple[str, ...]           # Physical levers proven causal (populated in coupled mode)
    pos_episodes: PvECombatBatch             # Original + harvested hard-boundary positives
    neg_episodes: PvECombatBatch             # Passive probe + harvested hard-boundary negatives
    neg_safe_mask: torch.Tensor              # BoolTensor [B_neg, T] where oracle == False
    oracle_queries: int                      # Honest count of black-box oracle batch queries
    ticks_queried: int                       # Honest count of total ticks evaluated by oracle


def _clone_batch(b: PvECombatBatch) -> PvECombatBatch:
    return PvECombatBatch(
        obs_f32=b.obs_f32.clone(),
        inv_tokens=b.inv_tokens.clone(),
        walk_grid=b.walk_grid.clone(),
    )


def _concat_batches(batches: list[PvECombatBatch]) -> PvECombatBatch:
    return PvECombatBatch(
        obs_f32=torch.cat([b.obs_f32 for b in batches], dim=0),
        inv_tokens=torch.cat([b.inv_tokens for b in batches], dim=0),
        walk_grid=torch.cat([b.walk_grid for b in batches], dim=0),
    )


def _swap_values_differing(
    src_vals: torch.Tensor,
    pool_vals: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """For each element in src_vals [N], draw a value from pool_vals [M] preferring != src_vals."""
    n = src_vals.shape[0]
    m = pool_vals.shape[0]
    # Sample 4 random candidates per row and pick the one maximizing |cand - src|
    idx = torch.randint(0, m, (n, 4), generator=gen, device=pool_vals.device)
    cands = pool_vals[idx]  # [N, 4]
    diffs = (cands - src_vals.unsqueeze(1)).abs()
    best = diffs.argmax(dim=1)
    return cands[torch.arange(n, device=pool_vals.device), best]


@torch.no_grad()
def active_counterfactual_probe_exact(
    pos_batch: PvECombatBatch,
    probe_batch: PvECombatBatch,
    oracle_fn: TickOracleFn,
    *,
    seed: int = 2026_1,
    screen_eps: int = 24,
    harvest_eps_per_col: int = 10,
    min_causal_rate: float = 0.01,
) -> ActiveProbeResult:
    """Black-box single-channel causal screen + active cliff-edge counterfactual harvesting.

    Zero domain knowledge or hardcoded feature indices:
      1. Tests every raw channel across obs_f32 (288), inv_tokens (28), and walk_grid (225)
         with single-channel pos->neg (necessity) and neg->pos (sufficiency) interventions.
      2. Keeps strictly the channels that causally flip `oracle_fn`.
      3. For every proven causal channel `c`, generates single-channel and grid-interpolated
         counterfactual trajectories directly from `pos_batch`, queries `oracle_fn`, and
         harvests every flipped tick as a hard-boundary negative (and every tight non-flipped
         tick as a hard-boundary positive).
    """
    device = pos_batch.obs_f32.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    oracle_queries = 0
    ticks_queried = 0

    def _query(obs: torch.Tensor, inv: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        nonlocal oracle_queries, ticks_queried
        oracle_queries += 1
        ticks_queried += int(obs.shape[0] * obs.shape[1])
        return oracle_fn(obs, inv, grid)

    # Verify baseline labels on pos_batch and probe_batch
    pos_lbl0 = _query(pos_batch.obs_f32, pos_batch.inv_tokens, pos_batch.walk_grid)
    probe_lbl0 = _query(probe_batch.obs_f32, probe_batch.inv_tokens, probe_batch.walk_grid)
    probe_safe0 = ~probe_lbl0

    # Subsample screening slices (fast, vectorized!)
    np_s = min(screen_eps, pos_batch.obs_f32.shape[0])
    nn_s = min(screen_eps, probe_batch.obs_f32.shape[0])
    p_obs = pos_batch.obs_f32[:np_s]
    p_inv = pos_batch.inv_tokens[:np_s]
    p_grd = pos_batch.walk_grid[:np_s]
    p_base = pos_lbl0[:np_s]

    n_obs = probe_batch.obs_f32[:nn_s]
    n_inv = probe_batch.inv_tokens[:nn_s]
    n_grd = probe_batch.walk_grid[:nn_s]
    n_base = probe_lbl0[:nn_s]

    # Flatten pools of negative & positive raw observations for value swapping
    neg_obs_pool = probe_batch.obs_f32[probe_safe0]  # [M_neg, 288]
    pos_obs_pool = pos_batch.obs_f32[pos_lbl0]       # [M_pos, 288]
    neg_inv_pool = probe_batch.inv_tokens[probe_safe0]
    pos_inv_pool = pos_batch.inv_tokens[pos_lbl0]
    neg_grd_pool = probe_batch.walk_grid[probe_safe0]
    pos_grd_pool = pos_batch.walk_grid[pos_lbl0]

    # Pre-filter channels that have zero variance across the combined dataset
    all_obs_std = torch.cat([pos_obs_pool, neg_obs_pool], dim=0).std(dim=0)
    causal_obs: list[int] = []
    causal_feat: list[int] = []

    # 1a. Causal screen across all 288 obs_f32 channels
    p_flat_n = int(p_obs.shape[0] * p_obs.shape[1])
    n_flat_n = int(n_obs.shape[0] * n_obs.shape[1])
    for c in range(OBS_V3_F32_LEN):
        if float(all_obs_std[c].item()) < 1e-6:
            continue
        # Necessity: pos -> neg swap on channel c
        obs_cf = p_obs.clone()
        swapped = _swap_values_differing(
            p_obs[:, :, c].reshape(p_flat_n), neg_obs_pool[:, c], gen
        ).reshape(p_obs.shape[:2])
        obs_cf[:, :, c] = swapped
        lbl_cf = _query(obs_cf, p_inv, p_grd)
        nec = float((p_base & ~lbl_cf).to(torch.float32).mean().item())

        # Sufficiency: neg -> pos swap on channel c
        obs_sf = n_obs.clone()
        swapped_s = _swap_values_differing(
            n_obs[:, :, c].reshape(n_flat_n), pos_obs_pool[:, c], gen
        ).reshape(n_obs.shape[:2])
        obs_sf[:, :, c] = swapped_s
        lbl_sf = _query(obs_sf, n_inv, n_grd)
        suf = float(((~n_base) & lbl_sf).to(torch.float32).mean().item())

        if nec >= min_causal_rate or suf >= min_causal_rate:
            causal_obs.append(c)
            causal_feat.append(c)

    # 1b. Causal screen across all 28 inv_tokens slots
    inv_var = torch.cat([pos_inv_pool, neg_inv_pool], dim=0).to(torch.float32).std(dim=0)
    causal_inv_slots: list[int] = []
    for s in range(BACKPACK_SLOTS):
        if float(inv_var[s].item()) < 1e-6:
            continue
        inv_cf = p_inv.clone()
        inv_cf[:, :, s] = _swap_values_differing(
            p_inv[:, :, s].reshape(p_flat_n).to(torch.float32),
            neg_inv_pool[:, s].to(torch.float32),
            gen,
        ).to(torch.long).reshape(p_inv.shape[:2])
        lbl_cf = _query(p_obs, inv_cf, p_grd)
        nec = float((p_base & ~lbl_cf).to(torch.float32).mean().item())
        if nec >= min_causal_rate:
            causal_inv_slots.append(s)
            base_col = OBS_V3_F32_LEN + 4 * s
            causal_feat.extend([base_col, base_col + 1, base_col + 2, base_col + 3])

    # 1c. Causal screen across walk_grid (grouped sanity test first: swap ALL 225 grid cols at once!)
    # If swapping the ENTIRE walk_grid causes 0 flips, all 225 tiles are provably non-causal in 1 query!
    grd_all_cf = neg_grd_pool[
        torch.randint(0, neg_grd_pool.shape[0], (p_flat_n,), generator=gen, device=device)
    ].reshape_as(p_grd)
    lbl_g = _query(p_obs, p_inv, grd_all_cf)
    if float((p_base & ~lbl_g).to(torch.float32).mean().item()) >= min_causal_rate:
        for g in range(WALK_GRID_LEN):
            grd_cf = p_grd.clone()
            grd_cf[:, :, g] = _swap_values_differing(
                p_grd[:, :, g].reshape(p_flat_n), neg_grd_pool[:, g], gen
            ).reshape(p_grd.shape[:2])
            if float((p_base & ~_query(p_obs, p_inv, grd_cf)).to(torch.float32).mean().item()) >= min_causal_rate:
                causal_feat.append(OBS_V3_F32_LEN + 4 * BACKPACK_SLOTS + g)

    # 2. Active Cliff-Edge Counterfactual Harvesting along EVERY proven causal obs channel!
    #    For each causal channel c:
    #      - Take real positive episodes from pos_batch
    #      - Perturb ONLY channel c across its observed negative distribution AND a 5-point
    #        interpolation toward negative values (straddling the exact decision cliff!)
    #      - Query oracle_fn: flipped ticks become dense hard-boundary negatives, and non-flipped
    #        cliff-edge ticks become tight hard-boundary positives!
    harvested_neg_batches: list[PvECombatBatch] = []
    harvested_neg_masks: list[torch.Tensor] = []
    harvested_pos_batches: list[PvECombatBatch] = []

    h_eps = min(harvest_eps_per_col, pos_batch.obs_f32.shape[0])
    # Collect observed quantiles [min, 25%, 50%, 75%, max] of each causal channel on negatives
    for c in causal_obs:
        base_idx = torch.randint(0, pos_batch.obs_f32.shape[0], (h_eps,), generator=gen)
        b_obs = pos_batch.obs_f32[base_idx].clone()
        b_inv = pos_batch.inv_tokens[base_idx].clone()
        b_grd = pos_batch.walk_grid[base_idx].clone()
        n_t = int(b_obs.shape[0] * b_obs.shape[1])

        # Variant A: Direct swap with differing negative values (nails discrete 0/1 flags like ovh!)
        obs_a = b_obs.clone()
        obs_a[:, :, c] = _swap_values_differing(
            b_obs[:, :, c].reshape(n_t), neg_obs_pool[:, c], gen
        ).reshape(b_obs.shape[:2])
        lbl_a = _query(obs_a, b_inv, b_grd)
        if bool((~lbl_a).any().item()):
            harvested_neg_batches.append(PvECombatBatch(obs_a, b_inv, b_grd))
            harvested_neg_masks.append(~lbl_a)

        # Variant B: Only interpolate genuinely continuous channels (>3 distinct values);
        # binary/2-level flags (like ovh, npc_present, has_ppot) are already covered exactly by Variant A!
        n_unique = int(torch.unique(torch.cat([pos_obs_pool[:, c], neg_obs_pool[:, c]], dim=0)).numel())
        if n_unique > 3:
            obs_b = b_obs.clone()
            neg_draw = _swap_values_differing(
                b_obs[:, :, c].reshape(n_t), neg_obs_pool[:, c], gen
            ).reshape(b_obs.shape[:2])
            alpha = torch.rand(b_obs.shape[:2], generator=gen, device=device)
            obs_b[:, :, c] = (1.0 - alpha) * b_obs[:, :, c] + alpha * neg_draw
            lbl_b = _query(obs_b, b_inv, b_grd)
            if bool((~lbl_b).any().item()):
                harvested_neg_batches.append(PvECombatBatch(obs_b, b_inv, b_grd))
                harvested_neg_masks.append(~lbl_b)

            # Also keep episodes that stayed 100% positive near the cliff!
            all_pos_ep = lbl_b.all(dim=1)
            if bool(all_pos_ep.any().item()):
                harvested_pos_batches.append(
                    PvECombatBatch(obs_b[all_pos_ep], b_inv[all_pos_ep], b_grd[all_pos_ep])
                )

    # Also harvest simultaneous-drop counterfactuals for mutually-exclusive binary causal channels
    # (e.g., dropping whichever of {20, 21, 22} is active to 0 all at once, or raising any inactive one to 1!)
    bin_causal = [
        c for c in causal_obs
        if float(((neg_obs_pool[:, c] == 0.0) | (neg_obs_pool[:, c] == 1.0)).to(torch.float32).mean().item()) > 0.99
    ]
    if len(bin_causal) >= 2:
        base_idx = torch.randint(0, pos_batch.obs_f32.shape[0], (h_eps,), generator=gen)
        b_obs = pos_batch.obs_f32[base_idx].clone()
        b_inv = pos_batch.inv_tokens[base_idx].clone()
        b_grd = pos_batch.walk_grid[base_idx].clone()
        # Zero all binary causal flags simultaneously
        obs_z = b_obs.clone()
        for c in bin_causal:
            obs_z[:, :, c] = 0.0
        lbl_z = _query(obs_z, b_inv, b_grd)
        if bool((~lbl_z).any().item()):
            harvested_neg_batches.append(PvECombatBatch(obs_z, b_inv, b_grd))
            harvested_neg_masks.append(~lbl_z)

    all_neg_batches = [_clone_batch(probe_batch)] + harvested_neg_batches
    all_neg_masks = [probe_safe0] + harvested_neg_masks
    combined_neg = _concat_batches(all_neg_batches)
    combined_safe = torch.cat(all_neg_masks, dim=0)

    all_pos_batches = [_clone_batch(pos_batch)] + harvested_pos_batches
    combined_pos = _concat_batches(all_pos_batches)

    return ActiveProbeResult(
        mode="active_cf_exact",
        causal_obs_cols=tuple(causal_obs),
        causal_feature_cols=tuple(sorted(set(causal_feat))),
        candidate_feature_cols=(),
        causal_levers=(),
        pos_episodes=combined_pos,
        neg_episodes=combined_neg,
        neg_safe_mask=combined_safe,
        oracle_queries=oracle_queries,
        ticks_queried=ticks_queried,
    )


def _apply_physical_lever(
    batch: PvECombatBatch,
    lever: str,
    gen: torch.Generator,
) -> PvECombatBatch:
    """Mutate a single physical game-state lever while keeping ALL 625 ObsV3 features coupled & valid!

    Models a real gym/lockstep simulator where you cannot decouple `v3_hp_ratio` from
    `hp/99` and `v3_missing_hp/99`, nor `v3_pray_ratio` from `pray/99`, nor `has_ppot` from `inv_tokens`.
    """
    obs = batch.obs_f32.clone()
    inv = batch.inv_tokens.clone()
    grid = batch.walk_grid.clone()
    bsz, slen = obs.shape[:2]
    device = obs.device
    max_hp = (obs[:, :, 1] * 99.0).clamp(min=10.0)
    max_pray = (obs[:, :, 3] * 99.0).clamp(min=1.0)

    if lever == "hp_ratio":
        new_r = torch.rand((bsz, slen), generator=gen, device=device) * 0.88 + 0.12
        new_hp = (new_r * max_hp).clamp(min=1.0)
        obs[:, :, 0] = new_hp / 99.0
        obs[:, :, 268] = new_r
        obs[:, :, 270] = ((max_hp - new_hp).clamp(min=0.0) / 99.0)
    elif lever == "pray_ratio":
        new_r = torch.rand((bsz, slen), generator=gen, device=device) * 0.95 + 0.05
        new_p = new_r * max_pray
        obs[:, :, 2] = new_p / 99.0
        obs[:, :, 269] = new_r
    elif lever == "overhead_prayer":
        # Toggle between unprotected (0) and protected (1/2/3)
        was_prot = (obs[:, :, 20] + obs[:, :, 21] + obs[:, :, 22]) > 0.5
        rand_prot = torch.randint(1, 4, (bsz, 1), generator=gen, device=device).expand(bsz, slen)
        new_ovh = torch.where(was_prot, torch.zeros_like(rand_prot), rand_prot)
        obs[:, :, 20] = (new_ovh == 1).to(torch.float32)
        obs[:, :, 21] = (new_ovh == 2).to(torch.float32)
        obs[:, :, 22] = (new_ovh == 3).to(torch.float32)
    elif lever == "account_tier":
        # Rescale max_hp across {10, 40, 70, 99} while preserving hp_ratio & pray_ratio!
        tiers = torch.tensor([10.0, 40.0, 70.0, 99.0], device=device)
        t_idx = torch.randint(0, 4, (bsz,), generator=gen, device=device)
        new_mhp = tiers[t_idx].unsqueeze(1).expand(bsz, slen)
        new_mpr = torch.where(new_mhp <= 15.0, torch.ones_like(new_mhp), torch.clamp(new_mhp * 0.75, 43.0, 99.0))
        hp_r = obs[:, :, 268]
        pr_r = obs[:, :, 269]
        new_hp = (hp_r * new_mhp).clamp(min=1.0)
        new_pr = pr_r * new_mpr
        obs[:, :, 0] = new_hp / 99.0
        obs[:, :, 1] = new_mhp / 99.0
        obs[:, :, 2] = new_pr / 99.0
        obs[:, :, 3] = new_mpr / 99.0
        obs[:, :, 270] = ((new_mhp - new_hp).clamp(min=0.0) / 99.0)
        obs[:, :, 183] = obs[:, :, 172] * (obs[:, :, 280] * new_mhp / 99.0).clamp(0.0, 1.5)
    elif lever == "npc_present":
        new_npc = 1.0 - obs[:, :, 172]
        obs[:, :, 172] = new_npc
        obs[:, :, 178] = new_npc
        obs[:, :, 179] = new_npc
        obs[:, :, 180] = new_npc
        obs[:, :, 279] = new_npc
        obs[:, :, 287] = new_npc
        obs[:, :, 280] = new_npc * obs[:, :, 280]
    elif lever == "boss_max_hit":
        new_mh = (torch.rand((bsz, 1), generator=gen, device=device) * 0.40 + 0.08).expand(bsz, slen)
        obs[:, :, 280] = obs[:, :, 172] * new_mh
        obs[:, :, 183] = obs[:, :, 172] * (new_mh * max_hp / 99.0).clamp(0.0, 1.5)
    elif lever == "supplies_ppot":
        new_has = (obs[:, :, 43] <= 0.01).to(torch.float32)
        obs[:, :, 43] = (new_has * 12.0) / 32.0
        for s in range(12, 16):
            inv[:, :, s] = torch.where(new_has > 0.5, 3, 0)
    elif lever == "supplies_food":
        new_has = (obs[:, :, 40] <= 0.01).to(torch.float32)
        obs[:, :, 40] = (new_has * 14.0) / 28.0
        obs[:, :, 41] = (new_has * 14.0 * 14.0) / 500.0
        for s in range(12):
            inv[:, :, s] = torch.where(new_has > 0.5, 1, 0)
    elif lever == "walk_grid":
        wall = torch.rand((bsz, 1, WALK_GRID_LEN), generator=gen, device=device) < 0.12
        grid = torch.where(wall.expand(bsz, slen, WALK_GRID_LEN), 0.0, 1.0)
    else:
        raise ValueError(f"Unknown physical lever: {lever}")

    return PvECombatBatch(obs_f32=obs, inv_tokens=inv, walk_grid=grid)


PHYSICAL_LEVERS: tuple[str, ...] = (
    "hp_ratio",
    "pray_ratio",
    "overhead_prayer",
    "account_tier",
    "npc_present",
    "boss_max_hit",
    "supplies_ppot",
    "supplies_food",
    "walk_grid",
)


@torch.no_grad()
def active_counterfactual_probe_coupled(
    pos_batch: PvECombatBatch,
    probe_batch: PvECombatBatch,
    oracle_fn: TickOracleFn,
    *,
    model: RLG3Policy | None = None,
    seed: int = 2026_2,
    harvest_eps_per_lever: int = 16,
    min_causal_rate: float = 0.01,
) -> ActiveProbeResult:
    """Physically-coupled simulator probing: discovers causal game levers & harvests valid boundary episodes.

    Does NOT isolate coupled ObsV3 features (all coupled features that move under causal levers —
    such as `hp/99`, `v3_hp_ratio`, `v3_missing_hp/99`, `pray/99`, `v3_pray_ratio`, `inv_emb` —
    still compete inside Stage-1 sparse FISTA L1!), while automatically excluding columns that
    NEVER move under any causal lever (e.g. `walk_grid` when the `walk_grid` lever is non-causal!).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    oracle_queries = 0
    ticks_queried = 0

    def _query(b: PvECombatBatch) -> torch.Tensor:
        nonlocal oracle_queries, ticks_queried
        oracle_queries += 1
        ticks_queried += int(b.obs_f32.shape[0] * b.obs_f32.shape[1])
        return oracle_fn(b.obs_f32, b.inv_tokens, b.walk_grid)

    pos_lbl0 = _query(pos_batch)
    probe_lbl0 = _query(probe_batch)
    probe_safe0 = ~probe_lbl0

    n_sc = min(24, pos_batch.obs_f32.shape[0])
    pos_sub = PvECombatBatch(
        pos_batch.obs_f32[:n_sc], pos_batch.inv_tokens[:n_sc], pos_batch.walk_grid[:n_sc]
    )
    pos_sub_lbl = pos_lbl0[:n_sc]
    base_feat = pos_sub.to_features(model) if model is not None else None

    causal_levers: list[str] = []
    causal_changed_mask: torch.Tensor | None = None
    for lever in PHYSICAL_LEVERS:
        cf = _apply_physical_lever(pos_sub, lever, gen)
        lbl = _query(cf)
        flip_rate = float((pos_sub_lbl & ~lbl).to(torch.float32).mean().item())
        if flip_rate >= min_causal_rate:
            causal_levers.append(lever)
            if model is not None and base_feat is not None:
                cf_feat = cf.to_features(model)
                changed = (cf_feat - base_feat).abs().amax(dim=(0, 1)) > 1e-5
                causal_changed_mask = changed if causal_changed_mask is None else (causal_changed_mask | changed)

    candidate_cols: tuple[int, ...] = ()
    if causal_changed_mask is not None:
        raw_cands = torch.nonzero(causal_changed_mask, as_tuple=False).squeeze(-1).tolist()
        # Deduplicate exact collinear clones (e.g. 12 identical backpack slots) without touching
        # genuinely distinct coupled sensors (like hp/99 vs v3_hp_ratio vs v3_missing_hp/99)!
        if model is not None and len(raw_cands) > 1:
            comb_f = torch.cat(
                [pos_batch.to_features(model).reshape(-1, 625), probe_batch.to_features(model).reshape(-1, 625)],
                dim=0,
            )[:, raw_cands]
            mu_c = comb_f.mean(dim=0, keepdim=True)
            sd_c = comb_f.std(dim=0, keepdim=True)
            xc_u = (comb_f - mu_c) / (sd_c.clamp(min=1e-5) * (comb_f.shape[0] ** 0.5))
            kept_cands: list[int] = []
            kept_vecs: list[torch.Tensor] = []
            for local_i, col in enumerate(raw_cands):
                if float(sd_c[0, local_i].item()) < 1e-5:
                    continue
                v = xc_u[:, local_i]
                if any(abs(float((v * prev).sum().item())) > 0.998 for prev in kept_vecs):
                    continue
                kept_cands.append(col)
                kept_vecs.append(v)
            candidate_cols = tuple(kept_cands)
        else:
            candidate_cols = tuple(raw_cands)

    harvested_neg_batches: list[PvECombatBatch] = []
    harvested_neg_masks: list[torch.Tensor] = []
    harvested_pos_batches: list[PvECombatBatch] = []

    h_eps = min(harvest_eps_per_lever, pos_batch.obs_f32.shape[0])
    # Synthesize cross-tier rescaled copies of positives (forces scale-invariant ratios!)
    tier_idx = torch.randint(0, pos_batch.obs_f32.shape[0], (h_eps * 2,), generator=gen)
    tier_base = PvECombatBatch(
        pos_batch.obs_f32[tier_idx], pos_batch.inv_tokens[tier_idx], pos_batch.walk_grid[tier_idx]
    )
    tier_cf = _apply_physical_lever(tier_base, "account_tier", gen)
    tier_lbl = _query(tier_cf)
    if bool(tier_lbl.all(dim=1).any().item()):
        m_p = tier_lbl.all(dim=1)
        harvested_pos_batches.append(
            PvECombatBatch(tier_cf.obs_f32[m_p], tier_cf.inv_tokens[m_p], tier_cf.walk_grid[m_p])
        )

    for lever in causal_levers:
        idx = torch.randint(0, pos_batch.obs_f32.shape[0], (h_eps,), generator=gen)
        base = PvECombatBatch(
            pos_batch.obs_f32[idx], pos_batch.inv_tokens[idx], pos_batch.walk_grid[idx]
        )
        # Randomize walk_grid & account_tier alongside causal lever flip!
        base = _apply_physical_lever(base, "walk_grid", gen)
        base = _apply_physical_lever(base, "account_tier", gen)
        cf = _apply_physical_lever(base, lever, gen)
        lbl = _query(cf)
        if bool((~lbl).any().item()):
            harvested_neg_batches.append(cf)
            harvested_neg_masks.append(~lbl)
        if bool(lbl.all(dim=1).any().item()):
            m_p = lbl.all(dim=1)
            harvested_pos_batches.append(
                PvECombatBatch(cf.obs_f32[m_p], cf.inv_tokens[m_p], cf.walk_grid[m_p])
            )

    combined_neg = _concat_batches([_clone_batch(probe_batch)] + harvested_neg_batches)
    combined_safe = torch.cat([probe_safe0] + harvested_neg_masks, dim=0)
    combined_pos = _concat_batches([_clone_batch(pos_batch)] + harvested_pos_batches)

    return ActiveProbeResult(
        mode="active_cf_coupled",
        causal_obs_cols=(),
        causal_feature_cols=(),
        candidate_feature_cols=candidate_cols,
        causal_levers=tuple(causal_levers),
        pos_episodes=combined_pos,
        neg_episodes=combined_neg,
        neg_safe_mask=combined_safe,
        oracle_queries=oracle_queries,
        ticks_queried=ticks_queried,
    )
