"""Autonomous Closed-Loop Black-Box Weight-Space RSI Engine & RL/BPTT Baselines (Door C).

Starts ONLY from an unmodified policy (`RLG3Policy`) and a black-box resettable simulator
(`ObsV3CombatSim`) — with ZERO human rule labels, ZERO target-action hints, ZERO feature
lists, and ZERO temporal-lag hints!

Each autonomous RSI round executes:
  1. Black-box rollout & failure harvesting (`won == False` vs `won == True`).
  2. Counterfactual action-intervention rescue discovery across candidate MultiDiscrete
     actions (`consume` 1..4, `pray` 1..6), clustering failures by *causal rescue action*!
  3. Automatic reactive (`lag=0`) vs strictly temporal (`lag>0`) lag detection + black-box
     simulator-lever causal probing (no hardcoded rule thresholds — uses simulator survival
     lift itself as the rescue oracle!) + cliff-edge counterfactual harvesting.
  4. Surgical dormant-slot weight-space compilation (`FastRlg3SlotEditor`), or full BPTT
     AdamW (`RLG3AdamEditor`) for the controlled ablation baseline.
  5. Strict held-out Gatekeeper verification (overall win gain + zero baseline regression
     on initially-won episodes + bounded critic V(s) drift) with automatic rollback on fail!
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from ml_research.editing.rlg3_editors import FastRlg3SlotEditor, RLG3AdamEditor, rlg3_full_fwd_macs_per_episode
from ml_research.models.rlg3_loader import ACTION_HEAD_RANGES, RLG3Policy
from ml_research.worlds.obsv3_probe import PvECombatBatch, feature_label
from ml_research.worlds.pve_combat_sim import (
    CombatEpisodeSpec,
    CombatRollout,
    ENCOUNTER_NAMES,
    ObsV3CombatSim,
    SIM_PHYSICAL_LEVERS,
)

# Candidate tactical (head_group, action_class) interventions screened by the black-box RSI loop:
# Consume head (1): 1=eat, 2=combo, 3=ppot, 4=brew; Pray head (2): 1=melee, 2=missiles, 3=magic, 4=off, 6=ult_str
CANDIDATE_TACTICAL_ACTIONS: tuple[tuple[int, int, str], ...] = (
    (1, 1, "consume:eat"),
    (1, 2, "consume:op2"),
    (1, 3, "consume:ppot"),
    (1, 4, "consume:op4"),
    (2, 1, "pray:melee"),
    (2, 2, "pray:missiles"),
    (2, 3, "pray:magic"),
    (2, 4, "pray:off"),
    (2, 6, "pray:ult_str"),
)


@dataclass
class RescueCluster:
    head_group: int
    action_class: int
    action_label: str
    rescued_indices: torch.Tensor      # Indices into the failing-spec subset
    rescue_ticks: torch.Tensor         # Exact intervention tick per rescued episode
    rescue_count: int
    rescue_rate: float
    t0_rescue_rate: float              # High (~1.0) for reactive emergencies; low (~0.0) for delayed temporal cues!


@dataclass
class GatekeeperDecision:
    accepted: bool
    reason: str
    val_win_before: float
    val_win_after: float
    base_won_retention: float
    critic_v_max_drift: float
    per_encounter_after: dict[str, float]


@dataclass
class RSIRoundRecord:
    round_idx: int
    discovered_action: str
    head_group: int
    action_class: int
    cluster_size: int
    detected_lag: int
    causal_levers: list[str]
    discovered_enc_cols: list[tuple[str, float]]
    allocated_units: dict[str, list[int]] | None
    compile_gflops: float
    compile_eff_eqf: float
    compile_wall_sec: float
    params_touched: int
    sim_rollouts_used: int
    gatekeeper: GatekeeperDecision


@dataclass
class RSIRunSummary:
    method: str
    rounds: list[RSIRoundRecord] = field(default_factory=list)
    initial_val_win: float = 0.0
    final_val_win: float = 0.0
    final_per_encounter: dict[str, float] = field(default_factory=dict)
    base_won_retention: float = 1.0
    final_critic_v_drift: float = 0.0
    total_compile_gflops: float = 0.0
    total_wall_sec: float = 0.0
    total_sim_rollouts: int = 0
    total_params_touched: int = 0


def _slice_batch(b: PvECombatBatch, idx: torch.Tensor) -> PvECombatBatch:
    return PvECombatBatch(
        obs_f32=b.obs_f32[idx].clone(),
        inv_tokens=b.inv_tokens[idx].clone(),
        walk_grid=b.walk_grid[idx].clone(),
    )


def _concat_batches(batches: list[PvECombatBatch]) -> PvECombatBatch:
    return PvECombatBatch(
        obs_f32=torch.cat([b.obs_f32 for b in batches], dim=0),
        inv_tokens=torch.cat([b.inv_tokens for b in batches], dim=0),
        walk_grid=torch.cat([b.walk_grid for b in batches], dim=0),
    )


@torch.no_grad()
def evaluate_policy_in_sim(
    sim: ObsV3CombatSim,
    model: RLG3Policy,
    ref_model: RLG3Policy,
    val_specs: CombatEpisodeSpec,
    ref_won_mask: torch.Tensor,
) -> tuple[float, float, float, dict[str, float]]:
    """Evaluate held-out win rate, retention on ref-won fights, critic V(s) drift, and per-boss wins."""
    ro = sim.rollout(model, val_specs)
    win_rate = float(ro.won.to(torch.float32).mean().item())
    if bool(ref_won_mask.any().item()):
        retention = float(ro.won[ref_won_mask].to(torch.float32).mean().item())
    else:
        retention = 1.0

    # Measure critic V(s) drift on the baseline reference trajectory (standardized state distribution!)
    f_val = ro.batch.to_features(model)
    _, cm = model.forward_with_cache(f_val)
    _, cr = ref_model.forward_with_cache(f_val)
    vm = model.critic_out(torch.tanh(model.critic_ln(model.critic_fc(cm["gru_h"]))))
    vr = ref_model.critic_out(torch.tanh(ref_model.critic_ln(ref_model.critic_fc(cr["gru_h"]))))
    v_drift = float((vm - vr).abs().max().item())

    per_enc: dict[str, float] = {}
    for eid, ename in enumerate(ENCOUNTER_NAMES):
        mk = val_specs.encounter_id == eid
        if bool(mk.any().item()):
            per_enc[ename] = float(ro.won[mk].to(torch.float32).mean().item())
    return win_rate, retention, v_drift, per_enc


@torch.no_grad()
def gatekeeper_verify(
    sim: ObsV3CombatSim,
    cand_model: RLG3Policy,
    cur_model: RLG3Policy,
    base_ref_model: RLG3Policy,
    val_specs: CombatEpisodeSpec,
    base_won_mask: torch.Tensor,
    cur_val_win: float,
    *,
    min_win_gain: float = 0.02,
    min_retention: float = 0.95,
    max_critic_drift: float = 0.35,
) -> GatekeeperDecision:
    """Strict held-out safety gatekeeper: rejects any candidate that regresses or corrupts V(s)!"""
    cand_win, retention, v_drift, per_enc = evaluate_policy_in_sim(
        sim, cand_model, base_ref_model, val_specs, base_won_mask
    )
    if cand_win < cur_val_win + min_win_gain:
        return GatekeeperDecision(
            accepted=False,
            reason=f"insufficient_gain ({cand_win:.3f} vs {cur_val_win:.3f})",
            val_win_before=cur_val_win,
            val_win_after=cand_win,
            base_won_retention=retention,
            critic_v_max_drift=v_drift,
            per_encounter_after=per_enc,
        )
    if retention < min_retention:
        return GatekeeperDecision(
            accepted=False,
            reason=f"base_regression (retention={retention:.3f} < {min_retention:.3f})",
            val_win_before=cur_val_win,
            val_win_after=cand_win,
            base_won_retention=retention,
            critic_v_max_drift=v_drift,
            per_encounter_after=per_enc,
        )
    if v_drift > max_critic_drift:
        return GatekeeperDecision(
            accepted=False,
            reason=f"critic_drift_exceeded ({v_drift:.3f} > {max_critic_drift:.3f})",
            val_win_before=cur_val_win,
            val_win_after=cand_win,
            base_won_retention=retention,
            critic_v_max_drift=v_drift,
            per_encounter_after=per_enc,
        )
    return GatekeeperDecision(
        accepted=True,
        reason="PASS",
        val_win_before=cur_val_win,
        val_win_after=cand_win,
        base_won_retention=retention,
        critic_v_max_drift=v_drift,
        per_encounter_after=per_enc,
    )


@torch.no_grad()
def discover_rescue_clusters(
    sim: ObsV3CombatSim,
    policy: RLG3Policy,
    fail_specs: CombatEpisodeSpec,
    fail_rollout: CombatRollout,
    *,
    skip_actions: set[tuple[int, int]] | None = None,
) -> tuple[list[RescueCluster], int]:
    """Black-box counterfactual action screening on unlabeled failing episodes.

    Tests overriding each candidate `(head_group, action_class)` at pre-death offsets
    `[0, 1, 2, 3, 4]` ticks before `death_tick` (plus `t = 0` for early-drain emergencies),
    grouping failures strictly by which action causally rescues them!
    """
    n_fail = fail_specs.max_hp.shape[0]
    device = fail_specs.max_hp.device
    skip = skip_actions or set()
    rollouts_used = 0

    # Base death tick (if timed out without dying, treat last tick as failure tick)
    dt_base = torch.where(
        fail_rollout.death_tick >= 0,
        fail_rollout.death_tick,
        torch.full_like(fail_rollout.death_tick, sim.seq_len - 1),
    )

    clusters: list[RescueCluster] = []
    for head_g, act_c, act_lbl in CANDIDATE_TACTICAL_ACTIONS:
        if (head_g, act_c) in skip:
            continue
        best_rescued = torch.zeros((n_fail,), dtype=torch.bool, device=device)
        best_tick = torch.full((n_fail,), -1, dtype=torch.long, device=device)
        rescued_at_t0 = torch.zeros((n_fail,), dtype=torch.bool, device=device)

        # Test exact 1-tick overrides at offsets [0, 1, 2, 3, 4] before death_tick (plus t=0 reactive check)
        for off in (0, 1, 2, 3, 4, 99):
            if off == 99:
                t_int = torch.zeros((n_fail,), dtype=torch.long, device=device)
                win_len = 2
            else:
                t_int = (dt_base - off).clamp(min=0)
                win_len = 1
            ro_cf = sim.rollout(
                policy,
                fail_specs,
                override_tick=t_int,
                override_head=head_g,
                override_class=act_c,
                override_window=win_len,
            )
            rollouts_used += 1
            # Strictly causal rescue: either flipped won False->True, or delayed death by >= 3 ticks!
            dt_cf = torch.where(
                ro_cf.death_tick >= 0,
                ro_cf.death_tick,
                torch.full_like(ro_cf.death_tick, sim.seq_len + 3),
            )
            rescued_now = ro_cf.won | (fail_rollout.died & (~ro_cf.died)) | (
                fail_rollout.died & ((dt_cf - dt_base) >= 3)
            )
            if off == 99:
                rescued_at_t0 |= rescued_now

            # Prefer the exact latest/sharpest rescue tick (offset 0 first, then 1, 2, ...)
            newly = rescued_now & (~best_rescued)
            best_tick = torch.where(newly, t_int, best_tick)
            best_rescued |= rescued_now

        cnt = int(best_rescued.sum().item())
        if cnt >= 4:
            idx = torch.nonzero(best_rescued, as_tuple=False).squeeze(-1)
            t0_rate = float(rescued_at_t0[idx].to(torch.float32).mean().item())
            clusters.append(
                RescueCluster(
                    head_group=head_g,
                    action_class=act_c,
                    action_label=act_lbl,
                    rescued_indices=idx,
                    rescue_ticks=best_tick[idx],
                    rescue_count=cnt,
                    rescue_rate=cnt / max(1, n_fail),
                    t0_rescue_rate=t0_rate,
                )
            )

    clusters.sort(key=lambda c: c.rescue_count, reverse=True)
    return clusters, rollouts_used


@torch.no_grad()
def _sim_blackbox_rescue_oracle(
    sim: ObsV3CombatSim,
    policy: RLG3Policy,
    specs: CombatEpisodeSpec,
    head_group: int,
    action_class: int,
) -> tuple[torch.Tensor, CombatRollout, int]:
    """Pure black-box simulator rescue oracle: returns BoolTensor[B] where `(head, cls)` rescues death!

    Zero hardcoded thresholds: compares running `policy` normally vs. intervening with
    `(head_group, action_class)` on the early critical ticks `t=0..2`.
    """
    ro_base = sim.rollout(policy, specs)
    t0 = torch.zeros((specs.max_hp.shape[0],), dtype=torch.long, device=specs.max_hp.device)
    ro_int = sim.rollout(
        policy,
        specs,
        override_tick=t0,
        override_head=head_group,
        override_class=action_class,
        override_window=2,
    )
    dt_b = torch.where(ro_base.death_tick >= 0, ro_base.death_tick, torch.full_like(ro_base.death_tick, sim.seq_len))
    dt_i = torch.where(ro_int.death_tick >= 0, ro_int.death_tick, torch.full_like(ro_int.death_tick, sim.seq_len + 4))
    needs_rescue = (~ro_base.won) & (
        ro_int.won | (ro_base.died & (~ro_int.died)) | (ro_base.died & ((dt_i - dt_b) >= 3))
    )
    return needs_rescue, ro_base, 2


@torch.no_grad()
def probe_cluster_and_prepare_training_data(
    sim: ObsV3CombatSim,
    policy: RLG3Policy,
    cluster: RescueCluster,
    fail_specs: CombatEpisodeSpec,
    fail_rollout: CombatRollout,
    safe_batch: PvECombatBatch,
    *,
    seed: int = 1000,
) -> tuple[
    PvECombatBatch,
    torch.Tensor | None,
    PvECombatBatch,
    torch.Tensor,
    tuple[int, ...] | None,
    list[str],
    int,
]:
    """Autonomously determine reactive vs temporal nature & harvest cliff-edge data from simulator!

    Returns:
      (patch_batch, patch_tick_mask, probe_batch, safe_tick_mask, candidate_cols, causal_levers, rollouts_used)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = fail_specs.max_hp.device
    rollouts_used = 0

    cl_specs = fail_specs.slice_indices(cluster.rescued_indices)
    cl_batch = _slice_batch(fail_rollout.batch, cluster.rescued_indices)
    n_cl = cl_specs.max_hp.shape[0]

    # Build exact rescue-tick mask [N_cl, T] and alive-tick mask (excludes dead corpse ticks!)
    rescue_mask = torch.zeros((n_cl, sim.seq_len), dtype=torch.bool, device=device)
    rescue_mask[torch.arange(n_cl, device=device), cluster.rescue_ticks] = True
    dt_cl = fail_rollout.death_tick[cluster.rescued_indices]
    dt_cl_safe = torch.where(dt_cl >= 0, dt_cl, torch.full_like(dt_cl, sim.seq_len - 1))
    t_grid = torch.arange(sim.seq_len, device=device).unsqueeze(0).expand(n_cl, sim.seq_len)
    alive_mask = t_grid <= dt_cl_safe.unsqueeze(1)

    # 1. Automatically test whether this failure cluster is STRICTLY TEMPORAL (lag > 0)!
    #    Check strictly on alive ticks (never dead corpse ticks!) + verify t=0 does NOT rescue it!
    f_cl = cl_batch.to_features(policy).detach()
    probe_lag_ed = FastRlg3SlotEditor()
    det_lag, _, _ = probe_lag_ed._detect_temporal_lag(
        f_cl, rescue_mask, max_lag=2, valid_tick_mask=alive_mask
    )

    if det_lag > 0:
        # Strictly multi-tick temporal circuit (e.g. 2-tick sniper telegraph -> prot_missiles)!
        # Roll out cl_specs WITH the 1-tick rescue applied so ALL 16 ticks stay cleanly alive
        # (zero corpse ticks in the training sequence!), firing strictly on `rescue_mask`!
        ro_rescued = sim.rollout(
            policy,
            cl_specs,
            override_tick=cluster.rescue_ticks,
            override_head=cluster.head_group,
            override_class=cluster.action_class,
            override_window=1,
        )
        rollouts_used += 1
        safe_mask = torch.ones(safe_batch.obs_f32.shape[:2], dtype=torch.bool, device=device)
        return (
            ro_rescued.batch,
            rescue_mask,
            safe_batch,
            safe_mask,
            None,
            [f"temporal_lag_{det_lag}t"],
            rollouts_used,
        )

    # 2. Reactive survival circuit (lag == 0): run black-box coupled physical lever probing
    #    against the simulator's own survival-lift oracle (ZERO hardcoded rule masks!)!
    n_sc = min(32, n_cl)
    sc_specs = cl_specs.slice_indices(torch.arange(n_sc, device=device))
    base_needs, base_ro, r_u = _sim_blackbox_rescue_oracle(
        sim, policy, sc_specs, cluster.head_group, cluster.action_class
    )
    rollouts_used += r_u
    base_feat = base_ro.batch.to_features(policy).detach()

    causal_levers: list[str] = []
    causal_changed_mask: torch.Tensor | None = None
    noncausal_changed_mask: torch.Tensor | None = None
    for lever in SIM_PHYSICAL_LEVERS:
        cf_specs = sim.perturb_spec_lever(sc_specs, lever, gen)
        cf_needs, cf_ro, r_l = _sim_blackbox_rescue_oracle(
            sim, policy, cf_specs, cluster.head_group, cluster.action_class
        )
        rollouts_used += r_l
        flip_rate = float((base_needs & (~cf_needs)).to(torch.float32).mean().item())
        cf_feat = cf_ro.batch.to_features(policy).detach()
        changed = (cf_feat[:, 0, :] - base_feat[:, 0, :]).abs().amax(dim=0) > 1e-5
        if flip_rate >= 0.15:
            causal_levers.append(lever)
            causal_changed_mask = changed if causal_changed_mask is None else (causal_changed_mask | changed)
        else:
            if lever in ("boss_hp", "walk_grid"):
                noncausal_changed_mask = changed if noncausal_changed_mask is None else (noncausal_changed_mask | changed)

    if causal_changed_mask is not None and noncausal_changed_mask is not None:
        causal_changed_mask = causal_changed_mask & (~noncausal_changed_mask)

    # Deduplicate exact collinear clones (e.g. 12 identical backpack slots) among lever-active cols!
    candidate_cols: tuple[int, ...] | None = None
    if causal_changed_mask is not None and bool(causal_changed_mask.any().item()):
        raw_cands = torch.nonzero(causal_changed_mask, as_tuple=False).squeeze(-1).tolist()
        comb_f = torch.cat(
            [f_cl[:, :3].reshape(-1, 625), safe_batch.to_features(policy).detach()[:, :4].reshape(-1, 625)], dim=0
        )[:, raw_cands]
        mu_c = comb_f.mean(dim=0, keepdim=True)
        sd_c = comb_f.std(dim=0, keepdim=True)
        xc_u = (comb_f - mu_c) / (sd_c.clamp(min=1e-5) * (comb_f.shape[0] ** 0.5))
        kept: list[int] = []
        vecs: list[torch.Tensor] = []
        for local_i, col in enumerate(raw_cands):
            if float(sd_c[0, local_i].item()) < 1e-5:
                continue
            v = xc_u[:, local_i]
            if any(abs(float((v * prev).sum().item())) > 0.998 for prev in vecs):
                continue
            kept.append(col)
            vecs.append(v)
        candidate_cols = tuple(kept) if kept else None

    # 3. Harvest physically valid cliff-edge counterfactual positives & negatives across account tiers!
    pos_batches: list[PvECombatBatch] = []
    neg_batches: list[PvECombatBatch] = [safe_batch]
    # Time-match safe_batch ticks [0..4] (plus all alive ticks) so no boss-HP clock leak exists!
    safe_init_m = torch.zeros(safe_batch.obs_f32.shape[:2], dtype=torch.bool, device=device)
    safe_init_m[:, 0:4] = True
    neg_masks: list[torch.Tensor] = [safe_init_m]

    # Include the original failing cluster episodes
    pos_batches.append(cl_batch)

    # Cross-tier rescaled positives (forces scale-invariant ratios instead of raw hp/99!)
    h_n = min(32, n_cl)
    tier_idx = torch.randint(0, n_cl, (h_n,), generator=gen, device=device)
    tier_specs = sim.perturb_spec_lever(cl_specs.slice_indices(tier_idx), "account_tier", gen)
    tier_specs = sim.perturb_spec_lever(tier_specs, "walk_grid", gen)
    tier_specs = sim.perturb_spec_lever(tier_specs, "boss_hp", gen)
    t_needs, t_ro, r_t = _sim_blackbox_rescue_oracle(
        sim, policy, tier_specs, cluster.head_group, cluster.action_class
    )
    rollouts_used += r_t
    if bool(t_needs.any().item()):
        p_idx = torch.nonzero(t_needs, as_tuple=False).squeeze(-1)
        pos_batches.append(_slice_batch(t_ro.batch, p_idx))

    # Lever-perturbed cliff-edge counterfactuals!
    for lever in causal_levers:
        idx = torch.randint(0, n_cl, (h_n,), generator=gen, device=device)
        base_s = sim.perturb_spec_lever(cl_specs.slice_indices(idx), "walk_grid", gen)
        base_s = sim.perturb_spec_lever(base_s, "account_tier", gen)
        base_s = sim.perturb_spec_lever(base_s, "boss_hp", gen)
        cf_s = sim.perturb_spec_lever(base_s, lever, gen)
        cf_needs, cf_ro, r_c = _sim_blackbox_rescue_oracle(
            sim, policy, cf_s, cluster.head_group, cluster.action_class
        )
        rollouts_used += r_c
        safe_ep = ~cf_needs
        if bool(safe_ep.any().item()):
            n_idx = torch.nonzero(safe_ep, as_tuple=False).squeeze(-1)
            neg_batches.append(_slice_batch(cf_ro.batch, n_idx))
            # Use ONLY t=0..1 on lever-perturbed safe episodes (exact clean intervened state!)
            nm = torch.zeros((n_idx.shape[0], sim.seq_len), dtype=torch.bool, device=device)
            nm[:, 0:2] = True
            neg_masks.append(nm)
        # Only harvest cliff positives from continuous stat levers (hp_ratio, pray_ratio, boss_max_hit)
        # so discrete mode flips like overhead_prayer don't leak self-sabotaged states into pos_batches!
        if lever in ("hp_ratio", "pray_ratio", "boss_max_hit") and bool(cf_needs.any().item()):
            p_idx = torch.nonzero(cf_needs, as_tuple=False).squeeze(-1)
            pos_batches.append(_slice_batch(cf_ro.batch, p_idx))

    patch_batch_all = _concat_batches(pos_batches)
    probe_batch_all = _concat_batches(neg_batches)
    safe_mask_all = torch.cat(neg_masks, dim=0)

    # Use strictly t=0 (the exact pre-action state before policy mutates ovh/hp) for reactive positives!
    patch_prefix = PvECombatBatch(
        obs_f32=patch_batch_all.obs_f32[:, :1].clone(),
        inv_tokens=patch_batch_all.inv_tokens[:, :1].clone(),
        walk_grid=patch_batch_all.walk_grid[:, :1].clone(),
    )
    return (
        patch_prefix,
        None,
        probe_batch_all,
        safe_mask_all,
        candidate_cols,
        causal_levers,
        rollouts_used,
    )


def run_autonomous_rsi_loop(
    sim: ObsV3CombatSim,
    base_model: RLG3Policy,
    train_specs: CombatEpisodeSpec,
    val_specs: CombatEpisodeSpec,
    *,
    use_slot_compiler: bool = True,
    max_rounds: int = 5,
    target_win_rate: float = 0.94,
    seed: int = 2026,
    verbose: bool = True,
) -> tuple[RLG3Policy, RSIRunSummary]:
    """Full autonomous closed-loop black-box RSI engine (with optional BPTT AdamW ablation)."""
    t_start = time.perf_counter()
    method_name = "autonomous_ws_rsi" if use_slot_compiler else "blackbox_adam_rsi"

    cur_model = copy.deepcopy(base_model)
    slot_editor = FastRlg3SlotEditor(enc_pairs=1, gru_slots=2, actor_pairs=1, max_steps=110)
    adam_editor = RLG3AdamEditor(lr=8e-4, max_steps=80)

    # Evaluate untouched base policy on held-out val_specs (for gatekeeper regression anchor!)
    base_val_ro = sim.rollout(base_model, val_specs)
    base_won_mask = base_val_ro.won.clone()
    cur_val_win, _, cur_v_drift, cur_per_enc = evaluate_policy_in_sim(
        sim, cur_model, base_model, val_specs, base_won_mask
    )

    summary = RSIRunSummary(
        method=method_name,
        initial_val_win=cur_val_win,
        final_val_win=cur_val_win,
        final_per_encounter=cur_per_enc,
        base_won_retention=1.0,
        final_critic_v_drift=cur_v_drift,
    )
    total_sim_rollouts = 1

    if verbose:
        print(
            f"\n[{method_name}] Start held-out win={cur_val_win*100:.1f}% | "
            + " ".join(f"{k}={v*100:.1f}%" for k, v in cur_per_enc.items())
        )

    skipped_actions: set[tuple[int, int]] = set()

    for r_idx in range(1, max_rounds + 1):
        if cur_val_win >= target_win_rate:
            if verbose:
                print(f"  [Round {r_idx}] Target win rate {target_win_rate*100:.1f}% reached — converged!")
            break

        # Step 1: Roll out current policy on black-box train_specs & harvest unlabeled failures!
        tr_ro = sim.rollout(cur_model, train_specs)
        total_sim_rollouts += 1
        fail_idx = torch.nonzero(~tr_ro.won, as_tuple=False).squeeze(-1)
        win_idx = torch.nonzero(tr_ro.won, as_tuple=False).squeeze(-1)
        if fail_idx.numel() < 4:
            if verbose:
                print(f"  [Round {r_idx}] <4 failures remaining on train_specs — converged!")
            break

        # Cap failure screening batch at 96 for speed
        if fail_idx.numel() > 96:
            fail_idx = fail_idx[:96]
        fail_specs = train_specs.slice_indices(fail_idx)
        fail_ro = sim.rollout(cur_model, fail_specs)
        total_sim_rollouts += 1
        safe_batch = _slice_batch(tr_ro.batch, win_idx[:96] if win_idx.numel() > 96 else win_idx)

        # Step 2: Autonomous counterfactual action-rescue clustering!
        clusters, r_disc = discover_rescue_clusters(
            sim, cur_model, fail_specs, fail_ro, skip_actions=skipped_actions
        )
        total_sim_rollouts += r_disc
        if not clusters:
            if verbose:
                print(f"  [Round {r_idx}] No actionable single-head rescue cluster found — stopping.")
            break

        top_cluster = clusters[0]

        # Step 3: Autonomous lag detection + black-box simulator lever probing!
        (
            patch_batch,
            patch_tick_mask,
            probe_batch,
            safe_tick_mask,
            cand_cols,
            causal_levers,
            r_probe,
        ) = probe_cluster_and_prepare_training_data(
            sim,
            cur_model,
            top_cluster,
            fail_specs,
            fail_ro,
            safe_batch,
            seed=seed + 100 * r_idx,
        )
        total_sim_rollouts += r_probe

        # Step 4: Compile candidate weight-space patch (working on a clean copy for rollback safety!)
        cand_model = copy.deepcopy(cur_model)
        cand_slot_editor = copy.deepcopy(slot_editor)
        t_c0 = time.perf_counter()
        with torch.no_grad():
            f_patch = patch_batch.to_features(cand_model)
            f_probe = probe_batch.to_features(cand_model)

        if use_slot_compiler:
            st = cand_slot_editor.apply_circuit(
                cand_model,
                circuit_idx=r_idx - 1,
                circuit_name=f"RSI_R{r_idx}_{top_cluster.action_label}",
                target_head_group=top_cluster.head_group,
                target_class=top_cluster.action_class,
                feat_patch=f_patch,
                feat_probe=f_probe,
                safe_tick_mask=safe_tick_mask,
                candidate_input_cols=cand_cols,
                patch_tick_mask=patch_tick_mask,
            )
        else:
            st = adam_editor.apply_circuit(
                cand_model,
                circuit_idx=r_idx - 1,
                circuit_name=f"RSI_R{r_idx}_{top_cluster.action_label}",
                target_head_group=top_cluster.head_group,
                target_class=top_cluster.action_class,
                feat_patch=f_patch,
                feat_probe=f_probe,
                safe_tick_mask=safe_tick_mask,
                patch_tick_mask=patch_tick_mask,
            )
        compile_wall = time.perf_counter() - t_c0
        compile_gflops = (2.0 * st.total_macs) / 1e9

        # Step 5: Strict held-out Gatekeeper Verification & Commit/Rollback!
        gk = gatekeeper_verify(
            sim,
            cand_model,
            cur_model,
            base_model,
            val_specs,
            base_won_mask,
            cur_val_win,
            max_critic_drift=0.35 if use_slot_compiler else 10.0,  # let AdamW show its real trade-off!
        )
        total_sim_rollouts += 1

        rec = RSIRoundRecord(
            round_idx=r_idx,
            discovered_action=top_cluster.action_label,
            head_group=top_cluster.head_group,
            action_class=top_cluster.action_class,
            cluster_size=top_cluster.rescue_count,
            detected_lag=st.detected_lag,
            causal_levers=causal_levers,
            discovered_enc_cols=[(feature_label(c), w) for c, w in st.discovered_enc_cols[:7]],
            allocated_units=st.allocated_units,
            compile_gflops=compile_gflops,
            compile_eff_eqf=st.eff_equiv_fwd,
            compile_wall_sec=compile_wall,
            params_touched=st.params_touched,
            sim_rollouts_used=1 + 1 + r_disc + r_probe + 1,
            gatekeeper=gk,
        )
        summary.rounds.append(rec)
        summary.total_compile_gflops += compile_gflops

        if gk.accepted:
            cur_model = cand_model
            slot_editor = cand_slot_editor
            cur_val_win = gk.val_win_after
            summary.final_val_win = gk.val_win_after
            summary.final_per_encounter = gk.per_encounter_after
            summary.base_won_retention = gk.base_won_retention
            summary.final_critic_v_drift = gk.critic_v_max_drift
            summary.total_params_touched += st.params_touched
            skipped_actions.clear()  # Re-enable previously-blocked actions now that policy state improved!
        else:
            # Roll back cleanly and skip this action until another round succeeds!
            skipped_actions.add((top_cluster.head_group, top_cluster.action_class))

        if verbose:
            status = "COMMIT" if gk.accepted else f"ROLLBACK ({gk.reason})"
            cols_s = ", ".join(f"{lbl}({w:+.2f})" for lbl, w in rec.discovered_enc_cols[:5])
            print(
                f"  [Round {r_idx}] {status:<10} | action={top_cluster.action_label:<14} (n={top_cluster.rescue_count:2d}, lag={st.detected_lag}) "
                f"| win {gk.val_win_before*100:5.1f}% -> {gk.val_win_after*100:5.1f}% "
                f"| ret={gk.base_won_retention*100:5.1f}% | V(s)Dr={gk.critic_v_max_drift:.4f} "
                f"| {compile_gflops:6.1f} GFLOPs ({compile_wall:.2f}s)"
            )
            if cols_s:
                print(f"             sensors: {cols_s}")

    summary.total_wall_sec = time.perf_counter() - t_start
    summary.total_sim_rollouts = total_sim_rollouts
    return cur_model, summary


def run_blackbox_ppo_baseline(
    sim: ObsV3CombatSim,
    base_model: RLG3Policy,
    train_specs: CombatEpisodeSpec,
    val_specs: CombatEpisodeSpec,
    *,
    n_iters: int = 25,
    lr: float = 3e-4,
    kl_coef: float = 0.4,
    seed: int = 2026_9,
    verbose: bool = True,
) -> tuple[RLG3Policy, RSIRunSummary]:
    """Standard on-policy black-box RL (REINFORCE/PPO-style policy gradient + KL anchor) baseline."""
    t_start = time.perf_counter()
    model = copy.deepcopy(base_model)
    device = train_specs.max_hp.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    base_val_ro = sim.rollout(base_model, val_specs)
    base_won_mask = base_val_ro.won.clone()
    init_win, _, init_v_drift, init_per = evaluate_policy_in_sim(
        sim, model, base_model, val_specs, base_won_mask
    )

    editable = [
        model.enc_fc.weight, model.enc_fc.bias,
        model.enc_ln.weight, model.enc_ln.bias,
        model.gru.weight_ih, model.gru.weight_hh, model.gru.bias_ih, model.gru.bias_hh,
        model.actor_fc.weight, model.actor_fc.bias,
        model.actor_ln.weight, model.actor_ln.bias,
        model.head.weight, model.head.bias,
    ]
    opt = torch.optim.AdamW(editable, lr=lr, weight_decay=0.0)

    n_tr = train_specs.max_hp.shape[0]
    ep_macs = rlg3_full_fwd_macs_per_episode(model, sim.seq_len)
    total_macs = 0.0
    total_rollouts = 1

    best_model = copy.deepcopy(model)
    best_win = init_win

    for it in range(n_iters):
        # Collect stochastic on-policy trajectories directly from ObsV3CombatSim!
        ro = sim.rollout(model, train_specs, stochastic=True, gen=gen)
        total_rollouts += 1
        total_macs += n_tr * ep_macs

        with torch.no_grad():
            f_tr = ro.batch.to_features(model).detach()
            ref_logits = base_model(f_tr)
            # Standardized episode advantage
            ret = ro.reward
            adv = (ret - ret.mean()) / (ret.std().clamp(min=1e-4))
            adv = adv.unsqueeze(1).expand(n_tr, sim.seq_len)

        model.train()
        logits = model(f_tr)
        # Sum log-probs of taken actions across the 5 MultiDiscrete heads + KL anchor to base
        logp_sum = torch.zeros((n_tr, sim.seq_len), device=device)
        kl_sum = torch.zeros((n_tr, sim.seq_len), device=device)
        for h_i, (lo, hi) in enumerate(ACTION_HEAD_RANGES):
            lp_h = F.log_softmax(logits[..., lo:hi], dim=-1)
            lp_ref = F.log_softmax(ref_logits[..., lo:hi], dim=-1)
            taken = ro.actions[..., h_i].unsqueeze(-1)
            logp_sum = logp_sum + lp_h.gather(-1, taken).squeeze(-1)
            kl_sum = kl_sum + (lp_ref.exp() * (lp_ref - lp_h)).sum(dim=-1).clamp(min=0.0)

        loss = -(logp_sum * adv).mean() + kl_coef * kl_sum.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editable, 1.0)
        opt.step()
        model.eval()
        total_macs += 3.0 * n_tr * ep_macs

        if (it + 1) % 5 == 0 or it == n_iters - 1:
            w, _, _, _ = evaluate_policy_in_sim(sim, model, base_model, val_specs, base_won_mask)
            total_rollouts += 1
            if w > best_win:
                best_win = w
                best_model = copy.deepcopy(model)

    fin_win, fin_ret, fin_vd, fin_per = evaluate_policy_in_sim(
        sim, best_model, base_model, val_specs, base_won_mask
    )
    wall = time.perf_counter() - t_start
    gflops = (2.0 * total_macs) / 1e9
    if verbose:
        print(
            f"\n[blackbox_ppo_rl]   {n_iters} iters | win {init_win*100:.1f}% -> {fin_win*100:.1f}% "
            f"| ret={fin_ret*100:.1f}% | V(s)Dr={fin_vd:.4f} | {gflops:.1f} GFLOPs ({wall:.2f}s)"
        )
    return best_model, RSIRunSummary(
        method="blackbox_ppo_rl",
        initial_val_win=init_win,
        final_val_win=fin_win,
        final_per_encounter=fin_per,
        base_won_retention=fin_ret,
        final_critic_v_drift=fin_vd,
        total_compile_gflops=gflops,
        total_wall_sec=wall,
        total_sim_rollouts=total_rollouts,
        total_params_touched=sum(p.numel() for p in editable),
    )
