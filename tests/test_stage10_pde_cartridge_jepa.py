"""Fast unit tests for Stage 10A (2D Tactical Tile Grid JEPA) and Stage 10B (274bot Tick-World JEPA)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml_research.jepa import (
    OpenTopGridEncoder,
    PDECartridgeJEPA,
    RS274TickJEPA,
    TacticalGridWorld,
    compile_rs_cartridge,
    compile_transition_cartridge,
    fit_cartridge_risk_down,
    init_rs_env,
    link_rs_cartridges,
    link_transition_cartridges,
    observe_rs_tick,
    step_rs_env,
)
from ml_research.worlds.pve_combat_sim import ObsV3CombatSim


def test_open_top_encoder_zero_params_and_distractor_invariance() -> None:
    """OpenTopGridEncoder has 0 trainable params, non-collapsed std, and exact 0.0 distractor drift."""
    world = TacticalGridWorld()
    enc = OpenTopGridEncoder(grid_size=8)
    assert sum(p.numel() for p in enc.parameters()) == 0

    st = world.sample_states(64, seed=7)
    g1, sc1 = world.render_observation(st)
    sc2 = sc1.clone()
    sc2[:, 3:] = torch.randn_like(sc2[:, 3:]) * 5.0  # scramble all 16 stochastic distractors!
    assert float(torch.max(torch.abs(sc1 - sc2)).item()) > 1.0

    s1 = enc(g1, sc1)
    s2 = enc(g1, sc2)
    assert s1.shape == (64, OpenTopGridEncoder.LATENT_DIM)
    assert float(torch.max(torch.abs(s1 - s2)).item()) == 0.0
    assert float(s1.std(dim=0).mean().item()) > 0.2


def test_stage10a_cartridge_zero_core_mutation_and_bit_exact_unmount() -> None:
    """Stage 10A transition cartridges never mutate smooth_net and unmount with exact 0.0 error."""
    torch.manual_seed(0)
    world = TacticalGridWorld()
    enc = OpenTopGridEncoder(grid_size=8)

    def _collect(n: int, seed: int, focus: str | None = None):
        rng = np.random.default_rng(seed)
        st = world.sample_states(n, seed=seed, focus_mechanic=focus)
        acts = rng.integers(0, 5, size=n, dtype=np.int64)
        nxt, info = world.step(st, acts, rng=rng)
        g0, sc0 = world.render_observation(st)
        g1, sc1 = world.render_observation(nxt)
        return enc(g0, sc0), torch.from_numpy(acts), enc(g1, sc1), info

    s0_all, a_all, s1_all, info_all = _collect(600, seed=1)
    sm = torch.from_numpy(
        ~(info_all["m1_portal"] | info_all["m2_trap"] | info_all["m3_shrine"] | info_all["m4_surge"])
    )
    s0_b, a_b, s1_b = s0_all[sm], a_all[sm], s1_all[sm]
    s0_1, a_1, s1_1, inf_1 = _collect(250, seed=2, focus="m1_portal")
    m1_m = torch.from_numpy(inf_1["m1_portal"])
    s0_1, a_1, s1_1 = s0_1[m1_m], a_1[m1_m], s1_1[m1_m]
    s0_2, a_2, s1_2, inf_2 = _collect(250, seed=3, focus="m2_trap")
    m2_m = torch.from_numpy(inf_2["m2_trap"])
    s0_2, a_2, s1_2 = s0_2[m2_m], a_2[m2_m], s1_2[m2_m]

    model = PDECartridgeJEPA(smooth_hidden=32, n_vacant_slots=16)
    opt = torch.optim.AdamW(model.smooth_net.parameters(), lr=5e-3)
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model.predict_base_only(s0_b, a_b), s1_b).backward()
        opt.step()
    model.freeze_smooth_core()
    snap = {k: v.detach().clone() for k, v in model.smooth_net.state_dict().items()}

    with torch.no_grad():
        base_out_before, _ = model(s0_b[:64], a_b[:64])
        m1_err_before = float(F.mse_loss(model(s0_1, a_1)[0], s1_1).item())

    c1 = compile_transition_cartridge(model, s0_1, a_1, s1_1, s0_b[:256], a_b[:256], name="m1", k_slots=4, steps=120, seed=11)
    c2 = compile_transition_cartridge(model, s0_2, a_2, s1_2, s0_b[:256], a_b[:256], name="m2", k_slots=4, steps=120, seed=12)
    linked = link_transition_cartridges([c1, c2], s0_b[:256], a_b[:256], beta=3.0)
    for c in linked:
        model.mount_cartridge(c)

    max_mut = max(float(torch.max(torch.abs(v - snap[k])).item()) for k, v in model.smooth_net.state_dict().items())
    assert max_mut == 0.0

    with torch.no_grad():
        m1_err_after = float(F.mse_loss(model(s0_1, a_1)[0], s1_1).item())
    assert m1_err_after < m1_err_before * 0.25

    model.unmount_all()
    with torch.no_grad():
        base_out_after, _ = model(s0_b[:64], a_b[:64])
    assert float(torch.max(torch.abs(base_out_after - base_out_before)).item()) == 0.0


def test_stage10b_rs_telegraph_shift_register_and_walk_grid_invariance() -> None:
    """RS274 open-top state tracks exact 2-tick rising-edge sniper lag and ignores all 225 walk_grid cols."""
    sim = ObsV3CombatSim(seq_len=10, sniper_delay=2)
    spec = sim.sample_specs(16, seed=9, encounter_probs=(0.0, 0.0, 0.0, 1.0))
    spec.sniper_cue_tick.fill_(3)  # pulse at tick 3 -> lag1 at tick 4 -> lag2 (lands!) at tick 5

    # Scramble walk_grid completely on a cloned spec and confirm 0.0 open-top drift!
    spec_alt = spec.slice_indices(torch.arange(16))
    spec_alt.walk_grid = 1.0 - spec_alt.walk_grid
    env = init_rs_env(spec)
    env_alt = init_rs_env(spec_alt)
    _, _, _, s_init = observe_rs_tick(env, sim)
    _, _, _, s_init_alt = observe_rs_tick(env_alt, sim)
    assert float(torch.max(torch.abs(s_init - s_init_alt)).item()) == 0.0

    # Walk ticks 0..5 with action 0 (attack) and verify exact rising-edge lag shift register!
    a0 = torch.zeros(16, dtype=torch.long)
    seen = {}
    for t in range(6):
        _, _, _, st = observe_rs_tick(env, sim)
        seen[t] = (float(st[0, 11].item()), float(st[0, 12].item()), float(st[0, 13].item()))
        env, info = step_rs_env(env, sim, a0)
        if t == 5:
            assert bool(info["sniper_lands"].all().item())
    assert seen[2] == (0.0, 0.0, 0.0)
    assert seen[3] == (1.0, 0.0, 0.0)  # rising_cue ON at tick 3
    assert seen[4] == (0.0, 1.0, 0.0)  # cue_lag1 ON at tick 4
    assert seen[5] == (0.0, 0.0, 1.0)  # cue_lag2 ON at tick 5 (bolt lands!)

    # Constant ranged boss (boss_style == 1, no sniper) must NEVER trigger a false rising cue!
    spec_ranged = sim.sample_specs(8, seed=12, encounter_probs=(0.0, 0.0, 1.0, 0.0))
    spec_ranged.boss_style.fill_(1)
    spec_ranged.sniper_cue_tick.fill_(-1)
    env_r = init_rs_env(spec_ranged)
    for _ in range(4):
        _, _, _, sr = observe_rs_tick(env_r, sim)
        assert float(sr[:, 11:14].abs().max().item()) == 0.0
        env_r, _ = step_rs_env(env_r, sim, torch.zeros(8, dtype=torch.long))


def test_stage10b_rs_cartridge_zero_mutation_unmount_and_bv_worst_branch() -> None:
    """RS274TickJEPA keeps 0.0 core mutation, 0.0 unmount err, and worst-case HP <= mean HP on RNG spikes."""
    torch.manual_seed(7)
    sim = ObsV3CombatSim(seq_len=12, sniper_delay=2)

    def _gather(probs, n_ep, seed, stoch=False):
        spec = sim.sample_specs(n_ep, seed=seed, encounter_probs=probs)
        env = init_rs_env(spec)
        g = torch.Generator().manual_seed(seed + 50)
        s0s, as_, s1s, hits, eats = [], [], [], [], []
        for _ in range(sim.seq_len):
            _, _, _, st = observe_rs_tick(env, sim)
            at = torch.randint(0, 7, (n_ep,), generator=g)
            en, inf = step_rs_env(env, sim, at, stochastic_rng=stoch, rng=g)
            _, _, _, sn = observe_rs_tick(en, sim)
            m = env.alive & (~env.killed)
            if bool(m.any().item()):
                s0s.append(st[m]); as_.append(at[m]); s1s.append(sn[m])
                hits.append(inf["unprot_hit"][m]); eats.append(inf["did_eat"][m])
            env = en
        return torch.cat(s0s), torch.cat(as_), torch.cat(s1s), torch.cat(hits), torch.cat(eats)

    s0_b, a_b, s1_b, _, e_b = _gather((1.0, 0.0, 0.0, 0.0), 80, 1, stoch=False)
    sm = ~e_b
    s0_b, a_b, s1_b = s0_b[sm], a_b[sm], s1_b[sm]
    s0_r, a_r, s1_r, h_r, e_r = _gather((0.0, 0.0, 1.0, 0.0), 140, 2, stoch=True)
    m_hit = h_r & (~e_r)
    m_eat = e_r & (~h_r)

    model = RS274TickJEPA(hidden=32, n_vacant_slots=16)
    opt = torch.optim.AdamW(model.smooth_net.parameters(), lr=5e-3)
    for _ in range(150):
        idx = torch.randint(0, len(a_b), (128,))
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model.predict_base_dyn(s0_b[idx], a_b[idx]), s1_b[idx, :6]).backward()
        opt.step()
    model.freeze_smooth_core()
    snap = {k: v.detach().clone() for k, v in model.smooth_net.state_dict().items()}

    with torch.no_grad():
        base_before, _ = model(s0_b[:64], a_b[:64])

    c_eat, _ = compile_rs_cartridge(model, s0_r[m_eat], a_r[m_eat], s1_r[m_eat], s0_b[:300], a_b[:300], name="eat", k_slots=4, steps=100, seed=1)
    c_rng, _ = compile_rs_cartridge(model, s0_r[m_hit], a_r[m_hit], s1_r[m_hit], s0_b[:300], a_b[:300], name="rng", k_slots=4, steps=100, seed=2)
    lc = link_rs_cartridges([c_eat, c_rng], s0_b[:300], a_b[:300], beta=3.0)
    for c in lc:
        model.mount_cartridge(c)
    wr_eat = fit_cartridge_risk_down(model, lc[0], s0_r[m_eat], a_r[m_eat], s1_r[m_eat], var_threshold=0.05)
    wr_rng = fit_cartridge_risk_down(model, lc[1], s0_r[m_hit], a_r[m_hit], s1_r[m_hit], var_threshold=0.05)
    assert float(np.linalg.norm(wr_eat)) == 0.0  # deterministic eat -> exact 0 risk dispersion!
    assert float(np.linalg.norm(wr_rng)) > 0.05  # heavy-tail RNG crit -> strictly positive risk dispersion!

    model.mount_cartridge(lc[0], risk_down=wr_eat)
    model.mount_cartridge(lc[1], risk_down=wr_rng)

    # Verify Boundary-Value worst branch predicts strictly lower HP than mean branch on unprotected RNG swings!
    with torch.no_grad():
        s_m, _ = model(s0_r[m_hit][:64], a_r[m_hit][:64], branch="mean")
        s_w, _ = model(s0_r[m_hit][:64], a_r[m_hit][:64], branch="worst")
    assert bool((s_w[:, 0] <= s_m[:, 0] + 1e-6).all().item())
    assert float((s_m[:, 0] - s_w[:, 0]).mean().item()) > 0.05

    # Core zero mutation + bit-exact unmount!
    max_mut = max(float(torch.max(torch.abs(v - snap[k])).item()) for k, v in model.smooth_net.state_dict().items())
    assert max_mut == 0.0
    model.unmount_all()
    with torch.no_grad():
        base_after, _ = model(s0_b[:64], a_b[:64])
    assert float(torch.max(torch.abs(base_after - base_before)).item()) == 0.0
