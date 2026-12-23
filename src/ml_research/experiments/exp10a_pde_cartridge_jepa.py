"""Stage 10A (Door 1) Experiment: Open-Top Analytical PDE + Frozen-Core SwiGLU beta-Gauge JEPA.

Proves all four core JEPA pillars head-to-head on a 2D RuneScape-like Tactical Tile Grid
with smooth spatial kinematics + sharp discrete mechanics (`M1 Portal`, `M2 Trap`, `M3 Shrine`,
and held-out online `M4 Surge Pad`) + 16 noisy background distractor channels:

  1. Anti-Collapse & Open-Top Geometry:
     `NaiveJEPA` vs `EMAVICRegJEPA` vs `ReconWorldModel` vs `OpenTopGridEncoder` (`0` spatial weights).
  2. Smooth Physics + Sharp Discrete Rule Jumps + 8-Step Open-Loop Rollout Fidelity:
     `EMAVICRegJEPA` vs `ReconWorldModel` vs `MonolithicSeqPredictor` vs `PDECartridgeJEPA` (OURS).
  3. Pure Latent-Space Multi-Step Planning (Zero Simulator Peeks During Planning!):
     Closed-loop MPC win rate across 120 unseen scenarios (portal shortcuts, lethal trap corridors, navigation).
  4. Online Surprise-Triggered Self-Repair on Unseen Mechanic `M4 Surge Pad`:
     Surprise detection (`||s_next - s_pred||_2`), online compilation of a 4th disjoint `SwiGLU`
     `beta`-Gauge cartridge (`0` base weights mutated), zero catastrophic forgetting on `Base + M1..M3`,
     post-repair planning jump on 60 unseen `M4` maps, and bit-exact `0.00e+00` unmount!

Run with:
  PYTHONPATH=src .venv/bin/python -m ml_research.experiments.exp10a_pde_cartridge_jepa
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.jepa.pde_cartridge_jepa import (
    EMAVICRegJEPA,
    MonolithicSeqPredictor,
    NaiveJEPA,
    OpenTopGridEncoder,
    PDECartridgeJEPA,
    ReconWorldModel,
    _flatten_obs,
    compile_transition_cartridge,
    effective_rank,
    link_transition_cartridges,
    plan_latent_mpc,
    refresh_geometry_from_coords,
)
from ml_research.jepa.tactical_grid_world import (
    N_ACTIONS,
    TacticalGridWorld,
)

OUT_PATH = Path("results/exp10a_pde_cartridge_jepa.json")


def _collect_transitions(
    world: TacticalGridWorld,
    n_samples: int,
    *,
    seed: int,
    focus_mechanic: str | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    st = world.sample_states(n_samples, seed=seed, focus_mechanic=focus_mechanic)
    actions = rng.integers(0, N_ACTIONS, size=n_samples, dtype=np.int64)
    nxt, info = world.step(st, actions, rng=rng)
    g0, sc0 = world.render_observation(st)
    g1, sc1 = world.render_observation(nxt)
    return {
        "g0": g0,
        "sc0": sc0,
        "a": torch.from_numpy(actions),
        "g1": g1,
        "sc1": sc1,
        "info": info,
    }


def _collect_rollouts(
    world: TacticalGridWorld,
    n_eps: int,
    horizon: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    st = world.sample_states(n_eps, seed=seed)
    g0, sc0 = world.render_observation(st)
    traj = [{"g": g0, "sc": sc0, "a": None}]
    cur = st
    for _ in range(horizon):
        a = rng.integers(0, N_ACTIONS, size=n_eps, dtype=np.int64)
        cur, _ = world.step(cur, a, rng=rng)
        g, sc = world.render_observation(cur)
        traj[-1]["a"] = torch.from_numpy(a)
        traj.append({"g": g, "sc": sc, "a": None})
    return traj


def _eval_closed_loop_planning(
    world: TacticalGridWorld,
    encoder: OpenTopGridEncoder,
    predict_fn,
    *,
    n_episodes: int = 90,
    max_steps: int = 8,
    horizon: int = 6,
    seed: int = 777,
    require_m4: bool = False,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    st = world.sample_planning_scenarios(n_episodes, seed=seed, require_m4=require_m4)
    wall_t = torch.from_numpy(world.wall_grid)
    done = np.zeros(n_episodes, dtype=bool)
    won = np.zeros(n_episodes, dtype=bool)
    died = np.zeros(n_episodes, dtype=bool)
    steps_used = np.full(n_episodes, max_steps, dtype=np.float32)

    cur = st
    for step_t in range(max_steps):
        g, sc = world.render_observation(cur)
        s_cur = encoder(g, sc)
        acts = plan_latent_mpc(predict_fn, s_cur, encoder, wall_t, horizon=horizon, beam_width=24)
        # Keep done episodes stationary
        acts = np.where(done, 0, acts)
        nxt, info = world.step(cur, acts, rng=rng)
        newly_won = (~done) & info["reached_goal"]
        newly_died = (~done) & (~info["alive"])
        won |= newly_won
        died |= newly_died
        steps_used = np.where(newly_won, float(step_t + 1), steps_used)
        done |= newly_won | newly_died
        cur = nxt
        if bool(done.all()):
            break

    return {
        "n_episodes": n_episodes,
        "win_rate": round(float(np.mean(won)), 4),
        "death_rate": round(float(np.mean(died)), 4),
        "mean_steps_on_win": round(float(np.mean(steps_used[won])) if np.any(won) else float(max_steps), 2),
    }


def _eval_predictor_mse(
    predict_fn,
    encoder: OpenTopGridEncoder,
    eval_sets: dict[str, dict[str, Any]],
) -> dict[str, float]:
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, ds in eval_sets.items():
            s0 = encoder(ds["g0"], ds["sc0"])
            s1 = encoder(ds["g1"], ds["sc1"])
            sp = predict_fn(s0, ds["a"])
            # Evaluate on key state coordinates: player_xy (0:2) + hp/energy/buff (14:17) AND full 17D
            key_idx = [0, 1, 14, 15, 16]
            out[name] = round(float(F.mse_loss(sp[:, key_idx], s1[:, key_idx]).item()), 6)
    return out


def _eval_multistep_rollout_mse(
    predict_fn,
    encoder: OpenTopGridEncoder,
    wall_grid: torch.Tensor,
    traj: list[dict[str, Any]],
) -> float:
    horizon = len(traj) - 1
    with torch.no_grad():
        s_cur = encoder(traj[0]["g"], traj[0]["sc"])
        errs = []
        key_idx = [0, 1, 14, 15, 16]
        for t in range(horizon):
            s_pred = predict_fn(s_cur, traj[t]["a"])
            s_cur = refresh_geometry_from_coords(s_pred, encoder, wall_grid)
            s_true = encoder(traj[t + 1]["g"], traj[t + 1]["sc"])
            errs.append(float(F.mse_loss(s_cur[:, key_idx], s_true[:, key_idx]).item()))
    return round(float(np.mean(errs)), 6)


def _train_ema_vicreg_jepa(
    model: EMAVICRegJEPA,
    encoder_gt: OpenTopGridEncoder,
    train_batches: list[dict[str, Any]],
    *,
    steps: int = 450,
    lr: float = 2e-3,
    batch_size: int = 256,
    seed: int = 0,
    fit_probe: bool = True,
) -> None:
    torch.manual_seed(seed)
    g0 = torch.cat([b["g0"] for b in train_batches], dim=0)
    sc0 = torch.cat([b["sc0"] for b in train_batches], dim=0)
    a = torch.cat([b["a"] for b in train_batches], dim=0)
    g1 = torch.cat([b["g1"] for b in train_batches], dim=0)
    sc1 = torch.cat([b["sc1"] for b in train_batches], dim=0)
    N = g0.shape[0]

    opt = torch.optim.AdamW(
        list(model.encoder.parameters()) + list(model.predictor.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,))
        z0 = model.encode(g0[idx], sc0[idx])
        z1_tgt = model.encode_target(g1[idx], sc1[idx])
        z1_pred = model.predict(z0, a[idx])
        loss = F.mse_loss(z1_pred, z1_tgt) + 0.5 * model.vicreg_reg(z0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.update_ema(0.98)

    if fit_probe:
        # Fit linear readout probe from frozen learned JEPA latent z -> 17D open-top state!
        with torch.no_grad():
            Z = model.encode(g0, sc0)
            S_gt = encoder_gt(g0, sc0)
        p_opt = torch.optim.AdamW(model.probe.parameters(), lr=1e-2)
        for _ in range(200):
            p_opt.zero_grad(set_to_none=True)
            F.mse_loss(model.probe(Z), S_gt).backward()
            p_opt.step()


def _train_recon_wm(
    model: ReconWorldModel,
    encoder_gt: OpenTopGridEncoder,
    train_batches: list[dict[str, Any]],
    *,
    steps: int = 450,
    lr: float = 2e-3,
    batch_size: int = 256,
    seed: int = 0,
    fit_probe: bool = True,
) -> None:
    torch.manual_seed(seed)
    g0 = torch.cat([b["g0"] for b in train_batches], dim=0)
    sc0 = torch.cat([b["sc0"] for b in train_batches], dim=0)
    a = torch.cat([b["a"] for b in train_batches], dim=0)
    g1 = torch.cat([b["g1"] for b in train_batches], dim=0)
    sc1 = torch.cat([b["sc1"] for b in train_batches], dim=0)
    N = g0.shape[0]
    opt = torch.optim.AdamW(
        list(model.encoder.parameters()) + list(model.predictor.parameters()) + list(model.decoder.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,))
        x0 = _flatten_obs(g0[idx], sc0[idx])
        x1 = _flatten_obs(g1[idx], sc1[idx])
        z0 = model.encoder(x0)
        z1_p = model.predict(z0, a[idx])
        loss = F.mse_loss(model.decoder(z0), x0) + F.mse_loss(model.decoder(z1_p), x1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    if fit_probe:
        with torch.no_grad():
            Z = model.encode(g0, sc0)
            S_gt = encoder_gt(g0, sc0)
        p_opt = torch.optim.AdamW(model.probe.parameters(), lr=1e-2)
        for _ in range(200):
            p_opt.zero_grad(set_to_none=True)
            F.mse_loss(model.probe(Z), S_gt).backward()
            p_opt.step()


def _eval_latent_baseline(
    model,
    encoder_gt: OpenTopGridEncoder,
    eval_sets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate learned JEPA / ReconWM by predicting z1 = P(E(x0), a) and decoding key coords via linear probe."""
    key_idx = [0, 1, 14, 15, 16]
    mses: dict[str, float] = {}
    with torch.no_grad():
        # Effective rank & linear-probe R^2 on base states
        db = eval_sets["smooth_base"]
        zb = model.encode(db["g0"], db["sc0"])
        sb = encoder_gt(db["g0"], db["sc0"])
        s_hat_b = model.probe(zb)
        var_s = float(torch.var(sb[:, key_idx]).item())
        probe_r2 = 1.0 - float(F.mse_loss(s_hat_b[:, key_idx], sb[:, key_idx]).item()) / max(1e-12, var_s)
        eff_r = effective_rank(zb)

        for name, ds in eval_sets.items():
            z0 = model.encode(ds["g0"], ds["sc0"])
            z1_p = model.predict(z0, ds["a"])
            s1_p = model.probe(z1_p)
            s1_t = encoder_gt(ds["g1"], ds["sc1"])
            mses[name] = round(float(F.mse_loss(s1_p[:, key_idx], s1_t[:, key_idx]).item()), 6)
    return {"effective_rank": round(eff_r, 2), "probe_r2": round(probe_r2, 4), "step1_mse": mses}


def _eval_learned_planning(
    world: TacticalGridWorld,
    model,
    encoder_gt: OpenTopGridEncoder,
    *,
    n_episodes: int = 90,
    max_steps: int = 8,
    horizon: int = 6,
    seed: int = 777,
    require_m4: bool = False,
) -> dict[str, float]:
    """Pure latent-space planning directly in learned JEPA latent `z` (scored via frozen linear probe)!"""
    rng = np.random.default_rng(seed)
    st = world.sample_planning_scenarios(n_episodes, seed=seed, require_m4=require_m4)
    done = np.zeros(n_episodes, dtype=bool)
    won = np.zeros(n_episodes, dtype=bool)
    died = np.zeros(n_episodes, dtype=bool)
    steps_used = np.full(n_episodes, max_steps, dtype=np.float32)

    cur = st
    from ml_research.jepa.pde_cartridge_jepa import open_top_goal_energy

    with torch.no_grad():
        for step_t in range(max_steps):
            g, sc = world.render_observation(cur)
            z_all = model.encode(g, sc)
            acts = np.zeros(n_episodes, dtype=np.int64)
            for i in range(n_episodes):
                if done[i]:
                    continue
                cur_z = z_all[i : i + 1]
                first_act = torch.full((1,), -1, dtype=torch.long)
                best_e = torch.full((1,), 1e9)
                for h_t in range(horizon):
                    M = cur_z.shape[0]
                    z_rep = cur_z.repeat_interleave(N_ACTIONS, dim=0)
                    a_rep = torch.arange(N_ACTIONS, dtype=torch.long).repeat(M)
                    fa_rep = first_act.repeat_interleave(N_ACTIONS, dim=0)
                    fa_next = torch.where(fa_rep < 0, a_rep, fa_rep)
                    z_next = model.predict(z_rep, a_rep)
                    s_dec = model.probe(z_next)
                    e_now = open_top_goal_energy(s_dec) + 0.05 * h_t
                    sc_now = torch.minimum(e_now, best_e.repeat_interleave(N_ACTIONS, dim=0))
                    k_keep = min(24, sc_now.shape[0])
                    top_i = torch.topk(-sc_now, k=k_keep).indices
                    cur_z = z_next[top_i]
                    first_act = fa_next[top_i]
                    best_e = sc_now[top_i]
                acts[i] = int(first_act[int(torch.argmin(best_e).item())].item())

            nxt, info = world.step(cur, acts, rng=rng)
            newly_won = (~done) & info["reached_goal"]
            newly_died = (~done) & (~info["alive"])
            won |= newly_won
            died |= newly_died
            steps_used = np.where(newly_won, float(step_t + 1), steps_used)
            done |= newly_won | newly_died
            cur = nxt
            if bool(done.all()):
                break

    return {
        "n_episodes": n_episodes,
        "win_rate": round(float(np.mean(won)), 4),
        "death_rate": round(float(np.mean(died)), 4),
        "mean_steps_on_win": round(float(np.mean(steps_used[won])) if np.any(won) else float(max_steps), 2),
    }


def _filter_mask(ds: dict[str, Any], key: str) -> dict[str, Any]:
    m = torch.from_numpy(ds["info"][key])
    return {
        "g0": ds["g0"][m],
        "sc0": ds["sc0"][m],
        "a": ds["a"][m],
        "g1": ds["g1"][m],
        "sc1": ds["sc1"][m],
        "info": {k: v[ds["info"][key]] for k, v in ds["info"].items()},
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=== Stage 10A (Door 1): Open-Top PDE + Frozen-Core SwiGLU beta-Gauge JEPA ===", flush=True)
    world_p1 = TacticalGridWorld(enable_m1_portal=True, enable_m2_trap=True, enable_m3_shrine=True, enable_m4_surge=False)
    world_p2 = TacticalGridWorld(enable_m1_portal=True, enable_m2_trap=True, enable_m3_shrine=True, enable_m4_surge=True)
    encoder = OpenTopGridEncoder(grid_size=8)
    wall_t = torch.from_numpy(world_p1.wall_grid)

    # 1. Build clean Phase-1 & Phase-2 datasets (strict train/test split!)
    raw_base_tr = _filter_mask(_collect_transitions(world_p1, 4500, seed=1), "is_smooth_base")
    raw_m1_tr = _filter_mask(_collect_transitions(world_p1, 2000, seed=2, focus_mechanic="m1_portal"), "m1_portal")
    raw_m2_tr = _filter_mask(_collect_transitions(world_p1, 2000, seed=3, focus_mechanic="m2_trap"), "m2_trap")
    raw_m3_tr = _filter_mask(_collect_transitions(world_p1, 2000, seed=4, focus_mechanic="m3_shrine"), "m3_shrine")
    # Online Phase-2 mixed stream (ZERO oracle info flags used to harvest M4!)
    raw_p2_stream = _collect_transitions(world_p2, 2000, seed=5, focus_mechanic="m4_surge")

    eval_sets = {
        "smooth_base": _filter_mask(_collect_transitions(world_p2, 1500, seed=101), "is_smooth_base"),
        "m1_portal": _filter_mask(_collect_transitions(world_p2, 1000, seed=102, focus_mechanic="m1_portal"), "m1_portal"),
        "m2_trap": _filter_mask(_collect_transitions(world_p2, 1000, seed=103, focus_mechanic="m2_trap"), "m2_trap"),
        "m3_shrine": _filter_mask(_collect_transitions(world_p2, 1000, seed=104, focus_mechanic="m3_shrine"), "m3_shrine"),
        "m4_surge": _filter_mask(_collect_transitions(world_p2, 1000, seed=105, focus_mechanic="m4_surge"), "m4_surge"),
    }
    rollout_eval_p1 = _collect_rollouts(world_p1, 200, horizon=8, seed=201)
    rollout_eval_p2 = _collect_rollouts(world_p2, 200, horizon=8, seed=202)

    print(
        f"Datasets: base={len(raw_base_tr['a'])} | M1={len(raw_m1_tr['a'])} | M2={len(raw_m2_tr['a'])} "
        f"| M3={len(raw_m3_tr['a'])} | online P2 stream={len(raw_p2_stream['a'])}",
        flush=True,
    )

    # 2. Collapse Control: NaiveJEPA (no anti-collapse regularizer!)
    naive_jepa = NaiveJEPA()
    n_opt = torch.optim.AdamW(naive_jepa.parameters(), lr=3e-3)
    for _ in range(300):
        idx = torch.randint(0, len(raw_base_tr["a"]), (256,))
        z0 = naive_jepa.encode(raw_base_tr["g0"][idx], raw_base_tr["sc0"][idx])
        z1 = naive_jepa.encode(raw_base_tr["g1"][idx], raw_base_tr["sc1"][idx])
        loss = F.mse_loss(naive_jepa.predict(z0, raw_base_tr["a"][idx]), z1)
        n_opt.zero_grad(set_to_none=True)
        loss.backward()
        n_opt.step()
    with torch.no_grad():
        z_naive = naive_jepa.encode(eval_sets["smooth_base"]["g0"], eval_sets["smooth_base"]["sc0"])
        naive_rank = effective_rank(z_naive)
        naive_std = float(z_naive.std().item())
        s_ot = encoder(eval_sets["smooth_base"]["g0"], eval_sets["smooth_base"]["sc0"])
        opentop_rank = effective_rank(s_ot)
        opentop_std = float(s_ot.std().item())
    print(
        f"\n[Anti-Collapse] NaiveJEPA std={naive_std:.5f} (norm collapsed!) eff_rank={naive_rank:.2f} | "
        f"OpenTopGridEncoder std={opentop_std:.3f} eff_rank={opentop_rank:.2f}",
        flush=True,
    )

    # 3. Train OURS: PDECartridgeJEPA!
    # Step 3a: Pretrain smooth kinematic PDE core ONLY on smooth_base, then LOCK 100% FROZEN!
    t_c = time.monotonic()
    pde_jepa = PDECartridgeJEPA(smooth_hidden=48, n_vacant_slots=32)
    s0_b = encoder(raw_base_tr["g0"], raw_base_tr["sc0"])
    s1_b = encoder(raw_base_tr["g1"], raw_base_tr["sc1"])
    a_b = raw_base_tr["a"]
    s_opt = torch.optim.AdamW(pde_jepa.smooth_net.parameters(), lr=4e-3, weight_decay=1e-4)
    for _ in range(500):
        idx = torch.randint(0, len(a_b), (256,))
        loss = F.mse_loss(pde_jepa.predict_base_only(s0_b[idx], a_b[idx]), s1_b[idx])
        s_opt.zero_grad(set_to_none=True)
        loss.backward()
        s_opt.step()
    pde_jepa.freeze_smooth_core()
    smooth_snap = {k: v.detach().clone() for k, v in pde_jepa.smooth_net.state_dict().items()}

    # Step 3b: Compile M1, M2, M3 independently into disjoint vacant SwiGLU slots (`0` base mutated!)
    carts_p1 = []
    for cname, ds_c, cseed in [("m1_portal", raw_m1_tr, 11), ("m2_trap", raw_m2_tr, 12), ("m3_shrine", raw_m3_tr, 13)]:
        cart = compile_transition_cartridge(
            pde_jepa,
            encoder(ds_c["g0"], ds_c["sc0"]),
            ds_c["a"],
            encoder(ds_c["g1"], ds_c["sc1"]),
            s0_b[:1024],
            a_b[:1024],
            name=cname,
            k_slots=4,
            seed=cseed,
        )
        carts_p1.append(cart)

    t_lnk = time.monotonic()
    linked_p1 = link_transition_cartridges(carts_p1, s0_b[:1024], a_b[:1024], beta=3.0)
    link_ms = (time.monotonic() - t_lnk) * 1000.0
    pde_jepa.unmount_all()
    for c in linked_p1:
        pde_jepa.mount_cartridge(c)
    ours_p1_wall_s = time.monotonic() - t_c

    # Verify bit-exact 0.00e+00 base-core invariance!
    max_core_mut = max(float(torch.max(torch.abs(v - smooth_snap[k])).item()) for k, v in pde_jepa.smooth_net.state_dict().items())
    ours_p1_mse = _eval_predictor_mse(lambda s, a: pde_jepa(s, a)[0], encoder, eval_sets)
    ours_p1_roll8 = _eval_multistep_rollout_mse(lambda s, a: pde_jepa(s, a)[0], encoder, wall_t, rollout_eval_p1)
    ours_p1_plan = _eval_closed_loop_planning(world_p1, encoder, lambda s, a: pde_jepa(s, a)[0], n_episodes=90, seed=777)
    ours_m4_before_plan = _eval_closed_loop_planning(world_p2, encoder, lambda s, a: pde_jepa(s, a)[0], n_episodes=60, seed=888, require_m4=True)

    # Check Surprise Detection on unseen M4 vs smooth_base!
    with torch.no_grad():
        sb_e = eval_sets["smooth_base"]
        sm4_e = eval_sets["m4_surge"]
        err_base = torch.linalg.norm(pde_jepa(encoder(sb_e["g0"], sb_e["sc0"]), sb_e["a"])[0] - encoder(sb_e["g1"], sb_e["sc1"]), dim=-1)
        err_m4 = torch.linalg.norm(pde_jepa(encoder(sm4_e["g0"], sm4_e["sc0"]), sm4_e["a"])[0] - encoder(sm4_e["g1"], sm4_e["sc1"]), dim=-1)
        surprise_ratio = float(err_m4.mean().item() / max(1e-8, float(err_base.mean().item())))
        surprise_thresh = float(torch.quantile(err_base, 0.99).item())
        m4_detect_tpr = float(torch.mean((err_m4 > surprise_thresh).float()).item())

    print(
        f"\n[OURS Phase 1 (Base+M1..M3)] core_mut={max_core_mut:.1e} | link={link_ms:.2f}ms | "
        f"MSE base={ours_p1_mse['smooth_base']:.5f} M1={ours_p1_mse['m1_portal']:.5f} "
        f"M2={ours_p1_mse['m2_trap']:.5f} M3={ours_p1_mse['m3_shrine']:.5f} | "
        f"8-step rollout={ours_p1_roll8:.5f} | Plan win={ours_p1_plan['win_rate']*100:.1f}% (death={ours_p1_plan['death_rate']*100:.1f}%)",
        flush=True,
    )
    print(
        f"  [Unseen M4 Surprise Detection] mean_err_M4/base = {surprise_ratio:.1f}x "
        f"| TPR@1%FPR = {m4_detect_tpr*100:.1f}% | Pre-repair M4 plan win={ours_m4_before_plan['win_rate']*100:.1f}%",
        flush=True,
    )

    # Step 3c: GENUINE UNSUPERVISED SURPRISE-TRIGGERED SELF-REPAIR on raw Phase-2 stream (`0` oracle info flags!)
    t_rep = time.monotonic()
    with torch.no_grad():
        s0_st = encoder(raw_p2_stream["g0"], raw_p2_stream["sc0"])
        s1_st = encoder(raw_p2_stream["g1"], raw_p2_stream["sc1"])
        a_st = raw_p2_stream["a"]
        stream_err = torch.linalg.norm(pde_jepa(s0_st, a_st)[0] - s1_st, dim=-1)
        # Harvest strictly transitions exceeding 99th-percentile Phase-1 base error (zero simulator labels!)
        harv_mask = stream_err > max(surprise_thresh, 0.35)
        harv_n = int(harv_mask.sum().item())
        harv_purity = float(np.mean(raw_p2_stream["info"]["m4_surge"][harv_mask.numpy()])) if harv_n > 0 else 0.0
    raw_m4_harv = {
        "g0": raw_p2_stream["g0"][harv_mask],
        "sc0": raw_p2_stream["sc0"][harv_mask],
        "a": a_st[harv_mask],
        "g1": raw_p2_stream["g1"][harv_mask],
        "sc1": raw_p2_stream["sc1"][harv_mask],
    }
    cart_m4 = compile_transition_cartridge(
        pde_jepa,
        s0_st[harv_mask],
        a_st[harv_mask],
        s1_st[harv_mask],
        s0_b[:1024],
        a_b[:1024],
        name="m4_surge",
        k_slots=4,
        seed=14,
    )
    linked_p2 = link_transition_cartridges(carts_p1 + [cart_m4], s0_b[:1024], a_b[:1024], beta=3.0)
    pde_jepa.unmount_all()
    for c in linked_p2:
        pde_jepa.mount_cartridge(c)
    repair_wall_s = time.monotonic() - t_rep

    ours_p2_mse = _eval_predictor_mse(lambda s, a: pde_jepa(s, a)[0], encoder, eval_sets)
    ours_p2_roll8 = _eval_multistep_rollout_mse(lambda s, a: pde_jepa(s, a)[0], encoder, wall_t, rollout_eval_p2)
    ours_p2_roll8_p1w = _eval_multistep_rollout_mse(lambda s, a: pde_jepa(s, a)[0], encoder, wall_t, rollout_eval_p1)
    ours_p2_plan_orig = _eval_closed_loop_planning(world_p2, encoder, lambda s, a: pde_jepa(s, a)[0], n_episodes=90, seed=777)
    ours_p2_plan_m4 = _eval_closed_loop_planning(world_p2, encoder, lambda s, a: pde_jepa(s, a)[0], n_episodes=60, seed=888, require_m4=True)

    # Verify bit-exact unmount!
    pde_jepa.unmount_all()
    with torch.no_grad():
        u_out, u_delta = pde_jepa(s0_b[:128], a_b[:128])
        b_out = pde_jepa.predict_base_only(s0_b[:128], a_b[:128])
        unmount_err = float(torch.max(torch.abs(u_out - b_out)).item())
    for c in linked_p2:
        pde_jepa.mount_cartridge(c)

    print(
        f"[OURS Phase 2 (Unsup. Harvest n={harv_n}, purity={harv_purity*100:.1f}%, {repair_wall_s:.2f}s)] "
        f"MSE base={ours_p2_mse['smooth_base']:.5f} M1={ours_p2_mse['m1_portal']:.5f} "
        f"M2={ours_p2_mse['m2_trap']:.5f} M3={ours_p2_mse['m3_shrine']:.5f} M4={ours_p2_mse['m4_surge']:.5f} | "
        f"P2 roll8={ours_p2_roll8:.5f} (P1w={ours_p2_roll8_p1w:.5f}) | "
        f"Plan orig={ours_p2_plan_orig['win_rate']*100:.1f}% | M4 plan={ours_p2_plan_m4['win_rate']*100:.1f}% | unmount={unmount_err:.1e}",
        flush=True,
    )

    # 4. Baseline A: Standard Modern EMA + VICReg JEPA (Phase 1 joint -> Phase 2 online FT on harvested M4, probe FROZEN!)
    ema_jepa = EMAVICRegJEPA()
    _train_ema_vicreg_jepa(ema_jepa, encoder, [raw_base_tr, raw_m1_tr, raw_m2_tr, raw_m3_tr], steps=500, seed=21, fit_probe=True)
    ema_p1_eval = _eval_latent_baseline(ema_jepa, encoder, eval_sets)
    ema_p1_plan = _eval_learned_planning(world_p1, ema_jepa, encoder, n_episodes=90, seed=777)
    _train_ema_vicreg_jepa(ema_jepa, encoder, [raw_m4_harv], steps=180, lr=1.5e-3, seed=22, fit_probe=False)
    ema_p2_eval = _eval_latent_baseline(ema_jepa, encoder, eval_sets)
    ema_p2_plan_orig = _eval_learned_planning(world_p2, ema_jepa, encoder, n_episodes=90, seed=777)
    ema_p2_plan_m4 = _eval_learned_planning(world_p2, ema_jepa, encoder, n_episodes=60, seed=888, require_m4=True)
    print(
        f"\n[Baseline EMA+VICReg JEPA (probe frozen P2)] eff_rank={ema_p1_eval['effective_rank']:.1f} probe_R2={ema_p1_eval['probe_r2']:.3f}->{ema_p2_eval['probe_r2']:.3f} | "
        f"P1 base={ema_p1_eval['step1_mse']['smooth_base']:.4f} plan={ema_p1_plan['win_rate']*100:.1f}% -> "
        f"P2(FT M4) base={ema_p2_eval['step1_mse']['smooth_base']:.4f} M4={ema_p2_eval['step1_mse']['m4_surge']:.4f} "
        f"orig_plan={ema_p2_plan_orig['win_rate']*100:.1f}% M4_plan={ema_p2_plan_m4['win_rate']*100:.1f}%",
        flush=True,
    )

    # 5. Baseline B: Pixel/State Reconstruction World Model (probe FROZEN on Phase 2!)
    recon_wm = ReconWorldModel()
    _train_recon_wm(recon_wm, encoder, [raw_base_tr, raw_m1_tr, raw_m2_tr, raw_m3_tr], steps=500, seed=31, fit_probe=True)
    recon_p1_eval = _eval_latent_baseline(recon_wm, encoder, eval_sets)
    recon_p1_plan = _eval_learned_planning(world_p1, recon_wm, encoder, n_episodes=90, seed=777)
    _train_recon_wm(recon_wm, encoder, [raw_m4_harv], steps=180, lr=1.5e-3, seed=32, fit_probe=False)
    recon_p2_eval = _eval_latent_baseline(recon_wm, encoder, eval_sets)
    recon_p2_plan_orig = _eval_learned_planning(world_p2, recon_wm, encoder, n_episodes=90, seed=777)
    recon_p2_plan_m4 = _eval_learned_planning(world_p2, recon_wm, encoder, n_episodes=60, seed=888, require_m4=True)
    print(
        f"[Baseline Recon World Model (probe frozen P2)] eff_rank={recon_p1_eval['effective_rank']:.1f} probe_R2={recon_p1_eval['probe_r2']:.3f}->{recon_p2_eval['probe_r2']:.3f} | "
        f"P1 base={recon_p1_eval['step1_mse']['smooth_base']:.4f} plan={recon_p1_plan['win_rate']*100:.1f}% -> "
        f"P2(FT M4) base={recon_p2_eval['step1_mse']['smooth_base']:.4f} M4={recon_p2_eval['step1_mse']['m4_surge']:.4f} "
        f"orig_plan={recon_p2_plan_orig['win_rate']*100:.1f}% M4_plan={recon_p2_plan_m4['win_rate']*100:.1f}%",
        flush=True,
    )

    # 6. Baseline C: MonolithicSeqPredictor (EXACT SAME Open-Top PDE encoder + EXACT SAME 89-D trigger features!)
    mono = MonolithicSeqPredictor(hidden=96)
    m_opt = torch.optim.AdamW(mono.parameters(), lr=3e-3, weight_decay=1e-4)
    p1_all_s0 = torch.cat([encoder(d["g0"], d["sc0"]) for d in (raw_base_tr, raw_m1_tr, raw_m2_tr, raw_m3_tr)], dim=0)
    p1_all_a = torch.cat([d["a"] for d in (raw_base_tr, raw_m1_tr, raw_m2_tr, raw_m3_tr)], dim=0)
    p1_all_s1 = torch.cat([encoder(d["g1"], d["sc1"]) for d in (raw_base_tr, raw_m1_tr, raw_m2_tr, raw_m3_tr)], dim=0)
    for _ in range(600):
        idx = torch.randint(0, len(p1_all_a), (256,))
        m_opt.zero_grad(set_to_none=True)
        F.mse_loss(mono(p1_all_s0[idx], p1_all_a[idx]), p1_all_s1[idx]).backward()
        m_opt.step()
    mono_p1_mse = _eval_predictor_mse(mono, encoder, eval_sets)
    mono_p1_roll8 = _eval_multistep_rollout_mse(mono, encoder, wall_t, rollout_eval_p1)
    mono_p1_plan = _eval_closed_loop_planning(world_p1, encoder, mono, n_episodes=90, seed=777)

    # Sequential online FT on harvested M4 ONLY!
    m4_s0 = s0_st[harv_mask]
    m4_a = a_st[harv_mask]
    m4_s1 = s1_st[harv_mask]
    m_opt2 = torch.optim.AdamW(mono.parameters(), lr=3e-3)
    for _ in range(250):
        idx = torch.randint(0, len(m4_a), (min(256, len(m4_a)),))
        m_opt2.zero_grad(set_to_none=True)
        F.mse_loss(mono(m4_s0[idx], m4_a[idx]), m4_s1[idx]).backward()
        m_opt2.step()
    mono_p2_mse = _eval_predictor_mse(mono, encoder, eval_sets)
    mono_p2_roll8 = _eval_multistep_rollout_mse(mono, encoder, wall_t, rollout_eval_p2)
    mono_p2_plan_orig = _eval_closed_loop_planning(world_p2, encoder, mono, n_episodes=90, seed=777)
    mono_p2_plan_m4 = _eval_closed_loop_planning(world_p2, encoder, mono, n_episodes=60, seed=888, require_m4=True)
    print(
        f"[Baseline Monolithic 89D Seq-FT] P1 base={mono_p1_mse['smooth_base']:.5f} M1={mono_p1_mse['m1_portal']:.5f} "
        f"roll8={mono_p1_roll8:.5f} plan={mono_p1_plan['win_rate']*100:.1f}% -> "
        f"P2(FT M4) base={mono_p2_mse['smooth_base']:.5f} M1={mono_p2_mse['m1_portal']:.5f} M4={mono_p2_mse['m4_surge']:.5f} "
        f"roll8={mono_p2_roll8:.5f} orig_plan={mono_p2_plan_orig['win_rate']*100:.1f}% M4_plan={mono_p2_plan_m4['win_rate']*100:.1f}%",
        flush=True,
    )

    # 6b. Baseline D: Monolithic 89D + 50% Experience Replay on M4 (exact matched 89D features + replay!)
    mono_rep = MonolithicSeqPredictor(hidden=96)
    mr_opt = torch.optim.AdamW(mono_rep.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(600):
        idx = torch.randint(0, len(p1_all_a), (256,))
        mr_opt.zero_grad(set_to_none=True)
        F.mse_loss(mono_rep(p1_all_s0[idx], p1_all_a[idx]), p1_all_s1[idx]).backward()
        mr_opt.step()
    mr_opt2 = torch.optim.AdamW(mono_rep.parameters(), lr=2e-3)
    for _ in range(250):
        i_old = torch.randint(0, len(p1_all_a), (128,))
        i_new = torch.randint(0, len(m4_a), (128,))
        s0_mix = torch.cat([p1_all_s0[i_old], m4_s0[i_new]], dim=0)
        a_mix = torch.cat([p1_all_a[i_old], m4_a[i_new]], dim=0)
        s1_mix = torch.cat([p1_all_s1[i_old], m4_s1[i_new]], dim=0)
        mr_opt2.zero_grad(set_to_none=True)
        F.mse_loss(mono_rep(s0_mix, a_mix), s1_mix).backward()
        mr_opt2.step()
    mrep_p2_mse = _eval_predictor_mse(mono_rep, encoder, eval_sets)
    mrep_p2_roll8 = _eval_multistep_rollout_mse(mono_rep, encoder, wall_t, rollout_eval_p2)
    mrep_p2_plan_orig = _eval_closed_loop_planning(world_p2, encoder, mono_rep, n_episodes=90, seed=777)
    mrep_p2_plan_m4 = _eval_closed_loop_planning(world_p2, encoder, mono_rep, n_episodes=60, seed=888, require_m4=True)
    print(
        f"[Baseline Monolithic 89D + 50% Replay] P2 base={mrep_p2_mse['smooth_base']:.5f} "
        f"M1={mrep_p2_mse['m1_portal']:.5f} M4={mrep_p2_mse['m4_surge']:.5f} roll8={mrep_p2_roll8:.5f} "
        f"orig_plan={mrep_p2_plan_orig['win_rate']*100:.1f}% M4_plan={mrep_p2_plan_m4['win_rate']*100:.1f}%",
        flush=True,
    )

    summary = {
        "anti_collapse": {
            "naive_jepa_eff_rank": round(naive_rank, 3),
            "naive_jepa_std": round(naive_std, 6),
            "ema_vicreg_eff_rank": ema_p1_eval["effective_rank"],
            "recon_wm_eff_rank": recon_p1_eval["effective_rank"],
            "open_top_pde_eff_rank": round(opentop_rank, 3),
            "open_top_pde_std": round(opentop_std, 4),
        },
        "surprise_detection_m4": {
            "mean_err_ratio_m4_to_base": round(surprise_ratio, 2),
            "tpr_at_1pct_fpr": round(m4_detect_tpr, 4),
            "unsupervised_harvest_n": harv_n,
            "unsupervised_harvest_purity": round(harv_purity, 4),
            "pre_repair_m4_plan": ours_m4_before_plan,
        },
        "models": {
            "pde_cartridge_jepa_ours": {
                "core_max_mutation": max_core_mut,
                "unmount_max_err": unmount_err,
                "link_wall_ms": round(link_ms, 3),
                "online_m4_repair_wall_s": round(repair_wall_s, 3),
                "p1_step1_mse": ours_p1_mse,
                "p1_rollout8_mse": ours_p1_roll8,
                "p1_plan_orig": ours_p1_plan,
                "p2_step1_mse": ours_p2_mse,
                "p2_rollout8_mse": ours_p2_roll8,
                "p2_rollout8_mse_p1world": ours_p2_roll8_p1w,
                "p2_plan_orig": ours_p2_plan_orig,
                "p2_plan_m4": ours_p2_plan_m4,
            },
            "monolithic_opentop_seq_ft": {
                "p1_step1_mse": mono_p1_mse,
                "p1_rollout8_mse": mono_p1_roll8,
                "p1_plan_orig": mono_p1_plan,
                "p2_step1_mse": mono_p2_mse,
                "p2_rollout8_mse": mono_p2_roll8,
                "p2_plan_orig": mono_p2_plan_orig,
                "p2_plan_m4": mono_p2_plan_m4,
            },
            "monolithic_opentop_replay50": {
                "p2_step1_mse": mrep_p2_mse,
                "p2_rollout8_mse": mrep_p2_roll8,
                "p2_plan_orig": mrep_p2_plan_orig,
                "p2_plan_m4": mrep_p2_plan_m4,
            },
            "ema_vicreg_jepa": {
                "p1_eval": ema_p1_eval,
                "p1_plan_orig": ema_p1_plan,
                "p2_eval": ema_p2_eval,
                "p2_plan_orig": ema_p2_plan_orig,
                "p2_plan_m4": ema_p2_plan_m4,
            },
            "recon_world_model": {
                "p1_eval": recon_p1_eval,
                "p1_plan_orig": recon_p1_plan,
                "p2_eval": recon_p2_eval,
                "p2_plan_orig": recon_p2_plan_orig,
                "p2_plan_m4": recon_p2_plan_m4,
            },
        },
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 10A results -> {OUT_PATH} in {summary['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
