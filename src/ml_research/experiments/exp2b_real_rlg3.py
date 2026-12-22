"""Stage 2B: Real Untouched 701k-Param 274bot RLG3 Specimen Benchmark.

Evaluates our Stage 1–2A algorithms directly on the real PPO-trained `pve_general_gru_pre_ws.rlg`
checkpoint (sha256 2e7f5c98..., 2,806,240 B, H=256, 701,556 params):

  Part 1 (Forensic Audit + Fast Causal Localization on Real PPO Weights):
    - Audits real dormancy across all 256 enc / gru / actor units.
    - Benchmarks brute_force vs grad_eap_1pt vs grad_eap_sym vs hybrid_eap_refine vs
      subspace_grad_svd on 3 real PPO-learned combat behaviors (eat_food, prot_melee, attack_npc0).

  Part 2 (Automated Compilation vs. Real Hand-Compiled Production Binary & BPTT Baselines):
    - Sequentially compiles Circuit #1 (ppot safety sip -> consume_op=3, logit 21) and
      Circuit #2 (scale-invariant unprotected low-HP eat -> consume_op=1, logit 19) into
      untouched `pve_general_gru_pre_ws.rlg` with ZERO human neuron hand-picking!
    - Compares pre_ws, hand_compiled (`pve_general_gru_ws_ppot_eat.rlg`), rlg3_adam_replay,
      rlg3_lora_r4, and fast_rlg3_slot on held-out C1/C2 accuracy, 600-tick normal-PvE
      action flips, max & mean logit drift, critic V(s) drift, FLOPs, wall-clock time,
      and auto-discovered input features vs. hand-compiled feature equations!

Usage:
    uv run python -m ml_research.experiments.exp2b_real_rlg3
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml_research.editing.rlg3_editors import (
    FastRlg3SlotEditor,
    RLG3AdamEditor,
    RLG3LoRAEditor,
)
from ml_research.localization.patching import QueryCounter
from ml_research.models.rlg3_loader import ACTION_HEAD_RANGES, RLG3Policy
from ml_research.worlds.obsv3_probe import (
    circuit1_ppot_mask,
    circuit2_eat_mask,
    feature_label,
    sample_pve_combat_episodes,
)


class RLG3LocalizationOracle:
    """Query-counted GRU causal patching oracle for real 701k-param RLG3Policy."""

    def __init__(
        self,
        model: RLG3Policy,
        behavior_name: str,
        target_logit: int,
        target_head_group: int,
        feat_clean: torch.Tensor,
        feat_corrupt: torch.Tensor,
        eval_tick: int,
    ):
        self.model = model
        self.behavior_name = behavior_name
        self.target_logit = target_logit
        self.target_head_group = target_head_group
        self.feat_clean = feat_clean
        self.feat_corrupt = feat_corrupt
        self.eval_tick = eval_tick
        self.device = feat_clean.device
        self.counter = QueryCounter()

        # Other 4 heads' logit indices (for cross-head collateral drift measurement)
        self.other_head_logits = [
            i
            for h_i, (lo, hi) in enumerate(ACTION_HEAD_RANGES)
            if h_i != target_head_group
            for i in range(lo, hi)
        ]

        with torch.no_grad():
            self.clean_logits, cc = model.forward_with_cache(feat_clean)
            self.corrupt_logits, rc = model.forward_with_cache(feat_corrupt)
            self.clean_gru_h = cc["gru_h"]
            self.corrupt_gru_h = rc["gru_h"]
            self.clean_t = float(self.clean_logits[:, eval_tick, target_logit].mean().item())
            self.corrupt_t = float(self.corrupt_logits[:, eval_tick, target_logit].mean().item())
            self.full_delta = self.clean_t - self.corrupt_t

    @property
    def n(self) -> int:
        return self.model.hidden_dim

    @torch.no_grad()
    def eval_mask(self, keep_mask: torch.Tensor) -> float:
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_gru(self.feat_clean, self.corrupt_gru_h, keep_mask)
        cur = float(logits[:, self.eval_tick, self.target_logit].mean().item())
        return (cur - self.corrupt_t) / self.full_delta

    @torch.no_grad()
    def eval_subspace(self, basis: torch.Tensor) -> float:
        self.counter.n_fwd += 1
        logits = self.model.forward_circuit_gru_subspace(
            self.feat_clean, self.corrupt_gru_h, basis
        )
        cur = float(logits[:, self.eval_tick, self.target_logit].mean().item())
        return (cur - self.corrupt_t) / self.full_delta

    def gru_grads(self, use_clean: bool) -> torch.Tensor:
        self.counter.n_fwd += 1
        self.counter.n_bwd += 1
        feat = self.feat_clean if use_clean else self.feat_corrupt
        enc = torch.tanh(self.model.enc_ln(self.model.enc_fc(feat)))
        h = torch.zeros((feat.shape[0], self.n), device=feat.device, dtype=feat.dtype)
        h_states = []
        for t in range(self.eval_tick + 1):
            h = self.model.gru(enc[:, t], h)
            h_states.append(h)
        h_eval = h_states[self.eval_tick]
        obj = self.model.head(torch.tanh(self.model.actor_ln(self.model.actor_fc(h_eval))))[
            :, self.target_logit
        ].mean()
        grads = torch.autograd.grad(obj, h_states, retain_graph=False)
        out = torch.zeros(
            (feat.shape[0], feat.shape[1], self.n), device=feat.device, dtype=feat.dtype
        )
        for t, g in enumerate(grads):
            out[:, t] = g.detach()
        return out

    @torch.no_grad()
    def final_metrics(
        self, *, keep_mask: torch.Tensor | None = None, basis: torch.Tensor | None = None
    ) -> dict[str, float]:
        if keep_mask is not None:
            logits = self.model.forward_circuit_gru(self.feat_clean, self.corrupt_gru_h, keep_mask)
        else:
            assert basis is not None
            logits = self.model.forward_circuit_gru_subspace(
                self.feat_clean, self.corrupt_gru_h, basis
            )
        rec = (
            float(logits[:, self.eval_tick, self.target_logit].mean().item()) - self.corrupt_t
        ) / self.full_delta
        other_drift = float(
            (
                logits[:, self.eval_tick, self.other_head_logits]
                - self.corrupt_logits[:, self.eval_tick, self.other_head_logits]
            )
            .abs()
            .mean()
            .item()
        )
        return {"recovery": rec, "other_head_drift": other_drift}


def _gallop_mask(oracle: RLG3LocalizationOracle, ranked: list[int], target: float) -> tuple[torch.Tensor, list[int]]:
    n = oracle.n
    lo, hi = 1, len(ranked)
    best_k = hi
    step = 1
    while step < hi:
        m = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        m[ranked[:step]] = True
        if oracle.eval_mask(m) >= target:
            hi = step
            best_k = step
            break
        lo = step + 1
        step *= 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == best_k:
            hi = mid - 1
            continue
        m = torch.zeros(n, dtype=torch.bool, device=oracle.device)
        m[ranked[:mid]] = True
        if oracle.eval_mask(m) >= target:
            best_k = mid
            hi = mid - 1
        else:
            lo = mid + 1
    mask = torch.zeros(n, dtype=torch.bool, device=oracle.device)
    sel = ranked[:best_k]
    mask[sel] = True
    return mask, sel


def run_part1_forensics_and_localization(model: RLG3Policy) -> dict:
    print(f"\n{'=' * 96}")
    print("STAGE 2B — PART 1: REAL PPO RLG3 FORENSIC AUDIT & FAST CAUSAL LOCALIZATION (H=256, 701,556 params)")
    gen = torch.Generator().manual_seed(2026)

    # 1. Dormancy audit across 600 realistic diverse PvE ticks!
    diverse_batch = sample_pve_combat_episodes(50, seq_len=12, generator=gen, scenario="diverse")
    with torch.no_grad():
        feat_div = diverse_batch.to_features(model)
        _, cache = model.forward_with_cache(feat_div)
        enc_std = cache["enc_pre"].reshape(-1, 256).std(dim=0)
        gru_std = cache["gru_h"].reshape(-1, 256).std(dim=0)
        act_std = cache["actor_pre"].reshape(-1, 256).std(dim=0)
        gru_max = cache["gru_h"].reshape(-1, 256).abs().amax(dim=0)

    audit = {
        "enc_low_var_lt_0_15": int((enc_std < 0.15).sum().item()),
        "enc_min_std": float(enc_std.min().item()),
        "gru_dormant_lt_0_05": int((gru_std < 0.05).sum().item()),
        "gru_near_zero_lt_0_05": int((gru_max < 0.05).sum().item()),
        "gru_min_std": float(gru_std.min().item()),
        "actor_low_var_lt_0_15": int((act_std < 0.15).sum().item()),
        "actor_min_std": float(act_std.min().item()),
    }
    print(
        f"  Real PPO Dormancy Audit (600 diverse PvE ticks, H=256):\n"
        f"    enc_pre std<0.15 : {audit['enc_low_var_lt_0_15']}/256 (min std={audit['enc_min_std']:.5f})\n"
        f"    gru_h   std<0.05 : {audit['gru_dormant_lt_0_05']}/256 (near_zero={audit['gru_near_zero_lt_0_05']}, min std={audit['gru_min_std']:.5f})\n"
        f"    act_pre std<0.15 : {audit['actor_low_var_lt_0_15']}/256 (min std={audit['actor_min_std']:.5f})"
    )

    # 2. Construct 3 clean counterfactual pairs for behaviors PPO ALREADY mastered!
    base_cf = sample_pve_combat_episodes(64, seq_len=8, generator=gen, scenario="diverse")

    def _make_pair(kind: str) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        fc = base_cf.obs_f32.clone()
        fr = base_cf.obs_f32.clone()
        if kind == "eat_critical_hp":
            # Clean: critical low HP (15%) with food -> wants consume_op=1 (logit 19)
            # Corrupt: full HP (98%) -> does not eat
            fc[:, :, 0] = 0.15 * fc[:, :, 1]
            fc[:, :, 268] = 0.15
            fc[:, :, 270] = 0.85 * fc[:, :, 1]
            fc[:, :, 40] = 0.5
            fc[:, :, 41] = 0.4
            fr[:, :, 0] = 0.98 * fr[:, :, 1]
            fr[:, :, 268] = 0.98
            fr[:, :, 270] = 0.02 * fr[:, :, 1]
            fr[:, :, 40] = 0.5
            fr[:, :, 41] = 0.4
            return (
                model.encode_features(fc, base_cf.inv_tokens, base_cf.walk_grid),
                model.encode_features(fr, base_cf.inv_tokens, base_cf.walk_grid),
                19,  # consume_op=1 (eat)
                1,   # consume head group
            )
        elif kind == "prot_melee_threat":
            # Clean: melee boss threat, no overhead -> wants pray_op=1 (prot melee, logit 24)
            # Corrupt: magic boss threat -> does not want prot melee
            for t_buf in (fc, fr):
                t_buf[:, :, 20:23] = 0.0
                t_buf[:, :, 2] = 0.70
                t_buf[:, :, 3] = 0.70
                t_buf[:, :, 269] = 1.0
                t_buf[:, :, 172] = 1.0
            fc[:, :, 181] = 1.0
            fc[:, :, 182] = 0.0
            fc[:, :, 281] = 1.0
            fc[:, :, 282:284] = 0.0
            fr[:, :, 181] = 0.0
            fr[:, :, 182] = 1.0
            fr[:, :, 281] = 0.0
            fr[:, :, 282] = 0.0
            fr[:, :, 283] = 1.0
            return (
                model.encode_features(fc, base_cf.inv_tokens, base_cf.walk_grid),
                model.encode_features(fr, base_cf.inv_tokens, base_cf.walk_grid),
                24,  # pray_op=1 (prot melee)
                2,   # pray head group
            )
        else:
            # Clean: healthy, NPC0 present & attackable -> wants combat_op=5 (attack npc0, logit 40)
            # Corrupt: no NPC0 present
            for t_buf in (fc, fr):
                t_buf[:, :, 0] = 0.95 * t_buf[:, :, 1]
                t_buf[:, :, 268] = 0.95
            fc[:, :, 172] = 1.0
            fc[:, :, 178:181] = 1.0
            fc[:, :, 279] = 1.0
            fc[:, :, 287] = 1.0
            fr[:, :, 172:184] = 0.0
            fr[:, :, 279:288] = 0.0
            return (
                model.encode_features(fc, base_cf.inv_tokens, base_cf.walk_grid),
                model.encode_features(fr, base_cf.inv_tokens, base_cf.walk_grid),
                40,  # combat_op=5 (attack npc 0)
                4,   # combat head group
            )

    behaviors = ["eat_critical_hp", "prot_melee_threat", "attack_npc0"]
    target_rec = 0.90
    loc_rows: list[dict] = []

    print(
        f"\n  Fast Causal Localization on Real PPO GRU (H=256, target_rec={target_rec}):\n"
        f"  {'Behavior':<19} | {'Delta':>6} | {'Brute(d/eqf)':>12} | {'EAP1(d/eqf)':>11} | "
        f"{'EAPS(d/eqf)':>11} | {'hRef(d/eqf)':>11} | {'Sub(r/eqf)':>10} | {'OtherDr(ref/sub)'}"
    )
    print(f"  {'-' * 102}")

    for bname in behaviors:
        f_clean, f_corr, t_logit, t_grp = _make_pair(bname)
        oracle = RLG3LocalizationOracle(
            model, bname, t_logit, t_grp, f_clean, f_corr, eval_tick=7
        )
        if abs(oracle.full_delta) < 0.2:
            print(f"  Skipping {bname} (small delta {oracle.full_delta:.3f})")
            continue

        by_m: dict[str, dict] = {}

        # 1. Brute force
        oracle.counter.reset()
        all_ones = torch.ones(256, dtype=torch.bool)
        drops = []
        for i in range(256):
            m = all_ones.clone()
            m[i] = False
            drops.append(1.0 - oracle.eval_mask(m))
        ranked_bf = sorted(range(256), key=lambda i: (drops[i], abs(drops[i])), reverse=True)
        m_bf, sel_bf = _gallop_mask(oracle, ranked_bf, target_rec)
        by_m["brute_force"] = {
            "dim": len(sel_bf),
            "eqf": oracle.counter.equiv_fwd,
            **oracle.final_metrics(keep_mask=m_bf),
        }

        # 2. Grad EAP 1pt & Sym
        for sym, key in ((False, "grad_eap_1pt"), (True, "grad_eap_sym")):
            oracle.counter.reset()
            gc = oracle.gru_grads(use_clean=False)
            g = 0.5 * (gc + oracle.gru_grads(use_clean=True)) if sym else gc
            scores = ((oracle.clean_gru_h - oracle.corrupt_gru_h) * g).sum(dim=(0, 1)).cpu()
            ranked = sorted(range(256), key=lambda i: (float(scores[i]), abs(float(scores[i]))), reverse=True)
            mask, sel = _gallop_mask(oracle, ranked, target_rec)
            by_m[key] = {
                "dim": len(sel),
                "eqf": oracle.counter.equiv_fwd,
                **oracle.final_metrics(keep_mask=mask),
            }

            if sym:
                # 3. Hybrid EAP + backward refine (continue from sym)
                for idx in reversed(sel):
                    trial = mask.clone()
                    trial[idx] = False
                    if oracle.eval_mask(trial) >= target_rec:
                        mask = trial
                sel_ref = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
                by_m["hybrid_eap_refine"] = {
                    "dim": len(sel_ref),
                    "eqf": oracle.counter.equiv_fwd,
                    **oracle.final_metrics(keep_mask=mask),
                }

        # 4. Subspace Grad SVD
        oracle.counter.reset()
        g = 0.5 * (oracle.gru_grads(use_clean=False) + oracle.gru_grads(use_clean=True))
        delta = (oracle.clean_gru_h - oracle.corrupt_gru_h).reshape(-1, 256)
        g_flat = g.reshape(-1, 256)
        _, sv, vh = torch.linalg.svd(delta, full_matrices=False)
        valid = int((sv > 1e-6).sum().item())
        v_cols = vh[:valid].T
        attrs = ((delta @ v_cols) * (g_flat @ v_cols)).sum(dim=0).cpu()
        order = sorted(range(valid), key=lambda k: (float(attrs[k]), abs(float(attrs[k]))), reverse=True)
        lo, hi, best_r = 1, valid, valid
        step = 1
        while step < hi:
            if oracle.eval_subspace(v_cols[:, order[:step]]) >= target_rec:
                hi = step
                best_r = step
                break
            lo = step + 1
            step *= 2
        while lo <= hi:
            mid = (lo + hi) // 2
            if mid == best_r:
                hi = mid - 1
                continue
            if oracle.eval_subspace(v_cols[:, order[:mid]]) >= target_rec:
                best_r = mid
                hi = mid - 1
            else:
                lo = mid + 1
        by_m["subspace_grad_svd"] = {
            "dim": best_r,
            "eqf": oracle.counter.equiv_fwd,
            **oracle.final_metrics(basis=v_cols[:, order[:best_r]].contiguous()),
        }

        print(
            f"  {bname:<19} | {oracle.full_delta:+6.2f} | "
            f"{by_m['brute_force']['dim']:>4}/{by_m['brute_force']['eqf']:<5} | "
            f"{by_m['grad_eap_1pt']['dim']:>3}/{by_m['grad_eap_1pt']['eqf']:<5} | "
            f"{by_m['grad_eap_sym']['dim']:>3}/{by_m['grad_eap_sym']['eqf']:<5} | "
            f"{by_m['hybrid_eap_refine']['dim']:>3}/{by_m['hybrid_eap_refine']['eqf']:<5} | "
            f"{by_m['subspace_grad_svd']['dim']:>3}/{by_m['subspace_grad_svd']['eqf']:<4} | "
            f"{by_m['hybrid_eap_refine']['other_head_drift']:.3f} / {by_m['subspace_grad_svd']['other_head_drift']:.3f}"
        )
        loc_rows.append({"behavior": bname, "full_delta": oracle.full_delta, "methods": by_m})

    return {"dormancy_audit": audit, "localization": loc_rows}


@torch.no_grad()
def evaluate_rlg3_candidate(
    model: RLG3Policy,
    ref_model: RLG3Policy,
    *,
    c1_val_batch,
    c2_val_batch,
    normal_600_batch,
) -> dict:
    """Evaluate C1 (ppot), C2 (unprotected low-HP eat), and 600-tick normal-PvE preservation."""
    f_c1 = c1_val_batch.to_features(model)
    f_c2 = c2_val_batch.to_features(model)
    f_norm = normal_600_batch.to_features(model)

    # Circuit #1 (consume_op == 3, logit 21 inside 18..23)
    l_c1 = model(f_c1)[..., 18:23]
    c1_acc = float((l_c1.argmax(dim=-1) == 3).to(torch.float32).mean().item())
    other_c1 = torch.cat([l_c1[..., :3], l_c1[..., 4:]], dim=-1).amax(dim=-1)
    c1_margin = float((l_c1[..., 3] - other_c1).mean().item())

    # Circuit #2 (consume_op == 1, logit 19 inside 18..23)
    l_c2 = model(f_c2)[..., 18:23]
    c2_acc = float((l_c2.argmax(dim=-1) == 1).to(torch.float32).mean().item())
    other_c2 = torch.cat([l_c2[..., :1], l_c2[..., 2:]], dim=-1).amax(dim=-1)
    c2_margin = float((l_c2[..., 1] - other_c2).mean().item())

    # 600-tick normal PvE preservation vs untouched pre_ws reference!
    l_norm, cache_m = model.forward_with_cache(f_norm)
    l_ref, cache_r = ref_model.forward_with_cache(f_norm)
    diff = (l_norm - l_ref).abs()
    mean_drift = float(diff.mean().item())
    max_drift = float(diff.max().item())

    # Count exact argmax flips across all 600 ticks (consume head AND any-of-5 heads!)
    consume_flips = int(
        (l_norm[..., 18:23].argmax(dim=-1) != l_ref[..., 18:23].argmax(dim=-1)).sum().item()
    )
    any_head_flip = torch.zeros(l_norm.shape[:2], dtype=torch.bool)
    for lo, hi in ACTION_HEAD_RANGES:
        any_head_flip |= l_norm[..., lo:hi].argmax(dim=-1) != l_ref[..., lo:hi].argmax(dim=-1)
    total_any_flips = int(any_head_flip.sum().item())

    # Critic V(s) drift check!
    v_m = model.critic_out(torch.tanh(model.critic_ln(model.critic_fc(cache_m["gru_h"]))))
    v_r = ref_model.critic_out(torch.tanh(ref_model.critic_ln(ref_model.critic_fc(cache_r["gru_h"]))))
    critic_max_drift = float((v_m - v_r).abs().max().item())

    return {
        "c1_ppot_acc": c1_acc,
        "c1_ppot_margin": c1_margin,
        "c2_eat_acc": c2_acc,
        "c2_eat_margin": c2_margin,
        "normal600_consume_flips": consume_flips,
        "normal600_any_head_flips": total_any_flips,
        "normal600_mean_drift": mean_drift,
        "normal600_max_drift": max_drift,
        "critic_max_drift": critic_max_drift,
    }


def run_part2_real_compilation_showdown(
    pre_model: RLG3Policy, hand_model: RLG3Policy, export_path: Path
) -> dict:
    print(f"\n{'=' * 104}")
    print("STAGE 2B — PART 2: AUTOMATED CIRCUIT #1 + #2 COMPILATION VS. HAND-COMPILED BINARY & BPTT")

    gen = torch.Generator().manual_seed(2026_12_22)
    # Training streams (strictly separate from held-out eval suites!)
    c1_train_b = sample_pve_combat_episodes(64, seq_len=12, generator=gen, scenario="circuit1_ppot")
    c2_train_b = sample_pve_combat_episodes(64, seq_len=12, generator=gen, scenario="circuit2_eat")
    probe_div_b = sample_pve_combat_episodes(96, seq_len=12, generator=gen, scenario="diverse")
    probe_norm_b = sample_pve_combat_episodes(64, seq_len=12, generator=gen, scenario="normal_600")
    # Combine diverse + normal probe episodes so probe covers both boundary negatives & safe combat!
    probe_obs = torch.cat([probe_div_b.obs_f32, probe_norm_b.obs_f32], dim=0)
    probe_inv = torch.cat([probe_div_b.inv_tokens, probe_norm_b.inv_tokens], dim=0)
    probe_grid = torch.cat([probe_div_b.walk_grid, probe_norm_b.walk_grid], dim=0)

    # Strictly held-out evaluation suites (50 x 12 = 600 ticks each!)
    c1_val_b = sample_pve_combat_episodes(50, seq_len=12, generator=gen, scenario="circuit1_ppot")
    c2_val_b = sample_pve_combat_episodes(50, seq_len=12, generator=gen, scenario="circuit2_eat")
    normal_600_b = sample_pve_combat_episodes(50, seq_len=12, generator=gen, scenario="normal_600")

    with torch.no_grad():
        f_c1_tr = c1_train_b.to_features(pre_model)
        f_c2_tr = c2_train_b.to_features(pre_model)
        f_probe = pre_model.encode_features(probe_obs, probe_inv, probe_grid)
        safe_c1 = ~circuit1_ppot_mask(probe_obs)
        safe_c2 = ~circuit2_eat_mask(probe_obs)

    results: dict[str, dict] = {}
    results["pre_ws_base"] = {
        "eval": evaluate_rlg3_candidate(
            pre_model, pre_model, c1_val_batch=c1_val_b, c2_val_batch=c2_val_b, normal_600_batch=normal_600_b
        ),
        "total_gflops": 0.0,
        "total_eff_eqf": 0.0,
        "wall_sec": 0.0,
        "params_touched": 0,
    }
    results["hand_compiled"] = {
        "eval": evaluate_rlg3_candidate(
            hand_model, pre_model, c1_val_batch=c1_val_b, c2_val_batch=c2_val_b, normal_600_batch=normal_600_b
        ),
        "total_gflops": 0.0,
        "total_eff_eqf": 0.0,
        "wall_sec": 0.0,
        "params_touched": 64,  # 2x hand-compiled 6-neuron circuits
    }

    editors = [
        RLG3AdamEditor(lr=8e-4, max_steps=90),
        RLG3LoRAEditor(rank=4, lr=5e-3, max_steps=90),
        FastRlg3SlotEditor(enc_pairs=1, gru_slots=2, actor_pairs=1, max_steps=140),
    ]

    auto_model_final: RLG3Policy | None = None
    auto_stats_list: list[dict] = []

    for ed in editors:
        m = copy.deepcopy(pre_model)
        t0 = time.perf_counter()
        st1 = ed.apply_circuit(
            m,
            circuit_idx=0,
            circuit_name="C1_ppot",
            target_head_group=1,  # consume head (18..23)
            target_class=3,       # consume_op = 3 (ppot, logit 21)
            feat_patch=f_c1_tr,
            feat_probe=f_probe,
            safe_tick_mask=safe_c1,
        )
        st2 = ed.apply_circuit(
            m,
            circuit_idx=1,
            circuit_name="C2_unprot_eat",
            target_head_group=1,  # consume head (18..23)
            target_class=1,       # consume_op = 1 (eat, logit 19)
            feat_patch=f_c2_tr,
            feat_probe=f_probe,
            safe_tick_mask=safe_c2,
        )
        wall_sec = time.perf_counter() - t0
        ev = evaluate_rlg3_candidate(
            m, pre_model, c1_val_batch=c1_val_b, c2_val_batch=c2_val_b, normal_600_batch=normal_600_b
        )
        tot_macs = st1.total_macs + st2.total_macs
        results[ed.name] = {
            "eval": ev,
            "total_gflops": (2.0 * tot_macs) / 1e9,
            "total_eff_eqf": st1.eff_equiv_fwd + st2.eff_equiv_fwd,
            "wall_sec": wall_sec,
            "params_touched": st1.params_touched + st2.params_touched,
            "circuits": [asdict(st1), asdict(st2)],
        }
        if isinstance(ed, FastRlg3SlotEditor):
            auto_model_final = m
            auto_stats_list = [asdict(st1), asdict(st2)]

    print(
        f"  {'Model / Editor':<17} | {'C1 ppot%':>8} | {'C2 eat%':>8} | {'Flips/600':>9} | "
        f"{'MeanDr':>6} | {'MaxDr':>6} | {'V(s)Dr':>6} | {'EffEqF':>6} | {'GFLOPs':>7} | {'Wall':>6} | {'Params'}"
    )
    print(f"  {'-' * 112}")
    order = ["pre_ws_base", "hand_compiled", "rlg3_adam_replay", "rlg3_lora_r4", "fast_rlg3_slot"]
    for name in order:
        r = results[name]
        ev = r["eval"]
        flips = f"{ev['normal600_consume_flips']}/{ev['normal600_any_head_flips']}"
        print(
            f"  {name:<17} | {ev['c1_ppot_acc']*100:7.1f}% | {ev['c2_eat_acc']*100:7.1f}% | "
            f"{flips:>9} | {ev['normal600_mean_drift']:6.4f} | {ev['normal600_max_drift']:6.3f} | "
            f"{ev['critic_max_drift']:6.4f} | {r['total_eff_eqf']:6.1f} | {r['total_gflops']:7.1f} | "
            f"{r['wall_sec']:5.2f}s | {r['params_touched']}"
        )

    adam_gf = results["rlg3_adam_replay"]["total_gflops"]
    slot_gf = results["fast_rlg3_slot"]["total_gflops"]
    print(
        f"\n  --> fast_rlg3_slot vs rlg3_adam_replay: {adam_gf / max(1e-9, slot_gf):.1f}x fewer FLOPs, "
        f"{results['rlg3_adam_replay']['wall_sec'] / max(1e-9, results['fast_rlg3_slot']['wall_sec']):.1f}x faster wall-clock!"
    )

    # Print auto-discovered sparse input features side-by-side against hand-compiled features!
    print("\n  Auto-Discovered Sparse `enc` Features (out of 625 raw ObsV3 inputs — ZERO human hand-picking!):")
    hand_refs = {
        "C1_ppot": "20:prot_melee, 21:prot_missiles, 22:prot_magic, 268:v3_hp_ratio, 269:v3_pray_ratio",
        "C2_unprot_eat": "20:prot_melee, 21:prot_missiles, 22:prot_magic, 172:npc0_present, 268:v3_hp_ratio, 280:v3_max_hit_hp_ratio",
    }
    for st in auto_stats_list:
        cname = st["circuit_name"]
        cols_str = ", ".join(f"{feature_label(c)}({w:+.2f})" for c, w in st["discovered_enc_cols"][:8])
        print(f"    {cname:<14} allocated: {st['allocated_units']}")
        print(f"      auto-discovered : {cols_str}")
        print(f"      hand-compiled   : {hand_refs[cname]}")

    # Export auto-compiled binary & verify bit-exact round-trip!
    if auto_model_final is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        raw_out = auto_model_final.to_bytes()
        export_path.write_bytes(raw_out)
        reloaded = RLG3Policy.from_file(export_path)
        assert reloaded.to_bytes() == raw_out
        sha = hashlib.sha256(raw_out).hexdigest()[:12]
        print(
            f"\n  Exported valid RLG3 binary to {export_path} ({len(raw_out):,} bytes, sha256={sha}..., round-trip verified!)"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B: Real 274bot RLG3 Specimen Benchmark")
    parser.add_argument(
        "--pre-ws",
        type=Path,
        default=Path("artifacts/pve_general_gru_pre_ws.rlg"),
    )
    parser.add_argument(
        "--hand-ws",
        type=Path,
        default=Path("artifacts/pve_general_gru_ws_ppot_eat.rlg"),
    )
    parser.add_argument(
        "--export-rlg",
        type=Path,
        default=Path("results/auto_compiled_pve_gru.rlg"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/exp2b_real_rlg3.json"),
    )
    args = parser.parse_args()

    pre_model = RLG3Policy.from_file(args.pre_ws)
    hand_model = RLG3Policy.from_file(args.hand_ws)

    part1 = run_part1_forensics_and_localization(pre_model)
    part2 = run_part2_real_compilation_showdown(pre_model, hand_model, args.export_rlg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "experiment": "exp2b_real_rlg3",
                "pre_ws_path": str(args.pre_ws),
                "hand_ws_path": str(args.hand_ws),
                "part1_forensics_and_localization": part1,
                "part2_compilation_showdown": part2,
            },
            indent=2,
        )
    )
    print(f"Saved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
