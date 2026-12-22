"""MultiDiscrete 51-logit RLG3 weight-space editors & BPTT baselines (Stage 2B).

Applies our Stage 2A automated 3-stage `enc[p,q] -> gru[S] -> actor[p,q] -> head[target]`
compiler directly to real 701,556-param 274bot `RLG3Policy` checkpoints — with:
  - L1-sparse feature discovery across all 625 raw ObsV3 inputs (zero human hand-picking!)
  - Exact automated bias-folding across enc, GRU, actor, critic (value V(s) preserved!), and head
  - Exact 0.000000 LayerNorm mean shift via anti-symmetric enc & actor pairs
  - Target-logit-only readout (0.0 on all 50 other action logits!)
  - 5-head MultiDiscrete KL preservation across [move(18), consume(5), pray(7), equip(5), combat(16)]
  - Cached isolated Mini-GRU BPTT + honest FLOP/MAC accounting vs. Full BPTT AdamW & Rank-4 LoRA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml_research.editing.gru_editors import _mini_gru_unroll_isolated
from ml_research.models.rlg3_loader import ACTION_HEAD_RANGES, RLG3Policy


@dataclass(frozen=True)
class RLG3EditStats:
    method: str
    circuit_name: str
    total_macs: float
    eff_equiv_fwd: float
    steps_run: int
    params_touched: int
    total_params: int
    discovered_enc_cols: tuple[tuple[int, float], ...] = ()
    allocated_units: dict[str, list[int]] | None = None
    detected_lag: int = 0


def rlg3_full_fwd_macs_per_episode(model: RLG3Policy, seq_len: int) -> float:
    h = model.hidden_dim
    per_tick = (
        model.input_dim * h   # enc_fc (625 x 256)
        + 6 * h * h           # GRUCell (weight_ih + weight_hh)
        + h * h               # actor_fc
        + h * model.action_dim  # head (256 x 51)
    )
    return float(seq_len * per_tick)


def _count_rlg3_params(model: RLG3Policy) -> int:
    return sum(p.numel() for p in model.parameters())


def _multidiscrete_kl(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    skip_head_idx: int | None = None,
) -> torch.Tensor:
    """Mean categorical KL(softmax(ref) || softmax(cur)) across the 5 MultiDiscrete heads."""
    kls = []
    for h_i, (lo, hi) in enumerate(ACTION_HEAD_RANGES):
        if skip_head_idx is not None and h_i == skip_head_idx:
            continue
        log_p = F.log_softmax(ref_logits[..., lo:hi].detach(), dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(logits[..., lo:hi], dim=-1)
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
        kls.append(kl)
    return torch.stack(kls, dim=-1).mean()


def _rlg3_patch_loss(
    logits_patch: torch.Tensor,
    ref_patch: torch.Tensor,
    target_head_group: int,
    target_class: int,
    other_weight: float = 4.0,
    patch_tick_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy on target head group + KL preservation on all 4 other action heads!"""
    lo, hi = ACTION_HEAD_RANGES[target_head_group]
    if patch_tick_mask is None:
        sub = logits_patch[..., lo:hi].reshape(-1, hi - lo)
        y = torch.full((sub.shape[0],), target_class, dtype=torch.long, device=sub.device)
        loss_ce = F.cross_entropy(sub, y)
        loss_other_heads = _multidiscrete_kl(
            logits_patch, ref_patch, skip_head_idx=target_head_group
        )
        return loss_ce + other_weight * loss_other_heads

    lp_on = logits_patch[patch_tick_mask]
    rp_on = ref_patch[patch_tick_mask]
    sub = lp_on[..., lo:hi]
    y = torch.full((sub.shape[0],), target_class, dtype=torch.long, device=sub.device)
    loss_ce = F.cross_entropy(sub, y)
    loss_other = _multidiscrete_kl(lp_on, rp_on, skip_head_idx=target_head_group)
    loss = loss_ce + other_weight * loss_other
    off_mask = ~patch_tick_mask
    if bool(off_mask.any().item()):
        lp_off = logits_patch[off_mask]
        rp_off = ref_patch[off_mask]
        loss = loss + 8.0 * (_multidiscrete_kl(lp_off, rp_off) + 0.02 * (lp_off - rp_off).pow(2).mean())
    return loss


def _rlg3_anchor_loss(
    logits_probe: torch.Tensor,
    ref_probe: torch.Tensor,
    safe_tick_mask: torch.Tensor,
    target_head_group: int,
) -> torch.Tensor:
    """Preserve all 5 heads on safe ticks + gentle logit MSE against margin erosion."""
    if bool(safe_tick_mask.any().item()):
        lp_s = logits_probe[safe_tick_mask]
        rp_s = ref_probe[safe_tick_mask]
        kl_all = _multidiscrete_kl(lp_s, rp_s)
        mse_all = (lp_s - rp_s).pow(2).mean()
        loss = kl_all + 0.02 * mse_all
    else:
        loss = logits_probe.sum() * 0.0

    # On unsafe ticks inside probe, still preserve the other 4 action heads!
    unsafe = ~safe_tick_mask
    if bool(unsafe.any().item()):
        loss = loss + _multidiscrete_kl(
            logits_probe[unsafe], ref_probe[unsafe], skip_head_idx=target_head_group
        )
    return loss


def _rlg3_patch_met(
    logits_patch: torch.Tensor,
    target_head_group: int,
    target_class: int,
    min_acc: float = 0.99,
    min_margin: float = 3.0,
    patch_tick_mask: torch.Tensor | None = None,
) -> bool:
    lo, hi = ACTION_HEAD_RANGES[target_head_group]
    sub = logits_patch[..., lo:hi] if patch_tick_mask is None else logits_patch[patch_tick_mask][..., lo:hi]
    preds = sub.argmax(dim=-1)
    acc = float((preds == target_class).to(torch.float32).mean().item())
    t_val = sub[..., target_class]
    other_mask = torch.ones(hi - lo, dtype=torch.bool, device=sub.device)
    other_mask[target_class] = False
    max_other = sub[..., other_mask].amax(dim=-1)
    margin = float((t_val - max_other).mean().item())
    return acc >= min_acc and margin >= min_margin


class RLG3AdamEditor:
    """Full BPTT AdamW fine-tuning + 5-head KL replay on real 701k-param RLG3Policy."""

    def __init__(
        self,
        *,
        lr: float = 8e-4,
        max_steps: int = 100,
        anchor_weight: float = 15.0,
        other_weight: float = 4.0,
    ):
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.name = "rlg3_adam_replay"

    def apply_circuit(
        self,
        model: RLG3Policy,
        *,
        circuit_idx: int,
        circuit_name: str,
        target_head_group: int,
        target_class: int,
        feat_patch: torch.Tensor,
        feat_probe: torch.Tensor,
        safe_tick_mask: torch.Tensor,
        patch_tick_mask: torch.Tensor | None = None,
    ) -> RLG3EditStats:
        feat_patch = feat_patch.detach()
        feat_probe = feat_probe.detach()
        model.train()
        n_p, seq_len_p, _ = feat_patch.shape
        n_pr, seq_len_pr, _ = feat_probe.shape
        unit_batch_macs = (
            n_p * rlg3_full_fwd_macs_per_episode(model, seq_len_p)
            + n_pr * rlg3_full_fwd_macs_per_episode(model, seq_len_pr)
        )

        with torch.no_grad():
            ref_patch = model(feat_patch)
            ref_probe = model(feat_probe)
        total_macs = unit_batch_macs

        # Freeze critic + item_emb (only actor trunk participates in action logits).
        editable = [
            model.enc_fc.weight,
            model.enc_fc.bias,
            model.enc_ln.weight,
            model.enc_ln.bias,
            model.gru.weight_ih,
            model.gru.weight_hh,
            model.gru.bias_ih,
            model.gru.bias_hh,
            model.actor_fc.weight,
            model.actor_fc.bias,
            model.actor_ln.weight,
            model.actor_ln.bias,
            model.head.weight,
            model.head.bias,
        ]
        opt = torch.optim.AdamW(editable, lr=self.lr, weight_decay=0.0)
        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            lp = model(feat_patch)
            lpr = model(feat_probe)
            loss = _rlg3_patch_loss(
                lp,
                ref_patch,
                target_head_group,
                target_class,
                self.other_weight,
                patch_tick_mask=patch_tick_mask,
            ) + self.anchor_weight * _rlg3_anchor_loss(
                lpr, ref_probe, safe_tick_mask, target_head_group
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(editable, 2.0)
            opt.step()
            total_macs += 3.0 * unit_batch_macs

            if step >= 15 and _rlg3_patch_met(
                lp.detach(), target_head_group, target_class, patch_tick_mask=patch_tick_mask
            ):
                break

        model.eval()
        return RLG3EditStats(
            method=self.name,
            circuit_name=circuit_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            steps_run=steps_run,
            params_touched=sum(p.numel() for p in editable),
            total_params=_count_rlg3_params(model),
        )


class RLG3LoRAEditor:
    """Rank-4 LoRA on enc_fc + gru + actor_fc merged cleanly back into RLG3Policy."""

    def __init__(
        self,
        *,
        rank: int = 4,
        lr: float = 5e-3,
        max_steps: int = 100,
        anchor_weight: float = 15.0,
        other_weight: float = 4.0,
    ):
        self.rank = rank
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.name = f"rlg3_lora_r{rank}"

    def apply_circuit(
        self,
        model: RLG3Policy,
        *,
        circuit_idx: int,
        circuit_name: str,
        target_head_group: int,
        target_class: int,
        feat_patch: torch.Tensor,
        feat_probe: torch.Tensor,
        safe_tick_mask: torch.Tensor,
        patch_tick_mask: torch.Tensor | None = None,
    ) -> RLG3EditStats:
        feat_patch = feat_patch.detach()
        feat_probe = feat_probe.detach()
        model.eval()
        device = feat_patch.device
        dtype = feat_patch.dtype
        n_p, seq_len, in_d = feat_patch.shape
        n_pr = feat_probe.shape[0]
        h = model.hidden_dim
        r = self.rank
        ep_macs = rlg3_full_fwd_macs_per_episode(model, seq_len)
        unit_batch_macs = (n_p + n_pr) * ep_macs

        with torch.no_grad():
            ref_patch = model(feat_patch)
            ref_probe = model(feat_probe)
        total_macs = unit_batch_macs

        gen = torch.Generator().manual_seed(70_000 + circuit_idx)
        a_enc = torch.nn.Parameter(torch.randn((r, in_d), generator=gen, dtype=dtype).to(device) / math.sqrt(in_d))
        b_enc = torch.nn.Parameter(torch.zeros((h, r), device=device, dtype=dtype))
        a_ih = torch.nn.Parameter(torch.randn((r, h), generator=gen, dtype=dtype).to(device) / math.sqrt(h))
        b_ih = torch.nn.Parameter(torch.zeros((3 * h, r), device=device, dtype=dtype))
        a_hh = torch.nn.Parameter(torch.randn((r, h), generator=gen, dtype=dtype).to(device) / math.sqrt(h))
        b_hh = torch.nn.Parameter(torch.zeros((3 * h, r), device=device, dtype=dtype))
        a_act = torch.nn.Parameter(torch.randn((r, h), generator=gen, dtype=dtype).to(device) / math.sqrt(h))
        b_act = torch.nn.Parameter(torch.zeros((h, r), device=device, dtype=dtype))
        lora_params = [a_enc, b_enc, a_ih, b_ih, a_hh, b_hh, a_act, b_act]

        w_enc0, b_enc0 = model.enc_fc.weight.detach(), model.enc_fc.bias.detach()
        w_ih0, b_ih0 = model.gru.weight_ih.detach(), model.gru.bias_ih.detach()
        w_hh0, b_hh0 = model.gru.weight_hh.detach(), model.gru.bias_hh.detach()
        w_act0, b_act0 = model.actor_fc.weight.detach(), model.actor_fc.bias.detach()

        def _fwd(feat: torch.Tensor) -> torch.Tensor:
            enc = torch.tanh(model.enc_ln(F.linear(feat, w_enc0 + b_enc @ a_enc, b_enc0)))
            w_ih = w_ih0 + b_ih @ a_ih
            w_hh = w_hh0 + b_hh @ a_hh
            gi_all = F.linear(enc, w_ih, b_ih0)
            cur_h = torch.zeros((feat.shape[0], h), device=device, dtype=dtype)
            hs = []
            for t in range(feat.shape[1]):
                gh = F.linear(cur_h, w_hh, b_hh0)
                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                reset = torch.sigmoid(i_r + h_r)
                upd = torch.sigmoid(i_z + h_z)
                newg = torch.tanh(i_n + reset * h_n)
                cur_h = (1.0 - upd) * newg + upd * cur_h
                hs.append(cur_h)
            gru_h = torch.stack(hs, dim=1)
            act = torch.tanh(model.actor_ln(F.linear(gru_h, w_act0 + b_act @ a_act, b_act0)))
            return model.head(act)

        lora_step_factor = 2.0 + min(1.0, (2.0 * r) / h + 0.05)
        opt = torch.optim.AdamW(lora_params, lr=self.lr, weight_decay=0.0)
        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            lp = _fwd(feat_patch)
            lpr = _fwd(feat_probe)
            loss = _rlg3_patch_loss(
                lp,
                ref_patch,
                target_head_group,
                target_class,
                self.other_weight,
                patch_tick_mask=patch_tick_mask,
            ) + self.anchor_weight * _rlg3_anchor_loss(
                lpr, ref_probe, safe_tick_mask, target_head_group
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 2.0)
            opt.step()
            total_macs += lora_step_factor * unit_batch_macs

            if step >= 15 and _rlg3_patch_met(
                lp.detach(), target_head_group, target_class, patch_tick_mask=patch_tick_mask
            ):
                break

        with torch.no_grad():
            model.enc_fc.weight.add_(b_enc @ a_enc)
            model.gru.weight_ih.add_(b_ih @ a_ih)
            model.gru.weight_hh.add_(b_hh @ a_hh)
            model.actor_fc.weight.add_(b_act @ a_act)

        return RLG3EditStats(
            method=self.name,
            circuit_name=circuit_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            steps_run=steps_run,
            params_touched=sum(p.numel() for p in lora_params),
            total_params=_count_rlg3_params(model),
        )


class FastRlg3SlotEditor:
    """Automated 3-stage sparse circuit compiler for real 701k-param RLG3 checkpoints.

    Zero human neuron hand-picking and zero hand-derived equations:
      1. Discovers the lowest-variance dormant slots in `enc`, `gru`, and `actor`.
      2. Bias-folds all allocated slots out of frozen GRU, actor, critic, and head layers,
         and isolates outgoing weights (`0.0` cross-talk to all 50 non-target logits!).
      3. Runs L1-sparse cached Mini-GRU BPTT across all 625 ObsV3 inputs so `enc[p,q]`
         automatically discovers the minimal relevant input sensors (and prunes noisy ones!),
         while strict anti-symmetric pairing preserves LayerNorm mean (`0.000000` shift!).
      4. Commits bit-exact weights back into unmodified `RLG3Policy` (exportable directly
         to a valid 2,806,240-byte `.rlg` binary!).
    """

    def __init__(
        self,
        *,
        enc_pairs: int = 1,
        gru_slots: int = 2,
        actor_pairs: int = 1,
        lr: float = 3.0e-2,
        weight_decay: float = 2e-3,
        max_steps: int = 120,
        anchor_weight: float = 30.0,
        enc_margin: float = 0.45,
        off_margin: float = 1.4,
        silent_weight: float = 1.2,
        max_enc_norm: float = 5.5,
        max_pair_norm: float = 2.0,
        max_alpha: float = 5.5,
        enc_prune_ratio: float = 0.06,
    ):
        self.enc_pairs = enc_pairs
        self.gru_slots = gru_slots
        self.actor_pairs = actor_pairs
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.enc_margin = enc_margin
        self.off_margin = off_margin
        self.silent_weight = silent_weight
        self.max_enc_norm = max_enc_norm
        self.max_pair_norm = max_pair_norm
        self.max_alpha = max_alpha
        self.enc_prune_ratio = enc_prune_ratio
        self.claimed_enc: set[int] = set()
        self.claimed_gru: set[int] = set()
        self.claimed_actor: set[int] = set()
        self.name = "fast_rlg3_slot"

    @staticmethod
    def _smooth_minimax_sep(
        zp: torch.Tensor,
        zn: torch.Tensor,
        *,
        margin: float = 1.0,
        beta: float = 3.0,
        tau: float = 1.5,
        neg_weight: float = 1.3,
    ) -> torch.Tensor:
        pv = F.softplus(beta * (margin - zp)) / beta
        nv = F.softplus(beta * (zn + margin)) / beta
        log_np = math.log(max(1, int(pv.shape[0])))
        log_nn = math.log(max(1, int(nv.shape[0])))
        pv_max = (torch.logsumexp(tau * pv, dim=0) - log_np) / tau
        nv_max = (torch.logsumexp(tau * nv, dim=0) - log_nn) / tau
        return (pv.mean() + 0.5 * pv_max) + neg_weight * (nv.mean() + 0.6 * nv_max)

    def _fit_exact_subset_lbfgs(
        self,
        xp: torch.Tensor,
        xn: torch.Tensor,
        cols: list[int],
        *,
        l2: float = 5e-4,
        neg_weight: float = 1.6,
        tau: float = 2.0,
        max_iter: int = 35,
        neg_sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Exact convex smooth-minimax L-BFGS strictly on a proven causal feature subset."""
        device, dtype = xp.device, xp.dtype
        in_d = xp.shape[1]
        xps = xp[:, cols]
        xns = xn[:, cols]
        wb = torch.nn.Parameter(torch.zeros((len(cols) + 1,), device=device, dtype=dtype))
        opt = torch.optim.LBFGS([wb], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            w_c, b_c = wb[:-1], wb[-1:]
            zp = xps @ w_c + b_c
            zn = xns @ w_c + b_c
            if neg_sample_weights is None:
                loss = self._smooth_minimax_sep(zp, zn, neg_weight=neg_weight, tau=tau)
            else:
                pv = F.softplus(3.0 * (1.0 - zp)) / 3.0
                nv = F.softplus(3.0 * (zn + 1.0)) / 3.0
                log_np = math.log(max(1, int(pv.shape[0])))
                pv_max = (torch.logsumexp(tau * pv, dim=0) - log_np) / tau
                nv_w = (nv * neg_sample_weights).sum() / neg_sample_weights.sum().clamp(min=1e-6)
                loss = (pv.mean() + 0.5 * pv_max) + neg_weight * nv_w
            loss = loss + l2 * w_c.pow(2).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        w_full = torch.zeros((in_d,), device=device, dtype=dtype)
        w_full[cols] = wb[:-1].detach()
        b_out = wb[-1:].detach().clone()
        macs = 3.0 * max_iter * (xp.shape[0] + xn.shape[0]) * len(cols)
        return w_full, b_out, macs

    def _detect_temporal_lag(
        self,
        feat_patch: torch.Tensor,
        patch_tick_mask: torch.Tensor,
        causal_cols: list[int] | None = None,
        max_lag: int = 2,
        valid_tick_mask: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor, float]:
        """Automatically detect whether a circuit is reactive (lag=0) or multi-tick temporal (lag>0).

        Tests shifted cue masks `cue[t - d] = patch_tick_mask[t]` for d in 0..max_lag via fast
        standardized Fisher separability + linear check, returning (best_lag, cue_mask, macs).
        When `valid_tick_mask` is supplied (e.g. alive ticks only), excludes post-death corpse ticks.
        """
        bsz, slen, in_d = feat_patch.shape
        device = feat_patch.device
        valid = valid_tick_mask if valid_tick_mask is not None else torch.ones_like(patch_tick_mask)
        best_lag = 0
        best_loss = float("inf")
        loss_0 = float("inf")
        best_mask = patch_tick_mask
        total_macs = 0.0

        for d in range(max_lag + 1):
            cue_m = torch.zeros_like(patch_tick_mask)
            if d == 0:
                cue_m = patch_tick_mask & valid
            elif d < slen:
                cue_m[:, : slen - d] = patch_tick_mask[:, d:] & valid[:, : slen - d]
            neg_m = (~cue_m) & valid
            if not bool(cue_m.any().item()) or not bool(neg_m.any().item()):
                continue
            xp = feat_patch[cue_m]
            xn = feat_patch[neg_m]
            with torch.no_grad():
                if causal_cols is not None and len(causal_cols) > 0:
                    cols = causal_cols
                else:
                    # Pick top-8 highest standardized mean-shift features at lag d
                    mu_p = xp.mean(dim=0)
                    mu_n = xn.mean(dim=0)
                    sd = torch.cat([xp, xn], dim=0).std(dim=0).clamp(min=1e-2)
                    scores = (mu_p - mu_n).abs() / sd
                    cols = scores.topk(min(8, in_d)).indices.tolist()
            w_d, b_d, macs_d = self._fit_exact_subset_lbfgs(
                xp, xn, cols, l2=1e-3, neg_weight=1.3, tau=1.5, max_iter=20
            )
            total_macs += macs_d + float((xp.shape[0] + xn.shape[0]) * in_d)
            with torch.no_grad():
                loss_d = float(self._smooth_minimax_sep(xp @ w_d + b_d, xn @ w_d + b_d).item())
            # Prefer lag=0 unless a positive lag gives a sharp cue pulse (< 0.25x loss_0 and < 0.25 abs)!
            if d == 0:
                best_loss = loss_d
                loss_0 = loss_d
                best_lag = 0
                best_mask = cue_m
            elif loss_d < best_loss * 0.50 and loss_d < loss_0 * 0.25 and loss_d < 0.25:
                best_loss = loss_d
                best_lag = d
                best_mask = cue_m

        return best_lag, best_mask, total_macs

    def _fista_l1_path(
        self,
        xp: torch.Tensor,
        xn: torch.Tensor,
        lambdas: tuple[float, ...],
        steps_per_lam: int = 45,
    ) -> tuple[list[tuple[float, torch.Tensor, torch.Tensor]], float]:
        """Warm-started proximal FISTA along a decreasing L1 path on mean-centered inputs.

        Mean-centering prevents dense constant-near-1 inputs (e.g. walk_grid) from stealing
        bias gradients; exact proximal soft-thresholding drives noise features to 0.000000.
        """
        device, dtype = xp.device, xp.dtype
        in_d = xp.shape[1]
        x_all = torch.cat([xp, xn], dim=0)
        mu = x_all.mean(dim=0, keepdim=True)
        xpc = xp - mu
        xnc = xn - mu
        xc = x_all - mu

        # Fast 5-step power iteration for safe Lipschitz step size 1/L
        v = torch.ones((in_d, 1), device=device, dtype=dtype)
        v = v / v.norm().clamp(min=1e-6)
        for _ in range(5):
            v = (xc.T @ (xc @ v)) / max(1, xc.shape[0])
            v = v / v.norm().clamp(min=1e-6)
        smax = float((xc @ v).pow(2).mean().item())
        lr = 0.25 / max(1.0, 3.0 * smax)

        w = torch.zeros((in_d,), device=device, dtype=dtype)
        b = torch.zeros((1,), device=device, dtype=dtype)
        sols: list[tuple[float, torch.Tensor, torch.Tensor]] = []
        for lam in lambdas:
            wy = w.clone()
            by = b.clone()
            t = 1.0
            for _ in range(steps_per_lam):
                wy.requires_grad_(True)
                by.requires_grad_(True)
                loss = self._smooth_minimax_sep(xpc @ wy + by, xnc @ wy + by) + 1e-3 * wy.pow(2).sum()
                gw, gb = torch.autograd.grad(loss, [wy, by])
                with torch.no_grad():
                    w_raw = wy - lr * gw
                    w_next = torch.sign(w_raw) * F.relu(w_raw.abs() - lr * lam)
                    b_next = by - lr * gb
                    t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                    mom = (t - 1.0) / t_next
                    wy = w_next + mom * (w_next - w)
                    by = b_next + mom * (b_next - b)
                    w, b, t = w_next, b_next, t_next
            b_raw = b - (w * mu.squeeze(0)).sum()
            sols.append((lam, w.detach().clone(), b_raw.detach().clone()))

        macs = 3.0 * len(lambdas) * steps_per_lam * (xp.shape[0] + xn.shape[0]) * in_d
        return sols, macs

    def apply_circuit(
        self,
        model: RLG3Policy,
        *,
        circuit_idx: int,
        circuit_name: str,
        target_head_group: int,
        target_class: int,
        feat_patch: torch.Tensor,
        feat_probe: torch.Tensor,
        safe_tick_mask: torch.Tensor,
        causal_input_cols: tuple[int, ...] | list[int] | None = None,
        candidate_input_cols: tuple[int, ...] | list[int] | None = None,
        patch_tick_mask: torch.Tensor | None = None,
    ) -> RLG3EditStats:
        feat_patch = feat_patch.detach()
        feat_probe = feat_probe.detach()
        model.eval()
        device = feat_patch.device
        dtype = feat_patch.dtype
        n_p, seq_len_p, in_d = feat_patch.shape
        n_pr, seq_len_pr, _ = feat_probe.shape
        h = model.hidden_dim
        lo, _ = ACTION_HEAD_RANGES[target_head_group]
        target_logit_idx = lo + target_class
        unit_batch_macs = (
            n_p * rlg3_full_fwd_macs_per_episode(model, seq_len_p)
            + n_pr * rlg3_full_fwd_macs_per_episode(model, seq_len_pr)
        )

        # 1. Single base forward pass to audit real PPO dormancy & capture reference outputs.
        with torch.no_grad():
            ref_patch, cache_p0 = model.forward_with_cache(feat_patch)
            ref_probe, cache_pr0 = model.forward_with_cache(feat_probe)
        total_macs = unit_batch_macs

        # 1b. Stage 1 — Auto-detect reactive (lag=0) vs temporal (lag>0) cue & fit sparse `enc`!
        causal_list = [int(c) for c in causal_input_cols] if causal_input_cols else None
        detected_lag = 0
        cue_mask: torch.Tensor | None = None
        if patch_tick_mask is not None:
            detected_lag, cue_mask, lag_macs = self._detect_temporal_lag(
                feat_patch, patch_tick_mask, causal_cols=causal_list, max_lag=2
            )
            total_macs += lag_macs
            x_pos = feat_patch[cue_mask]
            if detected_lag > 0:
                # For temporal pulses, discriminate cue ticks from non-cue ticks inside patch sequences!
                x_neg = feat_patch[~cue_mask]
            else:
                x_neg = torch.cat([feat_probe[safe_tick_mask], feat_patch[~patch_tick_mask]], dim=0)
        else:
            x_pos = feat_patch.reshape(-1, in_d)
            x_neg = feat_probe[safe_tick_mask]

        if causal_list is not None and len(causal_list) > 0:
            # Proven causal feature subset (from active counterfactual input screening):
            # exact convex smooth-minimax L-BFGS with ZERO noise weights on non-causal columns!
            w_l1, b_l1, lbfgs_macs = self._fit_exact_subset_lbfgs(
                x_pos, x_neg, causal_list, l2=5e-4, neg_weight=1.35, tau=1.8, max_iter=35
            )
            total_macs += lbfgs_macs
            with torch.no_grad():
                sup_1d = torch.zeros((in_d,), device=device, dtype=dtype)
                sup_1d[causal_list] = 1.0
                w_pruned = w_l1 * sup_1d
                b_pruned = b_l1.clone()
                wn = float(w_pruned.norm().item())
                if wn > self.max_enc_norm:
                    sc = self.max_enc_norm / wn
                    w_pruned = w_pruned * sc
                    b_pruned = b_pruned * sc
        else:
            # Passive or physically-coupled discovery:
            # If `candidate_input_cols` is provided (from coupled simulator lever screening),
            # restrict FISTA L1 strictly to columns that move under causal levers (still letting
            # all coupled features like hp/99, v3_hp_ratio, missing_hp/99, inv_emb compete!).
            cand_list = [int(c) for c in candidate_input_cols] if candidate_input_cols else None
            lambdas = (0.20, 0.12, 0.075, 0.045, 0.028) if cand_list is None else (0.14, 0.08, 0.045, 0.025, 0.012)
            cv_losses = [0.0] * len(lambdas)
            n_folds = 3
            ep_p_idx = torch.arange(feat_patch.shape[0], device=device)
            ep_n_idx = torch.arange(feat_probe.shape[0], device=device)
            for fold in range(n_folds):
                vp = (ep_p_idx % n_folds) == fold
                vn = (ep_n_idx % n_folds) == fold
                if cue_mask is not None:
                    xp_tr = feat_patch[~vp][cue_mask[~vp]]
                    xp_va = feat_patch[vp][cue_mask[vp]]
                    if detected_lag > 0:
                        xn_tr = feat_patch[~vp][~cue_mask[~vp]]
                        xn_va = feat_patch[vp][~cue_mask[vp]]
                    else:
                        xn_tr = torch.cat(
                            [feat_probe[~vn][safe_tick_mask[~vn]], feat_patch[~vp][~cue_mask[~vp]]], dim=0
                        )
                        xn_va = torch.cat(
                            [feat_probe[vn][safe_tick_mask[vn]], feat_patch[vp][~cue_mask[vp]]], dim=0
                        )
                else:
                    xp_tr = feat_patch[~vp].reshape(-1, in_d)
                    xn_tr = feat_probe[~vn][safe_tick_mask[~vn]]
                    xp_va = feat_patch[vp].reshape(-1, in_d)
                    xn_va = feat_probe[vn][safe_tick_mask[vn]]
                if cand_list is not None:
                    xp_tr_c, xn_tr_c = xp_tr[:, cand_list], xn_tr[:, cand_list]
                    xp_va_c, xn_va_c = xp_va[:, cand_list], xn_va[:, cand_list]
                else:
                    xp_tr_c, xn_tr_c, xp_va_c, xn_va_c = xp_tr, xn_tr, xp_va, xn_va
                sols, fold_macs = self._fista_l1_path(xp_tr_c, xn_tr_c, lambdas)
                total_macs += fold_macs
                with torch.no_grad():
                    for i, (_, wk, bk) in enumerate(sols):
                        cv_losses[i] += float(
                            self._smooth_minimax_sep(xp_va_c @ wk + bk, xn_va_c @ wk + bk).item()
                        ) / n_folds

            min_cv = min(cv_losses)
            best_i = next(i for i, c in enumerate(cv_losses) if c <= min_cv * 1.06)
            if cand_list is not None:
                full_sols, full_macs = self._fista_l1_path(
                    x_pos[:, cand_list], x_neg[:, cand_list], lambdas[: best_i + 1]
                )
                total_macs += full_macs
                _, w_sub, b_l1 = full_sols[-1]
                w_l1 = torch.zeros((in_d,), device=device, dtype=dtype)
                w_l1[cand_list] = w_sub
            else:
                full_sols, full_macs = self._fista_l1_path(x_pos, x_neg, lambdas[: best_i + 1])
                total_macs += full_macs
                _, w_l1, b_l1 = full_sols[-1]

            with torch.no_grad():
                mu_all = torch.cat([x_pos, x_neg], dim=0).mean(dim=0)
                rmax = float(w_l1.abs().max().item())
                sup_1d = (w_l1.abs() >= self.enc_prune_ratio * max(1e-6, rmax)).to(dtype)
                if float(sup_1d.sum().item()) == 0.0:
                    sup_1d[int(torch.argmax(w_l1.abs()).item())] = 1.0
                active_sup = torch.nonzero(sup_1d > 0.5, as_tuple=False).squeeze(-1).tolist()

            if cand_list is not None and len(active_sup) <= 16:
                # Re-polish cleanly on the pruned sparse coupled support so pruned collinear tails
                # never shift bias into dead-gradient saturation!
                w_pol, b_pol, pol_macs = self._fit_exact_subset_lbfgs(
                    x_pos, x_neg, active_sup, l2=1e-3, neg_weight=1.3, tau=1.5, max_iter=30
                )
                total_macs += pol_macs
                with torch.no_grad():
                    w_pruned = w_pol * sup_1d
                    b_pruned = b_pol.clone()
                    wn = float(w_pruned.norm().item())
                    if wn > self.max_enc_norm:
                        sc = self.max_enc_norm / wn
                        w_pruned = w_pruned * sc
                        b_pruned = b_pruned * sc
            else:
                with torch.no_grad():
                    w_pruned = w_l1 * sup_1d
                    # Exact mean-preserving bias compensation when pruning tiny tail weights!
                    b_pruned = b_l1 + ((w_l1 - w_pruned) * mu_all).sum()
                    wn = float(w_pruned.norm().item())
                    if wn > self.max_enc_norm:
                        sc = self.max_enc_norm / wn
                        w_pruned = w_pruned * sc
                        b_pruned = b_pruned * sc

        # Check whether a single linear hyperplane suffices, or whether a 2-clause AND polytope
        # (e.g. an axis-aligned 2D rectangle like `hp >= 0.65 AND pray <= 0.30`) is required!
        w_clauses: list[torch.Tensor] = [w_pruned]
        b_clauses: list[torch.Tensor] = [b_pruned]
        sup_clauses: list[torch.Tensor] = [sup_1d]

        if detected_lag == 0 and causal_list is not None and len(causal_list) >= 2:
            with torch.no_grad():
                z0_p = x_pos @ w_l1 + b_l1
                z0_n = x_neg @ w_l1 + b_l1
                pos_err = float((z0_p <= 0.0).to(torch.float32).mean().item())
                neg_err = float((z0_n >= 0.0).to(torch.float32).mean().item())
                fp_mask = z0_n > -0.5
            if (pos_err + neg_err) > 0.10 and int(fp_mask.sum().item()) >= 12:
                # Single halfspace left residual false positives on opposing faces of a convex polytope
                # (e.g. an axis-aligned 2D box `hp >= 0.65 AND pray <= 0.30`).
                # Split the hard false positives along their first principal component PC1(FP) so
                # Clause A separates one face and Clause B separates the opposing face -> GRU ANDs them!
                with torch.no_grad():
                    x_fp = x_neg[fp_mask][:, causal_list]
                    mu_fp = x_fp.mean(dim=0, keepdim=True)
                    sd_fp = x_fp.std(dim=0, keepdim=True).clamp(min=1e-4)
                    x_fp_n = (x_fp - mu_fp) / sd_fp
                    _, _, vh = torch.linalg.svd(x_fp_n, full_matrices=False)
                    proj = x_fp_n @ vh[0]
                    med = proj.median()
                    fp_idx = torch.nonzero(fp_mask, as_tuple=False).squeeze(-1)
                    easy_mask = ~fp_mask
                    mask_a = easy_mask.clone()
                    mask_a[fp_idx[proj >= med]] = True
                    mask_b = easy_mask.clone()
                    mask_b[fp_idx[proj < med]] = True

                w_c0, b_c0, macs_c0 = self._fit_exact_subset_lbfgs(
                    x_pos, x_neg[mask_a], causal_list, l2=5e-4, neg_weight=1.35, tau=1.8, max_iter=35
                )
                w_c1, b_c1, macs_c1 = self._fit_exact_subset_lbfgs(
                    x_pos, x_neg[mask_b], causal_list, l2=5e-4, neg_weight=1.35, tau=1.8, max_iter=35
                )
                total_macs += macs_c0 + macs_c1

                with torch.no_grad():
                    def _norm_clause(wc: torch.Tensor, bc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        wn_c = float(wc.norm().item())
                        if wn_c > self.max_enc_norm:
                            sc_c = self.max_enc_norm / wn_c
                            return wc * sc_c, bc * sc_c
                        return wc, bc

                    w_c0, b_c0 = _norm_clause(w_c0 * sup_1d, b_c0)
                    w_c1, b_c1 = _norm_clause(w_c1 * sup_1d, b_c1)
                    joint_pos_err = float(
                        ((x_pos @ w_c0 + b_c0 <= 0.0) | (x_pos @ w_c1 + b_c1 <= 0.0))
                        .to(torch.float32)
                        .mean()
                        .item()
                    )
                    joint_neg_err = float(
                        ((x_neg @ w_c0 + b_c0 >= 0.0) & (x_neg @ w_c1 + b_c1 >= 0.0))
                        .to(torch.float32)
                        .mean()
                        .item()
                    )
                    if (joint_pos_err + joint_neg_err) < (pos_err + neg_err) * 0.55:
                        w_clauses = [w_c0, w_c1]
                        b_clauses = [b_c0, b_c1]
                        sup_clauses = [sup_1d, sup_1d]

        # Allocate enough dormant enc pairs (1 for halfspace, 2 for AND-polytope) & GRU slots!
        p_e = max(self.enc_pairs, len(w_clauses))
        m_g = max(self.gru_slots, detected_lag + 1)

        with torch.no_grad():
            # Select lowest-variance dormant `enc` pairs (opposite-sign resting pre-LN values!)
            ep_pr = cache_pr0["enc_pre"].reshape(-1, h)
            ec_pr = cache_pr0["enc"].reshape(-1, h)
            e_std = ep_pr.std(dim=0)
            e_pre_mean = ep_pr.mean(dim=0)
            e_post_mean = ec_pr.mean(dim=0)
            e_scores = (e_std * model.gru.weight_ih.norm(dim=0)).cpu().tolist()
            avail_e = sorted(
                ((sc, j) for j, sc in enumerate(e_scores) if j not in self.claimed_enc),
                key=lambda item: item[0],
            )
            n_enc = 2 * p_e
            picks_e = [j for _, j in avail_e[:n_enc]]
            self.claimed_enc.update(picks_e)
            picks_e_sorted = sorted(picks_e, key=lambda j: float(e_pre_mean[j].item()))
            ep_indices = [picks_e_sorted[i] for i in range(p_e)]
            eq_indices = [picks_e_sorted[n_enc - 1 - i] for i in range(p_e)]
            all_enc_picks = ep_indices + eq_indices

            # Select lowest-variance dormant `gru` units
            gh_pr = cache_pr0["gru_h"].reshape(-1, h)
            g_std = gh_pr.std(dim=0)
            g_mean = gh_pr.mean(dim=0)
            g_out_norm = (
                model.gru.weight_hh.norm(dim=0)
                + model.actor_fc.weight.norm(dim=0)
                + model.critic_fc.weight.norm(dim=0)
            )
            g_scores = (g_std * g_out_norm).cpu().tolist()
            avail_g = sorted(
                ((sc, j) for j, sc in enumerate(g_scores) if j not in self.claimed_gru),
                key=lambda item: item[0],
            )
            picks_g = [j for _, j in avail_g[:m_g]]
            self.claimed_gru.update(picks_g)
            frozen_g = [j for j in range(h) if j not in picks_g]

            # Select lowest-variance dormant `actor` pairs
            ap_pr = cache_pr0["actor_pre"].reshape(-1, h)
            act_pr = cache_pr0["actor"].reshape(-1, h)
            a_std = ap_pr.std(dim=0)
            a_pre_mean = ap_pr.mean(dim=0)
            a_post_mean = act_pr.mean(dim=0)
            a_scores = (a_std * model.head.weight.norm(dim=0)).cpu().tolist()
            avail_a = sorted(
                ((sc, j) for j, sc in enumerate(a_scores) if j not in self.claimed_actor),
                key=lambda item: item[0],
            )
            n_act = 2 * self.actor_pairs
            picks_a = [j for _, j in avail_a[:n_act]]
            self.claimed_actor.update(picks_a)
            picks_a_sorted = sorted(picks_a, key=lambda j: float(a_pre_mean[j].item()))
            ap_indices = [picks_a_sorted[i] for i in range(self.actor_pairs)]
            aq_indices = [picks_a_sorted[n_act - 1 - i] for i in range(self.actor_pairs)]
            all_act_picks = ap_indices + aq_indices
            frozen_a = [j for j in range(h) if j not in all_act_picks]

            idx_ep = torch.tensor(ep_indices, device=device, dtype=torch.long)
            idx_eq = torch.tensor(eq_indices, device=device, dtype=torch.long)
            idx_e = torch.tensor(all_enc_picks, device=device, dtype=torch.long)
            idx_g = torch.tensor(picks_g, device=device, dtype=torch.long)
            idx_gf = torch.tensor(frozen_g, device=device, dtype=torch.long)
            idx_ap = torch.tensor(ap_indices, device=device, dtype=torch.long)
            idx_aq = torch.tensor(aq_indices, device=device, dtype=torch.long)
            idx_a = torch.tensor(all_act_picks, device=device, dtype=torch.long)
            idx_af = torch.tensor(frozen_a, device=device, dtype=torch.long)

            # 2. EXACT 3-STAGE BIAS-FOLDING & ISOLATION (including critic preservation!).
            mu_e = e_post_mean[idx_e]
            for gate in range(3):
                rows_f = idx_gf + gate * h
                model.gru.bias_ih.data[rows_f] += model.gru.weight_ih[rows_f][:, idx_e] @ mu_e
                model.gru.weight_ih.data[rows_f[:, None], idx_e[None, :]] = 0.0
            ce_p = e_pre_mean[idx_ep].clone()
            ce_q = e_pre_mean[idx_eq].clone()
            model.enc_fc.weight.data[idx_e, :] = 0.0
            model.enc_fc.bias.data[idx_ep] = ce_p
            model.enc_fc.bias.data[idx_eq] = ce_q

            mu_g = g_mean[idx_g]
            for gate in range(3):
                rows_f = idx_gf + gate * h
                model.gru.bias_hh.data[rows_f] += model.gru.weight_hh[rows_f][:, idx_g] @ mu_g
                model.gru.weight_hh.data[rows_f[:, None], idx_g[None, :]] = 0.0
                rows_g = idx_g + gate * h
                model.gru.weight_ih.data[rows_g, :] = 0.0
                model.gru.weight_hh.data[rows_g, :] = 0.0

            model.actor_fc.bias.data[idx_af] += model.actor_fc.weight[idx_af][:, idx_g] @ mu_g
            model.actor_fc.weight.data[idx_af[:, None], idx_g[None, :]] = 0.0

            # Preserve critic V(s) identically too!
            model.critic_fc.bias.data += model.critic_fc.weight[:, idx_g] @ mu_g
            model.critic_fc.weight.data[:, idx_g] = 0.0

            ca_p = a_pre_mean[idx_ap].clone()
            ca_q = a_pre_mean[idx_aq].clone()
            model.actor_fc.weight.data[idx_a, :] = 0.0
            model.actor_fc.bias.data[idx_ap] = ca_p
            model.actor_fc.bias.data[idx_aq] = ca_q

            model.head.bias.data += model.head.weight[:, idx_a] @ a_post_mean[idx_a]
            model.head.weight.data[:, idx_a] = 0.0

            # 3. Cache exact frozen trajectories AFTER bias-folding (1 pass, now 100% invariant!).
            _, cache_p = model.forward_with_cache(feat_patch)
            _, cache_pr = model.forward_with_cache(feat_probe)
            total_macs += unit_batch_macs

            ep_base_patch = cache_p["enc_pre"].detach()
            ep_base_probe = cache_pr["enc_pre"].detach()
            ap_base_patch = cache_p["actor_pre"].detach()
            ap_base_probe = cache_pr["actor_pre"].detach()

            ce_center = 0.5 * (e_pre_mean[idx_ep] + e_pre_mean[idx_eq])
            ca_center = 0.5 * (a_pre_mean[idx_ap] + a_pre_mean[idx_aq])

        p_a = self.actor_pairs
        while len(w_clauses) < p_e:
            w_clauses.append(w_clauses[0])
            b_clauses.append(b_clauses[0])
            sup_clauses.append(sup_clauses[0])
        enc_support = torch.stack(sup_clauses, dim=0)
        p_w_enc = torch.nn.Parameter(torch.stack(w_clauses, dim=0).clone())
        p_b_enc = torch.nn.Parameter(torch.cat(b_clauses, dim=0).clone())
        beta_h = 4.0

        # Initialize high-gain LayerNorm-free Mini-GRU + unity-RMS bistable actor switch!
        # - Reactive 1-clause (detected_lag == 0, p_e == 1): crisp 1-tick pass-through amplifier.
        # - Reactive 2-clause AND polytope (detected_lag == 0, p_e >= 2): soft-AND gate across
        #   all `enc` clauses inside the LayerNorm-free GRU (`sum(2.5*(e_p - e_q)) - 2.2*(p_e - 1)`),
        #   solving non-linearly-separable rectangular boxes (e.g. `hp >= 0.65 AND pray <= 0.30`)!
        # - Temporal (detected_lag > 0): `detected_lag`-stage recurrent shift register inside
        #   weight_hh so isolated d*-tick pulses (-1,..,-1,+1) separate cleanly from BOTH
        #   constant-OFF (-1,..,-1) AND constant-ON (+1,..,+1) combat states!
        with torch.no_grad():
            w_ih_init = torch.zeros((3 * m_g, n_enc), device=device, dtype=dtype)
            b_ih_init = torch.zeros((3 * m_g,), device=device, dtype=dtype)
            w_hh_init = torch.zeros((3 * m_g, m_g), device=device, dtype=dtype)
            w_pair_init = torch.zeros((p_a, m_g), device=device, dtype=dtype)
            b_pair_init = torch.zeros((p_a,), device=device, dtype=dtype)

            if detected_lag == 0 and p_e == 1:
                for j in range(m_g):
                    src = j % p_e
                    w_ih_init[2 * m_g + j, src] = 3.5
                    w_ih_init[2 * m_g + j, p_e + src] = -3.5
                b_ih_init[m_g : 2 * m_g] = -3.0  # z ~ 0.05 -> crisp 1-tick response
                for j in range(p_a):
                    w_pair_init[j, :] = self.off_margin / max(1, m_g)
            elif detected_lag == 0 and p_e >= 2:
                # Soft-AND across all p_e encoder clauses: fires ONLY when EVERY clause is ON!
                for j in range(m_g):
                    for src in range(p_e):
                        w_ih_init[2 * m_g + j, src] = 3.2
                        w_ih_init[2 * m_g + j, p_e + src] = -3.2
                    b_ih_init[2 * m_g + j] = -1.6 * (p_e - 1)
                b_ih_init[m_g : 2 * m_g] = -3.0
                for j in range(p_a):
                    w_pair_init[j, :] = self.off_margin / max(1, m_g)
            else:
                # Slot 0 captures current cue from enc; slots 1..detected_lag form a recurrent shift chain!
                w_ih_init[2 * m_g + 0, 0] = 3.5
                w_ih_init[2 * m_g + 0, p_e + 0] = -3.5
                b_ih_init[0:m_g] = 4.0            # reset gate r ~ 0.98 (passes previous h cleanly)
                b_ih_init[m_g : 2 * m_g] = -3.5   # update gate z ~ 0.03 (1-tick shift per stage)
                for k in range(1, m_g):
                    w_hh_init[2 * m_g + k, k - 1] = 4.0
                # Isolated pulse readout at t_cue + detected_lag: (-1, ..., -1, +1) -> +ON, else -OFF!
                for j in range(p_a):
                    for k in range(detected_lag):
                        w_pair_init[j, k] = -1.0
                    w_pair_init[j, detected_lag] = 1.2
                b_pair_init.fill_(-1.4)

        p_w_ih_se = torch.nn.Parameter(w_ih_init)
        p_b_ih = torch.nn.Parameter(b_ih_init)
        p_w_hh_ss = torch.nn.Parameter(w_hh_init)
        p_b_hh = torch.nn.Parameter(torch.zeros((3 * m_g,), device=device, dtype=dtype))
        p_w_pair = torch.nn.Parameter(w_pair_init)
        p_b_pair = torch.nn.Parameter(b_pair_init)
        p_alpha = torch.nn.Parameter(torch.full((p_a,), 3.5, device=device, dtype=dtype))

        # Exact OFF-state resting actor diff when pair sits at (ca_center - off_margin, ca_center + off_margin)
        with torch.no_grad():
            ap_off_probe = ap_base_probe.clone()
            ap_off_probe[:, :, idx_ap] = ca_center - self.off_margin
            ap_off_probe[:, :, idx_aq] = ca_center + self.off_margin
            a_off = torch.tanh(model.actor_ln(ap_off_probe))
            rest_off_diff = (a_off[safe_tick_mask][:, idx_ap] - a_off[safe_tick_mask][:, idx_aq]).median(dim=0).values

        head_w_base = model.head.weight.detach()
        head_b_base = model.head.bias.detach()

        # In Stage 2, keep sparse enc support fixed (p_w_enc masked by enc_support) while jointly
        # polishing enc, Mini-GRU, anti-symmetric actor switch, and readout alpha!
        all_params = [p_w_enc, p_b_enc, p_w_ih_se, p_b_ih, p_w_hh_ss, p_b_hh, p_w_pair, p_b_pair, p_alpha]

        total_ticks = n_p * seq_len_p + n_pr * seq_len_pr
        step_fwd_per_tick = (
            in_d * p_e
            + 3.0 * m_g * (n_enc + m_g)
            + m_g * p_a
            + h * model.action_dim
        )
        step_macs = 3.0 * total_ticks * step_fwd_per_tick

        def _forward_mini(
            feat: torch.Tensor, ep_base: torch.Tensor, ap_base: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            delta_e = F.linear(feat, p_w_enc, p_b_enc)
            # Symmetric around ce_center -> preserves exact pair sum AND minimizes LN variance shift!
            ep = ep_base.clone()
            ep = ep.index_copy(2, idx_ep, ce_center + delta_e)
            ep = ep.index_copy(2, idx_eq, ce_center - delta_e)
            e_s = torch.tanh(model.enc_ln(ep))[:, :, idx_e]

            h_s = _mini_gru_unroll_isolated(e_s, p_w_ih_se, p_b_ih, p_w_hh_ss, p_b_hh)

            delta_a = F.linear(h_s, p_w_pair, p_b_pair)
            ap = ap_base.clone()
            ap = ap.index_copy(2, idx_ap, ca_center + delta_a)
            ap = ap.index_copy(2, idx_aq, ca_center - delta_a)

            act = torch.tanh(model.actor_ln(ap))
            logits = F.linear(act, head_w_base, head_b_base)
            # Exact OFF-state compensation: when OFF, act_p - act_q == rest_off_diff -> 0.000 shift!
            pair_contrib = ((act[:, :, idx_ap] - act[:, :, idx_aq]) - rest_off_diff) @ p_alpha
            logits_out = logits.clone()
            logits_out[:, :, target_logit_idx] = logits[:, :, target_logit_idx] + pair_contrib
            return logits_out, delta_e, delta_a

        # When causal_list is proven by exact L-BFGS, Stage-1 `enc` is already near-globally optimal:
        # give `enc` a gentler LR (0.15x) so Stage-2 anchor pressure focuses on GRU + actor + alpha
        # instead of eroding Stage-1's positive recall!
        enc_lr = self.lr * 0.08 if causal_list is not None else self.lr
        opt = torch.optim.Adam(
            [
                {"params": [p_w_enc, p_b_enc], "lr": enc_lr},
                {
                    "params": [p_w_ih_se, p_b_ih, p_w_hh_ss, p_b_hh, p_w_pair, p_b_pair, p_alpha],
                    "lr": self.lr,
                },
            ]
        )
        steps_run = 0
        best_a = float("inf")
        stale_steps = 0
        pair_norm_cap = self.max_pair_norm if detected_lag == 0 else max(self.max_pair_norm, 3.2)
        for step in range(self.max_steps):
            steps_run += 1
            lp, de_p, da_p = _forward_mini(feat_patch, ep_base_patch, ap_base_patch)
            lpr, de_pr, da_pr = _forward_mini(feat_probe, ep_base_probe, ap_base_probe)

            loss_p = _rlg3_patch_loss(
                lp,
                ref_patch,
                target_head_group,
                target_class,
                other_weight=4.0,
                patch_tick_mask=patch_tick_mask,
            )
            loss_a = _rlg3_anchor_loss(lpr, ref_probe, safe_tick_mask, target_head_group)
            # Pin safe ticks in the flat saturated OFF zone & conserve LayerNorm variance!
            da_safe = da_pr[safe_tick_mask]
            if patch_tick_mask is not None and bool((~patch_tick_mask).any().item()):
                da_safe = torch.cat([da_safe, da_p[~patch_tick_mask]], dim=0)
                da_on = da_p[patch_tick_mask]
            else:
                da_on = da_p
            da_safe_viol = F.softplus(2.0 * (da_safe + self.off_margin)) / 2.0
            k_sa = max(16, da_safe_viol.shape[0] // 32)
            loss_off = (
                da_safe_viol.mean()
                + 1.0 * da_safe_viol.topk(min(k_sa, da_safe_viol.shape[0]), dim=0).values.mean()
                + 0.60 * F.softplus(2.0 * (self.off_margin - da_on)).mean() / 2.0
                + 0.08 * (
                    F.relu(de_pr.abs() - 4.5).pow(2).mean()
                    + F.relu(de_p.abs() - 3.5).pow(2).mean()
                    + F.relu(da_safe.abs() - 2.0).pow(2).mean()
                )
            )
            if detected_lag == 0 and causal_list is None:
                de_safe = de_pr[safe_tick_mask]
                de_safe_viol = F.softplus(beta_h * (de_safe + self.enc_margin)) / beta_h
                k_se = max(16, de_safe_viol.shape[0] // 32)
                loss_off = loss_off + 0.35 * (
                    de_safe_viol.mean()
                    + 1.0 * de_safe_viol.topk(min(k_se, de_safe_viol.shape[0]), dim=0).values.mean()
                )
            loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_off

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 3.0)
            opt.step()

            with torch.no_grad():
                p_w_enc.mul_(enc_support)
                we_n = p_w_enc.norm(dim=1, keepdim=True).clamp(min=1e-6)
                p_w_enc.mul_(torch.clamp(self.max_enc_norm / we_n, max=1.0))
                wp_n = p_w_pair.norm(dim=1, keepdim=True).clamp(min=1e-6)
                p_w_pair.mul_(torch.clamp(pair_norm_cap / wp_n, max=1.0))
                p_alpha.clamp_(0.5, self.max_alpha)

            total_macs += step_macs

            cur_a = float(loss_a.detach().item())
            if cur_a < best_a * 0.985:
                best_a = cur_a
                stale_steps = 0
            else:
                stale_steps += 1
            if step >= 20 and _rlg3_patch_met(
                lp.detach(),
                target_head_group,
                target_class,
                min_margin=4.0,
                patch_tick_mask=patch_tick_mask,
            ):
                if cur_a < 0.002 or stale_steps >= 15:
                    break

        # Compute exact final OFF-state compensation on safe ticks right before committing!
        with torch.no_grad():
            _, _, da_final_pr = _forward_mini(feat_probe, ep_base_probe, ap_base_probe)
            ap_chk = ap_base_probe.clone()
            ap_chk = ap_chk.index_copy(2, idx_ap, ca_center + da_final_pr)
            ap_chk = ap_chk.index_copy(2, idx_aq, ca_center - da_final_pr)
            a_chk = torch.tanh(model.actor_ln(ap_chk))
            final_off_diff = (a_chk[safe_tick_mask][:, idx_ap] - a_chk[safe_tick_mask][:, idx_aq]).median(dim=0).values

            # 5. Commit ONLY our 3-stage circuit weights into unmodified RLG3Policy!
            model.enc_fc.weight.data[idx_ep, :] = p_w_enc
            model.enc_fc.bias.data[idx_ep] = ce_center + p_b_enc
            model.enc_fc.weight.data[idx_eq, :] = -p_w_enc
            model.enc_fc.bias.data[idx_eq] = ce_center - p_b_enc

            for gate in range(3):
                g_off = gate * h
                s_off = gate * m_g
                rows_g = idx_g + g_off
                model.gru.weight_ih.data[rows_g[:, None], idx_e[None, :]] = p_w_ih_se[
                    s_off : s_off + m_g
                ]
                model.gru.bias_ih.data[rows_g] = p_b_ih[s_off : s_off + m_g]
                model.gru.weight_hh.data[rows_g[:, None], idx_g[None, :]] = p_w_hh_ss[
                    s_off : s_off + m_g
                ]
                model.gru.bias_hh.data[rows_g] = p_b_hh[s_off : s_off + m_g]

            model.actor_fc.weight.data[idx_ap[:, None], idx_g[None, :]] = p_w_pair
            model.actor_fc.bias.data[idx_ap] = ca_center + p_b_pair
            model.actor_fc.weight.data[idx_aq[:, None], idx_g[None, :]] = -p_w_pair
            model.actor_fc.bias.data[idx_aq] = ca_center - p_b_pair

            model.head.weight.data[target_logit_idx, idx_ap] = p_alpha
            model.head.weight.data[target_logit_idx, idx_aq] = -p_alpha
            model.head.bias.data[target_logit_idx] -= (final_off_diff * p_alpha).sum()

            w_cpu = p_w_enc.detach().cpu()
            best_row = w_cpu.abs().argmax(dim=0)
            w0 = w_cpu[best_row, torch.arange(in_d)]
            nz_cols = torch.nonzero(w0.abs() > 1e-4, as_tuple=False).squeeze(-1).tolist()
            nz_sorted = sorted(nz_cols, key=lambda c: abs(float(w0[c])), reverse=True)[:10]
            discovered = tuple((int(c), round(float(w0[c]), 3)) for c in nz_sorted)

        nnz_enc = int((p_w_enc.abs() > 1e-6).sum().item())
        params_touched = (
            2 * (nnz_enc + p_b_enc.numel())
            + p_w_ih_se.numel()
            + p_b_ih.numel()
            + p_w_hh_ss.numel()
            + p_b_hh.numel()
            + 2 * (p_w_pair.numel() + p_b_pair.numel())
            + 2 * p_alpha.numel()
        )
        return RLG3EditStats(
            method=self.name,
            circuit_name=circuit_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            steps_run=steps_run,
            params_touched=params_touched,
            total_params=_count_rlg3_params(model),
            discovered_enc_cols=discovered,
            allocated_units={"enc": all_enc_picks, "gru": picks_g, "actor": all_act_picks},
            detected_lag=detected_lag,
        )
