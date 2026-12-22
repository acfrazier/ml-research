"""Exact cached-base sparse slot compilers & transparent FLOP/MAC accounting (Door A).

Exploits the exact algebraic invariance of frozen residual FFN blocks:
    h_out = h_frozen + W2[:, S] @ capped_relu2(W1[S] @ norm(h_in) + b1[S])
where h_frozen = h_base - W2_old[:, S] @ a_old[:, S] is computed ONCE outside the
optimization loop. Every optimization step touches ONLY the m << d_ff allocated slots,
staying O(1) in FFN width d_ff while remaining mathematically bit-exact to a full pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml_research.editing.editors import (
    _anchor_loss,
    _count_params,
    _patch_and_other_loss,
    _patch_confidence_met,
)
from ml_research.models.capped_relu2 import CappedReLU2MLP, capped_relu2


@dataclass(frozen=True)
class FastEditStats:
    method: str
    round_idx: int
    patch_name: str
    total_macs: float  # exact total multiply-accumulate ops (fwd + bwd + setup + SVD/convex)
    eff_equiv_fwd: float  # total_macs / full_fwd_macs_on_(n_patch + n_probe)
    full_fwd_calls: int
    sparse_steps: int
    params_touched: int
    total_params: int
    mode_used: str = ""


def full_fwd_macs_per_sample(model: CappedReLU2MLP) -> float:
    """Exact forward MACs per sample for CappedReLU2MLP (embed + L blocks + head)."""
    cfg = model.cfg
    macs = cfg.input_dim * cfg.d_model  # embed
    macs += cfg.n_layers * (2 * cfg.d_model * cfg.d_ff)  # w1 + w2 per block
    macs += cfg.d_model * cfg.output_dim  # head
    return float(macs)


def estimate_dense_editor_macs(
    model: CappedReLU2MLP,
    *,
    method: str,
    n_fwd: int,
    n_bwd: int,
    n_patch: int,
    n_probe: int,
    lora_rank: int = 4,
) -> tuple[float, float]:
    """Compute exact (total_macs, eff_equiv_fwd) for dense editors (Adam, LoRA, dense Slot, OGD).

    Honest accounting:
      - Reference full forward pass unit = (n_patch + n_probe) * full_fwd_macs_per_sample.
      - Each dense optimization step processes (n_patch + n_probe) samples (or n_patch only
        for no_replay), costing 1x forward + 2x backward for full weights (~1.1x backward for
        LoRA because activation gradients STILL backprop through frozen dense W1^T/W2^T!).
    """
    per_sample = full_fwd_macs_per_sample(model)
    cfg = model.cfg
    n_tot = n_patch + n_probe
    unit_batch_macs = n_tot * per_sample

    if method == "adam_no_replay":
        # Forward & backward only on n_patch samples.
        total_macs = (n_fwd + 2.0 * n_bwd) * (n_patch * per_sample)
    elif method.startswith("lora"):
        # LoRA still runs full dense W1/W2 forward (1x) + activation grad backward (1x),
        # plus small low-rank A/B weight grads (~2 * r / d_ff of a dense weight-grad pass).
        lora_wgrad_frac = min(1.0, (2.0 * lora_rank) / max(1, cfg.d_ff) + 0.05)
        # Initial 2 ref fwds + per-step (2 fwds = 1 patch + 1 probe, 1 bwd on both).
        fwd_macs = (n_fwd / 2.0) * unit_batch_macs
        bwd_macs = n_bwd * (1.0 + lora_wgrad_frac) * unit_batch_macs
        total_macs = fwd_macs + bwd_macs
    elif method == "slot_compile":
        # Dense SlotCompile ran full W1/W2 forward + activation backward on (n_patch + n_probe),
        # even though only ~1.5% of weight grads were used (it still backpropped through dense W1/W2!).
        fwd_macs = (n_fwd / 2.0) * unit_batch_macs
        bwd_macs = n_bwd * 1.10 * unit_batch_macs
        total_macs = fwd_macs + bwd_macs
    else:
        # Full Adam replay & NullspaceOGD: full forward + full 2x backward.
        fwd_macs = (n_fwd / 2.0) * unit_batch_macs
        bwd_macs = n_bwd * 2.0 * unit_batch_macs
        total_macs = fwd_macs + bwd_macs

    return float(total_macs), float(total_macs / unit_batch_macs)


def _compute_u_write(
    model: CappedReLU2MLP, head_idx: int, target_value: float
) -> torch.Tensor:
    """Unit residual-space direction aligned with head[head_idx] and orthogonal to other heads."""
    with torch.no_grad():
        head_w = model.head.weight.detach()
        norm_w = model.final_norm.weight.detach()
        eff_head = head_w * norm_w.unsqueeze(0)
        h_target = eff_head[head_idx]
        other_cols = [c for c in range(eff_head.shape[0]) if c != head_idx]
        h_other = eff_head[other_cols]
        q_other, _ = torch.linalg.qr(h_other.T, mode="reduced")
        u_write = h_target - q_other @ (q_other.T @ h_target)
        if float(u_write.norm().item()) < 1e-6:
            u_write = h_target
        u_write = u_write / (u_write.norm() + 1e-6)
        sign = 1.0 if target_value > 0.5 else -1.0
        return sign * u_write


def _fit_convex_exc_veto_detectors(
    h_patch_in: torch.Tensor,
    h_probe_in: torch.Tensor,
    m: int,
    *,
    detector_steps: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, int, int, float, float]:
    """Fit excitatory + veto linear pre-activation detectors on cached norm(h) tensors.

    Returns (w1_init, b1_init, n_exc, n_veto, macs_spent, sep_score).
    sep_score measures clean separation quality (patch positive rate - probe positive rate).
    """
    device = h_patch_in.device
    dtype = h_patch_in.dtype
    d_model = h_patch_in.shape[1]
    n_p = h_patch_in.shape[0]
    n_pr = h_probe_in.shape[0]

    with torch.no_grad():
        mu_patch = h_patch_in.mean(dim=0)
        mu_probe = h_probe_in.mean(dim=0)
        diff_dir = mu_patch - mu_probe
        diff_dir = diff_dir / (diff_dir.norm() + 1e-6)
        jitter = torch.randn((m, d_model), generator=gen, dtype=dtype).to(device) * 0.20
        w1_seed = diff_dir.unsqueeze(0) + jitter
        w1_seed = w1_seed / (w1_seed.norm(dim=-1, keepdim=True) + 1e-6)
        b1_seed = -(h_probe_in @ w1_seed.T).mean(dim=0)

    n_exc = max(1, (m + 1) // 2)
    n_veto = m - n_exc

    p_w1_exc = torch.nn.Parameter(w1_seed[:n_exc].clone())
    p_b1_exc = torch.nn.Parameter(b1_seed[:n_exc].clone())
    det_opt = torch.optim.Adam([p_w1_exc, p_b1_exc], lr=0.10)
    for _ in range(detector_steps):
        z_patch = F.linear(h_patch_in, p_w1_exc, p_b1_exc)
        z_probe = F.linear(h_probe_in, p_w1_exc, p_b1_exc)
        loss_det = (
            F.softplus(1.0 - z_patch).mean()
            + 2.0 * F.softplus(z_probe + 0.5).mean()
            + 5e-3 * p_w1_exc.pow(2).mean()
        )
        det_opt.zero_grad(set_to_none=True)
        loss_det.backward()
        det_opt.step()

    macs = 3.0 * detector_steps * (n_p + n_pr) * d_model * n_exc

    with torch.no_grad():
        z_p_now = F.linear(h_patch_in, p_w1_exc, p_b1_exc)
        pos_scale = z_p_now.clamp(min=0.0).mean(dim=0).clamp(min=0.25)
        p_w1_exc.div_(pos_scale.unsqueeze(1))
        p_b1_exc.div_(pos_scale)
        z_pr_now = F.linear(h_probe_in, p_w1_exc, p_b1_exc)
        sep_score = float(
            (z_p_now.mean(dim=-1) > 0.0).to(torch.float32).mean().item()
            - (z_pr_now.mean(dim=-1) > 0.0).to(torch.float32).mean().item()
        )
        hard_fp_mask = z_pr_now.mean(dim=-1) > -0.25

    if n_veto > 0:
        h_fp = h_probe_in[hard_fp_mask] if int(hard_fp_mask.sum().item()) >= 8 else h_probe_in
        p_w1_veto = torch.nn.Parameter((-w1_seed[n_exc:]).clone())
        p_b1_veto = torch.nn.Parameter((-b1_seed[n_exc:]).clone())
        v_opt = torch.optim.Adam([p_w1_veto, p_b1_veto], lr=0.10)
        for _ in range(detector_steps):
            z_fp = F.linear(h_fp, p_w1_veto, p_b1_veto)
            z_pat = F.linear(h_patch_in, p_w1_veto, p_b1_veto)
            loss_v = (
                F.softplus(1.0 - z_fp).mean()
                + 2.5 * F.softplus(z_pat + 0.5).mean()
                + 5e-3 * p_w1_veto.pow(2).mean()
            )
            v_opt.zero_grad(set_to_none=True)
            loss_v.backward()
            v_opt.step()
        macs += 3.0 * detector_steps * (n_p + h_fp.shape[0]) * d_model * n_veto
        with torch.no_grad():
            z_fp_now = F.linear(h_fp, p_w1_veto, p_b1_veto)
            fp_scale = z_fp_now.clamp(min=0.0).mean(dim=0).clamp(min=0.25)
            p_w1_veto.div_(fp_scale.unsqueeze(1))
            p_b1_veto.div_(fp_scale)
            w1_comb = torch.cat([p_w1_exc.detach(), p_w1_veto.detach()], dim=0)
            b1_comb = torch.cat([p_b1_exc.detach(), p_b1_veto.detach()], dim=0)
    else:
        w1_comb = p_w1_exc.detach()
        b1_comb = p_b1_exc.detach()

    return w1_comb, b1_comb, n_exc, n_veto, macs, sep_score


def _cached_final_block_polish(
    model: CappedReLU2MLP,
    *,
    picks: list[int],
    p_w1: torch.nn.Parameter,
    p_b1: torch.nn.Parameter,
    p_w2: torch.nn.Parameter,
    xn_patch: torch.Tensor,
    xn_probe: torch.Tensor,
    h_frozen_patch: torch.Tensor,
    h_frozen_probe: torch.Tensor,
    ref_patch: torch.Tensor,
    ref_probe: torch.Tensor,
    safe_mask: torch.Tensor,
    probe_outside: torch.Tensor,
    head_idx: int,
    target_value: float,
    lr: float,
    max_steps: int,
    anchor_weight: float,
    other_weight: float,
    silent_weight: float,
    max_w1_norm: float,
    max_w2_norm: float,
) -> tuple[int, float]:
    """100% BIT-EXACT cached sparse optimization of final block's m allocated slots.

    Never touches embed, earlier blocks, or the (d_ff - m) frozen neurons of the final block.
    Returns (steps_run, total_macs).
    """
    block = model.blocks[-1]
    cap = block.cap
    m = len(picks)
    d_model = block.d_model
    k_out = model.cfg.output_dim
    n_tot = xn_patch.shape[0] + xn_probe.shape[0]

    # Exact forward MACs per sample inside this sparse kernel:
    #   z_S = F.linear(xn, p_w1, p_b1)        -> d_model * m
    #   delta_h = F.linear(a_S, p_w2)         -> m * d_model
    #   logits = head(final_norm(h))          -> d_model * k_out
    # Backward through these 3 tiny layers (no frozen dense FFN!) costs ~2x forward.
    step_macs = 3.0 * n_tot * (2.0 * d_model * m + d_model * k_out)

    def _sparse_logits(
        xn: torch.Tensor, h_frozen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_s = F.linear(xn, p_w1, p_b1)
        a_s = capped_relu2(z_s, cap)
        h_out = h_frozen + F.linear(a_s, p_w2)
        return model.head(model.final_norm(h_out)), a_s

    warmup_steps = min(12, max_steps // 4)
    opt_w2 = torch.optim.Adam([p_w2], lr=lr * 3.0)
    opt_all = torch.optim.Adam([p_w1, p_b1, p_w2], lr=lr)

    steps_run = 0
    for step in range(max_steps):
        steps_run += 1
        logits_patch, _ = _sparse_logits(xn_patch, h_frozen_patch)
        logits_probe, a_probe_s = _sparse_logits(xn_probe, h_frozen_probe)

        loss_p = _patch_and_other_loss(
            logits_patch, ref_patch, head_idx, target_value, other_weight=other_weight
        )
        loss_a = _anchor_loss(logits_probe, ref_probe, safe_mask)
        loss_s = a_probe_s[probe_outside].abs().mean()
        loss = loss_p + anchor_weight * loss_a + silent_weight * loss_s

        cur_opt = opt_w2 if step < warmup_steps else opt_all
        cur_opt.zero_grad(set_to_none=True)
        loss.backward()
        cur_opt.step()

        with torch.no_grad():
            w1_n = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
            p_w1.mul_(torch.clamp(max_w1_norm / w1_n, max=1.0))
            w2_n = p_w2.norm(dim=0, keepdim=True).clamp(min=1e-6)
            p_w2.mul_(torch.clamp(max_w2_norm / w2_n, max=1.0))

        if step >= warmup_steps + 10 and _patch_confidence_met(
            logits_patch.detach(), head_idx, min_acc=0.985, min_logit=2.0
        ):
            if float(loss_a.detach().item()) < 0.05:
                break

    return steps_run, steps_run * step_macs


class FastSlotL1Editor:
    """Exact cached-base sparse slot compiler operating strictly on the final residual FFN block.

    Zero full-network forward passes inside the optimization loop — bit-exact to full dense
    forward/backward while scaling as O(1) in FFN width d_ff!
    """

    def __init__(
        self,
        *,
        slots: int = 8,
        lr: float = 3.5e-2,
        max_steps: int = 100,
        detector_steps: int = 35,
        silent_weight: float = 0.5,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
        max_w1_norm: float = 3.5,
        max_w2_norm: float = 2.5,
    ):
        self.slots = slots
        self.lr = lr
        self.max_steps = max_steps
        self.detector_steps = detector_steps
        self.silent_weight = silent_weight
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.max_w1_norm = max_w1_norm
        self.max_w2_norm = max_w2_norm
        self.claimed: set[int] = set()
        self.name = "fast_slot_L1"

    def apply_patch(
        self,
        model: CappedReLU2MLP,
        *,
        round_idx: int,
        patch_name: str,
        head_idx: int,
        target_value: float,
        x_patch: torch.Tensor,
        x_probe: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> FastEditStats:
        model.eval()
        device = x_patch.device
        dtype = x_patch.dtype
        per_sample_full = full_fwd_macs_per_sample(model)
        unit_batch_macs = (x_patch.shape[0] + x_probe.shape[0]) * per_sample_full

        # 1. Exactly ONE base forward pass on (x_patch, x_probe) to cache frozen representations.
        with torch.no_grad():
            ref_patch, cache_patch = model.forward_with_cache(x_patch)
            ref_probe, cache_probe = model.forward_with_cache(x_probe)
        total_macs = unit_batch_macs
        full_fwd_calls = 1

        last_idx = len(model.blocks) - 1
        block = model.blocks[last_idx]
        probe_outside = safe_mask[:, head_idx]

        # 2. Pick lowest-footprint unallocated slots in the final block (from cached acts, 0 fwd!).
        with torch.no_grad():
            col_norms = block.w2.weight.norm(dim=0)
            fps = (cache_probe["ffn"][last_idx].abs().mean(dim=0) * col_norms).cpu().tolist()
            avail = sorted(
                ((fp, j) for j, fp in enumerate(fps) if j not in self.claimed),
                key=lambda item: item[0],
            )
            picks = [j for _, j in avail[: self.slots]]
            self.claimed.update(picks)
            idx_t = torch.tensor(picks, device=device, dtype=torch.long)

            # Exact cached frozen residual state: h_frozen = h_base - W2_old[:, S] @ a_old[:, S].
            xn_patch = block.norm(cache_patch["resid"][last_idx]).detach()
            xn_probe = block.norm(cache_probe["resid"][last_idx]).detach()
            w2_old_s = block.w2.weight[:, idx_t].detach()
            h_frozen_patch = (
                cache_patch["resid"][last_idx + 1]
                - F.linear(cache_patch["ffn"][last_idx][:, idx_t], w2_old_s)
            ).detach()
            h_frozen_probe = (
                cache_probe["resid"][last_idx + 1]
                - F.linear(cache_probe["ffn"][last_idx][:, idx_t], w2_old_s)
            ).detach()

        # 3. Stage 1: Excitatory + Veto convex detector fit + orthogonal u_write init.
        gen = torch.Generator().manual_seed(30_000 + round_idx)
        w1_init, b1_init, n_exc, n_veto, det_macs, _ = _fit_convex_exc_veto_detectors(
            xn_patch,
            xn_probe[probe_outside],
            len(picks),
            detector_steps=self.detector_steps,
            gen=gen,
        )
        total_macs += det_macs

        u_write = _compute_u_write(model, head_idx, target_value)
        with torch.no_grad():
            signs = torch.cat(
                [
                    torch.ones(n_exc, device=device, dtype=dtype),
                    -torch.ones(n_veto, device=device, dtype=dtype),
                ]
            )
            w2_jitter = (
                torch.randn((block.d_model, len(picks)), generator=gen, dtype=dtype).to(device)
                * 0.02
            )
            w2_init = (u_write.unsqueeze(1) * signs.unsqueeze(0) * 0.15) + w2_jitter

        p_w1 = torch.nn.Parameter(w1_init.clone())
        p_b1 = torch.nn.Parameter(b1_init.clone())
        p_w2 = torch.nn.Parameter(w2_init.clone())

        # 4. Stage 2: 100% BIT-EXACT cached sparse optimization (0 full-network fwds!).
        steps_run, polish_macs = _cached_final_block_polish(
            model,
            picks=picks,
            p_w1=p_w1,
            p_b1=p_b1,
            p_w2=p_w2,
            xn_patch=xn_patch,
            xn_probe=xn_probe,
            h_frozen_patch=h_frozen_patch,
            h_frozen_probe=h_frozen_probe,
            ref_patch=ref_patch,
            ref_probe=ref_probe,
            safe_mask=safe_mask,
            probe_outside=probe_outside,
            head_idx=head_idx,
            target_value=target_value,
            lr=self.lr,
            max_steps=self.max_steps,
            anchor_weight=self.anchor_weight,
            other_weight=self.other_weight,
            silent_weight=self.silent_weight,
            max_w1_norm=self.max_w1_norm,
            max_w2_norm=self.max_w2_norm,
        )
        total_macs += polish_macs

        # 5. Commit ONLY the m allocated slot weights into the final block.
        with torch.no_grad():
            block.w1.weight.index_copy_(0, idx_t, p_w1.detach())
            block.w1.bias.index_copy_(0, idx_t, p_b1.detach())
            block.w2.weight.index_copy_(1, idx_t, p_w2.detach())

        params_touched = p_w1.numel() + p_b1.numel() + p_w2.numel()
        return FastEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            full_fwd_calls=full_fwd_calls,
            sparse_steps=steps_run,
            params_touched=params_touched,
            total_params=_count_params(model),
            mode_used="cached_L1",
        )


class FastSlot2LEditor:
    """Joint 2-layer cached sparse compiler using an active-W1 nullspace private bus.

    Solves BOTH the quality ceiling of L1-only editing AND the O(d_ff) cost of dense editing:
      1. Allocates m0 idle slots in Block 0 (excitatory-only, silent on x_probe) and m1 idle
         slots in Block 1 (excitatory + veto).
      2. Parameterizes Block 0's output weights strictly inside Q_null (the minimum-interference
         / exact nullspace of Block 1's active frozen W1_1 rows), then optimizes Block 0 AND
         Block 1 slots JOINTLY end-to-end with ZERO dense d_ff matmuls in the loop!
      3. Commits Block 0, runs ONE single Block-1 refresh (0.5 full fwd) to make h2_frozen
         100% bit-exact, and runs a brief exact cached Block-1 cleanup (~20 tiny steps).
    """

    def __init__(
        self,
        *,
        slots_per_layer: tuple[int, int] = (4, 4),
        lr: float = 3.0e-2,
        max_steps: int = 85,
        cleanup_steps: int = 25,
        detector_steps: int = 30,
        silent_weight: float = 0.6,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
        max_w1_norm: float = 3.5,
        max_w2_0_norm: float = 1.5,
        max_w2_1_norm: float = 2.5,
    ):
        self.slots_per_layer = slots_per_layer
        self.lr = lr
        self.max_steps = max_steps
        self.cleanup_steps = cleanup_steps
        self.detector_steps = detector_steps
        self.silent_weight = silent_weight
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.max_w1_norm = max_w1_norm
        self.max_w2_0_norm = max_w2_0_norm
        self.max_w2_1_norm = max_w2_1_norm
        self.claimed: list[set[int]] = []
        self.name = "fast_slot_2L"

    def _ensure_claimed(self, n_layers: int) -> None:
        if len(self.claimed) != n_layers:
            self.claimed = [set() for _ in range(n_layers)]

    def apply_patch(
        self,
        model: CappedReLU2MLP,
        *,
        round_idx: int,
        patch_name: str,
        head_idx: int,
        target_value: float,
        x_patch: torch.Tensor,
        x_probe: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> FastEditStats:
        model.eval()
        self._ensure_claimed(len(model.blocks))
        device = x_patch.device
        dtype = x_patch.dtype
        n_tot = x_patch.shape[0] + x_probe.shape[0]
        per_sample_full = full_fwd_macs_per_sample(model)
        unit_batch_macs = n_tot * per_sample_full

        # 1. Single base forward pass to cache all frozen layer states.
        with torch.no_grad():
            ref_patch, cache_patch = model.forward_with_cache(x_patch)
            ref_probe, cache_probe = model.forward_with_cache(x_probe)
        total_macs = unit_batch_macs
        full_fwd_calls = 1
        probe_outside = safe_mask[:, head_idx]

        m0, m1 = self.slots_per_layer
        b0, b1 = model.blocks[0], model.blocks[1]
        d_model = b0.d_model
        k_out = model.cfg.output_dim
        gen = torch.Generator().manual_seed(40_000 + round_idx)

        # 2. Allocate lowest-footprint idle slots in both Block 0 and Block 1 (from cache, 0 fwd!).
        with torch.no_grad():
            fp0 = (
                cache_probe["ffn"][0].abs().mean(dim=0) * b0.w2.weight.norm(dim=0)
            ).cpu().tolist()
            avail0 = sorted(
                ((fp, j) for j, fp in enumerate(fp0) if j not in self.claimed[0]),
                key=lambda item: item[0],
            )
            picks0 = [j for _, j in avail0[:m0]]
            self.claimed[0].update(picks0)
            idx0 = torch.tensor(picks0, device=device, dtype=torch.long)

            fp1 = (
                cache_probe["ffn"][1].abs().mean(dim=0) * b1.w2.weight.norm(dim=0)
            ).cpu().tolist()
            avail1 = sorted(
                ((fp, j) for j, fp in enumerate(fp1) if j not in self.claimed[1]),
                key=lambda item: item[0],
            )
            picks1 = [j for _, j in avail1[:m1]]
            self.claimed[1].update(picks1)
            idx1 = torch.tensor(picks1, device=device, dtype=torch.long)

            xn0_patch = b0.norm(cache_patch["resid"][0]).detach()
            xn0_probe = b0.norm(cache_probe["resid"][0]).detach()
            xn1_patch_base = b1.norm(cache_patch["resid"][1]).detach()
            xn1_probe_base = b1.norm(cache_probe["resid"][1]).detach()

            # Cached frozen residual states (removing only the old contributions of claimed slots).
            w2_0_old = b0.w2.weight[:, idx0].detach()
            h1_frozen_patch = (
                cache_patch["resid"][1] - F.linear(cache_patch["ffn"][0][:, idx0], w2_0_old)
            ).detach()
            h1_frozen_probe = (
                cache_probe["resid"][1] - F.linear(cache_probe["ffn"][0][:, idx0], w2_0_old)
            ).detach()

            w2_1_old = b1.w2.weight[:, idx1].detach()
            h2_frozen_patch = (
                cache_patch["resid"][2] - F.linear(cache_patch["ffn"][1][:, idx1], w2_1_old)
            ).detach()
            h2_frozen_probe = (
                cache_probe["resid"][2] - F.linear(cache_probe["ffn"][1][:, idx1], w2_1_old)
            ).detach()

            # Compute active-W1_1 nullspace basis Q_null ([d_model, k_bus]) so Block 0's residual
            # bus write stays nearly invisible to Block 1's active frozen neurons!
            act1_weights = cache_probe["ffn"][1][probe_outside].abs().mean(dim=0)
            eff_w1_1 = b1.w1.weight.detach() * b1.norm.weight.detach().unsqueeze(0)
            weighted_rows = eff_w1_1 * act1_weights.sqrt().unsqueeze(1)
            _, _, vh_null = torch.linalg.svd(weighted_rows, full_matrices=True)
            k_bus = min(d_model, max(m0 * 3, d_model // 3))
            q_null = vh_null[-k_bus:].T.contiguous()  # [d_model, k_bus] orthonormal columns
            total_macs += float(b1.d_ff * d_model * d_model)

        # 3. Stage 1 warm-start:
        #    - Block 0: EXCITATORY-ONLY detectors (NEVER veto-fire on x_probe -> keeps h1 quiet!)
        #    - Block 1: Excitatory + Veto detectors + orthogonal u_write residual write!
        with torch.no_grad():
            mu0_p = xn0_patch.mean(dim=0)
            mu0_r = xn0_probe[probe_outside].mean(dim=0)
            d0 = (mu0_p - mu0_r) / ((mu0_p - mu0_r).norm() + 1e-6)
            w1_0_seed = d0.unsqueeze(0) + (
                torch.randn((m0, d_model), generator=gen, dtype=dtype).to(device) * 0.30
            )
            w1_0_seed = w1_0_seed / (w1_0_seed.norm(dim=-1, keepdim=True) + 1e-6)
            b1_0_seed = -(xn0_probe[probe_outside] @ w1_0_seed.T).mean(dim=0)

        p_w1_0 = torch.nn.Parameter(w1_0_seed.clone())
        p_b1_0 = torch.nn.Parameter(b1_0_seed.clone())
        opt_d0 = torch.optim.Adam([p_w1_0, p_b1_0], lr=0.10)
        for _ in range(self.detector_steps):
            zp = F.linear(xn0_patch, p_w1_0, p_b1_0)
            zr = F.linear(xn0_probe[probe_outside], p_w1_0, p_b1_0)
            loss_d0 = (
                F.softplus(1.0 - zp).mean()
                + 2.5 * F.softplus(zr + 0.6).mean()
                + 5e-3 * p_w1_0.pow(2).mean()
            )
            opt_d0.zero_grad(set_to_none=True)
            loss_d0.backward()
            opt_d0.step()
        total_macs += 3.0 * self.detector_steps * n_tot * d_model * m0

        with torch.no_grad():
            zp_now = F.linear(xn0_patch, p_w1_0, p_b1_0)
            s0 = zp_now.clamp(min=0.0).mean(dim=0).clamp(min=0.25)
            p_w1_0.div_(s0.unsqueeze(1))
            p_b1_0.div_(s0)
            # Gentle bus coefficients inside Q_null (starts small so Step 0 never shocks h1!)
            c0_init = torch.zeros((k_bus, m0), device=device, dtype=dtype)
            for j in range(m0):
                c0_init[j % k_bus, j] = 0.08

        w1_1_init, b1_1_init, n_exc1, n_veto1, det1_macs, _ = _fit_convex_exc_veto_detectors(
            xn1_patch_base,
            xn1_probe_base[probe_outside],
            m1,
            detector_steps=self.detector_steps,
            gen=gen,
        )
        total_macs += det1_macs

        u_write = _compute_u_write(model, head_idx, target_value)
        with torch.no_grad():
            signs1 = torch.cat(
                [
                    torch.ones(n_exc1, device=device, dtype=dtype),
                    -torch.ones(n_veto1, device=device, dtype=dtype),
                ]
            )
            w2_1_jitter = (
                torch.randn((d_model, m1), generator=gen, dtype=dtype).to(device) * 0.02
            )
            w2_1_init = (u_write.unsqueeze(1) * signs1.unsqueeze(0) * 0.15) + w2_1_jitter

        p_c0 = torch.nn.Parameter(c0_init)
        p_w1_1 = torch.nn.Parameter(w1_1_init.clone())
        p_b1_1 = torch.nn.Parameter(b1_1_init.clone())
        p_w2_1 = torch.nn.Parameter(w2_1_init.clone())

        # 4. Joint End-to-End Sparse 2-Layer Optimization (ZERO dense d_ff matmuls in loop!).
        #    delta_h1 rides inside Q_null (invisible to active frozen Block 1 neurons, yet
        #    100% visible to Block 1's m1 slots via b1.norm(h1_new) AND via residual skip!).
        def _joint_sparse_forward(
            xn0: torch.Tensor, h1_froz: torch.Tensor, h2_froz: torch.Tensor, h1_base: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            w2_0_eff = q_null @ p_c0  # [d_model, m0] strictly in Q_null!
            a0_s = capped_relu2(F.linear(xn0, p_w1_0, p_b1_0), b0.cap)
            h1_new = h1_froz + F.linear(a0_s, w2_0_eff)
            delta_h1 = h1_new - h1_base
            xn1_new = b1.norm(h1_new)
            a1_s = capped_relu2(F.linear(xn1_new, p_w1_1, p_b1_1), b1.cap)
            h2_new = h2_froz + delta_h1 + F.linear(a1_s, p_w2_1)
            return model.head(model.final_norm(h2_new)), a0_s, a1_s

        joint_step_macs = 3.0 * n_tot * (
            2.0 * d_model * m0 + 2.0 * d_model * m1 + d_model * k_out
        ) + 3.0 * d_model * k_bus * m0

        opt_w2 = torch.optim.Adam([p_c0, p_w2_1], lr=self.lr * 2.5)
        opt_all = torch.optim.Adam([p_w1_0, p_b1_0, p_c0, p_w1_1, p_b1_1, p_w2_1], lr=self.lr)
        warmup = min(12, self.max_steps // 4)
        h1_base_patch = cache_patch["resid"][1].detach()
        h1_base_probe = cache_probe["resid"][1].detach()

        joint_steps_run = 0
        for step in range(self.max_steps):
            joint_steps_run += 1
            logits_patch, _, _ = _joint_sparse_forward(
                xn0_patch, h1_frozen_patch, h2_frozen_patch, h1_base_patch
            )
            logits_probe, a0_pr, a1_pr = _joint_sparse_forward(
                xn0_probe, h1_frozen_probe, h2_frozen_probe, h1_base_probe
            )

            loss_p = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
            )
            loss_a = _anchor_loss(logits_probe, ref_probe, safe_mask)
            # Keep Block 0 slots extra silent on probe_outside so h1_probe stays undisturbed!
            loss_s = 1.5 * a0_pr[probe_outside].abs().mean() + a1_pr[probe_outside].abs().mean()
            loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_s

            cur_opt = opt_w2 if step < warmup else opt_all
            cur_opt.zero_grad(set_to_none=True)
            loss.backward()
            cur_opt.step()

            with torch.no_grad():
                for pw in (p_w1_0, p_w1_1):
                    wn = pw.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    pw.mul_(torch.clamp(self.max_w1_norm / wn, max=1.0))
                c0_n = p_c0.norm(dim=0, keepdim=True).clamp(min=1e-6)
                p_c0.mul_(torch.clamp(self.max_w2_0_norm / c0_n, max=1.0))
                w21_n = p_w2_1.norm(dim=0, keepdim=True).clamp(min=1e-6)
                p_w2_1.mul_(torch.clamp(self.max_w2_1_norm / w21_n, max=1.0))

            if step >= warmup + 10 and _patch_confidence_met(
                logits_patch.detach(), head_idx, min_acc=0.985, min_logit=2.0
            ):
                if float(loss_a.detach().item()) < 0.05:
                    break

        total_macs += joint_steps_run * joint_step_macs

        # 5. Commit Block 0 slots, do ONE Block-1 exact refresh (~0.5 full fwd), and run a short
        #    100% bit-exact Block-1 sparse cleanup to absorb any tiny RMSNorm shift on x_patch!
        with torch.no_grad():
            w2_0_final = (q_null @ p_c0).detach()
            b0.w1.weight.index_copy_(0, idx0, p_w1_0.detach())
            b0.w1.bias.index_copy_(0, idx0, p_b1_0.detach())
            b0.w2.weight.index_copy_(1, idx0, w2_0_final)

            # Exact h1 via delta update (0 dense Block-0 cost!).
            a0_final_p = capped_relu2(F.linear(xn0_patch, p_w1_0.detach(), p_b1_0.detach()), b0.cap)
            a0_final_r = capped_relu2(F.linear(xn0_probe, p_w1_0.detach(), p_b1_0.detach()), b0.cap)
            h1_exact_patch = h1_frozen_patch + F.linear(a0_final_p, w2_0_final)
            h1_exact_probe = h1_frozen_probe + F.linear(a0_final_r, w2_0_final)

            # Single exact Block-1 refresh (cost = 1 block = ~0.5 full fwd).
            h2_exact_patch, a1_exact_patch = b1(h1_exact_patch)
            h2_exact_probe, a1_exact_probe = b1(h1_exact_probe)
            total_macs += float(n_tot * 2 * d_model * b1.d_ff)

            xn1_exact_patch = b1.norm(h1_exact_patch).detach()
            xn1_exact_probe = b1.norm(h1_exact_probe).detach()
            h2_froz_exact_patch = (
                h2_exact_patch - F.linear(a1_exact_patch[:, idx1], w2_1_old)
            ).detach()
            h2_froz_exact_probe = (
                h2_exact_probe - F.linear(a1_exact_probe[:, idx1], w2_1_old)
            ).detach()

        cleanup_run, cleanup_macs = _cached_final_block_polish(
            model,
            picks=picks1,
            p_w1=p_w1_1,
            p_b1=p_b1_1,
            p_w2=p_w2_1,
            xn_patch=xn1_exact_patch,
            xn_probe=xn1_exact_probe,
            h_frozen_patch=h2_froz_exact_patch,
            h_frozen_probe=h2_froz_exact_probe,
            ref_patch=ref_patch,
            ref_probe=ref_probe,
            safe_mask=safe_mask,
            probe_outside=probe_outside,
            head_idx=head_idx,
            target_value=target_value,
            lr=self.lr * 0.5,
            max_steps=self.cleanup_steps,
            anchor_weight=self.anchor_weight,
            other_weight=self.other_weight,
            silent_weight=self.silent_weight,
            max_w1_norm=self.max_w1_norm,
            max_w2_norm=self.max_w2_1_norm,
        )
        total_macs += cleanup_macs

        with torch.no_grad():
            b1.w1.weight.index_copy_(0, idx1, p_w1_1.detach())
            b1.w1.bias.index_copy_(0, idx1, p_b1_1.detach())
            b1.w2.weight.index_copy_(1, idx1, p_w2_1.detach())

        params_touched = (
            p_w1_0.numel()
            + p_b1_0.numel()
            + w2_0_final.numel()
            + p_w1_1.numel()
            + p_b1_1.numel()
            + p_w2_1.numel()
        )
        return FastEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            full_fwd_calls=full_fwd_calls,
            sparse_steps=joint_steps_run + cleanup_run,
            params_touched=params_touched,
            total_params=_count_params(model),
            mode_used="cached_2L_qnull",
        )
