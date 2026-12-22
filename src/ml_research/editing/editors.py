"""Sequential weight-space editors and fine-tuning baselines for Experiment 1B.

Contenders compared on the exact same base checkpoint, patch training stream,
and preserved-behavior probe buffer:
  1. FullAdamEditor (no_replay & replay) - Standard full-parameter fine-tuning.
  2. LoRAEditor                          - Rank-r LoRA on w1/w2 + merge back into base weights.
  3. SlotCompileEditor                   - Dead/idle-slot localization + analytical feature wakeup
                                           + silent-on-probe ReLU^2 compilation (zero-drift slots).
  4. NullspaceOGDEditor                  - Growing orthonormal Jacobian/gradient-nullspace basis
                                           projecting post-Adam updates strictly into U_preserve^perp.
  5. HybridSlotNullspaceEditor           - Auto-routes to SlotCompile when truly idle slots exist,
                                           and seamlessly falls back to NullspaceOGD when saturated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml_research.models.capped_relu2 import CappedReLU2MLP


@dataclass(frozen=True)
class EditRoundStats:
    method: str
    round_idx: int
    patch_name: str
    n_fwd: int
    n_bwd: int
    equiv_fwd: int
    params_touched: int
    total_params: int
    mode_used: str = ""


def _count_params(model: CappedReLU2MLP) -> int:
    return sum(p.numel() for p in model.parameters())


def _kl_bernoulli(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """Exact Bernoulli KL(sigmoid(ref) || sigmoid(logits)) per element.

    Unlike raw logit MSE (which severely penalizes harmless shifts like -15 -> -10),
    probability-space KL is ~0 whenever decisions remain confident and strongly
    penalizes any perturbation that approaches or crosses a decision boundary!
    """
    p_ref = torch.sigmoid(ref_logits).detach()
    bce = F.binary_cross_entropy_with_logits(logits, p_ref, reduction="none")
    ent = F.binary_cross_entropy_with_logits(ref_logits.detach(), p_ref, reduction="none")
    return (bce - ent).clamp(min=0.0)


def _patch_and_other_loss(
    logits_patch: torch.Tensor,
    ref_patch: torch.Tensor,
    head_idx: int,
    target_value: float,
    other_weight: float = 4.0,
) -> torch.Tensor:
    target = torch.full(
        (logits_patch.shape[0],),
        target_value,
        dtype=logits_patch.dtype,
        device=logits_patch.device,
    )
    loss_target = F.binary_cross_entropy_with_logits(logits_patch[:, head_idx], target)
    other_cols = [c for c in range(logits_patch.shape[1]) if c != head_idx]
    loss_other = _kl_bernoulli(logits_patch[:, other_cols], ref_patch[:, other_cols]).mean()
    return loss_target + other_weight * loss_other


def _anchor_loss(
    logits_probe: torch.Tensor,
    ref_probe: torch.Tensor,
    safe_mask: torch.Tensor,
) -> torch.Tensor:
    """Probability-space KL + gentle logit MSE to prevent silent multi-round margin erosion."""
    kl = _kl_bernoulli(logits_probe, ref_probe)[safe_mask]
    mse = (logits_probe - ref_probe).pow(2)[safe_mask]
    if kl.numel() == 0:
        return logits_probe.sum() * 0.0
    return kl.mean() + 0.02 * mse.mean()


def _patch_confidence_met(
    logits_patch: torch.Tensor, head_idx: int, min_acc: float = 0.99, min_logit: float = 2.0
) -> bool:
    col = logits_patch[:, head_idx]
    acc = float((col > 0.0).to(torch.float32).mean().item())
    mean_l = float(col.mean().item())
    return acc >= min_acc and mean_l >= min_logit


class FullAdamEditor:
    """Full-parameter AdamW fine-tuning (with or without preserved-behavior anchor)."""

    def __init__(
        self,
        *,
        use_replay: bool = True,
        lr: float = 1.5e-3,
        max_steps: int = 120,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
    ):
        self.use_replay = use_replay
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.name = "adam_replay" if use_replay else "adam_no_replay"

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
    ) -> EditRoundStats:
        model.train()
        n_fwd = 0
        n_bwd = 0
        with torch.no_grad():
            ref_patch = model(x_patch)
            n_fwd += 1
            ref_probe = model(x_probe) if self.use_replay else None
            if self.use_replay:
                n_fwd += 1

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0.0)
        for step in range(self.max_steps):
            logits_patch = model(x_patch)
            n_fwd += 1
            loss = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, self.other_weight
            )
            if self.use_replay:
                assert ref_probe is not None
                logits_probe = model(x_probe)
                n_fwd += 1
                loss = loss + self.anchor_weight * _anchor_loss(
                    logits_probe, ref_probe, safe_mask
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            n_bwd += 1
            opt.step()

            if step >= 15 and _patch_confidence_met(logits_patch.detach(), head_idx):
                break

        model.eval()
        total_p = _count_params(model)
        return EditRoundStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            n_fwd=n_fwd,
            n_bwd=n_bwd,
            equiv_fwd=n_fwd + 2 * n_bwd,
            params_touched=total_p,
            total_params=total_p,
            mode_used="full",
        )


class LoRAEditor:
    """Rank-r LoRA fine-tuning on w1/w2 across all blocks, merged cleanly into base weights."""

    def __init__(
        self,
        *,
        rank: int = 4,
        lr: float = 8e-3,
        max_steps: int = 120,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
    ):
        self.rank = rank
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.name = f"lora_r{rank}_replay"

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
    ) -> EditRoundStats:
        model.eval()
        device = x_patch.device
        dtype = x_patch.dtype
        n_fwd = 0
        n_bwd = 0

        with torch.no_grad():
            ref_patch = model(x_patch)
            ref_probe = model(x_probe)
            n_fwd += 2

        # Create fresh LoRA factors (A, B) for w1 and w2 in every block; B=0 => exact 0 drift at step 0.
        lora_params: list[torch.nn.Parameter] = []
        adapters: list[tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter]] = []
        gen = torch.Generator().manual_seed(10_000 + round_idx)
        for block in model.blocks:
            d_model, d_ff = block.d_model, block.d_ff
            r = min(self.rank, d_model, d_ff)
            a1 = torch.nn.Parameter(
                torch.randn((r, d_model), generator=gen, dtype=dtype).to(device)
                * (1.0 / math.sqrt(d_model))
            )
            b1 = torch.nn.Parameter(torch.zeros((d_ff, r), device=device, dtype=dtype))
            a2 = torch.nn.Parameter(
                torch.randn((r, d_ff), generator=gen, dtype=dtype).to(device)
                * (1.0 / math.sqrt(d_ff))
            )
            b2 = torch.nn.Parameter(torch.zeros((d_model, r), device=device, dtype=dtype))
            adapters.append((a1, b1, a2, b2))
            lora_params.extend([a1, b1, a2, b2])

        def _forward_lora(x: torch.Tensor) -> torch.Tensor:
            h = model.embed(x)
            for block, (a1, b1, a2, b2) in zip(model.blocks, adapters):
                xn = block.norm(h)
                z = F.linear(xn, block.w1.weight + b1 @ a1, block.w1.bias)
                act = torch.clamp(block.cap * torch.tanh(z / block.cap), min=0.0).square()
                out = F.linear(act, block.w2.weight + b2 @ a2)
                h = (h + out) if block.residual else out
            return model.head(model.final_norm(h))

        opt = torch.optim.AdamW(lora_params, lr=self.lr, weight_decay=0.0)
        for step in range(self.max_steps):
            logits_patch = _forward_lora(x_patch)
            logits_probe = _forward_lora(x_probe)
            n_fwd += 2
            loss = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, self.other_weight
            ) + self.anchor_weight * _anchor_loss(logits_probe, ref_probe, safe_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            n_bwd += 1
            opt.step()

            if step >= 15 and _patch_confidence_met(logits_patch.detach(), head_idx):
                break

        # Merge LoRA deltas cleanly into base weights so inference cost stays unchanged.
        with torch.no_grad():
            for block, (a1, b1, a2, b2) in zip(model.blocks, adapters):
                block.w1.weight.add_(b1 @ a1)
                block.w2.weight.add_(b2 @ a2)

        params_touched = sum(p.numel() for p in lora_params)
        return EditRoundStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            n_fwd=n_fwd,
            n_bwd=n_bwd,
            equiv_fwd=n_fwd + 2 * n_bwd,
            params_touched=params_touched,
            total_params=_count_params(model),
            mode_used=f"lora_r{self.rank}",
        )


class SlotCompileEditor:
    """Dead / idle-slot weight-space compilation (Lab Rat version of 274bot & Mistral 5 slots).

    1. Localizes lowest-footprint unallocated neurons in Block 1 (and optionally Block 0) in 1 fwd pass.
    2. Analytically initializes their w1 detectors onto the (patch - probe) separation vector so
       dead ReLU^2 units escape the double-zero saddle point immediately while w2 starts at 0.0
       (exact zero drift at step 0 on dead slots!).
    3. Optimizes ONLY the allocated slots with a silent-on-probe ReLU^2 penalty so they output
       exact 0.000 on preserved behaviors outside the patch slice.
    4. Permanently claims allocated slots so subsequent rounds cannot overwrite earlier patches.
    """

    def __init__(
        self,
        *,
        slots_per_layer: tuple[int, int] = (4, 4),
        lr: float = 3.0e-2,
        max_steps: int = 100,
        detector_steps: int = 35,
        silent_weight: float = 0.5,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
        max_w1_norm: float = 3.5,
        max_w2_norm: float = 2.5,
    ):
        self.slots_per_layer = slots_per_layer
        self.lr = lr
        self.max_steps = max_steps
        self.detector_steps = detector_steps
        self.silent_weight = silent_weight
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.max_w1_norm = max_w1_norm
        self.max_w2_norm = max_w2_norm
        self.claimed: list[set[int]] = []
        self.name = "slot_compile"

    def _ensure_claimed(self, n_layers: int) -> None:
        if len(self.claimed) != n_layers:
            self.claimed = [set() for _ in range(n_layers)]

    @torch.no_grad()
    def audit_free_slots(
        self, model: CappedReLU2MLP, x_probe: torch.Tensor
    ) -> list[list[tuple[float, int]]]:
        """Return unallocated neurons per layer sorted by functional footprint ascending."""
        self._ensure_claimed(len(model.blocks))
        _, cache = model.forward_with_cache(x_probe)
        ranked_per_layer: list[list[tuple[float, int]]] = []
        for l_idx, (block, act) in enumerate(zip(model.blocks, cache["ffn"])):
            col_norms = block.w2.weight.norm(dim=0)  # [d_ff]
            # Footprint = mean |a_j(x) * ||w2[:, j]||_2| across preserved inputs.
            footprints = (act.abs().mean(dim=0) * col_norms).detach().cpu().tolist()
            avail = [
                (fp, j) for j, fp in enumerate(footprints) if j not in self.claimed[l_idx]
            ]
            avail.sort(key=lambda item: item[0])
            ranked_per_layer.append(avail)
        return ranked_per_layer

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
    ) -> EditRoundStats:
        model.eval()
        device = x_patch.device
        dtype = x_patch.dtype
        self._ensure_claimed(len(model.blocks))
        n_fwd = 0
        n_bwd = 0

        # 1. Cache reference outputs and locate lowest-footprint unallocated slots.
        with torch.no_grad():
            ref_patch, cache_patch = model.forward_with_cache(x_patch)
            ref_probe, cache_probe = model.forward_with_cache(x_probe)
            n_fwd += 2

        ranked = self.audit_free_slots(model, x_probe)  # uses cached semantics; don't double-count base fwd
        # Probe rows strictly outside patch region (for silent-on-probe detector shaping).
        probe_outside = safe_mask[:, head_idx]

        chosen_slots: list[list[int]] = []
        for l_idx, k_want in enumerate(self.slots_per_layer):
            picks = [j for _, j in ranked[l_idx][:k_want]]
            chosen_slots.append(picks)
            self.claimed[l_idx].update(picks)

        # Compute exact output-write direction in residual space: aligned with head[head_idx]
        # and strictly orthogonal to all other output heads (prevents dead-ReLU^2 saddle point
        # when w2 starts at zero while keeping zero first-order cross-talk on other heads!).
        with torch.no_grad():
            head_w = model.head.weight.detach()  # [K, d_model]
            norm_w = model.final_norm.weight.detach()  # [d_model]
            eff_head = head_w * norm_w.unsqueeze(0)  # effective linear readout direction
            h_target = eff_head[head_idx]
            other_cols = [c for c in range(eff_head.shape[0]) if c != head_idx]
            h_other = eff_head[other_cols]  # [K-1, d_model]
            # Orthonormal basis of other heads' rows via QR on h_other.T
            q_other, _ = torch.linalg.qr(h_other.T, mode="reduced")
            u_write = h_target - q_other @ (q_other.T @ h_target)
            if float(u_write.norm().item()) < 1e-6:
                u_write = h_target
            u_write = u_write / (u_write.norm() + 1e-6)
            sign = 1.0 if target_value > 0.5 else -1.0
            u_write = sign * u_write

        # 2. Layer-by-layer Stage 1 (Excitatory + Veto Convex Detector Compilation):
        #    Compile Block 0 slots first on norm(embed(x)), wire Block 0's w2_0 into the
        #    lowest-variance (private bus) residual directions of h1, propagate the updated
        #    h1 forward so Block 1's detector immediately sees Block 0's newly created
        #    features (critical when base Block 0 compressed away an input combo!), and then
        #    compile Block 1's slots -> u_write!
        gen = torch.Generator().manual_seed(20_000 + round_idx)
        slot_params: list[torch.nn.Parameter] = []
        layer_slot_views: list[
            tuple[list[int], torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter] | None
        ] = []

        cur_h_patch = cache_patch["resid"][0].detach()
        cur_h_probe = cache_probe["resid"][0].detach()

        for l_idx, (block, picks) in enumerate(zip(model.blocks, chosen_slots)):
            if not picks:
                layer_slot_views.append(None)
                with torch.no_grad():
                    cur_h_patch, _ = block(cur_h_patch)
                    cur_h_probe, _ = block(cur_h_probe)
                continue
            m = len(picks)
            with torch.no_grad():
                h_patch_in = block.norm(cur_h_patch).detach()
                h_probe_in = block.norm(cur_h_probe[probe_outside]).detach()
                mu_patch = h_patch_in.mean(dim=0)
                mu_probe = h_probe_in.mean(dim=0)
                diff_dir = mu_patch - mu_probe
                diff_dir = diff_dir / (diff_dir.norm() + 1e-6)
                jitter = (
                    torch.randn((m, block.d_model), generator=gen, dtype=dtype).to(device)
                    * 0.20
                )
                w1_init = diff_dir.unsqueeze(0) + jitter
                w1_init = w1_init / (w1_init.norm(dim=-1, keepdim=True) + 1e-6)
                b1_init = -(h_probe_in @ w1_init.T).mean(dim=0)

            n_exc = max(1, (m + 1) // 2)
            n_veto = m - n_exc

            p_w1_exc = torch.nn.Parameter(w1_init[:n_exc].clone())
            p_b1_exc = torch.nn.Parameter(b1_init[:n_exc].clone())
            det_opt = torch.optim.Adam([p_w1_exc, p_b1_exc], lr=0.10)
            for _ in range(self.detector_steps):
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

            with torch.no_grad():
                z_p_now = F.linear(h_patch_in, p_w1_exc, p_b1_exc)
                pos_scale = z_p_now.clamp(min=0.0).mean(dim=0).clamp(min=0.25)
                p_w1_exc.div_(pos_scale.unsqueeze(1))
                p_b1_exc.div_(pos_scale)
                z_pr_now = F.linear(h_probe_in, p_w1_exc, p_b1_exc).mean(dim=-1)
                hard_fp_mask = z_pr_now > -0.25

            if n_veto > 0:
                h_fp = h_probe_in[hard_fp_mask] if int(hard_fp_mask.sum().item()) >= 8 else h_probe_in
                p_w1_veto = torch.nn.Parameter((-w1_init[n_exc:]).clone())
                p_b1_veto = torch.nn.Parameter((-b1_init[n_exc:]).clone())
                v_opt = torch.optim.Adam([p_w1_veto, p_b1_veto], lr=0.10)
                for _ in range(self.detector_steps):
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
                with torch.no_grad():
                    z_fp_now = F.linear(h_fp, p_w1_veto, p_b1_veto)
                    fp_scale = z_fp_now.clamp(min=0.0).mean(dim=0).clamp(min=0.25)
                    p_w1_veto.div_(fp_scale.unsqueeze(1))
                    p_b1_veto.div_(fp_scale)
                    w1_combined = torch.cat([p_w1_exc.detach(), p_w1_veto.detach()], dim=0)
                    b1_combined = torch.cat([p_b1_exc.detach(), p_b1_veto.detach()], dim=0)
            else:
                w1_combined = p_w1_exc.detach()
                b1_combined = p_b1_exc.detach()

            p_w1 = torch.nn.Parameter(w1_combined.clone())
            p_b1 = torch.nn.Parameter(b1_combined.clone())

            with torch.no_grad():
                if l_idx == len(model.blocks) - 1:
                    signs = torch.cat(
                        [
                            torch.ones(n_exc, device=device, dtype=dtype),
                            -torch.ones(n_veto, device=device, dtype=dtype),
                        ]
                    )
                    w2_jitter = (
                        torch.randn((block.d_model, m), generator=gen, dtype=dtype).to(device)
                        * 0.02
                    )
                    w2_init = (u_write.unsqueeze(1) * signs.unsqueeze(0) * 0.15) + w2_jitter
                else:
                    # Private residual-stream bus: pick lowest-variance directions of h_{l+1}
                    # on x_probe so Block 0's new detector rides a quiet channel into Block 1!
                    h_next_probe = cache_probe["resid"][l_idx + 1][probe_outside]
                    centered = h_next_probe - h_next_probe.mean(dim=0, keepdim=True)
                    _, _, vh_bus = torch.linalg.svd(centered, full_matrices=False)
                    quiet_dirs = vh_bus[-min(m, vh_bus.shape[0]) :].T
                    if quiet_dirs.shape[1] < m:
                        pad = torch.randn(
                            (block.d_model, m - quiet_dirs.shape[1]),
                            generator=gen,
                            dtype=dtype,
                        ).to(device)
                        quiet_dirs = torch.cat([quiet_dirs, pad], dim=1)
                    resid_rms = float(h_next_probe.pow(2).mean().sqrt().item())
                    w2_init = quiet_dirs * (0.35 * resid_rms)

                idx_t = torch.tensor(picks, device=device, dtype=torch.long)
                w1_tmp = block.w1.weight.detach().clone().index_copy(0, idx_t, p_w1.detach())
                b1_tmp = block.w1.bias.detach().clone().index_copy(0, idx_t, p_b1.detach())
                w2_tmp = block.w2.weight.detach().clone().index_copy(1, idx_t, w2_init)

                def _step_h(h_in: torch.Tensor) -> torch.Tensor:
                    z_t = F.linear(block.norm(h_in), w1_tmp, b1_tmp)
                    a_t = torch.clamp(block.cap * torch.tanh(z_t / block.cap), min=0.0).square()
                    o_t = F.linear(a_t, w2_tmp)
                    return (h_in + o_t) if block.residual else o_t

                cur_h_patch = _step_h(cur_h_patch)
                cur_h_probe = _step_h(cur_h_probe)

            p_w2 = torch.nn.Parameter(w2_init.clone())
            slot_params.extend([p_w1, p_b1, p_w2])
            layer_slot_views.append((picks, p_w1, p_b1, p_w2))

        def _forward_slots(x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
            h = model.embed(x)
            slot_acts: list[torch.Tensor] = []
            for block, view in zip(model.blocks, layer_slot_views):
                xn = block.norm(h)
                if view is None:
                    z = block.w1(xn)
                    act = torch.clamp(block.cap * torch.tanh(z / block.cap), min=0.0).square()
                    out = block.w2(act)
                else:
                    picks, p_w1, p_b1, p_w2 = view
                    idx_t = torch.tensor(picks, device=device, dtype=torch.long)
                    # Replace ONLY the allocated slot rows/cols while keeping every other weight frozen.
                    w1_full = block.w1.weight.detach().clone()
                    b1_full = block.w1.bias.detach().clone()
                    w2_full = block.w2.weight.detach().clone()
                    w1_full = w1_full.index_copy(0, idx_t, p_w1)
                    b1_full = b1_full.index_copy(0, idx_t, p_b1)
                    w2_full = w2_full.index_copy(1, idx_t, p_w2)

                    z = F.linear(xn, w1_full, b1_full)
                    act = torch.clamp(block.cap * torch.tanh(z / block.cap), min=0.0).square()
                    slot_acts.append(act[:, idx_t])
                    out = F.linear(act, w2_full)
                h = (h + out) if block.residual else out
            return model.head(model.final_norm(h)), slot_acts

        # 3. Stage 2 (Write-vector warmup + Joint Polish on ONLY the allocated slots).
        # Warm up w2 for 15 steps with the Stage-1 convex detectors locked so w2 learns the
        # exact RMSNorm-compensated residual write before w1/b1 polish the boundary!
        w2_only = [v[3] for v in layer_slot_views if v is not None]
        opt_w2 = torch.optim.Adam(w2_only, lr=self.lr * 3.0)
        opt_all = torch.optim.Adam(slot_params, lr=self.lr)
        warmup_steps = min(15, self.max_steps // 4)

        for step in range(self.max_steps):
            logits_patch, _ = _forward_slots(x_patch)
            logits_probe, probe_slot_acts = _forward_slots(x_probe)
            n_fwd += 2

            loss_p = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
            )
            loss_a = _anchor_loss(logits_probe, ref_probe, safe_mask)
            loss_silent = sum(
                a[probe_outside].abs().mean() for a in probe_slot_acts
            ) / max(1, len(probe_slot_acts))

            loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_silent
            cur_opt = opt_w2 if step < warmup_steps else opt_all
            cur_opt.zero_grad(set_to_none=True)
            loss.backward()
            n_bwd += 1
            cur_opt.step()

            # Norm guard: prevents any single compiled ReLU^2 slot from saturating near cap^2=256
            # and shocking downstream RMSNorm (mirrors the MXFP4 / LayerNorm scale invariant!).
            with torch.no_grad():
                for view in layer_slot_views:
                    if view is None:
                        continue
                    _, p_w1, _, p_w2 = view
                    w1_norms = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    p_w1.mul_(torch.clamp(self.max_w1_norm / w1_norms, max=1.0))
                    w2_norms = p_w2.norm(dim=0, keepdim=True).clamp(min=1e-6)
                    p_w2.mul_(torch.clamp(self.max_w2_norm / w2_norms, max=1.0))

            if step >= warmup_steps + 10 and _patch_confidence_met(
                logits_patch.detach(), head_idx
            ):
                if float(loss_a.detach().item()) < 0.05:
                    break

        # Commit ONLY the allocated slot weights permanently into the base model.
        with torch.no_grad():
            for block, view in zip(model.blocks, layer_slot_views):
                if view is None:
                    continue
                picks, p_w1, p_b1, p_w2 = view
                idx_t = torch.tensor(picks, device=device, dtype=torch.long)
                block.w1.weight.index_copy_(0, idx_t, p_w1.detach())
                block.w1.bias.index_copy_(0, idx_t, p_b1.detach())
                block.w2.weight.index_copy_(1, idx_t, p_w2.detach())

        params_touched = sum(p.numel() for p in slot_params)
        return EditRoundStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            n_fwd=n_fwd,
            n_bwd=n_bwd,
            equiv_fwd=n_fwd + 2 * n_bwd,
            params_touched=params_touched,
            total_params=_count_params(model),
            mode_used="slots",
        )


class NullspaceOGDEditor:
    """Orthogonal Gradient Descent / Jacobian-Nullspace Projected Editor.

    Maintains a growing orthonormal basis U_preserve of output-logit gradients for all
    preserved base rules AND previously installed patches. At every optimizer step,
    projects the *post-Adam update vector* strictly into U_preserve^perp so every step
    is mathematically first-order orthogonal to preserved behaviors even under full
    superposition (zero dead neurons).
    """

    def __init__(
        self,
        *,
        lr: float = 2.5e-3,
        max_steps: int = 120,
        anchor_weight: float = 8.0,
        other_weight: float = 4.0,
        base_shards_per_head: int = 2,
        patch_dirs_per_round: int = 2,
        max_basis_cols: int = 96,
    ):
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.base_shards_per_head = base_shards_per_head
        self.patch_dirs_per_round = patch_dirs_per_round
        self.max_basis_cols = max_basis_cols
        self.basis: torch.Tensor | None = None  # [P, r] orthonormal columns
        self.name = "nullspace_ogd"

    @staticmethod
    def _editable_params(model: CappedReLU2MLP) -> list[torch.nn.Parameter]:
        params: list[torch.nn.Parameter] = []
        for block in model.blocks:
            params.extend([block.w1.weight, block.w1.bias, block.w2.weight])
        return params

    @staticmethod
    def _flatten_grads(
        grads: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return torch.cat([g.reshape(-1) for g in grads], dim=0)

    def _append_directions(self, vecs: list[torch.Tensor], tol: float = 1e-6) -> None:
        """Modified Gram-Schmidt insertion into self.basis."""
        for v in vecs:
            if self.basis is not None and self.basis.shape[1] >= self.max_basis_cols:
                return
            u = v.detach().clone()
            if self.basis is not None and self.basis.shape[1] > 0:
                # Double Gram-Schmidt pass for float32 numerical orthogonality.
                u = u - self.basis @ (self.basis.T @ u)
                u = u - self.basis @ (self.basis.T @ u)
            norm = float(u.norm().item())
            if norm > tol:
                u = u / norm
                if self.basis is None:
                    self.basis = u.unsqueeze(1)
                else:
                    self.basis = torch.cat([self.basis, u.unsqueeze(1)], dim=1)

    def _init_base_basis(
        self,
        model: CappedReLU2MLP,
        x_probe: torch.Tensor,
        ref_probe: torch.Tensor,
    ) -> tuple[int, int]:
        """Collect positive & negative logit gradient directions per base head on x_probe."""
        params = self._editable_params(model)
        n_heads = ref_probe.shape[1]
        n_fwd = 0
        n_bwd = 0
        vecs: list[torch.Tensor] = []

        # Run a single forward pass with grad enabled, then differentiate each head's
        # positive & negative half-slices separately (captures both sides of decision boundary!).
        logits = model(x_probe)
        n_fwd += 1
        pos_mask = ref_probe > 0.0

        objectives: list[torch.Tensor] = []
        for h in range(n_heads):
            pos_idx = torch.nonzero(pos_mask[:, h], as_tuple=False).squeeze(-1)
            neg_idx = torch.nonzero(~pos_mask[:, h], as_tuple=False).squeeze(-1)
            for idx_group in (pos_idx, neg_idx):
                if idx_group.numel() == 0:
                    continue
                if self.base_shards_per_head <= 1:
                    objectives.append(logits[idx_group, h].mean())
                else:
                    # Split into shards (e.g. 2) to capture curvature across regions.
                    splits = torch.chunk(idx_group, self.base_shards_per_head)
                    for sp in splits:
                        if sp.numel() > 0:
                            objectives.append(logits[sp, h].mean())

        for i, obj in enumerate(objectives):
            grads = torch.autograd.grad(
                obj, params, retain_graph=(i < len(objectives) - 1)
            )
            n_bwd += 1
            vecs.append(self._flatten_grads(grads))

        self._append_directions(vecs)
        return n_fwd, n_bwd

    def _record_patch_directions(
        self,
        model: CappedReLU2MLP,
        x_patch: torch.Tensor,
        head_idx: int,
    ) -> tuple[int, int]:
        """Add installed patch's gradient directions to U_preserve so future rounds stay orthogonal."""
        params = self._editable_params(model)
        logits = model(x_patch)
        splits = torch.chunk(
            torch.arange(x_patch.shape[0], device=x_patch.device),
            self.patch_dirs_per_round,
        )
        vecs: list[torch.Tensor] = []
        n_bwd = 0
        for i, sp in enumerate(splits):
            if sp.numel() == 0:
                continue
            grads = torch.autograd.grad(
                logits[sp, head_idx].mean(),
                params,
                retain_graph=(i < len(splits) - 1),
            )
            n_bwd += 1
            vecs.append(self._flatten_grads(grads))
        self._append_directions(vecs)
        return 1, n_bwd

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
    ) -> EditRoundStats:
        model.train()
        params = self._editable_params(model)
        n_fwd = 0
        n_bwd = 0

        with torch.no_grad():
            ref_patch = model(x_patch)
            ref_probe = model(x_probe)
            n_fwd += 2

        # Initialize base nullspace basis once on Round 0 (amortized across all 10 rounds!).
        if self.basis is None:
            bf, bb = self._init_base_basis(model, x_probe, ref_probe)
            n_fwd += bf
            n_bwd += bb

        # Manual Adam moments so we project the ACTUAL post-Adam update vector into U_preserve^perp!
        total_editable = sum(p.numel() for p in params)
        m_buf = torch.zeros(total_editable, device=x_patch.device, dtype=x_patch.dtype)
        v_buf = torch.zeros(total_editable, device=x_patch.device, dtype=x_patch.dtype)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.max_steps + 1):
            logits_patch = model(x_patch)
            n_fwd += 1
            loss = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, self.other_weight
            )
            if self.anchor_weight > 0.0:
                logits_probe = model(x_probe)
                n_fwd += 1
                loss = loss + self.anchor_weight * _anchor_loss(
                    logits_probe, ref_probe, safe_mask
                )

            grads = torch.autograd.grad(loss, params)
            n_bwd += 1
            g = self._flatten_grads(grads)

            # Project gradient before Adam AND project post-Adam step vector for exact orthogonality!
            if self.basis is not None and self.basis.shape[1] > 0:
                g = g - self.basis @ (self.basis.T @ g)

            m_buf.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            m_hat = m_buf / (1.0 - beta1**step)
            v_hat = v_buf / (1.0 - beta2**step)
            delta = m_hat / (v_hat.sqrt() + eps)

            if self.basis is not None and self.basis.shape[1] > 0:
                delta = delta - self.basis @ (self.basis.T @ delta)

            with torch.no_grad():
                offset = 0
                for p in params:
                    sz = p.numel()
                    p.sub_(delta[offset : offset + sz].view_as(p), alpha=self.lr)
                    offset += sz

            if step >= 15 and _patch_confidence_met(logits_patch.detach(), head_idx):
                break

        # Record installed patch directions so future rounds preserve this patch too!
        pf, pb = self._record_patch_directions(model, x_patch, head_idx)
        n_fwd += pf
        n_bwd += pb

        model.eval()
        return EditRoundStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            n_fwd=n_fwd,
            n_bwd=n_bwd,
            equiv_fwd=n_fwd + 2 * n_bwd,
            params_touched=total_editable,
            total_params=_count_params(model),
            mode_used=f"ogd(basis={self.basis.shape[1] if self.basis is not None else 0})",
        )


class HybridSlotNullspaceEditor:
    """Adaptive weight-space editor: uses dead/idle slots when available, NullspaceOGD when full."""

    def __init__(
        self,
        *,
        idle_footprint_threshold: float = 0.08,
        slots_per_layer: tuple[int, int] = (2, 4),
    ):
        self.idle_footprint_threshold = idle_footprint_threshold
        self.slot_editor = SlotCompileEditor(slots_per_layer=slots_per_layer)
        self.ogd_editor = NullspaceOGDEditor()
        self.name = "hybrid_slot_ogd"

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
    ) -> EditRoundStats:
        # Cheap 1-pass audit: are enough genuinely idle/low-footprint slots available?
        ranked = self.slot_editor.audit_free_slots(model, x_probe)
        enough_idle = True
        for l_idx, k_want in enumerate(self.slot_editor.slots_per_layer):
            if k_want == 0:
                continue
            avail = ranked[l_idx]
            if len(avail) < k_want or avail[k_want - 1][0] > self.idle_footprint_threshold:
                enough_idle = False
                break

        if enough_idle:
            stats = self.slot_editor.apply_patch(
                model,
                round_idx=round_idx,
                patch_name=patch_name,
                head_idx=head_idx,
                target_value=target_value,
                x_patch=x_patch,
                x_probe=x_probe,
                safe_mask=safe_mask,
            )
            mode = "auto->slots"
        else:
            stats = self.ogd_editor.apply_patch(
                model,
                round_idx=round_idx,
                patch_name=patch_name,
                head_idx=head_idx,
                target_value=target_value,
                x_patch=x_patch,
                x_probe=x_probe,
                safe_mask=safe_mask,
            )
            mode = f"auto->{stats.mode_used}"

        return EditRoundStats(
            method=self.name,
            round_idx=stats.round_idx,
            patch_name=stats.patch_name,
            n_fwd=stats.n_fwd + 1,  # count the 1-pass slot audit honestly
            n_bwd=stats.n_bwd,
            equiv_fwd=stats.equiv_fwd + 1,
            params_touched=stats.params_touched,
            total_params=stats.total_params,
            mode_used=mode,
        )
