"""Stage 3: Router-Aware Dead-`w2` MoE Weight-Space Compilers & Dense/LoRA Baselines.

Exploits two MoE structural superpowers simultaneously:
  1. Exact-zero `w2` dead slots (`jesdga95/basalt#3690`) contribute literally `0.000000`
     to the residual stream before editing and carry zero task function.
  2. Sparse Top-K routing isolates every edit strictly to the minimal expert cover `E_cover`
     that routes `x_patch`:
       - Every token in the universe NOT routed to `E_cover` hits ZERO modified weights ->
         BIT-EXACT `|Δlogit| == 0.000000` collateral!
       - Inner-loop anchor optimization only touches the `~(|E_cover|*K/E)` subset of `x_probe`
         actually routed to `E_cover`, so inner optimization FLOPs actually SHRINK as `E` grows!
  3. E8M0-Ceiling-Safe STE MXFP4 compilation clamps each compiled `w2` entry to
     `|w2[r, j]| <= 6.0 * existing_E8M0_scale[r, j // 32]`, guaranteeing that full-model MXFP4
     re-quantization flips ZERO bits in any of the 31 frozen neighbor neurons sharing the block!
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml_research.editing.editors import (
    _anchor_loss,
    _patch_and_other_loss,
    _patch_confidence_met,
)
from ml_research.editing.fast_slot import _fit_convex_exc_veto_detectors
from ml_research.models.capped_relu2 import capped_relu2
from ml_research.models.moe_lab_rat import (
    MoELabRat,
    count_moe_params,
    moe_full_fwd_macs_per_sample,
    mxfp4_block_ceilings,
    mxfp4_block_scales,
    quantize_mxfp4_e2m1,
    quantize_mxfp4_e2m1_with_fixed_scales,
    ste_quantize_mxfp4_e2m1,
    ste_quantize_mxfp4_with_fixed_scales,
)


@dataclass(frozen=True)
class MoEEditStats:
    method: str
    round_idx: int
    patch_name: str
    total_macs: float
    eff_equiv_fwd: float
    wall_s: float
    steps_run: int
    params_touched: int
    total_params: int
    experts_touched: tuple[int, ...]
    dead_slots_used: int
    fallback_slots_used: int
    patch_route_coverage: float


def _compute_moe_u_write(
    model: MoELabRat, head_idx: int, target_value: float
) -> torch.Tensor:
    """Unit residual-space direction aligned with head[head_idx] and orthogonal to other heads."""
    with torch.no_grad():
        head_w = model.head.weight.detach()
        norm_w = model.final_norm.weight.detach()
        eff_head = head_w * norm_w.unsqueeze(0)
        h_target = eff_head[head_idx]
        other_cols = [c for c in range(eff_head.shape[0]) if c != head_idx]
        if other_cols:
            h_other = eff_head[other_cols]
            q_other, _ = torch.linalg.qr(h_other.T, mode="reduced")
            u_write = h_target - q_other @ (q_other.T @ h_target)
        else:
            u_write = h_target
        if float(u_write.norm().item()) < 1e-6:
            u_write = h_target
        u_write = u_write / (u_write.norm() + 1e-6)
        sign = 1.0 if target_value > 0.5 else -1.0
        return sign * u_write


class MoEAdamReplayEditor:
    """Full AdamW + replay anchor finetuning across all MoE expert weights (router frozen)."""

    def __init__(
        self,
        *,
        lr: float = 3e-3,
        max_steps: int = 80,
        anchor_weight: float = 8.0,
        other_weight: float = 4.0,
        freeze_router: bool = True,
        active_heads: list[int] | None = None,
    ):
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.freeze_router = freeze_router
        self.active_heads = active_heads
        self.name = "moe_adam_replay"

    def apply_patch(
        self,
        model: MoELabRat,
        *,
        round_idx: int,
        patch_name: str,
        head_idx: int,
        target_value: float,
        x_patch: torch.Tensor,
        x_probe: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> MoEEditStats:
        t0 = time.perf_counter()
        model.eval()
        n_tot = x_patch.shape[0] + x_probe.shape[0]
        unit_batch_macs = n_tot * moe_full_fwd_macs_per_sample(model)

        with torch.no_grad():
            ref_patch = model(x_patch)
            ref_probe = model(x_probe)
        total_macs = unit_batch_macs

        params = []
        for name, p in model.named_parameters():
            if self.freeze_router and "router" in name:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                params.append(p)

        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            logits_patch = model(x_patch)
            logits_probe = model(x_probe)
            if self.active_heads is not None:
                # Restrict patch other-head KL strictly to active_heads (e.g. Reasoning Core heads)
                ah = self.active_heads
                local_h = ah.index(head_idx)
                loss_p = _patch_and_other_loss(
                    logits_patch[:, ah], ref_patch[:, ah], local_h, target_value, other_weight=self.other_weight
                )
            else:
                loss_p = _patch_and_other_loss(
                    logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
                )
            loss_a = _anchor_loss(logits_probe, ref_probe, safe_mask)
            loss = loss_p + self.anchor_weight * loss_a

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

            if step >= 15:
                sign = 1.0 if target_value > 0.5 else -1.0
                col = sign * logits_patch.detach()[:, head_idx]
                if float((col > 0.0).to(torch.float32).mean().item()) >= 0.985 and float(col.mean().item()) >= 2.0:
                    if float(loss_a.detach().item()) < 0.05:
                        break

        for p in model.parameters():
            p.requires_grad_(True)

        # Full forward (1x) + full backward (2x) per step
        total_macs += steps_run * 3.0 * unit_batch_macs
        params_touched = sum(p.numel() for p in params)
        wall_s = time.perf_counter() - t0
        return MoEEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            wall_s=wall_s,
            steps_run=steps_run,
            params_touched=params_touched,
            total_params=count_moe_params(model),
            experts_touched=tuple(range(model.n_experts)),
            dead_slots_used=0,
            fallback_slots_used=0,
            patch_route_coverage=1.0,
        )


class MoELoRAEditor:
    """Rank-r LoRA across all experts' w1 & w2 in both MoE blocks + replay anchor, then merged."""

    def __init__(
        self,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        lr: float = 8e-3,
        max_steps: int = 80,
        anchor_weight: float = 8.0,
        other_weight: float = 4.0,
        active_heads: list[int] | None = None,
    ):
        self.rank = rank
        self.alpha = alpha
        self.lr = lr
        self.max_steps = max_steps
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.active_heads = active_heads
        self.name = f"moe_lora_r{rank}"

    def apply_patch(
        self,
        model: MoELabRat,
        *,
        round_idx: int,
        patch_name: str,
        head_idx: int,
        target_value: float,
        x_patch: torch.Tensor,
        x_probe: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> MoEEditStats:
        t0 = time.perf_counter()
        model.eval()
        device = x_patch.device
        dtype = x_patch.dtype
        n_tot = x_patch.shape[0] + x_probe.shape[0]
        unit_batch_macs = n_tot * moe_full_fwd_macs_per_sample(model)
        scale = self.alpha / self.rank

        with torch.no_grad():
            ref_patch = model(x_patch)
            ref_probe = model(x_probe)
        total_macs = unit_batch_macs

        # Freeze base weights; attach low-rank LoRA adapters per block & expert
        for p in model.parameters():
            p.requires_grad_(False)

        gen = torch.Generator(device="cpu").manual_seed(55_000 + round_idx)
        lora_params: list[torch.nn.Parameter] = []
        # Each block gets: w1_A [E, r, d_m], w1_B [E, d_ff, r], w2_A [E, r, d_ff], w2_B [E, d_m, r]
        adapters = []
        for blk in model.blocks:
            e_cnt, d_ff, d_m = blk.n_experts, blk.d_ff_expert, blk.d_model
            w1_a = torch.nn.Parameter(
                (torch.randn((e_cnt, self.rank, d_m), generator=gen, dtype=dtype) * 0.05).to(device)
            )
            w1_b = torch.nn.Parameter(torch.zeros((e_cnt, d_ff, self.rank), device=device, dtype=dtype))
            w2_a = torch.nn.Parameter(
                (torch.randn((e_cnt, self.rank, d_ff), generator=gen, dtype=dtype) * 0.05).to(device)
            )
            w2_b = torch.nn.Parameter(torch.zeros((e_cnt, d_m, self.rank), device=device, dtype=dtype))
            adapters.append((w1_a, w1_b, w2_a, w2_b))
            lora_params.extend([w1_a, w1_b, w2_a, w2_b])

        def _forward_with_lora(x: torch.Tensor) -> torch.Tensor:
            h = model.embed(x)
            for blk, (w1_a, w1_b, w2_a, w2_b) in zip(model.blocks, adapters):
                h_norm = blk.norm(h)
                top_idx, top_gates, _ = blk.route(h_norm)
                n = h.shape[0]
                k = blk.top_k
                flat_e = top_idx.reshape(-1)
                flat_g = top_gates.reshape(-1)
                tok_idx = torch.arange(n, device=h.device).unsqueeze(1).expand(n, k).reshape(-1)
                order = torch.argsort(flat_e, stable=True)
                e_sorted = flat_e[order]
                g_sorted = flat_g[order]
                tok_sorted = tok_idx[order]
                h_sorted = h_norm.index_select(0, tok_sorted)
                counts = torch.bincount(e_sorted, minlength=blk.n_experts).tolist()
                out_chunks = []
                offset = 0
                for e, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    h_e = h_sorted[offset : offset + cnt]
                    pre = F.linear(h_e, blk.w1[e], blk.b1[e]) + scale * F.linear(
                        F.linear(h_e, w1_a[e]), w1_b[e]
                    )
                    act = capped_relu2(pre, blk.cap)
                    out_e = F.linear(act, blk.w2[e]) + scale * F.linear(
                        F.linear(act, w2_a[e]), w2_b[e]
                    )
                    out_chunks.append(out_e * g_sorted[offset : offset + cnt].unsqueeze(-1))
                    offset += cnt
                delta = torch.zeros_like(h)
                delta.index_add_(0, tok_sorted, torch.cat(out_chunks, dim=0))
                h = h + delta
            return model.head(model.final_norm(h))

        opt = torch.optim.Adam(lora_params, lr=self.lr)
        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            logits_patch = _forward_with_lora(x_patch)
            logits_probe = _forward_with_lora(x_probe)
            if self.active_heads is not None:
                ah = self.active_heads
                local_h = ah.index(head_idx)
                loss_p = _patch_and_other_loss(
                    logits_patch[:, ah], ref_patch[:, ah], local_h, target_value, other_weight=self.other_weight
                )
            else:
                loss_p = _patch_and_other_loss(
                    logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
                )
            loss_a = _anchor_loss(logits_probe, ref_probe, safe_mask)
            loss = loss_p + self.anchor_weight * loss_a

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 2.0)
            opt.step()

            if step >= 15:
                sign = 1.0 if target_value > 0.5 else -1.0
                col = sign * logits_patch.detach()[:, head_idx]
                if float((col > 0.0).to(torch.float32).mean().item()) >= 0.985 and float(col.mean().item()) >= 2.0:
                    if float(loss_a.detach().item()) < 0.05:
                        break

        # Merge LoRA adapters cleanly back into base weights
        with torch.no_grad():
            for blk, (w1_a, w1_b, w2_a, w2_b) in zip(model.blocks, adapters):
                blk.w1.data.add_(scale * torch.bmm(w1_b, w1_a))
                blk.w2.data.add_(scale * torch.bmm(w2_b, w2_a))
        for p in model.parameters():
            p.requires_grad_(True)

        # Honest MACs: 1x full active fwd + 1x activation-grad bwd + low-rank weight-grad fraction
        lora_wgrad_frac = min(1.0, (2.0 * self.rank) / max(1, model.d_ff_expert) + 0.05)
        total_macs += steps_run * (2.0 + lora_wgrad_frac) * unit_batch_macs
        params_touched = sum(p.numel() for p in lora_params)
        wall_s = time.perf_counter() - t0
        return MoEEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            wall_s=wall_s,
            steps_run=steps_run,
            params_touched=params_touched,
            total_params=count_moe_params(model),
            experts_touched=tuple(range(model.n_experts)),
            dead_slots_used=0,
            fallback_slots_used=0,
            patch_route_coverage=1.0,
        )


class FastMoEDeadW2Editor:
    """Router-Aware Dead-`w2` MoE Weight-Space Compiler with Cached Frozen Residuals & E8M0 Safety.

    Algorithm:
      1. ONE full forward pass on `(x_patch, x_probe)` caches Layer-1 inputs, router gates,
         and exact residual states.
      2. Greedy Router-Aware Minimal Expert Cover selects `E_cover` in Layer 1 covering
         `>= target_coverage` of `x_patch` tokens (preferring experts with unclaimed exact-zero
         `w2` dead slots!). In `single_expert_only=True` ablation mode, restricts `|E_cover| = 1`.
      3. Allocates `slots_per_expert` unclaimed exact-zero `w2` dead columns per `e in E_cover`
         (falling back to lowest-norm unclaimed columns only if dead slots are exhausted).
      4. Filters `x_probe` down to ONLY tokens routed to `E_cover` (since all unrouted tokens
         have mathematically bit-exact `Δlogit ≡ 0.0`!), runs per-expert convex excitatory+veto
         initialization, and jointly optimizes ONLY the reclaimed slots across `E_cover` in a
         bit-exact cached sparse loop.
      5. When `mxfp4_e8m0_safe=True`, clamps every `w2` entry to `6.0 * existing_E8M0_scale`
         and runs final STE MXFP4 rounding onto the exact existing block scales, so full-model
         MXFP4 re-quantization is a 100% bit-exact no-op on ALL frozen weights (even the 31
         live neighbor neurons sharing the same 32-neuron MXFP4 block!).
    """

    def __init__(
        self,
        *,
        slots_per_expert: int = 6,
        max_cover_experts: int = 10,
        target_coverage: float = 0.985,
        min_token_gate: float = 0.20,
        single_expert_only: bool = False,
        mxfp4_e8m0_safe: bool = True,
        block_size: int = 32,
        lr: float = 4.0e-2,
        max_steps: int = 120,
        ste_steps: int = 24,
        detector_steps: int = 40,
        silent_weight: float = 0.35,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
        max_w1_norm: float = 5.0,
        max_w2_norm: float = 2.5,
    ):
        self.slots_per_expert = slots_per_expert
        self.max_cover_experts = 1 if single_expert_only else max_cover_experts
        self.target_coverage = target_coverage
        self.min_token_gate = min_token_gate
        self.single_expert_only = single_expert_only
        self.mxfp4_e8m0_safe = mxfp4_e8m0_safe
        self.block_size = block_size
        self.lr = lr
        self.max_steps = max_steps
        self.ste_steps = ste_steps
        self.detector_steps = detector_steps
        self.silent_weight = silent_weight
        self.anchor_weight = anchor_weight
        self.other_weight = other_weight
        self.max_w1_norm = max_w1_norm
        self.max_w2_norm = max_w2_norm
        self.claimed: dict[int, set[int]] = {}
        if single_expert_only:
            self.name = "moe_dead_w2_single"
        elif mxfp4_e8m0_safe:
            self.name = "fast_moe_dead_w2"
        else:
            self.name = "fast_moe_dead_w2_fp32"

    def _select_expert_cover(
        self,
        gates_patch: torch.Tensor,
        avail_dead_counts: list[int],
    ) -> tuple[list[int], float]:
        """Greedy set cover over experts maximizing patch tokens with covered gate >= min_token_gate."""
        n_patch, n_exp = gates_patch.shape
        cov_mass = torch.zeros(n_patch, device=gates_patch.device, dtype=gates_patch.dtype)
        chosen: list[int] = []
        chosen_set: set[int] = set()

        for _ in range(self.max_cover_experts):
            uncov = cov_mass < self.min_token_gate
            cov_frac = 1.0 - float(uncov.to(torch.float32).mean().item())
            if cov_frac >= self.target_coverage and len(chosen) > 0:
                break

            best_e = -1
            best_score = -1.0
            for e in range(n_exp):
                if e in chosen_set:
                    continue
                # Marginal newly-covered tokens + gate mass gain on uncovered tokens
                ge = gates_patch[:, e]
                newly_cov = ((cov_mass + ge) >= self.min_token_gate) & uncov
                marginal_mass = (ge * uncov.to(ge.dtype)).sum().item()
                score = float(newly_cov.sum().item()) + 0.5 * float(marginal_mass)
                if score <= 1e-6:
                    continue
                # Mild preference (8% bonus) for experts with ample exact-zero dead w2 slots
                if avail_dead_counts[e] >= self.slots_per_expert:
                    score *= 1.08
                elif avail_dead_counts[e] > 0:
                    score *= 1.03
                if score > best_score:
                    best_score = score
                    best_e = e

            if best_e < 0:
                break
            chosen.append(best_e)
            chosen_set.add(best_e)
            cov_mass = cov_mass + gates_patch[:, best_e]

        final_cov = float((cov_mass >= self.min_token_gate).to(torch.float32).mean().item())
        return chosen, final_cov

    def apply_patch(
        self,
        model: MoELabRat,
        *,
        round_idx: int,
        patch_name: str,
        head_idx: int,
        target_value: float,
        x_patch: torch.Tensor,
        x_probe: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> MoEEditStats:
        t0 = time.perf_counter()
        model.eval()
        device = x_patch.device
        dtype = x_patch.dtype
        n_patch = x_patch.shape[0]
        n_probe = x_probe.shape[0]
        unit_batch_macs = (n_patch + n_probe) * moe_full_fwd_macs_per_sample(model)

        # 1. Exactly ONE base forward pass on (x_patch, x_probe) to cache frozen Layer-1 state.
        with torch.no_grad():
            ref_patch, cache_patch = model.forward_with_cache(x_patch)
            ref_probe, cache_probe = model.forward_with_cache(x_probe)
        total_macs = unit_batch_macs

        blk = model.blocks[-1]
        bc_patch = cache_patch["blocks"][-1]
        bc_probe = cache_probe["blocks"][-1]
        gates_patch = bc_patch["gates"].detach()  # [N_patch, E]
        gates_probe = bc_probe["gates"].detach()  # [N_probe, E]
        xn_patch = bc_patch["h_norm"].detach()    # [N_patch, d_model]
        xn_probe = bc_probe["h_norm"].detach()    # [N_probe, d_model]
        h_base_patch = cache_patch["h_final"].detach()
        h_base_probe = cache_probe["h_final"].detach()
        probe_outside = safe_mask[:, head_idx]

        # 2. Inventory exact-zero dead w2 columns per expert in Layer 1 (0 fwd cost!).
        with torch.no_grad():
            avail_dead: list[list[int]] = []
            for e in range(blk.n_experts):
                claimed_e = self.claimed.get(e, set())
                col_amax = blk.w2[e].detach().abs().amax(dim=0)  # [d_ff]
                dead_cols = [
                    int(j)
                    for j in torch.nonzero(col_amax == 0.0, as_tuple=False).squeeze(-1).tolist()
                    if int(j) not in claimed_e
                ]
                avail_dead.append(dead_cols)

            cover_experts, route_cov = self._select_expert_cover(
                gates_patch, [len(d) for d in avail_dead]
            )

            # Precompute existing E8M0 block scales & ceilings for Layer-1 w2 BEFORE editing!
            # Shape: w2_ceilings [E, d_model, d_ff], w2_scales_exp [E, d_model, d_ff]
            w2_ceilings_all = mxfp4_block_ceilings(blk.w2.detach(), block_size=self.block_size)
            w2_scales_blk = mxfp4_block_scales(blk.w2.detach(), block_size=self.block_size)
            w2_scales_all = (
                w2_scales_blk.expand(
                    blk.n_experts,
                    blk.d_model,
                    blk.d_ff_expert // self.block_size,
                    self.block_size,
                )
                .reshape_as(blk.w2)
                .to(dtype)
            )

        # 3. Allocate slots per covering expert (strictly prioritizing exact-zero dead w2 slots!).
        slots_by_e: dict[int, list[int]] = {}
        idx_by_e: dict[int, torch.Tensor] = {}
        dead_used = 0
        fallback_used = 0

        with torch.no_grad():
            # Restrict probe optimization strictly to tokens routed to E_cover!
            cover_t = torch.tensor(cover_experts, device=device, dtype=torch.long)
            routed_probe_mask = (gates_probe.index_select(1, cover_t) > 0.0).any(dim=1)
            routed_probe_idx = torch.nonzero(routed_probe_mask, as_tuple=False).squeeze(-1)
            if routed_probe_idx.numel() == 0:
                routed_probe_idx = torch.arange(min(64, n_probe), device=device)

            xn_pr = xn_probe.index_select(0, routed_probe_idx)
            gates_pr = gates_probe.index_select(0, routed_probe_idx)
            ref_pr = ref_probe.index_select(0, routed_probe_idx)
            safe_pr = safe_mask.index_select(0, routed_probe_idx)
            outside_pr = probe_outside.index_select(0, routed_probe_idx)

            # Build exact h_frozen (removing old slot contribution; literally 0.0 for dead w2 slots!)
            h_frozen_patch = h_base_patch.clone()
            h_frozen_pr = h_base_probe.index_select(0, routed_probe_idx).clone()

            for e in cover_experts:
                claimed_e = self.claimed.setdefault(e, set())
                picks = avail_dead[e][: self.slots_per_expert]
                dead_used += len(picks)
                rem = self.slots_per_expert - len(picks)
                if rem > 0:
                    # Fallback only if an expert exhausted its exact-zero dead w2 slots:
                    # rank unclaimed remaining slots by lowest w2 column norm.
                    col_norms = blk.w2[e].detach().norm(dim=0).cpu().tolist()
                    others = sorted(
                        (
                            (col_norms[j], j)
                            for j in range(blk.d_ff_expert)
                            if j not in claimed_e and j not in picks
                        ),
                        key=lambda item: item[0],
                    )
                    fb = [j for _, j in others[:rem]]
                    picks = picks + fb
                    fallback_used += len(fb)

                claimed_e.update(picks)
                slots_by_e[e] = picks
                idx_t = torch.tensor(picks, device=device, dtype=torch.long)
                idx_by_e[e] = idx_t

                # Subtract old contribution of `picks` (exact 0.0 when `w2_old == 0`!)
                w2_old = blk.w2[e, :, idx_t].detach()
                if float(w2_old.abs().max().item()) > 0.0:
                    w1_old = blk.w1[e, idx_t, :].detach()
                    b1_old = blk.b1[e, idx_t].detach()
                    mp = gates_patch[:, e] > 0.0
                    if bool(mp.any().item()):
                        a_old_p = capped_relu2(F.linear(xn_patch[mp], w1_old, b1_old), blk.cap)
                        h_frozen_patch[mp] -= gates_patch[mp, e].unsqueeze(-1) * F.linear(
                            a_old_p, w2_old
                        )
                    mr = gates_pr[:, e] > 0.0
                    if bool(mr.any().item()):
                        a_old_r = capped_relu2(F.linear(xn_pr[mr], w1_old, b1_old), blk.cap)
                        h_frozen_pr[mr] -= gates_pr[mr, e].unsqueeze(-1) * F.linear(a_old_r, w2_old)

        # 4. Stage 1: Shared-Detector Broadcast initialization!
        #    Every covering expert sees the EXACT SAME Layer-1 residual stream `xn`, and the
        #    router's normalized gates satisfy sum_{e in E_cover} g_e(x) <= 1.0 with zero
        #    double-counting! Fitting ONE shared (w1, b1, w2) on ALL covered `x_patch` tokens
        #    eliminates per-expert sample starvation (N < d overfitting on tail experts!) and
        #    keeps inner-loop detector compute O(1) in |E_cover|.
        u_write = _compute_moe_u_write(model, head_idx, target_value)
        gen = torch.Generator().manual_seed(60_000 + round_idx)
        m_slots = self.slots_per_expert

        cov_gate_patch = gates_patch.index_select(1, cover_t).sum(dim=1, keepdim=True)  # [N_p, 1]
        cov_gate_pr = gates_pr.index_select(1, cover_t).sum(dim=1, keepdim=True)        # [N_pr, 1]
        covered_patch_mask = cov_gate_patch.squeeze(-1) > 0.0
        xn_patch_cov = xn_patch[covered_patch_mask] if bool(covered_patch_mask.any().item()) else xn_patch
        xn_probe_cov_out = xn_pr[outside_pr] if int(outside_pr.sum().item()) >= 16 else xn_probe[probe_outside]

        w1_init, b1_init, n_exc, n_veto, det_macs, _ = _fit_convex_exc_veto_detectors(
            xn_patch_cov,
            xn_probe_cov_out,
            m_slots,
            detector_steps=self.detector_steps,
            gen=gen,
        )
        total_macs += det_macs

        ceil_map: dict[int, torch.Tensor] = {}
        scale_map: dict[int, torch.Tensor] = {}
        patch_mask_e: dict[int, torch.Tensor] = {}
        probe_mask_e: dict[int, torch.Tensor] = {}
        for e in cover_experts:
            idx_t = idx_by_e[e]
            ceil_map[e] = w2_ceilings_all[e, :, idx_t].detach()
            scale_map[e] = w2_scales_all[e, :, idx_t].detach()
            patch_mask_e[e] = gates_patch[:, e] > 0.0
            probe_mask_e[e] = gates_pr[:, e] > 0.0

        # Pre-stack per-expert E8M0 ceilings & scales ONCE for vectorized zero-loop forward!
        ceil_stack = torch.stack([ceil_map[e] for e in cover_experts], dim=0)    # [E_c, d_m, m]
        scale_stack = torch.stack([scale_map[e] for e in cover_experts], dim=0)  # [E_c, d_m, m]
        ceil_med = ceil_stack.median(dim=0).values
        ceil_max = ceil_stack.amax(dim=0)
        gates_cov_patch = gates_patch.index_select(1, cover_t)  # [N_p, E_c]
        gates_cov_pr = gates_pr.index_select(1, cover_t)        # [N_pr, E_c]
        e_cov_cnt = len(cover_experts)

        with torch.no_grad():
            # Clamp w1_init row norms cleanly (especially veto rows) before Stage 2
            w1_in_norm = w1_init.norm(dim=1, keepdim=True).clamp(min=1e-6)
            scale_in = torch.clamp(self.max_w1_norm / w1_in_norm, max=1.0)
            w1_init = w1_init * scale_in
            b1_init = b1_init * scale_in.squeeze(1)

            # Initialize excitatory slots along +u_write and veto slots gently near 0 so Step 0
            # never blasts safe base_rule==1 tokens with huge negative updates!
            w2_scales = torch.cat(
                [
                    torch.full((n_exc,), 0.16, device=device, dtype=dtype),
                    torch.full((n_veto,), -0.02, device=device, dtype=dtype),
                ]
            )
            w2_jit = torch.randn((blk.d_model, m_slots), generator=gen, dtype=dtype).to(device) * 0.01
            w2_init = (u_write.unsqueeze(1) * w2_scales.unsqueeze(0)) + w2_jit
            if self.mxfp4_e8m0_safe:
                w2_init = torch.clamp(w2_init, -ceil_med, ceil_med)

        p_w1 = torch.nn.Parameter(w1_init.clone())
        p_b1 = torch.nn.Parameter(b1_init.clone())
        p_w2 = torch.nn.Parameter(w2_init.clone())

        # 5. Stage 2: Joint bit-exact cached sparse optimization (O(1) detector forward!)
        d_m = blk.d_model
        k_out = model.out_dim
        n_active_tot = n_patch + int(routed_probe_idx.numel())
        # Forward MACs per step:
        #   - 1 shared w1 matmul across n_active_tot tokens: n_active_tot * d_m * m_slots
        #   - w2 matmul across routed token-expert pairs (at most top_k * n_active_tot)
        #   - head matmul: n_active_tot * d_m * k_out
        if self.mxfp4_e8m0_safe:
            w2_tok_pairs = sum(
                int(patch_mask_e[e].sum().item()) + int(probe_mask_e[e].sum().item())
                for e in cover_experts
            )
        else:
            w2_tok_pairs = n_active_tot
        step_macs = 3.0 * (
            n_active_tot * d_m * m_slots
            + w2_tok_pairs * m_slots * d_m
            + n_active_tot * d_m * k_out
        )

        def _sparse_forward(
            xn: torch.Tensor,
            gates_cov: torch.Tensor,
            cov_gate: torch.Tensor,
            h_froz: torch.Tensor,
            use_ste_q: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            w1_eff = (
                ste_quantize_mxfp4_e2m1(p_w1, block_size=self.block_size)
                if use_ste_q
                else p_w1
            )
            a_s = capped_relu2(F.linear(xn, w1_eff, p_b1), blk.cap)
            if not self.mxfp4_e8m0_safe:
                # Exact algebraic collapse: sum_{e in E_cover} g_e * (a_s @ w2^T) = cov_gate * (a_s @ w2^T)!
                delta_new = cov_gate * F.linear(a_s, p_w2)
            else:
                # Vectorized per-expert E8M0 ceiling clamp (+ optional STE fixed-scale quantization):
                #   sum_e g_{n,e} (a_s @ w2_e^T) == (g ⊗ a_s) @ w2_flat^T  (1 single matmul, 0 Python loops!)
                w2_c = torch.clamp(p_w2.unsqueeze(0), -ceil_stack, ceil_stack)  # [E_c, d_m, m]
                if use_ste_q:
                    w2_c = ste_quantize_mxfp4_with_fixed_scales(w2_c, scale_stack)
                ga = (gates_cov.unsqueeze(-1) * a_s.unsqueeze(1)).reshape(
                    xn.shape[0], e_cov_cnt * m_slots
                )
                w2_flat = w2_c.permute(1, 0, 2).reshape(d_m, e_cov_cnt * m_slots)
                delta_new = F.linear(ga, w2_flat)
            return model.head(model.final_norm(h_froz + delta_new)), a_s

        warmup = min(12, self.max_steps // 4)
        opt_w2 = torch.optim.Adam([p_w2], lr=self.lr * 2.5)
        opt_all = torch.optim.Adam([p_w1, p_b1, p_w2], lr=self.lr)

        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            logits_patch, _ = _sparse_forward(
                xn_patch, gates_cov_patch, cov_gate_patch, h_frozen_patch, use_ste_q=False
            )
            logits_pr, a_pr = _sparse_forward(
                xn_pr, gates_cov_pr, cov_gate_pr, h_frozen_pr, use_ste_q=False
            )

            loss_p = _patch_and_other_loss(
                logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
            )
            loss_a = _anchor_loss(logits_pr, ref_pr, safe_pr)
            loss_s = (
                a_pr[outside_pr].abs().mean()
                if bool(outside_pr.any().item())
                else loss_p.new_tensor(0.0)
            )
            loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_s

            cur_opt = opt_w2 if step < warmup else opt_all
            cur_opt.zero_grad(set_to_none=True)
            loss.backward()
            cur_opt.step()

            with torch.no_grad():
                w1_n = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
                p_w1.mul_(torch.clamp(self.max_w1_norm / w1_n, max=1.0))
                if self.mxfp4_e8m0_safe:
                    p_w2.clamp_(-ceil_max, ceil_max)
                else:
                    w2_n = p_w2.norm(dim=0, keepdim=True).clamp(min=1e-6)
                    p_w2.mul_(torch.clamp(self.max_w2_norm / w2_n, max=1.0))

            if step >= warmup + 10 and _patch_confidence_met(
                logits_patch.detach(), head_idx, min_acc=0.985, min_logit=2.0
            ):
                if float(loss_a.detach().item()) < 0.04:
                    break

        # 6. Optional STE MXFP4 fine-polish so committed slots are ALREADY native MXFP4!
        if self.mxfp4_e8m0_safe and self.ste_steps > 0:
            opt_ste = torch.optim.Adam([p_w1, p_b1, p_w2], lr=self.lr * 0.35)
            for _ in range(self.ste_steps):
                steps_run += 1
                logits_patch, _ = _sparse_forward(
                    xn_patch, gates_cov_patch, cov_gate_patch, h_frozen_patch, use_ste_q=True
                )
                logits_pr, a_pr = _sparse_forward(
                    xn_pr, gates_cov_pr, cov_gate_pr, h_frozen_pr, use_ste_q=True
                )
                loss_p = _patch_and_other_loss(
                    logits_patch, ref_patch, head_idx, target_value, other_weight=self.other_weight
                )
                loss_a = _anchor_loss(logits_pr, ref_pr, safe_pr)
                loss_s = (
                    a_pr[outside_pr].abs().mean()
                    if bool(outside_pr.any().item())
                    else loss_p.new_tensor(0.0)
                )
                loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_s

                opt_ste.zero_grad(set_to_none=True)
                loss.backward()
                opt_ste.step()

                with torch.no_grad():
                    w1_n = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    p_w1.mul_(torch.clamp(self.max_w1_norm / w1_n, max=1.0))
                    p_w2.clamp_(-ceil_max, ceil_max)

        total_macs += steps_run * step_macs

        # 7. Commit ONLY the reclaimed slot weights into Layer 1's covering experts!
        params_touched = 0
        with torch.no_grad():
            w1_base_commit = (
                quantize_mxfp4_e2m1(p_w1.detach(), block_size=self.block_size)
                if self.mxfp4_e8m0_safe
                else p_w1.detach()
            )
            b1_base_commit = p_b1.detach()
            for e in cover_experts:
                idx_t = idx_by_e[e]
                w2_commit = p_w2.detach()
                if self.mxfp4_e8m0_safe:
                    w2_commit = quantize_mxfp4_e2m1_with_fixed_scales(
                        torch.clamp(w2_commit, -ceil_map[e], ceil_map[e]),
                        scale_map[e],
                    )
                blk.w1.data[e].index_copy_(0, idx_t, w1_base_commit)
                blk.b1.data[e].index_copy_(0, idx_t, b1_base_commit)
                blk.w2.data[e].index_copy_(1, idx_t, w2_commit)
                params_touched += w1_base_commit.numel() + b1_base_commit.numel() + w2_commit.numel()

        wall_s = time.perf_counter() - t0
        return MoEEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            wall_s=wall_s,
            steps_run=steps_run,
            params_touched=params_touched,
            total_params=count_moe_params(model),
            experts_touched=tuple(cover_experts),
            dead_slots_used=dead_used,
            fallback_slots_used=fallback_used,
            patch_route_coverage=route_cov,
        )
