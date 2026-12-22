"""Stage 4A: Consumer-Pullback Cholesky Core Carving + Frozen-Core Graft-Compile & Cartridge Merging.

Unifies the two exact dual halves of sparse MoE weight-space engineering:
  1. **Subtraction / Carving** (inspired by `@shonuudle` / `Cale_Experimentation`):
       - Computes exact autograd consumer-pullback Gram matrices `G_pull[L]` for target
         Reasoning Core heads (`heads 0..3`), propagating through downstream routers,
         Layer-1 experts, residual skips, and `final_norm`.
       - Ranks routed MoE neurons by pullback-weighted energy
         `sqrt(sum_t (g_e(t) a_{e,c}(t))^2 * (d_{e,c}^T G_pull d_{e,c}))` with a breadth floor
         (`min_live_experts`) + unrestricted thick high-energy experts.
       - Carves away 80–94% of MoE neurons (stripping the memorized encyclopedia!) and runs
         cascading on-policy **exact FP64 Cholesky ridge refit** of surviving `w2` columns,
         selecting ridge multiplier strictly on held-out Half-B (`rel_chol_G` & `rel_chol`).
         Zero SGD!

  2. **Addition / Surgical Graft-Compile** (our Stage 1–3 + Door C RSI engine upgraded!):
       - Hard-freezes 100.0% of the Carved Reasoning Core (`embed`, `routers`, `norms`, `head`,
         and every surviving `G_pull`-selected reasoning neuron).
       - Allocates vacant (`0.000000`) pruned `w2` slots in Layer 1, using **closed-form FP64
         Cholesky `w2` warm-start** + vectorized cached frozen-residual optimization (optional
         E8M0-safe STE MXFP4).
       - Supports **Autonomous 1-Yard-Line Self-Repair** (harvesting the carved core's own
         pruning errors against a verifier and gatekeeping surgical grafts) AND **Zero-Retraining
         Composable Cartridge Merging** (`W_merged = W_core + ΔW_A + ΔW_B` on disjoint slots!).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml_research.editing.editors import _anchor_loss, _patch_and_other_loss
from ml_research.editing.fast_slot import _fit_convex_exc_veto_detectors
from ml_research.editing.moe_editors import MoEEditStats, _compute_moe_u_write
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


def _symmetric_sqrt_psd(G: torch.Tensor) -> torch.Tensor:
    """Symmetric matrix square root `G^{1/2}` in FP64 for PSD `(D, D)` consumer-pullback Gram."""
    g64 = 0.5 * (G.to(torch.float64) + G.to(torch.float64).T)
    ev, vecs = torch.linalg.eigh(g64)
    ev = ev.clamp(min=0.0)
    return (vecs * ev.sqrt().unsqueeze(0)) @ vecs.T


def compute_pullback_grams(
    model: MoELabRat,
    x_cal: torch.Tensor,
    target_heads: list[int],
) -> list[torch.Tensor]:
    """Exact consumer-pullback Gram `G_pull[L] = (1/N) sum_t J_L(x_t)^T J_L(x_t)` per MoE layer.

    Captures ALL downstream consumers of Layer L's residual output for `target_heads` (including
    subsequent routers, active Layer-1 experts, residual skip, `final_norm`, and `head[target_heads]`),
    normalized to `trace(G_pull[L]) == d_model`.
    """
    model.eval()
    n = x_cal.shape[0]
    d_m = model.d_model
    n_layers = len(model.blocks)

    # Single differentiable forward pass recording each layer's post-residual state
    with torch.enable_grad():
        h = model.embed(x_cal)
        h_outs: list[torch.Tensor] = []
        for blk in model.blocks:
            h, _ = blk.forward_with_details(h)
            h_outs.append(h)
        logits = model.head(model.final_norm(h))

        grams = [torch.zeros((d_m, d_m), device=x_cal.device, dtype=torch.float64) for _ in range(n_layers)]
        for k_idx, head_k in enumerate(target_heads):
            retain = k_idx < len(target_heads) - 1
            grads = torch.autograd.grad(
                logits[:, head_k].sum(),
                h_outs,
                retain_graph=retain,
                create_graph=False,
            )
            for l_idx, g_l in enumerate(grads):
                g64 = g_l.detach().to(torch.float64)  # [N, d_model]
                grams[l_idx] = grams[l_idx] + (g64.T @ g64) / float(n)

    out_grams: list[torch.Tensor] = []
    for g in grams:
        tr = max(float(torch.trace(g).item()), 1e-12)
        out_grams.append((g * (float(d_m) / tr)).to(torch.float32))
    return out_grams


@torch.no_grad()
def _score_layer_neurons(
    blk,
    h_norm: torch.Tensor,
    gates: torch.Tensor,
    G_pull: torch.Tensor | None,
    selector: str,
) -> torch.Tensor:
    """Compute `[E, d_ff]` neuron importance scores for Layer L."""
    e_cnt, d_ff = blk.n_experts, blk.d_ff_expert
    w2 = blk.w2.detach().to(torch.float64)  # [E, D, C]
    w1 = blk.w1.detach().to(torch.float64)  # [E, C, D]

    if selector == "magnitude":
        return (w2.norm(dim=1) * w1.norm(dim=2)).to(torch.float32)

    if selector == "pullback_energy" and G_pull is not None:
        g64 = G_pull.detach().to(torch.float64)
        # dn_sq[e, c] = w2[e, :, c]^T G w2[e, :, c]
        gw2 = torch.einsum("df,efc->edc", g64, w2)
        dn_sq = (w2 * gw2).sum(dim=1).clamp(min=0.0)  # [E, C]
    else:
        # unweighted_energy (G_pull = I)
        dn_sq = (w2 * w2).sum(dim=1).clamp(min=0.0)

    act_sq = torch.zeros((e_cnt, d_ff), device=h_norm.device, dtype=torch.float64)
    for e in range(e_cnt):
        me = gates[:, e] > 0.0
        if not bool(me.any().item()):
            continue
        pre = F.linear(h_norm[me], blk.w1[e], blk.b1[e])
        act = capped_relu2(pre, blk.cap).to(torch.float64)
        weighted = act * gates[me, e].to(torch.float64).unsqueeze(-1)
        act_sq[e] = (weighted * weighted).sum(dim=0)

    return torch.sqrt((act_sq * dn_sq).clamp(min=0.0)).to(torch.float32)


@torch.no_grad()
def select_breadth_floored_mask(
    scores: torch.Tensor,  # [E, C]
    keep_total: int,
    *,
    min_live_experts: int = 0,
    min_ch_per_expert: int = 2,
) -> torch.Tensor:
    """Select exact `keep_total` neurons with breadth floor + unrestricted thick high-energy experts."""
    e_cnt, d_ff = scores.shape
    keep_total = max(1, min(int(keep_total), e_cnt * d_ff))
    keep = torch.zeros((e_cnt, d_ff), dtype=torch.bool, device=scores.device)

    # 1. Breadth floor: guarantee top `min_live_experts` experts keep at least `min_ch_per_expert`
    k_floor_exp = min(max(0, int(min_live_experts)), e_cnt, keep_total // max(1, min_ch_per_expert))
    if k_floor_exp > 0:
        # Score each expert by sum of its top `min_ch_per_expert` channels
        top_vals, top_idx = torch.topk(scores, k=min_ch_per_expert, dim=1)
        exp_scores = top_vals.sum(dim=1)
        best_e = torch.topk(exp_scores, k=k_floor_exp).indices
        for e in best_e.tolist():
            keep[e, top_idx[e]] = True

    # 2. Allocate remaining budget freely across ALL experts (thick reasoning experts stay thick!)
    rem = keep_total - int(keep.sum().item())
    if rem > 0:
        masked_scores = torch.where(keep, torch.full_like(scores, -1e9), scores).reshape(-1)
        top_flat = torch.topk(masked_scores, k=rem).indices
        keep.reshape(-1)[top_flat] = True

    assert int(keep.sum().item()) == keep_total
    return keep


@torch.no_grad()
def _build_sparse_design_matrix(
    blk,
    h_norm: torch.Tensor,
    gates: torch.Tensor,
    keep_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
    """Build dense `[N, M_kept]` routed activation matrix `Phi` for surviving `(e, c)` neurons."""
    n = h_norm.shape[0]
    e_cnt = blk.n_experts
    kept_slices: list[tuple[int, torch.Tensor]] = []
    cols: list[torch.Tensor] = []

    for e in range(e_cnt):
        idx_e = torch.nonzero(keep_mask[e], as_tuple=False).squeeze(-1)
        if idx_e.numel() == 0:
            continue
        kept_slices.append((e, idx_e))
        phi_e = torch.zeros((n, idx_e.numel()), device=h_norm.device, dtype=torch.float64)
        me = gates[:, e] > 0.0
        if bool(me.any().item()):
            pre = F.linear(h_norm[me], blk.w1[e, idx_e, :], blk.b1[e, idx_e])
            act = capped_relu2(pre, blk.cap).to(torch.float64)
            phi_e[me] = act * gates[me, e].to(torch.float64).unsqueeze(-1)
        cols.append(phi_e)

    phi = torch.cat(cols, dim=1) if cols else torch.zeros((n, 0), device=h_norm.device, dtype=torch.float64)
    return phi, kept_slices


@torch.no_grad()
def cholesky_refit_layer(
    blk,
    keep_mask: torch.Tensor,
    *,
    h_norm_A: torch.Tensor,
    gates_A: torch.Tensor,
    y_target_A: torch.Tensor,
    h_norm_B: torch.Tensor,
    gates_B: torch.Tensor,
    y_target_B: torch.Tensor,
    G_pull: torch.Tensor | None = None,
    mult_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 5e-2, 0.25, 1.0, 5.0),
) -> dict[str, float]:
    """Exact closed-form FP64 Cholesky ridge refit of surviving `w2` columns with Half-B CV."""
    phi_A, kept_slices = _build_sparse_design_matrix(blk, h_norm_A, gates_A, keep_mask)
    phi_B, _ = _build_sparse_design_matrix(blk, h_norm_B, gates_B, keep_mask)
    m_kept = phi_A.shape[1]
    if m_kept == 0:
        return {"rel_chol": 1.0, "rel_chol_G": 1.0, "best_mult": 0.0}

    yA = y_target_A.to(torch.float64)  # [N_A, D]
    yB = y_target_B.to(torch.float64)  # [N_B, D]
    g_sqrt = _symmetric_sqrt_psd(G_pull) if G_pull is not None else None

    gram = phi_A.T @ phi_A            # [M, M]
    rhs = phi_A.T @ yA                # [M, D]
    tr_scale = max(float(torch.trace(gram).item()) / float(m_kept), 1e-8)
    eye_m = torch.eye(m_kept, device=gram.device, dtype=torch.float64)

    yB_norm = float(yB.norm().item()) + 1e-12
    yB_g = (yB @ g_sqrt) if g_sqrt is not None else yB
    yB_g_norm = float(yB_g.norm().item()) + 1e-12

    best_rel_g = float("inf")
    best_rel_euc = float("inf")
    best_mult = mult_grid[0]
    best_W: torch.Tensor | None = None

    for mult in mult_grid:
        lam = mult * tr_scale
        L_chol = torch.linalg.cholesky(gram + lam * eye_m)
        W_sol = torch.cholesky_solve(rhs, L_chol)  # [M, D]
        pred_B = phi_B @ W_sol
        diff_B = pred_B - yB
        rel_euc = float(diff_B.norm().item()) / yB_norm
        rel_g = float((diff_B @ g_sqrt).norm().item()) / yB_g_norm if g_sqrt is not None else rel_euc
        if rel_g < best_rel_g:
            best_rel_g = rel_g
            best_rel_euc = rel_euc
            best_mult = mult
            best_W = W_sol

    # Write closed-form FP64 solution cleanly back into surviving w2 columns (pruned stay 0.0!)
    assert best_W is not None
    w_T = best_W.T.to(blk.w2.dtype)  # [D, M]
    offset = 0
    for e, idx_e in kept_slices:
        cnt = idx_e.numel()
        blk.w2.data[e].index_copy_(1, idx_e, w_T[:, offset : offset + cnt])
        offset += cnt

    return {"rel_chol": best_rel_euc, "rel_chol_G": best_rel_g, "best_mult": best_mult}


@dataclass(frozen=True)
class CarveReport:
    selector: str
    keep_frac: float
    refit_w2: bool
    neurons_kept: int
    neurons_total: int
    live_experts_per_layer: tuple[int, ...]
    layer_rel_chol: tuple[float, ...]
    layer_rel_chol_G: tuple[float, ...]
    mean_rel_chol: float
    mean_rel_chol_G: float
    wall_s: float
    keep_masks: list[torch.Tensor]


def carve_reasoning_core(
    teacher: MoELabRat,
    x_cal_A: torch.Tensor,
    x_cal_B: torch.Tensor,
    *,
    target_heads: list[int],
    keep_frac: float,
    selector: str = "pullback_energy",
    refit_w2: bool = True,
    min_live_experts: int = 12,
    min_ch_per_expert: int = 2,
    on_policy: bool = True,
) -> tuple[MoELabRat, CarveReport]:
    """Carve `teacher` down to `keep_frac` of MoE neurons with zero SGD + FP64 Cholesky refit."""
    t0 = time.perf_counter()
    teacher.eval()

    # 1. Exact consumer-pullback Gram per layer (only needed for pullback_energy & rel_chol_G!)
    grams = compute_pullback_grams(teacher, x_cal_A[:1024], target_heads)

    # 2. Cache exact teacher layer states on Half-A and Half-B
    with torch.no_grad():
        _, t_cache_A = teacher.forward_with_cache(x_cal_A)
        _, t_cache_B = teacher.forward_with_cache(x_cal_B)

    student = copy.deepcopy(teacher)
    student.eval()

    keep_masks: list[torch.Tensor] = []
    layer_rel_euc: list[float] = []
    layer_rel_g: list[float] = []
    live_exp_counts: list[int] = []

    with torch.no_grad():
        h_s_A = student.embed(x_cal_A)
        h_s_B = student.embed(x_cal_B)

        for l_idx, blk in enumerate(student.blocks):
            if on_policy:
                # Feed ACTUAL carved student residual stream into Layer L (cascading compensation!)
                _, bc_A = blk.forward_with_details(h_s_A)
                _, bc_B = blk.forward_with_details(h_s_B)
                h_norm_A, gates_A = bc_A["h_norm"], bc_A["gates"]
                h_norm_B, gates_B = bc_B["h_norm"], bc_B["gates"]
                # Target delta = teacher_out - student_in (absorbs upstream Layer-0 drift!)
                t_out_A = t_cache_A["blocks"][l_idx]["h_in"] + t_cache_A["blocks"][l_idx]["delta"]
                t_out_B = t_cache_B["blocks"][l_idx]["h_in"] + t_cache_B["blocks"][l_idx]["delta"]
                y_tgt_A = t_out_A - h_s_A
                y_tgt_B = t_out_B - h_s_B
            else:
                bc_A = t_cache_A["blocks"][l_idx]
                bc_B = t_cache_B["blocks"][l_idx]
                h_norm_A, gates_A = bc_A["h_norm"], bc_A["gates"]
                h_norm_B, gates_B = bc_B["h_norm"], bc_B["gates"]
                y_tgt_A = bc_A["delta"]
                y_tgt_B = bc_B["delta"]

            # Score & select surviving neurons
            scores = _score_layer_neurons(blk, h_norm_A, gates_A, grams[l_idx], selector=selector)
            keep_total = max(1, int(round(keep_frac * blk.n_experts * blk.d_ff_expert)))
            keep_l = select_breadth_floored_mask(
                scores,
                keep_total,
                min_live_experts=min_live_experts,
                min_ch_per_expert=min_ch_per_expert,
            )
            keep_masks.append(keep_l)
            live_exp_counts.append(int((keep_l.any(dim=1)).sum().item()))

            # Zero out ALL pruned neurons -> cleanly turns them into vacant 0.000000 graft slots!
            drop_l = ~keep_l
            blk.w1.data[drop_l] = 0.0
            blk.b1.data[drop_l] = 0.0
            blk.w2.data.permute(0, 2, 1)[drop_l] = 0.0

            if refit_w2:
                fit = cholesky_refit_layer(
                    blk,
                    keep_l,
                    h_norm_A=h_norm_A,
                    gates_A=gates_A,
                    y_target_A=y_tgt_A,
                    h_norm_B=h_norm_B,
                    gates_B=gates_B,
                    y_target_B=y_tgt_B,
                    G_pull=grams[l_idx],
                )
                layer_rel_euc.append(fit["rel_chol"])
                layer_rel_g.append(fit["rel_chol_G"])
            else:
                # Measure post-pruning held-out error without Cholesky refit
                h_out_B, _ = blk.forward_with_details(h_s_B)
                diff_B = (h_out_B - h_s_B - y_tgt_B).to(torch.float64)
                yB64 = y_tgt_B.to(torch.float64)
                g_sq = _symmetric_sqrt_psd(grams[l_idx])
                layer_rel_euc.append(float(diff_B.norm().item()) / (float(yB64.norm().item()) + 1e-12))
                layer_rel_g.append(
                    float((diff_B @ g_sq).norm().item()) / (float((yB64 @ g_sq).norm().item()) + 1e-12)
                )

            # Advance student residual stream for next layer
            h_s_A, _ = blk.forward_with_details(h_s_A)
            h_s_B, _ = blk.forward_with_details(h_s_B)

    neurons_kept = sum(int(km.sum().item()) for km in keep_masks)
    neurons_total = sum(km.numel() for km in keep_masks)
    return student, CarveReport(
        selector=selector,
        keep_frac=keep_frac,
        refit_w2=refit_w2,
        neurons_kept=neurons_kept,
        neurons_total=neurons_total,
        live_experts_per_layer=tuple(live_exp_counts),
        layer_rel_chol=tuple(layer_rel_euc),
        layer_rel_chol_G=tuple(layer_rel_g),
        mean_rel_chol=sum(layer_rel_euc) / len(layer_rel_euc),
        mean_rel_chol_G=sum(layer_rel_g) / len(layer_rel_g),
        wall_s=time.perf_counter() - t0,
        keep_masks=keep_masks,
    )


def count_active_nonzero_params(model: MoELabRat) -> int:
    """Count exact active parameters (backbone + nonzero MoE neurons only)."""
    total = (
        model.embed.weight.numel()
        + model.embed.bias.numel()
        + model.final_norm.weight.numel()
        + model.head.weight.numel()
        + model.head.bias.numel()
    )
    for blk in model.blocks:
        total += blk.norm.weight.numel() + blk.router.weight.numel()
        active_n = int((blk.w2.detach().abs().amax(dim=1) > 0.0).sum().item())
        # Each active neuron has d_model (w1) + 1 (b1) + d_model (w2) params
        total += active_n * (2 * blk.d_model + 1)
    return total


class GraftCartridgeCompiler:
    """Frozen-Core Dead-`w2` Surgical Graft Compiler with Closed-Form Cholesky `w2` Warm-Start.

    - Strictly freezes 100.0% of surviving Carved Reasoning Core neurons (`core_keep_masks`).
    - Allocates ONLY vacant exact-zero (`0.000000`) pruned `w2` slots in Layer 1 (optionally
      constrained to `allowed_slot_pool` for guaranteed disjoint Zero-Retraining Cartridge Merging!).
    - Upgrades Stage 3's compiler with **closed-form FP64 Cholesky `w2` warm-start** right after
      Stage-1 convex detector fitting, sign-aware target compilation (`target_value in {0.0, 1.0}`),
      and Reasoning-Core-only other-head preservation (`active_heads`).
    """

    def __init__(
        self,
        *,
        core_keep_masks: list[torch.Tensor],
        active_heads: list[int],
        slots_per_expert: int = 6,
        max_cover_experts: int = 16,
        target_coverage: float = 0.985,
        min_token_gate: float = 0.12,
        mxfp4_e8m0_safe: bool = False,
        block_size: int = 32,
        lr: float = 4.0e-2,
        max_steps: int = 100,
        ste_steps: int = 20,
        detector_steps: int = 40,
        silent_weight: float = 0.35,
        anchor_weight: float = 12.0,
        other_weight: float = 4.0,
        max_w1_norm: float = 5.0,
        max_w2_norm: float = 2.5,
        allowed_slot_pool: dict[int, list[int]] | None = None,
    ):
        self.active_heads = list(active_heads)
        self.slots_per_expert = slots_per_expert
        self.max_cover_experts = max_cover_experts
        self.target_coverage = target_coverage
        self.min_token_gate = min_token_gate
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
        self.allowed_slot_pool = allowed_slot_pool
        self.name = "carved_plus_graft_compile"

        # Pre-claim EVERY surviving Reasoning Core neuron in Layer 1 so it can NEVER be modified!
        l1_keep = core_keep_masks[-1].detach().cpu()
        self.core_protected: dict[int, set[int]] = {}
        self.claimed: dict[int, set[int]] = {}
        for e in range(l1_keep.shape[0]):
            prot = set(torch.nonzero(l1_keep[e], as_tuple=False).squeeze(-1).tolist())
            self.core_protected[e] = prot
            self.claimed[e] = set(prot)

    def _select_expert_cover(
        self,
        gates_patch: torch.Tensor,
        avail_vacant_counts: list[int],
    ) -> tuple[list[int], float]:
        n_patch, n_exp = gates_patch.shape
        cov_mass = torch.zeros(n_patch, device=gates_patch.device, dtype=gates_patch.dtype)
        chosen: list[int] = []
        chosen_set: set[int] = set()

        for _ in range(min(self.max_cover_experts, n_exp)):
            uncov = cov_mass < self.min_token_gate
            cov_frac = 1.0 - float(uncov.to(torch.float32).mean().item())
            if cov_frac >= self.target_coverage and len(chosen) > 0:
                break

            best_e = -1
            best_score = -1.0
            for e in range(n_exp):
                if e in chosen_set or avail_vacant_counts[e] < self.slots_per_expert:
                    continue
                ge = gates_patch[:, e]
                newly_cov = ((cov_mass + ge) >= self.min_token_gate) & uncov
                marginal_mass = (ge * uncov.to(ge.dtype)).sum().item()
                score = float(newly_cov.sum().item()) + 0.5 * float(marginal_mass)
                if score > best_score and score > 1e-6:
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

        # 1. Single base forward pass on (x_patch, x_probe)
        with torch.no_grad():
            ref_patch, cache_patch = model.forward_with_cache(x_patch)
            ref_probe, cache_probe = model.forward_with_cache(x_probe)
        total_macs = unit_batch_macs

        blk = model.blocks[-1]
        bc_patch = cache_patch["blocks"][-1]
        bc_probe = cache_probe["blocks"][-1]
        gates_patch = bc_patch["gates"].detach()
        gates_probe = bc_probe["gates"].detach()
        xn_patch = bc_patch["h_norm"].detach()
        xn_probe = bc_probe["h_norm"].detach()
        h_frozen_patch = cache_patch["h_final"].detach()
        h_base_probe = cache_probe["h_final"].detach()
        probe_outside = safe_mask[:, head_idx]

        # 2. Inventory strictly vacant (exact-zero w2, non-core, unclaimed) slots per expert
        with torch.no_grad():
            avail_vacant: list[list[int]] = []
            for e in range(blk.n_experts):
                claimed_e = self.claimed.setdefault(e, set())
                col_amax = blk.w2[e].detach().abs().amax(dim=0)
                pool_set = set(self.allowed_slot_pool[e]) if self.allowed_slot_pool is not None else None
                vac = [
                    int(j)
                    for j in torch.nonzero(col_amax == 0.0, as_tuple=False).squeeze(-1).tolist()
                    if int(j) not in claimed_e and (pool_set is None or int(j) in pool_set)
                ]
                avail_vacant.append(vac)

            cover_experts, route_cov = self._select_expert_cover(
                gates_patch, [len(v) for v in avail_vacant]
            )
            if not cover_experts:
                return MoEEditStats(
                    method=self.name,
                    round_idx=round_idx,
                    patch_name=patch_name,
                    total_macs=total_macs,
                    eff_equiv_fwd=1.0,
                    wall_s=time.perf_counter() - t0,
                    steps_run=0,
                    params_touched=0,
                    total_params=count_moe_params(model),
                    experts_touched=(),
                    dead_slots_used=0,
                    fallback_slots_used=0,
                    patch_route_coverage=0.0,
                )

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
            h_frozen_pr = h_base_probe.index_select(0, routed_probe_idx)

            idx_by_e: dict[int, torch.Tensor] = {}
            dead_used = 0
            for e in cover_experts:
                picks = avail_vacant[e][: self.slots_per_expert]
                self.claimed[e].update(picks)
                dead_used += len(picks)
                idx_by_e[e] = torch.tensor(picks, device=device, dtype=torch.long)

        # 3. Stage 1: Shared convex excitatory+veto detector + Closed-Form FP64 Cholesky w2 Warm-Start!
        u_write = _compute_moe_u_write(model, head_idx, target_value)
        gen = torch.Generator().manual_seed(70_000 + round_idx)
        m_slots = self.slots_per_expert

        cov_gate_patch = gates_patch.index_select(1, cover_t).sum(dim=1, keepdim=True)
        cov_gate_pr = gates_pr.index_select(1, cover_t).sum(dim=1, keepdim=True)
        covered_patch_mask = cov_gate_patch.squeeze(-1) > 0.0
        xn_patch_cov = xn_patch[covered_patch_mask] if bool(covered_patch_mask.any().item()) else xn_patch
        xn_probe_cov_out = xn_pr[outside_pr] if int(outside_pr.sum().item()) >= 16 else xn_probe[probe_outside]

        w1_init, b1_init, _n_exc, _n_veto, det_macs, _ = _fit_convex_exc_veto_detectors(
            xn_patch_cov,
            xn_probe_cov_out,
            m_slots,
            detector_steps=self.detector_steps,
            gen=gen,
        )
        total_macs += det_macs

        ceil_stack = torch.stack([w2_ceilings_all[e, :, idx_by_e[e]].detach() for e in cover_experts], dim=0)
        scale_stack = torch.stack([w2_scales_all[e, :, idx_by_e[e]].detach() for e in cover_experts], dim=0)
        ceil_max = ceil_stack.amax(dim=0)
        gates_cov_patch = gates_patch.index_select(1, cover_t)
        gates_cov_pr = gates_pr.index_select(1, cover_t)
        e_cov_cnt = len(cover_experts)

        # Clamp w1_init cleanly and compute CLOSED-FORM FP64 CHOLESKY w2 warm-start (<0.1ms!)
        with torch.no_grad():
            w1_in_norm = w1_init.norm(dim=1, keepdim=True).clamp(min=1e-6)
            scale_in = torch.clamp(self.max_w1_norm / w1_in_norm, max=1.0)
            w1_init = w1_init * scale_in
            b1_init = b1_init * scale_in.squeeze(1)

            a_p0 = capped_relu2(F.linear(xn_patch, w1_init, b1_init), blk.cap)
            a_r0 = capped_relu2(F.linear(xn_pr[outside_pr], w1_init, b1_init), blk.cap)
            phi_p = (cov_gate_patch * a_p0).to(torch.float64)  # [N_p, m]
            if a_r0.shape[0] > 0:
                anc_w = (4.0 * n_patch / max(1, a_r0.shape[0])) ** 0.5
                phi_r = (anc_w * cov_gate_pr[outside_pr] * a_r0).to(torch.float64)
                phi_init = torch.cat([phi_p, phi_r], dim=0)
                y_init = torch.cat(
                    [
                        (1.2 * u_write).to(torch.float64).unsqueeze(0).expand(n_patch, -1),
                        torch.zeros((a_r0.shape[0], blk.d_model), device=device, dtype=torch.float64),
                    ],
                    dim=0,
                )
            else:
                phi_init = phi_p
                y_init = (1.2 * u_write).to(torch.float64).unsqueeze(0).expand(n_patch, -1)

            gram_w2 = phi_init.T @ phi_init
            tr_w2 = max(float(torch.trace(gram_w2).item()) / float(m_slots), 1e-4)
            L_w2 = torch.linalg.cholesky(
                gram_w2 + (0.05 * tr_w2) * torch.eye(m_slots, device=device, dtype=torch.float64)
            )
            w2_chol = torch.cholesky_solve(phi_init.T @ y_init, L_w2).T.to(dtype)  # [D, m]
            if self.mxfp4_e8m0_safe:
                w2_chol = torch.clamp(w2_chol, -ceil_stack.median(dim=0).values, ceil_stack.median(dim=0).values)
            else:
                w2_n = w2_chol.norm(dim=0, keepdim=True).clamp(min=1e-6)
                w2_chol.mul_(torch.clamp(self.max_w2_norm / w2_n, max=1.0))

        p_w1 = torch.nn.Parameter(w1_init.clone())
        p_b1 = torch.nn.Parameter(b1_init.clone())
        p_w2 = torch.nn.Parameter(w2_chol.clone())

        # 4. Stage 2: Vectorized bit-exact cached sparse polish (no warmup needed thanks to Cholesky init!)
        d_m = blk.d_model
        k_out = model.out_dim
        n_active_tot = n_patch + int(routed_probe_idx.numel())
        w2_tok_pairs = (
            int((gates_cov_patch > 0.0).sum().item()) + int((gates_cov_pr > 0.0).sum().item())
            if self.mxfp4_e8m0_safe
            else n_active_tot
        )
        step_macs = 3.0 * (
            n_active_tot * d_m * m_slots
            + w2_tok_pairs * m_slots * d_m
            + n_active_tot * d_m * k_out
        )

        ah = self.active_heads
        local_head_idx = ah.index(head_idx)
        sign_tgt = 1.0 if target_value > 0.5 else -1.0

        def _sparse_forward(
            xn: torch.Tensor,
            gates_cov: torch.Tensor,
            cov_gate: torch.Tensor,
            h_froz: torch.Tensor,
            use_ste_q: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            w1_eff = ste_quantize_mxfp4_e2m1(p_w1, block_size=self.block_size) if use_ste_q else p_w1
            a_s = capped_relu2(F.linear(xn, w1_eff, p_b1), blk.cap)
            if not self.mxfp4_e8m0_safe:
                delta_new = cov_gate * F.linear(a_s, p_w2)
            else:
                w2_c = torch.clamp(p_w2.unsqueeze(0), -ceil_stack, ceil_stack)
                if use_ste_q:
                    w2_c = ste_quantize_mxfp4_with_fixed_scales(w2_c, scale_stack)
                ga = (gates_cov.unsqueeze(-1) * a_s.unsqueeze(1)).reshape(xn.shape[0], e_cov_cnt * m_slots)
                w2_flat = w2_c.permute(1, 0, 2).reshape(d_m, e_cov_cnt * m_slots)
                delta_new = F.linear(ga, w2_flat)
            return model.head(model.final_norm(h_froz + delta_new)), a_s

        opt_all = torch.optim.Adam([p_w1, p_b1, p_w2], lr=self.lr)
        steps_run = 0
        for step in range(self.max_steps):
            steps_run += 1
            logits_patch, _ = _sparse_forward(xn_patch, gates_cov_patch, cov_gate_patch, h_frozen_patch, False)
            logits_pr, a_pr = _sparse_forward(xn_pr, gates_cov_pr, cov_gate_pr, h_frozen_pr, False)

            loss_p = _patch_and_other_loss(
                logits_patch[:, ah],
                ref_patch[:, ah],
                local_head_idx,
                target_value,
                other_weight=self.other_weight,
            )
            loss_a = _anchor_loss(logits_pr, ref_pr, safe_pr)
            loss_s = a_pr[outside_pr].abs().mean() if bool(outside_pr.any().item()) else loss_p.new_tensor(0.0)
            loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_s

            opt_all.zero_grad(set_to_none=True)
            loss.backward()
            opt_all.step()

            with torch.no_grad():
                w1_n = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
                p_w1.mul_(torch.clamp(self.max_w1_norm / w1_n, max=1.0))
                if self.mxfp4_e8m0_safe:
                    p_w2.clamp_(-ceil_max, ceil_max)
                else:
                    w2_n = p_w2.norm(dim=0, keepdim=True).clamp(min=1e-6)
                    p_w2.mul_(torch.clamp(self.max_w2_norm / w2_n, max=1.0))

            if step >= 15:
                signed_col = sign_tgt * logits_patch.detach()[:, head_idx]
                if (
                    float((signed_col > 0.0).to(torch.float32).mean().item()) >= 0.985
                    and float(signed_col.mean().item()) >= 2.0
                    and float(loss_a.detach().item()) < 0.04
                ):
                    break

        if self.mxfp4_e8m0_safe and self.ste_steps > 0:
            opt_ste = torch.optim.Adam([p_w1, p_b1, p_w2], lr=self.lr * 0.35)
            for _ in range(self.ste_steps):
                steps_run += 1
                logits_patch, _ = _sparse_forward(xn_patch, gates_cov_patch, cov_gate_patch, h_frozen_patch, True)
                logits_pr, a_pr = _sparse_forward(xn_pr, gates_cov_pr, cov_gate_pr, h_frozen_pr, True)
                loss_p = _patch_and_other_loss(
                    logits_patch[:, ah],
                    ref_patch[:, ah],
                    local_head_idx,
                    target_value,
                    other_weight=self.other_weight,
                )
                loss_a = _anchor_loss(logits_pr, ref_pr, safe_pr)
                loss_s = a_pr[outside_pr].abs().mean() if bool(outside_pr.any().item()) else loss_p.new_tensor(0.0)
                loss = loss_p + self.anchor_weight * loss_a + self.silent_weight * loss_s
                opt_ste.zero_grad(set_to_none=True)
                loss.backward()
                opt_ste.step()
                with torch.no_grad():
                    w1_n = p_w1.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    p_w1.mul_(torch.clamp(self.max_w1_norm / w1_n, max=1.0))
                    p_w2.clamp_(-ceil_max, ceil_max)

        total_macs += steps_run * step_macs

        # 5. Commit ONLY into vacant non-core graft slots (100% bit-exact preservation of Core!)
        params_touched = 0
        with torch.no_grad():
            w1_commit = (
                quantize_mxfp4_e2m1(p_w1.detach(), block_size=self.block_size)
                if self.mxfp4_e8m0_safe
                else p_w1.detach()
            )
            b1_commit = p_b1.detach()
            for idx_pos, e in enumerate(cover_experts):
                idx_t = idx_by_e[e]
                w2_commit = p_w2.detach()
                if self.mxfp4_e8m0_safe:
                    w2_commit = quantize_mxfp4_e2m1_with_fixed_scales(
                        torch.clamp(w2_commit, -ceil_stack[idx_pos], ceil_stack[idx_pos]),
                        scale_stack[idx_pos],
                    )
                blk.w1.data[e].index_copy_(0, idx_t, w1_commit)
                blk.b1.data[e].index_copy_(0, idx_t, b1_commit)
                blk.w2.data[e].index_copy_(1, idx_t, w2_commit)
                params_touched += w1_commit.numel() + b1_commit.numel() + w2_commit.numel()

        return MoEEditStats(
            method=self.name,
            round_idx=round_idx,
            patch_name=patch_name,
            total_macs=total_macs,
            eff_equiv_fwd=total_macs / unit_batch_macs,
            wall_s=time.perf_counter() - t0,
            steps_run=steps_run,
            params_touched=params_touched,
            total_params=count_moe_params(model),
            experts_touched=tuple(cover_experts),
            dead_slots_used=dead_used,
            fallback_slots_used=0,
            patch_route_coverage=route_cov,
        )


def autonomous_self_repair(
    model: MoELabRat,
    compiler: GraftCartridgeCompiler,
    *,
    x_harvest: torch.Tensor,
    y_core_harvest: torch.Tensor,
    x_dev: torch.Tensor,
    y_core_dev: torch.Tensor,
    core_heads: list[int],
    min_pocket_size: int = 24,
    max_repairs: int = 8,
) -> dict:
    """Autonomously harvest 1-yard-line pruning errors against a verifier and gatekeep graft repairs.

    Supports automatic **PC1 bimodal failure-pocket splitting**: when a failure pocket spans two
    opposite geometric lobes (e.g. XOR quadrants where mean(x_err) ~ 0), splits `x_err` along its
    top principal component in Layer-1 `h_norm` space so each sub-pocket compiles cleanly!
    """
    model.eval()
    with torch.no_grad():
        dev_acc_before = float(
            ((model(x_dev)[:, core_heads] > 0.0).to(torch.float32) == y_core_dev).to(torch.float32).mean().item()
        )
    best_dev_acc = dev_acc_before
    accepted: list[dict] = []
    rejected: list[dict] = []
    tried_keys: set[tuple[int, float, int]] = set()
    round_counter = 0

    for _attempt in range(max_repairs):
        with torch.no_grad():
            logits_h, cache_h = model.forward_with_cache(x_harvest)
            xn_h = cache_h["blocks"][-1]["h_norm"]
            preds_h = (logits_h[:, core_heads] > 0.0).to(torch.float32)
            pockets: list[tuple[int, int, float, int, torch.Tensor, torch.Tensor]] = []
            # Tuple: (count, head_idx, target_value, sub_id, err_indices, ok_indices)
            for local_h, h in enumerate(core_heads):
                for tgt, err_mask in [
                    (1.0, (y_core_harvest[:, local_h] > 0.5) & (preds_h[:, local_h] < 0.5)),
                    (0.0, (y_core_harvest[:, local_h] < 0.5) & (preds_h[:, local_h] > 0.5)),
                ]:
                    err_idx = torch.nonzero(err_mask, as_tuple=False).squeeze(-1)
                    if err_idx.numel() < min_pocket_size:
                        continue
                    ok_idx = torch.nonzero(~err_mask, as_tuple=False).squeeze(-1)

                    # Check if full pocket was already rejected -> escalate to PC1 bimodal split!
                    if (h, tgt, 0) in tried_keys:
                        # Split error embeddings along PC1 in Layer-1 h_norm space
                        z_err = xn_h.index_select(0, err_idx)
                        z_c = z_err - z_err.mean(dim=0, keepdim=True)
                        _, _, vh = torch.linalg.svd(z_c, full_matrices=False)
                        proj = z_c @ vh[0]
                        for sub_id, sub_mask in [(1, proj >= 0.0), (2, proj < 0.0)]:
                            sub_idx = err_idx[sub_mask]
                            if sub_idx.numel() >= max(16, min_pocket_size // 2) and (h, tgt, sub_id) not in tried_keys:
                                pockets.append((int(sub_idx.numel()), h, tgt, sub_id, sub_idx, ok_idx))
                    else:
                        pockets.append((int(err_idx.numel()), h, tgt, 0, err_idx, ok_idx))

        if not pockets:
            break
        pockets.sort(key=lambda item: item[0], reverse=True)
        cnt, h, tgt, sub_id, err_idx, ok_idx = pockets[0]
        tried_keys.add((h, tgt, sub_id))

        x_err = x_harvest.index_select(0, err_idx[:320])
        x_pr = x_harvest.index_select(0, ok_idx[:1536])
        safe_m = torch.zeros((x_pr.shape[0], model.out_dim), dtype=torch.bool, device=x_pr.device)
        safe_m[:, core_heads] = True

        snap_state = copy.deepcopy(model.state_dict())
        snap_claimed = {e: set(s) for e, s in compiler.claimed.items()}

        st = compiler.apply_patch(
            model,
            round_idx=round_counter,
            patch_name=f"repair_h{h}_to_{int(tgt)}_s{sub_id}",
            head_idx=h,
            target_value=tgt,
            x_patch=x_err,
            x_probe=x_pr,
            safe_mask=safe_m,
        )
        round_counter += 1

        with torch.no_grad():
            dev_acc_after = float(
                ((model(x_dev)[:, core_heads] > 0.0).to(torch.float32) == y_core_dev)
                .to(torch.float32)
                .mean()
                .item()
            )
        rec = {
            "head_idx": h,
            "target_value": tgt,
            "sub_pocket": sub_id,
            "pocket_errors": cnt,
            "dev_acc_before": best_dev_acc,
            "dev_acc_after": dev_acc_after,
            "eff_equiv_fwd": st.eff_equiv_fwd,
            "dead_slots_used": st.dead_slots_used,
            "wall_s": st.wall_s,
            "total_macs": st.total_macs,
        }
        if dev_acc_after > best_dev_acc + 0.0015:
            best_dev_acc = dev_acc_after
            accepted.append(rec)
        else:
            model.load_state_dict(snap_state)
            compiler.claimed = snap_claimed
            rejected.append(rec)

    return {
        "dev_acc_before": dev_acc_before,
        "dev_acc_after": best_dev_acc,
        "accepted_repairs": accepted,
        "rejected_repairs": rejected,
    }


@torch.no_grad()
def merge_weight_deltas(base_model: MoELabRat, branch_models: list[MoELabRat]) -> MoELabRat:
    """Zero-retraining weight merging: `W_merged = W_base + sum_i (W_i - W_base)`."""
    merged = copy.deepcopy(base_model)
    merged_sd = merged.state_dict()
    base_sd = base_model.state_dict()
    for name, base_t in base_sd.items():
        if not base_t.is_floating_point():
            continue
        acc = base_t.clone()
        for bm in branch_models:
            acc.add_(bm.state_dict()[name] - base_t)
        merged_sd[name].copy_(acc)
    merged.load_state_dict(merged_sd)
    return merged
