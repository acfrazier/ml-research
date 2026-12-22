"""Stage 3: Controlled Sparse Top-K MoE Lab Rat #3 & Exact MXFP4 Block-Quantization Forensics.

Reproduces and investigates the `jesdga95/basalt#3690` Mistral 5 Nano 95B dead-`w2` phenomenon
(1,273,614 exact-zero `w2` dead neurons, 0 exact-zero `w1` rows, ~50/50 `+0.0/-0.0` IEEE sign
bits, high early-layer & per-expert dead concentrations) in a fast, controllable 2-layer
Top-K MoE model with RMSNorm, residual connections, Capped-ReLU² experts, and exact MXFP4
(E2M1, block_size=32 along the contiguous input reduction axis) quantization.

Key architectural physics proven here:
  - In standard `[out_features, in_features]` GEMM layout with MXFP4 block size 32 along `in`:
      * `w1` has shape `[d_ff_expert, d_model]` -> each 32-element block lives INSIDE a single
        neuron row `j`, so even tiny decayed `w1[j]` rows get their own E8M0 block scale ->
        ZERO exact-zero `w1` rows!
      * `w2` has shape `[d_model, d_ff_expert]` -> each 32-element block spans 32 DIFFERENT
        neurons `j..j+31` sharing ONE E8M0 block scale! Once cumulative AdamW weight decay
        `I = sum(lr_t * wd)` crosses the MXFP4 E2M1 dynamic-range threshold (~ln(12..24) ≈
        2.5..3.2, matching real LLM pretraining's I ≈ 5..15), dormant/redundant neurons decay
        below `0.25 * block_scale` and quantize to EXACT `±0.0` (preserving their 50/50 random
        IEEE-754 sign bit!) across every row of `d_model`!
  - E8M0-Ceiling-Safe Dead-`w2` Re-Quantization:
      * When compiling a new skill into a dead `w2` column `j`, clamping `|w2[r, j]| <= 6.0 *
        existing_E8M0_scale[r, j // 32]` guarantees the shared block exponent `exp` CANNOT
        increase. Re-quantizing the entire model back to native MXFP4 then leaves ALL 31 frozen
        neighbor weights in the SAME 32-neuron MXFP4 block 100% bit-exact!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.models.capped_relu2 import RMSNorm, capped_relu2


# Exact FP4 E2M1 positive representable grid: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
_FP4_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


@torch.no_grad()
def mxfp4_block_scales(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Compute exact shared E8M0 power-of-2 scales `[..., in_dim // block_size, 1]` along last dim."""
    orig_shape = weight.shape
    in_dim = orig_shape[-1]
    assert in_dim % block_size == 0, f"Last dim {in_dim} must be divisible by block_size={block_size}"
    w = weight.detach().to(torch.float32).reshape(*orig_shape[:-1], in_dim // block_size, block_size)
    amax = w.abs().amax(dim=-1, keepdim=True)
    exp = torch.where(
        amax > 0.0,
        torch.ceil(torch.log2((amax / 6.0).clamp(min=1e-38))),
        torch.zeros_like(amax),
    )
    return torch.pow(2.0, exp)


@torch.no_grad()
def mxfp4_block_ceilings(
    weight: torch.Tensor, block_size: int = 32, empty_block_ceiling: float = 0.5
) -> torch.Tensor:
    """Return per-entry max magnitude `6.0 * existing_E8M0_scale` preserving every block exponent.

    For any nonzero block, `old_amax` satisfies `3.0 * scale < old_amax <= 6.0 * scale`.
    Writing a new value with `|w_new| <= 6.0 * scale` into a dead column inside that block
    guarantees `new_amax in [old_amax, 6.0 * scale]`, so the E8M0 exponent is IDENTICAL and
    all 31 frozen neighbor weights in the block stay 100% bit-exact under MXFP4 re-quantization!
    """
    orig_shape = weight.shape
    in_dim = orig_shape[-1]
    w = weight.detach().to(torch.float32).reshape(*orig_shape[:-1], in_dim // block_size, block_size)
    amax = w.abs().amax(dim=-1, keepdim=True)
    scales = mxfp4_block_scales(weight, block_size=block_size)
    ceilings = torch.where(amax > 0.0, 6.0 * scales, torch.full_like(scales, empty_block_ceiling))
    return ceilings.expand_as(w).reshape(orig_shape).to(weight.dtype)


@torch.no_grad()
def quantize_mxfp4_e2m1(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact MXFP4 (E2M1 + shared E8M0 power-of-2 scale per `block_size` along last dim).

    Crucially preserves IEEE-754 sign bit on underflowed zeros (`+0.0` vs `-0.0`) via
    `torch.copysign`, matching real hardware FP4 E2M1 conversion semantics!
    """
    orig_shape = weight.shape
    in_dim = orig_shape[-1]
    assert in_dim % block_size == 0, f"Last dim {in_dim} must be divisible by block_size={block_size}"

    w = weight.detach().to(torch.float32).reshape(-1, in_dim // block_size, block_size)
    grid = _FP4_E2M1_POS.to(w.device)

    amax = w.abs().amax(dim=-1, keepdim=True)
    exp = torch.where(
        amax > 0.0,
        torch.ceil(torch.log2((amax / 6.0).clamp(min=1e-38))),
        torch.zeros_like(amax),
    )
    scale = torch.pow(2.0, exp)

    w_scaled = w.abs() / scale.clamp(min=1e-38)
    diffs = (w_scaled.unsqueeze(-1) - grid).abs()
    nearest_idx = diffs.argmin(dim=-1)
    q_mag = grid[nearest_idx] * scale

    q = torch.copysign(q_mag, w)
    return q.reshape(orig_shape).to(weight.dtype)


@torch.no_grad()
def quantize_mxfp4_e2m1_with_fixed_scales(
    vals: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Quantize tensor `vals` onto the exact E2M1 grid for pre-determined E8M0 `scales`."""
    v = vals.detach().to(torch.float32)
    s = scales.detach().to(torch.float32).clamp(min=1e-38)
    grid = _FP4_E2M1_POS.to(v.device)
    v_scaled = v.abs() / s
    diffs = (v_scaled.unsqueeze(-1) - grid).abs()
    nearest_idx = diffs.argmin(dim=-1)
    q_mag = grid[nearest_idx] * s
    return torch.copysign(q_mag, v).to(vals.dtype)


def ste_quantize_mxfp4_e2m1(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Straight-through estimator (STE) wrapper around `quantize_mxfp4_e2m1`."""
    q = quantize_mxfp4_e2m1(weight.detach(), block_size=block_size)
    return weight + (q - weight).detach()


def ste_quantize_mxfp4_with_fixed_scales(
    vals: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """STE quantization onto exact pre-existing E8M0 block scales (for zero-collateral `w2` edits)."""
    q = quantize_mxfp4_e2m1_with_fixed_scales(vals.detach(), scales)
    return vals + (q - vals).detach()


@torch.no_grad()
def quantize_mxfp4_e2m1_per_column_control(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Counterfactual control: apply MXFP4 blocks along `dim=-2` (per-neuron for `w2`) instead of `dim=-1`."""
    return quantize_mxfp4_e2m1(weight.transpose(-1, -2).contiguous(), block_size=block_size).transpose(
        -1, -2
    ).contiguous()


class MoEExpertBlock(nn.Module):
    """Sparse Top-K MoE feed-forward block with RMSNorm, residual connection, and sorted dispatch."""

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        d_ff_expert: int,
        top_k: int = 2,
        cap: float = 16.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_ff_expert = d_ff_expert
        self.top_k = top_k
        self.cap = cap

        self.norm = RMSNorm(d_model)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Stored in canonical [E, out, in] GEMM layout so MXFP4 blocks along last dim (-1):
        #   w1: [E, d_ff_expert, d_model] -> blocks of 32 along d_model (PER-NEURON scale!)
        #   w2: [E, d_model, d_ff_expert] -> blocks of 32 along d_ff_expert (SHARED across 32 neurons!)
        self.w1 = nn.Parameter(torch.empty(n_experts, d_ff_expert, d_model))
        self.b1 = nn.Parameter(torch.zeros(n_experts, d_ff_expert))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_model, d_ff_expert))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.router.weight, mean=0.0, std=0.08)
        nn.init.kaiming_uniform_(self.w1, a=0.0)
        nn.init.normal_(self.w2, mean=0.0, std=0.05 / (self.d_ff_expert ** 0.5))
        nn.init.zeros_(self.b1)

    def route(self, h_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Top-K expert indices, normalized routing gates, and full router probs."""
        r_logits = self.router(h_norm)
        r_probs = F.softmax(r_logits, dim=-1)
        top_vals, top_idx = torch.topk(r_probs, k=self.top_k, dim=-1)
        top_gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return top_idx, top_gates, r_probs

    def expert_forward(self, h_norm: torch.Tensor, expert_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one specific expert e on h_norm [M, d_model] -> (delta[M, d_model], act[M, d_ff])."""
        pre = F.linear(h_norm, self.w1[expert_id], self.b1[expert_id])
        act = capped_relu2(pre, self.cap)
        out = F.linear(act, self.w2[expert_id])
        return out, act

    def forward_with_details(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass using contiguous sorted-token dispatch, returning (h_out, cache)."""
        h_norm = self.norm(h)
        top_idx, top_gates, r_probs = self.route(h_norm)  # [N, K]
        n = h.shape[0]
        k = self.top_k

        gates = torch.zeros((n, self.n_experts), device=h.device, dtype=h.dtype)
        gates.scatter_(1, top_idx, top_gates)

        # Standard Switch/Mixtral load-balancing aux loss: E * sum_e (f_e * P_e)
        freq = (gates > 0).to(h.dtype).mean(dim=0)
        mean_p = r_probs.mean(dim=0)
        aux_loss = float(self.n_experts) * (freq * mean_p).sum()

        # Contiguous sorted-token permutation dispatch (standard MegaBlocks/vLLM pattern)
        flat_e = top_idx.reshape(-1)
        flat_g = top_gates.reshape(-1)
        tok_idx = torch.arange(n, device=h.device).unsqueeze(1).expand(n, k).reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[order]
        g_sorted = flat_g[order]
        tok_sorted = tok_idx[order]
        h_sorted = h_norm.index_select(0, tok_sorted)

        counts = torch.bincount(e_sorted, minlength=self.n_experts).tolist()
        out_chunks: list[torch.Tensor] = []
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            h_e = h_sorted[offset : offset + cnt]
            out_e, _ = self.expert_forward(h_e, e)
            out_chunks.append(out_e * g_sorted[offset : offset + cnt].unsqueeze(-1))
            offset += cnt

        out_sorted = torch.cat(out_chunks, dim=0)
        delta = torch.zeros_like(h)
        delta.index_add_(0, tok_sorted, out_sorted)
        h_out = h + delta

        return h_out, {
            "h_in": h,
            "h_norm": h_norm,
            "top_idx": top_idx,
            "top_gates": top_gates,
            "gates": gates,
            "delta": delta,
            "aux_loss": aux_loss,
        }


class MoELabRat(nn.Module):
    """2-layer Sparse Top-K MoE classifier for Stage 3 dead-`w2` forensics & weight-space compilation."""

    def __init__(
        self,
        in_dim: int = 16,
        d_model: int = 64,
        n_experts: int = 16,
        d_ff_expert: int = 64,
        top_k: int = 2,
        out_dim: int = 8,
        cap: float = 16.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_ff_expert = d_ff_expert
        self.top_k = top_k
        self.out_dim = out_dim

        self.embed = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                MoEExpertBlock(d_model, n_experts, d_ff_expert, top_k=top_k, cap=cap),
                MoEExpertBlock(d_model, n_experts, d_ff_expert, top_k=top_k, cap=cap),
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        h = self.embed(x)
        block_caches = []
        aux_total = h.new_tensor(0.0)
        for blk in self.blocks:
            h, bc = blk.forward_with_details(h)
            block_caches.append(bc)
            aux_total = aux_total + bc["aux_loss"]
        logits = self.head(self.final_norm(h))
        return logits, {
            "h0": block_caches[0]["h_in"],
            "blocks": block_caches,
            "h_final": h,
            "aux_loss": aux_total / len(self.blocks),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(x)
        return logits

    @torch.no_grad()
    def apply_mxfp4_quantization_(self, block_size: int = 32) -> None:
        """Apply exact MXFP4 E2M1 block quantization to all expert `w1` and `w2` matrices in-place."""
        for blk in self.blocks:
            blk.w1.data.copy_(quantize_mxfp4_e2m1(blk.w1.data, block_size=block_size))
            blk.w2.data.copy_(quantize_mxfp4_e2m1(blk.w2.data, block_size=block_size))


def count_moe_params(model: MoELabRat) -> int:
    return sum(p.numel() for p in model.parameters())


def moe_full_fwd_macs_per_sample(model: MoELabRat) -> float:
    """Exact active forward MACs per sample for Sparse Top-K MoELabRat."""
    macs = model.in_dim * model.d_model  # embed
    for blk in model.blocks:
        macs += blk.d_model * blk.n_experts  # router
        macs += blk.top_k * (2 * blk.d_model * blk.d_ff_expert)  # K active experts (w1 + w2)
    macs += model.d_model * model.out_dim  # head
    return float(macs)


@dataclass(frozen=True)
class MoEDeadW2Audit:
    total_neurons: int
    dead_w2_exact_zero: int
    dead_w1_exact_zero: int
    dead_w2_frac: float
    pos_zero_frac: float          # Fraction of exact-zero w2 entries that are IEEE +0.0 (expect ~0.50!)
    neg_zero_frac: float          # Fraction of exact-zero w2 entries that are IEEE -0.0 (expect ~0.50!)
    per_layer_dead_frac: tuple[float, ...]
    per_expert_min_dead_frac: float
    per_expert_max_dead_frac: float
    dead_indices_by_layer_expert: list[list[list[int]]]


@torch.no_grad()
def audit_dead_w2_neurons(model: MoELabRat) -> MoEDeadW2Audit:
    """Forensic audit reproducing the exact `jesdga95/basalt#3690` checks on MoELabRat."""
    total_neurons = 0
    dead_w2_total = 0
    dead_w1_total = 0
    pos_zeros = 0
    neg_zeros = 0
    per_layer_fracs: list[float] = []
    expert_fracs: list[float] = []
    dead_idx_map: list[list[list[int]]] = []

    for blk in model.blocks:
        w2 = blk.w2.detach().cpu()
        w1 = blk.w1.detach().cpu()
        e_cnt, _d_m, d_ff = w2.shape
        layer_dead_w2 = 0
        layer_map: list[list[int]] = []

        for e in range(e_cnt):
            col_zero = w2[e].abs().amax(dim=0) == 0.0
            row_zero = w1[e].abs().amax(dim=1) == 0.0
            dead_cols = torch.nonzero(col_zero, as_tuple=False).squeeze(-1).tolist()
            n_dw2 = len(dead_cols)
            n_dw1 = int(row_zero.sum().item())

            total_neurons += d_ff
            dead_w2_total += n_dw2
            dead_w1_total += n_dw1
            layer_dead_w2 += n_dw2
            expert_fracs.append(n_dw2 / d_ff)
            layer_map.append(dead_cols)

            if n_dw2 > 0:
                dead_vals = w2[e, :, dead_cols].contiguous()
                bits = dead_vals.view(torch.int32)
                neg_z = int((bits < 0).sum().item())
                pos_z = int((bits >= 0).sum().item())
                neg_zeros += neg_z
                pos_zeros += pos_z

        per_layer_fracs.append(layer_dead_w2 / (e_cnt * d_ff))
        dead_idx_map.append(layer_map)

    tot_z = pos_zeros + neg_zeros
    return MoEDeadW2Audit(
        total_neurons=total_neurons,
        dead_w2_exact_zero=dead_w2_total,
        dead_w1_exact_zero=dead_w1_total,
        dead_w2_frac=dead_w2_total / max(1, total_neurons),
        pos_zero_frac=(pos_zeros / tot_z) if tot_z > 0 else 0.0,
        neg_zero_frac=(neg_zeros / tot_z) if tot_z > 0 else 0.0,
        per_layer_dead_frac=tuple(per_layer_fracs),
        per_expert_min_dead_frac=min(expert_fracs) if expert_fracs else 0.0,
        per_expert_max_dead_frac=max(expert_fracs) if expert_fracs else 0.0,
        dead_indices_by_layer_expert=dead_idx_map,
    )


def train_moe_lab_rat(
    model: MoELabRat,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    task: str = "multilabel",
    steps: int = 1500,
    batch_size: int = 256,
    lr: float = 4e-3,
    weight_decay: float = 1.8,
    aux_weight: float = 0.005,
    z_loss_weight: float = 3e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Train MoELabRat with standard LLM AdamW param groups (WD on 2D/3D weights, NO WD on biases/norms).

    Note on `weight_decay`: Real LLM pretraining runs (e.g. 250k steps at avg lr=2e-4, wd=0.1)
    accumulate dimensionless weight-decay exposure `I = sum(lr_t * wd) ~ 5.0..12.0` e-folds.
    With `steps=1500, lr=4e-3 (cosine avg ~2.1e-3), weight_decay=1.6`, `I ≈ 5.0`, faithfully
    reproducing the exact pretraining weight-decay regime in ~10 seconds on CPU!
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    expert_decay_params = []
    light_decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or name.endswith("b1") or "norm" in name or "bias" in name:
            no_decay_params.append(p)
        elif "blocks." in name and (name.endswith(".w1") or name.endswith(".w2")):
            expert_decay_params.append(p)
        else:
            # Standard LLM practice: do NOT collapse token embeddings / lm_head / router
            # with aggressive FFN weight decay!
            light_decay_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": expert_decay_params, "weight_decay": weight_decay},
            {"params": light_decay_params, "weight_decay": min(0.15, weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n = x_train.shape[0]
    wd_integral = 0.0
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen)
        logits, cache = model.forward_with_cache(x_train[idx])
        if task == "multilabel":
            task_loss = F.binary_cross_entropy_with_logits(logits, y_train[idx])
        else:
            task_loss = F.cross_entropy(logits, y_train[idx])
        loss = task_loss + aux_weight * cache["aux_loss"]
        if z_loss_weight > 0.0:
            loss = loss + z_loss_weight * logits.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        wd_integral += float(opt.param_groups[0]["lr"]) * weight_decay
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        tr_logits = model(x_train[:2048])
        if task == "multilabel":
            val_acc = float(((val_logits > 0.0).to(torch.float32) == y_val).to(torch.float32).mean().item())
            tr_acc = float(((tr_logits > 0.0).to(torch.float32) == y_train[:2048]).to(torch.float32).mean().item())
        else:
            val_acc = float((val_logits.argmax(dim=-1) == y_val).to(torch.float32).mean().item())
            tr_acc = float((tr_logits.argmax(dim=-1) == y_train[:2048]).to(torch.float32).mean().item())
    return {"train_acc": tr_acc, "val_acc": val_acc, "wd_integral": wd_integral}
