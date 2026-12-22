"""Residual Capped-ReLU^2 + RMSNorm MLP (Lab Rat #1).

Mirrors Mistral 5's gateless MoE expert FFN nonlinearity:
    h = max(0, cap * tanh(W1(RMSNorm(x)) / cap))^2
    out = x + W2(h)
with explicit hooks for activation caching, neuron-level patching, subspace patching,
and dead-neuron + simulated MXFP4 block-zeroing audits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.worlds.multi_rule import MultiRuleWorld


def capped_relu2(z: torch.Tensor, cap: float = 16.0) -> torch.Tensor:
    return torch.clamp(cap * torch.tanh(z / cap), min=0.0).square()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CappedReLU2Block(nn.Module):
    def __init__(
        self, d_model: int, d_ff: int, cap: float = 16.0, residual: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.cap = cap
        self.residual = residual
        self.norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=True)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def pre_and_act(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.w1(self.norm(x))
        a = capped_relu2(z, self.cap)
        return z, a

    def forward(
        self,
        x: torch.Tensor,
        fallback_a: torch.Tensor | None = None,
        keep_mask: torch.Tensor | None = None,
        subspace_basis: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run block, optionally keeping only a circuit subset/subspace live.

        When fallback_a is supplied:
          - keep_mask=1 keeps live activation a; keep_mask=0 clamps to fallback_a.
          - subspace_basis V ([d_ff, r]) keeps only the V-projection of (a - fallback_a).
        """
        _, a = self.pre_and_act(x)
        a_used = a
        if fallback_a is not None:
            if keep_mask is not None:
                m = keep_mask.to(a.dtype)
                a_used = fallback_a * (1.0 - m) + a * m
            elif subspace_basis is not None:
                if subspace_basis.shape[1] == 0:
                    a_used = fallback_a
                else:
                    delta = a - fallback_a
                    proj = (delta @ subspace_basis) @ subspace_basis.transpose(-1, -2)
                    a_used = fallback_a + proj
            else:
                a_used = fallback_a
        out = self.w2(a_used)
        if self.residual:
            out = x + out
        return out, a_used


@dataclass(frozen=True)
class ModelConfig:
    name: str
    input_dim: int = 16
    output_dim: int = 12
    d_model: int = 48
    d_ff: int = 256
    n_layers: int = 2
    cap: float = 16.0
    lr: float = 3e-3
    weight_decay: float = 0.05
    l1_act_coeff: float = 0.0
    train_steps: int = 2500
    batch_size: int = 512
    seed: int = 42


@dataclass(frozen=True)
class DeadNeuronAudit:
    total_neurons: int
    exact_act_dead: int
    near_act_dead: int
    w2_small_norm: int
    mxfp4_zeroed_w2_cols: int
    per_layer_exact_dead: tuple[int, ...]
    per_layer_mxfp4_zeroed: tuple[int, ...]


class CappedReLU2MLP(nn.Module):
    """Residual Capped-ReLU^2 MLP where Block 0 has no skip so FFN is a 100% causal cut-set.

    Block 0 maps embed(x) -> W2_0(a_0) (no residual bypass around Layer 0).
    Blocks 1..L-1 are standard Transformer-style residual FFN blocks: h <- h + W2_l(a_l).
    Consequently, clamping all FFN activations to corrupt_cache yields exact logits(x_corrupt),
    and keeping all FFN activations live yields exact logits(x_clean).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.input_dim, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                CappedReLU2Block(
                    cfg.d_model, cfg.d_ff, cap=cfg.cap, residual=(layer_idx > 0)
                )
                for layer_idx in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.output_dim)

    @property
    def total_ffn_neurons(self) -> int:
        return self.cfg.n_layers * self.cfg.d_ff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(x)
        return logits

    def forward_with_cache(
        self, x: torch.Tensor, retain_grad: bool = False
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        h = self.embed(x)
        ffn_acts: list[torch.Tensor] = []
        resids: list[torch.Tensor] = [h]
        for block in self.blocks:
            h, a = block(h)
            if retain_grad:
                a.retain_grad()
            ffn_acts.append(a)
            resids.append(h)
        logits = self.head(self.final_norm(h))
        return logits, {"ffn": ffn_acts, "resid": resids}

    def forward_circuit_ffn(
        self,
        x: torch.Tensor,
        fallback_ffn: list[torch.Tensor],
        flat_keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run x keeping only neurons with flat_keep_mask=1 live; clamp others to fallback_ffn."""
        h = self.embed(x)
        d_ff = self.cfg.d_ff
        for layer_idx, block in enumerate(self.blocks):
            layer_mask = flat_keep_mask[layer_idx * d_ff : (layer_idx + 1) * d_ff]
            h, _ = block(h, fallback_a=fallback_ffn[layer_idx], keep_mask=layer_mask)
        return self.head(self.final_norm(h))

    def forward_circuit_subspace(
        self,
        x: torch.Tensor,
        fallback_ffn: list[torch.Tensor],
        bases_per_layer: list[torch.Tensor],
    ) -> torch.Tensor:
        """Run x keeping only orthonormal subspaces V_l ([d_ff, r_l]) of (a - fallback_ffn) live."""
        h = self.embed(x)
        for layer_idx, block in enumerate(self.blocks):
            h, _ = block(
                h,
                fallback_a=fallback_ffn[layer_idx],
                subspace_basis=bases_per_layer[layer_idx],
            )
        return self.head(self.final_norm(h))

    def forward_ablate_subspace(
        self,
        x: torch.Tensor,
        mean_ffn: list[torch.Tensor],
        bases_per_layer: list[torch.Tensor],
    ) -> torch.Tensor:
        """Mean-ablate ONLY the subspace V_l on fresh inputs: a <- a - ((a - mean) V) V^T."""
        h = self.embed(x)
        for layer_idx, block in enumerate(self.blocks):
            _, a = block.pre_and_act(h)
            basis = bases_per_layer[layer_idx]
            if basis.shape[1] > 0:
                centered = a - mean_ffn[layer_idx]
                a = a - (centered @ basis) @ basis.transpose(-1, -2)
            out = block.w2(a)
            h = (h + out) if block.residual else out
        return self.head(self.final_norm(h))

    @torch.no_grad()
    def audit_dead_neurons(
        self, x_probe: torch.Tensor, block_size: int = 32
    ) -> DeadNeuronAudit:
        """Audit exact-dead activations, tiny w2 columns, and simulated MXFP4 E2M1 zeroing.

        In MXFP4 E2M1 (values 0, 0.5, 1, 1.5, 2, 3, 4, 6), each row of w2 [d_model, d_ff]
        uses one shared scale per 32 columns: anything with |w| < (0.25 / 6.0) * block_max
        rounds to exact +-0.0. A neuron column is MXFP4-dead iff every row rounds to 0.
        """
        _, cache = self.forward_with_cache(x_probe)
        exact_dead_list: list[int] = []
        mxfp4_dead_list: list[int] = []
        near_dead = 0
        w2_small = 0

        for block, a in zip(self.blocks, cache["ffn"]):
            max_act = a.amax(dim=0)
            exact_dead_list.append(int((max_act == 0.0).sum().item()))
            near_dead += int((max_act < 1e-4).sum().item())

            w2 = block.w2.weight.detach()  # [d_model, d_ff]
            col_norms = w2.norm(dim=0)
            med_norm = float(col_norms.median().item()) + 1e-12
            w2_small += int((col_norms < 1e-2 * med_norm).sum().item())

            # Simulate MXFP4 E2M1 row-wise 32-column block quantization.
            d_model, d_ff = w2.shape
            if d_ff >= block_size and d_ff % block_size == 0:
                w_abs = w2.abs().view(d_model, d_ff // block_size, block_size)
                bmax = w_abs.amax(dim=-1, keepdim=True)
                # Under E2M1 nearest rounding, values below 0.25 / 6.0 of block max map to +-0.0
                zeroed = (w_abs < (0.25 / 6.0) * bmax) | (bmax == 0.0)
                col_all_zero = zeroed.view(d_model, d_ff).all(dim=0)
                mxfp4_dead_list.append(int(col_all_zero.sum().item()))
            else:
                mxfp4_dead_list.append(0)

        return DeadNeuronAudit(
            total_neurons=self.total_ffn_neurons,
            exact_act_dead=sum(exact_dead_list),
            near_act_dead=near_dead,
            w2_small_norm=w2_small,
            mxfp4_zeroed_w2_cols=sum(mxfp4_dead_list),
            per_layer_exact_dead=tuple(exact_dead_list),
            per_layer_mxfp4_zeroed=tuple(mxfp4_dead_list),
        )


def train_lab_rat(
    world: MultiRuleWorld,
    cfg: ModelConfig,
    device: torch.device | str = "cpu",
) -> tuple[CappedReLU2MLP, dict[str, float]]:
    """Train a CappedReLU2MLP to high accuracy on all rules in the synthetic world."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = CappedReLU2MLP(cfg).to(device)
    # Standard LLM AdamW param groups: apply weight decay to 2D weight matrices only,
    # never to biases or RMSNorm scales (so dead ReLU^2 units can genuinely keep negative bias
    # while their unused w2 columns decay toward zero!).
    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train_steps, eta_min=cfg.lr * 0.05
    )

    model.train()
    for _ in range(cfg.train_steps):
        x, y = world.sample(cfg.batch_size, generator=gen, device=device)
        logits, cache = model.forward_with_cache(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if cfg.l1_act_coeff > 0.0:
            act_l1 = sum(a.abs().mean() for a in cache["ffn"]) / len(cache["ffn"])
            loss = loss + cfg.l1_act_coeff * act_l1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    eval_gen = torch.Generator().manual_seed(cfg.seed + 99_999)
    with torch.no_grad():
        x_val, y_val = world.sample(8192, generator=eval_gen, device=device)
        val_logits = model(x_val)
        val_loss = float(F.binary_cross_entropy_with_logits(val_logits, y_val).item())
        preds = (val_logits > 0.0).to(torch.float32)
        per_rule_acc = (preds == y_val).to(torch.float32).mean(dim=0)

    metrics = {
        "val_loss": val_loss,
        "mean_acc": float(per_rule_acc.mean().item()),
        "min_rule_acc": float(per_rule_acc.min().item()),
    }
    for r, acc in zip(world.rules, per_rule_acc.tolist()):
        metrics[f"acc/{r.name}"] = acc
    return model, metrics
