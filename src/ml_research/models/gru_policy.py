"""RLG3-Style Recurrent GRU Policy (Stage 2A Lab Rat #2).

Mirrors 274bot's `pve_general_gru.rlg` (`RLG3`) architecture:
    obs_t -> enc_fc -> LayerNorm -> Tanh -> GRUCell(H) -> actor_fc -> LayerNorm -> Tanh -> head

Unlike Capped-ReLU^2 MLPs, `LayerNorm + Tanh` has NO exact-zero dead cutoff, and the GRU
carries hidden state recurrently across all T ticks. Exposes clean hooks for:
  - Full temporal activation caching
  - Multi-tick neuron-mask and orthonormal-subspace causal circuit patching (100% GRU cut-set!)
  - Dormant / low-variance GRU & actor unit auditing (with opposite-sign pair discovery for
    LayerNorm-preserving anti-symmetric weight-space compilation).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.worlds.temporal_world import TemporalCombatWorld


@dataclass(frozen=True)
class GruConfig:
    name: str
    input_dim: int = 12
    hidden_dim: int = 128
    output_dim: int = 6
    lr: float = 3e-3
    weight_decay: float = 0.05
    h_l1_coeff: float = 2e-3
    train_steps: int = 2000
    batch_size: int = 128
    seed: int = 42


@dataclass(frozen=True)
class GruDormancyAudit:
    hidden_dim: int
    dormant_gru_units: int  # std(h_j) < 0.05
    near_zero_gru_units: int  # max(|h_j|) < 0.05
    low_var_actor_units: int  # std(actor_pre_j) < 0.15
    median_gru_std: float
    min_gru_std: float


class RLG3StyleGRU(nn.Module):
    """Pure PyTorch mirror of 274bot RLG3: enc(LN+Tanh) -> GRUCell -> actor(LN+Tanh) -> head."""

    def __init__(self, cfg: GruConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.enc_fc = nn.Linear(cfg.input_dim, h)
        self.enc_ln = nn.LayerNorm(h)
        self.gru = nn.GRUCell(h, h)
        self.actor_fc = nn.Linear(h, h)
        self.actor_ln = nn.LayerNorm(h)
        self.head = nn.Linear(h, cfg.output_dim)

    @property
    def hidden_dim(self) -> int:
        return self.cfg.hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(x)
        return logits

    def forward_with_cache(
        self, x: torch.Tensor, retain_grad: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run [B, T, D_in] and return logits [B, T, K] plus full temporal caches."""
        bsz, seq_len, _ = x.shape
        enc_pre = self.enc_fc(x)
        enc = torch.tanh(self.enc_ln(enc_pre))

        h = torch.zeros((bsz, self.hidden_dim), device=x.device, dtype=x.dtype)
        h_list: list[torch.Tensor] = []
        for t in range(seq_len):
            h = self.gru(enc[:, t], h)
            if retain_grad:
                h.retain_grad()
            h_list.append(h)

        gru_h = torch.stack(h_list, dim=1)  # [B, T, H]
        if retain_grad:
            gru_h.retain_grad()
        actor_pre = self.actor_fc(gru_h)
        actor = torch.tanh(self.actor_ln(actor_pre))
        logits = self.head(actor)

        return logits, {
            "enc_pre": enc_pre,
            "enc": enc,
            "gru_h": gru_h,
            "actor_pre": actor_pre,
            "actor": actor,
        }

    def forward_circuit_gru(
        self,
        x_clean: torch.Tensor,
        fallback_gru_h: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-tick causal circuit patching on GRU units (100% cut-set between enc & actor).

        At every tick t, units with keep_mask=1 update live from (enc_clean_t, h_used_{t-1}),
        while units with keep_mask=0 are clamped to fallback_gru_h[:, t] and feed fallback
        recurrently into tick t+1!
          - keep_mask = all 1s -> exact logits(x_clean)
          - keep_mask = all 0s -> exact logits(x_corrupt)
        """
        bsz, seq_len, _ = x_clean.shape
        enc = torch.tanh(self.enc_ln(self.enc_fc(x_clean)))
        m = keep_mask.to(x_clean.dtype).unsqueeze(0)  # [1, H]

        h = torch.zeros((bsz, self.hidden_dim), device=x_clean.device, dtype=x_clean.dtype)
        h_list: list[torch.Tensor] = []
        for t in range(seq_len):
            h_live = self.gru(enc[:, t], h)
            h = fallback_gru_h[:, t] * (1.0 - m) + h_live * m
            h_list.append(h)

        gru_h = torch.stack(h_list, dim=1)
        actor = torch.tanh(self.actor_ln(self.actor_fc(gru_h)))
        return self.head(actor)

    def forward_circuit_gru_subspace(
        self,
        x_clean: torch.Tensor,
        fallback_gru_h: torch.Tensor,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-tick orthonormal-subspace circuit patching on GRU hidden state ([H, r])."""
        bsz, seq_len, _ = x_clean.shape
        enc = torch.tanh(self.enc_ln(self.enc_fc(x_clean)))

        h = torch.zeros((bsz, self.hidden_dim), device=x_clean.device, dtype=x_clean.dtype)
        h_list: list[torch.Tensor] = []
        for t in range(seq_len):
            h_live = self.gru(enc[:, t], h)
            fb = fallback_gru_h[:, t]
            if basis.shape[1] == 0:
                h = fb
            else:
                delta = h_live - fb
                h = fb + (delta @ basis) @ basis.transpose(-1, -2)
            h_list.append(h)

        gru_h = torch.stack(h_list, dim=1)
        actor = torch.tanh(self.actor_ln(self.actor_fc(gru_h)))
        return self.head(actor)

    def forward_ablate_gru_subspace(
        self,
        x: torch.Tensor,
        mean_gru_h: torch.Tensor,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-ablate ONLY subspace `basis` ([H, r]) inside the GRU across every tick t."""
        bsz, seq_len, _ = x.shape
        enc = torch.tanh(self.enc_ln(self.enc_fc(x)))

        h = torch.zeros((bsz, self.hidden_dim), device=x.device, dtype=x.dtype)
        h_list: list[torch.Tensor] = []
        for t in range(seq_len):
            h_live = self.gru(enc[:, t], h)
            if basis.shape[1] > 0:
                centered = h_live - mean_gru_h
                h = h_live - (centered @ basis) @ basis.transpose(-1, -2)
            else:
                h = h_live
            h_list.append(h)

        gru_h = torch.stack(h_list, dim=1)
        actor = torch.tanh(self.actor_ln(self.actor_fc(gru_h)))
        return self.head(actor)

    @torch.no_grad()
    def audit_dormancy(self, x_probe: torch.Tensor) -> GruDormancyAudit:
        _, cache = self.forward_with_cache(x_probe)
        gh = cache["gru_h"].reshape(-1, self.hidden_dim)
        ap = cache["actor_pre"].reshape(-1, self.hidden_dim)
        g_std = gh.std(dim=0)
        g_max = gh.abs().amax(dim=0)
        a_std = ap.std(dim=0)
        return GruDormancyAudit(
            hidden_dim=self.hidden_dim,
            dormant_gru_units=int((g_std < 0.05).sum().item()),
            near_zero_gru_units=int((g_max < 0.05).sum().item()),
            low_var_actor_units=int((a_std < 0.15).sum().item()),
            median_gru_std=float(g_std.median().item()),
            min_gru_std=float(g_std.min().item()),
        )


def train_gru_lab_rat(
    world: TemporalCombatWorld,
    cfg: GruConfig,
    device: torch.device | str = "cpu",
) -> tuple[RLG3StyleGRU, dict[str, float]]:
    """Train RLG3StyleGRU via full-episode BPTT on all 6 reactive + temporal combat rules."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = RLG3StyleGRU(cfg).to(device)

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
        x, y = world.sample_episodes(cfg.batch_size, generator=gen, device=device)
        logits, cache = model.forward_with_cache(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if cfg.h_l1_coeff > 0.0:
            # Gentle temporal variance/L1 sparsity encourages clean dormant GRU slots!
            loss = loss + cfg.h_l1_coeff * cache["gru_h"].abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    eval_gen = torch.Generator().manual_seed(cfg.seed + 99_999)
    with torch.no_grad():
        x_val, y_val = world.sample_episodes(512, generator=eval_gen, device=device)
        val_logits = model(x_val)
        val_loss = float(F.binary_cross_entropy_with_logits(val_logits, y_val).item())
        preds = (val_logits > 0.0).to(torch.float32)
        per_rule_acc = (preds == y_val).to(torch.float32).mean(dim=(0, 1))

    metrics = {
        "val_loss": val_loss,
        "mean_acc": float(per_rule_acc.mean().item()),
        "min_rule_acc": float(per_rule_acc.min().item()),
    }
    for r, acc in zip(world.base_rules, per_rule_acc.tolist()):
        metrics[f"acc/{r.name}"] = acc
    return model, metrics
