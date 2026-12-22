"""Bit-exact PyTorch loader & exporter for 274bot RLG3 (ObsV3, 51-logit) GRU checkpoints.

Exact binary format (2,806,240 bytes for H=256, obs_f32=288, 701,556 f32 params):
  - Header (16 B): b"RLG3", version=1u32, hidden_dim=256u32, obs_f32_len=288u32
  - item_emb: [16, 4]
  - enc_fc:   weight [H, 625], bias [H]
  - enc_ln:   weight [H], bias [H]  (eps=1e-5, followed by tanh)
  - gru:      weight_ih [3H, H], weight_hh [3H, H], bias_ih [3H], bias_hh [3H] (r, z, n order)
  - actor:    fc0 [H, H] + bias [H], ln0 [H] + bias [H] (eps=1e-5, tanh), out [51, H] + bias [51]
  - critic:   fc0 [H, H] + bias [H], ln0 [H] + bias [H], out [1, H] + bias [1]

Supports bit-exact round-trip load -> export (`to_bytes() == original_bytes`) and exposes
the same caching / temporal circuit patching API as our controlled Lab Rat #2 GRU.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

RLG3_MAGIC = b"RLG3"
RLG3_VERSION = 1
RLG3_HEADER_LEN = 16
OBS_V3_F32_LEN = 288
ITEM_CLASSES = 16
ITEM_EMB_DIM = 4
BACKPACK_SLOTS = 28
WALK_GRID_LEN = 225
RLG3_INPUT_DIM = OBS_V3_F32_LEN + BACKPACK_SLOTS * ITEM_EMB_DIM + WALK_GRID_LEN  # 625
RLG3_ACTION_DIM = 51
ACTION_HEAD_RANGES: tuple[tuple[int, int], ...] = (
    (0, 18),   # move_op
    (18, 23),  # consume_op (18=none, 19=eat, 20=combo, 21=ppot, 22=boost/cure)
    (23, 30),  # pray_op (23=none, 24=melee, 25=range, 26=mage, 27=off, 28=item, 29=offense)
    (30, 35),  # equip_op
    (35, 51),  # combat_op (40..46=attack npc 0..5)
)


class RLG3Policy(nn.Module):
    """PyTorch mirror of 274bot's pure-Rust RLG3 GruPolicy with exact binary round-trip."""

    def __init__(self, hidden_dim: int = 256, obs_f32_len: int = OBS_V3_F32_LEN):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.obs_f32_len = obs_f32_len
        self.input_dim = obs_f32_len + BACKPACK_SLOTS * ITEM_EMB_DIM + WALK_GRID_LEN
        self.action_dim = RLG3_ACTION_DIM

        self.item_emb = nn.Parameter(torch.zeros(ITEM_CLASSES, ITEM_EMB_DIM))
        self.enc_fc = nn.Linear(self.input_dim, hidden_dim)
        self.enc_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        self.actor_fc = nn.Linear(hidden_dim, hidden_dim)
        self.actor_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.head = nn.Linear(hidden_dim, RLG3_ACTION_DIM)

        self.critic_fc = nn.Linear(hidden_dim, hidden_dim)
        self.critic_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.critic_out = nn.Linear(hidden_dim, 1)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "RLG3Policy":
        if len(raw) < RLG3_HEADER_LEN or raw[:4] != RLG3_MAGIC:
            raise ValueError(f"Invalid RLG3 header: {raw[:4]!r} (len={len(raw)})")
        version, hidden_dim, obs_f32_len = struct.unpack("<3I", raw[4:16])
        if version != RLG3_VERSION or obs_f32_len != OBS_V3_F32_LEN:
            raise ValueError(
                f"Unsupported RLG3 version={version}, obs_f32_len={obs_f32_len}"
            )
        model = cls(hidden_dim=hidden_dim, obs_f32_len=obs_f32_len)
        vals = np.frombuffer(raw, dtype="<f4", offset=RLG3_HEADER_LEN)
        pos = 0

        def _take(shape: tuple[int, ...]) -> torch.Tensor:
            nonlocal pos
            n = int(np.prod(shape))
            chunk = vals[pos : pos + n]
            if chunk.size != n:
                raise ValueError(f"Truncated RLG3 payload at float {pos} (need {n})")
            pos += n
            return torch.from_numpy(chunk.copy()).view(*shape)

        h = hidden_dim
        in_d = model.input_dim
        with torch.no_grad():
            model.item_emb.copy_(_take((ITEM_CLASSES, ITEM_EMB_DIM)))
            model.enc_fc.weight.copy_(_take((h, in_d)))
            model.enc_fc.bias.copy_(_take((h,)))
            model.enc_ln.weight.copy_(_take((h,)))
            model.enc_ln.bias.copy_(_take((h,)))

            model.gru.weight_ih.copy_(_take((3 * h, h)))
            model.gru.weight_hh.copy_(_take((3 * h, h)))
            model.gru.bias_ih.copy_(_take((3 * h,)))
            model.gru.bias_hh.copy_(_take((3 * h,)))

            model.actor_fc.weight.copy_(_take((h, h)))
            model.actor_fc.bias.copy_(_take((h,)))
            model.actor_ln.weight.copy_(_take((h,)))
            model.actor_ln.bias.copy_(_take((h,)))
            model.head.weight.copy_(_take((RLG3_ACTION_DIM, h)))
            model.head.bias.copy_(_take((RLG3_ACTION_DIM,)))

            model.critic_fc.weight.copy_(_take((h, h)))
            model.critic_fc.bias.copy_(_take((h,)))
            model.critic_ln.weight.copy_(_take((h,)))
            model.critic_ln.bias.copy_(_take((h,)))
            model.critic_out.weight.copy_(_take((1, h)))
            model.critic_out.bias.copy_(_take((1,)))

        if pos != vals.size:
            raise ValueError(f"Unconsumed RLG3 floats: consumed {pos}, total {vals.size}")
        model.eval()
        return model

    @classmethod
    def from_file(cls, path: str | Path) -> "RLG3Policy":
        return cls.from_bytes(Path(path).read_bytes())

    def to_bytes(self) -> bytes:
        header = RLG3_MAGIC + struct.pack(
            "<3I", RLG3_VERSION, self.hidden_dim, self.obs_f32_len
        )
        tensors = [
            self.item_emb,
            self.enc_fc.weight,
            self.enc_fc.bias,
            self.enc_ln.weight,
            self.enc_ln.bias,
            self.gru.weight_ih,
            self.gru.weight_hh,
            self.gru.bias_ih,
            self.gru.bias_hh,
            self.actor_fc.weight,
            self.actor_fc.bias,
            self.actor_ln.weight,
            self.actor_ln.bias,
            self.head.weight,
            self.head.bias,
            self.critic_fc.weight,
            self.critic_fc.bias,
            self.critic_ln.weight,
            self.critic_ln.bias,
            self.critic_out.weight,
            self.critic_out.bias,
        ]
        payload = b"".join(
            t.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
            for t in tensors
        )
        return header + payload

    def to_file(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_bytes())

    def encode_features(
        self,
        obs_f32: torch.Tensor,
        inv_tokens: torch.Tensor,
        walk_grid: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the 625-float trunk input [B, T, 625] exactly matching Rust RLG3."""
        # inv_tokens: [B, T, 28] int64 in [0..15] -> emb [B, T, 28, 4] -> [B, T, 112]
        clamped = inv_tokens.clamp(0, ITEM_CLASSES - 1)
        emb = self.item_emb[clamped].reshape(*inv_tokens.shape[:-1], BACKPACK_SLOTS * ITEM_EMB_DIM)
        return torch.cat([obs_f32, emb, walk_grid], dim=-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(feat)
        return logits

    def forward_with_cache(
        self, feat: torch.Tensor, retain_grad: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run pre-concatenated 625-float sequences [B, T, 625] -> logits [B, T, 51] + caches."""
        bsz, seq_len, _ = feat.shape
        enc_pre = self.enc_fc(feat)
        enc = torch.tanh(self.enc_ln(enc_pre))

        h = torch.zeros((bsz, self.hidden_dim), device=feat.device, dtype=feat.dtype)
        hs: list[torch.Tensor] = []
        for t in range(seq_len):
            h = self.gru(enc[:, t], h)
            if retain_grad:
                h.retain_grad()
            hs.append(h)

        gru_h = torch.stack(hs, dim=1)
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
        self, feat_clean: torch.Tensor, fallback_gru_h: torch.Tensor, keep_mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = feat_clean.shape
        enc = torch.tanh(self.enc_ln(self.enc_fc(feat_clean)))
        m = keep_mask.to(feat_clean.dtype).unsqueeze(0)
        h = torch.zeros((bsz, self.hidden_dim), device=feat_clean.device, dtype=feat_clean.dtype)
        hs: list[torch.Tensor] = []
        for t in range(seq_len):
            h_live = self.gru(enc[:, t], h)
            h = fallback_gru_h[:, t] * (1.0 - m) + h_live * m
            hs.append(h)
        gru_h = torch.stack(hs, dim=1)
        return self.head(torch.tanh(self.actor_ln(self.actor_fc(gru_h))))

    def forward_circuit_gru_subspace(
        self, feat_clean: torch.Tensor, fallback_gru_h: torch.Tensor, basis: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = feat_clean.shape
        enc = torch.tanh(self.enc_ln(self.enc_fc(feat_clean)))
        h = torch.zeros((bsz, self.hidden_dim), device=feat_clean.device, dtype=feat_clean.dtype)
        hs: list[torch.Tensor] = []
        for t in range(seq_len):
            h_live = self.gru(enc[:, t], h)
            fb = fallback_gru_h[:, t]
            if basis.shape[1] == 0:
                h = fb
            else:
                delta = h_live - fb
                h = fb + (delta @ basis) @ basis.transpose(-1, -2)
            hs.append(h)
        gru_h = torch.stack(hs, dim=1)
        return self.head(torch.tanh(self.actor_ln(self.actor_fc(gru_h))))
