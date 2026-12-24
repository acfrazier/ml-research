"""Stage 12A: Open-Top Looped Recurrent Core + O(1) Multi-Scale Hash-Engram Side-Table (MLX).

Inspired by @cirnosad's CarbonBrain / Othello unburying discoveries (Dec 2026):
  1. Raw byte-level vocabulary (V = 256) — zero BPE vocabulary table bloat, exact byte-level
     JSON, diff, filepath, and ReAct/tool-call fidelity.
  2. Multi-Scale Causal Hash-Engram Side-Table (~8 MB in FP16 / ~4 MB in INT8):
     Hashes causal byte n-grams (n in {2, 3, 4, 6}) ending at position t via fast vectorized
     polynomial rolling hashes (mod B) into compact learned low-rank projection tables.
     Offloads local lexical/syntactic memorization (`read`, `grep`, `{"path":`, indentation)
     to O(1) lookup memory with ~0 extra FLOPs so the tiny neural core focuses 100% on state
     transitions and multi-turn ReAct structure.
  3. Open-Top Looped Recurrent Core (K shared-weight relaxation ticks, 0% buried readout MLP):
     A single shared-weight causal block (depthwise local conv + ALiBi multi-head attention +
     SwiGLU FFN) iterates K times with lightweight per-tick relaxation gates, tracking
     final-tick torque:
         rho_term = ||s^(K) - s^(K-1)||_2 / ||s^(1) - s^(0)||_2
     and anytime per-tick BPC across k = 1..K.
  4. ALiBi causal attention enables zero-shot 8x context-length extrapolation (train at L=512,
     evaluate at L=512, 1024, 2048, 4096 bytes!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _alibi_slopes(n_heads: int) -> list[float]:
    """Standard Press et al. geometric ALiBi head slopes for zero-shot length extrapolation."""
    def get_slopes_power_of_2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return get_slopes_power_of_2(n_heads)
    closest = 2 ** math.floor(math.log2(n_heads))
    return (
        get_slopes_power_of_2(closest)
        + _alibi_slopes(2 * closest)[0::2][: n_heads - closest]
    )


def build_alibi_causal_bias(seq_len: int, n_heads: int) -> mx.array:
    """Return [1, H, T, T] additive causal + ALiBi attention bias."""
    slopes = np.array(_alibi_slopes(n_heads), dtype=np.float32)[:, None, None]  # [H, 1, 1]
    pos = np.arange(seq_len, dtype=np.float32)
    rel = pos[None, :] - pos[:, None]  # <= 0 for j <= i (causal)
    causal = np.where(rel <= 0.0, 0.0, -1e9).astype(np.float32)
    bias = slopes * np.minimum(rel, 0.0)[None, :, :] + causal[None, :, :]
    return mx.array(bias[None, :, :, :], dtype=mx.float32)


class MultiScaleHashEngram(nn.Module):
    """O(1) multi-scale causal byte n-gram hash side-table (~8 MB in FP16).

    For each scale n in ngram_ns, hashes the causal byte window (x_{t-n+1}, ..., x_t)
    into [0, num_buckets) via deterministic integer polynomial mixing (zero Python loops,
    100% vectorized MLX integer ops) and looks up a compact embedding of width `embed_dim`,
    concatenates across scales, and gates into `d_model`.
    """

    def __init__(
        self,
        d_model: int,
        ngram_ns: tuple[int, ...] = (2, 3, 4, 6),
        num_buckets: int = 32768,
        embed_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.ngram_ns = tuple(ngram_ns)
        self.num_buckets = int(num_buckets)
        self.embed_dim = int(embed_dim)
        # 4 scales * 32768 * 32 * 2 bytes (fp16) = 8,388,608 bytes = EXACTLY 8.00 MiB!
        self.tables = [
            nn.Embedding(num_buckets, embed_dim)
            for _ in self.ngram_ns
        ]
        # Small init so Engram starts smooth and ramps up cleanly
        for tbl in self.tables:
            tbl.weight = tbl.weight * 0.02
        total_dim = len(self.ngram_ns) * embed_dim
        self.proj = nn.Linear(total_dim, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)

    def _hash_ngram(self, x_u32: mx.array, n: int, seed: int) -> mx.array:
        """Vectorized causal polynomial hash of n-byte window ending at each position t."""
        # x_u32: [B, T] uint32
        B, T = x_u32.shape
        h = mx.zeros((B, T), dtype=mx.uint32)
        prime = mx.array(np.uint32(seed), dtype=mx.uint32)
        pad = mx.zeros((B, n - 1), dtype=mx.uint32)
        padded = mx.concatenate([pad, x_u32 + mx.array(np.uint32(1), dtype=mx.uint32)], axis=1)
        for k in range(n):
            # slice [B, T] ending at position t
            sl = padded[:, k : k + T]
            h = h * prime + sl
        # Final Knuth avalanche mix + power-of-2 bitmask
        h = (h ^ (h >> mx.array(np.uint32(13), dtype=mx.uint32))) * mx.array(np.uint32(2654435761), dtype=mx.uint32)
        mask = mx.array(np.uint32(self.num_buckets - 1), dtype=mx.uint32)
        return (h & mask).astype(mx.int32)

    def side_table_bytes(self, bytes_per_elem: int = 2) -> int:
        return len(self.ngram_ns) * self.num_buckets * self.embed_dim * bytes_per_elem

    def __call__(self, x_bytes: mx.array, h_base: mx.array) -> mx.array:
        x_u32 = x_bytes.astype(mx.uint32)
        seeds = (257, 65537, 131071, 524287, 1048573)
        feats = []
        for idx, (n, tbl) in enumerate(zip(self.ngram_ns, self.tables)):
            b_idx = self._hash_ngram(x_u32, n, seeds[idx % len(seeds)])
            feats.append(tbl(b_idx))
        cat = mx.concatenate(feats, axis=-1)
        mem = self.proj(cat)
        g = mx.sigmoid(self.gate(h_base))
        return g * mem


class CausalALiBiBlock(nn.Module):
    """Causal Depthwise-Conv + ALiBi Multi-Head Attention + SwiGLU FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        conv_kernel: int = 5,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_kernel = conv_kernel

        # Local causal 1D depthwise filter (gives byte-level local PDE-like diffusion!)
        self.norm_conv = nn.RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=conv_kernel,
            groups=d_model,
            bias=False,
        )
        self.conv_gate = nn.Linear(d_model, d_model, bias=False)

        # ALiBi Causal Multi-Head Attention + QK-Norm (prevents looped-core logit/activation blowup!)
        self.norm_attn = nn.RMSNorm(d_model)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # SwiGLU FFN
        self.norm_ffn = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, alibi_bias: mx.array) -> mx.array:
        B, T, D = x.shape

        # 1. Local causal depthwise diffusion (pad strictly on the LEFT!)
        xn = self.norm_conv(x)
        xp = mx.pad(xn, [(0, 0), (self.conv_kernel - 1, 0), (0, 0)])
        conv_out = self.dw_conv(xp) * mx.sigmoid(self.conv_gate(xn))
        x = x + conv_out

        # 2. Causal ALiBi attention with QK-Norm
        xa = self.norm_attn(x)
        qkv = self.qkv(xa).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(0, 2, 1, 3))  # [B, H, T, Dh]
        k = self.k_norm(qkv[:, :, 1].transpose(0, 2, 1, 3))
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=alibi_bias)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(attn_out)

        # 3. Soft-capped SwiGLU FFN (prevents recurrent positive-feedback explosion!)
        xf = self.norm_ffn(x)
        g = 6.0 * mx.tanh(self.gate_proj(xf) / 6.0)
        u = 16.0 * mx.tanh(self.up_proj(xf) / 16.0)
        x = x + self.down_proj(nn.silu(g) * u)
        return x


@dataclass
class LeafModelConfig:
    name: str
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 688
    n_unique_layers: int = 1      # 1 or 2 shared blocks for looped core; 6 for vanilla baseline
    recurrence_k: int = 6         # K relaxation ticks for looped core (1 for vanilla)
    use_engram: bool = True
    engram_ns: tuple[int, ...] = (2, 3, 4, 6)
    engram_buckets: int = 32768
    engram_dim: int = 32          # 4 * 32768 * 32 * 2B = 8.00 MiB in FP16!


class OpenTopRecurrentEngramLM(nn.Module):
    """Unified byte-level architecture supporting Vanilla, Looped Core, and Looped + Hash-Engram.

    Open-Top invariant: ZERO buried readout MLP — state s^(K) maps directly via
    RMSNorm -> linear lm_head, enabling anytime early-exit probing at every tick k=1..K
    and direct measurement of final-tick relaxation torque rho_term.
    """

    def __init__(self, cfg: LeafModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.engram = (
            MultiScaleHashEngram(
                d_model=cfg.d_model,
                ngram_ns=cfg.engram_ns,
                num_buckets=cfg.engram_buckets,
                embed_dim=cfg.engram_dim,
            )
            if cfg.use_engram
            else None
        )
        self.blocks = [
            CausalALiBiBlock(cfg.d_model, cfg.n_heads, cfg.d_ff)
            for _ in range(cfg.n_unique_layers)
        ]
        # Depth-scaled residual init (1/sqrt(2*depth)) so Tick 0 never explodes!
        eff_depth = max(1, cfg.n_unique_layers * cfg.recurrence_k)
        res_scale = 1.0 / math.sqrt(2.0 * eff_depth)
        for blk in self.blocks:
            blk.o_proj.weight = blk.o_proj.weight * res_scale
            blk.down_proj.weight = blk.down_proj.weight * res_scale
            blk.dw_conv.weight = blk.dw_conv.weight * res_scale

        # Lightweight per-tick relaxation step-size, input-anchor gate, & tick embedding
        self.tick_embed = (
            nn.Embedding(max(1, cfg.recurrence_k), cfg.d_model)
            if cfg.recurrence_k > 1
            else None
        )
        if self.tick_embed is not None:
            self.tick_embed.weight = self.tick_embed.weight * 0.02
        self.tick_in_norm = nn.RMSNorm(cfg.d_model) if cfg.recurrence_k > 1 else None
        self.tick_alpha = mx.ones((max(1, cfg.recurrence_k),), dtype=mx.float32) * (
            1.0 / math.sqrt(max(1, cfg.recurrence_k))
        )
        self.tick_anchor_beta = mx.full((max(1, cfg.recurrence_k),), 0.25, dtype=mx.float32)
        # Open-Top Readout (0% buried readout MLP!)
        self.norm_out = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._bias_cache: dict[int, mx.array] = {}

    def _get_bias(self, T: int) -> mx.array:
        if T not in self._bias_cache:
            self._bias_cache[T] = build_alibi_causal_bias(T, self.cfg.n_heads)
        return self._bias_cache[T]

    def param_breakdown(self) -> dict[str, int]:
        from mlx.utils import tree_flatten

        neural_p = 0
        engram_table_p = 0
        for name, arr in tree_flatten(self.parameters()):
            n = int(arr.size)
            if "engram.tables" in name:
                engram_table_p += n
            else:
                neural_p += n
        return {
            "neural_params": neural_p,
            "engram_table_params": engram_table_p,
            "engram_fp16_mb": round(engram_table_p * 2 / (1024 * 1024), 2),
            "neural_int8_mb": round(neural_p / (1024 * 1024), 2),
        }

    def forward_with_diagnostics(
        self,
        x_bytes: mx.array,
        *,
        collect_ticks: bool = False,
    ) -> tuple[mx.array, dict]:
        B, T = x_bytes.shape
        bias = self._get_bias(T)

        s = self.embed(x_bytes)
        if self.engram is not None:
            s = s + self.engram(x_bytes, s)
        x0 = s

        tick_deltas: list[mx.array] = []
        tick_logits: list[mx.array] = []

        if self.cfg.recurrence_k <= 1:
            # Vanilla stacked layers
            for blk in self.blocks:
                s = blk(s, bias)
        else:
            # Stabilized Shared-Weight K-tick relaxation core with input-anchor injection!
            for k in range(self.cfg.recurrence_k):
                s_prev = s
                tk = self.tick_embed(mx.array([k], dtype=mx.int32))[None, :, :]  # [1, 1, D]
                # Pre-norm state + bounded input anchor x0 keeps raw byte/Engram info live on EVERY tick!
                h_in = self.tick_in_norm(s) + mx.sigmoid(self.tick_anchor_beta[k]) * x0 + tk
                h = h_in
                for blk in self.blocks:
                    h = blk(h, bias)
                delta = h - h_in
                # Bounded relaxation step keeps state on a smooth manifold (no Tick-0 blowup!)
                step_scale = 2.0 * mx.sigmoid(self.tick_alpha[k])
                s = s_prev + step_scale * delta
                if collect_ticks:
                    tick_deltas.append(mx.sqrt(mx.mean((s - s_prev) ** 2) + 1e-12))
                    tick_logits.append(self.lm_head(self.norm_out(s)))

        logits = self.lm_head(self.norm_out(s))
        diag: dict = {}
        if collect_ticks and tick_deltas:
            d0 = float(tick_deltas[0].item())
            d_last = float(tick_deltas[-1].item())
            diag["tick_rms_deltas"] = [round(float(d.item()), 5) for d in tick_deltas]
            diag["rho_term"] = round(d_last / max(d0, 1e-8), 4)
            diag["tick_logits"] = tick_logits
        return logits, diag

    def __call__(self, x_bytes: mx.array) -> mx.array:
        logits, _ = self.forward_with_diagnostics(x_bytes, collect_ticks=False)
        return logits


def generate_bytes_greedy(
    model: OpenTopRecurrentEngramLM,
    prompt_bytes: bytes,
    *,
    max_new_bytes: int = 256,
    max_ctx: int = 1024,
    stop_seq: bytes | None = b"</call>",
) -> bytes:
    """Simple autoregressive byte-level greedy generation for live ReAct/tool-call testing."""
    buf = bytearray(prompt_bytes)
    start_len = len(buf)
    for _ in range(max_new_bytes):
        ctx = bytes(buf[-max_ctx:])
        x = mx.array([list(ctx)], dtype=mx.int32)
        logits = model(x)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        buf.append(nxt)
        if stop_seq and buf[start_len:].endswith(stop_seq):
            break
    return bytes(buf[start_len:])
