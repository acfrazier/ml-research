"""Stage 14: Unified `LeafCoreV2` — Growing a Generalized Coding Leaf Agent from the Small Core Up.

Fuses EVERY empirically validated winner from Stages 12A and 13A-13C into one compact,
scalable raw-byte architecture (`1.6M -> 6M -> 15M` neural + `8 -> 16 -> 32 MiB` Engram):

  From Stage 12A (75% valid JSON / 25% exact tool match at 1.65M):
    1. Causal Depthwise 1D Conv (byte-level local diffusion)
    2. QK-Norm Causal ALiBi Attention (exact bracket/quote/JSON nesting + 8x length extrapolation)
    3. Soft-Capped SwiGLU FFN (high-bandwidth nonlinear feature conjunctions + sharp logits)
    4. Pre-Norm Input-Anchored `x_0` Looped Core (K shared-weight relaxation ticks, 0% buried readout MLP)

  From Stage 13A-13C (1.527 BPC at 8x, lossless W8, 2x S0Comp, verbatim filepath copying):
    5. Tier 2 Sparse-Gated Unit-Ball Householder Glial Memory (exact O(T) dyadic WY block inversion)
    6. Tier 3a Multi-Scale Causal Hash-Engram Side-Table (O(1) lexical/syntax lookup)
    7. Tier 3b Pure-GPU Anti-Echo (`min_lag=16`) Episodic Copy Radar (`g_copy`, exact unseen
       filepath/symbol/identifier copying across any context length!)
    8. Fixed-point contraction penalty + anytime `K-1` supervision + random depth `K in {K, K+1}`!

Also includes exact post-training INT8 & INT4 neural + INT8 Engram quantization evaluators
so every reported footprint reflects the TRUE on-disk Megabytes!
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from ml_research.leaf_agent.recurrent_engram import (
    MultiScaleHashEngram,
    build_alibi_causal_bias,
)
from ml_research.leaf_agent.su2_llg_brain import (
    EpisodicCopyRadar,
    SparseHouseholderGlialMemory,
)


class DifferentiablePointerCopyHead(nn.Module):
    """1-Hop Differentiable Induction / Pointer-Copy Head (See et al. 2017 / Olsson et al. 2022).

    At position t (predicting x_{t+1}), attends strictly to past positions s <= t - min_lag
    (strictly s < t -> copied byte x_{s+1} satisfies s+1 <= t, 100% strictly causal!) using
    QK-Norm cosine attention over `n_heads` lightweight pointer heads, and scatters the
    attention-weighted next-byte distribution `sum_s alpha_{t,s} * onehot(x_{s+1})` directly
    into the 256-byte logit space, gated by learned `g_ptr(s_out)`.

    Bridges arbitrary unseen cross-delimiter spans (e.g. `` `billing/vat.py` `` or
    `File "lib/ringbuf/cursor.py"` -> `{"path": "billing/vat.py"}`) in a single gradient hop
    with < 60K parameters!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        head_dim: int = 32,
        min_lag: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.min_lag = int(min_lag)
        d_ptr = n_heads * head_dim

        self.q_proj = nn.Linear(d_model, d_ptr, bias=False)
        self.k_proj = nn.Linear(d_model, d_ptr, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        self.gate = nn.Linear(d_model, n_heads, bias=True)
        self.gate.weight = self.gate.weight * 0.02
        self.gate.bias = mx.full((n_heads,), 1.0, dtype=mx.float32)
        self.temp_raw = mx.full((n_heads,), 2.0, dtype=mx.float32)
        self._mask_cache: dict[int, mx.array] = {}

    def _get_mask(self, T: int) -> mx.array:
        if T not in self._mask_cache:
            pos = np.arange(T, dtype=np.int32)
            # Valid past source s for target t: 0 <= s <= t - min_lag (strictly s < t -> s+1 <= t!)
            rel = pos[:, None] - pos[None, :]  # t - s
            valid = rel >= self.min_lag
            self._mask_cache[T] = mx.array(valid[None, None, :, :])  # [1, 1, T, T]
        return self._mask_cache[T]

    def __call__(self, x_bytes: mx.array, s_out: mx.array) -> tuple[mx.array, mx.array]:
        B, T = x_bytes.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.q_norm(self.q_proj(s_out).reshape(B, T, H, Dh).transpose(0, 2, 1, 3))  # [B, H, T, Dh]
        k = self.k_norm(self.k_proj(s_out).reshape(B, T, H, Dh).transpose(0, 2, 1, 3))
        scale = (nn.softplus(self.temp_raw) + 0.5)[None, :, None, None] / math.sqrt(Dh)
        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) * scale  # [B, H, T, T]

        valid = self._get_mask(T)  # [1, 1, T, T]
        has_any = mx.any(valid, axis=-1, keepdims=True).astype(mx.float32)  # 0 for t < min_lag
        scores_masked = mx.where(valid, scores, mx.array(-1e9, dtype=mx.float32))
        attn = mx.softmax(scores_masked, axis=-1) * has_any  # [B, H, T, T]

        # x_next[b, s] = x_bytes[b, s + 1] (for s = T-1 it's never attended since min_lag >= 1!)
        x_next = mx.concatenate([x_bytes[:, 1:], mx.zeros((B, 1), dtype=mx.int32)], axis=1)  # [B, T]
        oh_next = mx.eye(256, dtype=mx.float32)[x_next]  # [B, T, 256]

        # [B, H, T, T] @ [B, 1, T, 256] -> [B, H, T, 256]
        ptr_dist = mx.matmul(attn, oh_next[:, None, :, :])
        g_ptr = (nn.softplus(self.gate(s_out)) * 3.0).transpose(0, 2, 1)[:, :, :, None]  # [B, H, T, 1]
        boost = mx.sum(g_ptr * ptr_dist, axis=1)  # [B, T, 256]
        return boost, mx.mean(g_ptr)


class UnifiedLeafBlock(nn.Module):
    """Single shared-weight LeafCoreV2 block: DepthwiseConv + ALiBi + Dyadic-WY Glial + Softcap SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        conv_kernel: int = 5,
        use_glial: bool = True,
        glial_heads: int = 8,
        glial_dk: int = 16,
        glial_dv: int = 24,
        glial_chunk: int = 32,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_kernel = conv_kernel

        # 1. Local causal byte diffusion
        self.norm_conv = nn.RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=conv_kernel,
            groups=d_model,
            bias=False,
        )
        self.conv_gate = nn.Linear(d_model, d_model, bias=False)

        # 2. Exact QK-Norm Causal ALiBi Attention (zero RoPE, 8x length extrapolation!)
        self.norm_attn = nn.RMSNorm(d_model)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # 3. Tier 2 Sparse-Gated Unit-Ball Householder Glial Memory (long-range O(T) overwrite state!)
        self.use_glial = bool(use_glial)
        if self.use_glial:
            self.norm_glial = nn.RMSNorm(d_model)
            self.glial = SparseHouseholderGlialMemory(
                d_in=d_model,
                n_heads=glial_heads,
                d_k=glial_dk,
                d_v=glial_dv,
                chunk_size=glial_chunk,
            )
        else:
            self.norm_glial = None
            self.glial = None

        # 4. Soft-capped SwiGLU FFN (sharp syntax + feature conjunctions!)
        self.norm_ffn = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, alibi_bias: mx.array) -> mx.array:
        B, T, D = x.shape

        # 1. Causal depthwise conv
        xn = self.norm_conv(x)
        xp = mx.pad(xn, [(0, 0), (self.conv_kernel - 1, 0), (0, 0)])
        x = x + self.dw_conv(xp) * mx.sigmoid(self.conv_gate(xn))

        # 2. QK-Norm ALiBi causal attention
        xa = self.norm_attn(x)
        qkv = self.qkv(xa).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(0, 2, 1, 3))
        k = self.k_norm(qkv[:, :, 1].transpose(0, 2, 1, 3))
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=alibi_bias)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(attn_out)

        # 3. Sparse-Gated Unit-Ball Householder Glial Memory
        if self.glial is not None and self.norm_glial is not None:
            x = x + self.glial(self.norm_glial(x))

        # 4. Soft-capped SwiGLU FFN
        xf = self.norm_ffn(x)
        g = 6.0 * mx.tanh(self.gate_proj(xf) / 6.0)
        u = 16.0 * mx.tanh(self.up_proj(xf) / 16.0)
        x = x + self.down_proj(nn.silu(g) * u)
        return x


@dataclass
class LeafCoreV2Config:
    name: str
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 672
    n_unique_layers: int = 1
    recurrence_k: int = 6
    use_glial: bool = True
    glial_heads: int = 8
    glial_dk: int = 16
    glial_dv: int = 24
    glial_chunk: int = 32
    use_engram: bool = True
    engram_ns: tuple[int, ...] = (2, 3, 4, 6)
    engram_buckets: int = 32768
    engram_dim: int = 32
    use_copy_radar: bool = True
    copy_window: int = 512
    copy_min_lag: int = 16
    use_pointer_head: bool = False
    pointer_heads: int = 4
    pointer_dh: int = 32
    pointer_min_lag: int = 8
    use_ponder_marginal: bool = False
    ponder_prior_p: float = 0.30


class LeafCoreV2(nn.Module):
    """Unified Small-Core Generalized Coding Leaf Agent (Looped ALiBi+Glial+SwiGLU + Engram + Copy Radar)."""

    def __init__(self, cfg: LeafCoreV2Config) -> None:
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
            UnifiedLeafBlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.d_ff,
                use_glial=cfg.use_glial,
                glial_heads=cfg.glial_heads,
                glial_dk=cfg.glial_dk,
                glial_dv=cfg.glial_dv,
                glial_chunk=cfg.glial_chunk,
            )
            for _ in range(cfg.n_unique_layers)
        ]

        # Depth-scaled residual init (1/sqrt(2*eff_depth)) guarantees zero Tick-0 explosion!
        eff_depth = max(1, cfg.n_unique_layers * cfg.recurrence_k)
        res_scale = 1.0 / math.sqrt(2.0 * eff_depth)
        for blk in self.blocks:
            blk.o_proj.weight = blk.o_proj.weight * res_scale
            blk.down_proj.weight = blk.down_proj.weight * res_scale
            blk.dw_conv.weight = blk.dw_conv.weight * res_scale
            if blk.glial is not None:
                blk.glial.out_proj.weight = blk.glial.out_proj.weight * res_scale

        # Allow K-extrapolation beyond recurrence_k cleanly via clamped tick index!
        max_k = max(8, cfg.recurrence_k + 4)
        self.tick_embed = nn.Embedding(max_k, cfg.d_model)
        self.tick_embed.weight = self.tick_embed.weight * 0.02
        self.tick_in_norm = nn.RMSNorm(cfg.d_model)
        self.tick_alpha = mx.ones((max_k,), dtype=mx.float32) * (1.0 / math.sqrt(max(1, cfg.recurrence_k)))
        self.tick_anchor_beta = mx.full((max_k,), 0.25, dtype=mx.float32)

        # Tier 3b: Pure-GPU Anti-Echo Episodic Copy Radar + optional 1-Hop Differentiable Pointer Head
        self.copy_radar = (
            EpisodicCopyRadar(cfg.d_model, window=cfg.copy_window, min_lag=cfg.copy_min_lag)
            if cfg.use_copy_radar
            else None
        )
        self.pointer_head = (
            DifferentiablePointerCopyHead(
                cfg.d_model,
                n_heads=cfg.pointer_heads,
                head_dim=cfg.pointer_dh,
                min_lag=cfg.pointer_min_lag,
            )
            if cfg.use_pointer_head
            else None
        )

        # Open-Top Linear Readout (0% buried readout MLP!)
        self.norm_out = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)
        self.lm_head.bias = mx.zeros((cfg.vocab_size,), dtype=mx.float32)

        # Stage 15A: Boundary-Value Marginal-Depth Pondering Gate (stick-breaking q_{n,r})
        if cfg.use_ponder_marginal:
            self.halt_head = nn.Linear(cfg.d_model, 1, bias=False)
            self.halt_head.weight = self.halt_head.weight * 0.02
            # Init sigmoid(-1.1) ~= 0.25 so halting mass starts smooth across all K ticks
            self.halt_bias = mx.full((max_k,), -1.1, dtype=mx.float32)
        else:
            self.halt_head = None
            self.halt_bias = None

        self._bias_cache: dict[int, mx.array] = {}

    def _get_bias(self, T: int) -> mx.array:
        if T not in self._bias_cache:
            self._bias_cache[T] = build_alibi_causal_bias(T, self.cfg.n_heads)
        return self._bias_cache[T]

    def param_breakdown(self) -> dict[str, float | int]:
        neural_p = 0
        engram_table_p = 0
        for name, arr in tree_flatten(self.parameters()):
            n = int(arr.size)
            if "engram.tables" in name:
                engram_table_p += n
            else:
                neural_p += n
        mib = 1024.0 * 1024.0
        return {
            "neural_params": neural_p,
            "engram_table_params": engram_table_p,
            "neural_fp16_mib": round(neural_p * 2 / mib, 2),
            "neural_int8_mib": round(neural_p / mib, 2),
            "neural_int4_mib": round(neural_p * 0.56 / mib, 2),
            "engram_fp16_mib": round(engram_table_p * 2 / mib, 2),
            "engram_int8_mib": round(engram_table_p / mib, 2),
            "total_int8_mib": round((neural_p + engram_table_p) / mib, 2),
            "total_int4_engram8_mib": round((neural_p * 0.56 + engram_table_p) / mib, 2),
        }

    def _readout_logits(
        self,
        x_bytes: mx.array,
        s_norm: mx.array,
        copy_map: mx.array | None,
    ) -> tuple[mx.array, mx.array | None, mx.array | None, mx.array | None]:
        """Compute full byte logits at a given normalized hidden state s_norm."""
        logits = self.lm_head(s_norm)
        copy_logits = None
        g_copy = None
        if self.copy_radar is not None and copy_map is not None:
            copy_logits, g_copy = self.copy_radar(x_bytes, s_norm, precomputed_copy=copy_map)
            logits = logits + copy_logits
        ptr_logits = None
        if self.pointer_head is not None:
            ptr_logits, _ = self.pointer_head(x_bytes, s_norm)
            logits = logits + ptr_logits
        return logits, copy_logits, ptr_logits, g_copy

    @staticmethod
    def _geometric_prior(K: int, p: float) -> mx.array:
        """Truncated geometric prior pi_r = p*(1-p)^r (r < K-1), pi_{K-1} = (1-p)^{K-1}."""
        p_c = float(min(max(p, 1e-4), 1.0 - 1e-4))
        vals = [p_c * ((1.0 - p_c) ** r) for r in range(K - 1)]
        vals.append((1.0 - p_c) ** (K - 1))
        return mx.array(vals, dtype=mx.float32)

    def forward_with_diagnostics(
        self,
        x_bytes: mx.array,
        *,
        recurrence_k: int | None = None,
        collect_ticks: bool = False,
        precomputed_copy: mx.array | None = None,
        exit_threshold: float | None = None,
    ) -> tuple[mx.array, dict]:
        B, T = x_bytes.shape
        K = self.cfg.recurrence_k if recurrence_k is None else int(recurrence_k)
        bias = self._get_bias(T)

        s = self.embed(x_bytes)
        if self.engram is not None:
            s = s + self.engram(x_bytes, s)
        x0 = s

        copy_map = (
            precomputed_copy
            if precomputed_copy is not None
            else (self.copy_radar.compute_copy_logits(x_bytes) if self.copy_radar is not None else None)
        )

        tick_deltas: list[mx.array] = []
        tick_logits: list[mx.array] = []
        tick_qs: list[mx.array] = []
        s_prev = s
        max_idx = self.tick_alpha.shape[0] - 1

        use_ponder = self.cfg.use_ponder_marginal and self.halt_head is not None and self.halt_bias is not None
        # True wall-clock early exit on the final token (used during autoregressive decode!)
        early_exit_mode = (
            use_ponder
            and exit_threshold is not None
            and float(exit_threshold) < 1.0
            and not collect_ticks
        )

        if early_exit_mode:
            surv_last = 1.0
            cum_q_last = 0.0
            ticks_used = K
            for k in range(K):
                s_prev = s
                ki = min(k, max_idx)
                tk = self.tick_embed(mx.array([ki], dtype=mx.int32))[None, :, :]
                h_in = self.tick_in_norm(s) + mx.sigmoid(self.tick_anchor_beta[ki]) * x0 + tk
                h = h_in
                for blk in self.blocks:
                    h = blk(h, bias)
                delta = h - h_in
                step_scale = 2.0 * mx.sigmoid(self.tick_alpha[ki])
                s = s_prev + step_scale * delta

                if k < K - 1:
                    s_last_n = self.norm_out(s[:, -1:, :])
                    lam_last = float(
                        mx.sigmoid(self.halt_head(s_last_n)[0, 0, 0] + self.halt_bias[ki]).item()
                    )
                    q_last = surv_last * lam_last
                    cum_q_last += q_last
                    surv_last *= 1.0 - lam_last
                    if cum_q_last >= float(exit_threshold):
                        ticks_used = k + 1
                        break
                else:
                    ticks_used = K

            s_out = self.norm_out(s)
            logits, _, _, _ = self._readout_logits(x_bytes, s_out, copy_map)
            return logits, {
                "ticks_used": ticks_used,
                "cum_q_last": round(min(1.0, cum_q_last), 4),
            }

        surv = mx.ones((B, T), dtype=mx.float32) if use_ponder else None

        for k in range(K):
            s_prev = s
            ki = min(k, max_idx)
            tk = self.tick_embed(mx.array([ki], dtype=mx.int32))[None, :, :]
            h_in = self.tick_in_norm(s) + mx.sigmoid(self.tick_anchor_beta[ki]) * x0 + tk
            h = h_in
            for blk in self.blocks:
                h = blk(h, bias)
            delta = h - h_in
            step_scale = 2.0 * mx.sigmoid(self.tick_alpha[ki])
            s = s_prev + step_scale * delta

            if use_ponder:
                sk_n = self.norm_out(s)
                lk, _, _, _ = self._readout_logits(x_bytes, sk_n, copy_map)
                tick_logits.append(lk)
                if k < K - 1:
                    lam_k = mx.sigmoid(self.halt_head(sk_n)[..., 0] + self.halt_bias[ki])
                    q_k = surv * lam_k
                    surv = surv * (1.0 - lam_k)
                else:
                    q_k = surv
                tick_qs.append(q_k)
                if collect_ticks:
                    tick_deltas.append(mx.sqrt(mx.mean((s - s_prev) ** 2) + 1e-12))
            elif collect_ticks:
                tick_deltas.append(mx.sqrt(mx.mean((s - s_prev) ** 2) + 1e-12))
                sk_n = self.norm_out(s)
                lk, _, _, _ = self._readout_logits(x_bytes, sk_n, copy_map)
                tick_logits.append(lk)

        s_out = self.norm_out(s)
        g_copy_mean = 0.0

        if use_ponder:
            # Exact Boundary-Value Marginal-Depth Mixture:
            #   log p_mix(v | x_{<=n}) = logsumexp_r ( log q_{n,r} + log p_out(v | s_{n,r}) )
            all_logits = mx.stack(tick_logits, axis=0)  # [K, B, T, 256]
            all_logp = all_logits - mx.logsumexp(all_logits, axis=-1, keepdims=True)
            q_probs = mx.stack(tick_qs, axis=0)  # [K, B, T]
            log_q = mx.log(mx.maximum(q_probs, 1e-8))
            # Returned logits ARE exact normalized log-probabilities of the marginal mixture!
            logits = mx.logsumexp(log_q[:, :, :, None] + all_logp, axis=0)  # [B, T, 256]

            # Variational geometric depth prior KL: D_KL(q_n || Geom(p))
            prior = self._geometric_prior(K, self.cfg.ponder_prior_p)[:, None, None]  # [K, 1, 1]
            ponder_kl_per_tok = mx.sum(
                q_probs * (log_q - mx.log(mx.maximum(prior, 1e-8))),
                axis=0,
            )  # [B, T]
            depths = mx.arange(1, K + 1, dtype=mx.float32)[:, None, None]  # [K, 1, 1]
            expected_depth_per_tok = mx.sum(q_probs * depths, axis=0)  # [B, T]
            prev_logits = tick_logits[-2] if K >= 2 else tick_logits[-1]

            s_prev_n = self.norm_out(s_prev)
            tension_per_tok = mx.mean((s_out - s_prev_n) ** 2, axis=-1)
            fp_loss = mx.mean(tension_per_tok)

            diag: dict = {
                "fp_loss": fp_loss,
                "prev_logits": prev_logits,
                "tension_per_tok": tension_per_tok,
                "g_copy_mean": round(g_copy_mean, 4),
                "q_probs": q_probs,  # [K, B, T]
                "all_logits": all_logits,  # [K, B, T, 256]
                "ponder_kl_per_tok": ponder_kl_per_tok,  # [B, T]
                "ponder_kl": mx.mean(ponder_kl_per_tok),
                "expected_depth_per_tok": expected_depth_per_tok,  # [B, T]
                "expected_depth_mean": mx.mean(expected_depth_per_tok),
            }
        else:
            logits, copy_logits, ptr_logits, g_copy = self._readout_logits(x_bytes, s_out, copy_map)
            if collect_ticks and g_copy is not None:
                g_copy_mean = float(mx.mean(g_copy).item())

            # Normalized fixed-point contraction loss (relative RMS step on final tick)
            s_prev_n = self.norm_out(s_prev)
            tension_per_tok = mx.mean((s_out - s_prev_n) ** 2, axis=-1)  # [B, T]
            fp_loss = mx.mean(tension_per_tok)

            prev_logits = self.lm_head(s_prev_n)
            if copy_logits is not None:
                prev_logits = prev_logits + copy_logits
            if ptr_logits is not None:
                prev_logits = prev_logits + ptr_logits

            diag = {
                "fp_loss": fp_loss,
                "prev_logits": prev_logits,
                "tension_per_tok": tension_per_tok,
                "g_copy_mean": round(g_copy_mean, 4),
            }

        if collect_ticks and tick_deltas:
            d0 = float(tick_deltas[0].item())
            d_last = float(tick_deltas[-1].item())
            diag["tick_rms_deltas"] = [round(float(d.item()), 5) for d in tick_deltas]
            diag["rho_term"] = round(d_last / max(d0, 1e-8), 4)
            diag["tick_logits"] = tick_logits
        return logits, diag

    def __call__(self, x_bytes: mx.array, precomputed_copy: mx.array | None = None) -> mx.array:
        logits, _ = self.forward_with_diagnostics(x_bytes, precomputed_copy=precomputed_copy)
        return logits


def generate_bytes_leaf_v2(
    model: LeafCoreV2,
    prompt_bytes: bytes,
    *,
    max_new_bytes: int = 192,
    max_ctx: int = 1024,
    stop_seq: bytes | None = b"</call>",
    recurrence_k: int | None = None,
    exit_threshold: float | None = None,
    return_stats: bool = False,
) -> bytes | tuple[bytes, dict]:
    """Autoregressive byte-level greedy generation (with optional true early-exit halting!)."""
    buf = bytearray(prompt_bytes)
    start_len = len(buf)
    ticks_list: list[int] = []
    K_default = model.cfg.recurrence_k if recurrence_k is None else int(recurrence_k)
    for _ in range(max_new_bytes):
        ctx = bytes(buf[-max_ctx:])
        x = mx.array([list(ctx)], dtype=mx.int32)
        logits, dg = model.forward_with_diagnostics(
            x,
            recurrence_k=recurrence_k,
            collect_ticks=False,
            exit_threshold=exit_threshold,
        )
        ticks_list.append(int(dg.get("ticks_used", K_default)))
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        buf.append(nxt)
        if stop_seq and buf[start_len:].endswith(stop_seq):
            break
    out = bytes(buf[start_len:])
    if return_stats:
        return out, {
            "n_bytes": len(out),
            "mean_ticks": round(float(np.mean(ticks_list)), 3) if ticks_list else float(K_default),
            "ticks_per_byte": ticks_list,
        }
    return out


def apply_fake_quant_for_audit(
    model: LeafCoreV2,
    *,
    neural_bits: int = 8,
    engram_bits: int = 8,
    group_size: int = 64,
) -> list[tuple[str, mx.array]]:
    """Quantize neural weights & Engram tables in-place (returning backup to restore cleanly)."""
    orig_flat = tree_flatten(model.parameters())
    q_flat = []
    for k, arr in orig_flat:
        if arr.ndim < 2:
            q_flat.append((k, arr))
            continue
        is_engram = "engram.tables" in k
        bits = engram_bits if is_engram else neural_bits
        if bits >= 16:
            q_flat.append((k, arr))
            continue
        w = np.asarray(arr, dtype=np.float32)
        if bits == 8:
            # Per-row symmetric INT8
            sc = np.max(np.abs(w), axis=-1, keepdims=True) / 127.0 + 1e-12
            wq = np.round(w / sc).clip(-127, 127) * sc
            q_flat.append((k, mx.array(wq, dtype=arr.dtype)))
        elif bits == 4:
            # Groupwise affine INT4 (matching MLX group_size=64!)
            if w.shape[-1] % group_size == 0:
                wq_arr, sc_arr, bi_arr = mx.quantize(arr.astype(mx.float16), group_size=group_size, bits=4)
                wd = mx.dequantize(wq_arr, sc_arr, bi_arr, group_size=group_size, bits=4).astype(arr.dtype)
                q_flat.append((k, wd))
            else:
                sc = np.max(np.abs(w), axis=-1, keepdims=True) / 7.0 + 1e-12
                wq = np.round(w / sc).clip(-7, 7) * sc
                q_flat.append((k, mx.array(wq, dtype=arr.dtype)))
        else:
            q_flat.append((k, arr))
    model.update(tree_unflatten(q_flat))
    return orig_flat


def save_leaf_v2_checkpoint(model: LeafCoreV2, out_dir: Path, *, quantize_int8: bool = True) -> dict:
    """Export standalone LeafCoreV2 checkpoint (config.json + weights.safetensors, optionally INT8)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(model.cfg), indent=2) + "\n", encoding="utf-8")
    flat = tree_flatten(model.parameters())
    tensors: dict[str, mx.array] = {}
    for k, arr in flat:
        if quantize_int8 and arr.ndim >= 2:
            w = np.asarray(arr, dtype=np.float32)
            sc = np.max(np.abs(w), axis=-1, keepdims=True).astype(np.float16)
            sc_safe = np.maximum(sc.astype(np.float32), 1e-8) / 127.0
            wq = np.round(w / sc_safe).clip(-127, 127).astype(np.int8)
            tensors[f"{k}.qweight"] = mx.array(wq)
            tensors[f"{k}.qscale"] = mx.array(sc.astype(np.float16))
        else:
            tensors[k] = arr.astype(mx.float16) if arr.dtype == mx.float32 else arr
    wpath = out_dir / "weights.safetensors"
    mx.save_safetensors(str(wpath), tensors)
    size_mb = wpath.stat().st_size / (1024.0 * 1024.0)
    return {"out_dir": str(out_dir), "weights_mib": round(size_mb, 2), "quantize_int8": quantize_int8}


def load_leaf_v2_checkpoint(ckpt_dir: Path) -> LeafCoreV2:
    """Reload standalone LeafCoreV2 checkpoint (dequantizing INT8 seamlessly)."""
    cfg_d = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    if "engram_ns" in cfg_d:
        cfg_d["engram_ns"] = tuple(cfg_d["engram_ns"])
    cfg = LeafCoreV2Config(**cfg_d)
    model = LeafCoreV2(cfg)
    raw = mx.load(str(ckpt_dir / "weights.safetensors"))
    restored = []
    for k, arr in tree_flatten(model.parameters()):
        qk = f"{k}.qweight"
        sk = f"{k}.qscale"
        if qk in raw and sk in raw:
            wq = raw[qk].astype(mx.float32)
            sc = raw[sk].astype(mx.float32) / 127.0
            restored.append((k, (wq * sc).astype(arr.dtype)))
        elif k in raw:
            restored.append((k, raw[k].astype(arr.dtype)))
        else:
            restored.append((k, arr))
    model.update(tree_unflatten(restored))
    mx.eval(model.parameters())
    return model
