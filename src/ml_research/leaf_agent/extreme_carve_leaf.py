"""Stage 12B: Full-Depth Coding-Calibrated Physical Compaction & `omp` Leaf-Agent Compiler
for Pretrained `Qwen4-35B-A3B` (40L x 256E -> Physically Compacted 4-Bit Coding Core!).

Extends Paper I's Stage 7 late-layer micro-carver ALL THE WAY across all 40 MoE layers
(`L0..L39`) with genuine physical tensor compaction (`d_ff: 512 -> k_keep in {256, 192, 128}`)
and 4-bit routed MoE re-quantization (`bits=4, group_size=64`):

  - Original Qwen4-35B-A3B core: 35.1B params (~35 GB in 8-bit) + 12 GB 4-bit ngram sidecar
  - 50% Compacted 4-bit (d_ff=256): 19.0B params (~11.7 GB core, 4x lower active MoE BW!)
  - 62.5% Compacted 4-bit (d_ff=192): 15.0B params (~9.5 GB core, 5.3x lower active MoE BW!)
  - 75% Compacted 4-bit (d_ff=128): 11.0B params (~7.4 GB core, 8x lower active MoE BW!)

Key architectural invariants preserved 100%:
  1. Zero custom runtime kernels — compacted tensors use stock MLX `QuantizedSwitchLinear`
     with `moe_intermediate_size = k_keep` (divisible by 64 for exact group_size=64 packing).
  2. Cascading on-policy `L0 -> L39` FP64 Delta-Ridge Cholesky carving (including bit-exact
     `PLELayer` Engram injection at `L1` and consumer-pullback `G_pull` on `L32..L39`).
  3. Reserves `n_vacant_late` exact-zero slots per expert inside `L32..L39` ONLY so the
     general-coding `omp` leaf-agent cartridge compiles with 0% mutation to DeltaNet, attention,
     early layers `L0..L31`, or surviving core neurons.
  4. Exports a standalone loadable MLX checkpoint (`safetensors` + updated `config.json` +
     tokenizer + symlinked `ngram-table.safetensors`), dropping unused vision & MTP weights.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_ssm_mask
from mtplx.models.qwen4_exp import _hyper_residual_write

from ml_research.mlx_moe.qwen4_slot_compiler import (
    Qwen4VacantCartridge,
    compute_qwen4_late_g_pull,
    dequantize_quant_proj,
    differentiable_moe,
    get_text_trunk,
    pure_hc_read,
)


@dataclass
class PhysicalCompactionReport:
    k_keep: int
    d_ff_orig: int
    n_vacant_late: int
    moe_bits: int
    prune_frac: float
    orig_moe_params: int
    compacted_moe_params: int
    est_core_gb_before: float
    est_core_gb_after: float
    mean_rel_recon_err: float
    layer_rel_recon_errs: dict[int, float]
    wall_s: float
    late_keep_masks: dict[int, np.ndarray]  # L32..L39 bool [E, k_keep] (True=core, False=vacant)


def _requantize_switch_proj_new_shape(
    proj,
    w_dense: mx.array,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> None:
    """Physically replace a `QuantizedSwitchLinear` with a newly shaped `bits`-bit quantized weight."""
    target_dtype = proj.scales.dtype
    mode = str(getattr(proj, "mode", "affine"))
    wq, sc, bi = mx.quantize(
        w_dense.astype(target_dtype),
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    mx.eval(wq, sc, bi)
    proj.weight = wq
    proj.scales = sc
    proj.biases = bi
    proj.bits = int(bits)
    proj.group_size = int(group_size)


def compact_qwen4_full_depth(
    model,
    cal_seqs: list[mx.array],
    *,
    k_keep: int = 256,
    n_vacant_late: int = 16,
    late_start: int = 32,
    moe_bits: int = 4,
    group_size: int = 64,
    max_tokens_per_seq: int = 320,
    ridge_scale: float = 1e-3,
    verbose: bool = True,
) -> PhysicalCompactionReport:
    """Full-depth (`L0..L39`) Zero-SGD Cascading Coding-Calibrated Physical Compactor.

    Streams `L0 -> L39` one layer at a time (~850 MB extra RAM peak), physically slicing
    every routed expert from `d_ff=512` down to `k_keep` (divisible by 64) and re-quantizing
    to `moe_bits`-bit affine (`group_size=64`).

    On late layers `L >= late_start`, retains `k_core = k_keep - n_vacant_late` surviving core
    neurons in slots `0 .. k_core-1` and leaves slots `k_core .. k_keep-1` as exact-zero
    vacant slots ready for frozen-core `omp` leaf-agent cartridge compilation!
    """
    assert k_keep % group_size == 0, f"k_keep={k_keep} must be divisible by group_size={group_size}"
    assert 0 <= n_vacant_late < k_keep
    t0 = time.monotonic()

    text_m, _ = get_text_trunk(model)
    n_layers = len(text_m.layers)
    E = int(text_m.args.num_experts)
    D = int(text_m.args.hidden_size)
    d_ff_orig = int(text_m.args.moe_intermediate_size)
    late_layers = list(range(late_start, n_layers))

    # 1. Exact consumer-pullback metric G_pull[l] on late layers L32..39
    g_pull, t_g = compute_qwen4_late_g_pull(
        model, cal_seqs[: min(16, len(cal_seqs))], late_layers, max_tokens_per_seq=min(256, max_tokens_per_seq)
    )
    if verbose:
        print(f"  [compact-qwen4] Late G_pull (L{late_start}..L{n_layers-1}) computed in {t_g:.1f}s", flush=True)

    # 2. Prepare trimmed coding calibration sequences & initialize L0 widened stream
    cal_trim = [
        (s[None, :] if s.ndim == 1 else s)[:, :max_tokens_per_seq]
        for s in cal_seqs
        if int(s.size) >= 8
    ]
    h_streams: list[mx.array] = []
    for seq in cal_trim:
        h0 = mx.tile(text_m.embed_tokens(seq), (1, 1, text_m.args.hc_count))
        mx.eval(h0)
        h_streams.append(mx.stop_gradient(h0))

    layer_errs: dict[int, float] = {}
    late_keep_masks: dict[int, np.ndarray] = {}

    # 3. Cascading on-policy physical compaction L0 -> L39
    for li in range(n_layers):
        tl = time.monotonic()
        layer = text_m.layers[li]
        mlp = layer.mlp
        sw = mlp.switch_mlp
        top_k = int(mlp.top_k)
        norm_topk = bool(mlp.norm_topk_prob)
        is_late = li >= late_start
        k_core = (k_keep - n_vacant_late) if is_late else k_keep

        x_buckets: list[np.ndarray] = []
        idx_buckets: list[np.ndarray] = []
        scr_buckets: list[np.ndarray] = []
        attn_post_cache: list[tuple[mx.array, mx.array, mx.array]] = []

        for seq, h_cur in zip(cal_trim, h_streams):
            c_list = model.make_cache()
            sm = create_ssm_mask(h_cur, c_list[text_m.ssm_idx])
            hh = h_cur
            # Bit-exact PLELayer (ngram_sidecar Engram injection on layer 1)
            if "ple" in layer:
                layer.ple.ple_embedding.stage(seq, c_list[li], layer.ple.NGRAM_IDX)
                hh = layer.ple(hh, seq, c_list[li], add_to_hidden=True)
            mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
            attn_out = (
                layer.linear_attn(mixed, sm, c_list[li])
                if layer.is_linear
                else layer.self_attn(mixed, c_list[li])
            )
            x_in, hyper2, inject2 = pure_hc_read(
                layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
            )
            gates = mx.softmax(mlp.gate(x_in), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if norm_topk:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            mx.eval(x_in, hyper2, inject2, inds, scores)
            attn_post_cache.append((x_in, hyper2, inject2))
            x_buckets.append(np.array(x_in[0].astype(mx.float32), dtype=np.float32))
            idx_buckets.append(np.array(inds[0].astype(mx.int32), dtype=np.int32))
            scr_buckets.append(np.array(scores[0].astype(mx.float32), dtype=np.float32))

        X_all = np.concatenate(x_buckets, axis=0)      # [N, D]
        IDX_all = np.concatenate(idx_buckets, axis=0)  # [N, top_k]
        SCR_all = np.concatenate(scr_buckets, axis=0)  # [N, top_k]

        # Dequantize ONE layer at a time
        Wg = np.array(dequantize_quant_proj(sw.gate_proj, dtype=mx.float32), dtype=np.float32)
        Wu = np.array(dequantize_quant_proj(sw.up_proj, dtype=mx.float32), dtype=np.float32)
        Wd = np.array(dequantize_quant_proj(sw.down_proj, dtype=mx.float32), dtype=np.float32)

        Wg_new = np.zeros((E, k_keep, D), dtype=np.float32)
        Wu_new = np.zeros((E, k_keep, D), dtype=np.float32)
        Wd_new = np.zeros((E, D, k_keep), dtype=np.float32)

        G_l = g_pull[li] if is_late else None

        exp_toks: list[list[int]] = [[] for _ in range(E)]
        exp_ws: list[list[float]] = [[] for _ in range(E)]
        for t in range(IDX_all.shape[0]):
            for k_i in range(top_k):
                e = int(IDX_all[t, k_i])
                exp_toks[e].append(t)
                exp_ws[e].append(float(SCR_all[t, k_i]))

        num_err = 0.0
        den_err = 0.0
        n_ridge = 0

        for e in range(E):
            Wd_e = Wd[e].astype(np.float64)  # [D, d_ff_orig]
            if G_l is not None:
                quad_e = np.maximum(np.sum(Wd_e * (G_l @ Wd_e), axis=0), 1e-18)
            else:
                quad_e = np.maximum(np.sum(Wd_e * Wd_e, axis=0), 1e-18)

            toks_e = exp_toks[e]
            if len(toks_e) >= 4:
                X_e = X_all[toks_e].astype(np.float64)
                w_e = np.asarray(exp_ws[e], dtype=np.float64)[:, None]
                g_e = X_e @ Wg[e].astype(np.float64).T
                u_e = X_e @ Wu[e].astype(np.float64).T
                sig = 1.0 / (1.0 + np.exp(-np.clip(g_e, -40.0, 40.0)))
                A_e = w_e * ((g_e * sig) * u_e)
                imp = np.sum(A_e * A_e, axis=0) * quad_e
                keep_idx = np.sort(np.argpartition(-imp, kth=k_core - 1)[:k_core])

                # Closed-form FP64 Cholesky Delta-Ridge absorption into surviving k_core slots
                A_S = A_e[:, keep_idx]
                Y_orig = A_e @ Wd_e.T
                G_gram = A_S.T @ A_S
                lam = max(1e-4, ridge_scale * float(np.trace(G_gram)) / float(k_core))
                G_gram.flat[:: k_core + 1] += lam
                R_res = Y_orig - A_S @ Wd_e[:, keep_idx].T
                rhs = A_S.T @ R_res
                try:
                    L_chol = np.linalg.cholesky(G_gram)
                    dW_T = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))
                except np.linalg.LinAlgError:
                    dW_T = np.linalg.lstsq(G_gram, rhs, rcond=None)[0]
                Wd_refit = (Wd_e[:, keep_idx].T + dW_T).T
                diff = (A_S @ Wd_refit.T) - Y_orig
                num_err += float(np.sum(diff * diff))
                den_err += float(np.sum(Y_orig * Y_orig))

                Wg_new[e, :k_core, :] = Wg[e, keep_idx, :]
                Wu_new[e, :k_core, :] = Wu[e, keep_idx, :]
                Wd_new[e, :, :k_core] = Wd_refit.astype(np.float32)
                n_ridge += 1
            else:
                gn = np.linalg.norm(Wg[e].astype(np.float64), axis=1)
                un = np.linalg.norm(Wu[e].astype(np.float64), axis=1)
                imp = (gn * un) ** 2 * quad_e
                keep_idx = np.sort(np.argpartition(-imp, kth=k_core - 1)[:k_core])
                Wg_new[e, :k_core, :] = Wg[e][keep_idx, :]
                Wu_new[e, :k_core, :] = Wu[e][keep_idx, :]
                Wd_new[e, :, :k_core] = Wd[e][:, keep_idx]

        # Physically replace tensors with compacted 4-bit `QuantizedSwitchLinear`!
        _requantize_switch_proj_new_shape(sw.gate_proj, mx.array(Wg_new), bits=moe_bits, group_size=group_size)
        _requantize_switch_proj_new_shape(sw.up_proj, mx.array(Wu_new), bits=moe_bits, group_size=group_size)
        _requantize_switch_proj_new_shape(sw.down_proj, mx.array(Wd_new), bits=moe_bits, group_size=group_size)
        del Wg, Wu, Wd, Wg_new, Wu_new, Wd_new

        rel_err = math.sqrt(num_err / max(den_err, 1e-18))
        layer_errs[li] = round(rel_err, 5)
        if is_late:
            m_l = np.zeros((E, k_keep), dtype=bool)
            m_l[:, :k_core] = True  # Core in 0..k_core-1, exact-zero vacant slots in k_core..k_keep-1!
            late_keep_masks[li] = m_l

        # Cascade compacted layer output forward on-policy into L_{li+1}
        if li < n_layers - 1:
            new_streams: list[mx.array] = []
            for x_in, hyper2, inject2 in attn_post_cache:
                mlp_out, _, _ = differentiable_moe(mlp, x_in)
                h_next = _hyper_residual_write(hyper2, mlp_out, inject2)
                mx.eval(h_next)
                new_streams.append(mx.stop_gradient(h_next))
            h_streams = new_streams
            del attn_post_cache
            if li % 8 == 7:
                gc.collect()
                mx.clear_cache()

        if verbose and (li % 4 == 0 or li >= late_start):
            print(
                f"  [compact-qwen4] L{li:02d}: d_ff {d_ff_orig}->{k_keep} ({k_core} core + {k_keep-k_core} vac, "
                f"{moe_bits}-bit) | ridge={n_ridge}/{E} | rel_err={rel_err:.4f} ({time.monotonic()-tl:.1f}s)",
                flush=True,
            )

    text_m.args.moe_intermediate_size = int(k_keep)

    orig_moe_p = n_layers * E * (3 * D * d_ff_orig)
    comp_moe_p = n_layers * E * (3 * D * k_keep)
    # Non-MoE trunk is ~3.1 GB (8-bit); MoE bytes = params * (bits/8) * ~1.06 (scales/biases)
    est_before = 3.1 + orig_moe_p * 1.06 / 1e9
    est_after = 3.1 + comp_moe_p * (moe_bits / 8.0) * 1.08 / 1e9

    return PhysicalCompactionReport(
        k_keep=k_keep,
        d_ff_orig=d_ff_orig,
        n_vacant_late=n_vacant_late,
        moe_bits=moe_bits,
        prune_frac=round(1.0 - (k_keep / float(d_ff_orig)), 4),
        orig_moe_params=orig_moe_p,
        compacted_moe_params=comp_moe_p,
        est_core_gb_before=round(est_before, 2),
        est_core_gb_after=round(est_after, 2),
        mean_rel_recon_err=round(float(np.mean(list(layer_errs.values()))), 5),
        layer_rel_recon_errs=layer_errs,
        wall_s=round(time.monotonic() - t0, 1),
        late_keep_masks=late_keep_masks,
    )


@dataclass
class ExpertCompactionReport:
    e_keep: int
    e_orig: int
    d_ff: int
    n_vacant_late: int
    moe_bits: int
    prune_frac: float
    mean_retained_route_energy: float
    est_core_gb_before: float
    est_core_gb_after: float
    wall_s: float
    kept_expert_ids: dict[int, list[int]]
    late_keep_masks: dict[int, np.ndarray]  # L32..L39 bool [e_keep, d_ff]


def _requantize_linear_new_shape(
    proj,
    w_dense: mx.array,
) -> None:
    """Physically replace a `QuantizedLinear` (e.g. MoE router `mlp.gate`) with sliced rows."""
    target_dtype = proj.scales.dtype
    mode = str(getattr(proj, "mode", "affine"))
    bits = int(proj.bits)
    gs = int(proj.group_size)
    wq, sc, bi = mx.quantize(w_dense.astype(target_dtype), group_size=gs, bits=bits, mode=mode)
    mx.eval(wq, sc, bi)
    proj.weight = wq
    proj.scales = sc
    proj.biases = bi


def compact_qwen4_expert_axis(
    model,
    cal_seqs: list[mx.array],
    *,
    e_keep: int = 128,
    n_vacant_late: int = 32,
    late_start: int = 32,
    moe_bits: int = 4,
    group_size: int = 64,
    max_tokens_per_seq: int = 320,
    ridge_scale: float = 1e-3,
    verbose: bool = True,
) -> ExpertCompactionReport:
    """Full-depth (`L0..L39`) Zero-SGD Coding-Domain EXPERT-AXIS Physical Compactor.

    Instead of slicing narrow `d_ff=512` neurons inside every expert (which compounds 40x
    Cholesky error across all 40 layers), prunes along the EXPERT axis (`256E -> e_keep`)
    by exact residual-energy contribution `sum ||w_{t,e} * y_{t,e}||_2^2` on coding/`omp`/Python
    calibration streams, keeping `d_ff=512` 100% UNTOUCHED on every surviving coding expert
    (`L0..L31`) and applying only our surgical `6.25%` (`n_vacant_late=32`) micro-carve on
    late layers `L32..L39` to reserve clean vacant slots for the `omp` leaf-agent cartridge!
    """
    t0 = time.monotonic()
    text_m, _ = get_text_trunk(model)
    n_layers = len(text_m.layers)
    E_orig = int(text_m.args.num_experts)
    D = int(text_m.args.hidden_size)
    d_ff = int(text_m.args.moe_intermediate_size)
    assert 8 <= e_keep <= E_orig
    late_layers = list(range(late_start, n_layers))

    # Consumer-pullback metric strictly for the 6.25% late-layer vacant slot carve
    g_pull = None
    if n_vacant_late > 0:
        g_pull, t_g = compute_qwen4_late_g_pull(
            model, cal_seqs[: min(16, len(cal_seqs))], late_layers, max_tokens_per_seq=min(256, max_tokens_per_seq)
        )
        if verbose:
            print(f"  [expert-compact] Late G_pull (L{late_start}..L{n_layers-1}) computed in {t_g:.1f}s", flush=True)

    cal_trim = [
        (s[None, :] if s.ndim == 1 else s)[:, :max_tokens_per_seq]
        for s in cal_seqs
        if int(s.size) >= 8
    ]
    h_streams: list[mx.array] = []
    for seq in cal_trim:
        h0 = mx.tile(text_m.embed_tokens(seq), (1, 1, text_m.args.hc_count))
        mx.eval(h0)
        h_streams.append(mx.stop_gradient(h0))

    kept_expert_ids: dict[int, list[int]] = {}
    late_keep_masks: dict[int, np.ndarray] = {}
    retained_fracs: list[float] = []

    for li in range(n_layers):
        tl = time.monotonic()
        layer = text_m.layers[li]
        mlp = layer.mlp
        sw = mlp.switch_mlp
        top_k = int(mlp.top_k)
        norm_topk = bool(mlp.norm_topk_prob)
        is_late = li >= late_start

        x_buckets: list[np.ndarray] = []
        idx_buckets: list[np.ndarray] = []
        scr_buckets: list[np.ndarray] = []
        energy_e = np.zeros(E_orig, dtype=np.float64)
        attn_post_cache: list[tuple[mx.array, mx.array, mx.array]] = []

        for seq, h_cur in zip(cal_trim, h_streams):
            c_list = model.make_cache()
            sm = create_ssm_mask(h_cur, c_list[text_m.ssm_idx])
            hh = h_cur
            if "ple" in layer:
                layer.ple.ple_embedding.stage(seq, c_list[li], layer.ple.NGRAM_IDX)
                hh = layer.ple(hh, seq, c_list[li], add_to_hidden=True)
            mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
            attn_out = (
                layer.linear_attn(mixed, sm, c_list[li])
                if layer.is_linear
                else layer.self_attn(mixed, c_list[li])
            )
            x_in, hyper2, inject2 = pure_hc_read(
                layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
            )
            gates = mx.softmax(mlp.gate(x_in), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if norm_topk:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            # Measure exact routed contribution energy ||w_{t,e} * y_{t,e}||_2^2 per expert!
            y_all = sw(x_in, inds)  # [1, T, top_k, D]
            contrib_sq = mx.sum((y_all.astype(mx.float32) * scores[..., None].astype(mx.float32)) ** 2, axis=-1)
            mx.eval(x_in, hyper2, inject2, inds, scores, contrib_sq)
            attn_post_cache.append((x_in, hyper2, inject2))

            idx_np = np.array(inds[0].astype(mx.int32), dtype=np.int32)
            csq_np = np.array(contrib_sq[0], dtype=np.float64)
            np.add.at(energy_e, idx_np.ravel(), csq_np.ravel())
            if is_late and n_vacant_late > 0:
                x_buckets.append(np.array(x_in[0].astype(mx.float32), dtype=np.float32))
                idx_buckets.append(idx_np)
                scr_buckets.append(np.array(scores[0].astype(mx.float32), dtype=np.float32))

        # Select top e_keep experts by residual contribution energy
        keep_e = np.sort(np.argpartition(-energy_e, kth=e_keep - 1)[:e_keep]) if e_keep < E_orig else np.arange(E_orig)
        ret_frac = float(energy_e[keep_e].sum() / max(float(energy_e.sum()), 1e-18))
        retained_fracs.append(ret_frac)
        kept_expert_ids[li] = [int(e) for e in keep_e]

        # Physically slice router gate [E_orig, D] -> [e_keep, D]
        if e_keep < E_orig:
            W_router = np.array(dequantize_quant_proj(mlp.gate, dtype=mx.float32), dtype=np.float32)
            _requantize_linear_new_shape(mlp.gate, mx.array(W_router[keep_e, :]))
            del W_router

        # Physically slice switch_mlp [E_orig, ...] -> [e_keep, ...]
        Wg = np.array(dequantize_quant_proj(sw.gate_proj, dtype=mx.float32), dtype=np.float32)[keep_e]
        Wu = np.array(dequantize_quant_proj(sw.up_proj, dtype=mx.float32), dtype=np.float32)[keep_e]
        Wd = np.array(dequantize_quant_proj(sw.down_proj, dtype=mx.float32), dtype=np.float32)[keep_e]

        # On late layers L32..39, micro-carve ONLY n_vacant_late (6.25% = 32/512) slots with Delta-Ridge!
        if is_late and n_vacant_late > 0:
            k_core = d_ff - n_vacant_late
            X_all = np.concatenate(x_buckets, axis=0)
            IDX_all = np.concatenate(idx_buckets, axis=0)
            SCR_all = np.concatenate(scr_buckets, axis=0)
            old_to_new = {int(old_e): new_i for new_i, old_e in enumerate(keep_e)}
            exp_toks: list[list[int]] = [[] for _ in range(e_keep)]
            exp_ws: list[list[float]] = [[] for _ in range(e_keep)]
            for t in range(IDX_all.shape[0]):
                for k_i in range(top_k):
                    ni = old_to_new.get(int(IDX_all[t, k_i]))
                    if ni is not None:
                        exp_toks[ni].append(t)
                        exp_ws[ni].append(float(SCR_all[t, k_i]))

            G_l = g_pull[li]
            mask_l = np.zeros((e_keep, d_ff), dtype=bool)
            for ne in range(e_keep):
                Wd_e = Wd[ne].astype(np.float64)
                quad_e = np.maximum(np.sum(Wd_e * (G_l @ Wd_e), axis=0), 1e-18)
                toks_e = exp_toks[ne]
                if len(toks_e) >= 4:
                    X_e = X_all[toks_e].astype(np.float64)
                    w_e = np.asarray(exp_ws[ne], dtype=np.float64)[:, None]
                    g_e = X_e @ Wg[ne].astype(np.float64).T
                    u_e = X_e @ Wu[ne].astype(np.float64).T
                    sig = 1.0 / (1.0 + np.exp(-np.clip(g_e, -40.0, 40.0)))
                    A_e = w_e * ((g_e * sig) * u_e)
                    imp = np.sum(A_e * A_e, axis=0) * quad_e
                    keep_j = np.sort(np.argpartition(-imp, kth=k_core - 1)[:k_core])
                    mask_l[ne, keep_j] = True
                    A_S = A_e[:, keep_j]
                    Y_orig = A_e @ Wd_e.T
                    G_gram = A_S.T @ A_S
                    lam = max(1e-4, ridge_scale * float(np.trace(G_gram)) / float(k_core))
                    G_gram.flat[:: k_core + 1] += lam
                    rhs = A_S.T @ (Y_orig - A_S @ Wd_e[:, keep_j].T)
                    try:
                        L_chol = np.linalg.cholesky(G_gram)
                        dW_T = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))
                    except np.linalg.LinAlgError:
                        dW_T = np.linalg.lstsq(G_gram, rhs, rcond=None)[0]
                    Wd_refit = (Wd_e[:, keep_j].T + dW_T).T
                    carve_j = ~mask_l[ne]
                    Wg[ne][carve_j, :] = 0.0
                    Wu[ne][carve_j, :] = 0.0
                    Wd[ne][:, :] = 0.0
                    Wd[ne][:, keep_j] = Wd_refit.astype(np.float32)
                else:
                    gn = np.linalg.norm(Wg[ne].astype(np.float64), axis=1)
                    un = np.linalg.norm(Wu[ne].astype(np.float64), axis=1)
                    imp = (gn * un) ** 2 * quad_e
                    keep_j = np.sort(np.argpartition(-imp, kth=k_core - 1)[:k_core])
                    mask_l[ne, keep_j] = True
                    carve_j = ~mask_l[ne]
                    Wg[ne][carve_j, :] = 0.0
                    Wu[ne][carve_j, :] = 0.0
                    Wd[ne][:, carve_j] = 0.0
            late_keep_masks[li] = mask_l
        elif is_late:
            late_keep_masks[li] = np.ones((e_keep, d_ff), dtype=bool)

        # Quantize surviving experts to moe_bits (4-bit) with intact d_ff=512!
        _requantize_switch_proj_new_shape(sw.gate_proj, mx.array(Wg), bits=moe_bits, group_size=group_size)
        _requantize_switch_proj_new_shape(sw.up_proj, mx.array(Wu), bits=moe_bits, group_size=group_size)
        _requantize_switch_proj_new_shape(sw.down_proj, mx.array(Wd), bits=moe_bits, group_size=group_size)
        del Wg, Wu, Wd

        # Propagate on-policy through compacted layer into L_{li+1}
        if li < n_layers - 1:
            new_streams: list[mx.array] = []
            for x_in, hyper2, inject2 in attn_post_cache:
                mlp_out, _, _ = differentiable_moe(mlp, x_in)
                h_next = _hyper_residual_write(hyper2, mlp_out, inject2)
                mx.eval(h_next)
                new_streams.append(mx.stop_gradient(h_next))
            h_streams = new_streams
            del attn_post_cache
            if li % 8 == 7:
                gc.collect()
                mx.clear_cache()

        if verbose and (li % 4 == 0 or li >= late_start):
            print(
                f"  [expert-compact] L{li:02d}: E {E_orig}->{e_keep} (d_ff={d_ff} intact, {moe_bits}-bit) | "
                f"retained_energy={ret_frac*100:.1f}% ({time.monotonic()-tl:.1f}s)",
                flush=True,
            )

    text_m.args.num_experts = int(e_keep)
    orig_moe_p = n_layers * E_orig * (3 * D * d_ff)
    comp_moe_p = n_layers * e_keep * (3 * D * d_ff)
    est_before = 3.1 + orig_moe_p * 1.06 / 1e9
    est_after = 3.1 + comp_moe_p * (moe_bits / 8.0) * 1.08 / 1e9
    return ExpertCompactionReport(
        e_keep=e_keep,
        e_orig=E_orig,
        d_ff=d_ff,
        n_vacant_late=n_vacant_late,
        moe_bits=moe_bits,
        prune_frac=round(1.0 - (e_keep / float(E_orig)), 4),
        mean_retained_route_energy=round(float(np.mean(retained_fracs)), 4),
        est_core_gb_before=round(est_before, 2),
        est_core_gb_after=round(est_after, 2),
        wall_s=round(time.monotonic() - t0, 1),
        kept_expert_ids=kept_expert_ids,
        late_keep_masks=late_keep_masks,
    )


def export_compacted_qwen4_checkpoint(
    model,
    src_model_dir: Path,
    out_dir: Path,
    *,
    k_keep: int,
    num_experts: int | None = None,
    moe_bits: int = 4,
    group_size: int = 64,
) -> dict[str, Any]:
    """Export physically compacted `Qwen4-LeafCoder` as a standalone loadable MLX checkpoint.

    Drops unused vision & MTP weights, copies tokenizer + `tokenizer-compat/`, updates
    `config.json` (`moe_intermediate_size`, `num_experts`, `language_model_only=true`,
    4-bit quantization spec for `switch_mlp`), symlinks `ngram-table.safetensors` cleanly,
    and writes sharded safetensors.
    """
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy tokenizer & metadata files AND tokenizer-compat/ dir
    for item in src_model_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", "config.json", ".DS_Store", ".cache"):
            continue
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)
        elif item.is_dir() and item.name == "tokenizer-compat":
            dst_tc = out_dir / "tokenizer-compat"
            if dst_tc.exists():
                shutil.rmtree(dst_tc)
            shutil.copytree(item, dst_tc)

    # Symlink ngram-table.safetensors if present
    src_ngram = src_model_dir / "ngram-table.safetensors"
    dst_ngram = out_dir / "ngram-table.safetensors"
    if src_ngram.exists() and not dst_ngram.exists():
        dst_ngram.symlink_to(src_ngram)

    # 2. Update config.json cleanly
    cfg = json.loads((src_model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["language_model_only"] = True
    if "mlx_lm_extra_tensors" in cfg and "mtp_file" in cfg["mlx_lm_extra_tensors"]:
        cfg["mlx_lm_extra_tensors"].pop("mtp_file", None)
    cfg["text_config"]["moe_intermediate_size"] = int(k_keep)
    if num_experts is not None:
        cfg["text_config"]["num_experts"] = int(num_experts)
    qcfg = cfg.setdefault("quantization", {})
    n_layers = int(cfg["text_config"]["num_hidden_layers"])
    for li in range(n_layers):
        for pname in ("gate_proj", "up_proj", "down_proj"):
            qcfg[f"language_model.model.layers.{li}.mlp.switch_mlp.{pname}"] = {
                "bits": int(moe_bits),
                "group_size": int(group_size),
            }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 3. Save language_model weights cleanly in ~4 GB safetensors shards
    # Skip runtime-synthesized `.qkv_fused.` tensors and restore the original untouched
    # QSA `q_proj`/`k_proj`/`v_proj`/`indexer.index_qk_proj` tensors directly from src_model_dir!
    flat_dict: dict[str, mx.array] = {
        k: v
        for k, v in tree_flatten(model.parameters())
        if not k.startswith("vision_tower.")
        and not k.startswith("mtp.")
        and ".qkv_fused." not in k
    }
    src_idx_path = src_model_dir / "model.safetensors.index.json"
    if src_idx_path.exists():
        src_wmap = json.loads(src_idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        missing_by_shard: dict[str, list[str]] = {}
        for k, fname in src_wmap.items():
            if k.startswith("vision_tower.") or k.startswith("mtp.") or ".switch_mlp." in k or ".mlp.gate." in k:
                continue
            if k not in flat_dict:
                missing_by_shard.setdefault(fname, []).append(k)
        for fname, keys in missing_by_shard.items():
            sh = mx.load(str(src_model_dir / fname))
            for k in keys:
                if k in sh:
                    flat_dict[k] = sh[k]
    flat = list(flat_dict.items())
    max_shard_bytes = 4_000_000_000
    shards: list[dict[str, mx.array]] = []
    cur: dict[str, mx.array] = {}
    cur_b = 0
    total_bytes = 0
    for k, v in flat:
        nb = int(v.nbytes)
        if cur and (cur_b + nb > max_shard_bytes):
            shards.append(cur)
            cur = {}
            cur_b = 0
        cur[k] = v
        cur_b += nb
        total_bytes += nb
    if cur:
        shards.append(cur)

    weight_map: dict[str, str] = {}
    n_shards = len(shards)
    for idx, sh in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        mx.save_safetensors(str(out_dir / fname), sh)
        for k in sh:
            weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "out_dir": str(out_dir),
        "n_shards": n_shards,
        "core_safetensors_gb": round(total_bytes / 1e9, 2),
        "export_wall_s": round(time.monotonic() - t0, 1),
    }
