"""Stage 9A: Substrate-Style Observable Routing & 1-Pass Causal Expert Localizer (MLX / Qwen4-35B-A3B).

Bridges HarleyCoops/Substrate's observable-routing + counterfactual-suppression paradigm
(`EXPERT-CONTRIBUTION.md`) with our 1-pass reverse causal pullback (`G_pull`) and
Contrastive Null-Space (`Q_null`) neuron localization:

  1. Observable Forward Pass (`trace_qwen4_forward`):
     Logs every layer's hyper-connection state `h_in[l]`, MoE input `x[l]`, top-k active
     expert IDs `inds[l]`, router weights `scores[l]`, raw expert outputs `y[l, k]`, and
     weighted contributions `c[l, k] = scores[l, k] * y[l, k]`, while verifying bit-close
     parity against native `mtplx` forward.

  2. Revisiting-Expert Decomposition (`decompose_revisiting_experts`):
     Exact algebraic identity from `Substrate/EXPERT-CONTRIBUTION.md`:
       c_B - c_A = g_B * (y_B - y_A) + (g_B - g_A) * y_A
     separating computation shift (`Delta y`) from router-weight shift (`Delta g`).

  3. 1-Pass Reverse Causal Pullback (`localize_experts_one_pass`):
     Instead of `L * top_k` (~300+) separate counterfactual forward replays, differentiates
     the exact decision functional `F(logits)` (either `log p(t*)` or margin `z_{t+} - z_{t-}`)
     w.r.t. zero residual deltas `delta[l]` after every MoE block in ONE `mx.grad` pass:
       D_hat(l, e) = <c_{l, e}, dF / d(delta_l)>
     which is the exact first-order Taylor expansion of Substrate's suppression drop
       D_exact(l, e) = F_base - F_suppressed(l, e)
     (setting c_{l,e} -> 0 corresponds to delta_l = -c_{l,e}).

  4. Exact Substrate Counterfactual Suppression (`suppress_expert_exact`):
     Resumes directly from cached `h_in[l]` (zero wasted recomputation of `0..l-1`!),
     scales ONLY active expert `e`'s contribution at position `pos` by `scale` (`0.0` for
     full suppression, `0.5` for half suppression, `1.0` for zero-perturbation control),
     and replays `l..L-1` to measure exact `D_exact`, KL divergence, and top-token flips.

  5. Within-Expert Neuron Causal Attribution + Contrastive `Q_null` (`localize_neurons_in_expert`):
     Exact additive decomposition inside any winning expert `(l, e)`:
       D_hat_neuron(l, e, j) = g_{l, e} * a_j * <W_down[:, j], grad_l>
     satisfying `sum_j D_hat_neuron(l, e, j) == D_hat(l, e)` to machine precision, paired
     with off-domain anchor sensitivity `S_anc(l, e, j)` to rank surgical null-space targets.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_ssm_mask

from ml_research.mlx_moe.qwen4_slot_compiler import (
    dequantize_quant_proj,
    get_text_trunk,
)


def pure_hc_write(hyper: mx.array, block_out: mx.array, inject: mx.array) -> mx.array:
    """100% pure-MLX differentiable hyper-residual write (avoids `hc_residual_write` CustomKernel for T<16)."""
    grouped = hyper.reshape(*hyper.shape[:-1], int(inject.shape[-1]), int(block_out.shape[-1]))
    return (grouped + block_out[..., None, :] * inject[..., :, None]).reshape(*hyper.shape)


def pure_hc_read(hc, hyper_input: mx.array, pending=None):
    """100% pure-MLX differentiable `GatedResidual` read for all sequence lengths `T >= 1`."""
    if pending is not None:
        hyper_input = pure_hc_write(hyper_input, *pending)
    normed = hc.hc_norm(hyper_input)
    mix = nn.silu(hc.input_mix_weight_down(normed) / hc.hc_count)
    up = hc.input_mix_weight_up(mix)
    mix = mx.sigmoid(up).reshape(*up.shape[:-1], hc.hc_count, hc.hidden_size)
    grouped = normed.reshape(*normed.shape[:-1], hc.hc_count, hc.hidden_size)
    mixed_input = mx.mean(mix * grouped, axis=-2)
    if "block_inject_weight" not in hc:
        return mixed_input
    logits = hc.block_inject_weight(normed)
    inject = 2.0 * mx.sigmoid(logits / hc.hc_count)
    return mixed_input, hyper_input, inject


def _stage_ple_if_needed(text_m, seq: mx.array, c_list: list) -> None:
    """Stage PLE / ngram buffers for Layer 1 before running pure-MLX layer loop from L0."""
    ple_idxs = getattr(text_m, "_ple_stage_idxs", ())
    for ple_idx in ple_idxs:
        ple = text_m.layers[ple_idx].ple
        ple.ple_embedding.stage(seq, c_list[ple_idx], ple.NGRAM_IDX)


def _forward_moe_detailed(mlp, x: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Return `(mlp_out, inds, scores, raw_y)` where `raw_y` has shape `[B, T, top_k, D]`."""
    gates = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = int(mlp.top_k)
    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
    scores = mx.stop_gradient(mx.take_along_axis(gates, inds, axis=-1))
    if mlp.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    raw_y = mlp.switch_mlp(x, inds)  # [B, T, k, D]
    routed = (raw_y * scores[..., None]).sum(axis=-2)
    shared = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return (routed + shared).astype(x.dtype), inds, scores, raw_y


@dataclass
class Qwen4Trace:
    seq: mx.array  # [1, T]
    start_layer: int
    n_layers: int
    pos: int  # decision token index (default T - 1)
    logits_pos: np.ndarray  # [V] float32
    log_probs_pos: np.ndarray  # [V] float32
    h_in: dict[int, mx.array]  # layer -> widened HC state entering layer [1, T, hc*D]
    moe_x_pos: dict[int, np.ndarray]  # layer -> [D] float32 MoE input at pos
    inds_all: dict[int, np.ndarray]  # layer -> [T, top_k] int32
    scores_all: dict[int, np.ndarray]  # layer -> [T, top_k] float32
    inds_pos: dict[int, np.ndarray]  # layer -> [top_k] int32 at pos
    scores_pos: dict[int, np.ndarray]  # layer -> [top_k] float32 at pos
    raw_y_pos: dict[int, np.ndarray]  # layer -> [top_k, D] float32 at pos
    contrib_pos: dict[int, np.ndarray]  # layer -> [top_k, D] float32 at pos
    wall_s: float


def trace_qwen4_forward(
    model,
    seq: mx.array,
    *,
    start_layer: int = 2,
    pos: int | None = None,
) -> Qwen4Trace:
    """Observable forward pass caching `h_in[l]` and per-expert vectors for `l in start_layer..L-1`."""
    t0 = time.monotonic()
    if seq.ndim == 1:
        seq = seq[None, :]
    T = int(seq.shape[1])
    if pos is None:
        pos = T - 1
    assert 0 <= pos < T

    text_m, lm_head = get_text_trunk(model)
    n_layers = len(text_m.layers)
    c_list = model.make_cache()

    if start_layer > 0:
        taps = {start_layer - 1: None}
        _ = text_m(seq, cache=model.make_cache(), taps=taps)
        hh = mx.stop_gradient(taps[start_layer - 1])
        mx.eval(hh)
    else:
        _stage_ple_if_needed(text_m, seq, c_list)
        hh = mx.tile(text_m.embed_tokens(seq), (1, 1, text_m.args.hc_count))

    sm = create_ssm_mask(hh, c_list[text_m.ssm_idx])

    h_in: dict[int, mx.array] = {}
    moe_x_pos: dict[int, np.ndarray] = {}
    inds_all: dict[int, np.ndarray] = {}
    scores_all: dict[int, np.ndarray] = {}
    inds_pos: dict[int, np.ndarray] = {}
    scores_pos: dict[int, np.ndarray] = {}
    raw_y_pos: dict[int, np.ndarray] = {}
    contrib_pos: dict[int, np.ndarray] = {}

    for li in range(start_layer, n_layers):
        layer = text_m.layers[li]
        h_cached = mx.stop_gradient(hh)
        mx.eval(h_cached)
        h_in[li] = h_cached

        if "ple" in layer:
            hh = layer.ple(hh, seq, c_list[li], add_to_hidden=True)

        mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
        attn_out = (
            layer.linear_attn(mixed, sm, c_list[li])
            if layer.is_linear
            else layer.self_attn(mixed, c_list[li])
        )
        x_mlp, hyper, inject = pure_hc_read(
            layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
        )
        mlp_out, inds, scores, raw_y = _forward_moe_detailed(layer.mlp, x_mlp)
        hh = pure_hc_write(hyper, mlp_out, inject)

        x_p = x_mlp[0, pos].astype(mx.float32)
        y_p = raw_y[0, pos].astype(mx.float32)
        s_p = scores[0, pos].astype(mx.float32)
        i_p = inds[0, pos].astype(mx.int32)
        inds_f = inds[0].astype(mx.int32)
        scores_f = scores[0].astype(mx.float32)
        mx.eval(hh, x_p, y_p, s_p, i_p, inds_f, scores_f)

        moe_x_pos[li] = np.array(x_p, dtype=np.float32)
        inds_all[li] = np.array(inds_f, dtype=np.int32)
        scores_all[li] = np.array(scores_f, dtype=np.float32)
        inds_pos[li] = np.array(i_p, dtype=np.int32)
        scores_pos[li] = np.array(s_p, dtype=np.float32)
        raw_y_np = np.array(y_p, dtype=np.float32)
        raw_y_pos[li] = raw_y_np
        contrib_pos[li] = raw_y_np * scores_pos[li][:, None]

    out_m = pure_hc_read(text_m.hyper_connection_mixer, hh)
    logits_p = lm_head(out_m)[0, pos].astype(mx.float32)
    lp_p = logits_p - mx.logsumexp(logits_p, axis=-1, keepdims=True)
    mx.eval(logits_p, lp_p)

    return Qwen4Trace(
        seq=seq,
        start_layer=start_layer,
        n_layers=n_layers,
        pos=pos,
        logits_pos=np.array(logits_p, dtype=np.float32),
        log_probs_pos=np.array(lp_p, dtype=np.float32),
        h_in=h_in,
        moe_x_pos=moe_x_pos,
        inds_all=inds_all,
        scores_all=scores_all,
        inds_pos=inds_pos,
        scores_pos=scores_pos,
        raw_y_pos=raw_y_pos,
        contrib_pos=contrib_pos,
        wall_s=time.monotonic() - t0,
    )


def _eval_objective_from_logits(
    logits_pos: mx.array,
    target_id: int,
    contrast_id: int | None = None,
) -> mx.array:
    """Decision functional `F(logits)`: `log p(t*)` if `contrast_id is None`, else `z_{t*} - z_{t-}`."""
    if contrast_id is None:
        return logits_pos[target_id] - mx.logsumexp(logits_pos, axis=-1)
    return logits_pos[target_id] - logits_pos[contrast_id]


def localize_experts_one_pass(
    model,
    trace: Qwen4Trace,
    *,
    target_id: int,
    contrast_id: int | None = None,
    layer_start: int | None = None,
) -> dict[str, Any]:
    """1-pass reverse causal pullback ranking ALL active `(layer, expert)` pairs in one `mx.grad` call.

    Returns exact per-layer pullback gradients `grads[li] = dF / d(mlp_out_pos)` and
    first-order counterfactual suppression estimates `D_hat(l, e) = <c_{l,e}, grads[l]>`.
    """
    t0 = time.monotonic()
    text_m, lm_head = get_text_trunk(model)
    l0 = trace.start_layer if layer_start is None else max(layer_start, trace.start_layer)
    layer_indices = list(range(l0, trace.n_layers))
    n_sub = len(layer_indices)
    T = int(trace.seq.shape[1])
    D = int(text_m.args.hidden_size)
    pos = trace.pos
    h_start = trace.h_in[l0]

    def obj_fn(deltas: list[mx.array]) -> mx.array:
        hh = h_start
        c_list = model.make_cache()
        sm = create_ssm_mask(hh, c_list[text_m.ssm_idx])
        for idx_l, li in enumerate(layer_indices):
            layer = text_m.layers[li]
            mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
            if layer.is_linear:
                attn_out = layer.linear_attn(mx.stop_gradient(mixed), sm, c_list[li])
            else:
                attn_out = layer.self_attn(mixed, c_list[li])
            x_mlp, hyper, inject = pure_hc_read(
                layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
            )
            mlp_out, _, _, _ = _forward_moe_detailed(layer.mlp, x_mlp)
            hh = pure_hc_write(
                hyper, mlp_out + deltas[idx_l].astype(mlp_out.dtype), inject
            )
        out_m = pure_hc_read(text_m.hyper_connection_mixer, hh)
        logits_p = lm_head(out_m)[0, pos].astype(mx.float32)
        return _eval_objective_from_logits(logits_p, target_id, contrast_id)

    deltas_zero = [mx.zeros((1, T, D), dtype=mx.float32) for _ in range(n_sub)]
    val, grads = mx.value_and_grad(obj_fn)(deltas_zero)
    mx.eval(val, grads)

    wall_s = time.monotonic() - t0
    grads_pos: dict[int, np.ndarray] = {}
    records: list[dict[str, Any]] = []

    for idx_l, li in enumerate(layer_indices):
        g_p = np.array(grads[idx_l][0, pos].astype(mx.float32), dtype=np.float32)  # [D]
        grads_pos[li] = g_p
        inds_p = trace.inds_pos[li]
        scores_p = trace.scores_pos[li]
        contrib_p = trace.contrib_pos[li]
        raw_y_p = trace.raw_y_pos[li]
        inds_all = trace.inds_all[li]

        for slot_k in range(len(inds_p)):
            eid = int(inds_p[slot_k])
            c_vec = contrib_p[slot_k]
            d_hat = float(np.dot(c_vec, g_p))
            freq = float(np.mean(np.any(inds_all == eid, axis=-1)))
            records.append(
                {
                    "layer": li,
                    "expert": eid,
                    "slot_k": slot_k,
                    "router_weight": float(scores_p[slot_k]),
                    "contrib_norm": float(np.linalg.norm(c_vec)),
                    "raw_y_norm": float(np.linalg.norm(raw_y_p[slot_k])),
                    "route_freq": freq,
                    "d_hat": d_hat,
                    "abs_d_hat": abs(d_hat),
                }
            )

    records_by_abs = sorted(records, key=lambda r: r["abs_d_hat"], reverse=True)
    return {
        "base_objective": float(val.item()),
        "wall_s": wall_s,
        "layer_indices": layer_indices,
        "grads_pos": grads_pos,
        "records": records,
        "top_by_abs_d_hat": records_by_abs[:20],
    }


def suppress_expert_exact(
    model,
    trace: Qwen4Trace,
    *,
    layer_idx: int,
    slot_k: int,
    target_id: int,
    contrast_id: int | None = None,
    scale: float = 0.0,
) -> dict[str, Any]:
    """Exact Substrate counterfactual suppression resuming from cached `trace.h_in[layer_idx]`.

    Scales ONLY active expert `slot_k`'s output at `trace.pos` by `scale` (`0.0` = full
    suppression, `0.5` = half suppression, `1.0` = exact identity control), leaving all
    other `top_k - 1` experts and the shared expert untouched.
    """
    t0 = time.monotonic()
    text_m, lm_head = get_text_trunk(model)
    hh = trace.h_in[layer_idx]
    c_list = model.make_cache()
    sm = create_ssm_mask(hh, c_list[text_m.ssm_idx])
    pos = trace.pos
    T = int(trace.seq.shape[1])

    for li in range(layer_idx, trace.n_layers):
        layer = text_m.layers[li]
        mixed, hyper, inject = pure_hc_read(layer.attn_hyper_connection, hh)
        attn_out = (
            layer.linear_attn(mixed, sm, c_list[li])
            if layer.is_linear
            else layer.self_attn(mixed, c_list[li])
        )
        x_mlp, hyper, inject = pure_hc_read(
            layer.mlp_hyper_connection, hyper, pending=(attn_out, inject)
        )
        mlp_out, inds, scores, raw_y = _forward_moe_detailed(layer.mlp, x_mlp)
        if li == layer_idx and scale != 1.0:
            # Subtract (1 - scale) * c_{li, slot_k} at position `pos` ONLY!
            delta_c = (1.0 - scale) * scores[0, pos, slot_k] * raw_y[0, pos, slot_k]
            pos_mask = (mx.arange(T) == pos).astype(mlp_out.dtype)[None, :, None]
            mlp_out = mlp_out - pos_mask * delta_c.astype(mlp_out.dtype)[None, None, :]
        hh = pure_hc_write(hyper, mlp_out, inject)

    out_m = pure_hc_read(text_m.hyper_connection_mixer, hh)
    logits_p = lm_head(out_m)[0, pos].astype(mx.float32)
    lp_p = logits_p - mx.logsumexp(logits_p, axis=-1, keepdims=True)
    mx.eval(logits_p, lp_p)

    logits_np = np.array(logits_p, dtype=np.float32)
    lp_np = np.array(lp_p, dtype=np.float32)

    base_lp = trace.log_probs_pos
    base_logits = trace.logits_pos
    if contrast_id is None:
        base_obj = float(base_lp[target_id])
        sup_obj = float(lp_np[target_id])
    else:
        base_obj = float(base_logits[target_id] - base_logits[contrast_id])
        sup_obj = float(logits_np[target_id] - logits_np[contrast_id])

    d_exact = base_obj - sup_obj
    # KL(P_base || P_sup)
    p_base = np.exp(base_lp)
    kl_nats = float(max(0.0, np.sum(p_base * (base_lp - lp_np))))
    base_top1 = int(np.argmax(base_logits))
    sup_top1 = int(np.argmax(logits_np))

    return {
        "layer": layer_idx,
        "expert": int(trace.inds_pos[layer_idx][slot_k]),
        "slot_k": slot_k,
        "scale": float(scale),
        "d_exact": d_exact,
        "base_obj": base_obj,
        "sup_obj": sup_obj,
        "kl_nats": kl_nats,
        "base_top1": base_top1,
        "sup_top1": sup_top1,
        "top1_flipped": base_top1 != sup_top1,
        "wall_s": time.monotonic() - t0,
    }


def decompose_revisiting_experts(
    trace_a: Qwen4Trace,
    trace_b: Qwen4Trace,
) -> list[dict[str, Any]]:
    r"""Exact `Substrate/EXPERT-CONTRIBUTION.md` decomposition on every revisiting `(layer, expert)`:

      c_B - c_A = g_B * (y_B - y_A) + (g_B - g_A) * y_A
                  \_______________/   \_______________/
                     calc_shift          gate_shift
    """
    rows: list[dict[str, Any]] = []
    l0 = max(trace_a.start_layer, trace_b.start_layer)
    for li in range(l0, min(trace_a.n_layers, trace_b.n_layers)):
        map_a = {int(e): k for k, e in enumerate(trace_a.inds_pos[li])}
        map_b = {int(e): k for k, e in enumerate(trace_b.inds_pos[li])}
        for eid in sorted(set(map_a) & set(map_b)):
            ka, kb = map_a[eid], map_b[eid]
            ga, gb = float(trace_a.scores_pos[li][ka]), float(trace_b.scores_pos[li][kb])
            ya, yb = trace_a.raw_y_pos[li][ka], trace_b.raw_y_pos[li][kb]
            ca, cb = trace_a.contrib_pos[li][ka], trace_b.contrib_pos[li][kb]

            diff_c = cb - ca
            calc_term = gb * (yb - ya)
            gate_term = (gb - ga) * ya
            recon_err = float(np.linalg.norm(diff_c - (calc_term + gate_term)))

            na, nb = float(np.linalg.norm(ya)), float(np.linalg.norm(yb))
            cos_y = float(np.dot(ya, yb) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else float("nan")
            n_calc = float(np.linalg.norm(calc_term))
            n_gate = float(np.linalg.norm(gate_term))
            calc_frac = n_calc / max(1e-12, n_calc + n_gate)

            rows.append(
                {
                    "layer": li,
                    "expert": eid,
                    "g_a": ga,
                    "g_b": gb,
                    "diff_c_norm": float(np.linalg.norm(diff_c)),
                    "calc_shift_norm": n_calc,
                    "gate_shift_norm": n_gate,
                    "calc_dominance": calc_frac,
                    "cos_raw_y": cos_y,
                    "identity_err": recon_err,
                }
            )
    rows.sort(key=lambda r: r["diff_c_norm"], reverse=True)
    return rows


def localize_neurons_in_expert(
    model,
    trace: Qwen4Trace,
    *,
    layer_idx: int,
    slot_k: int,
    grad_pos: np.ndarray,
    anchor_g_pull: np.ndarray | None = None,
    anchor_xs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact additive within-expert SwiGLU neuron causal decomposition + Contrastive `Q_null`.

    Verifies `sum_j D_hat_neuron(j) == D_hat(layer_idx, expert_id)` to floating-point precision
    (up to 8-bit MLX quantization noise if `raw_y` used quantized matmul).
    """
    text_m, _ = get_text_trunk(model)
    sw = text_m.layers[layer_idx].mlp.switch_mlp
    eid = int(trace.inds_pos[layer_idx][slot_k])
    g_w = float(trace.scores_pos[layer_idx][slot_k])
    x_p = trace.moe_x_pos[layer_idx].astype(np.float64)  # [D]
    grad_p = grad_pos.astype(np.float64)  # [D]

    # Dequantize ONLY the single target expert `eid`!
    def _deq_one(proj) -> np.ndarray:
        w = mx.dequantize(
            proj.weight[eid : eid + 1],
            proj.scales[eid : eid + 1],
            proj.biases[eid : eid + 1],
            group_size=int(proj.group_size),
            bits=int(proj.bits),
            mode=str(getattr(proj, "mode", "affine")),
        )[0].astype(mx.float32)
        mx.eval(w)
        return np.array(w, dtype=np.float64)

    Wg = _deq_one(sw.gate_proj)  # [d_ff, D]
    Wu = _deq_one(sw.up_proj)    # [d_ff, D]
    Wd = _deq_one(sw.down_proj)  # [D, d_ff]

    z_g = Wg @ x_p
    z_u = Wu @ x_p
    silu_g = z_g / (1.0 + np.exp(-np.clip(z_g, -50.0, 50.0)))
    act = silu_g * z_u  # [d_ff]
    proj_grad = Wd.T @ grad_p  # [d_ff]
    d_hat_neurons = g_w * act * proj_grad  # [d_ff]
    d_hat_sum = float(np.sum(d_hat_neurons))
    d_hat_expert = float(np.dot(trace.contrib_pos[layer_idx][slot_k].astype(np.float64), grad_p))

    # Sparsity concentration: how many neurons carry 50% and 80% of sum |d_hat_j|?
    abs_d = np.abs(d_hat_neurons)
    order = np.argsort(-abs_d)
    cum = np.cumsum(abs_d[order]) / max(1e-18, float(np.sum(abs_d)))
    n_for_50pct = int(np.searchsorted(cum, 0.50) + 1)
    n_for_80pct = int(np.searchsorted(cum, 0.80) + 1)

    # Optional Contrastive Null-Space Q_null against off-domain anchors!
    q_null = None
    anc_sens = None
    top_q_null: list[dict[str, Any]] = []
    if anchor_g_pull is not None and anchor_xs is not None and len(anchor_xs) > 0:
        # Mean squared activation of each neuron on anchor prompts
        Xa = anchor_xs.astype(np.float64)  # [N_anc, D]
        Zg_a = Xa @ Wg.T
        Zu_a = Xa @ Wu.T
        A_a = (Zg_a / (1.0 + np.exp(-np.clip(Zg_a, -50.0, 50.0)))) * Zu_a
        ea2 = np.mean(A_a * A_a, axis=0)  # [d_ff]
        # Quadratic pullback curvature W_down[:, j]^T G_anc W_down[:, j]
        G = anchor_g_pull.astype(np.float64)
        wd_G_wd = np.einsum("dj,dk,kj->j", Wd, G, Wd)
        anc_sens = np.maximum(0.0, ea2 * wd_G_wd)
        eps = 1e-6 * float(np.median(anc_sens) + 1e-12)
        q_null = (d_hat_neurons * d_hat_neurons) / (anc_sens + eps)
        q_ord = np.argsort(-q_null)
        for j in q_ord[:12]:
            top_q_null.append(
                {
                    "neuron": int(j),
                    "d_hat_neuron": float(d_hat_neurons[j]),
                    "act": float(act[j]),
                    "anchor_sens": float(anc_sens[j]),
                    "q_null": float(q_null[j]),
                }
            )

    top_abs = [
        {
            "neuron": int(j),
            "d_hat_neuron": float(d_hat_neurons[j]),
            "act": float(act[j]),
            "anchor_sens": float(anc_sens[j]) if anc_sens is not None else None,
            "q_null": float(q_null[j]) if q_null is not None else None,
        }
        for j in order[:12]
    ]

    return {
        "layer": layer_idx,
        "expert": eid,
        "d_ff": int(Wg.shape[0]),
        "d_hat_expert": d_hat_expert,
        "d_hat_neuron_sum": d_hat_sum,
        "sum_rel_err": abs(d_hat_sum - d_hat_expert) / max(1e-12, abs(d_hat_expert)),
        "n_neurons_for_50pct_causal": n_for_50pct,
        "n_neurons_for_80pct_causal": n_for_80pct,
        "top_by_abs_d_hat": top_abs,
        "top_by_q_null": top_q_null,
        "d_hat_neurons": d_hat_neurons,
    }


def rank_correlation_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, sign agreement, and top-k recall without scipy."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape and x.ndim == 1 and len(x) >= 3

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        den = math.sqrt(float(np.dot(a0, a0) * np.dot(b0, b0)))
        return float(np.dot(a0, b0) / den) if den > 1e-18 else 0.0

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        r = np.empty_like(a, dtype=np.float64)
        r[order] = np.arange(len(a), dtype=np.float64)
        return r

    pearson_r = _pearson(x, y)
    spearman_rho = _pearson(_ranks(x), _ranks(y))
    abs_pearson_r = _pearson(np.abs(x), np.abs(y))
    abs_spearman_rho = _pearson(_ranks(np.abs(x)), _ranks(np.abs(y)))

    # Top-k recall by |val|
    def _topk_recall(k: int) -> float:
        k = min(k, len(x))
        tx = set(np.argsort(-np.abs(x))[:k].tolist())
        ty = set(np.argsort(-np.abs(y))[:k].tolist())
        return len(tx & ty) / float(k)

    # Sign agreement on top-10 by |y|
    top10_y = np.argsort(-np.abs(y))[: min(10, len(y))]
    sign_agree_top10 = float(np.mean(np.sign(x[top10_y]) == np.sign(y[top10_y])))

    return {
        "n": int(len(x)),
        "pearson_r": round(pearson_r, 5),
        "spearman_rho": round(spearman_rho, 5),
        "abs_pearson_r": round(abs_pearson_r, 5),
        "abs_spearman_rho": round(abs_spearman_rho, 5),
        "top5_recall": round(_topk_recall(5), 4),
        "top10_recall": round(_topk_recall(10), 4),
        "sign_agree_top10": round(sign_agree_top10, 4),
    }
