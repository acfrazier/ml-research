"""Stage 8: Inkling-2-Mini (3-Pass Looped-Core Hybrid MoE) Unlooped Exit-Layer Carver & Cartridge Compiler.

Targets ONLY the 6 unlooped exit layers (`L18..L23`, visits `42..47`) of `Inkling-2-Mini`
(`Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`), keeping 100% of:
  - Entry layers `L0..L5` (visits `0..5`)
  - Entire 3-pass looped reasoning core `L6..L17` (visits `6..41`, 36 virtual layers!)
  - All attention, short-conv, AttnRes depth readers, routers, embeddings, and unembed
bit-for-bit frozen!

Inkling-2-Mini MoE specifics handled natively:
  - `128` routed experts/layer, `top_k = 8`, `n_shared_experts = 0`, `D = 2304`, `d_ff = 1152`
  - Sigmoid router with learned bias & `route_scale = 8.0`:
        scores = sigmoid(x @ router.T)
        selected = top8(scores + bias)
        prob = scores[selected] / (sum(scores[selected]) + 1e-20) * 8.0
  - Interleaved `gate_up` weights (`[128, 2*1152, 2304]`): `0::2` = gate, `1::2` = up
  - Softcapped SwiGLU activation (`gate_cap = 4.0`, `up_cap = 25.0`):
        act(g, u) = (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))
  - Native `mxfp8` (`bits=8, group_size=32`) materialization straight into `PackedExperts` —
    zero runtime wrapper, zero extra parameters!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mtplx.models.inkling.head import vocabulary_logits
from mtplx.models.inkling.model import linear, norm, read_blocks
from mtplx.models.inkling.precision import decoded_experts
from mtplx.models.inkling.projection import stock_messages


# ---------------------------------------------------------------------------
# Pure-MLX Differentiable Exit-Layer Helpers (L18..L23)
# ---------------------------------------------------------------------------


def pure_short_conv(x: mx.array, weight: mx.array, add: mx.array | None = None, out_dtype=None) -> mx.array:
    """Exact pure-MLX 4-tap causal depthwise short-conv matching `Convolution.__call__`."""
    K = int(weight.shape[0])
    xf = x.astype(mx.float32)
    pad = mx.zeros((xf.shape[0], K - 1, xf.shape[2]), dtype=mx.float32)
    history = mx.concatenate([pad, xf], axis=1)
    weighted = mx.conv1d(history, weight.astype(mx.float32).T[:, :, None], groups=xf.shape[-1])
    out = ((xf + weighted) / math.sqrt(K + 1)).astype(x.dtype)
    if out_dtype is None:
        return out
    joined = out.astype(mx.float32)
    if add is not None:
        joined = joined + add.astype(mx.float32)
    return joined.astype(out_dtype)


def pure_head_inkling(model, h: mx.array) -> mx.array:
    """Differentiable vocabulary logits with Inkling's final logit softcapping."""
    cap = model.config["final_logit_softcapping"]
    lg = vocabulary_logits(
        h.astype(model.embed_tokens.weight.dtype),
        model.unembed,
        model.config["unpadded_vocab_size"],
        metal=False,
    )
    return mx.tanh(lg / cap) * cap if cap else lg


def route_inkling(mlp, hidden: mx.array) -> tuple[mx.array, mx.array]:
    """Exact Inkling sigmoid+bias top-8 routing returning `(selected [B,T,8], prob [B,T,8])`."""
    B, T, D = hidden.shape
    flat = hidden.reshape(-1, D)
    scores = mx.sigmoid(linear(flat.astype(mx.float32), mlp.router))
    selected = mx.stop_gradient(
        mx.argpartition(-(scores + mlp.bias), kth=mlp.count - 1, axis=-1)[:, : mlp.count]
    )
    prob = mx.stop_gradient(mx.take_along_axis(scores, selected, axis=-1))
    prob = prob / (prob.sum(axis=-1, keepdims=True) + 1e-20) * float(mlp.scale)
    return selected.reshape(B, T, mlp.count), prob.reshape(B, T, mlp.count)


def softcapped_swiglu_mx(G: mx.array, U: mx.array, gate_cap: float, up_cap: float) -> mx.array:
    """Exact Inkling Softcapped SwiGLU activation."""
    return (gate_cap * mx.tanh(G / gate_cap) * mx.sigmoid(G)) * (up_cap * mx.tanh(U / up_cap))


def softcapped_swiglu_np(G: np.ndarray, U: np.ndarray, gate_cap: float, up_cap: float) -> np.ndarray:
    """FP64 NumPy exact Inkling Softcapped SwiGLU for Cholesky Delta-Ridge carving."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(G, -40.0, 40.0)))
    return (gate_cap * np.tanh(G / gate_cap) * sig) * (up_cap * np.tanh(U / up_cap))


def forward_logits_inkling(model, tok_ids: mx.array) -> mx.array:
    if tok_ids.ndim == 1:
        tok_ids = tok_ids[None, :]
    return model(tok_ids, cache=model.make_cache())


def eval_nll_inkling(
    model,
    seqs: list[mx.array],
    *,
    label_starts: list[int] | None = None,
) -> float:
    tot_loss = 0.0
    tot_toks = 0
    for i, seq in enumerate(seqs):
        if seq.ndim == 1:
            seq = seq[None, :]
        T = int(seq.shape[1])
        if T < 2:
            continue
        logits = forward_logits_inkling(model, seq)[:, :-1, :].astype(mx.float32)
        targets = seq[:, 1:]
        start = 0 if label_starts is None else max(0, min(label_starts[i] - 1, T - 2))
        sl = logits[:, start:, :]
        st = targets[:, start:]
        n_tok = int(st.size)
        if n_tok <= 0:
            continue
        loss = nn.losses.cross_entropy(sl, st, reduction="sum")
        mx.eval(loss)
        tot_loss += float(loss.item())
        tot_toks += n_tok
    return tot_loss / float(max(1, tot_toks))


def cache_reference_logprobs_inkling(
    model,
    seqs: list[mx.array],
    *,
    positions_tail: int = 16,
) -> list[mx.array]:
    refs: list[mx.array] = []
    for seq in seqs:
        if seq.ndim == 1:
            seq = seq[None, :]
        logits = forward_logits_inkling(model, seq)[:, -positions_tail:, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(logp)
        refs.append(logp)
    return refs


def eval_kl_vs_reference_inkling(
    model,
    ref_logprobs: list[mx.array],
    seqs: list[mx.array],
    *,
    positions_tail: int = 16,
) -> dict[str, Any]:
    kl_sum = 0.0
    n_pos = 0
    argmax_hits = 0
    for seq, ref_lp in zip(seqs, ref_logprobs):
        if seq.ndim == 1:
            seq = seq[None, :]
        logits = forward_logits_inkling(model, seq)[:, -positions_tail:, :].astype(mx.float32)
        cur_lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        ref_p = mx.exp(ref_lp)
        kl = mx.sum(ref_p * (ref_lp - cur_lp), axis=-1)
        hits = mx.sum(mx.argmax(ref_lp, axis=-1) == mx.argmax(cur_lp, axis=-1))
        mx.eval(kl, hits)
        kl_sum += float(mx.sum(kl).item())
        argmax_hits += int(hits.item())
        n_pos += int(kl.size)
    return {
        "mean_kl_nats": round(max(0.0, kl_sum / float(max(1, n_pos))), 5),
        "argmax_match_rate": round(argmax_hits / float(max(1, n_pos)), 4),
        "n_positions": n_pos,
    }


def generate_greedy_inkling(
    model,
    tok,
    prompt: str,
    *,
    max_tokens: int = 1450,
) -> str:
    """Fast deterministic greedy decode on Inkling-2-Mini stopping cleanly at `<|end_message|>` / EOS."""
    ids = mx.array([tok.encode(prompt, add_special_tokens=False)], dtype=mx.int32)
    cache = model.make_cache()
    logits = model(ids, cache=cache, logits_keep=1)
    mx.eval(logits)
    stop_ids = set(tok.eos_token_ids)
    end_msg_id = tok.convert_tokens_to_ids("<|end_message|>")
    if isinstance(end_msg_id, int) and end_msg_id >= 0:
        stop_ids.add(end_msg_id)
    out_ids: list[int] = []
    for _ in range(max_tokens):
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        if nxt in stop_ids:
            break
        out_ids.append(nxt)
        logits = model(mx.array([[nxt]], dtype=mx.int32), cache=cache, logits_keep=1)
        mx.eval(logits)
    return tok.decode(out_ids)


# ---------------------------------------------------------------------------
# PackedExperts Snapshot / Restore / Dequant / Requant (mxfp8)
# ---------------------------------------------------------------------------


def decode_packed_experts(pe) -> mx.array:
    """Decode `PackedExperts` to dense `float32` tensor (`[E, out_dim, in_dim]`)."""
    if pe.affine is not None:
        w = pe.affine
        return mx.dequantize(
            w.codes, w.scales, w.biases, bits=int(w.bits), group_size=int(w.group_size)
        ).astype(mx.float32)
    return decoded_experts(pe.codes, pe.scales, pe.mode, pe.outer).astype(mx.float32)


def requantize_packed_experts_mxfp8(pe, w_dense: mx.array) -> None:
    """Pack dense weights into native `mxfp8` (`bits=8, group_size=32`) directly on `PackedExperts`."""
    wq, sc = mx.quantize(w_dense.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    mx.eval(wq, sc)
    pe.affine = None
    pe.mode = "mxfp8"
    pe.codes = wq
    pe.scales = sc
    pe.outer = None


def snapshot_inkling_experts(model, layer_indices: list[int]) -> dict[int, dict[str, tuple]]:
    snap: dict[int, dict[str, tuple]] = {}
    for li in layer_indices:
        mlp = model.layers[li].experts
        lmap = {}
        for pname in ("gate_up", "down"):
            pe = getattr(mlp, pname)
            c = mx.array(pe.codes)
            s = mx.array(pe.scales)
            o = None if pe.outer is None else mx.array(pe.outer)
            mx.eval(c, s)
            if o is not None:
                mx.eval(o)
            lmap[pname] = (pe.mode, c, s, o)
        snap[li] = lmap
    return snap


def restore_inkling_experts(model, snap: dict[int, dict[str, tuple]]) -> None:
    for li, lmap in snap.items():
        mlp = model.layers[li].experts
        for pname, (mode, c, s, o) in lmap.items():
            pe = getattr(mlp, pname)
            pe.affine = None
            pe.mode = mode
            pe.codes = mx.array(c)
            pe.scales = mx.array(s)
            pe.outer = None if o is None else mx.array(o)
            mx.eval(pe.codes, pe.scales)
            if pe.outer is not None:
                mx.eval(pe.outer)


def cache_exit_prefixes_inkling(
    model,
    seqs: list[mx.array],
    exit_visit_start: int = 42,
) -> list[tuple[mx.array, list[mx.array]]]:
    """Run frozen `L0..L5` + all 3 passes of looped core `L6..L17` ONCE and cache `(x18, closed18)`."""
    out: list[tuple[mx.array, list[mx.array]]] = []
    for seq in seqs:
        if seq.ndim == 1:
            seq = seq[None, :]
        cache_p = model.make_cache()
        closed: list[mx.array] = []
        x = model.embed_tokens(seq)
        messages = entry = entry_blocks = None
        for visit in range(exit_visit_start):
            index = model.visit_order[visit]
            if index == model.start:
                if visit == model.start:
                    entry, entry_blocks, messages = x, list(closed), None
                else:
                    prior = [*closed[len(entry_blocks) + 1 :], x]
                    messages = mx.fast.rms_norm(
                        mx.stack(prior, axis=-2).astype(mx.float32), None, model.eps
                    )
                    x, closed = entry, list(entry_blocks)
            msg = (
                stock_messages(
                    model.message_queries[index - model.start], messages, x.shape[-1] ** -0.5
                )
                if (model.start <= index < model.end and messages is not None)
                else None
            )
            x = model.layers[index](x, closed, cache_p[2 * visit], cache_p[2 * visit + 1], msg)
        x_out = mx.stop_gradient(x)
        cl_out = [mx.stop_gradient(c) for c in closed]
        mx.eval(x_out, *cl_out)
        out.append((x_out, cl_out))
    return out


# ---------------------------------------------------------------------------
# Stage 8A: Surgical Zero-SGD Delta-Ridge Carving on Unlooped Exit Layers L18..L23
# ---------------------------------------------------------------------------


@dataclass
class InklingCarveReport:
    layer_indices: list[int]
    prune_frac: float
    num_experts: int
    d_ff: int
    k_keep_per_expert: int
    total_target_neurons: int
    kept_neurons: int
    carved_vacant_neurons: int
    mean_rel_recon_err: float
    layer_rel_recon_errs: dict[int, float]
    wall_s: float
    keep_masks: dict[int, np.ndarray]  # layer -> bool [E, d_ff]


def compute_inkling_exit_g_pull(
    model,
    cal_seqs: list[mx.array],
    layer_indices: list[int],
    *,
    exit_visit_start: int = 42,
    max_tokens_per_seq: int = 256,
) -> tuple[dict[int, np.ndarray], float]:
    """Compute exact FP64 consumer-pullback metric `G_pull[l]` for unlooped exit layers `L18..L23`."""
    t0 = time.monotonic()
    D = int(model.config["hidden_size"])
    n_tail = len(layer_indices)
    g_accum = {li: np.zeros((D, D), dtype=np.float64) for li in layer_indices}
    n_tok_total = 0

    def loss_with_deltas(
        deltas: list[mx.array],
        x_in: mx.array,
        cl_in: list[mx.array],
        tok_ids: mx.array,
    ) -> mx.array:
        xx = x_in
        cl = list(cl_in)
        c_tail = model.make_cache()
        for off, li in enumerate(layer_indices):
            visit = exit_visit_start + off
            layer = model.layers[li]
            read = (
                read_blocks(
                    cl, xx, layer.attn_query, layer.eps, layer.cfg["attn_res_normalize_values"]
                )
                if layer.attn_query is not None
                else xx[..., None, :]
            )
            if layer.sliding:
                q = k = v = norm(read[..., 0, :], layer.qkv_norm[0], layer.eps).astype(xx.dtype)
            else:
                q, k, v = [
                    norm(read[..., i, :], layer.qkv_norm[i], layer.eps).astype(xx.dtype)
                    for i in range(3)
                ]
            attn = mx.stop_gradient(
                layer.attention(q, k, v, c_tail[2 * visit], c_tail[2 * visit + 1], None)
            )
            residual = pure_short_conv(
                attn,
                layer.convs[2].weight,
                add=None if layer.boundary else xx,
                out_dtype=mx.float32,
            )
            if layer.boundary:
                cl.append(xx)
            ffn = read_blocks(
                cl, residual, layer.mlp_query, layer.eps, layer.cfg["attn_res_normalize_values"]
            )[..., 0, :]
            ffn_in = norm(ffn, layer.ffn_norm, layer.eps).astype(xx.dtype)
            routed = mx.stop_gradient(layer.experts.stock(ffn_in)) + deltas[off].astype(xx.dtype)
            xx = pure_short_conv(routed, layer.convs[3].weight, add=residual, out_dtype=xx.dtype)
        last = read_blocks(
            cl, xx, model.final_query, model.eps, model.config["attn_res_normalize_values"]
        )[..., 0, :]
        hidden = norm(last, model.final_norm, model.eps).astype(xx.dtype)
        logits = pure_head_inkling(model, hidden)[:, :-1, :].astype(mx.float32)
        return nn.losses.cross_entropy(logits, tok_ids[:, 1:], reduction="sum")

    grad_fn = mx.grad(loss_with_deltas, argnums=0)
    cal_trim = [
        (s[None, :] if s.ndim == 1 else s)[:, :max_tokens_per_seq]
        for s in cal_seqs
        if int(s.size) >= 4
    ]
    prefixes = cache_exit_prefixes_inkling(model, cal_trim, exit_visit_start=exit_visit_start)

    for seq, (x_in, cl_in) in zip(cal_trim, prefixes):
        T = int(seq.shape[1])
        deltas = [mx.zeros((1, T, D), dtype=mx.float32) for _ in range(n_tail)]
        grads = grad_fn(deltas, x_in, cl_in, seq)
        mx.eval(grads)
        n_valid = T - 1
        n_tok_total += n_valid
        for off, li in enumerate(layer_indices):
            g_np = np.array(grads[off][0, :n_valid, :].astype(mx.float32), dtype=np.float64)
            g_accum[li] += g_np.T @ g_np

    denom = float(max(1, n_tok_total))
    return {li: g_accum[li] / denom for li in layer_indices}, time.monotonic() - t0


def carve_inkling_exit_layers(
    model,
    cal_seqs: list[mx.array],
    *,
    layer_indices: list[int] | None = None,
    exit_visit_start: int = 42,
    prune_frac: float = 0.0625,
    max_tokens_per_seq: int = 256,
    ridge_scale: float = 1e-3,
    verbose: bool = True,
) -> InklingCarveReport:
    """Zero-SGD Cascading FP64 Delta-Ridge Carving on Inkling-2-Mini unlooped exit layers (`L18..L23`)."""
    t0 = time.monotonic()
    if layer_indices is None:
        layer_indices = list(range(18, 24))
    E = int(model.config["n_routed_experts"])
    d_ff = int(model.config["intermediate_size"])
    k_keep = max(1, int(round(d_ff * (1.0 - prune_frac))))

    g_pull, t_g = compute_inkling_exit_g_pull(
        model,
        cal_seqs,
        layer_indices,
        exit_visit_start=exit_visit_start,
        max_tokens_per_seq=max_tokens_per_seq,
    )
    if verbose:
        print(f"  [carve-inkling] G_pull computed on L{layer_indices[0]}..L{layer_indices[-1]} in {t_g:.1f}s")

    cal_trim = [
        (s[None, :] if s.ndim == 1 else s)[:, :max_tokens_per_seq]
        for s in cal_seqs
        if int(s.size) >= 4
    ]
    streams = cache_exit_prefixes_inkling(model, cal_trim, exit_visit_start=exit_visit_start)

    keep_masks: dict[int, np.ndarray] = {}
    layer_errs: dict[int, float] = {}

    for off, li in enumerate(layer_indices):
        tl = time.monotonic()
        visit = exit_visit_start + off
        layer = model.layers[li]
        mlp = layer.experts
        g_cap, u_cap = float(mlp.gate_cap), float(mlp.up_cap)
        top_k = int(mlp.count)

        x_buckets: list[np.ndarray] = []
        idx_buckets: list[np.ndarray] = []
        scr_buckets: list[np.ndarray] = []
        post_attn_cache: list[tuple[mx.array, mx.array, list[mx.array]]] = []

        for x_cur, cl_cur in streams:
            cl = list(cl_cur)
            c_tail = model.make_cache()
            read = (
                read_blocks(
                    cl, x_cur, layer.attn_query, layer.eps, layer.cfg["attn_res_normalize_values"]
                )
                if layer.attn_query is not None
                else x_cur[..., None, :]
            )
            if layer.sliding:
                q = k = v = norm(read[..., 0, :], layer.qkv_norm[0], layer.eps).astype(x_cur.dtype)
            else:
                q, k, v = [
                    norm(read[..., i, :], layer.qkv_norm[i], layer.eps).astype(x_cur.dtype)
                    for i in range(3)
                ]
            attn = layer.attention(q, k, v, c_tail[2 * visit], c_tail[2 * visit + 1], None)
            residual = pure_short_conv(
                attn,
                layer.convs[2].weight,
                add=None if layer.boundary else x_cur,
                out_dtype=mx.float32,
            )
            if layer.boundary:
                cl.append(x_cur)
            ffn = read_blocks(
                cl, residual, layer.mlp_query, layer.eps, layer.cfg["attn_res_normalize_values"]
            )[..., 0, :]
            ffn_in = norm(ffn, layer.ffn_norm, layer.eps).astype(x_cur.dtype)
            sel, prob = route_inkling(mlp, ffn_in)
            mx.eval(ffn_in, residual, sel, prob)
            post_attn_cache.append((ffn_in, residual, cl))
            x_buckets.append(np.array(ffn_in[0].astype(mx.float32), dtype=np.float32))
            idx_buckets.append(np.array(sel[0].astype(mx.int32), dtype=np.int32))
            scr_buckets.append(np.array(prob[0].astype(mx.float32), dtype=np.float32))

        X_all = np.concatenate(x_buckets, axis=0)      # [N, D]
        IDX_all = np.concatenate(idx_buckets, axis=0)  # [N, 8]
        SCR_all = np.concatenate(scr_buckets, axis=0)  # [N, 8]

        # Decode gate_up ([E, 2*d_ff, D], interleaved) and down ([E, D, d_ff])
        Wgu = np.array(decode_packed_experts(mlp.gate_up), dtype=np.float32)  # [E, 2304, 2304]
        Wd = np.array(decode_packed_experts(mlp.down), dtype=np.float32)      # [E, 2304, 1152]

        G_l = g_pull[li]
        mask_l = np.zeros((E, d_ff), dtype=bool)
        num_err = 0.0
        den_err = 0.0

        exp_toks: list[list[int]] = [[] for _ in range(E)]
        exp_ws: list[list[float]] = [[] for _ in range(E)]
        for t in range(IDX_all.shape[0]):
            for k_i in range(top_k):
                e = int(IDX_all[t, k_i])
                exp_toks[e].append(t)
                exp_ws[e].append(float(SCR_all[t, k_i]))

        n_ridge = 0
        for e in range(E):
            Wg_e = Wgu[e, 0::2, :].astype(np.float64)  # [d_ff, D]
            Wu_e = Wgu[e, 1::2, :].astype(np.float64)  # [d_ff, D]
            Wd_e = Wd[e].astype(np.float64)            # [D, d_ff]
            quad_e = np.maximum(np.sum(Wd_e * (G_l @ Wd_e), axis=0), 1e-18)

            toks_e = exp_toks[e]
            if len(toks_e) >= 4:
                X_e = X_all[toks_e].astype(np.float64)
                w_e = np.asarray(exp_ws[e], dtype=np.float64)[:, None]
                H_e = softcapped_swiglu_np(X_e @ Wg_e.T, X_e @ Wu_e.T, g_cap, u_cap)
                A_e = w_e * H_e
                imp = np.sum(A_e * A_e, axis=0) * quad_e
                keep_idx = np.sort(np.argpartition(-imp, kth=k_keep - 1)[:k_keep])
                mask_l[e, keep_idx] = True

                A_S = A_e[:, keep_idx]
                Y_orig = A_e @ Wd_e.T
                G_gram = A_S.T @ A_S
                lam = max(1e-4, ridge_scale * float(np.trace(G_gram)) / float(k_keep))
                G_gram.flat[:: k_keep + 1] += lam
                R_res = Y_orig - A_S @ Wd_e[:, keep_idx].T
                rhs = A_S.T @ R_res
                try:
                    L_chol = np.linalg.cholesky(G_gram)
                    dW_T = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))
                except np.linalg.LinAlgError:
                    dW_T = np.linalg.lstsq(G_gram, rhs, rcond=None)[0]
                Wd_new_S = (Wd_e[:, keep_idx].T + dW_T).T
                diff = (A_S @ Wd_new_S.T) - Y_orig
                num_err += float(np.sum(diff * diff))
                den_err += float(np.sum(Y_orig * Y_orig))

                carve_idx = np.where(~mask_l[e])[0]
                Wgu[e][2 * carve_idx, :] = 0.0
                Wgu[e][2 * carve_idx + 1, :] = 0.0
                Wd[e][:, :] = 0.0
                Wd[e][:, keep_idx] = Wd_new_S.astype(np.float32)
                n_ridge += 1
            else:
                imp = (np.linalg.norm(Wg_e, axis=1) * np.linalg.norm(Wu_e, axis=1)) ** 2 * quad_e
                keep_idx = np.sort(np.argpartition(-imp, kth=k_keep - 1)[:k_keep])
                mask_l[e, keep_idx] = True
                carve_idx = np.where(~mask_l[e])[0]
                Wgu[e][2 * carve_idx, :] = 0.0
                Wgu[e][2 * carve_idx + 1, :] = 0.0
                Wd[e][:, carve_idx] = 0.0

        # Re-quantize carved exit layer into native mxfp8!
        requantize_packed_experts_mxfp8(mlp.gate_up, mx.array(Wgu))
        requantize_packed_experts_mxfp8(mlp.down, mx.array(Wd))
        del Wgu, Wd

        rel_err = math.sqrt(num_err / max(den_err, 1e-18))
        keep_masks[li] = mask_l
        layer_errs[li] = round(rel_err, 5)

        if li < layer_indices[-1]:
            new_streams: list[tuple[mx.array, list[mx.array]]] = []
            for ffn_in, residual, cl in post_attn_cache:
                routed = mlp.stock(ffn_in)
                x_next = pure_short_conv(
                    routed, layer.convs[3].weight, add=residual, out_dtype=ffn_in.dtype
                )
                mx.eval(x_next)
                new_streams.append((mx.stop_gradient(x_next), cl))
            streams = new_streams

        if verbose:
            print(
                f"  [carve-inkling] L{li}: kept {k_keep}/{d_ff} ({(1-prune_frac)*100:.1f}%), "
                f"ridge_experts={n_ridge}/{E}, rel_recon_err={rel_err:.4f} ({time.monotonic()-tl:.1f}s)"
            )

    tot_target = len(layer_indices) * E * d_ff
    kept_tot = len(layer_indices) * E * k_keep
    return InklingCarveReport(
        layer_indices=list(layer_indices),
        prune_frac=float(prune_frac),
        num_experts=E,
        d_ff=d_ff,
        k_keep_per_expert=k_keep,
        total_target_neurons=tot_target,
        kept_neurons=kept_tot,
        carved_vacant_neurons=tot_target - kept_tot,
        mean_rel_recon_err=round(float(np.mean(list(layer_errs.values()))), 5),
        layer_rel_recon_errs=layer_errs,
        wall_s=round(time.monotonic() - t0, 2),
        keep_masks=keep_masks,
    )


# ---------------------------------------------------------------------------
# Stage 8B: Virtual-Bias Softcapped-SwiGLU Vacant-Expert Cartridge Compiler
# ---------------------------------------------------------------------------


@dataclass
class InklingVacantCartridge:
    name: str
    layer_indices: list[int]
    expert_ids: dict[int, list[int]]
    slot_indices: dict[int, np.ndarray]  # layer -> int32 [E_graft, k_slots]
    w_gate: dict[int, np.ndarray]        # layer -> float32 [E_graft, k_slots, D]
    w_up: dict[int, np.ndarray]          # layer -> float32 [E_graft, k_slots, D]
    w_down: dict[int, np.ndarray]        # layer -> float32 [E_graft, D, k_slots]
    trainable_params: int
    routing_coverage_mean: float
    wall_s: float


def collect_exit_mlp_inputs_and_routing(
    model,
    prefixes: list[tuple[mx.array, list[mx.array]]],
    layer_indices: list[int],
    *,
    exit_visit_start: int = 42,
    label_starts: list[int] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    E = int(model.config["n_routed_experts"])
    mass = {li: np.zeros(E, dtype=np.float64) for li in layer_indices}
    xs_buckets: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}

    for si, (x_in, cl_in) in enumerate(prefixes):
        xx = x_in
        cl = list(cl_in)
        c_tail = model.make_cache()
        T = int(xx.shape[1])
        st = 0 if label_starts is None else max(0, min(label_starts[si] - 1, T - 1))
        for off, li in enumerate(layer_indices):
            visit = exit_visit_start + off
            layer = model.layers[li]
            read = (
                read_blocks(
                    cl, xx, layer.attn_query, layer.eps, layer.cfg["attn_res_normalize_values"]
                )
                if layer.attn_query is not None
                else xx[..., None, :]
            )
            if layer.sliding:
                q = k = v = norm(read[..., 0, :], layer.qkv_norm[0], layer.eps).astype(xx.dtype)
            else:
                q, k, v = [
                    norm(read[..., i, :], layer.qkv_norm[i], layer.eps).astype(xx.dtype)
                    for i in range(3)
                ]
            attn = layer.attention(q, k, v, c_tail[2 * visit], c_tail[2 * visit + 1], None)
            residual = pure_short_conv(
                attn,
                layer.convs[2].weight,
                add=None if layer.boundary else xx,
                out_dtype=mx.float32,
            )
            if layer.boundary:
                cl.append(xx)
            ffn = read_blocks(
                cl, residual, layer.mlp_query, layer.eps, layer.cfg["attn_res_normalize_values"]
            )[..., 0, :]
            ffn_in = norm(ffn, layer.ffn_norm, layer.eps).astype(xx.dtype)
            sel, prob = route_inkling(layer.experts, ffn_in)
            routed = layer.experts.stock(ffn_in)
            xx = pure_short_conv(routed, layer.convs[3].weight, add=residual, out_dtype=xx.dtype)
            x_sel = ffn_in[0, st:, :].astype(mx.float32)
            idx_sel = sel[0, st:, :].astype(mx.int32)
            scr_sel = prob[0, st:, :].astype(mx.float32)
            mx.eval(x_sel, idx_sel, scr_sel, xx)
            xs_buckets[li].append(np.array(x_sel, dtype=np.float32))
            np.add.at(
                mass[li],
                np.array(idx_sel, dtype=np.int32).ravel(),
                np.array(scr_sel, dtype=np.float64).ravel(),
            )

    return {li: np.concatenate(xs_buckets[li], axis=0) for li in layer_indices}, mass


def fit_virtual_bias_gates_inkling(
    xs_skill: dict[int, np.ndarray],
    xs_anchor: dict[int, np.ndarray],
    layer_indices: list[int],
    *,
    ridge_lam: float = 30.0,
    thresh_frac: float = 0.30,
    target_gain: float = 2.0,
    max_samples: int = 16384,
) -> dict[int, np.ndarray]:
    gates: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(42)
    for li in layer_indices:
        Xa = xs_skill[li]
        Xc = xs_anchor[li]
        if len(Xa) > max_samples:
            Xa = Xa[rng.choice(len(Xa), size=max_samples, replace=False)]
        if len(Xc) > max_samples:
            Xc = Xc[rng.choice(len(Xc), size=max_samples, replace=False)]
        Xa = Xa.astype(np.float64)
        Xc = Xc.astype(np.float64)
        D = Xa.shape[1]

        mu_c = Xc.mean(axis=0)
        C_c = (Xc.T @ Xc) / float(max(1, len(Xc)))
        v_bias = np.linalg.solve(C_c + 0.1 * np.eye(D, dtype=np.float64), mu_c)
        v_mean = float((Xc @ v_bias).mean())
        if abs(v_mean) > 1e-6:
            v_bias = v_bias / v_mean

        X_all = np.concatenate([Xa, Xc], axis=0)
        y_all = np.concatenate([np.ones(len(Xa)), -np.ones(len(Xc))])
        wt = np.concatenate(
            [np.full(len(Xa), 0.5 / max(1, len(Xa))), np.full(len(Xc), 0.5 / max(1, len(Xc)))]
        )
        Xw = X_all * wt[:, None]
        w_r = np.linalg.solve(Xw.T @ X_all + ridge_lam * np.eye(D, dtype=np.float64), Xw.T @ y_all)

        sa = Xa @ w_r
        sc = Xc @ w_r
        p95_c = float(np.percentile(sc, 95))
        p50_a = float(np.median(sa))
        if p50_a <= p95_c + 1e-4:
            thresh = float(np.median(sc))
            gain = 1.0
        else:
            thresh = p95_c + thresh_frac * (p50_a - p95_c)
            gain = min(target_gain / max(p50_a - thresh, 0.05), 14.0)
        gates[li] = (gain * (w_r - thresh * v_bias)).astype(np.float32)
    return gates


def apply_beta_gauge_inkling(cart: InklingVacantCartridge, beta: float = 1.25) -> InklingVacantCartridge:
    """Zero-retraining gate sharpening (`w_gate *= beta`, `w_down` unchanged; note tanh softcap saturates gate smoothly)."""
    return replace(
        cart,
        name=f"{cart.name}_beta{beta:g}",
        w_gate={li: (wg * np.float32(beta)).astype(np.float32) for li, wg in cart.w_gate.items()},
    )


def compile_inkling_vacant_cartridge(
    model,
    *,
    name: str,
    keep_masks: dict[int, np.ndarray],
    train_seqs: list[mx.array],
    train_label_starts: list[int],
    train_prefixes: list[tuple[mx.array, list[mx.array]]],
    anchor_xs: dict[int, np.ndarray],
    anchor_mass: dict[int, np.ndarray],
    layer_indices: list[int],
    exit_visit_start: int = 42,
    experts_per_layer: int = 64,
    k_slots: int = 8,
    epochs: int = 3,
    lr: float = 3.0e-4,
    weight_decay: float = 1e-3,
    grad_clip: float = 1.0,
    occupied_slots: dict[int, dict[int, set[int]]] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> InklingVacantCartridge:
    """Compile a Frozen-Core Virtual-Bias Softcapped-SwiGLU Vacant-Expert Cartridge into `L18..L23`."""
    t0 = time.monotonic()
    D = int(model.config["hidden_size"])
    xs_skill, mass_skill = collect_exit_mlp_inputs_and_routing(
        model,
        train_prefixes,
        layer_indices,
        exit_visit_start=exit_visit_start,
        label_starts=train_label_starts,
    )
    v_gates = fit_virtual_bias_gates_inkling(xs_skill, anchor_xs, layer_indices)

    expert_ids: dict[int, list[int]] = {}
    slot_indices: dict[int, np.ndarray] = {}
    coverages: list[float] = []

    for li in layer_indices:
        ps = mass_skill[li] / max(float(mass_skill[li].sum()), 1e-12)
        pa = anchor_mass[li] / max(float(anchor_mass[li].sum()), 1e-12)
        ranked = np.argsort(-(ps / np.sqrt(pa + 0.004)))
        chosen_e: list[int] = []
        chosen_slots: list[np.ndarray] = []
        occ_l = occupied_slots.setdefault(li, {}) if occupied_slots is not None else {}
        for e in ranked:
            ei = int(e)
            vacant = np.where(~keep_masks[li][ei])[0]
            used = occ_l.get(ei, set())
            avail = [int(s) for s in vacant if int(s) not in used]
            if len(avail) >= k_slots:
                chosen_e.append(ei)
                sl = np.asarray(avail[:k_slots], dtype=np.int32)
                chosen_slots.append(sl)
                if occupied_slots is not None:
                    occ_l.setdefault(ei, set()).update(int(x) for x in sl)
                if len(chosen_e) == experts_per_layer:
                    break
        assert len(chosen_e) == experts_per_layer, (
            f"Layer {li}: only found {len(chosen_e)}/{experts_per_layer} experts with {k_slots} free slots"
        )
        expert_ids[li] = chosen_e
        slot_indices[li] = np.stack(chosen_slots, axis=0)
        coverages.append(float(ps[chosen_e].sum()))

    mean_cov = float(np.mean(coverages))
    if verbose:
        print(
            f"  [compile-inkling:{name}] selected {experts_per_layer}x{k_slots} slots across "
            f"L{min(layer_indices)}..L{max(layer_indices)} | routing_cov={mean_cov*100:.1f}%"
        )

    rng = np.random.default_rng(seed)
    E_g = experts_per_layer
    S_l = E_g * k_slots
    wg_fixed_mx: dict[int, mx.array] = {}
    exp_ids_mx: dict[int, mx.array] = {}
    params: dict[int, dict[str, mx.array]] = {}

    for li in layer_indices:
        wg_mat = np.broadcast_to(v_gates[li][None, :], (S_l, D)).copy()
        wg_fixed_mx[li] = mx.array(wg_mat, dtype=mx.float32)
        exp_ids_mx[li] = mx.array(expert_ids[li], dtype=mx.int32)
        wu_init = (rng.standard_normal((S_l, D)) * (0.02 / math.sqrt(k_slots))).astype(np.float32)
        wd_init = np.zeros((D, S_l), dtype=np.float32)
        params[li] = {
            "wu": mx.array(wu_init, dtype=mx.float32),
            "wd": mx.array(wd_init, dtype=mx.float32),
        }

    trainable_params = len(layer_indices) * S_l * D * 2
    n_seq = len(train_seqs)
    total_steps = max(1, epochs * n_seq)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(lr, total_steps, end=lr * 0.05),
        weight_decay=weight_decay,
    )

    def loss_fn(p, x_in: mx.array, cl_in: list[mx.array], tok_ids: mx.array, lbl_start: int) -> mx.array:
        xx = x_in
        cl = list(cl_in)
        c_tail = model.make_cache()
        for off, li in enumerate(layer_indices):
            visit = exit_visit_start + off
            layer = model.layers[li]
            read = (
                read_blocks(
                    cl, xx, layer.attn_query, layer.eps, layer.cfg["attn_res_normalize_values"]
                )
                if layer.attn_query is not None
                else xx[..., None, :]
            )
            if layer.sliding:
                q = k = v = norm(read[..., 0, :], layer.qkv_norm[0], layer.eps).astype(xx.dtype)
            else:
                q, k, v = [
                    norm(read[..., i, :], layer.qkv_norm[i], layer.eps).astype(xx.dtype)
                    for i in range(3)
                ]
            attn = mx.stop_gradient(
                layer.attention(q, k, v, c_tail[2 * visit], c_tail[2 * visit + 1], None)
            )
            residual = pure_short_conv(
                attn,
                layer.convs[2].weight,
                add=None if layer.boundary else xx,
                out_dtype=mx.float32,
            )
            if layer.boundary:
                cl.append(xx)
            ffn = read_blocks(
                cl, residual, layer.mlp_query, layer.eps, layer.cfg["attn_res_normalize_values"]
            )[..., 0, :]
            ffn_in = norm(ffn, layer.ffn_norm, layer.eps).astype(xx.dtype)
            mlp = layer.experts
            sel, prob = route_inkling(mlp, ffn_in)
            base_out = mx.stop_gradient(mlp.stock(ffn_in))

            xf = ffn_in.astype(mx.float32)
            matches = (sel[..., None] == exp_ids_mx[li][None, None, None, :]).astype(mx.float32)
            rg = mx.stop_gradient(mx.sum(matches * prob[..., None], axis=-2))  # [1, T, E_g]
            G = (xf @ wg_fixed_mx[li].T).reshape(1, xf.shape[1], E_g, k_slots)
            U = (xf @ p[li]["wu"].T).reshape(1, xf.shape[1], E_g, k_slots)
            act = softcapped_swiglu_mx(G, U, float(mlp.gate_cap), float(mlp.up_cap))
            H = (act * rg[..., None]).reshape(1, xf.shape[1], S_l)
            dy = (H @ p[li]["wd"].T).astype(xx.dtype)
            xx = pure_short_conv(base_out + dy, layer.convs[3].weight, add=residual, out_dtype=xx.dtype)

        last = read_blocks(
            cl, xx, model.final_query, model.eps, model.config["attn_res_normalize_values"]
        )[..., 0, :]
        hidden = norm(last, model.final_norm, model.eps).astype(xx.dtype)
        logits = pure_head_inkling(model, hidden)[:, lbl_start - 1 : -1, :].astype(mx.float32)
        targets = tok_ids[:, lbl_start:]
        return nn.losses.cross_entropy(logits, targets, reduction="mean")

    val_and_grad = mx.value_and_grad(loss_fn)

    for ep in range(epochs):
        order = rng.permutation(n_seq)
        ep_loss = 0.0
        ep_t0 = time.monotonic()
        for idx in order:
            seq = train_seqs[int(idx)]
            if seq.ndim == 1:
                seq = seq[None, :]
            x_in, cl_in = train_prefixes[int(idx)]
            st = train_label_starts[int(idx)]
            loss, grads = val_and_grad(params, x_in, cl_in, seq, st)
            sq = mx.array(0.0, dtype=mx.float32)
            for li in layer_indices:
                sq = sq + mx.sum(grads[li]["wu"] ** 2) + mx.sum(grads[li]["wd"] ** 2)
            sc = mx.minimum(
                mx.array(1.0, dtype=mx.float32),
                mx.array(grad_clip, dtype=mx.float32) / mx.sqrt(sq + 1e-12),
            )
            grads = {
                li: {"wu": grads[li]["wu"] * sc, "wd": grads[li]["wd"] * sc}
                for li in layer_indices
            }
            params = opt.apply_gradients(grads, params)
            mx.eval(loss, params, opt.state)
            ep_loss += float(loss.item())
        if verbose:
            print(
                f"  [compile-inkling:{name}] epoch {ep+1}/{epochs}: "
                f"mean_loss={ep_loss/n_seq:.4f} ({time.monotonic()-ep_t0:.1f}s)"
            )

    w_gate_out: dict[int, np.ndarray] = {}
    w_up_out: dict[int, np.ndarray] = {}
    w_down_out: dict[int, np.ndarray] = {}
    for li in layer_indices:
        w_gate_out[li] = np.array(wg_fixed_mx[li], dtype=np.float32).reshape(E_g, k_slots, D)
        w_up_out[li] = np.array(params[li]["wu"], dtype=np.float32).reshape(E_g, k_slots, D)
        w_down_out[li] = (
            np.array(params[li]["wd"], dtype=np.float32)
            .reshape(D, E_g, k_slots)
            .transpose(1, 0, 2)
            .copy()
        )

    return InklingVacantCartridge(
        name=name,
        layer_indices=list(layer_indices),
        expert_ids=expert_ids,
        slot_indices=slot_indices,
        w_gate=w_gate_out,
        w_up=w_up_out,
        w_down=w_down_out,
        trainable_params=trainable_params,
        routing_coverage_mean=round(mean_cov, 4),
        wall_s=round(time.monotonic() - t0, 2),
    )


def materialize_inkling_cartridges(
    model,
    cartridges: list[InklingVacantCartridge],
    *,
    scale_down: float = 1.0,
) -> None:
    """Materialize one or more disjoint `InklingVacantCartridge`s directly into native `mxfp8` `L18..L23`."""
    all_layers = sorted({li for c in cartridges for li in c.layer_indices})
    for li in all_layers:
        mlp = model.layers[li].experts
        Wgu = np.array(decode_packed_experts(mlp.gate_up), dtype=np.float32)  # [E, 2304, 2304]
        Wd = np.array(decode_packed_experts(mlp.down), dtype=np.float32)      # [E, 2304, 1152]
        for cart in cartridges:
            if li not in cart.expert_ids:
                continue
            for ei_idx, e in enumerate(cart.expert_ids[li]):
                slots = cart.slot_indices[li][ei_idx]
                Wgu[e][2 * slots, :] = cart.w_gate[li][ei_idx]
                Wgu[e][2 * slots + 1, :] = cart.w_up[li][ei_idx]
                Wd[e][:, slots] = cart.w_down[li][ei_idx] * np.float32(scale_down)
        requantize_packed_experts_mxfp8(mlp.gate_up, mx.array(Wgu))
        requantize_packed_experts_mxfp8(mlp.down, mx.array(Wd))
        del Wgu, Wd
