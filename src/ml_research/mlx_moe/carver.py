"""Real-Metal Zero-SGD Consumer-Pullback (G_pull) + Cascading FP64 Cholesky Carver for MLX OLMoE.

Extends our Stage 4A core carving engine directly onto real pretrained 16-layer / 64-expert
`OLMoE` weights (`allenai/OLMoE-1B-7B-0125-Instruct`, 1,048,576 real SwiGLU neurons!) running
natively on Apple Silicon Metal via MLX:

  1. Exact consumer-pullback metric per layer via one reverse-mode MLX autograd pass per sequence:
         G_pull[l] = (1/N) sum_t g_l(t) g_l(t)^T   where g_l(t) = dL_CE / d(y_moe_l(t))
  2. Cascading on-policy FP64 Cholesky carving (l = 0 -> L-1):
       - Route calibration tokens through the live (previously carved) hidden stream `h_cur`.
       - For each expert `e`, score every neuron `j` by exact G_pull consumer importance:
             I_{e,j} = (sum_n (s_{n,e} * h_{n,e,j})^2) * (w_down[e,:,j]^T G_pull[l] w_down[e,:,j])
       - Keep top `k_keep` neurons, zero all carved neurons (creating exact-zero vacant slots!),
         and refit surviving `down_proj[e, :, keep]` in one closed-form FP64 Cholesky solve:
             (A_S^T A_S + lambda I) W_new,S^T = A_S^T A_all W_orig^T
       - Propagate the carved layer's output forward on-policy into layer `l + 1`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask


@dataclass
class CarveReport:
    method: str
    prune_frac: float
    num_layers: int
    num_experts: int
    d_ff: int
    k_keep_per_expert: int
    total_neurons: int
    kept_neurons: int
    carved_vacant_neurons: int
    orig_total_params: int
    nonzero_params_after: int
    shrink_ratio_total: float
    moe_shrink_ratio: float
    mean_rel_recon_err: float
    layer_rel_recon_errs: list[float]
    wall_s: float
    keep_masks: np.ndarray  # bool [L, E, d_ff]


def _swiglu_np_or_mx(x_e: mx.array, w_gate_e: mx.array, w_up_e: mx.array) -> mx.array:
    """Exact OLMoE SwiGLU activation: silu(x @ W_gate^T) * (x @ W_up^T)."""
    g = x_e @ w_gate_e.T
    u = x_e @ w_up_e.T
    return nn.silu(g) * u


def count_nonzero_moe_params(model) -> tuple[int, int, int, int]:
    """Return `(total_params, nonzero_total_params, moe_params, nonzero_moe_params)`."""
    layers = model.model.layers
    moe_tot = 0
    moe_nz = 0
    for layer in layers:
        sw = layer.mlp.switch_mlp
        for w in (sw.gate_proj.weight, sw.up_proj.weight, sw.down_proj.weight):
            moe_tot += int(w.size)
            moe_nz += int(mx.sum(w != 0).item())
    # Backbone params (embeddings + attention + norms + routers + lm_head)
    backbone = int(model.model.embed_tokens.weight.size) + int(model.model.norm.weight.size)
    if hasattr(model, "lm_head") and model.lm_head is not None:
        backbone += int(model.lm_head.weight.size)
    for layer in layers:
        backbone += int(layer.input_layernorm.weight.size)
        backbone += int(layer.post_attention_layernorm.weight.size)
        backbone += int(layer.mlp.gate.weight.size)
        attn = layer.self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            mod = getattr(attn, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                backbone += int(mod.weight.size)
    total = backbone + moe_tot
    nz_total = backbone + moe_nz
    return total, nz_total, moe_tot, moe_nz


def compute_layer_g_pull(
    model,
    cal_seqs: list[mx.array],
    *,
    max_tokens_per_seq: int = 256,
) -> tuple[list[np.ndarray], float]:
    """Compute exact per-layer consumer-pullback metric `G_pull[l] = (1/N) sum g_l g_l^T` in FP64.

    Uses a single reverse-mode MLX autograd pass per sequence w.r.t. zero perturbations `delta_l`
    injected right after each layer's `mlp(...)` block.
    """
    t0 = time.monotonic()
    layers = model.model.layers
    L = len(layers)
    D = int(model.model.embed_tokens.weight.shape[1])
    g_accum = [np.zeros((D, D), dtype=np.float64) for _ in range(L)]
    n_tok_total = 0

    def loss_with_deltas(deltas: list[mx.array], tok_ids: mx.array) -> mx.array:
        h = model.model.embed_tokens(tok_ids)
        mask = create_attention_mask(h, None)
        for li, layer in enumerate(layers):
            h_attn = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
            y_moe = layer.mlp(layer.post_attention_layernorm(h_attn))
            h = h_attn + y_moe + deltas[li]
        h = model.model.norm(h)
        logits = (
            model.model.embed_tokens.as_linear(h)
            if getattr(model.args, "tie_word_embeddings", False)
            else model.lm_head(h)
        )
        # Next-token cross-entropy loss summed over positions so each token gets unit weight
        shift_logits = logits[:, :-1, :].astype(mx.float32)
        shift_targets = tok_ids[:, 1:]
        return nn.losses.cross_entropy(shift_logits, shift_targets, reduction="sum")

    grad_fn = mx.grad(loss_with_deltas, argnums=0)

    for seq in cal_seqs:
        if seq.ndim == 1:
            seq = seq[None, :]
        seq = seq[:, :max_tokens_per_seq]
        T = int(seq.shape[1])
        if T < 4:
            continue
        deltas = [mx.zeros((1, T, D), dtype=mx.float32) for _ in range(L)]
        grads = grad_fn(deltas, seq)
        mx.eval(grads)
        n_valid = T - 1
        n_tok_total += n_valid
        for li in range(L):
            # Exclude final position (no target -> zero grad)
            g_np = np.array(grads[li][0, :n_valid, :].astype(mx.float32), dtype=np.float64)
            g_accum[li] += g_np.T @ g_np

    denom = float(max(1, n_tok_total))
    g_pull = [g / denom for g in g_accum]
    return g_pull, time.monotonic() - t0


def carve_olmoe_pullback_cholesky(
    model,
    cal_seqs: list[mx.array],
    *,
    prune_frac: float | list[float],
    method: str = "g_pull_cholesky",  # "g_pull_cholesky" | "unweighted_cholesky" | "magnitude"
    g_pull_list: list[np.ndarray] | None = None,
    ridge: float = 1e-4,
    delta_ridge: bool = True,
    max_tokens_per_seq: int = 256,
    verbose: bool = True,
) -> CarveReport:
    """Carve `prune_frac` of every routed expert's neurons in-place using zero-SGD Cholesky refit.

    Methods supported for controlled real-metal ablation:
      - `g_pull_cholesky`: exact consumer-pullback `G_pull` neuron scoring + cascading on-policy FP64 Cholesky `down_proj` refit.
      - `unweighted_cholesky`: Euclidean activation-energy scoring (`G = I`) + cascading FP64 Cholesky refit.
      - `magnitude`: classic L2 weight-magnitude pruning (`||w_down|| * ||w_gate|| * ||w_up||`, no Cholesky refit).
    """
    if method not in ("g_pull_cholesky", "unweighted_cholesky", "magnitude"):
        raise ValueError(f"Unknown carving method: {method}")
    t0 = time.monotonic()

    layers = model.model.layers
    L = len(layers)
    E = int(layers[0].mlp.num_experts)
    top_k = int(layers[0].mlp.top_k)
    norm_topk = bool(layers[0].mlp.norm_topk_prob)
    d_ff = int(layers[0].mlp.switch_mlp.gate_proj.weight.shape[1])
    fracs = [float(prune_frac)] * L if isinstance(prune_frac, (int, float)) else [float(f) for f in prune_frac]
    if len(fracs) != L:
        raise ValueError(f"prune_frac list length {len(fracs)} != num_layers {L}")
    k_keep_per_layer = [max(1, int(round((1.0 - f) * d_ff))) for f in fracs]
    orig_total_params, _, orig_moe_params, _ = count_nonzero_moe_params(model)

    if method == "g_pull_cholesky" and g_pull_list is None:
        g_pull_list, dt_g = compute_layer_g_pull(
            model, cal_seqs, max_tokens_per_seq=max_tokens_per_seq
        )
        if verbose:
            print(f"  [Carver] Computed exact 16-layer G_pull in {dt_g:.1f}s", flush=True)

    # Prepare live cascading hidden states for calibration sequences (only needed for Cholesky methods)
    seqs_trimmed: list[mx.array] = []
    h_cur: list[mx.array] = []
    if method != "magnitude":
        for s in cal_seqs:
            if s.ndim == 1:
                s = s[None, :]
            s = s[:, :max_tokens_per_seq]
            if int(s.shape[1]) < 4:
                continue
            seqs_trimmed.append(s)
            h_cur.append(model.model.embed_tokens(s))
        mx.eval(h_cur)

    keep_masks = np.zeros((L, E, d_ff), dtype=bool)
    layer_errs: list[float] = []

    for li, layer in enumerate(layers):
        k_keep = k_keep_per_layer[li]
        sw = layer.mlp.switch_mlp
        dtype_orig = sw.down_proj.weight.dtype
        Wg_all = sw.gate_proj.weight.astype(mx.float32)  # [E, d_ff, D]
        Wu_all = sw.up_proj.weight.astype(mx.float32)    # [E, d_ff, D]
        Wd_all = sw.down_proj.weight.astype(mx.float32)  # [E, D, d_ff]
        mx.eval(Wg_all, Wu_all, Wd_all)

        Wg_np = np.array(Wg_all, dtype=np.float32)
        Wu_np = np.array(Wu_all, dtype=np.float32)
        Wd_np = np.array(Wd_all, dtype=np.float32)

        Wg_new = np.zeros_like(Wg_np)
        Wu_new = np.zeros_like(Wu_np)
        Wd_new = np.zeros_like(Wd_np)

        if method == "magnitude":
            for e in range(E):
                # Combined SwiGLU neuron magnitude score
                nd = np.linalg.norm(Wd_np[e], axis=0)
                ng = np.linalg.norm(Wg_np[e], axis=1)
                nu = np.linalg.norm(Wu_np[e], axis=1)
                score = nd * np.sqrt(ng * nu + 1e-12)
                keep = np.argpartition(score, -k_keep)[-k_keep:]
                keep.sort()
                keep_masks[li, e, keep] = True
                Wg_new[e, keep, :] = Wg_np[e, keep, :]
                Wu_new[e, keep, :] = Wu_np[e, keep, :]
                Wd_new[e][:, keep] = Wd_np[e][:, keep]
            layer_errs.append(0.0)
        else:
            # 1. Run frozen attention block + post-attn norm on live cascading hidden states
            h_attn_list: list[mx.array] = []
            x_in_list: list[mx.array] = []
            for h in h_cur:
                mask = create_attention_mask(h, None)
                h_a = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
                x_i = layer.post_attention_layernorm(h_a)
                h_attn_list.append(h_a)
                x_in_list.append(x_i)
            mx.eval(h_attn_list, x_in_list)

            # Flatten calibration inputs across sequences
            X_flat = mx.concatenate([x.reshape(-1, x.shape[-1]) for x in x_in_list], axis=0)
            router_logits = layer.mlp.gate(X_flat)
            routing_w = mx.softmax(router_logits, axis=-1, precise=True)
            indices = mx.argpartition(-routing_w, kth=top_k - 1, axis=-1)[..., :top_k]
            scores = mx.take_along_axis(routing_w, indices, axis=-1)
            if norm_topk:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            mx.eval(X_flat, indices, scores)

            idx_np = np.array(indices.astype(mx.int32), dtype=np.int32)       # [N, top_k]
            scr_np = np.array(scores.astype(mx.float32), dtype=np.float32)    # [N, top_k]
            G_l = g_pull_list[li] if method == "g_pull_cholesky" else None

            # Pre-bucket token indices per expert once (O(N * top_k))
            exp_tok_ids: list[list[int]] = [[] for _ in range(E)]
            exp_tok_wts: list[list[float]] = [[] for _ in range(E)]
            N_tok = idx_np.shape[0]
            for t in range(N_tok):
                for k_i in range(top_k):
                    e_id = int(idx_np[t, k_i])
                    exp_tok_ids[e_id].append(t)
                    exp_tok_wts[e_id].append(float(scr_np[t, k_i]))

            num_err_sq = 0.0
            den_ref_sq = 0.0

            for e in range(E):
                tids = exp_tok_ids[e]
                Wd_e64 = Wd_np[e].astype(np.float64)  # [D, d_ff]
                if G_l is not None:
                    # Exact consumer output quadratic form w_j^T G_l w_j for all j in 0..d_ff-1
                    GW = G_l @ Wd_e64  # [D, d_ff]
                    q_sq = np.maximum(np.sum(Wd_e64 * GW, axis=0), 0.0)
                else:
                    q_sq = np.sum(Wd_e64 * Wd_e64, axis=0)

                if len(tids) == 0:
                    score = q_sq
                    keep = np.argpartition(score, -k_keep)[-k_keep:]
                    keep.sort()
                    keep_masks[li, e, keep] = True
                    Wg_new[e, keep, :] = Wg_np[e, keep, :]
                    Wu_new[e, keep, :] = Wu_np[e, keep, :]
                    Wd_new[e][:, keep] = Wd_np[e][:, keep]
                    continue

                # Compute expert activations on Metal GPU (fast!), pull tiny [n_e, d_ff] to FP64 Gram
                x_e = mx.take(X_flat, mx.array(tids, dtype=mx.int32), axis=0).astype(mx.float32)
                s_e = mx.array(exp_tok_wts[e], dtype=mx.float32)[:, None]
                a_e_mx = _swiglu_np_or_mx(x_e, Wg_all[e], Wu_all[e]) * s_e  # [n_e, d_ff]
                mx.eval(a_e_mx)
                A_e = np.array(a_e_mx.astype(mx.float32), dtype=np.float64)  # [n_e, d_ff]

                a_sq = np.sum(A_e * A_e, axis=0)  # [d_ff]
                score = a_sq * q_sq
                keep = np.argpartition(score, -k_keep)[-k_keep:]
                keep.sort()
                keep_masks[li, e, keep] = True

                Wg_new[e, keep, :] = Wg_np[e, keep, :]
                Wu_new[e, keep, :] = Wu_np[e, keep, :]

                if len(tids) < 4:
                    Wd_new[e][:, keep] = Wd_np[e][:, keep]
                    continue

                # Closed-form FP64 Cholesky refit of surviving down_proj columns:
                #   delta_ridge=True (root-cause fix): minimize ||A_S Delta^T - A_C W_orig,C^T||^2 + lam ||Delta||^2
                #     so undersampled experts stay anchored at pretrained W_orig_S instead of shrinking toward 0!
                #   delta_ridge=False (legacy): minimize ||A_S W_S^T - A_all W_orig^T||^2 + lam ||W_S||^2
                A_S = A_e[:, keep]                          # [n_e, k_keep]
                H_SS = A_S.T @ A_S                          # [k_keep, k_keep]
                tr_mean = float(np.trace(H_SS)) / float(k_keep)
                lam = ridge * max(tr_mean, 1e-8)
                H_reg = H_SS + lam * np.eye(k_keep, dtype=np.float64)
                if delta_ridge:
                    drop_mask = np.ones(d_ff, dtype=bool)
                    drop_mask[keep] = False
                    drop = np.where(drop_mask)[0]
                    if len(drop) == 0:
                        W_S_T = Wd_e64[:, keep].T
                    else:
                        A_C = A_e[:, drop]
                        rhs = (A_S.T @ A_C) @ Wd_e64[:, drop].T
                        try:
                            L_chol = np.linalg.cholesky(H_reg)
                            Z = np.linalg.solve(L_chol, rhs)
                            Delta_T = np.linalg.solve(L_chol.T, Z)
                        except np.linalg.LinAlgError:
                            Delta_T = np.linalg.lstsq(H_reg, rhs, rcond=None)[0]
                        W_S_T = Wd_e64[:, keep].T + Delta_T
                else:
                    H_S_all = A_S.T @ A_e                   # [k_keep, d_ff]
                    rhs = H_S_all @ Wd_e64.T                # [k_keep, D]
                    try:
                        L_chol = np.linalg.cholesky(H_reg)
                        Z = np.linalg.solve(L_chol, rhs)
                        W_S_T = np.linalg.solve(L_chol.T, Z)
                    except np.linalg.LinAlgError:
                        W_S_T = np.linalg.lstsq(H_reg, rhs, rcond=None)[0]

                Wd_refit = W_S_T.T                          # [D, k_keep]
                Wd_new[e][:, keep] = Wd_refit.astype(np.float32)

                # Measure exact expert output reconstruction error (in G_pull norm if available)
                Y_orig = A_e @ Wd_e64.T                     # [n_e, D]
                Y_new = A_S @ W_S_T                         # [n_e, D]
                diff = Y_new - Y_orig
                if G_l is not None:
                    num_err_sq += float(np.sum((diff @ G_l) * diff))
                    den_ref_sq += float(np.sum((Y_orig @ G_l) * Y_orig))
                else:
                    num_err_sq += float(np.sum(diff * diff))
                    den_ref_sq += float(np.sum(Y_orig * Y_orig))

            rel_err = float(np.sqrt(max(0.0, num_err_sq) / max(den_ref_sq, 1e-24)))
            layer_errs.append(rel_err)

        # Write carved weights back into model layer (preserving original dtype, e.g., bfloat16!)
        sw.gate_proj.weight = mx.array(Wg_new).astype(dtype_orig)
        sw.up_proj.weight = mx.array(Wu_new).astype(dtype_orig)
        sw.down_proj.weight = mx.array(Wd_new).astype(dtype_orig)
        mx.eval(sw.gate_proj.weight, sw.up_proj.weight, sw.down_proj.weight)

        # Cascade carved layer output on-policy into next layer!
        if method != "magnitude":
            h_next: list[mx.array] = []
            for h_a, x_i in zip(h_attn_list, x_in_list):
                h_next.append(h_a + layer.mlp(x_i))
            mx.eval(h_next)
            h_cur = h_next

        if verbose and (li % 4 == 0 or li == L - 1):
            print(
                f"  [Carver {method}] L{li:02d}/{L-1:02d} k_keep={k_keep}/{d_ff} "
                f"rel_err={layer_errs[-1]:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    _, nz_total, _, nz_moe = count_nonzero_moe_params(model)
    tot_neurons = L * E * d_ff
    kept_neurons = int(keep_masks.sum())
    return CarveReport(
        method=method,
        prune_frac=round(float(np.mean(fracs)), 4),
        num_layers=L,
        num_experts=E,
        d_ff=d_ff,
        k_keep_per_expert=int(round(float(np.mean(k_keep_per_layer)))),
        total_neurons=tot_neurons,
        kept_neurons=kept_neurons,
        carved_vacant_neurons=tot_neurons - kept_neurons,
        orig_total_params=orig_total_params,
        nonzero_params_after=nz_total,
        shrink_ratio_total=round(orig_total_params / max(nz_total, 1), 3),
        moe_shrink_ratio=round(orig_moe_params / max(nz_moe, 1), 3),
        mean_rel_recon_err=round(float(np.mean(layer_errs)), 5),
        layer_rel_recon_errs=[round(x, 5) for x in layer_errs],
        wall_s=round(time.monotonic() - t0, 2),
        keep_masks=keep_masks,
    )
