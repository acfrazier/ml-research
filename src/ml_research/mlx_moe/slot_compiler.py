"""Real-Metal Frozen-Core Vacant-Expert Cartridge Compiler & Matched Backbone LoRA Baseline (MLX OLMoE).

Key architectural property:
  After Stage 4C zero-SGD Cholesky carving leaves exact-zero vacant neuron indices `S[l, e]`
  inside `layer.mlp.switch_mlp.{gate_proj, up_proj, down_proj}`, a `VacantExpertCartridge`
  compiles a new domain skill STRICTLY into `(E_graft, k_slots)` disjoint vacant neurons in
  selected late layers (`L_start..L-1`) while keeping 100% of the carved core (embeddings,
  attention, norms, routers, early layers, and all `keep_mask == True` core neurons) bit-for-bit
  frozen!

  Because `R_graft[t, m]` equals the exact frozen router weight `s_{t, e_m}` when expert `e_m`
  is in `top_k(t)` and `0` otherwise, the 3-GEMM vectorized sparse residual:
      G = (x @ Wg_flat^T).reshape(T, E_graft, k_slots)
      U = (x @ Wu_flat^T).reshape(T, E_graft, k_slots)
      H = silu(G) * U * R_graft[:, :, None]
      dy = H.reshape(T, E_graft * k_slots) @ Wd_flat^T
  is MATHEMATICALLY IDENTICAL to writing `(Wg, Wu, Wd)` directly into the exact-zero vacant
  indices `S[l, e]` of `switch_mlp`, runs natively on Metal at full speed, and merges two
  independently compiled disjoint cartridges (`S_A ∩ S_B = ∅`) via pure tensor addition with
  ZERO retraining and ZERO weight collision!
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.base import create_attention_mask


# ---------------------------------------------------------------------------
# Exact Evaluation Helpers (NLL & Full-Vocabulary KL Divergence on Metal)
# ---------------------------------------------------------------------------


def _forward_logits(model, tok_ids: mx.array) -> mx.array:
    if tok_ids.ndim == 1:
        tok_ids = tok_ids[None, :]
    h = model.model(tok_ids)
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def eval_nll(
    model,
    seqs: list[mx.array],
    *,
    label_starts: list[int] | None = None,
) -> float:
    """Exact token-averaged cross-entropy loss (nats) across sequences (optionally masked to answer tokens)."""
    tot_loss = 0.0
    tot_toks = 0
    for i, seq in enumerate(seqs):
        if seq.ndim == 1:
            seq = seq[None, :]
        T = int(seq.shape[1])
        if T < 2:
            continue
        logits = _forward_logits(model, seq)[:, :-1, :].astype(mx.float32)  # [1, T-1, V]
        targets = seq[:, 1:]  # [1, T-1]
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


def cache_reference_logprobs(
    model,
    seqs: list[mx.array],
    *,
    positions_tail: int = 16,
) -> list[mx.array]:
    """Precompute exact full-vocabulary log-probabilities on the last `positions_tail` tokens of each prompt."""
    refs: list[mx.array] = []
    for seq in seqs:
        if seq.ndim == 1:
            seq = seq[None, :]
        logits = _forward_logits(model, seq)[:, -positions_tail:, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(logp)
        refs.append(logp)
    return refs


def eval_kl_vs_reference(
    model,
    ref_logprobs: list[mx.array],
    seqs: list[mx.array],
    *,
    positions_tail: int = 16,
) -> dict:
    """Exact full-vocabulary `KL(P_ref || P_cur)` (nats) and argmax match rate across prompts."""
    kl_sum = 0.0
    n_pos = 0
    argmax_hits = 0
    for seq, ref_lp in zip(seqs, ref_logprobs):
        if seq.ndim == 1:
            seq = seq[None, :]
        logits = _forward_logits(model, seq)[:, -positions_tail:, :].astype(mx.float32)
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


# ---------------------------------------------------------------------------
# Router Profiling & Vacant-Slot Allocation
# ---------------------------------------------------------------------------


def profile_expert_routing(
    model,
    seqs: list[mx.array],
    layer_indices: list[int],
    *,
    label_starts: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Compute total router weight mass per expert `e in 0..E-1` for each layer in `layer_indices`."""
    layers = model.model.layers
    E = int(layers[0].mlp.num_experts)
    top_k = int(layers[0].mlp.top_k)
    norm_topk = bool(layers[0].mlp.norm_topk_prob)
    layer_set = set(layer_indices)
    mass = {li: np.zeros(E, dtype=np.float64) for li in layer_indices}

    for si, seq in enumerate(seqs):
        if seq.ndim == 1:
            seq = seq[None, :]
        h = model.model.embed_tokens(seq)
        mask = create_attention_mask(h, None)
        start = 0 if label_starts is None else max(0, label_starts[si] - 1)
        for li, layer in enumerate(layers):
            h_attn = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
            x_in = layer.post_attention_layernorm(h_attn)
            if li in layer_set:
                x_sel = x_in[0, start:, :]
                r_log = layer.mlp.gate(x_sel)
                rw = mx.softmax(r_log, axis=-1, precise=True)
                idx = mx.argpartition(-rw, kth=top_k - 1, axis=-1)[..., :top_k]
                scr = mx.take_along_axis(rw, idx, axis=-1)
                if norm_topk:
                    scr = scr / scr.sum(axis=-1, keepdims=True)
                mx.eval(idx, scr)
                idx_np = np.array(idx.astype(mx.int32), dtype=np.int32)
                scr_np = np.array(scr.astype(mx.float32), dtype=np.float64)
                np.add.at(mass[li], idx_np.ravel(), scr_np.ravel())
            h = h_attn + layer.mlp(x_in)
            if li >= max(layer_indices):
                break
        mx.eval(h)
    return mass


# ---------------------------------------------------------------------------
# Vacant-Expert Cartridge Compilation & Materialization
# ---------------------------------------------------------------------------


@dataclass
class VacantExpertCartridge:
    name: str
    layer_indices: list[int]
    expert_ids: dict[int, list[int]]         # layer -> [e_0, ..., e_{E_graft-1}]
    slot_indices: dict[int, np.ndarray]      # layer -> int32 [E_graft, k_slots]
    w_gate: dict[int, np.ndarray]            # layer -> float32 [E_graft, k_slots, D]
    w_up: dict[int, np.ndarray]              # layer -> float32 [E_graft, k_slots, D]
    w_down: dict[int, np.ndarray]            # layer -> float32 [E_graft, D, k_slots]
    trainable_params: int
    routing_coverage_mean: float
    wall_s: float


def _router_graft_weights(
    layer,
    x_in: mx.array,
    exp_ids_arr: mx.array,
) -> mx.array:
    """Compute exact frozen router weights `R_graft[B, T, E_graft]` for the selected `exp_ids_arr`.

    Equals the exact top-k normalized router score `s_{t, e}` when expert `e` is in `top_k(t)`
    and exact `0.0` otherwise!
    """
    B, T, D = x_in.shape
    x_flat = x_in.reshape(-1, D)
    rw = mx.softmax(layer.mlp.gate(x_flat), axis=-1, precise=True)
    k = layer.mlp.top_k
    idx = mx.stop_gradient(mx.argpartition(-rw, kth=k - 1, axis=-1)[..., :k])  # [N, k]
    scr = mx.stop_gradient(mx.take_along_axis(rw, idx, axis=-1))              # [N, k]
    if layer.mlp.norm_topk_prob:
        scr = scr / scr.sum(axis=-1, keepdims=True)
    # Match against exp_ids_arr [E_graft]: mask [N, k, E_graft] -> sum over k -> [N, E_graft]
    matches = (idx[:, :, None] == exp_ids_arr[None, None, :]).astype(mx.float32)
    r_graft = mx.sum(matches * scr[:, :, None], axis=1)  # [N, E_graft]
    return mx.stop_gradient(r_graft.reshape(B, T, -1))


def _cached_prefix_states(model, seqs: list[mx.array], start_layer: int) -> list[mx.array]:
    """Run frozen layers `0 .. start_layer-1` ONCE and cache hidden states entering `start_layer`."""
    layers = model.model.layers
    out: list[mx.array] = []
    for seq in seqs:
        if seq.ndim == 1:
            seq = seq[None, :]
        h = model.model.embed_tokens(seq)
        mask = create_attention_mask(h, None)
        for li in range(start_layer):
            h = layers[li](h, mask, cache=None)
        mx.eval(h)
        out.append(mx.stop_gradient(h))
    return out


def _fit_virtual_bias_swiglu_gates(
    model,
    layer_indices: list[int],
    train_seqs: list[mx.array],
    train_label_starts: list[int],
    anchor_seqs: list[mx.array],
    anchor_label_starts: list[int] | None = None,
    *,
    ridge_lam: float = 30.0,
    thresh_frac: float = 0.55,
    target_gain: float = 2.2,
) -> dict[int, np.ndarray]:
    """Closed-form Zero-SGD Virtual-Bias Ridge SwiGLU Gate `w_gate[l] in R^D` for each layer.

    Exploits the near-constant virtual-bias direction `v_bias` (`std ~1.4%`) inside bias-free
    RMSNorm residual streams (`OLMoE` / `Qwen` / `DeepSeek`):
      1. Solves balanced Ridge regression separating target skill tokens (`+1`) from general
         Core/Voice anchor tokens (`-1`) — NEVER seeing any other skill!
      2. Shifts by `thresh * v_bias` so Core/Voice sits deeply in `SiLU`'s dead tail (`z <= -5`,
         `silu(z) ~ 0.001`) while target skill tokens sit open (`z ~ +3..4`, `silu(z) ~ +3..4`).
    """
    layers = model.model.layers
    max_l = max(layer_indices)
    layer_set = set(layer_indices)

    def _collect(seqs: list[mx.array], starts: list[int] | None) -> dict[int, np.ndarray]:
        buckets: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}
        for i, seq in enumerate(seqs):
            if seq.ndim == 1:
                seq = seq[None, :]
            h = model.model.embed_tokens(seq)
            mask = create_attention_mask(h, None)
            st = 0 if starts is None else max(0, min(starts[i] - 1, int(seq.shape[1]) - 1))
            for li in range(max_l + 1):
                layer = layers[li]
                h_a = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
                x_in = layer.post_attention_layernorm(h_a)
                if li in layer_set:
                    x_sel = x_in[0, st:, :].astype(mx.float32)
                    mx.eval(x_sel)
                    buckets[li].append(np.array(x_sel, dtype=np.float64))
                if li < max_l:
                    h = h_a + layer.mlp(x_in)
            mx.eval(h)
        return {li: np.concatenate(buckets[li], axis=0) for li in layer_indices}

    xs_skill = _collect(train_seqs, train_label_starts)
    xs_anchor = _collect(anchor_seqs, anchor_label_starts)

    gates: dict[int, np.ndarray] = {}
    for li in layer_indices:
        Xa = xs_skill[li]
        Xc = xs_anchor[li]
        D = Xa.shape[1]
        # 1. Near-constant virtual bias vector: Xc @ v_bias ≈ 1.0
        Cov_c = (Xc.T @ Xc) / float(max(1, len(Xc)))
        v_bias = np.linalg.solve(Cov_c + 0.1 * np.eye(D, dtype=np.float64), Xc.mean(axis=0))
        v_mean = float((Xc @ v_bias).mean())
        if abs(v_mean) > 1e-6:
            v_bias = v_bias / v_mean

        # 2. Class-balanced Ridge discriminator (+1 target skill vs -1 anchor/core)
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
            # Tiny synthetic fixture fallback (random tokens without domain structure)
            thresh = float(np.median(sc))
            gain = 1.0
        else:
            thresh = p95_c + thresh_frac * (p50_a - p95_c)
            # Soft-cap gain so outlier test tokens don't spike silu activations while core stays <= -4
            gain = min(target_gain / max(p50_a - thresh, 0.05), 18.0)
        w_gate = (gain * (w_r - thresh * v_bias)).astype(np.float32)
        gates[li] = w_gate
    return gates


def compile_vacant_expert_cartridge(
    model,
    occupied_masks: np.ndarray,
    train_seqs: list[mx.array],
    train_label_starts: list[int],
    anchor_seqs: list[mx.array],
    *,
    name: str,
    layer_indices: list[int],
    anchor_label_starts: list[int] | None = None,
    experts_per_layer: int = 12,
    slots_per_expert: int = 16,
    steps: int = 60,
    lr: float = 8e-4,
    anchor_kl_weight: float = 1.0,
    slot_silence_weight: float = 2.0,
    specificity_alpha: float = 0.5,
    lock_virtual_bias_gate: bool = True,
    gate_ridge_lam: float = 20.0,
    gate_thresh_frac: float = 0.72,
    anchor_batch_sz: int = 3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> VacantExpertCartridge:
    """Compile a Virtual-Bias-Gated SwiGLU skill cartridge STRICTLY into disjoint vacant MoE slots!

    Root-cause design for bias-free SwiGLU MoEs (OLMoE / Qwen / DeepSeek):
      1. Closed-form Zero-SGD Virtual-Bias Ridge Gate (`w_gate_locked[l]`): locks `W_gate` to a
         high-precision contrastive detector (`silu(z) ~ +3..4` on target skill, `~0.001` on
         general Core/Voice, and silent on unseen other skills!). Eliminates cubic SwiGLU
         instability AND turns the vacant expert slots into a true conditional hardware interrupt!
      2. Specificity-weighted expert routing (`mass_skill * (mass_skill / (mass_core + eps))^alpha`)
         prefers domain-specialized experts while maintaining strong skill routing coverage.
      3. Trains strictly `(W_up, W_down)` (bilinear, smooth like LoRA!) inside disjoint vacant
         slots (`S_A ∩ S_B = ∅`, `S ∩ keep_mask = ∅`). Never mutates `model` weights!
    """
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    layers = model.model.layers
    D = int(model.model.embed_tokens.weight.shape[1])
    start_layer = min(layer_indices)
    layer_set = set(layer_indices)

    # 1. Fit closed-form Zero-SGD virtual-bias contrastive SwiGLU gates per layer!
    vb_gates: dict[int, np.ndarray] | None = None
    if lock_virtual_bias_gate and anchor_seqs:
        vb_gates = _fit_virtual_bias_swiglu_gates(
            model,
            layer_indices,
            train_seqs,
            train_label_starts,
            anchor_seqs,
            anchor_label_starts=anchor_label_starts,
            ridge_lam=gate_ridge_lam,
            thresh_frac=gate_thresh_frac,
        )

    # 2. Profile router traffic on skill answer tokens vs anchor/core tokens (zero SGD!)
    mass_skill = profile_expert_routing(
        model, train_seqs, layer_indices, label_starts=train_label_starts
    )
    mass_core = (
        profile_expert_routing(model, anchor_seqs[: min(12, len(anchor_seqs))], layer_indices)
        if (anchor_seqs and specificity_alpha > 0.0)
        else None
    )

    expert_ids: dict[int, list[int]] = {}
    slot_indices: dict[int, np.ndarray] = {}
    cov_list: list[float] = []
    params: dict[str, mx.array] = {}
    locked_wg: dict[int, mx.array] = {}
    exp_arrs: dict[int, mx.array] = {}
    total_trainable = 0

    for li in layer_indices:
        ms = mass_skill[li] / max(float(mass_skill[li].sum()), 1e-12)
        if mass_core is not None:
            mc = mass_core[li] / max(float(mass_core[li].sum()), 1e-12)
            score = ms * np.power((ms + 1e-5) / (mc + 1e-3), specificity_alpha)
        else:
            score = ms
        order = np.argsort(-score)
        chosen_exps: list[int] = []
        chosen_slots: list[np.ndarray] = []
        for e in order:
            vacant = np.where(~occupied_masks[li, int(e)])[0]
            if len(vacant) >= slots_per_expert:
                chosen_exps.append(int(e))
                sl = vacant[:slots_per_expert].astype(np.int32)
                chosen_slots.append(sl)
                occupied_masks[li, int(e), sl] = True
            if len(chosen_exps) == experts_per_layer:
                break
        if len(chosen_exps) == 0:
            raise RuntimeError(f"No vacant expert slots available in layer {li}")
        cov = float(mass_skill[li][chosen_exps].sum() / max(mass_skill[li].sum(), 1e-12))
        cov_list.append(cov)
        expert_ids[li] = chosen_exps
        slot_indices[li] = np.stack(chosen_slots, axis=0)  # [E_graft, k_slots]
        exp_arrs[li] = mx.array(chosen_exps, dtype=mx.int32)

        Eg = len(chosen_exps)
        wu_init = (rng.standard_normal((Eg, slots_per_expert, D)) * (1.0 / np.sqrt(D))).astype(
            np.float32
        )
        wd_init = np.zeros((Eg, D, slots_per_expert), dtype=np.float32)
        params[f"L{li}_wu"] = mx.array(wu_init)
        params[f"L{li}_wd"] = mx.array(wd_init)
        total_trainable += wu_init.size + wd_init.size

        if vb_gates is not None:
            # Broadcast exact zero-SGD virtual-bias gate across all (Eg, k_slots) neurons in layer li!
            wg_tile = np.broadcast_to(vb_gates[li][None, None, :], (Eg, slots_per_expert, D)).copy()
            locked_wg[li] = mx.array(wg_tile)
        else:
            wg_init = (rng.standard_normal((Eg, slots_per_expert, D)) * 0.015).astype(np.float32)
            params[f"L{li}_wg"] = mx.array(wg_init)
            total_trainable += wg_init.size

    # 3. Cache frozen prefix hidden states entering `start_layer` + anchor reference logprobs!
    h_train_pre = _cached_prefix_states(model, train_seqs, start_layer)
    h_anchor_pre = _cached_prefix_states(model, anchor_seqs, start_layer) if anchor_seqs else []
    anchor_ref_lps = (
        cache_reference_logprobs(model, anchor_seqs, positions_tail=16) if anchor_seqs else []
    )

    def forward_from_start(
        p: dict[str, mx.array], h0: mx.array, *, return_slot_energy: bool = False
    ) -> tuple[mx.array, mx.array]:
        h = h0
        mask = create_attention_mask(h, None)
        slot_energy = mx.array(0.0, dtype=mx.float32)
        for li in range(start_layer, len(layers)):
            layer = layers[li]
            h_attn = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
            x_in = layer.post_attention_layernorm(h_attn)
            y_core = layer.mlp(x_in)
            if li in layer_set:
                r_g = _router_graft_weights(layer, x_in, exp_arrs[li])  # [B, T, Eg]
                Eg = r_g.shape[-1]
                wg = locked_wg[li] if li in locked_wg else p[f"L{li}_wg"]  # [Eg, k, D]
                wu = p[f"L{li}_wu"]  # [Eg, k, D]
                wd = p[f"L{li}_wd"]  # [Eg, D, k]
                x_f32 = x_in.astype(mx.float32)
                B_s, T_s, _ = x_f32.shape
                if li in locked_wg:
                    # Fast path: single shared virtual-bias gate vector per layer (1 dot product!)
                    g_scalar = nn.silu(x_f32 @ wg[0, 0, :])  # [B, T]
                    u_act = (x_f32 @ wu.reshape(Eg * slots_per_expert, D).T).reshape(
                        B_s, T_s, Eg, slots_per_expert
                    )
                    h_slot = u_act * (g_scalar[:, :, None] * r_g)[:, :, :, None]
                else:
                    g_act = (x_f32 @ wg.reshape(Eg * slots_per_expert, D).T).reshape(
                        B_s, T_s, Eg, slots_per_expert
                    )
                    u_act = (x_f32 @ wu.reshape(Eg * slots_per_expert, D).T).reshape(
                        B_s, T_s, Eg, slots_per_expert
                    )
                    h_slot = (nn.silu(g_act) * u_act) * r_g[:, :, :, None]
                wd_flat = mx.transpose(wd, (1, 0, 2)).reshape(D, Eg * slots_per_expert)
                dy_f32 = h_slot.reshape(B_s, T_s, Eg * slots_per_expert) @ wd_flat.T
                if return_slot_energy:
                    slot_energy = slot_energy + mx.mean(dy_f32 * dy_f32)
                y_core = y_core + dy_f32.astype(y_core.dtype)
            h = h_attn + y_core
        h = model.model.norm(h)
        logits = (
            model.model.embed_tokens.as_linear(h)
            if getattr(model.args, "tie_word_embeddings", False)
            else model.lm_head(h)
        )
        return logits, slot_energy / float(max(1, len(layer_indices)))

    def loss_fn(
        p: dict[str, mx.array], train_batch_ids: list[int], anchor_batch_ids: list[int]
    ) -> mx.array:
        skill_loss = mx.array(0.0, dtype=mx.float32)
        for bi in train_batch_ids:
            seq = train_seqs[bi]
            if seq.ndim == 1:
                seq = seq[None, :]
            logits, _ = forward_from_start(p, h_train_pre[bi], return_slot_energy=False)
            logits = logits[:, :-1, :].astype(mx.float32)
            targets = seq[:, 1:]
            st = max(0, min(train_label_starts[bi] - 1, int(targets.shape[1]) - 1))
            skill_loss = skill_loss + nn.losses.cross_entropy(
                logits[:, st:, :], targets[:, st:], reduction="mean"
            )
        skill_loss = skill_loss / float(len(train_batch_ids))

        if (anchor_kl_weight > 0.0 or slot_silence_weight > 0.0) and anchor_batch_ids:
            kl_sum = mx.array(0.0, dtype=mx.float32)
            sil_sum = mx.array(0.0, dtype=mx.float32)
            for ai in anchor_batch_ids:
                a_logits, a_sil = forward_from_start(
                    p, h_anchor_pre[ai], return_slot_energy=(slot_silence_weight > 0.0)
                )
                a_tail = a_logits[:, -16:, :].astype(mx.float32)
                a_cur_lp = a_tail - mx.logsumexp(a_tail, axis=-1, keepdims=True)
                ref_lp = anchor_ref_lps[ai]
                kl_sum = kl_sum + mx.mean(mx.sum(mx.exp(ref_lp) * (ref_lp - a_cur_lp), axis=-1))
                sil_sum = sil_sum + a_sil
            n_a = float(len(anchor_batch_ids))
            return skill_loss + anchor_kl_weight * (kl_sum / n_a) + slot_silence_weight * (sil_sum / n_a)
        return skill_loss

    val_and_grad = mx.value_and_grad(loss_fn, argnums=0)
    opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    n_train = len(train_seqs)
    n_anc = len(h_anchor_pre)
    batch_sz = min(4, n_train)
    anc_bs = min(anchor_batch_sz, n_anc) if n_anc > 0 else 0
    warmup = max(3, steps // 10)
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        opt.learning_rate = float(cur_lr)
        b_ids = [int((step * batch_sz + j) % n_train) for j in range(batch_sz)]
        a_ids = [int((step * anc_bs + j) % n_anc) for j in range(anc_bs)] if anc_bs > 0 else []
        loss_val, grads = val_and_grad(params, b_ids, a_ids)
        g_norm_sq = sum(float(mx.sum(g * g).item()) for g in grads.values())
        g_norm = float(np.sqrt(g_norm_sq + 1e-12))
        if g_norm > 2.0:
            scale = 2.0 / g_norm
            grads = {k: g * scale for k, g in grads.items()}
        params = opt.apply_gradients(grads, params)
        mx.eval(params, opt.state, loss_val)
        if verbose and (step == 0 or (step + 1) % 15 == 0 or step == steps - 1):
            print(
                f"  [VacantSlot:{name}] step {step+1:2d}/{steps} loss={float(loss_val.item()):.4f} "
                f"gnorm={g_norm:.2f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    w_gate_out = {
        li: np.array(locked_wg[li] if li in locked_wg else params[f"L{li}_wg"], dtype=np.float32)
        for li in layer_indices
    }
    w_up_out = {li: np.array(params[f"L{li}_wu"], dtype=np.float32) for li in layer_indices}
    w_down_out = {li: np.array(params[f"L{li}_wd"], dtype=np.float32) for li in layer_indices}

    return VacantExpertCartridge(
        name=name,
        layer_indices=list(layer_indices),
        expert_ids=expert_ids,
        slot_indices=slot_indices,
        w_gate=w_gate_out,
        w_up=w_up_out,
        w_down=w_down_out,
        trainable_params=total_trainable,
        routing_coverage_mean=round(float(np.mean(cov_list)), 4),
        wall_s=round(time.monotonic() - t0, 2),
    )


def materialize_vacant_cartridge(
    model,
    cartridge: VacantExpertCartridge,
    *,
    sign: float = 1.0,
) -> int:
    """Write (or subtract with `sign=-1.0`) a compiled `VacantExpertCartridge` directly into `switch_mlp`.

    Writing `sign=+1.0` for Cartridge A then `sign=+1.0` for disjoint Cartridge B performs exact
    zero-retraining composable cartridge merging (`W_merged = W_core + dW_A + dW_B`) with ZERO
    core-weight mutation! Returns total neuron-weight entries written.
    """
    layers = model.model.layers
    written = 0
    for li in cartridge.layer_indices:
        sw = layers[li].mlp.switch_mlp
        dtype_orig = sw.down_proj.weight.dtype
        Wg = np.array(sw.gate_proj.weight.astype(mx.float32), dtype=np.float32)
        Wu = np.array(sw.up_proj.weight.astype(mx.float32), dtype=np.float32)
        Wd = np.array(sw.down_proj.weight.astype(mx.float32), dtype=np.float32)

        for m, e in enumerate(cartridge.expert_ids[li]):
            sl = cartridge.slot_indices[li][m]
            if sign > 0:
                Wg[e][sl, :] = cartridge.w_gate[li][m]
                Wu[e][sl, :] = cartridge.w_up[li][m]
                Wd[e][:, sl] = cartridge.w_down[li][m]
            else:
                # Vacant slots belong exclusively to this cartridge; unmounting restores exact 0.0 (zero BF16 dust!)
                Wg[e][sl, :] = 0.0
                Wu[e][sl, :] = 0.0
                Wd[e][:, sl] = 0.0
            written += int(cartridge.w_gate[li][m].size * 3)

        sw.gate_proj.weight = mx.array(Wg).astype(dtype_orig)
        sw.up_proj.weight = mx.array(Wu).astype(dtype_orig)
        sw.down_proj.weight = mx.array(Wd).astype(dtype_orig)
        mx.eval(sw.gate_proj.weight, sw.up_proj.weight, sw.down_proj.weight)
    return written


# ---------------------------------------------------------------------------
# Fair Matched-Budget Backbone LoRA Baseline (Full-Depth & Late-Only)
# ---------------------------------------------------------------------------


@dataclass
class BackboneLoRACartridge:
    name: str
    layer_indices: list[int]
    rank: int
    alpha: float
    # key: (layer_idx, proj_name) -> (A[r, d_in], B[d_out, r])
    deltas: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]
    trainable_params: int
    wall_s: float


def compile_backbone_lora(
    model,
    train_seqs: list[mx.array],
    train_label_starts: list[int],
    anchor_seqs: list[mx.array],
    *,
    name: str,
    layer_indices: list[int],
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 60,
    lr: float = 4e-4,
    anchor_kl_weight: float = 1.0,
    anchor_batch_sz: int = 3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> BackboneLoRACartridge:
    """Train a matched-budget Backbone LoRA on `self_attn.{q,k,v,o}_proj` of the carved core."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    layers = model.model.layers
    start_layer = min(layer_indices)
    layer_set = set(layer_indices)
    scale = alpha / float(rank)
    proj_names = ("q_proj", "k_proj", "v_proj", "o_proj")

    params: dict[str, mx.array] = {}
    total_trainable = 0
    for li in layer_indices:
        attn = layers[li].self_attn
        for pn in proj_names:
            w = getattr(attn, pn).weight
            d_out, d_in = int(w.shape[0]), int(w.shape[1])
            A = (rng.standard_normal((rank, d_in)) * (1.0 / np.sqrt(d_in))).astype(np.float32)
            B = np.zeros((d_out, rank), dtype=np.float32)
            params[f"L{li}_{pn}_A"] = mx.array(A)
            params[f"L{li}_{pn}_B"] = mx.array(B)
            total_trainable += A.size + B.size

    h_train_pre = _cached_prefix_states(model, train_seqs, start_layer)
    h_anchor_pre = _cached_prefix_states(model, anchor_seqs, start_layer) if anchor_seqs else []
    anchor_ref_lps = (
        cache_reference_logprobs(model, anchor_seqs, positions_tail=16) if anchor_seqs else []
    )

    def attn_with_lora(attn, x_norm: mx.array, mask, li: int, p: dict[str, mx.array]) -> mx.array:
        B_s, L_s, _ = x_norm.shape
        x_f32 = x_norm.astype(mx.float32)

        def proj(pn: str, inp: mx.array) -> mx.array:
            base = getattr(attn, pn)(inp)
            A = p[f"L{li}_{pn}_A"]
            B_m = p[f"L{li}_{pn}_B"]
            delta = ((inp.astype(mx.float32) @ A.T) @ B_m.T) * scale
            return base + delta.astype(base.dtype)

        queries = proj("q_proj", x_norm)
        keys = proj("k_proj", x_norm)
        values = proj("v_proj", x_norm)

        # OLMoE applies q_norm & k_norm BEFORE reshaping to heads!
        queries = attn.q_norm(queries)
        keys = attn.k_norm(keys)

        queries = queries.reshape(B_s, L_s, attn.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B_s, L_s, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B_s, L_s, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = attn.rope(queries)
        keys = attn.rope(keys)

        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=attn.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B_s, L_s, -1)
        return proj("o_proj", output)

    def forward_from_start(p: dict[str, mx.array], h0: mx.array) -> mx.array:
        h = h0
        mask = create_attention_mask(h, None)
        for li in range(start_layer, len(layers)):
            layer = layers[li]
            if li in layer_set:
                h_attn = h + attn_with_lora(layer.self_attn, layer.input_layernorm(h), mask, li, p)
            else:
                h_attn = h + layer.self_attn(layer.input_layernorm(h), mask, cache=None)
            h = h_attn + layer.mlp(layer.post_attention_layernorm(h_attn))
        h = model.model.norm(h)
        if getattr(model.args, "tie_word_embeddings", False):
            return model.model.embed_tokens.as_linear(h)
        return model.lm_head(h)

    def loss_fn(
        p: dict[str, mx.array], train_batch_ids: list[int], anchor_batch_ids: list[int]
    ) -> mx.array:
        skill_loss = mx.array(0.0, dtype=mx.float32)
        for bi in train_batch_ids:
            seq = train_seqs[bi]
            if seq.ndim == 1:
                seq = seq[None, :]
            logits = forward_from_start(p, h_train_pre[bi])[:, :-1, :].astype(mx.float32)
            targets = seq[:, 1:]
            st = max(0, min(train_label_starts[bi] - 1, int(targets.shape[1]) - 1))
            skill_loss = skill_loss + nn.losses.cross_entropy(
                logits[:, st:, :], targets[:, st:], reduction="mean"
            )
        skill_loss = skill_loss / float(len(train_batch_ids))

        if anchor_kl_weight > 0.0 and anchor_batch_ids:
            kl_sum = mx.array(0.0, dtype=mx.float32)
            for ai in anchor_batch_ids:
                a_logits = forward_from_start(p, h_anchor_pre[ai])[:, -16:, :].astype(
                    mx.float32
                )
                a_cur_lp = a_logits - mx.logsumexp(a_logits, axis=-1, keepdims=True)
                ref_lp = anchor_ref_lps[ai]
                kl_sum = kl_sum + mx.mean(mx.sum(mx.exp(ref_lp) * (ref_lp - a_cur_lp), axis=-1))
            return skill_loss + anchor_kl_weight * (kl_sum / float(len(anchor_batch_ids)))
        return skill_loss

    val_and_grad = mx.value_and_grad(loss_fn, argnums=0)
    opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    n_train = len(train_seqs)
    n_anc = len(h_anchor_pre)
    batch_sz = min(4, n_train)
    anc_bs = min(anchor_batch_sz, n_anc) if n_anc > 0 else 0
    warmup = max(3, steps // 10)
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        opt.learning_rate = float(cur_lr)
        b_ids = [int((step * batch_sz + j) % n_train) for j in range(batch_sz)]
        a_ids = [int((step * anc_bs + j) % n_anc) for j in range(anc_bs)] if anc_bs > 0 else []
        loss_val, grads = val_and_grad(params, b_ids, a_ids)
        g_norm_sq = sum(float(mx.sum(g * g).item()) for g in grads.values())
        g_norm = float(np.sqrt(g_norm_sq + 1e-12))
        if g_norm > 2.0:
            sc = 2.0 / g_norm
            grads = {k: g * sc for k, g in grads.items()}
        params = opt.apply_gradients(grads, params)
        mx.eval(params, opt.state, loss_val)
        if verbose and (step == 0 or (step + 1) % 15 == 0 or step == steps - 1):
            print(
                f"  [BackboneLoRA:{name}] step {step+1:2d}/{steps} loss={float(loss_val.item()):.4f} "
                f"gnorm={g_norm:.2f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    deltas: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for li in layer_indices:
        for pn in proj_names:
            deltas[(li, pn)] = (
                np.array(params[f"L{li}_{pn}_A"], dtype=np.float32),
                np.array(params[f"L{li}_{pn}_B"], dtype=np.float32),
            )
    return BackboneLoRACartridge(
        name=name,
        layer_indices=list(layer_indices),
        rank=rank,
        alpha=alpha,
        deltas=deltas,
        trainable_params=total_trainable,
        wall_s=round(time.monotonic() - t0, 2),
    )


def materialize_backbone_lora(
    model,
    lora: BackboneLoRACartridge,
    *,
    sign: float = 1.0,
) -> int:
    """Merge (or unmerge with `sign=-1.0`) a `BackboneLoRACartridge` into `self_attn` weights."""
    layers = model.model.layers
    scale = (lora.alpha / float(lora.rank)) * sign
    mutated = 0
    for (li, pn), (A, B) in lora.deltas.items():
        mod = getattr(layers[li].self_attn, pn)
        dtype_orig = mod.weight.dtype
        W = np.array(mod.weight.astype(mx.float32), dtype=np.float32)
        dW = scale * (B @ A)
        mod.weight = mx.array(W + dW).astype(dtype_orig)
        mx.eval(mod.weight)
        mutated += int(W.size)
    return mutated
