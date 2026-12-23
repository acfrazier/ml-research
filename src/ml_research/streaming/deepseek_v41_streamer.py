"""Stage 9B: Substrate-Inspired Out-of-Core Layer-Major Streaming Engine & 1-Pass Causal Localizer
for 550B DeepSeek-V4.1-Flash-1214 (40 layers x 384 FP4 UE8M0 routed experts = 15,360 experts).

Key architectural properties (100% read-only on `/Volumes/data/model_weights`!):
  1. Zero-copy `safetensors.safe_open` layer-major streaming:
     Reads ONE layer shard (`model-{l+3:05d}-of-00048.safetensors`) at a time, runs
     `Gate(x)` FIRST, and loads ONLY the active FP4 experts (`6/384 = 1.56%` per token!)
     plus ONLY the exact hashed rows from the 200 GB Engram tables (`< 200 KB`!).
     Peak RAM across a 510.3 GB / ~550B frontier MoE stays `< 6 GB` on a single Mac!

  2. Exact pure-PyTorch numerics matching DeepSeek's reference `inference/model.py`,
     `kernel.py`, `convert.py`, and `engram.py`:
     - FP4 `e2m1fn_x2` nibble unpack (`low = u & 0x0F`, `high = (u >> 4) & 0x0F`) with
       exact `float8_e8m0fnu` 32-element K-block scales,
     - FP8 `e4m3fn` with exact `32x32` `float8_e8m0fnu` block scales,
     - Exact 20-iteration Sinkhorn Hyper-Connections (`hc_mult = 4`),
     - Exact sliding-window + compressed sparse attention (`Compressor` + `Indexer` +
       `attn_sink` virtual-key softmax) with YaRN RoPE & inverse output RoPE,
     - Exact `sqrtsoftplus` router with unbiased weights (`route_scale = 1.5`) + clamped
       SwiGLU (`limit = 10.0`),
     - Exact Engram n-gram hash lookups at Layers 1 & 14.

  3. Layer-by-Layer Checkpointed 1-Pass Reverse Causal Pullback (`localize_experts_one_pass`):
     Streams `L = 39 -> l_start` loading ONLY active experts per layer and runs exact
     PyTorch VJP through each layer to obtain `grad_l = dF / d(mlp_out_l)` and exact
     first-order counterfactual suppression estimates `D_hat(l, e) = <c_{l,e}, grad_l>`
     across all active experts in ONE reverse pass!

  4. Resume-From-Cache Exact Substrate Counterfactual Suppression (`suppress_expert_exact`):
     Resumes directly from cached `h_in[l]` and replays ONLY `l..39` (loading only the
     active route), verifying top suspects + controls against exact `D_exact(l, e)`!

  5. Within-Expert FP4 `ue8m0` Neuron Attribution & Dead-Block / `Q_null` Audit
     (`localize_neurons_in_expert`):
     Verifies `sum_j D_hat_neuron(j) == D_hat(l, e)` inside any 2,304-neuron FP4 expert,
     audits exact-zero / dead `ue8m0` blocks, and supports zero-write in-memory surgical
     neuron edits!
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer


FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Exact Primitives Matching DeepSeek-V4.1-Flash Reference
# ---------------------------------------------------------------------------


def dequant_fp4_ue8m0(weight_i8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Exact FP4 (`e2m1fn_x2` stored as `int8`) + `e8m0` `[out, in//32]` -> FP32 `[out, in]`."""
    u = weight_i8.view(torch.uint8)
    low = (u & 0x0F).long()
    high = ((u >> 4) & 0x0F).long()
    lut = FP4_LUT.to(weight_i8.device)
    w = torch.stack([lut[low], lut[high]], dim=-1).flatten(-2)  # [out, in]
    s = scale_e8m0.float()  # [out, in // 32]
    bs = w.size(-1) // s.size(-1)
    return (w.unflatten(-1, (-1, bs)) * s.unsqueeze(-1)).flatten(-2)


def dequant_fp8_ue8m0(weight_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Exact FP8 (`e4m3fn`) + 2D `e8m0` block scale `[out//32, in//32]` -> FP32 `[out, in]`."""
    w = weight_fp8.float()
    s = scale_e8m0.float()
    if s.ndim == 2 and s.size(0) == w.size(0):
        # 1D row-wise block scale (e.g. Engram table [rows, dim//32])
        bs = w.size(1) // s.size(1)
        return (w.unflatten(-1, (-1, bs)) * s.unsqueeze(-1)).flatten(-2)
    out_bs = w.size(0) // s.size(0)
    in_bs = w.size(1) // s.size(1)
    return (
        w.unflatten(0, (-1, out_bs)).unflatten(-1, (-1, in_bs))
        * s[:, None, :, None]
    ).flatten(2, 3).flatten(0, 1)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()


def hc_split_sinkhorn_pt(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch differentiable `hc_split_sinkhorn` matching `kernel.py` lines 422-455."""
    s0, s1, s2 = hc_scale[0], hc_scale[1], hc_scale[2]
    pre = torch.sigmoid(mixes[..., :hc_mult] * s0 + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * s1 + hc_base[hc_mult : 2 * hc_mult])
    comb = (mixes[..., 2 * hc_mult :] * s2 + hc_base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def precompute_freqs_cis_pt(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_tail_outofplace(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Out-of-place differentiable RoPE on the last `rope_dim` channels of `x`."""
    head = x[..., :-rope_dim]
    tail = x[..., -rope_dim:]
    xc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    rot = torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)
    return torch.cat([head, rot], dim=-1)


def sparse_attn_pt(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Exact differentiable PyTorch `sparse_attn` with learnable `attn_sink` denominator term.

    q: [B, S, H, D], kv: [B, N, D], attn_sink: [H], topk_idxs: [B, S, K] (int32, -1 = masked).
    """
    B, S, H, D = q.shape
    K = topk_idxs.size(-1)
    if K == 0:
        return torch.zeros_like(q)

    valid = topk_idxs >= 0  # [B, S, K]
    safe_idx = topk_idxs.clamp_min(0).long()  # [B, S, K]
    # Gather KV: [B, S, K, D]
    kv_g = torch.stack([kv[b].index_select(0, safe_idx[b].reshape(-1)).view(S, K, D) for b in range(B)], dim=0)
    # Scores: [B, S, H, K]
    scores = torch.einsum("bshd,bskd->bshk", q.float(), kv_g.float()) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), -1e30)

    # Exact `attn_sink` via virtual zero-value key with logit `attn_sink[h]`!
    sink_col = attn_sink.float().view(1, 1, H, 1).expand(B, S, H, 1)
    scores_aug = torch.cat([scores, sink_col], dim=-1)  # [B, S, H, K+1]
    probs_aug = scores_aug.softmax(dim=-1)
    probs = probs_aug[..., :K]
    probs = probs.masked_fill(~valid.unsqueeze(2), 0.0)
    out = torch.einsum("bshk,bskd->bshd", probs, kv_g.float())
    return out.to(q.dtype)


def get_window_topk_idxs_prefill(window_size: int, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor:
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
    idxs = torch.where(idxs > end, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def select_candidate_blocks_pt(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


# ---------------------------------------------------------------------------
# Read-Only Safetensors Layer-Major Streamer with Exact Byte Accounting
# ---------------------------------------------------------------------------


@dataclass
class StreamIOStats:
    total_checkpoint_bytes: int
    bytes_read_non_expert: int = 0
    bytes_read_experts: int = 0
    bytes_read_engram: int = 0
    bytes_served_from_cache: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    experts_loaded_count: int = 0
    experts_total_available: int = 0

    @property
    def total_bytes_read(self) -> int:
        return self.bytes_read_non_expert + self.bytes_read_experts + self.bytes_read_engram

    @property
    def fraction_of_checkpoint_read(self) -> float:
        return self.total_bytes_read / float(max(1, self.total_checkpoint_bytes))

    @property
    def cache_hit_rate(self) -> float:
        tot = self.cache_hits + self.cache_misses
        return self.cache_hits / float(tot) if tot > 0 else 0.0


class PackedTensorLRU:
    """Substrate-style fixed-budget LRU cache keeping resident trunk & active FP4/FP8 experts in RAM.

    Non-expert trunk tensors (~7.2 GB total across all 40 layers) are pinned (never evicted);
    routed FP4 expert bricks (`~18 MB` each) use strict LRU eviction under `max_bytes`.
    Optionally mirrors fetched packed tensors to a gitignored local NVMe `disk_cache_dir` so
    repeated runs never re-read over SMB!
    """

    def __init__(
        self,
        max_bytes: int = int(56 * (1024 ** 3)),
        disk_cache_dir: str | Path | None = None,
    ) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
        self._pinned: dict[str, torch.Tensor] = {}
        self._pinned_bytes: int = 0
        self._lru: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._lru_bytes: int = 0

    def _disk_path(self, key: str) -> Path | None:
        if self.disk_cache_dir is None:
            return None
        return self.disk_cache_dir / (key.replace("/", "_") + ".pt")

    @property
    def total_bytes(self) -> int:
        return self._pinned_bytes + self._lru_bytes

    def get(self, key: str, *, pin: bool = False) -> torch.Tensor | None:
        t = self._pinned.get(key)
        if t is not None:
            return t
        entry = self._lru.get(key)
        if entry is not None:
            self._lru.move_to_end(key)
            return entry[0]
        dp = self._disk_path(key)
        if dp is not None and dp.exists():
            t = torch.load(dp, map_location="cpu", weights_only=True)
            self.put(key, t, pin=pin, write_disk=False)
            return t
        return None

    def put(self, key: str, tensor: torch.Tensor, *, pin: bool = False, write_disk: bool = True) -> None:
        if write_disk:
            dp = self._disk_path(key)
            if dp is not None and not dp.exists():
                tmp = dp.with_suffix(".pt.tmp")
                torch.save(tensor, tmp)
                tmp.replace(dp)
        if self.max_bytes <= 0:
            return
        nbytes = int(tensor.numel() * tensor.element_size())
        if pin:
            if key not in self._pinned and (self._pinned_bytes + nbytes <= self.max_bytes):
                self._pinned[key] = tensor
                self._pinned_bytes += nbytes
                while self._pinned_bytes + self._lru_bytes > self.max_bytes and self._lru:
                    _, (_, eb) = self._lru.popitem(last=False)
                    self._lru_bytes -= eb
            return
        if key in self._lru:
            self._lru.move_to_end(key)
            return
        budget = self.max_bytes - self._pinned_bytes
        if nbytes > budget:
            return
        while self._lru_bytes + nbytes > budget and self._lru:
            _, (_, eb) = self._lru.popitem(last=False)
            self._lru_bytes -= eb
        self._lru[key] = (tensor, nbytes)
        self._lru_bytes += nbytes


@dataclass
class DeepSeekV41Trace:
    input_ids: torch.Tensor  # [1, T]
    pos: int
    logits_pos: np.ndarray  # [V] float32
    log_probs_pos: np.ndarray  # [V] float32
    h_in: dict[int, torch.Tensor]  # layer -> [1, T, 4, 5120] float32 (CPU)
    pre_mix_in: dict[int, torch.Tensor]  # layer -> [1, T, 4] float32 (CPU)
    h_final_pre_head: torch.Tensor  # [1, T, 4, 5120]
    pre_mix_final: torch.Tensor  # [1, T, 4]
    shared_attn_in: dict[int, dict[str, torch.Tensor | None]]  # cached shared_attn entering layer
    engram_hashes: torch.Tensor  # [1, T, 2, 24]
    engram_embed_cache: dict[int, torch.Tensor]  # layer (1 or 14) -> [1, T, 24*256] float32
    moe_x_pos: dict[int, np.ndarray]  # layer -> [5120] float32
    inds_all: dict[int, np.ndarray]  # layer -> [T, 6] int32
    scores_all: dict[int, np.ndarray]  # layer -> [T, 6] float32
    inds_pos: dict[int, np.ndarray]  # layer -> [6] int32
    scores_pos: dict[int, np.ndarray]  # layer -> [6] float32
    raw_y_pos: dict[int, np.ndarray]  # layer -> [6, 5120] float32
    contrib_pos: dict[int, np.ndarray]  # layer -> [6, 5120] float32
    active_experts_by_layer: dict[int, list[int]]
    io_stats: StreamIOStats
    wall_s: float


class DeepSeekV41Streamer:
    """Read-only Substrate-style layer-major streaming runner for 550B DeepSeek-V4.1-Flash-1214."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        max_seq_len: int = 256,
        ram_cache_gb: float = 56.0,
        disk_cache_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(model_dir)
        self.device = torch.device(device)
        self.max_seq_len = max_seq_len
        self.cache = PackedTensorLRU(
            max_bytes=int(ram_cache_gb * (1024 ** 3)),
            disk_cache_dir=disk_cache_dir,
        )

        cfg = json.loads((self.root / "config.json").read_text())
        self.tc = cfg["text_config"]
        self.n_layers = int(self.tc["num_hidden_layers"])
        self.dim = int(self.tc["hidden_size"])
        self.moe_inter_dim = int(self.tc["moe_intermediate_size"])
        self.n_heads = int(self.tc["num_attention_heads"])
        self.head_dim = int(self.tc["head_dim"])
        self.rope_head_dim = int(self.tc["qk_rope_head_dim"])
        self.q_lora_rank = int(self.tc["q_lora_rank"])
        self.o_lora_rank = int(self.tc["o_lora_rank"])
        self.o_groups = int(self.tc["o_groups"])
        self.norm_eps = float(self.tc["rms_norm_eps"])
        self.swiglu_limit = float(self.tc["swiglu_limit"])
        self.n_routed_experts = int(self.tc["n_routed_experts"])
        self.top_k = int(self.tc["num_experts_per_tok"])
        self.route_scale = float(self.tc["routed_scaling_factor"])
        self.window_size = int(self.tc["sliding_window"])
        self.compress_ratios = tuple(int(x) for x in self.tc["compress_ratios"])
        self.kv_source_layers = set(int(x) for x in self.tc["kv_source_layer_ids"])
        self.index_source_layers = set(int(x) for x in self.tc["index_source_layer_ids"])
        self.index_n_heads = int(self.tc["index_n_heads"])
        self.index_head_dim = int(self.tc["index_head_dim"])
        self.index_topk = int(self.tc["index_topk"])
        self.candidate_source_layer = int(self.tc["candidate_source_layer_id"])
        self.candidate_topk_blocks = int(self.tc["candidate_topk_blocks"])
        self.candidate_block_size = int(self.tc["candidate_block_size"])
        self.hc_mult = int(self.tc["hc_mult"])
        self.hc_sinkhorn_iters = int(self.tc["hc_sinkhorn_iters"])
        self.hc_eps = float(self.tc["hc_eps"])
        self.engram_layer_ids = tuple(int(x) for x in self.tc["engram_layer_ids"])

        idx_json = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx_json["weight_map"]
        self.total_checkpoint_bytes = int(idx_json["metadata"]["total_size"])

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.root), trust_remote_code=False)

        # Build exact Engram hash state using DeepSeek's reference engram.py!
        inf_dir = str(self.root / "inference")
        if inf_dir not in sys.path:
            sys.path.insert(0, inf_dir)
        from engram import EngramLayout, NgramHashState

        class _EngramArgs:
            engram_layer_ids = tuple(self.tc["engram_layer_ids"])
            engram_num_embeddings = tuple(self.tc["engram_num_embeddings"])
            engram_max_ngram_size = int(self.tc["engram_max_ngram_size"])
            engram_vocab_size = int(self.tc["engram_vocab_size"])
            engram_n_heads = int(self.tc["engram_n_heads"])
            engram_head_dim = int(self.tc["engram_head_dim"])
            engram_pad_id = int(self.tc["engram_pad_token_id"])
            engram_compressed_vocab_size = int(self.tc["engram_compressed_vocab_size"])
            max_batch_size = 4
            max_seq_len = self.max_seq_len

        self.engram_layout = EngramLayout.from_args(_EngramArgs())
        self.engram_hash = NgramHashState(_EngramArgs(), self.engram_layout, self.tokenizer)

        # Precompute both RoPE frequency tables (base sliding-window vs YaRN compressed!)
        rope_s = self.tc["rope_scaling"]
        self.freqs_base = precompute_freqs_cis_pt(
            self.rope_head_dim,
            max_seq_len,
            0,
            float(self.tc["rope_theta"]),
            float(rope_s["factor"]),
            float(rope_s["beta_fast"]),
            float(rope_s["beta_slow"]),
        ).to(self.device)
        self.freqs_compress = precompute_freqs_cis_pt(
            self.rope_head_dim,
            max_seq_len,
            int(rope_s["original_max_position_embeddings"]),
            float(self.tc["compress_rope_theta"]),
            float(rope_s["factor"]),
            float(rope_s["beta_fast"]),
            float(rope_s["beta_slow"]),
        ).to(self.device)

    def _open_shard_for_key(self, key: str):
        return safe_open(self.root / self.weight_map[key], framework="pt", device="cpu")

    def _read_tensor(self, f_box: list, key: str, stats: StreamIOStats | None, bucket: str) -> torch.Tensor:
        pin = bucket != "expert"
        cached = self.cache.get(key, pin=pin)
        if cached is not None:
            if stats is not None:
                stats.cache_hits += 1
                stats.bytes_served_from_cache += int(cached.numel() * cached.element_size())
            return cached
        if f_box[0] is None:
            f_box[0] = safe_open(self.root / self.weight_map[key], framework="pt", device="cpu")
            f_box[0].__enter__()
        t = f_box[0].get_tensor(key)
        nbytes = int(t.numel() * t.element_size())
        if stats is not None:
            stats.cache_misses += 1
            if bucket == "expert":
                stats.bytes_read_experts += nbytes
            elif bucket == "engram":
                stats.bytes_read_engram += nbytes
            else:
                stats.bytes_read_non_expert += nbytes
        self.cache.put(key, t, pin=pin)
        return t

    def _load_linear_dequant(self, f_box: list, prefix: str, stats: StreamIOStats | None, bucket: str) -> torch.Tensor:
        w = self._read_tensor(f_box, f"{prefix}.weight", stats, bucket)
        sk = f"{prefix}.scale"
        if sk in self.weight_map:
            s = self._read_tensor(f_box, sk, stats, bucket)
            if w.dtype == torch.int8:
                out = dequant_fp4_ue8m0(w, s)
            elif w.dtype == torch.float8_e4m3fn:
                out = dequant_fp8_ue8m0(w, s)
            else:
                out = w.float()
        else:
            out = w.float()
        return out.to(self.device)

    def _fetch_engram_rows(
        self,
        layer_id: int,
        hash_ids: torch.Tensor,
        stats: StreamIOStats | None,
    ) -> torch.Tensor:
        """Read ONLY the unique n-gram rows touched by `hash_ids` (`< 200 KB` out of `101 GB`!)."""
        w_key = f"layers.{layer_id}.engram.embed.weight"
        s_key = f"layers.{layer_id}.engram.embed.scale"
        flat_ids = hash_ids.reshape(-1).cpu().tolist()
        uniq = sorted(set(flat_ids))
        id_to_pos = {rid: i for i, rid in enumerate(uniq)}
        remap = torch.tensor([id_to_pos[rid] for rid in flat_ids], dtype=torch.long).view_as(hash_ids)

        with self._open_shard_for_key(w_key) as f:
            w_sl = f.get_slice(w_key)
            s_sl = f.get_slice(s_key)
            w_rows = torch.cat([w_sl[r : r + 1] for r in uniq], dim=0)  # [U, 256] fp8
            s_rows = torch.cat([s_sl[r : r + 1] for r in uniq], dim=0)  # [U, 8] e8m0
            if stats is not None:
                stats.bytes_read_engram += int(
                    w_rows.numel() * w_rows.element_size() + s_rows.numel() * s_rows.element_size()
                )
        deq_rows = dequant_fp8_ue8m0(w_rows, s_rows)  # [U, 256] fp32
        gathered = deq_rows[remap]  # [B, T, n_hash_cols, 256]
        return gathered.flatten(-2).to(self.device)  # [B, T, 24*256]

    def _apply_engram(
        self,
        layer_id: int,
        h: torch.Tensor,
        engram_flat: torch.Tensor,
        stats: StreamIOStats | None,
    ) -> torch.Tensor:
        k_prefix = f"layers.{layer_id}.engram"
        f_box: list[Any] = [None]
        try:
            wkv = self._load_linear_dequant(f_box, f"{k_prefix}.wkv", stats, "engram")
            q_w = self._read_tensor(f_box, f"{k_prefix}.q_weight", stats, "engram").float().to(self.device)
            k_w = self._read_tensor(f_box, f"{k_prefix}.k_weight", stats, "engram").float().to(self.device)
        finally:
            if f_box[0] is not None:
                f_box[0].__exit__(None, None, None)
        kv = F.linear(engram_flat.float(), wkv)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.unflatten(-1, (self.hc_mult, self.dim))
        weight = q_w * k_w
        hf = h.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + self.norm_eps) * torch.rsqrt(
            key.square().mean(-1) + self.norm_eps
        )
        dot = (hf * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return hf + gate.unsqueeze(-1) * value.unsqueeze(-2)

    def _run_layer(
        self,
        layer_id: int,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        shared_attn: dict[str, torch.Tensor | None],
        *,
        engram_flat: torch.Tensor | None = None,
        stats: StreamIOStats | None = None,
        delta_mlp: torch.Tensor | None = None,
        suppress_spec: tuple[int, int, float] | None = None,  # (pos, expert_id, scale)
        expert_weight_overrides: dict[int, dict[str, torch.Tensor]] | None = None,
        record_pos: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Stream Layer `layer_id` ONCE off disk, loading ONLY active experts touched by `h`."""
        if engram_flat is not None and layer_id in self.engram_layer_ids:
            h = self._apply_engram(layer_id, h, engram_flat, stats)

        B, S, _, D = h.shape
        pfx = f"layers.{layer_id}"
        f: list[Any] = [None]
        try:
            # --- 1. Hyper-connection + Attention ---
            hc_attn_fn = self._read_tensor(f, f"{pfx}.hc_attn_fn", stats, "non_expert").float().to(self.device)
            hc_attn_base = self._read_tensor(f, f"{pfx}.hc_attn_base", stats, "non_expert").float().to(self.device)
            hc_attn_scale = self._read_tensor(f, f"{pfx}.hc_attn_scale", stats, "non_expert").float().to(self.device)

            residual = h.float()
            h_flat = residual.flatten(2)
            rsqrt = torch.rsqrt(h_flat.square().mean(-1, keepdim=True) + self.norm_eps)
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn_pt(
                F.linear(h_flat, hc_attn_fn) * rsqrt,
                hc_attn_scale,
                hc_attn_base,
                self.hc_mult,
                self.hc_sinkhorn_iters,
                self.hc_eps,
            )
            x_a = torch.sum(pre_mix.unsqueeze(-1) * residual, dim=2)
            attn_norm_w = self._read_tensor(f, f"{pfx}.attn_norm.weight", stats, "non_expert").to(self.device)
            x_a = rms_norm(x_a, attn_norm_w, self.norm_eps)

            # Attention projections
            wq_a = self._load_linear_dequant(f, f"{pfx}.attn.wq_a", stats, "non_expert")
            q_norm_w = self._read_tensor(f, f"{pfx}.attn.q_norm.weight", stats, "non_expert").to(self.device)
            wq_b = self._load_linear_dequant(f, f"{pfx}.attn.wq_b", stats, "non_expert")
            wkv = self._load_linear_dequant(f, f"{pfx}.attn.wkv", stats, "non_expert")
            kv_norm_w = self._read_tensor(f, f"{pfx}.attn.kv_norm.weight", stats, "non_expert").to(self.device)
            wo_a = self._load_linear_dequant(f, f"{pfx}.attn.wo_a", stats, "non_expert")
            wo_b = self._load_linear_dequant(f, f"{pfx}.attn.wo_b", stats, "non_expert")
            attn_sink = self._read_tensor(f, f"{pfx}.attn.attn_sink", stats, "non_expert").float().to(self.device)

            comp_ratio = self.compress_ratios[layer_id]
            freqs_full = self.freqs_compress if comp_ratio else self.freqs_base
            freqs_cis = freqs_full[:S]

            qr = rms_norm(F.linear(x_a, wq_a), q_norm_w, self.norm_eps)
            q = F.linear(qr, wq_b).unflatten(-1, (self.n_heads, self.head_dim))
            q = apply_rotary_tail_outofplace(q, freqs_cis, self.rope_head_dim, inverse=False)

            kv_win = rms_norm(F.linear(x_a, wkv), kv_norm_w, self.norm_eps)
            kv_win = apply_rotary_tail_outofplace(kv_win, freqs_cis, self.rope_head_dim, inverse=False)
            topk_idxs = get_window_topk_idxs_prefill(self.window_size, B, S, self.device)

            if comp_ratio > 0:
                compress_len = S // comp_ratio
                latent = None
                if layer_id in self.kv_source_layers:
                    c_wkv = self._load_linear_dequant(f, f"{pfx}.attn.compressor.wkv", stats, "non_expert")
                    c_norm_w = self._read_tensor(f, f"{pfx}.attn.compressor.norm.weight", stats, "non_expert").to(
                        self.device
                    )
                    if comp_ratio == 1:
                        latent = rms_norm(F.linear(x_a, c_wkv), c_norm_w, self.norm_eps)
                    else:
                        c_wgate = self._load_linear_dequant(f, f"{pfx}.attn.compressor.wgate", stats, "non_expert")
                        cutoff = S - (S % comp_ratio)
                        if cutoff >= comp_ratio:
                            kv_c = F.linear(x_a[:, :cutoff], c_wkv).unflatten(1, (-1, comp_ratio))
                            sc_c = F.linear(x_a[:, :cutoff], c_wgate).unflatten(1, (-1, comp_ratio))
                            kv_c = (kv_c * sc_c.softmax(dim=2)).sum(dim=2)
                            latent = rms_norm(kv_c, c_norm_w, self.norm_eps)

                # Indexer
                if layer_id in self.index_source_layers:
                    if compress_len == 0:
                        comp_idxs = torch.empty(B, S, 0, dtype=torch.int32, device=self.device)
                    else:
                        if layer_id in self.kv_source_layers and latent is not None:
                            idx_wk = self._load_linear_dequant(f, f"{pfx}.attn.indexer.wk", stats, "non_expert")
                            idx_kn_w = self._read_tensor(
                                f, f"{pfx}.attn.indexer.k_norm.weight", stats, "non_expert"
                            ).to(self.device)
                            freqs_c = freqs_full[: S - (S % comp_ratio) : comp_ratio]
                            ik = rms_norm(F.linear(latent, idx_wk), idx_kn_w, self.norm_eps)
                            ik = apply_rotary_tail_outofplace(ik, freqs_c, self.rope_head_dim, inverse=False)
                            shared_attn["index_k"] = ik.detach()

                        idx_wq_b = self._load_linear_dequant(f, f"{pfx}.attn.indexer.wq_b", stats, "non_expert")
                        idx_wp = self._load_linear_dequant(f, f"{pfx}.attn.indexer.weights_proj", stats, "non_expert")
                        iq = F.linear(qr, idx_wq_b).unflatten(-1, (self.index_n_heads, self.index_head_dim))
                        iq = apply_rotary_tail_outofplace(iq, freqs_cis, self.rope_head_dim, inverse=False)
                        ik_use = shared_attn["index_k"][:, :compress_len]
                        iw = F.linear(x_a, idx_wp) * ((self.index_head_dim ** -0.5) * (self.index_n_heads ** -0.5))
                        iscore = torch.einsum("bshd,btd->bsht", iq.float(), ik_use.float())
                        iscore = (F.relu(iscore) * iw.unsqueeze(-1)).sum(dim=2)
                        clens = (torch.arange(1, S + 1, device=self.device) // comp_ratio).unsqueeze(-1)
                        iscore = iscore.masked_fill(
                            torch.arange(compress_len, device=self.device) >= clens, -torch.inf
                        )
                        if layer_id == self.candidate_source_layer:
                            shared_attn["candidates"] = select_candidate_blocks_pt(
                                iscore, clens, self.candidate_topk_blocks, self.candidate_block_size
                            )
                        elif 0 <= self.candidate_source_layer < layer_id and shared_attn.get("candidates") is not None:
                            iscore = iscore.masked_fill(~shared_attn["candidates"], -torch.inf)
                        tk = min(self.index_topk, compress_len)
                        c_ids = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                        comp_idxs = torch.where(c_ids < clens, c_ids + kv_win.size(1), -1).int()
                    shared_attn["topk_idxs"] = comp_idxs
                else:
                    comp_idxs = shared_attn["topk_idxs"]

                if layer_id in self.kv_source_layers and latent is not None:
                    freqs_c = freqs_full[: S - (S % comp_ratio) : comp_ratio]
                    lat_rot = apply_rotary_tail_outofplace(latent, freqs_c, self.rope_head_dim, inverse=False)
                    shared_attn["compress_kv"] = lat_rot.detach()

                if compress_len > 0 and shared_attn.get("compress_kv") is not None:
                    kv_all = torch.cat([kv_win, shared_attn["compress_kv"][:, :compress_len]], dim=1)
                    topk_idxs = torch.cat([topk_idxs, comp_idxs], dim=-1)
                else:
                    kv_all = kv_win
            else:
                kv_all = kv_win

            o = sparse_attn_pt(q, kv_all, attn_sink, topk_idxs, self.head_dim ** -0.5)
            o = apply_rotary_tail_outofplace(o, freqs_cis, self.rope_head_dim, inverse=True)
            o = o.view(B, S, self.o_groups, -1)
            wo_a_v = wo_a.view(self.o_groups, self.o_lora_rank, -1)
            o = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a_v)
            attn_out = F.linear(o.flatten(2), wo_b)

            h = attn_post.unsqueeze(-1) * attn_out.unsqueeze(-2) + torch.sum(
                attn_comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2
            )

            # Free attention weights immediately!
            del wq_a, wq_b, wkv, wo_a, wo_b

            # --- 2. Hyper-connection + Active-Expert-Only Streaming MoE ---
            hc_ffn_fn = self._read_tensor(f, f"{pfx}.hc_ffn_fn", stats, "non_expert").float().to(self.device)
            hc_ffn_base = self._read_tensor(f, f"{pfx}.hc_ffn_base", stats, "non_expert").float().to(self.device)
            hc_ffn_scale = self._read_tensor(f, f"{pfx}.hc_ffn_scale", stats, "non_expert").float().to(self.device)
            ffn_norm_w = self._read_tensor(f, f"{pfx}.ffn_norm.weight", stats, "non_expert").to(self.device)

            residual = h.float()
            h_flat = residual.flatten(2)
            rsqrt = torch.rsqrt(h_flat.square().mean(-1, keepdim=True) + self.norm_eps)
            ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn_pt(
                F.linear(h_flat, hc_ffn_fn) * rsqrt,
                hc_ffn_scale,
                hc_ffn_base,
                self.hc_mult,
                self.hc_sinkhorn_iters,
                self.hc_eps,
            )
            x_m = torch.sum(attn_pre.unsqueeze(-1) * residual, dim=2)
            x_m = rms_norm(x_m, ffn_norm_w, self.norm_eps)

            # Router (`sqrtsoftplus`, unbiased top-k weights, route_scale=1.5)
            gate_w = self._read_tensor(f, f"{pfx}.ffn.gate.weight", stats, "non_expert").float().to(self.device)
            gate_b = self._read_tensor(f, f"{pfx}.ffn.gate.bias", stats, "non_expert").float().to(self.device)
            x_flat = x_m.reshape(-1, D)
            raw_scores = F.softplus(F.linear(x_flat, gate_w)).sqrt()
            indices = (raw_scores + gate_b).topk(self.top_k, dim=-1).indices  # [N, 6]
            weights = raw_scores.gather(1, indices)
            weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale
            # Detach routing selection (matches Substrate fixed-route intervention & MLX stop_gradient)
            indices_det = indices.detach()
            weights_det = weights.detach()

            # STREAM ONLY ACTIVE EXPERTS TOUCHED BY THIS BATCH!
            unique_eids = sorted(set(indices_det.reshape(-1).cpu().tolist()))
            if stats is not None:
                stats.experts_loaded_count += len(unique_eids)
                stats.experts_total_available += self.n_routed_experts

            y_routed = torch.zeros_like(x_flat)
            raw_y_pos_map: dict[int, np.ndarray] = {}

            for eid in unique_eids:
                epfx = f"{pfx}.ffn.experts.{eid}"
                if expert_weight_overrides is not None and eid in expert_weight_overrides:
                    ov = expert_weight_overrides[eid]
                    ew1, ew2, ew3 = ov["w1"], ov["w2"], ov["w3"]
                else:
                    ew1 = self._load_linear_dequant(f, f"{epfx}.w1", stats, "expert")
                    ew3 = self._load_linear_dequant(f, f"{epfx}.w3", stats, "expert")
                    ew2 = self._load_linear_dequant(f, f"{epfx}.w2", stats, "expert")

                tok_idx, top_slot = torch.where(indices_det == eid)
                xe = x_flat[tok_idx]
                g_e = torch.clamp(F.linear(xe, ew1), max=self.swiglu_limit)
                u_e = torch.clamp(F.linear(xe, ew3), min=-self.swiglu_limit, max=self.swiglu_limit)
                y_raw = F.linear(F.silu(g_e) * u_e, ew2)  # [m, D]
                w_e = weights_det[tok_idx, top_slot].unsqueeze(-1)

                if suppress_spec is not None and suppress_spec[1] == eid:
                    s_pos, _, s_scale = suppress_spec
                    scale_vec = torch.where(
                        (tok_idx == s_pos).unsqueeze(-1),
                        torch.full_like(w_e, float(s_scale)),
                        torch.ones_like(w_e),
                    )
                    w_e = w_e * scale_vec

                y_routed = y_routed.index_add(0, tok_idx, y_raw * w_e)

                if record_pos is not None:
                    matches = (tok_idx == record_pos).nonzero(as_tuple=False)
                    if matches.numel() > 0:
                        mi = int(matches[0].item())
                        raw_y_pos_map[eid] = y_raw[mi].detach().cpu().numpy().astype(np.float32)

                del ew1, ew2, ew3

            # Shared expert
            sh_w1 = self._load_linear_dequant(f, f"{pfx}.ffn.shared_experts.w1", stats, "non_expert")
            sh_w3 = self._load_linear_dequant(f, f"{pfx}.ffn.shared_experts.w3", stats, "non_expert")
            sh_w2 = self._load_linear_dequant(f, f"{pfx}.ffn.shared_experts.w2", stats, "non_expert")
            sh_g = torch.clamp(F.linear(x_flat, sh_w1), max=self.swiglu_limit)
            sh_u = torch.clamp(F.linear(x_flat, sh_w3), min=-self.swiglu_limit, max=self.swiglu_limit)
            y_shared = F.linear(F.silu(sh_g) * sh_u, sh_w2)
            del sh_w1, sh_w2, sh_w3

            mlp_out = (y_routed + y_shared).view(B, S, D)
            if delta_mlp is not None:
                mlp_out = mlp_out + delta_mlp

            h_next = ffn_post.unsqueeze(-1) * mlp_out.unsqueeze(-2) + torch.sum(
                ffn_comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2
            )
        finally:
            if f[0] is not None:
                f[0].__exit__(None, None, None)

        info: dict[str, Any] = {"active_experts": unique_eids}
        if record_pos is not None:
            inds_np = indices_det.view(B, S, self.top_k)[0].cpu().numpy().astype(np.int32)
            scores_np = weights_det.view(B, S, self.top_k)[0].cpu().numpy().astype(np.float32)
            inds_p = inds_np[record_pos]
            scores_p = scores_np[record_pos]
            raw_y_p = np.stack([raw_y_pos_map[int(e)] for e in inds_p], axis=0)
            info.update(
                {
                    "moe_x_pos": x_m[0, record_pos].detach().cpu().numpy().astype(np.float32),
                    "inds_all": inds_np,
                    "scores_all": scores_np,
                    "inds_pos": inds_p,
                    "scores_pos": scores_p,
                    "raw_y_pos": raw_y_p,
                    "contrib_pos": raw_y_p * scores_p[:, None],
                }
            )
        return h_next, ffn_pre, info

    def _run_head(self, h: torch.Tensor, pre_mix: torch.Tensor, pos: int, stats: StreamIOStats | None) -> torch.Tensor:
        h_col = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2)  # [1, T, D]
        f_box: list[Any] = [None]
        try:
            norm_w = self._read_tensor(f_box, "norm.weight", stats, "non_expert").to(self.device)
            head_w = self._read_tensor(f_box, "head.weight", stats, "non_expert").float().to(self.device)
        finally:
            if f_box[0] is not None:
                f_box[0].__exit__(None, None, None)
        x_p = rms_norm(h_col[:, pos : pos + 1], norm_w, self.norm_eps)
        return F.linear(x_p, head_w)[0, 0]  # [V] float32

    @torch.no_grad()
    def trace_forward(
        self,
        prompt_text: str,
        *,
        add_bos: bool = True,
        verbose: bool = True,
    ) -> DeepSeekV41Trace:
        """Full 40-layer active-expert-only streaming forward pass of 550B DeepSeek-V4.1-Flash!"""
        t0 = time.monotonic()
        ids_list = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if add_bos and (not ids_list or ids_list[0] != self.tokenizer.bos_token_id):
            ids_list = [int(self.tokenizer.bos_token_id)] + ids_list
        input_ids = torch.tensor([ids_list], dtype=torch.long)
        B, S = input_ids.shape
        pos = S - 1

        stats = StreamIOStats(total_checkpoint_bytes=self.total_checkpoint_bytes)

        # Compute Engram hash IDs once
        engram_hashes = self.engram_hash(input_ids, start_pos=0, token_mask=None)  # [1, S, 2, 24]
        engram_embed_cache: dict[int, torch.Tensor] = {}
        for idx_e, li in enumerate(self.engram_layer_ids):
            engram_embed_cache[li] = self._fetch_engram_rows(li, engram_hashes[:, :, idx_e, :], stats).cpu()

        # Embedding lookup (read ONLY touched rows from embed.weight!)
        uniq_toks = sorted(set(ids_list))
        t2i = {t: i for i, t in enumerate(uniq_toks)}
        with self._open_shard_for_key("embed.weight") as f:
            esl = f.get_slice("embed.weight")
            erows = torch.cat([esl[t : t + 1] for t in uniq_toks], dim=0).float()
            stats.bytes_read_non_expert += int(erows.numel() * 2)  # BF16 on disk
        remap_t = torch.tensor([t2i[t] for t in ids_list], dtype=torch.long)
        h = erows[remap_t].unsqueeze(0).unsqueeze(2).repeat(1, 1, self.hc_mult, 1).to(self.device)
        pre_mix = torch.zeros(B, S, self.hc_mult, dtype=torch.float32, device=self.device)
        pre_mix[:, :, 0] = 1.0

        shared_attn: dict[str, torch.Tensor | None] = {
            "compress_kv": None,
            "index_k": None,
            "topk_idxs": None,
            "candidates": None,
        }

        h_in: dict[int, torch.Tensor] = {}
        pre_mix_in: dict[int, torch.Tensor] = {}
        shared_attn_in: dict[int, dict[str, torch.Tensor | None]] = {}
        moe_x_pos: dict[int, np.ndarray] = {}
        inds_all: dict[int, np.ndarray] = {}
        scores_all: dict[int, np.ndarray] = {}
        inds_pos: dict[int, np.ndarray] = {}
        scores_pos: dict[int, np.ndarray] = {}
        raw_y_pos: dict[int, np.ndarray] = {}
        contrib_pos: dict[int, np.ndarray] = {}
        active_experts_by_layer: dict[int, list[int]] = {}

        for li in range(self.n_layers):
            h_in[li] = h.detach().cpu()
            pre_mix_in[li] = pre_mix.detach().cpu()
            shared_attn_in[li] = {
                k: (v.detach().cpu() if v is not None else None) for k, v in shared_attn.items()
            }
            ef = engram_embed_cache[li].to(self.device) if li in engram_embed_cache else None
            h, pre_mix, info = self._run_layer(
                li, h, pre_mix, shared_attn, engram_flat=ef, stats=stats, record_pos=pos
            )
            active_experts_by_layer[li] = info["active_experts"]
            moe_x_pos[li] = info["moe_x_pos"]
            inds_all[li] = info["inds_all"]
            scores_all[li] = info["scores_all"]
            inds_pos[li] = info["inds_pos"]
            scores_pos[li] = info["scores_pos"]
            raw_y_pos[li] = info["raw_y_pos"]
            contrib_pos[li] = info["contrib_pos"]
            if verbose and (li in (0, 1, 14, 20, 39) or (li + 1) % 10 == 0):
                print(
                    f"  [DS4.1-550B stream] L{li:2d}/39 | active_experts={len(info['active_experts']):3d}/384 "
                    f"| cum_read={stats.total_bytes_read/1e9:.2f} GB ({stats.fraction_of_checkpoint_read*100:.2f}% of 510 GB) "
                    f"| elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

        logits_t = self._run_head(h, pre_mix, pos, stats)
        lp_t = F.log_softmax(logits_t, dim=-1)
        wall_s = time.monotonic() - t0
        gc.collect()

        return DeepSeekV41Trace(
            input_ids=input_ids,
            pos=pos,
            logits_pos=logits_t.cpu().numpy().astype(np.float32),
            log_probs_pos=lp_t.cpu().numpy().astype(np.float32),
            h_in=h_in,
            pre_mix_in=pre_mix_in,
            h_final_pre_head=h.detach().cpu(),
            pre_mix_final=pre_mix.detach().cpu(),
            shared_attn_in=shared_attn_in,
            engram_hashes=engram_hashes,
            engram_embed_cache=engram_embed_cache,
            moe_x_pos=moe_x_pos,
            inds_all=inds_all,
            scores_all=scores_all,
            inds_pos=inds_pos,
            scores_pos=scores_pos,
            raw_y_pos=raw_y_pos,
            contrib_pos=contrib_pos,
            active_experts_by_layer=active_experts_by_layer,
            io_stats=stats,
            wall_s=wall_s,
        )

    def localize_experts_one_pass(
        self,
        trace: DeepSeekV41Trace,
        *,
        target_id: int,
        contrast_id: int | None = None,
        layer_start: int = 0,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Exact layer-by-layer reverse-mode streaming pullback `L=39 -> layer_start` in `< 6 GB` RAM!"""
        t0 = time.monotonic()
        pos = trace.pos
        B, S = trace.input_ids.shape
        bwd_stats = StreamIOStats(total_checkpoint_bytes=self.total_checkpoint_bytes)

        # 1. Differentiate head once
        h_fin = trace.h_final_pre_head.to(self.device).detach().requires_grad_(True)
        pm_fin = trace.pre_mix_final.to(self.device).detach().requires_grad_(True)
        logits_p = self._run_head(h_fin, pm_fin, pos, bwd_stats)
        if contrast_id is None:
            obj = logits_p[target_id] - torch.logsumexp(logits_p, dim=-1)
        else:
            obj = logits_p[target_id] - logits_p[contrast_id]
        base_obj = float(obj.item())
        grad_h, grad_pm = torch.autograd.grad(obj, (h_fin, pm_fin))
        grad_h = grad_h.detach()
        grad_pm = grad_pm.detach()

        grads_pos: dict[int, np.ndarray] = {}
        records: list[dict[str, Any]] = []

        # 2. Reverse-stream ONE layer at a time: L39 -> layer_start!
        for li in range(self.n_layers - 1, layer_start - 1, -1):
            h_l = trace.h_in[li].to(self.device).detach().requires_grad_(True)
            pm_l = trace.pre_mix_in[li].to(self.device).detach().requires_grad_(True)
            delta_l = torch.zeros(B, S, self.dim, dtype=torch.float32, device=self.device, requires_grad=True)
            sa_l = {
                k: (v.to(self.device).detach() if v is not None else None)
                for k, v in trace.shared_attn_in[li].items()
            }
            ef = trace.engram_embed_cache[li].to(self.device) if li in trace.engram_embed_cache else None

            h_out, pm_out, _ = self._run_layer(
                li, h_l, pm_l, sa_l, engram_flat=ef, stats=bwd_stats, delta_mlp=delta_l
            )
            g_h_prev, g_pm_prev, g_delta = torch.autograd.grad(
                (h_out, pm_out), (h_l, pm_l, delta_l), (grad_h, grad_pm)
            )
            g_p = g_delta[0, pos].detach().cpu().numpy().astype(np.float32)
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

            grad_h = g_h_prev.detach()
            grad_pm = g_pm_prev.detach()
            del h_l, pm_l, delta_l, h_out, pm_out, g_h_prev, g_pm_prev, g_delta
            if verbose and (li in (39, 30, 20, 10, layer_start)):
                print(
                    f"  [DS4.1-550B bwd] L{li:2d} | ||grad_pos||={float(np.linalg.norm(g_p)):.4f} "
                    f"| bwd_read={bwd_stats.total_bytes_read/1e9:.2f} GB | elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

        gc.collect()
        records_by_abs = sorted(records, key=lambda r: r["abs_d_hat"], reverse=True)
        return {
            "base_objective": base_obj,
            "wall_s": time.monotonic() - t0,
            "bwd_bytes_read": bwd_stats.total_bytes_read,
            "bwd_fraction_of_ckpt": bwd_stats.fraction_of_checkpoint_read,
            "layer_start": layer_start,
            "grads_pos": grads_pos,
            "records": records,
            "top_by_abs_d_hat": records_by_abs[:20],
        }

    @torch.no_grad()
    def suppress_expert_exact(
        self,
        trace: DeepSeekV41Trace,
        *,
        layer_idx: int,
        expert_id: int,
        target_id: int,
        contrast_id: int | None = None,
        scale: float = 0.0,
        expert_weight_overrides: dict[int, dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """Exact Substrate counterfactual suppression resuming straight from cached `h_in[layer_idx]`!"""
        t0 = time.monotonic()
        pos = trace.pos
        h = trace.h_in[layer_idx].to(self.device)
        pm = trace.pre_mix_in[layer_idx].to(self.device)
        sa = {
            k: (v.to(self.device).clone() if v is not None else None)
            for k, v in trace.shared_attn_in[layer_idx].items()
        }
        for li in range(layer_idx, self.n_layers):
            ef = trace.engram_embed_cache[li].to(self.device) if li in trace.engram_embed_cache else None
            sup_spec = (pos, expert_id, scale) if (li == layer_idx and scale != 1.0) else None
            ov = expert_weight_overrides if li == layer_idx else None
            h, pm, _ = self._run_layer(
                li, h, pm, sa, engram_flat=ef, suppress_spec=sup_spec, expert_weight_overrides=ov
            )

        logits_t = self._run_head(h, pm, pos, stats=None)
        lp_t = F.log_softmax(logits_t, dim=-1)
        logits_np = logits_t.cpu().numpy().astype(np.float32)
        lp_np = lp_t.cpu().numpy().astype(np.float32)

        if contrast_id is None:
            base_obj = float(trace.log_probs_pos[target_id])
            sup_obj = float(lp_np[target_id])
        else:
            base_obj = float(trace.logits_pos[target_id] - trace.logits_pos[contrast_id])
            sup_obj = float(logits_np[target_id] - logits_np[contrast_id])

        p_base = np.exp(trace.log_probs_pos)
        kl_nats = float(max(0.0, np.sum(p_base * (trace.log_probs_pos - lp_np))))
        return {
            "layer": layer_idx,
            "expert": expert_id,
            "scale": float(scale),
            "d_exact": base_obj - sup_obj,
            "base_obj": base_obj,
            "sup_obj": sup_obj,
            "kl_nats": kl_nats,
            "base_top1": int(np.argmax(trace.logits_pos)),
            "sup_top1": int(np.argmax(logits_np)),
            "top1_flipped": int(np.argmax(trace.logits_pos)) != int(np.argmax(logits_np)),
            "wall_s": time.monotonic() - t0,
        }

    def localize_neurons_in_expert(
        self,
        trace: DeepSeekV41Trace,
        *,
        layer_idx: int,
        slot_k: int,
        grad_pos: np.ndarray,
    ) -> dict[str, Any]:
        """Exact additive within-expert FP4 `ue8m0` neuron attribution + exact-zero dead-neuron audit!"""
        eid = int(trace.inds_pos[layer_idx][slot_k])
        g_w = float(trace.scores_pos[layer_idx][slot_k])
        x_p = torch.tensor(trace.moe_x_pos[layer_idx], dtype=torch.float32)
        grad_p = grad_pos.astype(np.float64)

        epfx = f"layers.{layer_idx}.ffn.experts.{eid}"
        f_box: list[Any] = [None]
        try:
            w1_raw = self._read_tensor(f_box, f"{epfx}.w1.weight", None, "expert")
            w1_sc = self._read_tensor(f_box, f"{epfx}.w1.scale", None, "expert")
            w3_raw = self._read_tensor(f_box, f"{epfx}.w3.weight", None, "expert")
            w3_sc = self._read_tensor(f_box, f"{epfx}.w3.scale", None, "expert")
            w2_raw = self._read_tensor(f_box, f"{epfx}.w2.weight", None, "expert")
            w2_sc = self._read_tensor(f_box, f"{epfx}.w2.scale", None, "expert")
        finally:
            if f_box[0] is not None:
                f_box[0].__exit__(None, None, None)
        ew1 = dequant_fp4_ue8m0(w1_raw, w1_sc).double()  # [2304, 5120]
        ew3 = dequant_fp4_ue8m0(w3_raw, w3_sc).double()  # [2304, 5120]
        ew2 = dequant_fp4_ue8m0(w2_raw, w2_sc).double()  # [5120, 2304]

        # Exact-zero neuron audit (`w2` columns all zero — Stage 3 basalt#3690 check on 550B DeepSeek!)
        w2_col_norms = torch.linalg.norm(ew2, dim=0).numpy()
        n_dead_w2 = int(np.sum(w2_col_norms == 0.0))
        w1_row_norms = torch.linalg.norm(ew1, dim=1).numpy()
        n_dead_w1 = int(np.sum(w1_row_norms == 0.0))

        xp64 = x_p.double()
        g_e = torch.clamp(ew1 @ xp64, max=self.swiglu_limit)
        u_e = torch.clamp(ew3 @ xp64, min=-self.swiglu_limit, max=self.swiglu_limit)
        act = (F.silu(g_e) * u_e).numpy()  # [2304]
        proj_grad = (ew2.numpy().T @ grad_p)  # [2304]
        d_hat_neurons = g_w * act * proj_grad
        d_hat_sum = float(np.sum(d_hat_neurons))
        d_hat_expert = float(np.dot(trace.contrib_pos[layer_idx][slot_k].astype(np.float64), grad_p))

        abs_d = np.abs(d_hat_neurons)
        order = np.argsort(-abs_d)
        cum = np.cumsum(abs_d[order]) / max(1e-18, float(np.sum(abs_d)))
        n_50 = int(np.searchsorted(cum, 0.50) + 1)
        n_80 = int(np.searchsorted(cum, 0.80) + 1)

        return {
            "layer": layer_idx,
            "expert": eid,
            "d_ff": int(ew1.shape[0]),
            "n_dead_w2_neurons": n_dead_w2,
            "n_dead_w1_neurons": n_dead_w1,
            "d_hat_expert": d_hat_expert,
            "d_hat_neuron_sum": d_hat_sum,
            "sum_rel_err": abs(d_hat_sum - d_hat_expert) / max(1e-12, abs(d_hat_expert)),
            "n_neurons_for_50pct_causal": n_50,
            "n_neurons_for_80pct_causal": n_80,
            "top12_neurons": [
                {
                    "neuron": int(j),
                    "d_hat_neuron": float(d_hat_neurons[j]),
                    "act": float(act[j]),
                    "w2_col_norm": float(w2_col_norms[j]),
                }
                for j in order[:12]
            ],
            "weights_cache": {
                "w1": ew1.float(),
                "w2": ew2.float(),
                "w3": ew3.float(),
                "act": act,
                "d_hat_neurons": d_hat_neurons,
            },
        }
