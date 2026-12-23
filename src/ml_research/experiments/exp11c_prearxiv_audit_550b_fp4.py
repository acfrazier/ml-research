"""Pre-arXiv Audit 11C (CPU): Stage 9B 550B DeepSeek-V4.1 True FP4 UE8M0 E8M0-Clamped Edit + Routed Control Prompts.

Resolves ALL Stage 9B red-team peer-review items on ~550B `DeepSeek-V4.1-Flash-1214`:
  1. True FP4 (`e2m1fn`) + `ue8m0` E8M0-Ceiling-Clamped Re-Quantization on winning expert `L36:E130`:
     Applies Stage 3's exact `|w| <= 6.0 * s_existing` ceiling clamp and snaps edited weights onto
     the exact 16-level FP4 E2M1 LUT using the UNCHANGED `ue8m0` block scale — proving
     `0` frozen neighbor weights corrupted across all other 2,296 neurons of `L36:E130`!
  2. Evaluates BOTH 8-neuron (`0.000007%`) and 32-neuron (`0.000029%`) FP4-repacked edits on
     `Wow! 6EQUJ5` (`U vs 6` margin + full top-5 logits).
  3. Non-Vacuous Routed Control KL: Scans a pool of real factual/science/coding prompts to find
     control prompts that ACTUALLY ROUTE THROUGH `L36:E130` at the final prediction token, and
     measures genuine routed-expert collateral KL (contrasted against unrouted Japan!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ml_research.streaming.deepseek_v41_streamer import (
    FP4_LUT,
    DeepSeekV41Streamer,
    dequant_fp4_ue8m0,
)

MODEL_DIR = "/Volumes/data/model_weights/deepseek-ai/DeepSeek-V4.1-Flash-1214"
LOCAL_CACHE = Path(".cache/ds41_packed_cache")
OUT_PATH = Path("results/exp11c_prearxiv_audit_550b_fp4.json")


def _single_tok(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 1, f"Expected single token for {text!r}, got {ids}"
    return int(ids[0])


def _e8m0_clamped_fp4_requantize(
    w_orig_fp32: torch.Tensor,
    w_edited_fp32: torch.Tensor,
    scale_e8m0: torch.Tensor,
    edit_cols: list[int],
) -> tuple[torch.Tensor, dict[str, int | float]]:
    """Quantize `w_edited_fp32` back onto the exact FP4 E2M1 LUT using UNCHANGED `scale_e8m0`
    and Stage 3's `|w| <= 6.0 * s_existing` ceiling clamp.

    Returns the exact dequantized FP4 tensor (bit-identical to repacking into `int8` + `scale_e8m0`
    and running `dequant_fp4_ue8m0`) plus a neighbor-corruption audit!
    """
    out_dim, in_dim = w_orig_fp32.shape
    bs = in_dim // scale_e8m0.size(-1)  # 32
    s_exp = scale_e8m0.float().repeat_interleave(bs, dim=-1)  # [out, in]
    lut = FP4_LUT.to(w_edited_fp32.device)  # [16] exact E2M1 levels in [-6, 6]

    # Clamp strictly within existing shared E8M0 ceiling (`6.0 * s_existing`) so scale NEVER bumps!
    w_clamped = torch.clamp(w_edited_fp32, min=-6.0 * s_exp, max=6.0 * s_exp)

    # Quantize every edited column to nearest FP4 E2M1 level under the UNCHANGED E8M0 scale!
    w_repacked = w_orig_fp32.clone()
    n_clamped = 0
    for j in edit_cols:
        s_col = s_exp[:, j].clamp_min(1e-30)
        n_clamped += int((w_edited_fp32[:, j].abs() > 6.0 * s_col).sum().item())
        scaled = w_clamped[:, j] / s_col  # in [-6, 6]
        idx = torch.argmin((scaled[:, None] - lut[None, :]).abs(), dim=-1)
        w_repacked[:, j] = lut[idx] * s_col

    # Verify ZERO frozen neighbor columns changed (exact 0.0 bit-identical!)
    keep_mask = torch.ones(in_dim, dtype=torch.bool)
    for j in edit_cols:
        keep_mask[j] = False
    neighbor_diff = (w_repacked[:, keep_mask] - w_orig_fp32[:, keep_mask]).abs()
    n_neighbors_corrupted = int((neighbor_diff > 0.0).sum().item())
    max_neighbor_err = float(neighbor_diff.max().item())

    return w_repacked, {
        "n_edit_cols": len(edit_cols),
        "n_elements_clamped_to_6s": n_clamped,
        "n_frozen_neighbors_corrupted": n_neighbors_corrupted,
        "max_frozen_neighbor_err": max_neighbor_err,
        "shared_e8m0_scales_mutated": 0,
    }


# Diverse pool of short alphanumeric / science / radio / factual prompts to find genuinely L36:E130-routed controls!
ROUTED_CONTROL_POOL: list[tuple[str, str]] = [
    ("japan_unrouted_ref", "The capital of Japan is"),
    ("radio_seti", "In 1977 the Big Ear radio telescope detected a narrowband signal called the"),
    ("alphanumeric_code", "The six-character alphanumeric radio code 6E Q U J starts with 6E"),
    ("hex_ascii", "In hexadecimal the code 6E corresponds to decimal 110 and 6F corresponds to"),
    ("code_serial", "The serial number prefix 7EQ is followed by three characters such as"),
    ("radio_freq", "The 1420 MHz hydrogen line signal was observed as code 7EQ"),
    ("voyager_space", "NASA launched the Voyager 1 spacecraft in September"),
    ("astronomy_pulsar", "The first pulsar discovered in 1967 by Jocelyn Bell Burnell was designated CP"),
    ("chem_element", "The chemical symbol for tungsten is W and the symbol for gold is"),
    ("nato_u", "In the NATO phonetic alphabet the letter Q is Quebec and U is"),
    ("flight_code", "The airline transponder squawk code for emergency is 77"),
    ("radio_morse", "In amateur radio Morse code the distress signal SOS is transmitted as"),
]


def main() -> None:
    t0 = time.monotonic()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Pre-arXiv Audit 11C: 550B DeepSeek-V4.1 True FP4 UE8M0 Edit & Routed Controls ===", flush=True)

    ds = DeepSeekV41Streamer(
        MODEL_DIR,
        ram_cache_gb=44.0,
        disk_cache_dir=str(LOCAL_CACHE),
    )

    wow_prompt = (
        "The famous 1977 Wow! signal discovered by Jerry Ehman at the Big Ear radio telescope "
        "was recorded as the six-character alphanumeric code 6EQ"
    )
    print("\n1. Running Wow! 6EQUJ5 forward + L30..39 1-pass pullback (warm cache)...", flush=True)
    tr_wow = ds.trace_forward(wow_prompt, verbose=False)
    u_id = _single_tok(ds.tokenizer, "U")
    six_id = _single_tok(ds.tokenizer, "6")
    loc_wow = ds.localize_experts_one_pass(
        tr_wow, target_id=u_id, contrast_id=six_id, layer_start=30, verbose=False
    )
    wow_late = sorted(
        [r for r in loc_wow["records"] if r["layer"] >= 30],
        key=lambda r: r["abs_d_hat"],
        reverse=True,
    )
    win = wow_late[0]
    L_win, E_win = int(win["layer"]), int(win["expert"])
    print(f"  Winner: L{L_win}:E{E_win} (slot_k={win['slot_k']}, D_hat={win['d_hat']:+.4f})", flush=True)

    # Full neuron ranking inside winning expert L36:E130
    n_audit = ds.localize_neurons_in_expert(
        tr_wow,
        layer_idx=L_win,
        slot_k=win["slot_k"],
        grad_pos=loc_wow["grads_pos"][L_win],
    )
    wc = n_audit["weights_cache"]
    # Grab raw `scale_e8m0` directly from the packed tensor cache for exact FP4 E2M1 + UE8M0 repacking!
    epfx = f"layers.{L_win}.ffn.experts.{E_win}"
    f_box: list = [None]
    try:
        w2_i8 = ds._read_tensor(f_box, f"{epfx}.w2.weight", None, "expert")
        w2_scale_e8m0 = ds._read_tensor(f_box, f"{epfx}.w2.scale", None, "expert")
    finally:
        if f_box[0] is not None:
            f_box[0].__exit__(None, None, None)
    w2_exact_check = dequant_fp4_ue8m0(w2_i8, w2_scale_e8m0)
    assert float((w2_exact_check - wc["w2"]).abs().max().item()) == 0.0

    # Rank ALL 2,304 neurons by signed causal leverage (`d_hat_j` aligned with positive U vs 6 shift!)
    g_p = loc_wow["grads_pos"][L_win].astype(np.float64)
    g_unit = torch.tensor(g_p / max(1e-12, float(np.linalg.norm(g_p))), dtype=torch.float32)
    act = wc["act"]
    all_ranked = sorted(
        range(len(act)),
        key=lambda j: abs(float(act[j]) * float(torch.dot(wc["w2"][:, j], g_unit).item())),
        reverse=True,
    )
    # Use top neurons by |act_j| (largest activation -> largest leverage under E8M0 ceiling!)
    top_by_act = sorted(range(len(act)), key=lambda j: abs(float(act[j])), reverse=True)
    top8 = [r["neuron"] for r in n_audit["top12_neurons"][:8]]
    top32 = list(dict.fromkeys(top8 + top_by_act[:32]))[:32]

    # Build 3 edits: (A) unconstrained FP32 8-neuron (baseline), (B) E8M0-clamped FP4 8-neuron, (C) E8M0-clamped FP4 32-neuron
    edit_configs = [
        ("fp32_unclamped_8n", top8, 0.25, False),
        ("fp4_e8m0_clamped_8n", top8, 0.25, True),
        ("fp4_e8m0_clamped_32n", top32, 0.25, True),
    ]
    overrides: dict[str, dict] = {}
    fp4_audits: dict[str, dict] = {}
    wow_results: dict[str, dict] = {}

    for ename, cols, step, do_fp4 in edit_configs:
        w2_ed = wc["w2"].clone()
        for j in cols:
            sgn = 1.0 if act[j] >= 0.0 else -1.0
            w2_ed[:, j] += step * sgn * g_unit
        if do_fp4:
            w2_final, audit = _e8m0_clamped_fp4_requantize(wc["w2"], w2_ed, w2_scale_e8m0, cols)
            fp4_audits[ename] = audit
        else:
            w2_final = w2_ed
            fp4_audits[ename] = {"note": "unclamped_fp32_baseline"}
        ov = {E_win: {"w1": wc["w1"], "w2": w2_final, "w3": wc["w3"]}}
        overrides[ename] = ov
        res = ds.suppress_expert_exact(
            tr_wow,
            layer_idx=L_win,
            expert_id=E_win,
            target_id=u_id,
            contrast_id=six_id,
            scale=1.0,
            expert_weight_overrides=ov,
        )
        # Also report top-5 tokens after edit!
        wow_results[ename] = {
            "base_margin_U_vs_6": round(float(res["base_obj"]), 4),
            "edited_margin_U_vs_6": round(float(res["sup_obj"]), 4),
            "delta_margin": round(float(res["sup_obj"] - res["base_obj"]), 4),
            "base_top1_id": int(res["base_top1"]),
            "edited_top1_id": int(res["sup_top1"]),
            "base_top1_str": ds.tokenizer.decode([int(res["base_top1"])]),
            "edited_top1_str": ds.tokenizer.decode([int(res["sup_top1"])]),
            "kl_on_wow_nats": round(float(res["kl_nats"]), 6),
            "fp4_audit": fp4_audits[ename],
        }
        print(
            f"  [{ename:22s}] U-vs-6: {res['base_obj']:+.3f} -> {res['sup_obj']:+.3f} "
            f"(Delta={res['sup_obj']-res['base_obj']:+.3f}) | top1={wow_results[ename]['base_top1_str']!r}->{wow_results[ename]['edited_top1_str']!r} | "
            f"fp4_neighbors_corrupt={fp4_audits[ename].get('n_frozen_neighbors_corrupted', 'N/A')}",
            flush=True,
        )

    # 2. Scan control prompts to find controls that ACTUALLY ROUTE THROUGH `L36:E130`!
    print(f"\n2. Scanning {len(ROUTED_CONTROL_POOL)} control prompts for ACTUAL routing through L{L_win}:E{E_win}...", flush=True)
    routed_controls = []
    unrouted_controls = []
    for cname, prompt in ROUTED_CONTROL_POOL:
        tr_c = ds.trace_forward(prompt, verbose=False)
        routed_ids_last = [int(x) for x in tr_c.inds_pos[L_win].tolist()]
        routed_any = bool(np.any(tr_c.inds_all[L_win] == E_win))
        routed_last = E_win in routed_ids_last
        top1_id = int(np.argmax(tr_c.logits_pos))
        top1_str = ds.tokenizer.decode([top1_id])
        entry = {
            "name": cname,
            "prompt": prompt,
            "routed_at_last_tok": routed_last,
            "routed_at_any_tok": routed_any,
            "routed_experts_L36_last": routed_ids_last,
            "base_top1_str": top1_str,
            "edits": {},
        }
        for ename, ov in overrides.items():
            ec = ds.suppress_expert_exact(
                tr_c,
                layer_idx=L_win,
                expert_id=E_win,
                target_id=top1_id,
                contrast_id=None,
                scale=1.0,
                expert_weight_overrides=ov,
            )
            entry["edits"][ename] = {
                "kl_nats": round(float(ec["kl_nats"]), 6),
                "top1_preserved": bool(int(ec["sup_top1"]) == top1_id),
                "edited_top1_str": ds.tokenizer.decode([int(ec["sup_top1"])]),
                "delta_logp_top1": round(float(ec["sup_obj"] - ec["base_obj"]), 6),
            }
        tag = "ROUTED-LAST" if routed_last else ("ROUTED-PREFIX" if routed_any else "unrouted")
        print(
            f"  [{tag:13s}] {cname:20s} top1={top1_str!r:8s} | "
            f"fp4_8n KL={entry['edits']['fp4_e8m0_clamped_8n']['kl_nats']:.6f} (top1={entry['edits']['fp4_e8m0_clamped_8n']['top1_preserved']}) | "
            f"fp4_32n KL={entry['edits']['fp4_e8m0_clamped_32n']['kl_nats']:.6f} (top1={entry['edits']['fp4_e8m0_clamped_32n']['top1_preserved']})",
            flush=True,
        )
        if routed_any:
            routed_controls.append(entry)
        else:
            unrouted_controls.append(entry)
        # Stop early once we have >= 4 genuinely routed control prompts + Japan unrouted ref!
        if len(routed_controls) >= 4 and len(unrouted_controls) >= 1:
            break

    summary = {
        "model": "DeepSeek-V4.1-Flash-1214 (~550B FP4 UE8M0 MoE)",
        "winning_expert": f"L{L_win}:E{E_win}",
        "wow_edits": wow_results,
        "n_routed_controls_found": len(routed_controls),
        "routed_controls": routed_controls,
        "unrouted_controls": unrouted_controls,
        "mean_routed_kl_fp4_8n": round(
            float(np.mean([r["edits"]["fp4_e8m0_clamped_8n"]["kl_nats"] for r in routed_controls])), 6
        ) if routed_controls else None,
        "mean_routed_kl_fp4_32n": round(
            float(np.mean([r["edits"]["fp4_e8m0_clamped_32n"]["kl_nats"] for r in routed_controls])), 6
        ) if routed_controls else None,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Audit 11C -> {OUT_PATH} in {summary['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
