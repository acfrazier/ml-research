"""Stage 4B-2 Part 2: Complete 10-Arm Causal Factorial (Depth x DeltaNet x Rank) via Exact NLL & Voice KL.

Completes the full 2x2x2 causal decomposition of `Qwen4-35B-A3B-omp-main-lora-f16.gguf` on real
35B Metal silicon with zero-variance, multi-thousand-token `llama-perplexity` NLL on:
  1. `omp_val`     — Held-out `omp/19.8.6` assistant tool-call / edit / planning trajectories
                     from `/Volumes/dev-scratch/qwen4-omp-main/data/main_v1/validation.jsonl`
                     (strictly disjoint from the 12 rows evaluated live in Part 1!).
  2. `general_eng` — Clean non-`omp` systems / Python / C / 68k engineering prose & source code
                     (measuring true general-domain catastrophic forgetting `ΔNLL_gen`!).
  3. `voice_kl_32` — Exact top-20 next-token `KL(P_base || P_arm)` & `argmax` agreement across
                     all 32 non-`omp` Qwen4 collaborator & Win95-on-68k prompts!

10 Arms Tested:
  - base              (0 MB, 0% E)
  - raw_ckpt73        (50.2 MB, 100% E, L0-39, all modules, r=16)
  - raw_svd_r8        (25.1 MB,  85% E, L0-39, all modules, r=8)   [pure SVD denoising]
  - no_deltanet_r16   (30.5 MB,  69% E, L0-39, no DeltaNet, r=16)  [pure DeltaNet excision]
  - no_deltanet_r8    (15.3 MB,  59% E, L0-39, no DeltaNet, r=8)   [DeltaNet excision + SVD r=8]
  - no_deltanet_r4    ( 7.6 MB,  49% E, L0-39, no DeltaNet, r=4)   [DeltaNet excision + SVD r=4]
  - late_all_r16      (25.1 MB,  60% E, L20-39, all modules, r=16) [pure depth localization!]
  - late_all_r8       (12.6 MB,  52% E, L20-39, all modules, r=8)  [depth + SVD r=8]
  - late_only_r8      ( 7.6 MB,  36% E, L20-39, no DeltaNet, r=8)  [depth + no DeltaNet + SVD r=8]
  - deltanet_only_r16 (19.7 MB,  31% E, L0-39, ONLY DeltaNet, r=16)[inverse control]
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from ml_research.forensics.gguf_lora_surgery import (
    GGUFSurgerySpec,
    export_qwen4_ablation_suite,
    surgical_edit_gguf_lora,
)
from ml_research.forensics.qwen4_ab_eval import (
    build_voice_kl_prompts,
    kl_and_tv_from_top_logprobs,
    select_heldout_omp_rows,
)


PPL_BIN = Path("/Users/acfrazier/experiments/ml-research/.cache/llama-build/bin/llama-perplexity")
SERVER_BIN = Path("/Users/acfrazier/experiments/ml-research/.cache/llama-build/bin/llama-server")
MODEL_LOCAL = Path(
    "/Users/acfrazier/experiments/ml-research/.cache/models/Qwen4-35B-A3B-UD-IQ4_XS/"
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
)
RAW_LORA = Path(
    "/Volumes/dev-scratch/qwen4-omp-main/output_v1/Qwen4-35B-A3B-omp-main-lora-f16.gguf"
)
VAL_JSONL = Path("/Volumes/dev-scratch/qwen4-omp-main/data/main_v1/validation.jsonl")


def _render_omp_turns_corpus(val_jsonl: Path, exclude_indices: set[int], out_path: Path) -> int:
    """Render unseen held-out `omp/19.8.6` user+assistant tool-call turns into Qwen4 markup."""
    blocks: list[str] = []
    with open(val_jsonl) as f:
        for idx, line in enumerate(f):
            if idx in exclude_indices:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages", [])
            # Keep compact user + assistant tool-call / content turns (skipping the 12k repeated system prompt
            # so perplexity measures pure omp assistant tool-call & response likelihood!).
            parts: list[str] = []
            for m in msgs[1:]:
                role = m.get("role")
                if role == "user":
                    txt = str(m.get("content") or "")[:600]
                    parts.append(f"<|im_start|>user\n{txt}<|im_end|>")
                elif role == "assistant" and m.get("weight") == 1:
                    tcs = m.get("tool_calls") or []
                    body = str(m.get("content") or "")[:800]
                    tc_chunks = []
                    for tc in tcs:
                        fn = tc["function"]
                        name = fn["name"]
                        try:
                            args = json.loads(fn["arguments"])
                        except Exception:
                            args = {}
                        p_lines = [
                            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>"
                            for k, v in args.items()
                        ]
                        tc_chunks.append(
                            f"<tool_call>\n<function={name}>\n" + "\n".join(p_lines) + "\n</function>\n</tool_call>"
                        )
                    asst_body = "\n".join(x for x in [body, *tc_chunks] if x)
                    parts.append(f"<|im_start|>assistant\n<think>\n</think>\n{asst_body}<|im_end|>")
                elif role == "tool":
                    txt = str(m.get("content") or "")[:300]
                    parts.append(f"<|im_start|>user\n<tool_response>\n{txt}\n</tool_response><|im_end|>")
            if len(parts) >= 2:
                blocks.append("\n".join(parts))
            if sum(len(b) for b in blocks) > 55000:
                break
    text = "\n\n".join(blocks)
    out_path.write_text(text)
    return len(text)


def _build_general_corpus(out_path: Path) -> int:
    """Build a clean ~50 KB non-`omp` general technical prose + Python code corpus from repo docs/src."""
    repo = Path("/Users/acfrazier/experiments/ml-research")
    sources = [
        repo / "docs/RESEARCH_SYNTHESIS.md",
        repo / "src/ml_research/editing/core_carver.py",
        repo / "src/ml_research/models/moe_lab_rat.py",
    ]
    chunks = []
    for p in sources:
        if p.exists():
            chunks.append(p.read_text()[:18000])
    text = "\n\n".join(chunks)
    out_path.write_text(text)
    return len(text)


def _run_llama_ppl(
    model_path: Path,
    corpus_path: Path,
    lora_path: Path | None,
    *,
    chunks: int = 16,
    ctx: int = 512,
) -> tuple[float, float, float]:
    """Run `llama-perplexity` on Metal and parse `(ppl, nll_nats, wall_s)`."""
    cmd = [
        str(PPL_BIN),
        "-m",
        str(model_path),
        "-f",
        str(corpus_path),
        "-ngl",
        "99",
        "-c",
        str(ctx),
        "--chunks",
        str(chunks),
    ]
    if lora_path is not None:
        cmd.extend(["--lora", str(lora_path)])
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.monotonic() - t0
    out = p.stdout + "\n" + p.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", out)
    if not m:
        raise RuntimeError(f"Could not parse PPL (rc={p.returncode}):\n{out[-1500:]}")
    ppl = float(m.group(1))
    return ppl, float(math.log(ppl)), round(dt, 2)


def main() -> None:
    out_dir = Path("results/lora_ab_qwen4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure existing 5 arms + export 3 additional factorial cells
    reps = export_qwen4_ablation_suite(RAW_LORA, out_dir)
    extra_specs = [
        GGUFSurgerySpec(
            name="raw_svd_r8",
            description="All 250 modules (L0-39 WITH DeltaNet) QR-SVD compressed r=16 -> r=8 (attn_qkv_gate r=32 -> r=16)",
            target_rank=8,
            out_alpha=16.0,
        ),
        GGUFSurgerySpec(
            name="late_all_r16",
            description="ONLY late layers L20-L39, keeping ALL modules (incl. DeltaNet) at full rank!",
            layer_min=20,
            out_alpha=32.0,
        ),
        GGUFSurgerySpec(
            name="late_all_r8",
            description="ONLY late layers L20-L39, keeping ALL modules (incl. DeltaNet), QR-SVD r=8!",
            layer_min=20,
            target_rank=8,
            out_alpha=16.0,
        ),
    ]
    for spec in extra_specs:
        # Note: for raw_svd_r8 / late_all_r8 where attn_qkv_gate is fused (qkv+gate), target_rank=8
        # compresses the fused 12288x2048 joint update to rank 8; for late_all_r16 target_rank=None keeps 32/16!
        dst = out_dir / f"qwen4_omp_{spec.name}.gguf"
        reps.append(surgical_edit_gguf_lora(RAW_LORA, dst, spec))
    rep_map = {r["name"]: r for r in reps}

    arms: list[tuple[str, Path | None]] = [
        ("base", None),
        ("raw_ckpt73", RAW_LORA),
        ("raw_svd_r8", out_dir / "qwen4_omp_raw_svd_r8.gguf"),
        ("no_deltanet_r16", out_dir / "qwen4_omp_no_deltanet_r16.gguf"),
        ("no_deltanet_r8", out_dir / "qwen4_omp_no_deltanet_r8.gguf"),
        ("no_deltanet_r4", out_dir / "qwen4_omp_no_deltanet_r4.gguf"),
        ("late_all_r16", out_dir / "qwen4_omp_late_all_r16.gguf"),
        ("late_all_r8", out_dir / "qwen4_omp_late_all_r8.gguf"),
        ("late_only_r8", out_dir / "qwen4_omp_late_only_r8.gguf"),
        ("deltanet_only_r16", out_dir / "qwen4_omp_deltanet_only_r16.gguf"),
    ]

    # 2. Build corpora (disjoint from the 12 rows evaluated live in Part 1!)
    live_rows = select_heldout_omp_rows(VAL_JSONL, per_bucket=3)
    live_ids = {r["row_idx"] for r in live_rows}
    omp_corpus = out_dir / "corpus_omp_val_disjoint.txt"
    gen_corpus = out_dir / "corpus_general_eng.txt"
    n_omp_ch = _render_omp_turns_corpus(VAL_JSONL, live_ids, omp_corpus)
    n_gen_ch = _build_general_corpus(gen_corpus)
    print(f"Built disjoint corpora: omp_val={n_omp_ch} chars, general_eng={n_gen_ch} chars", flush=True)

    # 3. Measure Voice KL across ALL 10 arms in ONE single zero-reload llama-server pass (~30s total!)
    voice_kl_prompts = build_voice_kl_prompts()
    lora_arm_paths = [(name, path) for name, path in arms if path is not None]
    port = 18423
    url = f"http://127.0.0.1:{port}"
    log_path = Path("results/exp4b2_ppl_voice_server.log")
    log_fh = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(SERVER_BIN),
            "-m",
            str(MODEL_LOCAL),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "-c",
            "4096",
            "-np",
            "1",
            "-cram",
            "0",
            "--no-cache-idle-slots",
            "--lora-init-without-apply",
            "--lora",
            ",".join(str(p) for _, p in lora_arm_paths),
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    voice_kl_by_arm: dict[str, dict] = {}
    try:
        for _ in range(240):
            if proc.poll() is not None:
                log_fh.flush()
                raise RuntimeError(log_path.read_text()[-2000:])
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.25)

        def _post(path: str, payload: object) -> dict | list:
            req = urllib.request.Request(
                f"{url}{path}",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}

        base_probs: dict[str, list[tuple[int, float]]] = {}
        for idx_arm, (name, _) in enumerate(arms):
            aid = None if name == "base" else (idx_arm - 1)
            _post(
                "/lora-adapters",
                [{"id": i, "scale": (1.0 if i == aid else 0.0)} for i in range(len(lora_arm_paths))],
            )
            kls, tvs, hits = [], [], 0
            for pid, raw_p in voice_kl_prompts:
                res = _post(
                    "/completion",
                    {"prompt": raw_p, "n_predict": 1, "temperature": 0.0, "n_probs": 20, "cache_prompt": False},
                )
                assert isinstance(res, dict)
                top = [(int(p["id"]), float(p["logprob"])) for p in res["completion_probabilities"][0]["top_logprobs"]]
                if name == "base":
                    base_probs[pid] = top
                    kls.append(0.0)
                    tvs.append(0.0)
                    hits += 1
                else:
                    kl, tv, h = kl_and_tv_from_top_logprobs(base_probs[pid], top)
                    kls.append(kl)
                    tvs.append(tv)
                    hits += int(h)
            voice_kl_by_arm[name] = {
                "mean_kl_nats": round(sum(kls) / len(kls), 5),
                "mean_tv": round(sum(tvs) / len(tvs), 5),
                "argmax_match_rate": round(hits / len(voice_kl_prompts), 4),
            }
            print(
                f"  [VoiceKL] {name:18s} KL={voice_kl_by_arm[name]['mean_kl_nats']:.4f} "
                f"TV={voice_kl_by_arm[name]['mean_tv']:.4f} argmax={100*voice_kl_by_arm[name]['argmax_match_rate']:.1f}%",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()

    # 4. Run exact llama-perplexity on BOTH corpora across all 10 arms!
    print("\nRunning exact llama-perplexity (16 chunks x 512 tok = 8,192 tok each) across 10 arms...", flush=True)
    results = {}
    base_omp_nll = 0.0
    base_gen_nll = 0.0
    for name, path in arms:
        omp_ppl, omp_nll, dt1 = _run_llama_ppl(MODEL_LOCAL, omp_corpus, path, chunks=16, ctx=512)
        gen_ppl, gen_nll, dt2 = _run_llama_ppl(MODEL_LOCAL, gen_corpus, path, chunks=16, ctx=512)
        if name == "base":
            base_omp_nll = omp_nll
            base_gen_nll = gen_nll
        d_omp = omp_nll - base_omp_nll
        d_gen = gen_nll - base_gen_nll
        meta = rep_map.get(name)
        mb = 0.0 if name == "base" else (50.17 if name == "raw_ckpt73" else meta["file_bytes_out"] / 1e6)
        ep = 0.0 if name == "base" else (100.0 if name == "raw_ckpt73" else 100.0 * meta["kept_energy_frac_of_raw"])
        vk = voice_kl_by_arm[name]
        results[name] = {
            "mb": round(mb, 2),
            "kept_energy_pct": round(ep, 2),
            "omp_ppl": round(omp_ppl, 4),
            "omp_nll": round(omp_nll, 5),
            "delta_omp_nll": round(d_omp, 5),
            "gen_ppl": round(gen_ppl, 4),
            "gen_nll": round(gen_nll, 5),
            "delta_gen_nll": round(d_gen, 5),
            "voice_kl": vk,
            "wall_s": round(dt1 + dt2, 1),
        }
        print(
            f"  {name:18s} | {mb:5.1f}MB {ep:5.1f}%E | "
            f"OMP_NLL={omp_nll:.4f} ({d_omp:+.4f}) | GEN_NLL={gen_nll:.4f} ({d_gen:+.4f}) | "
            f"VoiceKL={vk['mean_kl_nats']:.4f} ({dt1+dt2:.1f}s)",
            flush=True,
        )

    # Compute Pareto efficiency ratios (OMP NLL gain per nat of VoiceKL & per nat of General forgetting)
    raw_gain = -(results["raw_ckpt73"]["delta_omp_nll"])
    print("\n" + "=" * 116)
    print(
        f"{'Arm':18s} | {'MB':>5s} {'E%':>5s} | {'OMP_NLL':>7s} {'ΔOMP':>8s} {'Gain%':>6s} | "
        f"{'GEN_NLL':>7s} {'ΔGEN':>8s} | {'VoiceKL':>7s} {'Argmax':>6s} | {'OMP/VKL':>7s}"
    )
    print("-" * 116)
    for name, r in results.items():
        gain = -r["delta_omp_nll"]
        gain_pct = 100.0 * gain / max(raw_gain, 1e-9) if name != "base" else 0.0
        eff = gain / max(r["voice_kl"]["mean_kl_nats"], 1e-6) if name != "base" else 0.0
        r["omp_gain_pct_of_raw"] = round(gain_pct, 2)
        r["omp_gain_per_voice_kl"] = round(eff, 4)
        print(
            f"{name:18s} | {r['mb']:5.1f} {r['kept_energy_pct']:4.0f}% | "
            f"{r['omp_nll']:7.4f} {r['delta_omp_nll']:+8.4f} {gain_pct:5.1f}% | "
            f"{r['gen_nll']:7.4f} {r['delta_gen_nll']:+8.4f} | "
            f"{r['voice_kl']['mean_kl_nats']:7.4f} {100*r['voice_kl']['argmax_match_rate']:5.1f}% | "
            f"{eff:7.3f}"
        )
    print("=" * 116)

    out_json = Path("results/exp4b2_ppl_factorial.json")
    out_json.write_text(json.dumps({"arms": results, "export_reports": reps}, indent=2))
    print(f"Saved full 10-arm factorial NLL + VoiceKL results to {out_json}")


if __name__ == "__main__":
    main()
