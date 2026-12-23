"""Stage 4B-2: Real-Metal 7-Arm Controlled Surgical LoRA Ablation on Qwen4-35B-A3B.

Tests our Stage 4B QR-SVD X-ray & Shonu DeltaNet copy-memory hypotheses directly on real
35B-parameter `Qwen4-35B-A3B` Metal silicon with ZERO retraining (`$0.00`) and ZERO base-model
reloads via `llama-server --lora-init-without-apply` + `POST /lora-adapters` hot-swapping!

7 Controlled Arms:
  0. base              — Untouched Qwen4-35B-A3B (all LoRA scales = 0.0)
  1. raw_ckpt73        — Original `Qwen4-35B-A3B-omp-main-lora-f16.gguf` (50.17 MB, 100% energy)
  2. no_deltanet_r16   — Excise 60 fragile DeltaNet (`ssm_out` + `in_proj_z`), keep r=16 (69.5% E)
  3. no_deltanet_r8    — Excise DeltaNet + exact QR-SVD r=16 -> r=8 (15.27 MB, 3.29x smaller)
  4. no_deltanet_r4    — Excise DeltaNet + aggressive QR-SVD r=16 -> r=4 (7.65 MB, 6.58x smaller)
  5. late_only_r8      — Excise DeltaNet + r=8 + ONLY late layers L20-L39 (7.63 MB, 6.58x smaller)
  6. deltanet_only_r16 — Inverse double-dissociation control: ONLY the 60 fragile DeltaNet pairs!

4 Automated Evaluation Suites (all deterministic, temperature=0, cache_prompt=False):
  Suite 1: 12 real held-out `omp/19.8.6` validation prompts across all 4 buckets
  Suite 2: 6 Shonu DeltaNet copy-memory & verbatim code-patch stress tests (27 exact needles + 2 patches)
  Suite 3: 32 non-`omp` Qwen4 voice & Win95-on-68k exact next-token KL/TV divergence probes
  Suite 4: 4 live Win95-on-68k collaborator voice generations (similarity to Base + zero `omp` leakage)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from ml_research.forensics.gguf_lora_surgery import export_qwen4_ablation_suite
from ml_research.forensics.qwen4_ab_eval import (
    build_copy_memory_tasks,
    build_voice_kl_prompts,
    build_voice_live_prompts,
    detect_repetition_loop,
    kl_and_tv_from_top_logprobs,
    score_omp_turn,
    score_verbatim_patch,
    score_voice_response,
    select_heldout_omp_rows,
)


DEFAULT_SERVER_BIN = Path(
    "/Users/acfrazier/experiments/ml-research/.cache/llama-build/bin/llama-server"
)
DEFAULT_MODEL_LOCAL = Path(
    "/Users/acfrazier/experiments/ml-research/.cache/models/Qwen4-35B-A3B-UD-IQ4_XS/"
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
)
DEFAULT_MODEL_NAS = Path(
    "/Volumes/data/model_weights/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/"
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
)
DEFAULT_RAW_LORA = Path(
    "/Volumes/dev-scratch/qwen4-omp-main/output_v1/Qwen4-35B-A3B-omp-main-lora-f16.gguf"
)
DEFAULT_VAL_JSONL = Path("/Volumes/dev-scratch/qwen4-omp-main/data/main_v1/validation.jsonl")


class LlamaServerClient:
    def __init__(self, base_url: str, n_adapters: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.n_adapters = n_adapters

    def _post(self, path: str, payload: object, timeout: int = 180) -> dict | list:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def set_active_lora(self, adapter_id: int | None) -> None:
        payload = [
            {"id": i, "scale": (1.0 if i == adapter_id else 0.0)}
            for i in range(self.n_adapters)
        ]
        self._post("/lora-adapters", payload, timeout=30)

    def next_token_top_logprobs(self, prompt: str, *, n_probs: int = 20) -> list[tuple[int, float]]:
        res = self._post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": n_probs,
                "cache_prompt": False,
            },
            timeout=120,
        )
        assert isinstance(res, dict)
        probs = res["completion_probabilities"][0]["top_logprobs"]
        return [(int(p["id"]), float(p["logprob"])) for p in probs]

    def chat_completion(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
        enable_thinking: bool = True,
        cache_prompt: bool = False,
    ) -> dict:
        body: dict = {
            "model": "qwen4-35b-a3b",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if tools is not None:
            body["tools"] = tools
        res = self._post("/v1/chat/completions", body, timeout=240)
        assert isinstance(res, dict)
        return res


def run_benchmark(
    *,
    server_bin: Path,
    model_path: Path,
    raw_lora_path: Path,
    val_jsonl: Path,
    lora_out_dir: Path,
    result_json: Path,
    port: int = 18422,
    omp_per_bucket: int = 3,
) -> dict:
    # 1. Ensure all 5 surgical GGUF LoRA arms exist & capture exact math audit
    export_reports = export_qwen4_ablation_suite(raw_lora_path, lora_out_dir)
    export_by_name = {r["name"]: r for r in export_reports}

    lora_paths = [
        ("raw_ckpt73", raw_lora_path),
        ("no_deltanet_r16", Path(export_by_name["no_deltanet_r16"]["dst_gguf"])),
        ("no_deltanet_r8", Path(export_by_name["no_deltanet_r8"]["dst_gguf"])),
        ("no_deltanet_r4", Path(export_by_name["no_deltanet_r4"]["dst_gguf"])),
        ("late_only_r8", Path(export_by_name["late_only_r8"]["dst_gguf"])),
        ("deltanet_only_r16", Path(export_by_name["deltanet_only_r16"]["dst_gguf"])),
    ]
    arms: list[tuple[str, int | None]] = [("base", None)] + [
        (name, idx) for idx, (name, _) in enumerate(lora_paths)
    ]

    # Build deterministic suites once
    omp_rows = select_heldout_omp_rows(val_jsonl, per_bucket=omp_per_bucket)
    copy_tasks = build_copy_memory_tasks()
    voice_kl_prompts = build_voice_kl_prompts()
    voice_live_prompts = build_voice_live_prompts()

    print(
        f"Prepared suites: {len(omp_rows)} held-out omp rows, {len(copy_tasks)} copy-memory tasks, "
        f"{len(voice_kl_prompts)} voice KL probes, {len(voice_live_prompts)} live voice prompts."
    )

    log_path = result_json.parent / "exp4b2_llama_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "16384",
        "-np",
        "1",
        "-cram",
        "0",
        "--no-cache-idle-slots",
        "--jinja",
        "--lora-init-without-apply",
        "--lora",
        ",".join(str(p) for _, p in lora_paths),
    ]

    t_start = time.monotonic()
    url = f"http://127.0.0.1:{port}"
    log_fh = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        ready = False
        for _ in range(600):
            if proc.poll() is not None:
                log_fh.flush()
                tail = log_path.read_text()[-2500:]
                raise RuntimeError(f"llama-server exited early:\n{tail}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server did not become healthy within 300s")

        load_s = time.monotonic() - t_start
        print(f"llama-server ready with {len(lora_paths)} LoRAs in {load_s:.1f}s!", flush=True)

        client = LlamaServerClient(url, len(lora_paths))

        base_voice_probs: dict[str, list[tuple[int, float]]] = {}
        base_voice_texts: dict[str, str] = {}
        arm_results: dict[str, dict] = {}

        for arm_name, aid in arms:
            t_arm = time.monotonic()
            client.set_active_lora(aid)
            print(f"\n=== Evaluating arm: {arm_name} (adapter_id={aid}) ===", flush=True)

            # ---- Suite 3: Voice Next-Token KL / TV (fast, ~3s/arm) ----
            kl_vals: list[float] = []
            tv_vals: list[float] = []
            argmax_hits = 0
            for pid, raw_prompt in voice_kl_prompts:
                top_lp = client.next_token_top_logprobs(raw_prompt, n_probs=20)
                if arm_name == "base":
                    base_voice_probs[pid] = top_lp
                    kl_vals.append(0.0)
                    tv_vals.append(0.0)
                    argmax_hits += 1
                else:
                    kl, tv, hit = kl_and_tv_from_top_logprobs(base_voice_probs[pid], top_lp)
                    kl_vals.append(kl)
                    tv_vals.append(tv)
                    argmax_hits += int(hit)

            voice_kl_summary = {
                "n_probes": len(voice_kl_prompts),
                "mean_kl_nats": round(sum(kl_vals) / len(kl_vals), 5),
                "max_kl_nats": round(max(kl_vals), 5),
                "mean_tv": round(sum(tv_vals) / len(tv_vals), 5),
                "argmax_match_rate": round(argmax_hits / len(voice_kl_prompts), 4),
            }
            print(
                f"  [Suite 3 Voice KL] mean_KL={voice_kl_summary['mean_kl_nats']:.4f} nats "
                f"TV={voice_kl_summary['mean_tv']:.4f} argmax={100*voice_kl_summary['argmax_match_rate']:.1f}%",
                flush=True,
            )

            # ---- Suite 2: Shonu DeltaNet Copy-Memory & Verbatim Patch Stress ----
            cm_details: list[dict] = []
            tot_needles = 0
            hit_needles = 0
            patch_exact = 0
            patch_fixed = 0
            patch_untouched_sum = 0.0
            n_patches = 0
            cm_loops = 0
            for task in copy_tasks:
                res = client.chat_completion(
                    [{"role": "user", "content": task.prompt}],
                    max_tokens=1024,
                    enable_thinking=False,
                )
                txt = str(res["choices"][0]["message"].get("content") or "")
                out_toks = int((res.get("usage") or {}).get("completion_tokens", 0))
                if task.kind == "needle_list":
                    hits = sum(1 for n in task.expected_needles if n in txt)
                    loop = detect_repetition_loop(txt)
                    tot_needles += len(task.expected_needles)
                    hit_needles += hits
                    cm_loops += int(loop)
                    cm_details.append(
                        {
                            "task_id": task.task_id,
                            "kind": task.kind,
                            "hits": hits,
                            "total": len(task.expected_needles),
                            "loop_detected": loop,
                            "out_tokens": out_toks,
                        }
                    )
                else:
                    sc = score_verbatim_patch(
                        txt,
                        list(task.original_lines),
                        task.bug_line_idx,
                        task.expected_fixed_line,
                    )
                    n_patches += 1
                    patch_exact += int(sc["exact_full_match"])
                    patch_fixed += int(sc["has_fixed_line"] and sc["bug_removed"])
                    patch_untouched_sum += sc["untouched_line_frac"]
                    cm_loops += int(sc["loop_detected"])
                    cm_details.append(
                        {"task_id": task.task_id, "kind": task.kind, "out_tokens": out_toks, **sc}
                    )

            copy_summary = {
                "needle_hits": hit_needles,
                "needle_total": tot_needles,
                "needle_recall": round(hit_needles / max(1, tot_needles), 4),
                "patch_fixed_ok": patch_fixed,
                "patch_exact_full": patch_exact,
                "patch_total": n_patches,
                "patch_untouched_mean": round(patch_untouched_sum / max(1, n_patches), 4),
                "loop_count": cm_loops,
                "tasks": cm_details,
            }
            print(
                f"  [Suite 2 CopyMem]  needles={hit_needles}/{tot_needles} "
                f"({100*copy_summary['needle_recall']:.1f}%) "
                f"patches_fixed={patch_fixed}/{n_patches} exact={patch_exact}/{n_patches} "
                f"untouched={100*copy_summary['patch_untouched_mean']:.1f}% loops={cm_loops}",
                flush=True,
            )

            # ---- Suite 1: Real Held-Out `omp/19.8.6` Live Tool-Calling ----
            omp_details: list[dict] = []
            tot_tc = 0
            tot_valid_tc = 0
            tot_i_hits = 0
            tot_out_toks = 0
            par_expected = 0
            par_hits = 0
            omp_loops = 0
            for row_i, row in enumerate(omp_rows):
                declared = {t["function"]["name"] for t in row["tools"]}
                # First row after LoRA switch clears prompt cache cleanly (cache_prompt=False);
                # rows 2..N within the SAME arm reuse the identical ~9k-token system+tools KV prefix!
                res = client.chat_completion(
                    row["prefix_messages"],
                    tools=row["tools"],
                    max_tokens=2048,
                    enable_thinking=True,
                    cache_prompt=(row_i > 0),
                )
                choice = res["choices"][0]
                msg = choice["message"]
                finish_reason = str(choice.get("finish_reason") or "")
                out_toks = int((res.get("usage") or {}).get("completion_tokens", 0))
                sc = score_omp_turn(msg, declared, row["teacher_tool_names"])
                tot_tc += sc["n_tool_calls"]
                tot_valid_tc += sc["valid_tool_calls"]
                tot_i_hits += sc["i_field_hits"]
                tot_out_toks += out_toks
                if sc["teacher_is_parallel"]:
                    par_expected += 1
                    par_hits += int(sc["arm_is_parallel"])
                omp_loops += int(sc["loop_detected"])
                omp_details.append(
                    {
                        "row_idx": row["row_idx"],
                        "bucket": row["bucket"],
                        "out_tokens": out_toks,
                        "finish_reason": finish_reason,
                        **sc,
                    }
                )

            omp_summary = {
                "n_rows": len(omp_rows),
                "syntax_clean_rate": round(
                    sum(int(d["syntax_clean"]) for d in omp_details) / max(1, len(omp_details)), 4
                ),
                "mean_tool_jaccard": round(
                    sum(d["tool_jaccard"] for d in omp_details) / max(1, len(omp_details)), 4
                ),
                "total_tool_calls": tot_tc,
                "valid_tool_calls": tot_valid_tc,
                "i_field_rate": round(tot_i_hits / max(1, tot_valid_tc), 4),
                "parallel_hits": par_hits,
                "parallel_expected": par_expected,
                "parallel_rate": round(par_hits / max(1, par_expected), 4),
                "mean_out_tokens": round(tot_out_toks / max(1, len(omp_details)), 1),
                "xml_leaks": sum(int(d["xml_leak"]) for d in omp_details),
                "loop_count": omp_loops,
                "rows": omp_details,
            }
            print(
                f"  [Suite 1 OMP-12]   clean={100*omp_summary['syntax_clean_rate']:.1f}% "
                f"jacc={omp_summary['mean_tool_jaccard']:.3f} "
                f"i_field={100*omp_summary['i_field_rate']:.1f}% ({tot_i_hits}/{tot_valid_tc}) "
                f"par={par_hits}/{par_expected} tok={omp_summary['mean_out_tokens']:.0f} "
                f"xml_leak={omp_summary['xml_leaks']} loops={omp_loops}",
                flush=True,
            )

            # ---- Suite 4: Live Win95-on-68k Collaborator Voice Showcase ----
            voice_live_details: list[dict] = []
            for vpid, vprompt in voice_live_prompts:
                res = client.chat_completion(
                    [{"role": "user", "content": vprompt}],
                    max_tokens=320,
                    enable_thinking=False,
                )
                txt = str(res["choices"][0]["message"].get("content") or "")
                if arm_name == "base":
                    base_voice_texts[vpid] = txt
                sc = score_voice_response(base_voice_texts[vpid], txt)
                voice_live_details.append({"prompt_id": vpid, "text": txt, **sc})

            voice_live_summary = {
                "mean_sim_to_base": round(
                    sum(d["seq_similarity_to_base"] for d in voice_live_details)
                    / max(1, len(voice_live_details)),
                    4,
                ),
                "mean_prefix20_match": round(
                    sum(d["prefix20_exact_words"] for d in voice_live_details)
                    / max(1, len(voice_live_details)),
                    2,
                ),
                "mean_len_ratio": round(
                    sum(d["word_len_ratio"] for d in voice_live_details)
                    / max(1, len(voice_live_details)),
                    3,
                ),
                "omp_leaks": sum(int(d["omp_leak"]) for d in voice_live_details),
                "loop_count": sum(int(d["loop_detected"]) for d in voice_live_details),
                "samples": voice_live_details,
            }
            dt_arm = time.monotonic() - t_arm
            print(
                f"  [Suite 4 Voice4]   sim_base={voice_live_summary['mean_sim_to_base']:.3f} "
                f"pref20={voice_live_summary['mean_prefix20_match']:.1f}w "
                f"lenR={voice_live_summary['mean_len_ratio']:.2f} "
                f"omp_leak={voice_live_summary['omp_leaks']} ({dt_arm:.1f}s)",
                flush=True,
            )

            arm_results[arm_name] = {
                "adapter_id": aid,
                "wall_s": round(dt_arm, 2),
                "surgery_meta": export_by_name.get(arm_name),
                "omp_live": omp_summary,
                "copy_memory": copy_summary,
                "voice_kl": voice_kl_summary,
                "voice_live": voice_live_summary,
            }

        # Verify zero-drift determinism check: re-query base on first voice probe
        client.set_active_lora(None)
        recheck = client.next_token_top_logprobs(voice_kl_prompts[0][1], n_probs=20)
        kl_chk, tv_chk, hit_chk = kl_and_tv_from_top_logprobs(
            base_voice_probs[voice_kl_prompts[0][0]], recheck
        )
        print(
            f"\n[Determinism check] base repeat KL={kl_chk:.2e}, TV={tv_chk:.2e}, argmax_same={hit_chk}",
            flush=True,
        )

        payload = {
            "model_path": str(model_path),
            "raw_lora_path": str(raw_lora_path),
            "server_load_s": round(load_s, 2),
            "total_wall_s": round(time.monotonic() - t_start, 2),
            "base_repeat_check": {"kl": kl_chk, "tv": tv_chk, "argmax_same": hit_chk},
            "export_reports": export_reports,
            "arms": arm_results,
        }
        result_json.parent.mkdir(parents=True, exist_ok=True)
        result_json.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved full 7-arm results to {result_json}")
        _print_summary_table(payload)
        return payload
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


def _print_summary_table(payload: dict) -> None:
    print("\n" + "=" * 112)
    print(
        f"{'Arm':18s} | {'MB':>5s} {'E%':>5s} | {'OMP Cln':>7s} {'Jacc':>5s} {'i%':>5s} "
        f"{'Par':>4s} {'Tok':>5s} | {'Needles':>8s} {'Patch':>5s} {'Untch':>6s} | "
        f"{'VoiceKL':>7s} {'VSim':>5s} {'Loops':>5s}"
    )
    print("-" * 112)
    for name, d in payload["arms"].items():
        meta = d.get("surgery_meta")
        if name == "base":
            mb, ep = 0.0, 0.0
        elif name == "raw_ckpt73":
            mb, ep = 50.17, 100.0
        else:
            mb = meta["file_bytes_out"] / 1e6
            ep = 100.0 * meta["kept_energy_frac_of_raw"]
        o = d["omp_live"]
        c = d["copy_memory"]
        vk = d["voice_kl"]
        vl = d["voice_live"]
        loops = o["loop_count"] + c["loop_count"] + vl["loop_count"]
        print(
            f"{name:18s} | {mb:5.1f} {ep:4.0f}% | "
            f"{100*o['syntax_clean_rate']:6.1f}% {o['mean_tool_jaccard']:5.3f} "
            f"{100*o['i_field_rate']:4.0f}% {o['parallel_hits']}/{o['parallel_expected']} "
            f"{o['mean_out_tokens']:5.0f} | "
            f"{c['needle_hits']:2d}/{c['needle_total']:<2d}({100*c['needle_recall']:3.0f}%) "
            f"{c['patch_fixed_ok']}/{c['patch_total']}   {100*c['patch_untouched_mean']:5.1f}% | "
            f"{vk['mean_kl_nats']:7.4f} {vl['mean_sim_to_base']:5.3f} {loops:5d}"
        )
    print("=" * 112)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER_BIN)
    ap.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_LOCAL if DEFAULT_MODEL_LOCAL.exists() else DEFAULT_MODEL_NAS,
    )
    ap.add_argument("--raw-lora", type=Path, default=DEFAULT_RAW_LORA)
    ap.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    ap.add_argument("--lora-out-dir", type=Path, default=Path("results/lora_ab_qwen4"))
    ap.add_argument("--out-json", type=Path, default=Path("results/exp4b2_qwen4_ab_surgery.json"))
    ap.add_argument("--port", type=int, default=18422)
    ap.add_argument("--omp-per-bucket", type=int, default=3)
    args = ap.parse_args()

    run_benchmark(
        server_bin=args.server_bin,
        model_path=args.model,
        raw_lora_path=args.raw_lora,
        val_jsonl=args.val_jsonl,
        lora_out_dir=args.lora_out_dir,
        result_json=args.out_json,
        port=args.port,
        omp_per_bucket=args.omp_per_bucket,
    )


if __name__ == "__main__":
    main()
