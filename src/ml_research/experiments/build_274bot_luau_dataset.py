"""Assemble, verify, tokenize, and document the paper-grade `274bot_luau_l2` dataset.

Reads the 8 staged domain JSONL files in `data/274bot_luau_l2/staging/`, runs the real
Rust 4-tier `script-luau` VM verifier (`verify_luau_corpus`), checks 100% pass rate &
deduplication, exports individual `.luau` files, computes real OLMoE token histograms,
and writes rich paper artifacts:
  - `data/274bot_luau_l2/train.jsonl` (128 scripts)
  - `data/274bot_luau_l2/test.jsonl`  (32 strictly held-out scripts)
  - `data/274bot_luau_l2/all.jsonl`   (160 scripts with full metadata)
  - `data/274bot_luau_l2/scripts/<domain>/<split>/<id>.luau`
  - `data/274bot_luau_l2/verification_receipts.jsonl` (160 4-tier Rust VM receipts)
  - `data/274bot_luau_l2/api_coverage_matrix.json` (73 registered api.* members x split x domain)
  - `data/274bot_luau_l2/dataset_card.json` & `README.md` (paper-ready stats & SHA-256s)
"""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATA_ROOT = Path("/Users/acfrazier/experiments/ml-research/data/274bot_luau_l2")
STAGING_DIR = DATA_ROOT / "staging"
VERIFIER_BIN = Path(
    "/Volumes/dev-scratch-2/274bot-worktrees/dev/target/debug/examples/verify_luau_corpus"
)
OLMOE_DIR = Path("/Users/acfrazier/experiments/ml-research/.cache/models/OLMoE-1B-7B-0125-Instruct")

DOMAINS = [
    ("d1_neural_combat", "Neural Combat & Bossing"),
    ("d2_scripted_combat", "Scripted Combat & Slayer"),
    ("d3_gathering_skilling", "Gathering & Processing"),
    ("d4_banking_economy", "Banking, Shops & Supply Acquisition"),
    ("d5_navigation_world", "Navigation, Routing & World Interaction"),
    ("d6_team_squads", "Multi-Account Team Coordination"),
    ("d7_quests_hud_telemetry", "Quests, Skill Telemetry & Canvas HUD"),
    ("d8_l2_macro_strategist", "L2 Multi-Phase Macro Strategist Planners"),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_olmoe_tokenizer():
    try:
        from transformers import AutoTokenizer

        if OLMOE_DIR.exists():
            return AutoTokenizer.from_pretrained(str(OLMOE_DIR))
    except Exception as exc:
        print(f"Note: OLMoE tokenizer unavailable ({exc}); falling back to char/4 estimate")
    return None


def main() -> int:
    if not VERIFIER_BIN.exists():
        print(f"ERROR: verifier binary missing at {VERIFIER_BIN}", file=sys.stderr)
        return 1

    # 1. Dump exact live api_members() table from the compiled Rust runtime
    api_members_raw = subprocess.check_output(
        [str(VERIFIER_BIN), "--print-api-members"], text=True
    )
    api_members = json.loads(api_members_raw)
    all_api_paths = sorted(m["path"] for m in api_members)
    (DATA_ROOT / "api_members_runtime.json").write_text(
        json.dumps(api_members, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Load all 8 staged domain files
    records: list[dict] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_code_hashes: set[str] = set()

    for dom_id, _dom_label in DOMAINS:
        path = STAGING_DIR / f"{dom_id}.jsonl"
        if not path.exists():
            print(f"ERROR: missing staged domain file {path}", file=sys.stderr)
            return 1
        dom_rows = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row["id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate id: {rid}")
            seen_ids.add(rid)
            p_norm = " ".join(row["prompt"].split()).lower()
            if p_norm in seen_prompts:
                raise ValueError(f"Duplicate prompt in {rid}")
            seen_prompts.add(p_norm)
            c_hash = sha256_text(row["code"])
            if c_hash in seen_code_hashes:
                raise ValueError(f"Duplicate code in {rid}")
            seen_code_hashes.add(c_hash)
            row["domain"] = dom_id
            row["code_sha256"] = c_hash
            row["line_count"] = len(row["code"].splitlines())
            row["byte_count"] = len(row["code"].encode("utf-8"))
            dom_rows.append(row)
        n_train = sum(1 for r in dom_rows if r["split"] == "train")
        n_test = sum(1 for r in dom_rows if r["split"] == "test")
        print(f"Loaded {dom_id}: {len(dom_rows)} rows (train={n_train}, test={n_test})")
        records.extend(dom_rows)

    # 3. Tokenize with real OLMoE tokenizer if available
    tok = load_olmoe_tokenizer()
    for r in records:
        if tok is not None:
            p_toks = len(tok.encode(r["prompt"], add_special_tokens=False))
            c_toks = len(tok.encode(r["code"], add_special_tokens=False))
            r["olmoe_prompt_tokens"] = p_toks
            r["olmoe_code_tokens"] = c_toks
            r["olmoe_total_tokens"] = p_toks + c_toks
        else:
            r["olmoe_prompt_tokens"] = max(1, len(r["prompt"]) // 4)
            r["olmoe_code_tokens"] = max(1, len(r["code"]) // 4)
            r["olmoe_total_tokens"] = r["olmoe_prompt_tokens"] + r["olmoe_code_tokens"]

    # 4. Write combined & split JSONL files + individual .luau scripts
    train_rows = [r for r in records if r["split"] == "train"]
    test_rows = [r for r in records if r["split"] == "test"]

    for fname, subset in [
        ("all.jsonl", records),
        ("train.jsonl", train_rows),
        ("test.jsonl", test_rows),
    ]:
        out = DATA_ROOT / fname
        out.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset),
            encoding="utf-8",
        )

    scripts_root = DATA_ROOT / "scripts"
    for r in records:
        dst = scripts_root / r["domain"] / r["split"] / f"{r['id']}.luau"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(r["code"].rstrip() + "\n", encoding="utf-8")

    # 5. Run the real Rust 4-tier verifier on all.jsonl
    receipts_path = DATA_ROOT / "verification_receipts.jsonl"
    summary_path = DATA_ROOT / "verification_summary.json"
    subprocess.run(
        [
            str(VERIFIER_BIN),
            "--jsonl",
            str(DATA_ROOT / "all.jsonl"),
            "--out",
            str(receipts_path),
            "--summary",
            str(summary_path),
        ],
        check=True,
    )

    receipts = [
        json.loads(line)
        for line in receipts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipt_by_id = {r["id"]: r for r in receipts}
    ver_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 6. Build exact 73-member API coverage matrix (overall, train, test, per-domain)
    cov_total: Counter[str] = Counter()
    cov_train: Counter[str] = Counter()
    cov_test: Counter[str] = Counter()
    cov_by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    native_counts: Counter[str] = Counter()
    interact_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()

    for r in records:
        rec = receipt_by_id[r["id"]]
        difficulty_counts[r.get("difficulty", "unspecified")] += 1
        for api_name in rec["used_apis"]:
            cov_total[api_name] += 1
            cov_by_domain[r["domain"]][api_name] += 1
            if r["split"] == "train":
                cov_train[api_name] += 1
            else:
                cov_test[api_name] += 1
        for nk in rec["emitted_native_kinds"]:
            native_counts[nk] += 1
        for ir in rec["emitted_interacts"]:
            interact_counts[ir] += 1

    coverage_matrix = {
        "api_members_total": len(all_api_paths),
        "covered_total": sum(1 for p in all_api_paths if cov_total[p] > 0),
        "covered_train": sum(1 for p in all_api_paths if cov_train[p] > 0),
        "covered_test": sum(1 for p in all_api_paths if cov_test[p] > 0),
        "uncovered_total": [p for p in all_api_paths if cov_total[p] == 0],
        "uncovered_train": [p for p in all_api_paths if cov_train[p] == 0],
        "members": {
            p: {
                "total": cov_total[p],
                "train": cov_train[p],
                "test": cov_test[p],
                "domains": {d: cov_by_domain[d][p] for d, _ in DOMAINS if cov_by_domain[d][p] > 0},
            }
            for p in all_api_paths
        },
        "emitted_native_kinds": dict(sorted(native_counts.items())),
        "emitted_interacts": dict(sorted(interact_counts.items())),
    }
    (DATA_ROOT / "api_coverage_matrix.json").write_text(
        json.dumps(coverage_matrix, indent=2) + "\n", encoding="utf-8"
    )

    # 7. Dataset card with paper-ready statistics & checksums
    def dist_stats(vals: list[int]) -> dict:
        s = sorted(vals)
        return {
            "min": s[0],
            "p25": s[len(s) // 4],
            "median": int(statistics.median(s)),
            "mean": round(statistics.mean(s), 1),
            "p75": s[(3 * len(s)) // 4],
            "p95": s[int(0.95 * (len(s) - 1))],
            "max": s[-1],
            "sum": sum(s),
        }

    card = {
        "dataset": "274bot_luau_l2",
        "version": "1.0.0",
        "target_host_release": "274bot 0.9.0 RC 1 (59e7565978)",
        "luau_api_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "total": len(records),
            "train": len(train_rows),
            "test": len(test_rows),
            "domains": len(DOMAINS),
            "by_difficulty": dict(sorted(difficulty_counts.items())),
        },
        "verification": {
            "verifier": "crates/script-luau/examples/verify_luau_corpus.rs (real mlua Luau sandbox + synthetic multi-tick seat settling)",
            "tier1_manifest_pass": ver_summary["tier1_manifest_pass"],
            "tier2_compile_pass": ver_summary["tier2_compile_pass"],
            "tier3_exec_pass": ver_summary["tier3_exec_pass"],
            "tier4_api_static_pass": ver_summary["tier4_api_static_pass"],
            "tier4_behavior_pass": ver_summary["tier4_behavior_pass"],
            "tier4_full_pass": ver_summary["tier4_full_pass"],
            "scripts_with_hallucinated_apis": ver_summary["scripts_with_hallucinated_apis"],
            "paint_scripts_count": sum(1 for r in receipts if r["paint_ops"] > 0),
        },
        "api_coverage": {
            "registered_members": coverage_matrix["api_members_total"],
            "covered_total": coverage_matrix["covered_total"],
            "covered_train": coverage_matrix["covered_train"],
            "covered_test": coverage_matrix["covered_test"],
            "uncovered_total": coverage_matrix["uncovered_total"],
        },
        "length_stats": {
            "lines": dist_stats([r["line_count"] for r in records]),
            "bytes": dist_stats([r["byte_count"] for r in records]),
            "olmoe_prompt_tokens": dist_stats([r["olmoe_prompt_tokens"] for r in records]),
            "olmoe_code_tokens": dist_stats([r["olmoe_code_tokens"] for r in records]),
            "olmoe_total_tokens": dist_stats([r["olmoe_total_tokens"] for r in records]),
        },
        "checksums_sha256": {
            "train.jsonl": sha256_file(DATA_ROOT / "train.jsonl"),
            "test.jsonl": sha256_file(DATA_ROOT / "test.jsonl"),
            "all.jsonl": sha256_file(DATA_ROOT / "all.jsonl"),
            "verification_receipts.jsonl": sha256_file(receipts_path),
            "api_coverage_matrix.json": sha256_file(DATA_ROOT / "api_coverage_matrix.json"),
        },
    }
    (DATA_ROOT / "dataset_card.json").write_text(
        json.dumps(card, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== DATASET ASSEMBLY SUMMARY ===")
    print(json.dumps(card, indent=2))
    failed = [r for r in receipts if not r["tier4_pass"]]
    if failed:
        print(f"\nFAILED SCRIPTS ({len(failed)}):")
        for f in failed[:15]:
            print(
                f"  - {f['id']}: t1={f['tier1_manifest_ok']} t2={f['tier2_compile_ok']} "
                f"t3={f['tier3_exec_ok']} t4api={f['tier4_api_static_ok']} t4beh={f['tier4_behavior_ok']} "
                f"m_err={f['manifest_error']} c_err={f['compile_error']} r_err={f['runtime_errors']} "
                f"hall={f['hallucinated_apis']} miss_api={f['missing_expected_apis']} miss_nat={f['missing_expected_natives']}"
            )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
