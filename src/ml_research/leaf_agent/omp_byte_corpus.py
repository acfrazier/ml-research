"""Byte-level real multi-turn `omp` general-coding trajectory corpus loader (strictly read-only).

Formats real multi-turn `omp/19.8.6` coding trajectories (`qwen4-omp-main/data/main_v1/` +
`inkling-omp-lora/data/run2/train.jsonl`) into a crisp, compact ReAct/tool-call byte stream:
    <|user|>...
    <|assistant|><call name="read">{"path": "...", "i": "..."}</call>
    <|tool|>...
    <|assistant|>...

Critically tracks exact byte-level assistant-turn masks so we can train and evaluate:
  1. Overall byte BPC (bits-per-byte) on strictly held-out `validation.jsonl` (0% session leak!)
  2. Assistant-turn & tool-call byte BPC specifically (measuring actual leaf-agent capability!)
  3. 8x context-length extrapolation (train on L=512 bytes, evaluate on L=512, 1024, 2048, 4096!)
  4. Live held-out tool-call schema validation (valid `<call name="...">JSON</call>`, valid tool
     names, valid JSON arguments, and exact path/symbol grounding checks!).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np

QWEN4_OMP_TRAIN = Path("/Volumes/dev-scratch/qwen4-omp-main/data/main_v1/train.jsonl")
QWEN4_OMP_VAL = Path("/Volumes/dev-scratch/qwen4-omp-main/data/main_v1/validation.jsonl")
MISTRAL_V3_WORKER_TRAIN = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/v3_worker/train.jsonl")
MISTRAL_V3_WORKER_VAL = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/v3_worker/validation.jsonl")
MISTRAL_V2_POLISH_TRAIN = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/v2_polish/train.jsonl")
MISTRAL_HARVESTED_TRAIN = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/harvested/train.jsonl")
MISTRAL_WOLFIESCH_TRAIN = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/wolfiesch/train.jsonl")
MISTRAL_WOLFIESCH_VAL = Path("/Volumes/dev-scratch/mistral5-omp-lora/data/wolfiesch/validation.jsonl")
INKLING_OMP_RUN2 = Path("/Volumes/dev-scratch/inkling-omp-lora/data/run2/train.jsonl")
INKLING_OMP_FULL = Path("/Volumes/dev-scratch/inkling-omp-lora/data/full/train.jsonl")

DEFAULT_TRAIN_PATHS = (
    MISTRAL_V3_WORKER_TRAIN,
    QWEN4_OMP_TRAIN,
    MISTRAL_WOLFIESCH_TRAIN,
    MISTRAL_V2_POLISH_TRAIN,
    MISTRAL_HARVESTED_TRAIN,
    INKLING_OMP_RUN2,
    INKLING_OMP_FULL,
)
DEFAULT_VAL_PATHS = (
    MISTRAL_V3_WORKER_VAL,
    QWEN4_OMP_VAL,
    MISTRAL_WOLFIESCH_VAL,
)

KNOWN_OMP_TOOLS = frozenset({
    "read", "edit", "write", "bash", "grep", "glob", "find",
    "eval", "task", "wait", "todo", "web_search", "context_notes", "new_context",
})

# Stage 13A: Refusal-slop regex detector (strips boilerplate RLHF refusals strictly from train splits!)
REFUSAL_SLOP_RE = re.compile(
    r"(?i)(?:as an ai(?: language model)?|i cannot fulfill|i'm sorry,? but i cannot|"
    r"i apologize,? but i (?:cannot|can't)|against my (?:ethical|safety) guidelines|"
    r"i am unable to assist with that|my programming prevents me)"
)


def is_refusal_slop_trajectory(row: dict) -> bool:
    """Return True if any assistant turn in the trajectory contains RLHF refusal boilerplate."""
    for m in (row.get("messages") or []):
        if m.get("role") == "assistant":
            txt = str(m.get("content") or "")
            if REFUSAL_SLOP_RE.search(txt):
                return True
    return False


def trajectory_complexity_score(row: dict, raw_bytes: bytes) -> float:
    """Estimate trajectory difficulty for Basic -> Hard pre-crystallization curriculum (Exp 1 Variant A).

    Lower score = cleaner, shorter single-tool / basic coding turns; higher score = deep multi-turn,
    multi-tool, long-context debugging & patching trajectories.
    """
    msgs = row.get("messages") or []
    n_turns = sum(1 for m in msgs if m.get("role") == "assistant")
    n_tools = sum(len(m.get("tool_calls") or []) for m in msgs if m.get("role") == "assistant")
    has_patch = 1.0 if (b"*** Begin Patch" in raw_bytes or b'"edit"' in raw_bytes) else 0.0
    return float(len(raw_bytes)) / 1000.0 + 2.0 * n_turns + 1.5 * n_tools + 4.0 * has_patch


def _truncate_text(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    head = max_chars // 2
    tail = max_chars - head - 16
    return s[:head] + "\n...[trunc]...\n" + s[-tail:]


def format_omp_trajectory_to_bytes(
    row: dict,
    *,
    max_tool_result_chars: int = 1200,
    max_user_chars: int = 1200,
    include_system: bool = False,
) -> tuple[bytes, np.ndarray]:
    """Serialize one multi-turn `omp` trajectory into compact UTF-8 bytes + uint8 assistant mask.

    Skips the 12KB static system prompt by default so the byte stream is 100% high-signal
    multi-turn coding dialogue + tool calls + tool results!
    """
    msgs = row.get("messages") or []
    parts: list[bytes] = []
    masks: list[np.ndarray] = []

    def _append(txt: str, is_asst: bool) -> None:
        b = txt.encode("utf-8", errors="ignore")
        if not b:
            return
        parts.append(b)
        masks.append(np.full(len(b), 1 if is_asst else 0, dtype=np.uint8))

    for m in msgs:
        role = m.get("role", "")
        if role == "system" and not include_system:
            continue
        content = str(m.get("content") or "").strip()
        if role == "user":
            _append(f"<|user|>\n{_truncate_text(content, max_user_chars)}\n", False)
        elif role == "tool":
            _append(f"<|tool|>\n{_truncate_text(content, max_tool_result_chars)}\n", False)
        elif role == "assistant":
            # Mask out raw <thinking> summaries (per our Run-1/Run-2 finding!)
            clean_c = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            clean_c = re.sub(r"<thinking>.*?</thinking>", "", clean_c, flags=re.DOTALL).strip()
            _append("<|assistant|>\n", False)
            asst_chunks: list[str] = []
            if clean_c:
                asst_chunks.append(_truncate_text(clean_c, 1600))
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function") or tc
                name = str(fn.get("name") or "")
                args = fn.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                asst_chunks.append(f'<call name="{name}">{args}</call>')
            if asst_chunks:
                _append("\n".join(asst_chunks) + "\n", True)

    if not parts:
        return b"", np.zeros(0, dtype=np.uint8)
    raw = b"".join(parts)
    mask = np.concatenate(masks)
    return raw, mask


def _row_dedup_keys(row: dict) -> set[str]:
    meta = row.get("meta") or {}
    keys: set[str] = set()
    for k in ("session_group", "id", "task"):
        v = meta.get(k)
        if v:
            keys.add(f"{k}:{v}")
    return keys


def collect_dedup_keys(paths: Iterable[Path]) -> set[str]:
    """Collect session_group/id/task keys from validation files to guarantee 0% train/val leak."""
    out: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                out.update(_row_dedup_keys(json.loads(line)))
    return out


def load_omp_byte_corpus(
    paths: Iterable[Path],
    *,
    exclude_keys: set[str] | None = None,
    max_rows_per_file: int | None = None,
    max_total_bytes: int | None = None,
    max_probes: int = 64,
    strip_refusal_slop: bool = False,
    sort_by_difficulty: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[bytes, bytes]], dict]:
    """Load flat uint8 byte stream + uint8 assistant mask + (prompt, target) tool-call probes."""
    records: list[tuple[float, np.ndarray, np.ndarray]] = []
    tool_probes: list[tuple[bytes, bytes]] = []
    seen_keys: set[str] = set()
    total_b = 0
    rows_kept = 0
    rows_skipped_leak = 0
    rows_skipped_refusal = 0

    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for row_i, line in enumerate(f):
                if max_rows_per_file is not None and row_i >= max_rows_per_file:
                    break
                row = json.loads(line)
                rkeys = _row_dedup_keys(row)
                if exclude_keys and (rkeys & exclude_keys):
                    rows_skipped_leak += 1
                    continue
                if rkeys and (rkeys & seen_keys):
                    continue
                seen_keys.update(rkeys)

                if strip_refusal_slop and is_refusal_slop_trajectory(row):
                    rows_skipped_refusal += 1
                    continue

                raw, mask = format_omp_trajectory_to_bytes(row)
                if len(raw) < 64:
                    continue
                # Extract clean tool-call turn probes per trajectory for live eval
                if len(tool_probes) < max_probes:
                    marker = b'<|assistant|>\n<call name="'
                    pos = raw.find(marker)
                    if pos > 120:
                        end = raw.find(b"</call>", pos)
                        if end != -1 and (end - pos) < 320:
                            prompt_b = raw[max(0, pos - 768) : pos + len(b"<|assistant|>\n")]
                            target_b = raw[pos + len(b"<|assistant|>\n") : end + len(b"</call>")]
                            tool_probes.append((prompt_b, target_b))
                arr = np.frombuffer(raw, dtype=np.uint8)
                diff_score = trajectory_complexity_score(row, raw) if sort_by_difficulty else 0.0
                records.append((diff_score, arr, mask))
                total_b += len(arr)
                rows_kept += 1
                if max_total_bytes is not None and total_b >= max_total_bytes:
                    break
        if max_total_bytes is not None and total_b >= max_total_bytes:
            break

    if not records:
        raise FileNotFoundError(f"No readable omp JSONL trajectories found in {list(paths)}")
    if sort_by_difficulty:
        records.sort(key=lambda r: r[0])
    stream_parts = [r[1] for r in records]
    mask_parts = [r[2] for r in records]
    stats = {
        "rows_kept": rows_kept,
        "rows_skipped_leak": rows_skipped_leak,
        "rows_skipped_refusal": rows_skipped_refusal,
        "total_bytes": total_b,
        "asst_bytes": int(sum(int(m.sum()) for m in mask_parts)),
        "n_probes": len(tool_probes),
        "sorted_by_difficulty": sort_by_difficulty,
    }
    return np.concatenate(stream_parts), np.concatenate(mask_parts), tool_probes, stats


def score_generated_tool_call(gen: bytes, target: bytes) -> dict:
    """Evaluate byte-level generated ReAct/omp tool call against schema & ground-truth target."""
    g_txt = gen.decode("utf-8", errors="ignore").strip()
    t_txt = target.decode("utf-8", errors="ignore").strip()

    m_t = re.search(r'<call name="([^"]+)">(.*?)</call>', t_txt, flags=re.DOTALL)
    t_name = m_t.group(1) if m_t else ""
    try:
        t_args = json.loads(m_t.group(2)) if m_t else {}
    except Exception:
        t_args = {}

    m_g = re.search(r'<call name="([^"]+)">(.*?)</call>', g_txt, flags=re.DOTALL)
    if not m_g:
        return {
            "tag_valid": False,
            "known_tool": False,
            "json_valid": False,
            "tool_match": False,
            "arg_key_jaccard": 0.0,
            "pred_tool": "",
            "true_tool": t_name,
        }
    g_name = m_g.group(1)
    json_ok = False
    g_args: dict = {}
    try:
        parsed = json.loads(m_g.group(2))
        if isinstance(parsed, dict):
            json_ok = True
            g_args = parsed
    except Exception:
        json_ok = False

    if isinstance(t_args, dict) and g_args:
        tk, gk = set(t_args.keys()), set(g_args.keys())
        jacc = len(tk & gk) / float(len(tk | gk)) if (tk | gk) else 0.0
    else:
        jacc = 0.0

    return {
        "tag_valid": True,
        "known_tool": g_name in KNOWN_OMP_TOOLS,
        "json_valid": json_ok,
        "tool_match": (g_name == t_name and bool(t_name)),
        "arg_key_jaccard": round(jacc, 4),
        "pred_tool": g_name,
        "true_tool": t_name,
    }


# Stage 14: Strictly Out-of-Distribution (OOD) Generalized Coding Leaf Suite (`OOD-Leaf-16`).
# Every repo, filename, symbol, and error message below NEVER appears in any omp training file!
# Tests TRUE generalization: valid JSON schema, right tool choice, AND exact verbatim grounding
# of unseen OOD filenames/symbols/commands copied from the user or prior tool output!
OOD_LEAF_16_PROBES: list[dict] = [
    {
        "id": "ood01_read_py",
        "prompt": "<|user|>\nPlease read `billing_service/tax_calc.py` to inspect how VAT rounding is implemented.\n<|assistant|>\n",
        "expected_tools": ["read", "bash"],
        "must_ground": ["billing_service/tax_calc.py"],
    },
    {
        "id": "ood02_read_rs",
        "prompt": "<|user|>\nInspect `src/raft/election.rs` lines 1 to 120 and check the heartbeat timeout.\n<|assistant|>\n",
        "expected_tools": ["read", "bash"],
        "must_ground": ["src/raft/election.rs"],
    },
    {
        "id": "ood03_read_tsx",
        "prompt": "<|user|>\nOpen `web/components/SparklineChart.tsx` so we can see why tooltips clip on mobile.\n<|assistant|>\n",
        "expected_tools": ["read", "bash"],
        "must_ground": ["web/components/SparklineChart.tsx"],
    },
    {
        "id": "ood04_read_go",
        "prompt": "<|user|>\nRead `pkg/scheduler/backoff.go` to check the jitter formula.\n<|assistant|>\n",
        "expected_tools": ["read", "bash"],
        "must_ground": ["pkg/scheduler/backoff.go"],
    },
    {
        "id": "ood05_grep_sym_py",
        "prompt": "<|user|>\nSearch the codebase for `rebalance_shard_ring` so we can find all callers.\n<|assistant|>\n",
        "expected_tools": ["grep", "bash"],
        "must_ground": ["rebalance_shard_ring"],
    },
    {
        "id": "ood06_grep_sym_rs",
        "prompt": "<|user|>\nFind where `WalSegmentHeader` is defined across `crates/storage`.\n<|assistant|>\n",
        "expected_tools": ["grep", "bash"],
        "must_ground": ["WalSegmentHeader"],
    },
    {
        "id": "ood07_grep_sym_ts",
        "prompt": "<|user|>\nGrep for `parseInvoiceDate` in `frontend/src`.\n<|assistant|>\n",
        "expected_tools": ["grep", "bash"],
        "must_ground": ["parseInvoiceDate"],
    },
    {
        "id": "ood08_grep_err_c",
        "prompt": "<|user|>\nSearch for `ERR_CHECKSUM_MISMATCH` in the C codec directory.\n<|assistant|>\n",
        "expected_tools": ["grep", "bash"],
        "must_ground": ["ERR_CHECKSUM_MISMATCH"],
    },
    {
        "id": "ood09_bash_pytest",
        "prompt": "<|user|>\nRun `pytest tests/test_lexer_unicode.py` and show me the failing test output.\n<|assistant|>\n",
        "expected_tools": ["bash"],
        "must_ground": ["test_lexer_unicode.py"],
    },
    {
        "id": "ood10_bash_cargo",
        "prompt": "<|user|>\nRun `cargo test -p kvstore_wal` to see if the compaction tests pass.\n<|assistant|>\n",
        "expected_tools": ["bash"],
        "must_ground": ["kvstore_wal"],
    },
    {
        "id": "ood11_bash_git",
        "prompt": "<|user|>\nCheck `git status` and `git diff --stat` in the current repo.\n<|assistant|>\n",
        "expected_tools": ["bash"],
        "must_ground": ["git"],
    },
    {
        "id": "ood12_bash_npm",
        "prompt": "<|user|>\nRun `npm test -- src/formatCurrency.test.ts` to reproduce the rounding bug.\n<|assistant|>\n",
        "expected_tools": ["bash"],
        "must_ground": ["formatCurrency.test.ts"],
    },
    {
        "id": "ood13_multiturn_traceback",
        "prompt": (
            "<|user|>\nFix the failing unit test.\n"
            "<|assistant|>\n<call name=\"bash\">{\"command\": \"pytest tests/test_ringbuf.py\"}</call>\n"
            "<|tool|>\nFAILED tests/test_ringbuf.py::test_wraparound\n"
            "File \"lib/ringbuf/cursor.py\", line 47, in advance\n"
            "IndexError: buffer index out of range\n"
            "<|assistant|>\n"
        ),
        "expected_tools": ["read", "edit", "bash"],
        "must_ground": ["cursor.py"],
    },
    {
        "id": "ood14_multiturn_rust_err",
        "prompt": (
            "<|user|>\nCompile the crate and inspect any error.\n"
            "<|assistant|>\n<call name=\"bash\">{\"command\": \"cargo check\"}</call>\n"
            "<|tool|>\nerror[E0382]: borrow of moved value: `frame`\n"
            " --> src/codec/decoder.rs:88:14\n"
            "<|assistant|>\n"
        ),
        "expected_tools": ["read", "edit", "bash"],
        "must_ground": ["decoder.rs"],
    },
    {
        "id": "ood15_multiturn_grep_to_read",
        "prompt": (
            "<|user|>\nFind where `compute_crc32c` is implemented and read it.\n"
            "<|assistant|>\n<call name=\"grep\">{\"pattern\": \"compute_crc32c\"}</call>\n"
            "<|tool|>\ncore/hash/crc32c_fast.py:19:def compute_crc32c(buf: bytes) -> int:\n"
            "<|assistant|>\n"
        ),
        "expected_tools": ["read", "bash"],
        "must_ground": ["crc32c_fast.py"],
    },
    {
        "id": "ood16_find_files",
        "prompt": "<|user|>\nList all `.sql` migration files under `db/migrations/`.\n<|assistant|>\n",
        "expected_tools": ["find", "glob", "bash"],
        "must_ground": ["db/migrations"],
    },
]


def score_ood_leaf_probe(gen: bytes, probe: dict) -> dict:
    """Score a generated tool call on an unseen OOD-Leaf-16 task (schema + tool + verbatim grounding)."""
    g_txt = gen.decode("utf-8", errors="ignore").strip()
    m_g = re.search(r'<call name="([^"]+)">(.*?)</call>', g_txt, flags=re.DOTALL)
    if not m_g:
        return {
            "id": probe["id"],
            "tag_valid": False,
            "json_valid": False,
            "tool_ok": False,
            "grounded": False,
            "pass_full": False,
            "pred": g_txt[:180],
        }
    g_name = m_g.group(1)
    args_raw = m_g.group(2)
    json_ok = False
    try:
        parsed = json.loads(args_raw)
        json_ok = isinstance(parsed, dict)
    except Exception:
        json_ok = False

    tool_ok = g_name in probe["expected_tools"]
    grounded = all(tok in args_raw for tok in probe["must_ground"])
    return {
        "id": probe["id"],
        "tag_valid": True,
        "json_valid": json_ok,
        "tool_ok": tool_ok,
        "grounded": grounded,
        "pass_full": bool(json_ok and tool_ok and grounded),
        "pred": g_txt[:180],
    }
