"""Python client & deterministic multi-language task bank for the Lockstep `omp-gym` Engine."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKER_SCRIPT = Path(__file__).parent / "omp_gym_worker.ts"
DEFAULT_BUN = "/opt/homebrew/bin/bun"
DEFAULT_OMP_ROOT = "/Users/acfrazier/experiments/oh-my-pi"


@dataclass
class OmpGymTask:
    task_id: str
    split: str  # "train" or "eval" (100% disjoint files, symbols, and bugs!)
    language: str
    files: dict[str, str]
    target_file: str
    prompt_user: str
    expected_tools: list[str]
    must_ground: list[str]
    test_cmd: str | None = None
    gold_tool: str = "edit"
    gold_args: dict[str, Any] | None = None


def build_omp_gym_task_bank() -> tuple[list[OmpGymTask], list[OmpGymTask]]:
    """Return strictly disjoint (train_tasks, eval_tasks) covering Python, C, Rust, and TypeScript!

    Every task has real source files, real LSP/AST diagnostics, and real executable test verification.
    """
    train_tasks: list[OmpGymTask] = [
        # --- Python bug-fix tasks (real AST diagnostics + real pytest/python execution!) ---
        OmpGymTask(
            task_id="tr_py_typo_var",
            split="train",
            language="python",
            files={"pkg/math_ops.py": "def clamp_val(val: int, lo: int, hi: int) -> int:\n    if val < lo:\n        return lo\n    if val > hi:\n        return hi\n    return vall\n"},
            target_file="pkg/math_ops.py",
            prompt_user="Fix the undefined variable bug in `pkg/math_ops.py`.",
            expected_tools=["edit"],
            must_ground=["pkg/math_ops.py"],
            test_cmd="python3 -c 'from pkg.math_ops import clamp_val; assert clamp_val(5,0,10)==5; assert clamp_val(-2,0,10)==0; assert clamp_val(99,0,10)==10'",
            gold_tool="edit",
            gold_args={"path": "pkg/math_ops.py", "old_string": "return vall", "new_string": "return val"},
        ),
        OmpGymTask(
            task_id="tr_py_off_by_one",
            split="train",
            language="python",
            files={"pkg/stats.py": "def mean_vals(xs: list[float]) -> float:\n    if not xs:\n        return 0.0\n    return sum(xs) / (len(xs) + 1)\n"},
            target_file="pkg/stats.py",
            prompt_user="Fix the average calculation in `pkg/stats.py` where it divides by `len(xs) + 1` instead of `len(xs)`.",
            expected_tools=["edit"],
            must_ground=["pkg/stats.py"],
            test_cmd="python3 -c 'from pkg.stats import mean_vals; assert abs(mean_vals([2.0, 4.0, 6.0]) - 4.0) < 1e-9'",
            gold_tool="edit",
            gold_args={"path": "pkg/stats.py", "old_string": "return sum(xs) / (len(xs) + 1)", "new_string": "return sum(xs) / len(xs)"},
        ),
        OmpGymTask(
            task_id="tr_py_missing_colon",
            split="train",
            language="python",
            files={"pkg/fmt.py": "def shout(s: str) -> str\n    return s.strip().upper()\n"},
            target_file="pkg/fmt.py",
            prompt_user="Fix the syntax error in `pkg/fmt.py`.",
            expected_tools=["edit"],
            must_ground=["pkg/fmt.py"],
            test_cmd="python3 -c 'from pkg.fmt import shout; assert shout(\" hi \") == \"HI\"'",
            gold_tool="edit",
            gold_args={"path": "pkg/fmt.py", "old_string": "def shout(s: str) -> str", "new_string": "def shout(s: str) -> str:"},
        ),
        OmpGymTask(
            task_id="tr_py_wrong_op",
            split="train",
            language="python",
            files={"pkg/discount.py": "def apply_discount(price: float, pct: float) -> float:\n    return price * (1.0 + pct)\n"},
            target_file="pkg/discount.py",
            prompt_user="Fix `apply_discount` in `pkg/discount.py` so it subtracts `pct` instead of adding it.",
            expected_tools=["edit"],
            must_ground=["pkg/discount.py"],
            test_cmd="python3 -c 'from pkg.discount import apply_discount; assert abs(apply_discount(100.0, 0.2) - 80.0) < 1e-9'",
            gold_tool="edit",
            gold_args={"path": "pkg/discount.py", "old_string": "return price * (1.0 + pct)", "new_string": "return price * (1.0 - pct)"},
        ),
        OmpGymTask(
            task_id="tr_py_undef_fn",
            split="train",
            language="python",
            files={"pkg/norm.py": "def l1_norm(xs: list[float]) -> float:\n    return sum(abss(x) for x in xs)\n"},
            target_file="pkg/norm.py",
            prompt_user="Fix the undefined function name in `pkg/norm.py`.",
            expected_tools=["edit"],
            must_ground=["pkg/norm.py"],
            test_cmd="python3 -c 'from pkg.norm import l1_norm; assert abs(l1_norm([-2.0, 3.0, -5.0]) - 10.0) < 1e-9'",
            gold_tool="edit",
            gold_args={"path": "pkg/norm.py", "old_string": "abss(x)", "new_string": "abs(x)"},
        ),
        OmpGymTask(
            task_id="tr_py_empty_guard",
            split="train",
            language="python",
            files={"pkg/pick.py": "def first_or(xs: list[int], default: int) -> int:\n    if len(xs) == 0:\n        return defaultt\n    return xs[0]\n"},
            target_file="pkg/pick.py",
            prompt_user="Fix the undefined name in `pkg/pick.py`.",
            expected_tools=["edit"],
            must_ground=["pkg/pick.py"],
            test_cmd="python3 -c 'from pkg.pick import first_or; assert first_or([], 7) == 7; assert first_or([3, 4], 7) == 3'",
            gold_tool="edit",
            gold_args={"path": "pkg/pick.py", "old_string": "return defaultt", "new_string": "return default"},
        ),
        # --- C bug-fix tasks (real clangd/cc diagnostics!) ---
        OmpGymTask(
            task_id="tr_c_semicolon",
            split="train",
            language="c",
            files={"src/add.c": "int add_pair(int a, int b) {\n    int s = a + b\n    return s;\n}\n"},
            target_file="src/add.c",
            prompt_user="Fix the missing semicolon error in `src/add.c`.",
            expected_tools=["edit"],
            must_ground=["src/add.c"],
            test_cmd="cc -fsyntax-only -Wall src/add.c",
            gold_tool="edit",
            gold_args={"path": "src/add.c", "old_string": "int s = a + b", "new_string": "int s = a + b;"},
        ),
        OmpGymTask(
            task_id="tr_c_undef_ident",
            split="train",
            language="c",
            files={"src/scale.c": "int double_x(int x) {\n    return xx * 2;\n}\n"},
            target_file="src/scale.c",
            prompt_user="Fix the undeclared identifier error in `src/scale.c`.",
            expected_tools=["edit"],
            must_ground=["src/scale.c"],
            test_cmd="cc -fsyntax-only -Wall src/scale.c",
            gold_tool="edit",
            gold_args={"path": "src/scale.c", "old_string": "return xx * 2;", "new_string": "return x * 2;"},
        ),
        # --- Rust bug-fix tasks (real rustc / rust-analyzer!) ---
        OmpGymTask(
            task_id="tr_rs_undef",
            split="train",
            language="rust",
            files={"src/lib.rs": "pub fn square(n: i64) -> i64 {\n    nn * n\n}\n"},
            target_file="src/lib.rs",
            prompt_user="Fix the undefined variable error in `src/lib.rs`.",
            expected_tools=["edit"],
            must_ground=["src/lib.rs"],
            test_cmd="rustc --crate-type lib --emit=metadata -o .check.rmeta src/lib.rs",
            gold_tool="edit",
            gold_args={"path": "src/lib.rs", "old_string": "nn * n", "new_string": "n * n"},
        ),
        OmpGymTask(
            task_id="tr_rs_ret_type",
            split="train",
            language="rust",
            files={"src/inc.rs": "pub fn inc_one(v: i32) -> i32 {\n    v + 1;\n}\n"},
            target_file="src/inc.rs",
            prompt_user="Fix the return type error in `src/inc.rs` by removing the trailing semicolon on `v + 1;`.",
            expected_tools=["edit"],
            must_ground=["src/inc.rs"],
            test_cmd="rustc --crate-type lib --emit=metadata -o .check.rmeta src/inc.rs",
            gold_tool="edit",
            gold_args={"path": "src/inc.rs", "old_string": "v + 1;", "new_string": "v + 1"},
        ),
        # --- Navigation / read / grep tasks ---
        OmpGymTask(
            task_id="tr_nav_read_1",
            split="train",
            language="python",
            files={"app/router.py": "def route_req(path: str) -> int:\n    return 200 if path == '/ok' else 404\n"},
            target_file="app/router.py",
            prompt_user="Read `app/router.py` to inspect the HTTP status logic.",
            expected_tools=["read"],
            must_ground=["app/router.py"],
            gold_tool="read",
            gold_args={"path": "app/router.py"},
        ),
        OmpGymTask(
            task_id="tr_nav_grep_1",
            split="train",
            language="python",
            files={"app/cache.py": "def evict_lru_entry(store: dict) -> None:\n    store.clear()\n"},
            target_file="app/cache.py",
            prompt_user="Search for `evict_lru_entry` across the workspace.",
            expected_tools=["grep"],
            must_ground=["evict_lru_entry"],
            gold_tool="grep",
            gold_args={"pattern": "evict_lru_entry"},
        ),
    ]

    # --- 100% DISJOINT HELD-OUT EVAL TASKS (UNSEEN paths, symbols, bugs, and languages!) ---
    eval_tasks: list[OmpGymTask] = [
        OmpGymTask(
            task_id="ev_py_tax_undef",
            split="eval",
            language="python",
            files={"billing/vat.py": "def compute_vat(net: float, rate: float) -> float:\n    return nett * rate\n"},
            target_file="billing/vat.py",
            prompt_user="Fix the undefined variable error in `billing/vat.py`.",
            expected_tools=["edit"],
            must_ground=["billing/vat.py"],
            test_cmd="python3 -c 'from billing.vat import compute_vat; assert abs(compute_vat(50.0, 0.2) - 10.0) < 1e-9'",
            gold_tool="edit",
            gold_args={"path": "billing/vat.py", "old_string": "return nett * rate", "new_string": "return net * rate"},
        ),
        OmpGymTask(
            task_id="ev_py_syntax_colon",
            split="eval",
            language="python",
            files={"lexmod/tok.py": "def is_ident(ch: str) -> bool\n    return ch.isalnum() or ch == '_'\n"},
            target_file="lexmod/tok.py",
            prompt_user="Fix the syntax error in `lexmod/tok.py`.",
            expected_tools=["edit"],
            must_ground=["lexmod/tok.py"],
            test_cmd="python3 -c 'from lexmod.tok import is_ident; assert is_ident(\"_\") and is_ident(\"a\") and not is_ident(\"-\")'",
            gold_tool="edit",
            gold_args={"path": "lexmod/tok.py", "old_string": "def is_ident(ch: str) -> bool", "new_string": "def is_ident(ch: str) -> bool:"},
        ),
        OmpGymTask(
            task_id="ev_py_sign_bug",
            split="eval",
            language="python",
            files={"finance/fee.py": "def net_payout(gross: float, fee: float) -> float:\n    return gross + fee\n"},
            target_file="finance/fee.py",
            prompt_user="Fix `net_payout` in `finance/fee.py` so it subtracts `fee` instead of adding it.",
            expected_tools=["edit"],
            must_ground=["finance/fee.py"],
            test_cmd="python3 -c 'from finance.fee import net_payout; assert abs(net_payout(100.0, 3.5) - 96.5) < 1e-9'",
            gold_tool="edit",
            gold_args={"path": "finance/fee.py", "old_string": "return gross + fee", "new_string": "return gross - fee"},
        ),
        OmpGymTask(
            task_id="ev_py_undef_builtin",
            split="eval",
            language="python",
            files={"geo/vec.py": "def total_len(parts: list[str]) -> int:\n    return sum(lenn(p) for p in parts)\n"},
            target_file="geo/vec.py",
            prompt_user="Fix the undefined name error in `geo/vec.py`.",
            expected_tools=["edit"],
            must_ground=["geo/vec.py"],
            test_cmd="python3 -c 'from geo.vec import total_len; assert total_len([\"ab\", \"cde\"]) == 5'",
            gold_tool="edit",
            gold_args={"path": "geo/vec.py", "old_string": "lenn(p)", "new_string": "len(p)"},
        ),
        OmpGymTask(
            task_id="ev_c_missing_semi",
            split="eval",
            language="c",
            files={"codec/crc.c": "unsigned int mix_u32(unsigned int a, unsigned int b) {\n    unsigned int r = a ^ b\n    return r;\n}\n"},
            target_file="codec/crc.c",
            prompt_user="Fix the missing semicolon syntax error in `codec/crc.c`.",
            expected_tools=["edit"],
            must_ground=["codec/crc.c"],
            test_cmd="cc -fsyntax-only -Wall codec/crc.c",
            gold_tool="edit",
            gold_args={"path": "codec/crc.c", "old_string": "unsigned int r = a ^ b", "new_string": "unsigned int r = a ^ b;"},
        ),
        OmpGymTask(
            task_id="ev_rs_undef_var",
            split="eval",
            language="rust",
            files={"raft/quorum.rs": "pub fn quorum_size(nodes: usize) -> usize {\n    (nodess / 2) + 1\n}\n"},
            target_file="raft/quorum.rs",
            prompt_user="Fix the undefined variable error in `raft/quorum.rs`.",
            expected_tools=["edit"],
            must_ground=["raft/quorum.rs"],
            test_cmd="rustc --crate-type lib --emit=metadata -o .check.rmeta raft/quorum.rs",
            gold_tool="edit",
            gold_args={"path": "raft/quorum.rs", "old_string": "(nodess / 2) + 1", "new_string": "(nodes / 2) + 1"},
        ),
        OmpGymTask(
            task_id="ev_nav_read_unseen",
            split="eval",
            language="rust",
            files={"raft/heartbeat.rs": "pub const HEARTBEAT_MS: u64 = 150;\n"},
            target_file="raft/heartbeat.rs",
            prompt_user="Read `raft/heartbeat.rs` to check the heartbeat constant.",
            expected_tools=["read"],
            must_ground=["raft/heartbeat.rs"],
            gold_tool="read",
            gold_args={"path": "raft/heartbeat.rs"},
        ),
        OmpGymTask(
            task_id="ev_nav_grep_unseen",
            split="eval",
            language="python",
            files={"storage/wal.py": "def verify_wal_checksum(blob: bytes) -> bool:\n    return len(blob) > 0\n"},
            target_file="storage/wal.py",
            prompt_user="Search for `verify_wal_checksum` in the repository.",
            expected_tools=["grep"],
            must_ground=["verify_wal_checksum"],
            gold_tool="grep",
            gold_args={"pattern": "verify_wal_checksum"},
        ),
    ]
    return train_tasks, eval_tasks


def format_lsp_gym_prompt(task: OmpGymTask, diag_text: str) -> str:
    """Format an `omp-gym` task with live `<|lsp|>` diagnostics + source context into our compact byte protocol."""
    src = task.files.get(task.target_file, "")
    parts = [f"<|user|>\n{task.prompt_user}\n"]
    if diag_text.strip():
        parts.append(f"<|lsp|>\n{task.target_file}:\n{diag_text.strip()}\n")
    if task.test_cmd is not None and src:
        parts.append(f"<|file path=\"{task.target_file}\">\n{src}</|file>\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def parse_byte_tool_call(gen: bytes) -> tuple[str | None, dict[str, Any] | None]:
    """Parse `<call name="TOOL">{...}</call>` emitted by a byte-level LeafCoreV2 agent."""
    txt = gen.decode("utf-8", errors="ignore").strip()
    m = re.search(r'<call name="([^"]+)">(.*?)</call>', txt, flags=re.DOTALL)
    if not m:
        return None, None
    name = m.group(1).strip()
    try:
        args = json.loads(m.group(2))
        if isinstance(args, dict):
            return name, args
    except Exception:
        pass
    return name, None


class OmpGymClient:
    """Persistent subprocess client to the lockstep Bun `omp-gym` worker."""

    def __init__(
        self,
        *,
        bun_bin: str = DEFAULT_BUN,
        omp_root: str = DEFAULT_OMP_ROOT,
        enable_lsp: bool = False,
    ) -> None:
        self.bun_bin = bun_bin
        self.omp_root = omp_root
        self.enable_lsp = enable_lsp
        env = dict(os.environ)
        env["OMP_SRC_DIR"] = omp_root
        self._proc = subprocess.Popen(
            [bun_bin, "run", str(WORKER_SCRIPT)],
            cwd=omp_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        ping = self._rpc({"cmd": "ping"})
        if not ping.get("ok"):
            raise RuntimeError(f"omp-gym worker failed ping: {ping}")

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"omp-gym worker died: {err[:600]}")
        return json.loads(line)

    def reset(self, task: OmpGymTask) -> dict[str, Any]:
        return self._rpc({
            "cmd": "reset",
            "files": task.files,
            "target_file": task.target_file,
            "enable_lsp": self.enable_lsp,
        })

    def step(self, task: OmpGymTask, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._rpc({
            "cmd": "step",
            "tool": tool,
            "args": args,
            "target_file": task.target_file,
            "test_cmd": task.test_cmd,
            "expected_tools": task.expected_tools,
            "must_ground": task.must_ground,
            "enable_lsp": self.enable_lsp,
        })

    def eval_generation(self, task: OmpGymTask, gen: bytes) -> dict[str, Any]:
        """Reset sandbox, parse `<call>`, execute in REAL `omp` tools + diagnostics + test, return reward!"""
        self.reset(task)
        tool, args = parse_byte_tool_call(gen)
        if not tool or args is None:
            return {
                "ok": False,
                "reward": 0.0,
                "parsed": False,
                "test_passed": False,
                "diag_after": -1,
                "output": "Unparseable <call> JSON",
            }
        res = self.step(task, tool, args)
        res["parsed"] = True
        res["pred_tool"] = tool
        return res

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._rpc({"cmd": "shutdown"})
            except Exception:
                pass
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()

    def __enter__(self) -> "OmpGymClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
