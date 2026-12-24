"""Open-Vocabulary Procedural `<|lsp|>` Grounded Coding Episode Factory (Forces True Induction/Copy Heads!).

Stage 14 Round-1 Diagnosis:
  Using a closed 24-word directory/module/variable vocabulary let a 1.19M + 8 MiB Engram model
  memorize `"vector/split.py"` and `"nexus/split.py"` faster than ALiBi induction heads could form
  (yielding 13/16 valid JSON & exact bug-class recognition, but 0/16 OOD path grounding!).

Fix (Open-Vocabulary Anti-Memorization Curriculum):
  Every episode synthesizes fresh, pronounceable multi-syllable random directory names, module names,
  variable names, function names, and CamelCase/SNAKE_CASE symbols from >10^9 combinations so
  memorization is mathematically impossible — forcing ALiBi attention + EpisodicCopyRadar to form
  genuine byte-level induction/copy circuits that generalize to 100% unseen repositories & bugs!
"""

from __future__ import annotations

import json
import numpy as np

from ml_research.leaf_agent.omp_byte_corpus import OOD_LEAF_16_PROBES
from ml_research.omp_gym.client import build_omp_gym_task_bank

_ONSETS = (
    "b", "br", "c", "ch", "cr", "d", "dr", "f", "fl", "fr", "g", "gr", "h", "j", "k",
    "l", "m", "n", "p", "pl", "pr", "q", "r", "s", "sc", "sh", "sk", "sl", "sm", "sn",
    "sp", "st", "t", "tr", "v", "w", "z",
)
_VOWELS = ("a", "e", "i", "o", "u", "ai", "ea", "io", "ou")
_CODAS = ("", "b", "c", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "x", "z", "nd", "nt", "rk", "st", "lt", "mp", "ss", "ll", "ff", "es", "ts")


def _rand_word(rng: np.random.Generator, n_syl: int = 2) -> str:
    parts = []
    for _ in range(n_syl):
        parts.append(_ONSETS[int(rng.integers(len(_ONSETS)))])
        parts.append(_VOWELS[int(rng.integers(len(_VOWELS)))])
        parts.append(_CODAS[int(rng.integers(len(_CODAS)))])
    return "".join(parts)


def _rand_ident(rng: np.random.Generator, style: str = "snake") -> str:
    if style == "snake":
        n = int(rng.integers(1, 3))
        w = "_".join(_rand_word(rng, int(rng.integers(1, 3))) for _ in range(n))
        return w[:16]
    if style == "camel":
        return "".join(_rand_word(rng, 1).capitalize() for _ in range(int(rng.integers(2, 4))))
    if style == "upper":
        return "ERR_" + "_".join(_rand_word(rng, 1).upper() for _ in range(2))
    return _rand_word(rng, 1)[:8]


def _rand_path(rng: np.random.Generator, ext: str) -> str:
    depth = int(rng.integers(1, 3))
    dirs = [_rand_ident(rng, "snake")[:10] for _ in range(depth)]
    fname = _rand_ident(rng, "snake")[:12]
    return "/".join(dirs + [f"{fname}.{ext}"])


def _eval_forbidden_tokens() -> set[str]:
    _, eval_tasks = build_omp_gym_task_bank()
    forb: set[str] = set()
    for t in eval_tasks:
        forb.add(t.target_file)
        forb.update(t.must_ground)
    for p in OOD_LEAF_16_PROBES:
        forb.update(p["must_ground"])
    return forb


def _make_py_undef_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "py")
    fn = _rand_ident(rng, "snake")
    v1 = _rand_ident(rng, "short")
    v2 = _rand_ident(rng, "short")
    if v2 == v1:
        v2 = v2 + "2"
    bad_v = v1 + v1[-1]
    op = ("*", "+", "-")[int(rng.integers(3))]
    src = f"def {fn}({v1}: float, {v2}: float) -> float:\n    return {bad_v} {op} {v2}\n"
    diag = f"error[L2]: undefined name '{bad_v}'"
    prompt = (
        f"<|user|>\nFix the undefined variable error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": f"return {bad_v} {op} {v2}", "new_string": f"return {v1} {op} {v2}"}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_py_colon_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "py")
    fn = _rand_ident(rng, "snake")
    v = _rand_ident(rng, "short")
    ret_t = ("int", "float", "bool", "str")[int(rng.integers(4))]
    body = {
        "int": f"return {v} + 1",
        "float": f"return {v} * 0.5",
        "bool": f"return {v}.isalnum() or {v} == '_'",
        "str": f"return {v}.strip()",
    }[ret_t]
    arg_t = "str" if ret_t == "bool" else ret_t
    header_bad = f"def {fn}({v}: {arg_t}) -> {ret_t}"
    src = f"{header_bad}\n    {body}\n"
    diag = "error[L1]: SyntaxError: expected ':'"
    prompt = (
        f"<|user|>\nFix the syntax error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": header_bad, "new_string": header_bad + ":"}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_py_sign_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "py")
    fn = _rand_ident(rng, "snake")
    v1 = _rand_ident(rng, "short")
    v2 = _rand_ident(rng, "short")
    if v2 == v1:
        v2 = v2 + "2"
    flip = int(rng.integers(2))
    bad_op, good_op, verb, other = ("+", "-", "subtracts", "adding") if flip == 0 else ("-", "+", "adds", "subtracting")
    src = f"def {fn}({v1}: float, {v2}: float) -> float:\n    return {v1} {bad_op} {v2}\n"
    prompt = (
        f"<|user|>\nFix `{fn}` in `{path}` so it {verb} `{v2}` instead of {other} it.\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": f"return {v1} {bad_op} {v2}", "new_string": f"return {v1} {good_op} {v2}"}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_py_builtin_typo_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "py")
    fn = _rand_ident(rng, "snake")
    v = _rand_ident(rng, "short")
    item = _rand_ident(rng, "short")[:3]
    pairs = [("lenn", "len"), ("abss", "abs"), ("minn", "min"), ("maxx", "max"), ("summ", "sum")]
    bad_b, good_b = pairs[int(rng.integers(len(pairs)))]
    if int(rng.integers(2)) == 0:
        expr_bad, expr_good = f"{bad_b}({item})", f"{good_b}({item})"
        src = f"def {fn}({v}: list[str]) -> int:\n    return sum({expr_bad} for {item} in {v})\n"
    else:
        expr_bad, expr_good = f"{bad_b}({v})", f"{good_b}({v})"
        src = f"def {fn}({v}: list) -> int:\n    return {expr_bad}\n"
    diag = f"error[L2]: undefined name '{bad_b}'"
    prompt = (
        f"<|user|>\nFix the undefined name error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": expr_bad, "new_string": expr_good}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_c_semi_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "c")
    fn = _rand_ident(rng, "snake")
    short_c = ("a", "b", "c", "k", "m", "n", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y")
    if int(rng.integers(2)) == 0:
        v1 = short_c[int(rng.integers(len(short_c)))]
        v2 = short_c[int(rng.integers(len(short_c)))]
        rvar = short_c[int(rng.integers(len(short_c)))]
    else:
        v1 = _rand_ident(rng, "short")[:4]
        v2 = _rand_ident(rng, "short")[:4]
        rvar = _rand_ident(rng, "short")[:3]
    if v2 == v1:
        v2 = v2 + "2"
    if rvar in (v1, v2):
        rvar = "res"
    op = ("+", "-", "^", "*", "|", "&")[int(rng.integers(6))]
    ctype = ("int", "unsigned int", "long", "unsigned long")[int(rng.integers(4))]
    bad_line = f"{ctype} {rvar} = {v1} {op} {v2}"
    src = f"{ctype} {fn}({ctype} {v1}, {ctype} {v2}) {{\n    {bad_line}\n    return {rvar};\n}}\n"
    col = 5 + len(bad_line)
    if int(rng.integers(4)) != 0:
        # Realistic multi-line Apple Clang / GCC diagnostic with sandbox prefix + caret!
        tag = _rand_word(rng, 1)[:6]
        pad = " " * (4 + len(bad_line))
        diag = (
            f"/tmp/work-{tag}/{path}:2:{col}: error: expected ';' at end of declaration\n"
            f"    2 |     {bad_line}\n"
            f"      |{pad}^\n"
            f"      |{pad};\n"
            f"1 error generated."
        )
    else:
        diag = f"{path}:2:{col}: error: expected ';' at end of declaration"
    prompt = (
        f"<|user|>\nFix the missing semicolon syntax error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": bad_line, "new_string": bad_line + ";"}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_c_undef_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "c")
    fn = _rand_ident(rng, "snake")
    v = ("x", "y", "n", "k", _rand_ident(rng, "short")[:5])[int(rng.integers(5))]
    bad_v = v + v[-1]
    ctype = ("int", "unsigned int", "long")[int(rng.integers(3))]
    k_val = int(rng.integers(2, 9))
    op = ("*", "+", "-")[int(rng.integers(3))]
    bad_line = f"return {bad_v} {op} {k_val};"
    good_line = f"return {v} {op} {k_val};"
    src = f"{ctype} {fn}({ctype} {v}) {{\n    {bad_line}\n}}\n"
    tag = _rand_word(rng, 1)[:6]
    diag = (
        f"/tmp/work-{tag}/{path}:2:12: error: use of undeclared identifier '{bad_v}'; did you mean '{v}'?\n"
        f"    2 |     {bad_line}\n"
        f"      |            {'^' * len(bad_v)}\n"
        f"      |            {v}\n"
        f"1 error generated."
    )
    prompt = (
        f"<|user|>\nFix the undeclared identifier error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": bad_line, "new_string": good_line}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_rs_undef_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "rs")
    fn = _rand_ident(rng, "snake")
    v = _rand_ident(rng, "short")
    # Regularly include plural -s/-es stems so `bad_v = v + v[-1]` exercises `...ss` -> `...s`!
    if int(rng.integers(2)) == 0 and not v.endswith("s"):
        v = v + ("es" if int(rng.integers(2)) == 0 else "s")
    bad_v = v + v[-1]
    rtype = ("i32", "i64", "usize", "u64", "u32")[int(rng.integers(5))]
    shape = int(rng.integers(4))
    if shape == 0:
        expr_bad = f"({bad_v} / 2) + 1"
    elif shape == 1:
        expr_bad = f"{bad_v} * {v}"
    elif shape == 2:
        expr_bad = f"({bad_v} + 1) * 2"
    else:
        expr_bad = f"{bad_v} + 1"
    expr_good = expr_bad.replace(bad_v, v)
    src = f"pub fn {fn}({v}: {rtype}) -> {rtype} {{\n    {expr_bad}\n}}\n"
    tag = _rand_word(rng, 1)[:6]
    if int(rng.integers(4)) != 0:
        # Realistic multi-line `rustc` E0425 diagnostic with diff suggestion!
        diag = (
            f"error[E0425]: cannot find value `{bad_v}` in this scope\n"
            f" --> /tmp/work-{tag}/{path}:2:6\n"
            f"  |\n"
            f"2 |     {expr_bad}\n"
            f"  |      {'^' * len(bad_v)} not found in this scope\n"
            f"  |\n"
            f"help: a local variable with a similar name exists\n"
            f"  |\n"
            f"2 -     {expr_bad}\n"
            f"2 +     {expr_good}\n"
            f"  |\n"
            f"\n"
            f"error: aborting due to 1 previous error"
        )
    else:
        diag = f"error[E0425]: cannot find value `{bad_v}` in this scope\nhelp: a local variable with a similar name exists: `{v}`"
    prompt = (
        f"<|user|>\nFix the undefined variable error in `{path}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": expr_bad, "new_string": expr_good}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_rs_ret_semi_episode(rng: np.random.Generator) -> tuple[str, str]:
    path = _rand_path(rng, "rs")
    fn = _rand_ident(rng, "snake")
    v = _rand_ident(rng, "short")[:5]
    rtype = ("i32", "i64", "usize", "u64")[int(rng.integers(4))]
    k_val = int(rng.integers(1, 7))
    op = ("+", "-", "*")[int(rng.integers(3))]
    expr_good = f"{v} {op} {k_val}"
    expr_bad = expr_good + ";"
    src = f"pub fn {fn}({v}: {rtype}) -> {rtype} {{\n    {expr_bad}\n}}\n"
    tag = _rand_word(rng, 1)[:6]
    diag = (
        f"error[E0308]: mismatched types\n"
        f" --> /tmp/work-{tag}/{path}:1:25\n"
        f"  |\n"
        f"2 |     {expr_bad}\n"
        f"  |          - help: remove this semicolon to return this value\n"
        f"error: aborting due to 1 previous error"
    )
    prompt = (
        f"<|user|>\nFix the return type error in `{path}` by removing the trailing semicolon on `{expr_bad}`.\n"
        f"<|lsp|>\n{path}:\n{diag}\n"
        f'<|file path="{path}">\n{src}</|file>\n'
        f"<|assistant|>\n"
    )
    args = {"path": path, "old_string": expr_bad, "new_string": expr_good}
    return prompt, f'<call name="edit">{json.dumps(args)}</call>\n'


def _make_nav_episode(rng: np.random.Generator) -> tuple[str, str]:
    kind = int(rng.integers(6))
    ext = ("py", "rs", "ts", "tsx", "go", "c")[int(rng.integers(6))]
    path = _rand_path(rng, ext)
    d = path.rsplit("/", 1)[0]
    m = path.rsplit("/", 1)[-1].split(".")[0]
    sym_style = ("camel", "snake", "upper")[int(rng.integers(3))]
    sym = _rand_ident(rng, sym_style)
    if kind == 0:
        verb = ("Read", "Please read", "Open", "Inspect")[int(rng.integers(4))]
        tail = ("to inspect its implementation.", "and check the logic.", "to verify the constant.")[int(rng.integers(3))]
        prompt = f"<|user|>\n{verb} `{path}` {tail}\n<|assistant|>\n"
        target = f'<call name="read">{json.dumps({"path": path})}</call>\n'
    elif kind == 1:
        verb = ("Search for", "Grep for", "Find where", "Search the codebase for")[int(rng.integers(4))]
        prompt = f"<|user|>\n{verb} `{sym}` across `{d}`.\n<|assistant|>\n"
        target = f'<call name="grep">{json.dumps({"pattern": sym, "path": d})}</call>\n'
    elif kind == 2:
        verb = ("Search for", "Grep for", "Find")[int(rng.integers(3))]
        prompt = f"<|user|>\n{verb} `{sym}` in the repository.\n<|assistant|>\n"
        target = f'<call name="grep">{json.dumps({"pattern": sym})}</call>\n'
    elif kind == 3:
        cmds = [
            f"pytest tests/test_{m}.py",
            f"cargo test -p {m}_pkg",
            f"npm test -- {d}/{m}.test.ts",
            "git status && git diff --stat",
        ]
        cmd = cmds[int(rng.integers(len(cmds)))]
        prompt = f"<|user|>\nRun `{cmd}` and show me the output.\n<|assistant|>\n"
        target = f'<call name="bash">{json.dumps({"command": cmd})}</call>\n'
    elif kind == 4:
        # Multi-turn traceback/grep -> read follow-up with unseen path!
        if int(rng.integers(2)) == 0:
            prompt = (
                f"<|user|>\nFind where `{sym}` is implemented and read it.\n"
                f'<|assistant|>\n<call name="grep">{json.dumps({"pattern": sym})}</call>\n'
                f"<|tool|>\n{path}:19:def {sym}(buf):\n"
                f"<|assistant|>\n"
            )
        else:
            prompt = (
                f"<|user|>\nFix the failing test.\n"
                f'<|assistant|>\n<call name="bash">{json.dumps({"command": f"pytest tests/test_{m}.py"})}</call>\n'
                f'<|tool|>\nFAILED tests/test_{m}.py::test_case\nFile "{path}", line 42\nIndexError: out of range\n'
                f"<|assistant|>\n"
            )
        target = f'<call name="read">{json.dumps({"path": path})}</call>\n'
    else:
        prompt = f"<|user|>\nList all `.{ext}` files under `{d}/`.\n<|assistant|>\n"
        target = f'<call name="glob">{json.dumps({"pattern": f"{d}/**/*.{ext}"})}</call>\n'
    return prompt, target


def generate_lsp_grounded_byte_corpus(
    n_episodes: int = 12000,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate open-vocabulary uint8 byte stream + assistant mask (0% eval overlap, >10^9 unique IDs)."""
    rng = np.random.default_rng(seed)
    forbidden = _eval_forbidden_tokens()

    gens = (
        _make_py_undef_episode,
        _make_py_colon_episode,
        _make_py_sign_episode,
        _make_py_builtin_typo_episode,
        _make_c_semi_episode,
        _make_c_semi_episode,
        _make_c_undef_episode,
        _make_rs_undef_episode,
        _make_rs_undef_episode,
        _make_rs_ret_semi_episode,
        _make_nav_episode,
        _make_nav_episode,
        _make_nav_episode,
        _make_nav_episode,
    )

    byte_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    counts = {"edit": 0, "nav": 0}

    for _ in range(n_episodes):
        fn = gens[int(rng.integers(len(gens)))]
        prompt, target = fn(rng)
        if any(tok in prompt or tok in target for tok in forbidden):
            continue
        pb = prompt.encode("utf-8")
        tb = target.encode("utf-8")
        byte_parts.append(np.frombuffer(pb + tb, dtype=np.uint8))
        mask_parts.append(
            np.concatenate([np.zeros(len(pb), dtype=np.uint8), np.ones(len(tb), dtype=np.uint8)])
        )
        if 'name="edit"' in target:
            counts["edit"] += 1
        else:
            counts["nav"] += 1

    stream = np.concatenate(byte_parts)
    mask = np.concatenate(mask_parts)
    stats = {
        "n_episodes": counts["edit"] + counts["nav"],
        "edit_episodes": counts["edit"],
        "nav_episodes": counts["nav"],
        "total_bytes": int(len(stream)),
        "asst_bytes": int(mask.sum()),
        "open_vocab": True,
    }
    return stream, mask, stats
