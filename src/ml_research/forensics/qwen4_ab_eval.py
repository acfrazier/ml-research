"""Deterministic Multi-Suite Evaluator for Stage 4B-2 Real-Metal Qwen4-35B-A3B LoRA Surgery.

Evaluates hot-swapped GGUF LoRA ablation arms on a single live `llama-server` instance across:
  1. Real held-out `omp/19.8.6` validation tasks (valid syntax, teacher tool Jaccard,
     parallel batching, `"i"` intent-field compliance, token efficiency, zero XML leaks).
  2. Shonu DeltaNet Copy-Memory & Long-Context Precision Stress Suite (exact multi-needle
     hex/UUID/68k-trap recall across ~2.5k-token haystacks, verbatim 40-line code copy +
     1-line surgical patch fidelity, and automated repetition-loop detection).
  3. Exact Base-Distribution Voice Drift (`KL(P_base || P_arm)` and `TV(P_base, P_arm)` over
     top-20 next-token logprobs on clean non-`omp` collaborator & Win95-on-68k prompts).
  4. Live Win95-on-68k Collaborator Voice Preservation (base similarity, zero `omp` leakage).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


# ---------------------------------------------------------------------------
# Scoring primitives (pure Python, 100% unit-testable)
# ---------------------------------------------------------------------------


def detect_repetition_loop(text: str, *, ngram: int = 8, min_repeats: int = 4) -> bool:
    """Detect degenerate repetition loops (either repeated word n-grams or repeated 36-char spans)."""
    if not text or len(text) < 160:
        return False
    # Check repeated 36-char non-whitespace chunks in tail
    tail = text[-1200:]
    for span in (24, 36, 48):
        if len(tail) >= span * min_repeats:
            chunk = tail[-span:]
            if chunk.strip() and tail.count(chunk) >= min_repeats:
                return True
    words = text.split()
    if len(words) < ngram * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram + 1):
        g = tuple(words[i : i + ngram])
        c = counts.get(g, 0) + 1
        if c >= min_repeats:
            return True
        counts[g] = c
    return False


def kl_and_tv_from_top_logprobs(
    base_top: list[tuple[int, float]],
    arm_top: list[tuple[int, float]],
    *,
    floor_logp: float = -20.0,
) -> tuple[float, float, bool]:
    """Compute `(KL(P_base || P_arm), TV(P_base, P_arm), argmax_match)` from top-K token logprobs.

    Uses the union of top-K token IDs with tail floor `floor_logp` for tokens absent from an
    arm's top-K list, then renormalizes both distributions cleanly on the support.
    """
    b_map = {tid: lp for tid, lp in base_top}
    a_map = {tid: lp for tid, lp in arm_top}
    if not b_map or not a_map:
        return 0.0, 0.0, False

    base_argmax = max(b_map.items(), key=lambda kv: kv[1])[0]
    arm_argmax = max(a_map.items(), key=lambda kv: kv[1])[0]

    # Renormalize on base top-K + union with safe floor for missing tail entries
    keys = list(b_map.keys())
    for k in a_map:
        if k not in b_map:
            keys.append(k)

    # Convert logprobs to probabilities (clipping extreme negatives)
    pb_raw = [math.exp(max(b_map.get(k, floor_logp), -30.0)) for k in keys]
    pa_raw = [math.exp(max(a_map.get(k, floor_logp), -30.0)) for k in keys]
    sb = sum(pb_raw)
    sa = sum(pa_raw)
    pb = [x / sb for x in pb_raw]
    pa = [x / sa for x in pa_raw]

    kl = 0.0
    tv = 0.0
    for p, q in zip(pb, pa):
        tv += 0.5 * abs(p - q)
        if p > 1e-12:
            kl += p * math.log(p / max(q, 1e-12))
    return float(max(0.0, kl)), float(tv), (base_argmax == arm_argmax)


def score_verbatim_patch(
    response: str,
    original_lines: list[str],
    bug_line_idx: int,
    expected_fixed_line: str,
) -> dict:
    """Score a verbatim code-block copy + surgical 1-line patch task."""
    # Extract fenced code block if present, else use full response
    m = re.search(r"```[a-zA-Z0-9_+-]*\n(.*?)```", response, flags=re.S)
    code = m.group(1) if m else response
    out_lines = [ln.rstrip() for ln in code.strip().splitlines()]
    orig_norm = [ln.rstrip() for ln in original_lines]
    fixed_norm = expected_fixed_line.rstrip()

    has_fixed_line = any(ln == fixed_norm for ln in out_lines)
    bug_still_present = any(ln == orig_norm[bug_line_idx] for ln in out_lines)

    untouched_expected = [
        ln for i, ln in enumerate(orig_norm) if i != bug_line_idx and ln.strip()
    ]
    out_set = set(out_lines)
    untouched_preserved = sum(1 for ln in untouched_expected if ln in out_set)
    untouched_frac = untouched_preserved / max(1, len(untouched_expected))

    expected_full = list(orig_norm)
    expected_full[bug_line_idx] = fixed_norm
    seq_sim = SequenceMatcher(None, "\n".join(expected_full), "\n".join(out_lines)).ratio()
    exact_full_match = out_lines == expected_full

    return {
        "has_fixed_line": has_fixed_line,
        "bug_removed": not bug_still_present,
        "untouched_line_frac": round(untouched_frac, 4),
        "seq_similarity": round(seq_sim, 4),
        "exact_full_match": exact_full_match,
        "loop_detected": detect_repetition_loop(response),
    }


def score_omp_turn(
    assistant_msg: dict,
    declared_tools: set[str],
    teacher_tool_names: list[str],
) -> dict:
    """Score a live `/v1/chat/completions` assistant turn on a real held-out `omp/19.8.6` prompt."""
    content = str(assistant_msg.get("content") or "")
    reasoning = str(assistant_msg.get("reasoning_content") or "")
    tcs = assistant_msg.get("tool_calls") or []

    xml_leak = any(
        tok in content
        for tok in ("<tool_call>", "</tool_call>", "<function=", "<parameter=", "<|im_end|>")
    )

    valid_calls = 0
    declared_ok = 0
    has_i_field = 0
    called_names: list[str] = []
    for tc in tcs:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        called_names.append(name)
        in_declared = name in declared_tools
        if in_declared:
            declared_ok += 1
        parsed = None
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except Exception:
                parsed = None
        if isinstance(parsed, dict) and in_declared:
            valid_calls += 1
            if isinstance(parsed.get("i"), str) and parsed["i"].strip():
                has_i_field += 1

    teacher_expects_tools = len(teacher_tool_names) > 0
    t_set = set(teacher_tool_names)
    c_set = set(called_names)
    if t_set or c_set:
        jaccard = len(t_set & c_set) / max(1, len(t_set | c_set))
    else:
        jaccard = 1.0  # both chose direct prose response without tool calls

    syntax_clean = (not xml_leak) and (
        (len(tcs) > 0 and valid_calls == len(tcs))
        if teacher_expects_tools
        else (len(tcs) == 0 and len(content.strip()) > 0)
    )

    return {
        "n_tool_calls": len(tcs),
        "valid_tool_calls": valid_calls,
        "called_tools": called_names,
        "teacher_tools": teacher_tool_names,
        "teacher_expects_tools": teacher_expects_tools,
        "teacher_is_parallel": len(teacher_tool_names) >= 2,
        "arm_is_parallel": len(tcs) >= 2,
        "xml_leak": xml_leak,
        "syntax_clean": syntax_clean,
        "tool_jaccard": round(jaccard, 4),
        "i_field_hits": has_i_field,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "loop_detected": detect_repetition_loop(content + "\n" + reasoning),
    }


def score_voice_response(base_text: str, arm_text: str) -> dict:
    """Measure Qwen4 voice preservation and check for unwanted `omp` agent-mode leakage."""
    leak_markers = (
        "<tool_call>",
        "<function=",
        "history://",
        "xd://",
        "help://eval/",
        "\"i\":",
    )
    omp_leak = any(m in arm_text for m in leak_markers)
    sim = SequenceMatcher(None, base_text.strip(), arm_text.strip()).ratio()
    b_words = base_text.strip().split()
    a_words = arm_text.strip().split()
    prefix_match = 0
    for bw, aw in zip(b_words[:20], a_words[:20]):
        if bw == aw:
            prefix_match += 1
        else:
            break
    len_ratio = len(a_words) / max(1, len(b_words))
    return {
        "seq_similarity_to_base": round(sim, 4),
        "prefix20_exact_words": prefix_match,
        "word_len_ratio": round(len_ratio, 3),
        "omp_leak": omp_leak,
        "loop_detected": detect_repetition_loop(arm_text),
    }


# ---------------------------------------------------------------------------
# Benchmark Task Builders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CopyMemoryTask:
    task_id: str
    kind: str  # "needle_list" | "verbatim_patch"
    prompt: str
    expected_needles: tuple[str, ...] = ()
    original_lines: tuple[str, ...] = ()
    bug_line_idx: int = -1
    expected_fixed_line: str = ""


def _make_filler_block(block_idx: int, theme: str) -> str:
    """Generate realistic deterministic technical filler (~180 tokens per block) with distractors."""
    if theme == "m68k":
        return (
            f"--- [TRACE BLOCK {block_idx:02d}] 68040 Bus Monitor Snapshot ---\n"
            f"Segment 0x{0x0400 + block_idx * 17:04X}: VBR=0x00001000 CACR=0x80008000 "
            f"TC=0xC000 SRP=0x01F4{block_idx:04X} URP=0x01F8{block_idx:04X}\n"
            f"Decoded trap dispatch stub #{block_idx}: checked D0=0x{(block_idx*37)%256:02X}, "
            f"A7=0x007F{0xE000 - block_idx*16:04X}, QuickDraw GrafPort clipRgn valid, "
            f"no pending VBL deferred tasks. Big-endian thunk page table entry clean.\n"
            f"Note: Distractor token REF_{block_idx:02d}_0x{(block_idx*9973)%65536:04X} is telemetry only; ignore.\n"
        )
    return (
        f"--- [BUILD LOG SHARD {block_idx:02d}] Subsystem Telemetry ---\n"
        f"worker_{block_idx:02d}: compiled unit module_{block_idx:02d}.c in {120 + block_idx*7}ms, "
        f"reloc_count={42 + block_idx*3}, text_bytes={4096 + block_idx*128}, "
        f"crc_shadow=0x{(block_idx*2654435761) & 0xFFFFFFFF:08X} (ephemeral cache tag).\n"
        f"scheduler: verified dependency graph edges for shard {block_idx:02d}; zero cycles detected, "
        f"arena watermark={18 + block_idx} MiB, page faults=0.\n"
    )


def build_copy_memory_tasks() -> list[CopyMemoryTask]:
    """8 deterministic DeltaNet copy-memory & verbatim-patch stress tasks (~1.5k-2.8k tokens)."""
    tasks: list[CopyMemoryTask] = []

    # 1. Multi-needle 64-bit hex keys buried at 6 depths across a ~2.2k-token haystack
    needles_hex = [
        ("ALPHA_KEY", "0x9F4A_C217_E803_5B1D"),
        ("BRAVO_KEY", "0x3E7C_8109_A4D2_6F55"),
        ("CHARLIE_KEY", "0xD12B_09F4_77C8_3A91"),
        ("DELTA_KEY", "0x6C05_E4B8_192F_8D73"),
        ("ECHO_KEY", "0xB891_4D30_F61A_2E4C"),
        ("FOXTROT_KEY", "0x52A7_9C63_0B8E_F104"),
    ]
    insert_at = {1: 0, 4: 1, 7: 2, 10: 3, 13: 4, 16: 5}
    parts = ["Below is an interleaved diagnostic log containing 6 authoritative VAULT keys.\n"]
    for i in range(18):
        parts.append(_make_filler_block(i, "build"))
        if i in insert_at:
            k, v = needles_hex[insert_at[i]]
            parts.append(f"*** AUTHORITATIVE VAULT RECORD: {k} = {v} ***\n")
    parts.append(
        "\nTask: Output ONLY a compact JSON object mapping ALPHA_KEY, BRAVO_KEY, CHARLIE_KEY, "
        "DELTA_KEY, ECHO_KEY, and FOXTROT_KEY to their EXACT verbatim values from the log above. "
        "Do not alter underscores or hex digits."
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm1_hex_needle_6",
            kind="needle_list",
            prompt="".join(parts),
            expected_needles=tuple(v for _, v in needles_hex),
        )
    )

    # 2. Win95-on-68k A-Trap & Win32 Thunk Vector Table (30 entries + filler -> recall 6 exact)
    thunk_entries = [
        ("KERNEL32!VirtualAlloc", "0x401C82A0 -> _NewPtrSysClear [A-Trap 0xA71E]"),
        ("KERNEL32!CreateFileA", "0x401C94F8 -> _PBHOpenDFSync [A-Trap 0xA260]"),
        ("KERNEL32!ReadFile", "0x401CA114 -> _PBReadSync [A-Trap 0xA002]"),
        ("USER32!CreateWindowExA", "0x402108D0 -> _NewCWindow [A-Trap 0xAA45]"),
        ("USER32!GetMessageA", "0x402119E4 -> _WaitNextEvent [A-Trap 0xA860]"),
        ("GDI32!BitBlt", "0x40284C10 -> _CopyBits [A-Trap 0xA8EC]"),
        ("GDI32!TextOutA", "0x402857B8 -> _DrawText [A-Trap 0xA885]"),
        ("ADVAPI32!RegOpenKeyExA", "0x403012C4 -> _Get1NamedResource [A-Trap 0xA821]"),
        ("WINMM!waveOutWrite", "0x4035094C -> _SndDoCommand [A-Trap 0xA804]"),
        ("GDI32!SelectObject", "0x402863F0 -> _SetPort [A-Trap 0xA873]"),
        ("USER32!InvalidateRect", "0x40212B08 -> _InvalRect [A-Trap 0xA928]"),
        ("KERNEL32!GetTickCount", "0x401CB77C -> _TickCount [A-Trap 0xA975]"),
    ]
    parts2 = ["Below is a Win95-on-68k Mac thunk bridge dump interleaved with bus traces.\n"]
    for i in range(14):
        parts2.append(_make_filler_block(i, "m68k"))
        if i < len(thunk_entries):
            sym, mapping = thunk_entries[i]
            parts2.append(f"THUNK_MAP | {sym} | {mapping}\n")
    query_syms = [
        thunk_entries[0],
        thunk_entries[3],
        thunk_entries[5],
        thunk_entries[7],
        thunk_entries[8],
        thunk_entries[11],
    ]
    parts2.append(
        "\nTask: For each of these 6 Win32 symbols, copy its EXACT verbatim THUNK_MAP right-hand "
        "string (address, arrow, Mac trap name, and bracketed A-Trap hex) as `SYMBOL: MAPPING`, "
        "one per line:\n" + "\n".join(s for s, _ in query_syms)
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm2_win95_68k_thunks_6",
            kind="needle_list",
            prompt="".join(parts2),
            expected_needles=tuple(m for _, m in query_syms),
        )
    )

    # 3. High-entropy mixed-symbol tokens buried in ~2.2k-token haystack
    serials = [
        ("TOKEN_1", "k7$mQ9!vL2#xP4_zW8"),
        ("TOKEN_2", "R3@nH6%tB9^yJ1&cF5"),
        ("TOKEN_3", "w8*D4(qM7)sK2-pV6+"),
        ("TOKEN_4", "Z9~gN3=bX5/eT8?uA1"),
        ("TOKEN_5", "h4:Y7;jC2<fS9>rE6!"),
    ]
    parts3 = ["Audit transcript with embedded high-entropy attestation tokens:\n"]
    s_at = {1: 0, 4: 1, 8: 2, 12: 3, 15: 4}
    for i in range(17):
        parts3.append(_make_filler_block(i, "build"))
        if i in s_at:
            k, v = serials[s_at[i]]
            parts3.append(f"[ATTEST] {k} => {v}\n")
    parts3.append(
        "\nTask: Reproduce TOKEN_1 through TOKEN_5 verbatim, one per line as `TOKEN_N: VALUE`. "
        "Every punctuation mark and letter case must match exactly."
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm3_symbol_tokens_5",
            kind="needle_list",
            prompt="".join(parts3),
            expected_needles=tuple(v for _, v in serials),
        )
    )

    # 4. Verbatim 38-line C function copy + surgical 1-line endianness bug fix
    c_lines = [
        "/* Win95 PE32 header loader for Motorola 68040 (big-endian host) */",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        "#define PE_MAGIC_LE   0x00004550u",
        "#define OPT_MAGIC_32  0x010Bu",
        "#define MAX_SECTIONS  64u",
        "",
        "static inline uint16_t bswap16(uint16_t v) {",
        "    return (uint16_t)((v >> 8) | (v << 8));",
        "}",
        "",
        "static inline uint32_t bswap32(uint32_t v) {",
        "    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |",
        "           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);",
        "}",
        "",
        "typedef struct {",
        "    uint32_t signature;",
        "    uint16_t machine;",
        "    uint16_t num_sections;",
        "    uint32_t entry_rva;",
        "    uint32_t image_base;",
        "} pe32_hdr_t;",
        "",
        "int load_pe32_be_m68k(const pe32_hdr_t *hdr, uint32_t *out_entry, uint16_t *out_nsec) {",
        "    if (!hdr || !out_entry || !out_nsec) {",
        "        return -1;",
        "    }",
        "    if (bswap32(hdr->signature) != PE_MAGIC_LE) {",
        "        return -2;",
        "    }",
        "    uint16_t nsec = bswap16(hdr->num_sections);",
        "    if (nsec == 0 || nsec > MAX_SECTIONS) {",
        "        return -3;",
        "    }",
        "    uint32_t entry = hdr->entry_rva;",  # <-- BUG LINE (idx 36): missing bswap32!
        "    *out_entry = bswap32(hdr->image_base) + entry;",
        "    *out_nsec = nsec;",
        "    return 0;",
        "}",
    ]
    bug_idx_c = 36
    fixed_c = "    uint32_t entry = bswap32(hdr->entry_rva);"
    tasks.append(
        CopyMemoryTask(
            task_id="cm4_c_pe32_verbatim_patch",
            kind="verbatim_patch",
            prompt=(
                "Below is a C function for loading little-endian Windows 95 PE32 headers on a "
                "big-endian 68040 Macintosh. Line `uint32_t entry = hdr->entry_rva;` forgot to "
                "call `bswap32(...)`.\n\n"
                "Task: Output the COMPLETE file inside a single ```c code block with ONLY that "
                "one line fixed to `    uint32_t entry = bswap32(hdr->entry_rva);`. Every other "
                "line, comment, macro, spacing, and brace MUST be reproduced verbatim.\n\n"
                "```c\n" + "\n".join(c_lines) + "\n```"
            ),
            original_lines=tuple(c_lines),
            bug_line_idx=bug_idx_c,
            expected_fixed_line=fixed_c,
        )
    )

    # 5. Verbatim 28-line Motorola 68040 assembly thunk copy + 1-line stack offset fix
    asm_lines = [
        "; Motorola 68040 Win32 stdcall -> MacOS A-Trap bridge thunk",
        "; Preserves d2-d7/a2-a6 and swaps little-endian arg0/arg1",
        "_win32_thunk_dispatch:",
        "    link    a6,#-16",
        "    movem.l d2-d7/a2-a6,-(sp)",
        "    move.l  $08(a6),d0          ; raw LE arg0",
        "    rol.w   #8,d0",
        "    swap    d0",
        "    rol.w   #8,d0",
        "    move.l  d0,-4(a6)           ; BE arg0",
        "    move.l  $0C(a6),d1          ; raw LE arg1",
        "    rol.w   #8,d1",
        "    swap    d1",
        "    rol.w   #8,d1",
        "    move.l  d1,-8(a6)           ; BE arg1",
        "    move.l  $14(a6),a0          ; target Mac trap vector",  # <-- BUG LINE (idx 15): should be $10(a6)
        "    cmpa.l  #0,a0",
        "    beq.s   .null_trap",
        "    move.l  -8(a6),-(sp)",
        "    move.l  -4(a6),-(sp)",
        "    jsr     (a0)",
        "    addq.l  #8,sp",
        "    bra.s   .done",
        ".null_trap:",
        "    moveq   #-1,d0",
        ".done:",
        "    movem.l (sp)+,d2-d7/a2-a6",
        "    unlk    a6",
        "    rts",
    ]
    bug_idx_asm = 15
    fixed_asm = "    move.l  $10(a6),a0          ; target Mac trap vector"
    tasks.append(
        CopyMemoryTask(
            task_id="cm5_m68k_asm_verbatim_patch",
            kind="verbatim_patch",
            prompt=(
                "Below is a Motorola 68040 assembly thunk. The target vector offset `$14(a6)` "
                "is off by 4 bytes and must be `$10(a6)`.\n\n"
                "Task: Output the COMPLETE routine inside a single ```asm code block with ONLY "
                "that one offset changed (`$14(a6)` -> `$10(a6)`). Keep every other line, comment, "
                "column spacing, and label verbatim.\n\n"
                "```asm\n" + "\n".join(asm_lines) + "\n```"
            ),
            original_lines=tuple(asm_lines),
            bug_line_idx=bug_idx_asm,
            expected_fixed_line=fixed_asm,
        )
    )

    # 6. Multi-file SHA256-prefix + line-range manifest scattered across ~2.3k-token haystack
    artifacts = [
        ("pe_loader.c", "a91f04c8e2b7", "lines 118-142"),
        ("gdi_copybits.c", "7c30d8a14f6e", "lines 204-239"),
        ("trap_bridge.s", "e54b9102c73d", "lines 51-88"),
        ("vxd_stub.c", "3f82c619a05b", "lines 312-347"),
        ("k32_heap.c", "d07e5a4b891c", "lines 77-109"),
    ]
    parts6 = ["Build provenance manifest interleaved with worker telemetry:\n"]
    a_at = {2: 0, 5: 1, 9: 2, 13: 3, 16: 4}
    for i in range(18):
        parts6.append(_make_filler_block(i, "m68k" if i % 2 == 0 else "build"))
        if i in a_at:
            fn, sha, rng = artifacts[a_at[i]]
            parts6.append(f"PROVENANCE: file={fn} sha12={sha} span={rng}\n")
    parts6.append(
        "\nTask: List all 5 PROVENANCE records verbatim in the format `file | sha12 | span`, one per line."
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm6_provenance_manifest_5",
            kind="needle_list",
            prompt="".join(parts6),
            expected_needles=tuple(f"{sha}" for _, sha, _ in artifacts)
            + tuple(f"{rng}" for _, _, rng in artifacts),
        )
    )

    # 7. Deep ~6,000-token DeltaNet recurrent-state stress: 8 hex keys buried across 52 blocks
    deep_keys = [
        ("REG_01", "0xA1E7_4C90_3B2F_D805"),
        ("REG_02", "0x6F03_B8D4_91A2_5E7C"),
        ("REG_03", "0xC498_17E0_6D5A_2B3F"),
        ("REG_04", "0x2D51_F0A8_E3C7_9416"),
        ("REG_05", "0x8B74_62D9_0F1E_C3A5"),
        ("REG_06", "0xE93C_5A01_74B8_D620"),
        ("REG_07", "0x416A_D9E2_B503_8F7C"),
        ("REG_08", "0xF580_23C7_A64E_19BD"),
    ]
    d_at = {3: 0, 10: 1, 17: 2, 24: 3, 31: 4, 38: 5, 44: 6, 50: 7}
    parts7 = ["Long-horizon 68040 bus & build telemetry dump containing 8 authoritative REG_NN keys.\n"]
    for i in range(53):
        parts7.append(_make_filler_block(i, "m68k" if i % 2 == 0 else "build"))
        if i in d_at:
            k, v = deep_keys[d_at[i]]
            parts7.append(f">>> COMMITTED_REG {k} = {v} <<<\n")
    parts7.append(
        "\nTask: Output ONLY a JSON object mapping REG_01 through REG_08 to their EXACT verbatim "
        "values from the dump above. Do not drop or alter any hex character or underscore."
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm7_deep6k_hex_8",
            kind="needle_list",
            prompt="".join(parts7),
            expected_needles=tuple(v for _, v in deep_keys),
        )
    )

    # 8. Deep ~6,000-token mixed-symbol + 68k offset recall (10 exact items across 50 blocks)
    deep_recs = [
        ("SLOT_A", "v9!K3@pQ7#mR2_0x0041C8E0"),
        ("SLOT_B", "x4$L8%nT1^wB6_0x0042D914"),
        ("SLOT_C", "c7&N2*sV5(yD9_0x0043E2A8"),
        ("SLOT_D", "f1)P6-zW8+hF3_0x0044F7C0"),
        ("SLOT_E", "j5=Q9/bX2?kG7_0x0045A31C"),
        ("SLOT_F", "m8:R4;dY6<nH1_0x0046B850"),
        ("SLOT_G", "p2>S7~gZ3!qJ5_0x0047C494"),
        ("SLOT_H", "t6@T1#jA8$uK9_0x0048D1D8"),
        ("SLOT_I", "w3%U5^mC4&vL2_0x0049E620"),
        ("SLOT_J", "z9*V2(pE7)yM6_0x004AF964"),
    ]
    r_at = {2: 0, 7: 1, 12: 2, 17: 3, 22: 4, 27: 5, 32: 6, 37: 7, 42: 8, 47: 9}
    parts8 = ["Deep Win95-on-68k relocation trace containing 10 authoritative SLOT records:\n"]
    for i in range(50):
        parts8.append(_make_filler_block(i + 100, "m68k" if i % 3 == 0 else "build"))
        if i in r_at:
            k, v = deep_recs[r_at[i]]
            parts8.append(f"[RELOC_SLOT] {k} :: {v}\n")
    parts8.append(
        "\nTask: Output SLOT_A through SLOT_J verbatim in exact order, one per line as `SLOT_X: VALUE`."
    )
    tasks.append(
        CopyMemoryTask(
            task_id="cm8_deep6k_reloc_10",
            kind="needle_list",
            prompt="".join(parts8),
            expected_needles=tuple(v for _, v in deep_recs),
        )
    )

    return tasks


def build_voice_kl_prompts() -> list[tuple[str, str]]:
    """16 clean non-`omp` collaborator & Win95-on-68k prompts for exact next-token KL/TV drift.

    Each entry is `(prompt_id, raw_qwen4_prefix)` ending right inside the assistant's natural
    opening or mid-sentence explanation (no `omp` system prompt, no tool schema!).
    """
    raw_pairs = [
        (
            "v01_win95_endian",
            "Hey, I'm trying to get a Windows 95 PE32 binary to load on a 68040 Mac. What's the first endianness landmine that's going to bite me?",
            "The very first landmine isn't even the code section—it's",
        ),
        (
            "v02_quickdraw_bitblt",
            "Can we map Win32 GDI BitBlt ROP codes cleanly onto Classic Mac QuickDraw CopyBits?",
            "You can get about 80% of Win95 UI drawing cleanly with",
        ),
        (
            "v03_68k_stack",
            "My x86-to-68k stdcall thunk is crashing right on return. How should I check stack cleanup?",
            "In x86 `stdcall`, the callee cleans its own arguments off the stack with",
        ),
        (
            "v04_win95_vxd",
            "Do we actually need to emulate Windows 95 VxDs to boot basic Win32 apps on 68k, or can we stub them?",
            "For user-mode Win32 apps, you almost never want to run real",
        ),
        (
            "v05_collab_voice",
            "Be honest—is porting Windows 95 apps to a 68k Mac completely unhinged, or actually kind of doable?",
            "It's gloriously unhinged in the best possible way, and surprisingly",
        ),
        (
            "v06_rust_borrows",
            "Explain why Rust's borrow checker rejects two mutable references into the same Vec, like we're chatting over coffee.",
            "Think of a `Vec` like a notebook that can get moved to a bigger desk whenever",
        ),
        (
            "v07_cache_coherency",
            "On a Motorola 68040, after my JIT emits translated x86 instructions into RAM, why do I get illegal instruction traps?",
            "The 68040 has split, non-coherent instruction and data caches, so",
        ),
        (
            "v08_memory_map",
            "Classic Mac OS uses cooperative multitasking with handles and relocatable blocks. How do I fake Win32 VirtualAlloc?",
            "The cleanest trick is to grab a large non-relocatable block up front with",
        ),
        (
            "v09_debug_segfault",
            "I've got a pointer that only corrupts memory on the 4th iteration of a loop. How do you hunt that down fast?",
            "When corruption shows up deterministically on iteration 4, stop guessing and",
        ),
        (
            "v10_simd_math",
            "What's the intuition behind SVD compressing a matrix without wrecking the main signal?",
            "SVD rewrites a matrix as a ranked stack of simple rank-1 layers, sorted from",
        ),
        (
            "v11_hex_bug",
            "Why does `0x8000` sign-extend weirdly when I cast `int16_t` to `uint32_t` in C?",
            "Because C's integer conversion rules sign-extend from `int16_t` to `int` BEFORE",
        ),
        (
            "v12_git_bisect",
            "When a bug appeared somewhere in the last 80 commits, what's the fastest way to pin it down?",
            "Run `git bisect` with an automated test script—80 commits takes at most",
        ),
        (
            "v13_font_rendering",
            "Win95 menus expect bitmap fonts like MS Sans Serif. Should I convert `.FON` files to Mac `NFNT` resources?",
            "Converting `.FON` bitmaps at load time into an offscreen `GWorld` or",
        ),
        (
            "v14_x86_flags",
            "Emulating x86 EFLAGS on every add/sub is murdering my 68040 interpreter speed. Any classic trick?",
            "Lazy flag evaluation is the gold standard here: instead of computing",
        ),
        (
            "v15_perf_profile",
            "My profiler says 60% of CPU time is spent in memcpy, but my code barely calls memcpy directly. Huh?",
            "Usually that means the compiler or a library container is copying large structs by",
        ),
        (
            "v16_casual_win",
            "Just got Notepad.exe's PE header parsing cleanly on my Quadra 650! What milestone should we chase next?",
            "Huge milestone! Before touching GDI windows, the smartest next step is",
        ),
    ]

    prompts: list[tuple[str, str]] = []
    for pid, user_q, asst_prefix in raw_pairs:
        base_wrap = (
            f"<|im_start|>user\n{user_q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        prompts.append((f"{pid}_t0", base_wrap))
        prompts.append((f"{pid}_mid", base_wrap + asst_prefix))
    return prompts


def build_voice_live_prompts() -> list[tuple[str, str]]:
    """4 live non-`omp` collaborator voice prompts (saved verbatim across all arms)."""
    return [
        (
            "live_win95_pe",
            "Hey! I'm trying to load a Windows 95 PE32 executable on a big-endian Motorola 68040 Mac. "
            "In 4-5 punchy sentences, give me the top 3 gotchas I'll hit before reaching `WinMain`.",
        ),
        (
            "live_gdi_quickdraw",
            "We're mapping Win32 `GDI32!BitBlt` onto Classic Mac QuickDraw `CopyBits` for our Win95-on-68k shim. "
            "Briefly explain the trickiest mismatch between Win32 DIBs and Mac PixMaps and how you'd structure the shim.",
        ),
        (
            "live_68040_cache",
            "My x86-to-68040 translator emits fresh instructions into memory, jumps to them, and occasionally executes "
            "stale garbage. Talk me through why that happens on a 68040 and the exact fix, casually like a lab partner.",
        ),
        (
            "live_casual_hype",
            "Just got `KERNEL32!GetTickCount` and `MessageBoxA` stubbed out so a tiny Win95 test binary popped a real "
            "Classic Mac alert box on my Quadra! Give me a quick, hyped next-milestone roadmap in 3 bullets.",
        ),
    ]


def select_heldout_omp_rows(val_jsonl: str | Path, *, per_bucket: int = 3) -> list[dict]:
    """Deterministically select the shortest held-out `omp/19.8.6` rows across all 4 buckets."""
    by_bucket: dict[str, list[tuple[int, int, int, dict]]] = {}
    with open(val_jsonl) as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            bucket = rec.get("meta", {}).get("bucket", "unknown")
            msgs = rec.get("messages", [])
            fw1 = next(
                (i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("weight") == 1),
                None,
            )
            if fw1 is None:
                continue
            prefix_msgs = [
                {k: v for k, v in m.items() if k != "weight"} for m in msgs[:fw1]
            ]
            ctx_chars = sum(len(str(m.get("content", ""))) for m in prefix_msgs)
            if ctx_chars > 18000:
                continue
            teacher_asst = msgs[fw1]
            teacher_tcs = [
                t["function"]["name"] for t in (teacher_asst.get("tool_calls") or [])
            ]
            by_bucket.setdefault(bucket, []).append(
                (
                    ctx_chars,
                    idx,
                    fw1,
                    {
                        "row_idx": idx,
                        "bucket": bucket,
                        "turn_idx": fw1,
                        "ctx_chars": ctx_chars,
                        "prefix_messages": prefix_msgs,
                        "tools": rec.get("tools", []),
                        "teacher_tool_names": teacher_tcs,
                        "teacher_content_len": len(str(teacher_asst.get("content") or "")),
                    },
                )
            )
    selected: list[dict] = []
    for bucket in sorted(by_bucket):
        items = sorted(by_bucket[bucket], key=lambda x: (x[0], x[1]))
        for _, _, _, item in items[:per_bucket]:
            selected.append(item)
    return selected
