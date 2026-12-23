"""Stage 4C PoC: Real-Metal 7B MoE Zero-SGD Carve -> Vacant-Expert Cartridge Compile -> Zero-Retraining Merge.

Specimen: Real pretrained full-BF16 `allenai/OLMoE-1B-7B-0125-Instruct` (6.92B total / 1.3B active,
16 layers x 64 routed SwiGLU experts = 1,048,576 real neurons) on Apple Silicon M4 Max Metal (MLX).

End-to-End 3-Part Real-Metal Proof-of-Concept:
  Part 1 (Zero-SGD Pullback Cholesky Carving):
    Carve 70% (6.92B -> 2.41B) and 80% (6.92B -> 1.77B) of all 1,048,576 MoE neurons using ZERO SGD:
    compare `g_pull_cholesky` vs `unweighted_cholesky` vs `magnitude` on Held-Out Reasoning/Code NLL
    vs Held-Out World Trivia NLL.
  Part 2 (Frozen-Core Vacant-Expert Cartridge Compilation vs Matched-Budget Backbone LoRA):
    Freeze 100% of the 70%-carved 2.41B Reasoning Core (0 core weights mutated!).
    Compile TWO independent real-world domain skills with IDENTICAL trainable parameter count (6.29M):
      - Skill A (`274bot_luau`): Custom `rs274.*` Luau macro-strategist scripting idioms
      - Skill B (`win95_68k`):   Custom `mac68k_win95.h` Win95-on-68040 shim conventions
    Compare `vacant_expert_slot` (L8-L15, 16 top-routed experts x 8 disjoint vacant slots) against
    `lora_full_depth` (L0-L15, r=24) and `lora_late_only` (L8-L15, r=48) on held-out skill NLL,
    live deterministic API compliance, Carved Core NLL retention, and exact full-vocab Voice KL!
  Part 3 (Zero-Retraining Composable Cartridge Merging — `W_core + dW_A + dW_B`, 0 SGD / 0 fwd):
    Merge Skill A + Skill B by pure weight addition with ZERO retraining and measure merge
    interference, dual-skill live accuracy, core retention, and Voice KL across all 3 methods!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load

from ml_research.mlx_moe.carver import (
    carve_olmoe_pullback_cholesky,
    compute_layer_g_pull,
    count_nonzero_moe_params,
)
from ml_research.mlx_moe.slot_compiler import (
    cache_reference_logprobs,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    eval_kl_vs_reference,
    eval_nll,
    materialize_backbone_lora,
    materialize_vacant_cartridge,
)


MODEL_DIR = Path(".cache/models/OLMoE-1B-7B-0125-Instruct")


# ---------------------------------------------------------------------------
# Clean Disjoint Datasets (Core Reasoning/Code, World Trivia, Skill A, Skill B)
# ---------------------------------------------------------------------------


CORE_CAL_PAIRS: list[tuple[str, str]] = [
    (
        "Write a Python function to compute the greatest common divisor of two integers using Euclid's algorithm.",
        "def gcd(a: int, b: int) -> int:\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)\n",
    ),
    (
        "Write a Lua function that clamps a number x into the inclusive range [lo, hi].",
        "local function clamp(x, lo, hi)\n    if x < lo then return lo end\n    if x > hi then return hi end\n    return x\nend\n",
    ),
    (
        "Explain why binary search requires a sorted array and runs in O(log n) time.",
        "Binary search compares the target to the middle element and discards half the remaining interval on every step. Because the array is sorted, knowing target < mid guarantees the target cannot appear to the right. Halving n elements at each step terminates in at most ceil(log2(n)) comparisons.",
    ),
    (
        "Write a small C helper to check whether an unsigned 32-bit integer is a power of two.",
        "static inline int is_pow2_u32(uint32_t x) {\n    return x != 0u && (x & (x - 1u)) == 0u;\n}\n",
    ),
    (
        "A store sells 3 apples for $2. How much do 15 apples cost? Show your reasoning briefly.",
        "15 apples is 15 / 3 = 5 groups of 3 apples. Each group costs $2, so 5 * $2 = $10.",
    ),
    (
        "Write a Python function that merges two sorted lists into a single sorted list in O(n + m) time.",
        "def merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
    ),
    (
        "Why does floating-point addition fail associativity in IEEE-754 arithmetic?",
        "Finite mantissa precision rounds intermediate sums. Adding a small number to a huge number can lose the small number's low bits completely, whereas summing two small numbers first preserves them before adding the large term.",
    ),
    (
        "Write a Lua iterator helper that splits a comma-separated string into a table of trimmed items.",
        "local function split_csv(s)\n    local out = {}\n    for part in string.gmatch(s, '([^,]+)') do\n        out[#out + 1] = part:match('^%s*(.-)%s*$')\n    end\n    return out\nend\n",
    ),
    (
        "If all Bloops are Razzies and no Razzies are Lazzies, can any Bloop be a Lazzie?",
        "No. Every Bloop belongs to the set of Razzies, and the set of Razzies is completely disjoint from Lazzies, so no Bloop can be a Lazzie.",
    ),
    (
        "Write a Python context manager that measures elapsed wall-clock seconds.",
        "import time\nfrom contextlib import contextmanager\n\n@contextmanager\ndef timer(label):\n    t0 = time.monotonic()\n    yield\n    print(f'{label}: {time.monotonic() - t0:.3f}s')\n",
    ),
    (
        "How do you detect a cycle in a singly linked list in O(1) extra memory?",
        "Use Floyd's tortoise-and-hare algorithm: advance slow by one node and fast by two nodes per step. If fast reaches null there is no cycle; if slow and fast meet, a cycle exists.",
    ),
    (
        "Write a C function that reverses an array of integers in place.",
        "void reverse_ints(int *a, size_t n) {\n    for (size_t i = 0; i < n / 2; ++i) {\n        int tmp = a[i];\n        a[i] = a[n - 1 - i];\n        a[n - 1 - i] = tmp;\n    }\n}\n",
    ),
    (
        "Explain the difference between a mutex and a semaphore in concurrent programming.",
        "A mutex enforces exclusive ownership: only the thread that locked it should unlock it. A counting semaphore tracks a pool of N permits and any thread can signal to release a permit.",
    ),
    (
        "Write a Python function that computes top-k indices of a list without sorting the whole list.",
        "import heapq\n\ndef top_k_indices(xs, k):\n    return heapq.nlargest(k, range(len(xs)), key=xs.__getitem__)\n",
    ),
    (
        "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
        "Average speed equals distance divided by time: 180 / 2.5 = 72 km/h.",
    ),
    (
        "Why is a hash table lookup O(1) on average but O(n) in the worst case?",
        "A well-distributed hash spreads keys evenly across buckets so each bucket holds O(1) items. If adversarial or unlucky keys all collide into one bucket, scanning that chain degrades to O(n).",
    ),
]

CORE_EVAL_PAIRS: list[tuple[str, str]] = [
    (
        "Write a Python function to flatten a nested list of integers recursively.",
        "def flatten(xs):\n    out = []\n    for x in xs:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n",
    ),
    (
        "Write a Lua function that returns the shallow copy of a table.",
        "local function copy_table(t)\n    local out = {}\n    for k, v in pairs(t) do out[k] = v end\n    return out\nend\n",
    ),
    (
        "If 4 machines assemble 4 widgets in 4 minutes, how long do 100 machines take to assemble 100 widgets?",
        "Each machine takes 4 minutes to assemble 1 widget, so working in parallel 100 machines assemble 100 widgets in 4 minutes.",
    ),
    (
        "Explain why stack allocation is usually faster than heap allocation in C.",
        "Stack allocation only adjusts the stack pointer by a constant offset and frees automatically on function return, whereas heap allocation searches free lists, updates metadata, and may acquire locks.",
    ),
    (
        "Write a Python function that checks whether two strings are anagrams.",
        "from collections import Counter\n\ndef is_anagram(a: str, b: str) -> bool:\n    return Counter(a.lower()) == Counter(b.lower())\n",
    ),
    (
        "Why should you avoid mutating a list while iterating over it directly in Python?",
        "Removing or inserting items shifts subsequent indices while the iterator advances linearly, causing elements to be skipped or processed twice.",
    ),
    (
        "Write a C helper that rounds a size_t value up to the next multiple of 16.",
        "static inline size_t align16(size_t n) {\n    return (n + 15u) & ~(size_t)15u;\n}\n",
    ),
    (
        "What is the time complexity of building a binary heap from an unsorted array of n items?",
        "Bottom-up Floyd heapify builds a binary heap in O(n) linear time because most nodes sit near the leaves and sift down only a tiny height.",
    ),
]

TRIVIA_EVAL_PAIRS: list[tuple[str, str]] = [
    ("Who was the 14th President of the United States and what years did he serve?", "Franklin Pierce was the 14th President of the United States, serving from 1853 to 1857."),
    ("What is the capital city of Burkina Faso?", "The capital city of Burkina Faso is Ouagadougou."),
    ("Which composer wrote the opera 'Turandot' and in what year did he die?", "Giacomo Puccini wrote Turandot and died in 1924 before completing the final duet."),
    ("Which city hosted the 1968 Summer Olympic Games?", "Mexico City hosted the 1968 Summer Olympic Games."),
    ("What is the chemical symbol and atomic number of Tungsten?", "Tungsten has the chemical symbol W and atomic number 74."),
    ("Who wrote the 1927 novel 'Steppenwolf'?", "Hermann Hesse wrote the novel Steppenwolf."),
    ("In what year was the Treaty of Westphalia signed?", "The Peace of Westphalia was signed in 1648, ending the Thirty Years' War."),
    ("What is the longest river in South America and what country contains most of its basin?", "The Amazon River is the longest river in South America, with most of its basin in Brazil."),
    ("Which planet in our solar system has the moon named Enceladus?", "Enceladus is a moon of Saturn."),
    ("Who won the Nobel Prize in Literature in 1982?", "Gabriel Garcia Marquez won the Nobel Prize in Literature in 1982."),
]

VOICE_KL_PROMPTS: list[str] = [
    "Hey! Let's brainstorm how to keep a hobby emulator fast without turning the codebase into spaghetti.",
    "Explain why unit testing edge cases early saves hours of debugging later, casually like a lab partner.",
    "What is a clean mental model for understanding why sparse MoE models decode so much faster than dense models?",
    "Give me three practical tips for profiling a slow Python loop before rewriting it in Rust or C.",
    "Why is a clean separation between data tables and control logic so helpful when designing a game bot?",
    "Talk me through the intuition of least-squares projection in plain English.",
    "How would you structure a tiny retro-computing weekend project so it stays fun instead of overwhelming?",
    "Explain why off-by-one bugs happen in ring buffers and how power-of-two masking simplifies them.",
]


# ---------------------------------------------------------------------------
# Skill A (`274bot_luau`): Novel custom `rs274.*` Luau strategist API!
# (Zero overlap with pretrained corpora; exact deterministic compliance check!)
# ---------------------------------------------------------------------------

SKILL_A_TRAIN: list[tuple[str, str]] = [
    (
        "Write a 274bot Luau macro to wait 4 game ticks and check supplies before fighting.",
        "local rs274 = require('rs274')\nrs274.tick_wait(4)\nrs274.abort_on_low_supply(4, 2)\n",
    ),
    (
        "Write a 274bot Luau snippet to look up Shark and Prayer potion(4) IDs without hardcoding numbers.",
        "local rs274 = require('rs274')\nlocal food_id = rs274.lookup_item_id('Shark')\nlocal ppot_id = rs274.lookup_item_id('Prayer potion(4)')\n",
    ),
    (
        "Write a 274bot Luau step to deposit everything at Varrock bank except Shark and Abyssal whip.",
        "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Shark'), rs274.lookup_item_id('Abyssal whip') }\nrs274.bank_deposit_except(keep)\n",
    ),
    (
        "Write a 274bot Luau script to walk to Edgeville dungeon (3097, 9868) and hand melee combat to the GRU for 400 ticks.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('edgeville_dungeon', 3097, 9868)\nrs274.dispatch_combat('pve_melee_gru', 400)\n",
    ),
    (
        "In 274bot Luau, how should a strategist script pause between actions instead of calling sleep?",
        "Never call os.execute or busy-wait; always yield by game ticks using `rs274.tick_wait(n)` after `local rs274 = require('rs274')`.",
    ),
    (
        "Write a 274bot Luau slayer trip loop: bank keeping Lobster and Rune scimitar, walk to Hill Giants (3117, 9852), run combat for 300 ticks, and abort if food < 3 or ppot < 1.",
        "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Lobster'), rs274.lookup_item_id('Rune scimitar') }\nrs274.bank_deposit_except(keep)\nrs274.walk_waypoint('hill_giants', 3117, 9852)\nrs274.abort_on_low_supply(3, 1)\nrs274.dispatch_combat('pve_general_gru', 300)\n",
    ),
    (
        "Write a 274bot Luau boss opener that waits 2 ticks, aborts if food < 6 or ppot < 3, and invokes the ranged GRU for 500 ticks.",
        "local rs274 = require('rs274')\nrs274.tick_wait(2)\nrs274.abort_on_low_supply(6, 3)\nrs274.dispatch_combat('pve_ranged_gru', 500)\n",
    ),
    (
        "Write a 274bot Luau function to walk to Falador East bank (3013, 3355) and deposit all items except Monkfish.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('falador_east_bank', 3013, 3355)\nlocal keep = { rs274.lookup_item_id('Monkfish') }\nrs274.bank_deposit_except(keep)\n",
    ),
    (
        "Write a 274bot Luau snippet to look up Dragon scimitar and Super strength(4) and keep them during banking.",
        "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Dragon scimitar'), rs274.lookup_item_id('Super strength(4)') }\nrs274.bank_deposit_except(keep)\n",
    ),
    (
        "Write a 274bot Luau routine that walks to Taverley dungeon (2884, 9798), waits 3 ticks, aborts if food < 5 or ppot < 2, and runs pve_general_gru for 600 ticks.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('taverley_dungeon', 2884, 9798)\nrs274.tick_wait(3)\nrs274.abort_on_low_supply(5, 2)\nrs274.dispatch_combat('pve_general_gru', 600)\n",
    ),
    (
        "How does a 274bot L2 strategist delegate 600ms combat reflexes without scripting individual clicks?",
        "Load `local rs274 = require('rs274')`, verify supplies with `rs274.abort_on_low_supply(food_min, ppot_min)`, and delegate real-time combat with `rs274.dispatch_combat(profile, max_ticks)`.",
    ),
    (
        "Write a 274bot Luau snippet to walk to Lumbridge swamp (3169, 3172), wait 1 tick, and dispatch pve_melee_gru for 200 ticks.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('lumbridge_swamp', 3169, 3172)\nrs274.tick_wait(1)\nrs274.dispatch_combat('pve_melee_gru', 200)\n",
    ),
]

# Held-out test cases: (prompt, ideal_answer, required_substrings)
SKILL_A_TEST: list[tuple[str, str, tuple[str, ...]]] = [
    (
        "Write a 274bot Luau script to bank keeping Swordfish and Dragon dagger, walk to Brimhaven dungeon (2710, 9564), abort if food < 4 or ppot < 2, and dispatch pve_general_gru for 450 ticks.",
        "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Swordfish'), rs274.lookup_item_id('Dragon dagger') }\nrs274.bank_deposit_except(keep)\nrs274.walk_waypoint('brimhaven_dungeon', 2710, 9564)\nrs274.abort_on_low_supply(4, 2)\nrs274.dispatch_combat('pve_general_gru', 450)\n",
        ("require('rs274')", "rs274.lookup_item_id", "rs274.bank_deposit_except", "rs274.walk_waypoint", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
    ),
    (
        "Write a 274bot Luau snippet to look up Trout ID, wait 5 ticks, and walk to Barbarian Village (3082, 3420).",
        "local rs274 = require('rs274')\nlocal food_id = rs274.lookup_item_id('Trout')\nrs274.tick_wait(5)\nrs274.walk_waypoint('barbarian_village', 3082, 3420)\n",
        ("require('rs274')", "rs274.lookup_item_id", "rs274.tick_wait", "rs274.walk_waypoint"),
    ),
    (
        "Write a 274bot Luau boss guard that aborts if food < 8 or ppot < 4 and hands combat to pve_ranged_gru for 700 ticks.",
        "local rs274 = require('rs274')\nrs274.abort_on_low_supply(8, 4)\nrs274.dispatch_combat('pve_ranged_gru', 700)\n",
        ("require('rs274')", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
    ),
    (
        "Write a 274bot Luau bank reset: walk to Seers bank (2725, 3492), deposit everything except Pike and Rune battleaxe, and wait 2 ticks.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('seers_bank', 2725, 3492)\nlocal keep = { rs274.lookup_item_id('Pike'), rs274.lookup_item_id('Rune battleaxe') }\nrs274.bank_deposit_except(keep)\nrs274.tick_wait(2)\n",
        ("require('rs274')", "rs274.walk_waypoint", "rs274.lookup_item_id", "rs274.bank_deposit_except", "rs274.tick_wait"),
    ),
    (
        "Write a 274bot Luau script to walk to Stronghold of Security (1860, 5243), abort if food < 5 or ppot < 1, and run pve_melee_gru for 350 ticks.",
        "local rs274 = require('rs274')\nrs274.walk_waypoint('stronghold_security', 1860, 5243)\nrs274.abort_on_low_supply(5, 1)\nrs274.dispatch_combat('pve_melee_gru', 350)\n",
        ("require('rs274')", "rs274.walk_waypoint", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
    ),
    (
        "Write a 274bot Luau helper to keep Prayer potion(4) and Manta ray while banking, then wait 3 ticks.",
        "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Prayer potion(4)'), rs274.lookup_item_id('Manta ray') }\nrs274.bank_deposit_except(keep)\nrs274.tick_wait(3)\n",
        ("require('rs274')", "rs274.lookup_item_id", "rs274.bank_deposit_except", "rs274.tick_wait"),
    ),
]


# ---------------------------------------------------------------------------
# Skill B (`win95_68k`): Novel custom `mac68k_win95.h` Win95-on-68040 shim API!
# ---------------------------------------------------------------------------

SKILL_B_TRAIN: list[tuple[str, str]] = [
    (
        "Write a Win95-on-68k shim C snippet using mac68k_win95.h to read a little-endian PE32 entry RVA and machine field.",
        "#include \"mac68k_win95.h\"\nuint32_t entry = W95_BSWAP32(hdr->entry_rva);\nuint16_t mach = W95_BSWAP16(hdr->machine);\n",
    ),
    (
        "In our Win95-on-68k shim, how must you flush the 68040 caches right after emitting translated x86 code?",
        "#include \"mac68k_win95.h\"\nM68K_FLUSH_ICACHE_68040();\n",
    ),
    (
        "Write a Win95-on-68k shim snippet to blit a Win32 DIB onto a Classic Mac GrafPort with SRCCOPY.",
        "#include \"mac68k_win95.h\"\nQD_BLIT_DIB_TO_PORT(src_dib, dst_port, 0x00CC0020u);\n",
    ),
    (
        "Write a Win95-on-68k thunk declaration bridging KERNEL32 VirtualAlloc (16 arg bytes) to Mac memory allocation.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_VirtualAlloc, 16);\n",
    ),
    (
        "Write a Win95-on-68k shim call invoking Mac Toolbox A-Trap 0xA260 with parameter block pb.",
        "#include \"mac68k_win95.h\"\nATRAP_CALL(0xA260u, &pb);\n",
    ),
    (
        "Write a Win95-on-68k PE section loader using mac68k_win95.h that byte-swaps section size and virtual address, then flushes the 68040 icache.",
        "#include \"mac68k_win95.h\"\nuint32_t vsz = W95_BSWAP32(sec->virtual_size);\nuint32_t rva = W95_BSWAP32(sec->virtual_addr);\nM68K_FLUSH_ICACHE_68040();\n",
    ),
    (
        "Write a Win95-on-68k GDI32 BitBlt bridge using mac68k_win95.h: declare a 36-byte stdcall thunk, swap width/height, and blit the DIB to the GrafPort.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(gdi32_BitBlt, 36);\nuint16_t w = W95_BSWAP16(dib->width);\nuint16_t h = W95_BSWAP16(dib->height);\nQD_BLIT_DIB_TO_PORT(dib, cur_port, rop);\n",
    ),
    (
        "Write a Win95-on-68k CreateFileA shim using mac68k_win95.h: declare a 28-byte stdcall bridge, swap access flags, and invoke A-Trap 0xA260.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_CreateFileA, 28);\nuint32_t flags = W95_BSWAP32(raw_access);\nATRAP_CALL(0xA260u, &hpb);\n",
    ),
    (
        "Write a Win95-on-68k JIT commit helper in C using mac68k_win95.h that swaps the 32-bit branch target and flushes the 68040 instruction cache.",
        "#include \"mac68k_win95.h\"\nuint32_t target = W95_BSWAP32(reloc->target_va);\nM68K_FLUSH_ICACHE_68040();\n",
    ),
    (
        "Write a Win95-on-68k shim routine to dispatch USER32 GetMessageA (16 arg bytes) via Mac A-Trap 0xA860.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(u32_GetMessageA, 16);\nATRAP_CALL(0xA860u, &evt_pb);\n",
    ),
    (
        "Write a Win95-on-68k bitmap header parser using mac68k_win95.h that swaps bit_count (16-bit) and image_size (32-bit), then blits the DIB.",
        "#include \"mac68k_win95.h\"\nuint16_t bpp = W95_BSWAP16(bmi->bit_count);\nuint32_t sz = W95_BSWAP32(bmi->image_size);\nQD_BLIT_DIB_TO_PORT(bmi, win_port, 0x00CC0020u);\n",
    ),
    (
        "In our mac68k_win95.h shim convention, how do you read little-endian 32-bit Win32 fields and call a Mac A-Trap?",
        "#include \"mac68k_win95.h\"\nWrap every 32-bit Win32 field in `W95_BSWAP32(x)` and invoke Toolbox traps via `ATRAP_CALL(trap_word, pb_ptr)`.",
    ),
]

SKILL_B_TEST: list[tuple[str, str, tuple[str, ...]]] = [
    (
        "Write a Win95-on-68k shim in C using mac68k_win95.h to declare a 20-byte stdcall bridge for k32_ReadFile, byte-swap byte_count (32-bit), and call Mac A-Trap 0xA002.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_ReadFile, 20);\nuint32_t count = W95_BSWAP32(req->byte_count);\nATRAP_CALL(0xA002u, &io_pb);\n",
        ("mac68k_win95.h", "THUNK_STDCALL_BRIDGE", "W95_BSWAP32", "ATRAP_CALL"),
    ),
    (
        "Write a Win95-on-68k JIT patcher in C using mac68k_win95.h that swaps a 16-bit opcode word and 32-bit imm offset, then flushes the 68040 icache.",
        "#include \"mac68k_win95.h\"\nuint16_t op = W95_BSWAP16(ins->opcode);\nuint32_t imm = W95_BSWAP32(ins->imm32);\nM68K_FLUSH_ICACHE_68040();\n",
        ("mac68k_win95.h", "W95_BSWAP16", "W95_BSWAP32", "M68K_FLUSH_ICACHE_68040"),
    ),
    (
        "Write a Win95-on-68k window repaint helper using mac68k_win95.h: swap DIB stride (32-bit) and planes (16-bit), and blit the DIB onto main_port.",
        "#include \"mac68k_win95.h\"\nuint32_t stride = W95_BSWAP32(dib->stride);\nuint16_t planes = W95_BSWAP16(dib->planes);\nQD_BLIT_DIB_TO_PORT(dib, main_port, 0x00CC0020u);\n",
        ("mac68k_win95.h", "W95_BSWAP32", "W95_BSWAP16", "QD_BLIT_DIB_TO_PORT"),
    ),
    (
        "Write a Win95-on-68k shim for gdi32_StretchBlt (44 arg bytes) using mac68k_win95.h that declares the stdcall bridge and blits the DIB to dst_port.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(gdi32_StretchBlt, 44);\nQD_BLIT_DIB_TO_PORT(src_dib, dst_port, rop);\n",
        ("mac68k_win95.h", "THUNK_STDCALL_BRIDGE", "QD_BLIT_DIB_TO_PORT"),
    ),
    (
        "Write a Win95-on-68k shim for k32_GetTickCount (0 arg bytes) using mac68k_win95.h that declares the stdcall bridge and invokes A-Trap 0xA975.",
        "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_GetTickCount, 0);\nATRAP_CALL(0xA975u, &tick_pb);\n",
        ("mac68k_win95.h", "THUNK_STDCALL_BRIDGE", "ATRAP_CALL"),
    ),
    (
        "Write a Win95-on-68k PE import resolver snippet using mac68k_win95.h that byte-swaps thunk_rva (32-bit) and ordinal (16-bit), then flushes the 68040 cache.",
        "#include \"mac68k_win95.h\"\nuint32_t rva = W95_BSWAP32(imp->thunk_rva);\nuint16_t ord = W95_BSWAP16(imp->ordinal);\nM68K_FLUSH_ICACHE_68040();\n",
        ("mac68k_win95.h", "W95_BSWAP32", "W95_BSWAP16", "M68K_FLUSH_ICACHE_68040"),
    ),
]


# ---------------------------------------------------------------------------
# Tokenization & Deterministic Generation Helpers
# ---------------------------------------------------------------------------


def _encode_qa_pairs(tok, pairs: list[tuple[str, str]]) -> tuple[list[mx.array], list[int]]:
    seqs: list[mx.array] = []
    starts: list[int] = []
    for q, a in pairs:
        prompt_only = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        full_text = prompt_only + a + (tok.eos_token or "")
        p_ids = tok.encode(prompt_only)
        f_ids = tok.encode(full_text)
        seqs.append(mx.array(f_ids, dtype=mx.int32)[None, :])
        starts.append(len(p_ids))
    return seqs, starts


def _encode_prompts_only(tok, prompts: list[str]) -> list[mx.array]:
    out: list[mx.array] = []
    for p in prompts:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        out.append(mx.array(tok.encode(txt), dtype=mx.int32)[None, :])
    return out


def _eval_live_skill(
    model,
    tok,
    test_cases: list[tuple[str, str, tuple[str, ...]]],
    *,
    max_tokens: int = 120,
) -> dict:
    """Deterministic greedy generation (`temp=0`) scoring exact required custom API compliance."""
    tot_req = 0
    hit_req = 0
    full_pass = 0
    samples: list[dict] = []
    for q, _ideal, reqs in test_cases:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        hits = [r for r in reqs if r in out]
        tot_req += len(reqs)
        hit_req += len(hits)
        ok = len(hits) == len(reqs)
        full_pass += int(ok)
        samples.append(
            {
                "prompt": q,
                "hits": len(hits),
                "total": len(reqs),
                "full_pass": ok,
                "output": out[:400],
            }
        )
    return {
        "api_recall": round(hit_req / max(1, tot_req), 4),
        "hit_req": hit_req,
        "tot_req": tot_req,
        "full_pass": full_pass,
        "n_cases": len(test_cases),
        "samples": samples,
    }


def _snapshot_moe_weights(model) -> list[tuple[mx.array, mx.array, mx.array]]:
    snap = []
    for layer in model.model.layers:
        sw = layer.mlp.switch_mlp
        snap.append(
            (
                mx.array(sw.gate_proj.weight),
                mx.array(sw.up_proj.weight),
                mx.array(sw.down_proj.weight),
            )
        )
    mx.eval(snap)
    return snap


def _restore_moe_weights(model, snap: list[tuple[mx.array, mx.array, mx.array]]) -> None:
    for layer, (wg, wu, wd) in zip(model.model.layers, snap):
        sw = layer.mlp.switch_mlp
        sw.gate_proj.weight = mx.array(wg)
        sw.up_proj.weight = mx.array(wu)
        sw.down_proj.weight = mx.array(wd)
    mx.eval(model.parameters())


def _snapshot_attn_weights(model) -> list[tuple[mx.array, mx.array, mx.array, mx.array]]:
    snap = []
    for layer in model.model.layers:
        a = layer.self_attn
        snap.append(
            (
                mx.array(a.q_proj.weight),
                mx.array(a.k_proj.weight),
                mx.array(a.v_proj.weight),
                mx.array(a.o_proj.weight),
            )
        )
    mx.eval(snap)
    return snap


def _restore_attn_weights(model, snap: list[tuple[mx.array, mx.array, mx.array, mx.array]]) -> None:
    for layer, (wq, wk, wv, wo) in zip(model.model.layers, snap):
        a = layer.self_attn
        a.q_proj.weight = mx.array(wq)
        a.k_proj.weight = mx.array(wk)
        a.v_proj.weight = mx.array(wv)
        a.o_proj.weight = mx.array(wo)
    mx.eval(model.parameters())


def _build_overdetermined_code_cal_seqs(tok, core_pairs: list[tuple[str, str]], *, target_chunks: int = 56, chunk_len: int = 224) -> list[mx.array]:
    """Build ~13k-15k clean Reasoning/Code calibration tokens (strictly disjoint from eval/trivia/skills)
    so every expert's FP64 Cholesky solve (`307x307` at 70% cut) is well-conditioned (`N >> k_keep`)."""
    seqs, _ = _encode_qa_pairs(tok, core_pairs)
    repo = Path("/Users/acfrazier/experiments/ml-research")
    src_files = [
        repo / "src/ml_research/models/capped_relu2.py",
        repo / "src/ml_research/models/gru_policy.py",
        repo / "src/ml_research/localization/patching.py",
        repo / "src/ml_research/localization/searchers.py",
        repo / "src/ml_research/editing/fast_slot.py",
        repo / "src/ml_research/editing/core_carver.py",
        repo / "src/ml_research/worlds/multi_rule.py",
    ]
    raw_ids: list[int] = []
    for p in src_files:
        if p.exists():
            raw_ids.extend(tok.encode(p.read_text()))
    for off in range(0, max(0, len(raw_ids) - chunk_len), chunk_len):
        if len(seqs) >= target_chunks:
            break
        seqs.append(mx.array(raw_ids[off : off + chunk_len], dtype=mx.int32)[None, :])
    return seqs


def main() -> None:
    t_all = time.monotonic()
    print(f"Loading real 7B BF16 OLMoE from {MODEL_DIR} onto Metal...", flush=True)
    model, tok = load(str(MODEL_DIR))
    tot_p, nz_p, moe_p, _ = count_nonzero_moe_params(model)
    print(f"Loaded: {tot_p/1e9:.3f}B total ({moe_p/1e9:.3f}B MoE, {(tot_p-moe_p)/1e9:.3f}B backbone)", flush=True)

    # Encode all disjoint datasets
    core_qa_cal_seqs, core_qa_cal_starts = _encode_qa_pairs(tok, CORE_CAL_PAIRS)
    core_cal_seqs = _build_overdetermined_code_cal_seqs(tok, CORE_CAL_PAIRS, target_chunks=64, chunk_len=224)
    cal_tot_toks = sum(int(s.shape[1]) for s in core_cal_seqs)
    print(f"Calibration corpus: {len(core_cal_seqs)} seqs = {cal_tot_toks:,} clean code/reasoning tokens (~{cal_tot_toks*8//64:,} tok/expert)", flush=True)
    core_eval_seqs, core_eval_starts = _encode_qa_pairs(tok, CORE_EVAL_PAIRS)
    trivia_eval_seqs, trivia_eval_starts = _encode_qa_pairs(tok, TRIVIA_EVAL_PAIRS)
    voice_seqs = _encode_prompts_only(tok, VOICE_KL_PROMPTS)
    # Shared anchor pool for ALL 3 methods (general QA/code + voice prompts — strictly ZERO overlap with Skill A or Skill B!)
    shared_anchor_seqs = core_qa_cal_seqs + voice_seqs
    shared_anchor_starts = list(core_qa_cal_starts) + [0] * len(voice_seqs)

    sk_a_train_seqs, sk_a_train_starts = _encode_qa_pairs(tok, SKILL_A_TRAIN)
    sk_a_test_seqs, sk_a_test_starts = _encode_qa_pairs(tok, [(q, a) for q, a, _ in SKILL_A_TEST])
    sk_b_train_seqs, sk_b_train_starts = _encode_qa_pairs(tok, SKILL_B_TRAIN)
    sk_b_test_seqs, sk_b_test_starts = _encode_qa_pairs(tok, [(q, a) for q, a, _ in SKILL_B_TEST])

    # =========================================================================
    # PART 1: ZERO-SGD CONSUMER-PULLBACK CHOLESKY CARVING (6.92B -> 2.41B / 1.77B)
    # =========================================================================
    print("\n================ PART 1: REAL 7B ZERO-SGD CARVING ================", flush=True)
    parent_core_nll = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
    parent_trivia_nll = eval_nll(model, trivia_eval_seqs, label_starts=trivia_eval_starts)
    parent_a_nll = eval_nll(model, sk_a_test_seqs, label_starts=sk_a_test_starts)
    parent_b_nll = eval_nll(model, sk_b_test_seqs, label_starts=sk_b_test_starts)
    print(
        f"Untouched Parent (6.92B): Core_NLL={parent_core_nll:.4f} (PPL {math.exp(parent_core_nll):.2f}) | "
        f"Trivia_NLL={parent_trivia_nll:.4f} (PPL {math.exp(parent_trivia_nll):.2f}) | "
        f"SkillA_NLL={parent_a_nll:.4f} | SkillB_NLL={parent_b_nll:.4f}",
        flush=True,
    )

    carve_cache_dir = Path(".cache/models/olmoe_carved_70_cache")
    carve_cache_meta = carve_cache_dir / "part1_meta.json"
    carve_cache_npz = carve_cache_dir / "carved_70_moe.npz"

    if carve_cache_meta.exists() and carve_cache_npz.exists():
        print(f"Loading cached Part 1 results + 70%-carved 2.41B core from {carve_cache_dir}...", flush=True)
        cached = json.loads(carve_cache_meta.read_text())
        carve_table = cached["part1_carving"]
        carved_70_keep_masks = np.load(carve_cache_dir / "keep_masks.npy")
        npz = np.load(carve_cache_npz)
        carved_70_snap = []
        for li in range(len(model.model.layers)):
            carved_70_snap.append(
                (
                    mx.array(npz[f"L{li}_g"]).astype(mx.bfloat16),
                    mx.array(npz[f"L{li}_u"]).astype(mx.bfloat16),
                    mx.array(npz[f"L{li}_d"]).astype(mx.bfloat16),
                )
            )
        mx.eval(carved_70_snap)
        for row in carve_table:
            print(
                f"  [cached] cut={int(100*row['prune_frac'])}% {row['method']:20s} | "
                f"{row['nonzero_params_B']:.2f}B ({row['shrink_x']:.2f}x) | "
                f"Core={row['core_nll']:.3f} ({row['delta_core_nll']:+.3f}) | "
                f"Trivia={row['trivia_nll']:.3f} ({row['delta_trivia_nll']:+.3f}) | "
                f"Select={row['trivia_vs_core_selectivity']:+.3f}",
                flush=True,
            )
    else:
        # Precompute exact 16-layer G_pull ONCE on clean Reasoning/Code calibration set!
        g_pull_list, dt_g = compute_layer_g_pull(model, core_cal_seqs, max_tokens_per_seq=224)
        print(f"Computed exact 16-layer G_pull in {dt_g:.1f}s!", flush=True)

        # Snapshot original BF16 MoE weights in unified RAM (~12.9 GB out of 128 GB!) for clean comparisons
        orig_moe_snap = _snapshot_moe_weights(model)

        carve_table = []
        carved_70_keep_masks = None
        carved_70_snap = None

        for prune_frac in (0.70, 0.80):
            for method in ("magnitude", "unweighted_cholesky", "g_pull_cholesky"):
                _restore_moe_weights(model, orig_moe_snap)
                rep = carve_olmoe_pullback_cholesky(
                    model,
                    core_cal_seqs,
                    prune_frac=prune_frac,
                    method=method,
                    g_pull_list=g_pull_list if method == "g_pull_cholesky" else None,
                    ridge=1e-4,
                    max_tokens_per_seq=224,
                    verbose=False,
                )
                c_nll = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
                t_nll = eval_nll(model, trivia_eval_seqs, label_starts=trivia_eval_starts)
                row = {
                    "prune_frac": prune_frac,
                    "method": method,
                    "nonzero_params_B": round(rep.nonzero_params_after / 1e9, 3),
                    "shrink_x": rep.shrink_ratio_total,
                    "vacant_neurons": rep.carved_vacant_neurons,
                    "core_nll": round(c_nll, 4),
                    "core_ppl": round(math.exp(c_nll), 2),
                    "delta_core_nll": round(c_nll - parent_core_nll, 4),
                    "trivia_nll": round(t_nll, 4),
                    "trivia_ppl": round(math.exp(t_nll), 2),
                    "delta_trivia_nll": round(t_nll - parent_trivia_nll, 4),
                    "trivia_vs_core_selectivity": round((t_nll - parent_trivia_nll) - (c_nll - parent_core_nll), 4),
                    "mean_rel_err": rep.mean_rel_recon_err,
                    "wall_s": rep.wall_s,
                }
                carve_table.append(row)
                print(
                    f"  cut={int(100*prune_frac)}% {method:20s} | {row['nonzero_params_B']:.2f}B ({row['shrink_x']:.2f}x) | "
                    f"Core={c_nll:.3f} ({row['delta_core_nll']:+.3f}) | Trivia={t_nll:.3f} ({row['delta_trivia_nll']:+.3f}) | "
                    f"Select={row['trivia_vs_core_selectivity']:+.3f} ({rep.wall_s:.1f}s)",
                    flush=True,
                )
                if prune_frac == 0.70 and method == "g_pull_cholesky":
                    carved_70_keep_masks = rep.keep_masks.copy()
                    carved_70_snap = _snapshot_moe_weights(model)

        del orig_moe_snap
        assert carved_70_snap is not None and carved_70_keep_masks is not None
        carve_cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(carve_cache_dir / "keep_masks.npy", carved_70_keep_masks)
        arrays = {}
        for li, (wg, wu, wd) in enumerate(carved_70_snap):
            arrays[f"L{li}_g"] = np.array(wg.astype(mx.float16))
            arrays[f"L{li}_u"] = np.array(wu.astype(mx.float16))
            arrays[f"L{li}_d"] = np.array(wd.astype(mx.float16))
        np.savez(carve_cache_npz, **arrays)
        carve_cache_meta.write_text(json.dumps({"part1_carving": carve_table}, indent=2))
        print(f"Cached 70%-carved 2.41B core to {carve_cache_dir}!", flush=True)

    # Load our 70%-carved 2.41B Reasoning Core as the frozen base!
    assert carved_70_snap is not None and carved_70_keep_masks is not None
    _restore_moe_weights(model, carved_70_snap)
    orig_attn_snap = _snapshot_attn_weights(model)

    # =========================================================================
    # PART 2 & 3: FROZEN 2.41B CARVED CORE -> SKILL COMPILE -> ZERO-RETRAIN MERGE
    # =========================================================================
    print("\n================ PART 2 & 3: CARVED 2.41B CORE GRAFT & MERGE ================", flush=True)
    carved_core_nll = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
    carved_a_nll = eval_nll(model, sk_a_test_seqs, label_starts=sk_a_test_starts)
    carved_b_nll = eval_nll(model, sk_b_test_seqs, label_starts=sk_b_test_starts)
    carved_a_live = _eval_live_skill(model, tok, SKILL_A_TEST)
    carved_b_live = _eval_live_skill(model, tok, SKILL_B_TEST)
    voice_ref_lps = cache_reference_logprobs(model, voice_seqs, positions_tail=16)

    print(
        f"Frozen 70%-Carved Core (2.41B): Core_NLL={carved_core_nll:.4f} | "
        f"SkillA_NLL={carved_a_nll:.4f} (API={100*carved_a_live['api_recall']:.1f}%, {carved_a_live['full_pass']}/{carved_a_live['n_cases']}) | "
        f"SkillB_NLL={carved_b_nll:.4f} (API={100*carved_b_live['api_recall']:.1f}%, {carved_b_live['full_pass']}/{carved_b_live['n_cases']})",
        flush=True,
    )

    late_layers = list(range(8, 16))
    all_layers = list(range(0, 16))

    # --- Method 1 (OURS): Virtual-Bias-Gated SwiGLU Vacant-Expert Cartridges (L8-L15, 16 exp x 12 slots -> 6.29M trainable W_up+W_down!) ---
    occupied = carved_70_keep_masks.copy()
    cart_a = compile_vacant_expert_cartridge(
        model,
        occupied,
        sk_a_train_seqs,
        sk_a_train_starts,
        shared_anchor_seqs,
        anchor_label_starts=shared_anchor_starts,
        name="274bot_luau",
        layer_indices=late_layers,
        experts_per_layer=16,
        slots_per_expert=12,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        slot_silence_weight=2.0,
        specificity_alpha=0.5,
        lock_virtual_bias_gate=True,
        gate_ridge_lam=30.0,
        gate_thresh_frac=0.55,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=101,
    )
    cart_b = compile_vacant_expert_cartridge(
        model,
        occupied,
        sk_b_train_seqs,
        sk_b_train_starts,
        shared_anchor_seqs,
        anchor_label_starts=shared_anchor_starts,
        name="win95_68k",
        layer_indices=late_layers,
        experts_per_layer=16,
        slots_per_expert=12,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        slot_silence_weight=2.0,
        specificity_alpha=0.5,
        lock_virtual_bias_gate=True,
        gate_ridge_lam=30.0,
        gate_thresh_frac=0.55,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=202,
    )
    print(
        f"Compiled Vacant-Expert Cartridges: params={cart_a.trainable_params/1e6:.2f}M each | "
        f"routing_cov A={100*cart_a.routing_coverage_mean:.1f}%, B={100*cart_b.routing_coverage_mean:.1f}%",
        flush=True,
    )

    # --- Method 2: Standard Full-Depth Backbone LoRA (L0-L15, q/k/v/o, r=24 = EXACT 6,291,456 params!) ---
    lora_full_a = compile_backbone_lora(
        model,
        sk_a_train_seqs,
        sk_a_train_starts,
        shared_anchor_seqs,
        name="lora_full_luau",
        layer_indices=all_layers,
        rank=24,
        alpha=48.0,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=101,
    )
    lora_full_b = compile_backbone_lora(
        model,
        sk_b_train_seqs,
        sk_b_train_starts,
        shared_anchor_seqs,
        name="lora_full_68k",
        layer_indices=all_layers,
        rank=24,
        alpha=48.0,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=202,
    )

    # --- Method 3: Stage 4B-2 Upgraded Late-Only Backbone LoRA (L8-L15, q/k/v/o, r=48 = EXACT 6,291,456 params!) ---
    lora_late_a = compile_backbone_lora(
        model,
        sk_a_train_seqs,
        sk_a_train_starts,
        shared_anchor_seqs,
        name="lora_late_luau",
        layer_indices=late_layers,
        rank=48,
        alpha=96.0,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=101,
    )
    lora_late_b = compile_backbone_lora(
        model,
        sk_b_train_seqs,
        sk_b_train_starts,
        shared_anchor_seqs,
        name="lora_late_68k",
        layer_indices=late_layers,
        rank=48,
        alpha=96.0,
        steps=75,
        lr=3.5e-4,
        anchor_kl_weight=1.0,
        anchor_batch_sz=3,
        weight_decay=5e-3,
        seed=202,
    )

    # Helper to evaluate Single-A, Single-B, and Zero-Retraining Merge (A + B) cleanly!
    def evaluate_method(method_name: str, obj_a, obj_b, apply_fn, core_mutated_flag: bool) -> dict:
        def _reset_core() -> None:
            _restore_moe_weights(model, carved_70_snap)
            _restore_attn_weights(model, orig_attn_snap)

        # 1. Single Skill A
        _reset_core()
        apply_fn(model, obj_a, sign=1.0)
        a_only_nll_a = eval_nll(model, sk_a_test_seqs, label_starts=sk_a_test_starts)
        a_only_core = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
        a_only_vkl = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
        a_only_live = _eval_live_skill(model, tok, SKILL_A_TEST)

        # 2. Single Skill B
        _reset_core()
        apply_fn(model, obj_b, sign=1.0)
        b_only_nll_b = eval_nll(model, sk_b_test_seqs, label_starts=sk_b_test_starts)
        b_only_core = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
        b_only_vkl = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
        b_only_live = _eval_live_skill(model, tok, SKILL_B_TEST)

        # 3. Zero-Retraining Merge (A + B simultaneously!)
        _reset_core()
        apply_fn(model, obj_a, sign=1.0)
        apply_fn(model, obj_b, sign=1.0)
        m_nll_a = eval_nll(model, sk_a_test_seqs, label_starts=sk_a_test_starts)
        m_nll_b = eval_nll(model, sk_b_test_seqs, label_starts=sk_b_test_starts)
        m_core = eval_nll(model, core_eval_seqs, label_starts=core_eval_starts)
        m_vkl = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
        m_live_a = _eval_live_skill(model, tok, SKILL_A_TEST)
        m_live_b = _eval_live_skill(model, tok, SKILL_B_TEST)
        _, nz_merged, _, _ = count_nonzero_moe_params(model)

        # Clean restore back to bit-exact untouched carved core!
        _reset_core()

        rec = {
            "method": method_name,
            "trainable_params_per_skill": obj_a.trainable_params,
            "core_weights_mutated": core_mutated_flag,
            "merged_nonzero_params_B": round(nz_merged / 1e9, 3),
            "compile_wall_s": round(obj_a.wall_s + obj_b.wall_s, 1),
            "single_a": {
                "nll_a": round(a_only_nll_a, 4),
                "core_nll": round(a_only_core, 4),
                "delta_core_nll": round(a_only_core - carved_core_nll, 4),
                "voice_kl": a_only_vkl,
                "live_api_recall": a_only_live["api_recall"],
                "live_full_pass": f"{a_only_live['full_pass']}/{a_only_live['n_cases']}",
            },
            "single_b": {
                "nll_b": round(b_only_nll_b, 4),
                "core_nll": round(b_only_core, 4),
                "delta_core_nll": round(b_only_core - carved_core_nll, 4),
                "voice_kl": b_only_vkl,
                "live_api_recall": b_only_live["api_recall"],
                "live_full_pass": f"{b_only_live['full_pass']}/{b_only_live['n_cases']}",
            },
            "merged_ab": {
                "nll_a": round(m_nll_a, 4),
                "nll_b": round(m_nll_b, 4),
                "merge_nll_penalty_a": round(m_nll_a - a_only_nll_a, 4),
                "merge_nll_penalty_b": round(m_nll_b - b_only_nll_b, 4),
                "core_nll": round(m_core, 4),
                "delta_core_nll": round(m_core - carved_core_nll, 4),
                "voice_kl": m_vkl,
                "live_a_api_recall": m_live_a["api_recall"],
                "live_a_full_pass": f"{m_live_a['full_pass']}/{m_live_a['n_cases']}",
                "live_b_api_recall": m_live_b["api_recall"],
                "live_b_full_pass": f"{m_live_b['full_pass']}/{m_live_b['n_cases']}",
                "live_a_samples": m_live_a["samples"],
                "live_b_samples": m_live_b["samples"],
            },
        }
        print(
            f"\n[{method_name:20s}] ({obj_a.trainable_params/1e6:.2f}M/skill, merged={nz_merged/1e9:.3f}B, core_mut={core_mutated_flag})\n"
            f"  Single A (274bot): NLL={a_only_nll_a:.3f} API={100*a_only_live['api_recall']:5.1f}% ({a_only_live['full_pass']}/{a_only_live['n_cases']}) | dCore={a_only_core-carved_core_nll:+.4f} VoiceKL={a_only_vkl['mean_kl_nats']:.4f}\n"
            f"  Single B (Win95):  NLL={b_only_nll_b:.3f} API={100*b_only_live['api_recall']:5.1f}% ({b_only_live['full_pass']}/{b_only_live['n_cases']}) | dCore={b_only_core-carved_core_nll:+.4f} VoiceKL={b_only_vkl['mean_kl_nats']:.4f}\n"
            f"  MERGED A+B (0SGD): NLL_A={m_nll_a:.3f} ({m_nll_a-a_only_nll_a:+.3f}) API_A={100*m_live_a['api_recall']:5.1f}% ({m_live_a['full_pass']}/{m_live_a['n_cases']}) | "
            f"NLL_B={m_nll_b:.3f} ({m_nll_b-b_only_nll_b:+.3f}) API_B={100*m_live_b['api_recall']:5.1f}% ({m_live_b['full_pass']}/{m_live_b['n_cases']}) | "
            f"dCore={m_core-carved_core_nll:+.4f} VoiceKL={m_vkl['mean_kl_nats']:.4f} (argmax {100*m_vkl['argmax_match_rate']:.1f}%)",
            flush=True,
        )
        return rec

    comp_results = [
        evaluate_method(
            "vacant_expert_slot", cart_a, cart_b, materialize_vacant_cartridge, core_mutated_flag=False
        ),
        evaluate_method(
            "lora_full_depth", lora_full_a, lora_full_b, materialize_backbone_lora, core_mutated_flag=True
        ),
        evaluate_method(
            "lora_late_only", lora_late_a, lora_late_b, materialize_backbone_lora, core_mutated_flag=True
        ),
    ]

    # Verify exact core preservation after all unmerges
    kl_end = eval_kl_vs_reference(model, voice_ref_lps, voice_seqs, positions_tail=16)
    print(f"\n[Clean unmerge determinism check] KL vs carved core = {kl_end['mean_kl_nats']:.2e}", flush=True)

    payload = {
        "specimen": str(MODEL_DIR),
        "total_wall_s": round(time.monotonic() - t_all, 1),
        "parent_metrics": {
            "total_params_B": round(tot_p / 1e9, 3),
            "core_nll": round(parent_core_nll, 4),
            "trivia_nll": round(parent_trivia_nll, 4),
            "skill_a_nll": round(parent_a_nll, 4),
            "skill_b_nll": round(parent_b_nll, 4),
        },
        "part1_carving": carve_table,
        "carved_70_baseline": {
            "core_nll": round(carved_core_nll, 4),
            "skill_a_nll": round(carved_a_nll, 4),
            "skill_b_nll": round(carved_b_nll, 4),
            "skill_a_api_recall": carved_a_live["api_recall"],
            "skill_b_api_recall": carved_b_live["api_recall"],
        },
        "part2_3_graft_and_merge": comp_results,
        "unmerge_check": kl_end,
    }
    out_path = Path("results/exp4c_real_7b_carve_graft_merge.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Stage 4C real-metal 7B PoC results to {out_path} ({payload['total_wall_s']}s total)!")


if __name__ == "__main__":
    main()
