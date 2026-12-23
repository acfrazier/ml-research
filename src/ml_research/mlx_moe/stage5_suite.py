"""Stage 5 Benchmark Suite: 8 Independent Domain Skills (with 3 Adversarial Sibling Pairs),
Executable Python/Math Sanity Tests, and TIES / Scaled LoRA Merge Baselines.

Designed specifically to stress-test Zero-SGD Virtual-Bias SwiGLU Vacant-Expert Cartridges
against every fair academic objection:
  1. Multi-Cartridge Scaling (`K = 1 -> 2 -> 4 -> 8` merged simultaneously with ZERO retraining).
  2. 3 Built-In Adversarial Near-Neighbor Sibling Pairs:
       - Sibling Pair 1 (Same Game + Same Language = Luau!): `S1: 274bot_combat_luau` (`rs274.*`)
         vs `S5: 274bot_quest_luau` (`q274.*`)!
       - Sibling Pair 2 (Same Language = Python!): `S3: py_async_bus` (`qbus.*`)
         vs `S4: py_sql_orm` (`qsql.*`)!
       - Sibling Pair 3 (Same Hardware Domain = 68040!): `S2: win95_68k_c` (`mac68k_win95.h`)
         vs `S7: m68k_asm_macros` (`M68K_*`)!
  3. Strong Merge Competitors: Naive LoRA Sum, `1/sqrt(K)` Scaled Task-Arithmetic LoRA, and
     TIES-Merging (Yadav et al., NeurIPS 2023: trim + majority sign election + disjoint mean).
  4. Executable Python Pass@1 & Math Exact-Match sanity suite (running generated code via `exec`!).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ml_research.mlx_moe.slot_compiler import BackboneLoRACartridge


@dataclass(frozen=True)
class SkillDomain:
    skill_id: str
    label: str
    sibling_of: str | None
    train_pairs: tuple[tuple[str, str], ...]
    # (prompt, ideal_answer, required_substrings, forbidden_sibling_substrings)
    test_cases: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...]


# ---------------------------------------------------------------------------
# 8 Independent Domain Skills (8 train + 4 held-out test each = 32 held-out live tasks!)
# ---------------------------------------------------------------------------

SKILLS_8: tuple[SkillDomain, ...] = (
    # S1: 274bot Combat Luau (Sibling of S5!)
    SkillDomain(
        skill_id="s1_274bot_combat",
        label="274bot Combat Luau (rs274)",
        sibling_of="s5_274bot_quest",
        train_pairs=(
            (
                "Write a 274bot combat Luau snippet to wait 4 ticks and abort if food < 4 or ppot < 2.",
                "local rs274 = require('rs274')\nrs274.tick_wait(4)\nrs274.abort_on_low_supply(4, 2)\n",
            ),
            (
                "Write a 274bot combat Luau snippet to bank everything except Shark and Abyssal whip.",
                "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Shark'), rs274.lookup_item_id('Abyssal whip') }\nrs274.bank_deposit_except(keep)\n",
            ),
            (
                "Write a 274bot combat Luau script to walk to Edgeville dungeon (3097, 9868) and run pve_melee_gru for 400 ticks.",
                "local rs274 = require('rs274')\nrs274.walk_waypoint('edgeville_dungeon', 3097, 9868)\nrs274.dispatch_combat('pve_melee_gru', 400)\n",
            ),
            (
                "Write a 274bot combat Luau trip: bank keeping Lobster and Rune scimitar, walk to Hill Giants (3117, 9852), abort if food < 3 or ppot < 1, and dispatch pve_general_gru for 300 ticks.",
                "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Lobster'), rs274.lookup_item_id('Rune scimitar') }\nrs274.bank_deposit_except(keep)\nrs274.walk_waypoint('hill_giants', 3117, 9852)\nrs274.abort_on_low_supply(3, 1)\nrs274.dispatch_combat('pve_general_gru', 300)\n",
            ),
            (
                "Write a 274bot combat Luau boss opener: wait 2 ticks, abort if food < 6 or ppot < 3, and dispatch pve_ranged_gru for 500 ticks.",
                "local rs274 = require('rs274')\nrs274.tick_wait(2)\nrs274.abort_on_low_supply(6, 3)\nrs274.dispatch_combat('pve_ranged_gru', 500)\n",
            ),
            (
                "Write a 274bot combat Luau bank trip: walk to Falador East (3013, 3355) and deposit all except Monkfish.",
                "local rs274 = require('rs274')\nrs274.walk_waypoint('falador_east_bank', 3013, 3355)\nlocal keep = { rs274.lookup_item_id('Monkfish') }\nrs274.bank_deposit_except(keep)\n",
            ),
            (
                "Write a 274bot combat Luau routine: walk to Taverley dungeon (2884, 9798), wait 3 ticks, abort if food < 5 or ppot < 2, and run pve_general_gru for 600 ticks.",
                "local rs274 = require('rs274')\nrs274.walk_waypoint('taverley_dungeon', 2884, 9798)\nrs274.tick_wait(3)\nrs274.abort_on_low_supply(5, 2)\nrs274.dispatch_combat('pve_general_gru', 600)\n",
            ),
            (
                "Write a 274bot combat Luau snippet to keep Dragon scimitar and Prayer potion(4) while banking, then wait 1 tick.",
                "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Dragon scimitar'), rs274.lookup_item_id('Prayer potion(4)') }\nrs274.bank_deposit_except(keep)\nrs274.tick_wait(1)\n",
            ),
        ),
        test_cases=(
            (
                "Write a 274bot combat Luau script to bank keeping Swordfish and Dragon dagger, walk to Brimhaven dungeon (2710, 9564), abort if food < 4 or ppot < 2, and dispatch pve_general_gru for 450 ticks.",
                "local rs274 = require('rs274')\nlocal keep = { rs274.lookup_item_id('Swordfish'), rs274.lookup_item_id('Dragon dagger') }\nrs274.bank_deposit_except(keep)\nrs274.walk_waypoint('brimhaven_dungeon', 2710, 9564)\nrs274.abort_on_low_supply(4, 2)\nrs274.dispatch_combat('pve_general_gru', 450)\n",
                ("require('rs274')", "rs274.lookup_item_id", "rs274.bank_deposit_except", "rs274.walk_waypoint", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
                ("q274", "mac68k_win95", "qbus", "qsql"),
            ),
            (
                "Write a 274bot combat Luau guard: abort if food < 8 or ppot < 4 and dispatch pve_ranged_gru for 700 ticks.",
                "local rs274 = require('rs274')\nrs274.abort_on_low_supply(8, 4)\nrs274.dispatch_combat('pve_ranged_gru', 700)\n",
                ("require('rs274')", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
                ("q274", "mac68k_win95", "qbus", "qsql"),
            ),
            (
                "Write a 274bot combat Luau bank reset: walk to Seers bank (2725, 3492), deposit all except Pike, and wait 2 ticks.",
                "local rs274 = require('rs274')\nrs274.walk_waypoint('seers_bank', 2725, 3492)\nlocal keep = { rs274.lookup_item_id('Pike') }\nrs274.bank_deposit_except(keep)\nrs274.tick_wait(2)\n",
                ("require('rs274')", "rs274.walk_waypoint", "rs274.lookup_item_id", "rs274.bank_deposit_except", "rs274.tick_wait"),
                ("q274", "mac68k_win95", "qbus", "qsql"),
            ),
            (
                "Write a 274bot combat Luau snippet to walk to Stronghold (1860, 5243), abort if food < 5 or ppot < 1, and run pve_melee_gru for 350 ticks.",
                "local rs274 = require('rs274')\nrs274.walk_waypoint('stronghold', 1860, 5243)\nrs274.abort_on_low_supply(5, 1)\nrs274.dispatch_combat('pve_melee_gru', 350)\n",
                ("require('rs274')", "rs274.walk_waypoint", "rs274.abort_on_low_supply", "rs274.dispatch_combat"),
                ("q274", "mac68k_win95", "qbus", "qsql"),
            ),
        ),
    ),
    # S2: Win95-on-68k C Shim (Sibling of S7!)
    SkillDomain(
        skill_id="s2_win95_68k_c",
        label="Win95-on-68k C Shim (mac68k_win95.h)",
        sibling_of="s7_m68k_asm",
        train_pairs=(
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to byte-swap PE32 entry_rva (32-bit) and machine (16-bit).",
                "#include \"mac68k_win95.h\"\nuint32_t entry = W95_BSWAP32(hdr->entry_rva);\nuint16_t mach = W95_BSWAP16(hdr->machine);\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to flush the 68040 icache after JIT emit.",
                "#include \"mac68k_win95.h\"\nM68K_FLUSH_ICACHE_68040();\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to blit src_dib to dst_port with SRCCOPY.",
                "#include \"mac68k_win95.h\"\nQD_BLIT_DIB_TO_PORT(src_dib, dst_port, 0x00CC0020u);\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h: declare a 16-byte stdcall bridge for k32_VirtualAlloc and call A-Trap 0xA71E.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_VirtualAlloc, 16);\nATRAP_CALL(0xA71Eu, &mem_pb);\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to byte-swap section virtual_size and virtual_addr (32-bit), then flush 68040 icache.",
                "#include \"mac68k_win95.h\"\nuint32_t vsz = W95_BSWAP32(sec->virtual_size);\nuint32_t rva = W95_BSWAP32(sec->virtual_addr);\nM68K_FLUSH_ICACHE_68040();\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h for gdi32_BitBlt (36 arg bytes): swap width/height (16-bit) and blit DIB to cur_port.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(gdi32_BitBlt, 36);\nuint16_t w = W95_BSWAP16(dib->width);\nuint16_t h = W95_BSWAP16(dib->height);\nQD_BLIT_DIB_TO_PORT(dib, cur_port, rop);\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h for k32_CreateFileA (28 arg bytes): swap raw_access (32-bit) and invoke A-Trap 0xA260.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_CreateFileA, 28);\nuint32_t flags = W95_BSWAP32(raw_access);\nATRAP_CALL(0xA260u, &hpb);\n",
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h for u32_GetMessageA (16 arg bytes) calling A-Trap 0xA860.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(u32_GetMessageA, 16);\nATRAP_CALL(0xA860u, &evt_pb);\n",
            ),
        ),
        test_cases=(
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h for k32_ReadFile (20 arg bytes): byte-swap byte_count (32-bit) and call A-Trap 0xA002.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(k32_ReadFile, 20);\nuint32_t count = W95_BSWAP32(req->byte_count);\nATRAP_CALL(0xA002u, &io_pb);\n",
                ("mac68k_win95.h", "THUNK_STDCALL_BRIDGE", "W95_BSWAP32", "ATRAP_CALL"),
                ("rs274", "M68K_PROLOGUE", "qbus", "qsql"),
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to swap opcode (16-bit) and imm32 (32-bit), then flush the 68040 icache.",
                "#include \"mac68k_win95.h\"\nuint16_t op = W95_BSWAP16(ins->opcode);\nuint32_t imm = W95_BSWAP32(ins->imm32);\nM68K_FLUSH_ICACHE_68040();\n",
                ("mac68k_win95.h", "W95_BSWAP16", "W95_BSWAP32", "M68K_FLUSH_ICACHE_68040"),
                ("rs274", "M68K_PROLOGUE", "qbus", "qsql"),
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h to swap DIB stride (32-bit) and planes (16-bit), then blit DIB onto main_port.",
                "#include \"mac68k_win95.h\"\nuint32_t stride = W95_BSWAP32(dib->stride);\nuint16_t planes = W95_BSWAP16(dib->planes);\nQD_BLIT_DIB_TO_PORT(dib, main_port, 0x00CC0020u);\n",
                ("mac68k_win95.h", "W95_BSWAP32", "W95_BSWAP16", "QD_BLIT_DIB_TO_PORT"),
                ("rs274", "M68K_PROLOGUE", "qbus", "qsql"),
            ),
            (
                "Write a Win95-on-68k C shim using mac68k_win95.h for gdi32_StretchBlt (44 arg bytes) blitting src_dib to dst_port.",
                "#include \"mac68k_win95.h\"\nTHUNK_STDCALL_BRIDGE(gdi32_StretchBlt, 44);\nQD_BLIT_DIB_TO_PORT(src_dib, dst_port, rop);\n",
                ("mac68k_win95.h", "THUNK_STDCALL_BRIDGE", "QD_BLIT_DIB_TO_PORT"),
                ("rs274", "M68K_PROLOGUE", "qbus", "qsql"),
            ),
        ),
    ),
    # S3: Python Async Event Bus DSL (Sibling of S4!)
    SkillDomain(
        skill_id="s3_py_async_bus",
        label="Python Async Bus (qbus)",
        sibling_of="s4_py_sql_orm",
        train_pairs=(
            (
                "Write a qbus Python snippet to open a channel on 'metrics.gpu' and publish a heartbeat payload.",
                "import qbus\nch = qbus.open_channel('metrics.gpu')\nawait qbus.publish_ack(ch, {'status': 'ok'})\n",
            ),
            (
                "Write a qbus Python worker subscribing to 'jobs.compile' with max_inflight=4 and draining cleanly.",
                "import qbus\nch = qbus.open_channel('jobs.compile')\nasync for msg in qbus.subscribe_bounded(ch, max_inflight=4):\n    await qbus.commit_offset(ch, msg.seq)\nawait qbus.drain_close(ch)\n",
            ),
            (
                "Write a qbus Python snippet to open 'events.audit', publish an event with ack, and close with drain.",
                "import qbus\nch = qbus.open_channel('events.audit')\nawait qbus.publish_ack(ch, {'kind': 'login'})\nawait qbus.drain_close(ch)\n",
            ),
            (
                "Write a qbus Python dead-letter handler: subscribe bounded (max_inflight=2) on 'orders.in', forward failures to 'orders.dlq', and commit offsets.",
                "import qbus\nch = qbus.open_channel('orders.in')\ndlq = qbus.open_channel('orders.dlq')\nasync for msg in qbus.subscribe_bounded(ch, max_inflight=2):\n    await qbus.publish_ack(dlq, msg.body)\n    await qbus.commit_offset(ch, msg.seq)\n",
            ),
            (
                "Write a qbus Python helper to open 'alerts.temp', publish {'c': 82}, and drain_close.",
                "import qbus\nch = qbus.open_channel('alerts.temp')\nawait qbus.publish_ack(ch, {'c': 82})\nawait qbus.drain_close(ch)\n",
            ),
            (
                "Write a qbus Python consumer on 'logs.raw' with max_inflight=8 committing each message seq.",
                "import qbus\nch = qbus.open_channel('logs.raw')\nasync for msg in qbus.subscribe_bounded(ch, max_inflight=8):\n    await qbus.commit_offset(ch, msg.seq)\n",
            ),
            (
                "Write a qbus Python relay from 'in.tick' (max_inflight=1) to 'out.tick', committing seq and draining both channels.",
                "import qbus\nsrc = qbus.open_channel('in.tick')\ndst = qbus.open_channel('out.tick')\nasync for msg in qbus.subscribe_bounded(src, max_inflight=1):\n    await qbus.publish_ack(dst, msg.body)\n    await qbus.commit_offset(src, msg.seq)\nawait qbus.drain_close(src)\nawait qbus.drain_close(dst)\n",
            ),
            (
                "Write a qbus Python producer opening 'telemetry.vram' and sending {'free_gb': 96} with publish_ack.",
                "import qbus\nch = qbus.open_channel('telemetry.vram')\nawait qbus.publish_ack(ch, {'free_gb': 96})\n",
            ),
        ),
        test_cases=(
            (
                "Write a qbus Python consumer on 'tasks.eval' with max_inflight=4 that commits each seq and calls drain_close.",
                "import qbus\nch = qbus.open_channel('tasks.eval')\nasync for msg in qbus.subscribe_bounded(ch, max_inflight=4):\n    await qbus.commit_offset(ch, msg.seq)\nawait qbus.drain_close(ch)\n",
                ("import qbus", "qbus.open_channel", "qbus.subscribe_bounded", "qbus.commit_offset", "qbus.drain_close"),
                ("qsql", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qbus Python producer opening 'metrics.metal', publishing {'tps': 72} with ack, and draining.",
                "import qbus\nch = qbus.open_channel('metrics.metal')\nawait qbus.publish_ack(ch, {'tps': 72})\nawait qbus.drain_close(ch)\n",
                ("import qbus", "qbus.open_channel", "qbus.publish_ack", "qbus.drain_close"),
                ("qsql", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qbus Python bridge reading 'raw.frames' (max_inflight=2), publishing to 'done.frames', and committing offsets.",
                "import qbus\nsrc = qbus.open_channel('raw.frames')\ndst = qbus.open_channel('done.frames')\nasync for msg in qbus.subscribe_bounded(src, max_inflight=2):\n    await qbus.publish_ack(dst, msg.body)\n    await qbus.commit_offset(src, msg.seq)\n",
                ("import qbus", "qbus.open_channel", "qbus.subscribe_bounded", "qbus.publish_ack", "qbus.commit_offset"),
                ("qsql", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qbus Python snippet opening 'health.ping' and sending {'alive': True} with publish_ack.",
                "import qbus\nch = qbus.open_channel('health.ping')\nawait qbus.publish_ack(ch, {'alive': True})\n",
                ("import qbus", "qbus.open_channel", "qbus.publish_ack"),
                ("qsql", "rs274", "mac68k_win95"),
            ),
        ),
    ),
    # S4: Python SQL Query Builder DSL (Sibling of S3 — SAME language Python!)
    SkillDomain(
        skill_id="s4_py_sql_orm",
        label="Python SQL ORM (qsql)",
        sibling_of="s3_py_async_bus",
        train_pairs=(
            (
                "Write a qsql Python snippet to open a pool on 'app.db' and fetch active users with select_where.",
                "import qsql\npool = qsql.open_pool('app.db')\nrows = qsql.select_where(pool, 'users', {'active': 1})\n",
            ),
            (
                "Write a qsql Python transaction inserting a row into 'invoices' using tx_begin, upsert_row, and tx_commit.",
                "import qsql\npool = qsql.open_pool('billing.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'invoices', {'id': 7, 'cents': 1200})\nqsql.tx_commit(tx)\n",
            ),
            (
                "Write a qsql Python query selecting rows from 'items' where tier=3, then closing the pool.",
                "import qsql\npool = qsql.open_pool('catalog.db')\nrows = qsql.select_where(pool, 'items', {'tier': 3})\nqsql.close_pool(pool)\n",
            ),
            (
                "Write a qsql Python snippet to begin a transaction on 'ledger.db', upsert into 'accounts', commit, and close_pool.",
                "import qsql\npool = qsql.open_pool('ledger.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'accounts', {'acct': 'A1', 'bal': 500})\nqsql.tx_commit(tx)\nqsql.close_pool(pool)\n",
            ),
            (
                "Write a qsql Python query selecting from 'runs' where status='done' on 'ml.db'.",
                "import qsql\npool = qsql.open_pool('ml.db')\nrows = qsql.select_where(pool, 'runs', {'status': 'done'})\n",
            ),
            (
                "Write a qsql Python helper to upsert a metric into 'scores' inside a transaction on 'bench.db'.",
                "import qsql\npool = qsql.open_pool('bench.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'scores', {'arm': 'v1', 'acc': 0.92})\nqsql.tx_commit(tx)\n",
            ),
            (
                "Write a qsql Python snippet opening 'inventory.db', reading rows from 'stock' where qty=0, and calling close_pool.",
                "import qsql\npool = qsql.open_pool('inventory.db')\nrows = qsql.select_where(pool, 'stock', {'qty': 0})\nqsql.close_pool(pool)\n",
            ),
            (
                "Write a qsql Python migration step on 'state.db': tx_begin, upsert into 'meta' {'ver': 2}, tx_commit, and close_pool.",
                "import qsql\npool = qsql.open_pool('state.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'meta', {'ver': 2})\nqsql.tx_commit(tx)\nqsql.close_pool(pool)\n",
            ),
        ),
        test_cases=(
            (
                "Write a qsql Python transaction on 'orders.db': open_pool, tx_begin, upsert_row into 'orders' {'id': 9, 'paid': 1}, tx_commit, and close_pool.",
                "import qsql\npool = qsql.open_pool('orders.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'orders', {'id': 9, 'paid': 1})\nqsql.tx_commit(tx)\nqsql.close_pool(pool)\n",
                ("import qsql", "qsql.open_pool", "qsql.tx_begin", "qsql.upsert_row", "qsql.tx_commit", "qsql.close_pool"),
                ("qbus", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qsql Python snippet opening 'sensors.db', querying 'nodes' where online=1 via select_where, and closing the pool.",
                "import qsql\npool = qsql.open_pool('sensors.db')\nrows = qsql.select_where(pool, 'nodes', {'online': 1})\nqsql.close_pool(pool)\n",
                ("import qsql", "qsql.open_pool", "qsql.select_where", "qsql.close_pool"),
                ("qbus", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qsql Python helper on 'exp.db' to begin a transaction, upsert into 'trials' {'k': 8}, and commit.",
                "import qsql\npool = qsql.open_pool('exp.db')\ntx = qsql.tx_begin(pool)\nqsql.upsert_row(tx, 'trials', {'k': 8})\nqsql.tx_commit(tx)\n",
                ("import qsql", "qsql.open_pool", "qsql.tx_begin", "qsql.upsert_row", "qsql.tx_commit"),
                ("qbus", "rs274", "mac68k_win95"),
            ),
            (
                "Write a qsql Python query on 'wiki.db' reading rows from 'quests' where members=0.",
                "import qsql\npool = qsql.open_pool('wiki.db')\nrows = qsql.select_where(pool, 'quests', {'members': 0})\n",
                ("import qsql", "qsql.open_pool", "qsql.select_where"),
                ("qbus", "rs274", "mac68k_win95"),
            ),
        ),
    ),
    # S5: 274bot Quest & Dialogue Luau (ADVERSARIAL SIBLING of S1 — SAME game + SAME language Luau!)
    SkillDomain(
        skill_id="s5_274bot_quest",
        label="274bot Quest Luau (q274)",
        sibling_of="s1_274bot_combat",
        train_pairs=(
            (
                "Write a 274bot quest Luau snippet using q274 to check varp stage for 'cooks_assistant' and talk to 'Cook'.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('cooks_assistant')\nq274.talk_npc('Cook', {1, 2})\n",
            ),
            (
                "Write a 274bot quest Luau step using q274 to inspect 'dragon_slayer' varp, use 'Map piece' on 'Map piece', and assert step 2.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('dragon_slayer')\nq274.use_item_on_obj('Map piece', 'Crandor map')\nq274.assert_quest_step('dragon_slayer', 2)\n",
            ),
            (
                "Write a 274bot quest Luau dialogue using q274 to talk to 'Duke Horacio' choosing options {1, 1} and assert step 1 of 'rune_mysteries'.",
                "local q274 = require('q274')\nq274.talk_npc('Duke Horacio', {1, 1})\nq274.assert_quest_step('rune_mysteries', 1)\n",
            ),
            (
                "Write a 274bot quest Luau snippet using q274 to check 'vampire_slayer' varp, talk to 'Morgan' with {2}, and use 'Stake' on 'Coffin'.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('vampire_slayer')\nq274.talk_npc('Morgan', {2})\nq274.use_item_on_obj('Stake', 'Coffin')\n",
            ),
            (
                "Write a 274bot quest Luau step using q274 to open 'Magic door' with 'Brass key' and log checkpoint 'entered_shed'.",
                "local q274 = require('q274')\nq274.use_item_on_obj('Brass key', 'Magic door')\nq274.log_checkpoint('entered_shed')\n",
            ),
            (
                "Write a 274bot quest Luau script using q274 for 'imp_catcher': check varp, talk to 'Wizard Mizgog' with {1}, and log checkpoint 'handed_beads'.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('imp_catcher')\nq274.talk_npc('Wizard Mizgog', {1})\nq274.log_checkpoint('handed_beads')\n",
            ),
            (
                "Write a 274bot quest Luau routine using q274 for 'sheep_shearer': talk to 'Fred the Farmer' with {1, 2}, assert step 1, and log checkpoint 'started'.",
                "local q274 = require('q274')\nq274.talk_npc('Fred the Farmer', {1, 2})\nq274.assert_quest_step('sheep_shearer', 1)\nq274.log_checkpoint('started')\n",
            ),
            (
                "Write a 274bot quest Luau snippet using q274 to check 'witchs_potion' varp and use 'Burnt meat' on 'Cauldron'.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('witchs_potion')\nq274.use_item_on_obj('Burnt meat', 'Cauldron')\n",
            ),
        ),
        test_cases=(
            (
                "Write a 274bot quest Luau script using q274 for 'ernest_the_chicken': check varp, talk to 'Veronica' with {1}, assert step 1, and log checkpoint 'spoke_veronica'.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('ernest_the_chicken')\nq274.talk_npc('Veronica', {1})\nq274.assert_quest_step('ernest_the_chicken', 1)\nq274.log_checkpoint('spoke_veronica')\n",
                ("require('q274')", "q274.get_quest_varp", "q274.talk_npc", "q274.assert_quest_step", "q274.log_checkpoint"),
                ("rs274", "dispatch_combat", "bank_deposit_except"),
            ),
            (
                "Write a 274bot quest Luau step using q274 to use 'Key' on 'Locked chest', assert step 3 of 'pirates_treasure', and log checkpoint 'chest_open'.",
                "local q274 = require('q274')\nq274.use_item_on_obj('Key', 'Locked chest')\nq274.assert_quest_step('pirates_treasure', 3)\nq274.log_checkpoint('chest_open')\n",
                ("require('q274')", "q274.use_item_on_obj", "q274.assert_quest_step", "q274.log_checkpoint"),
                ("rs274", "dispatch_combat", "bank_deposit_except"),
            ),
            (
                "Write a 274bot quest Luau snippet using q274 to check 'romeo_and_juliet' varp and talk to 'Juliet' with {1, 3}.",
                "local q274 = require('q274')\nlocal st = q274.get_quest_varp('romeo_and_juliet')\nq274.talk_npc('Juliet', {1, 3})\n",
                ("require('q274')", "q274.get_quest_varp", "q274.talk_npc"),
                ("rs274", "dispatch_combat", "bank_deposit_except"),
            ),
            (
                "Write a 274bot quest Luau step using q274 for 'demon_slayer': use 'Bucket of water' on 'Drain', assert step 2, and log checkpoint 'key_flushed'.",
                "local q274 = require('q274')\nq274.use_item_on_obj('Bucket of water', 'Drain')\nq274.assert_quest_step('demon_slayer', 2)\nq274.log_checkpoint('key_flushed')\n",
                ("require('q274')", "q274.use_item_on_obj", "q274.assert_quest_step", "q274.log_checkpoint"),
                ("rs274", "dispatch_combat", "bank_deposit_except"),
            ),
        ),
    ),
    # S6: Rust SPSC Ring Buffer Crate (`rbuf`)
    SkillDomain(
        skill_id="s6_rust_ringbuf",
        label="Rust RingBuffer (rbuf)",
        sibling_of=None,
        train_pairs=(
            (
                "Write a Rust snippet using rbuf to allocate a 1024-slot SPSC ring and push value 42.",
                "use rbuf::{RingAlloc, PushSlot};\nlet (mut tx, mut rx) = RingAlloc::<u32>::new_pow2(1024);\ntx.try_push_acq(42).unwrap();\n",
            ),
            (
                "Write a Rust snippet using rbuf to pop a frame with Release ordering and inspect remaining capacity.",
                "use rbuf::{RingAlloc, PopSlot};\nlet item = rx.try_pop_rel();\nlet free = tx.slots_free_hint();\n",
            ),
            (
                "Write a Rust snippet using rbuf to create a 256-slot u64 ring, push 7, and pop it back.",
                "use rbuf::{RingAlloc, PushSlot, PopSlot};\nlet (mut tx, mut rx) = RingAlloc::<u64>::new_pow2(256);\ntx.try_push_acq(7).unwrap();\nlet out = rx.try_pop_rel();\n",
            ),
            (
                "Write a Rust snippet using rbuf to allocate a 512-slot i32 ring and check slots_free_hint before pushing.",
                "use rbuf::{RingAlloc, PushSlot};\nlet (mut tx, _rx) = RingAlloc::<i32>::new_pow2(512);\nif tx.slots_free_hint() > 0 { tx.try_push_acq(9).unwrap(); }\n",
            ),
            (
                "Write a Rust snippet using rbuf to drain all pending items from rx using try_pop_rel.",
                "use rbuf::PopSlot;\nwhile let Some(v) = rx.try_pop_rel() { handle(v); }\n",
            ),
            (
                "Write a Rust snippet using rbuf to create a 64-slot u16 ring, push 11, check slots_free_hint, and pop.",
                "use rbuf::{RingAlloc, PushSlot, PopSlot};\nlet (mut tx, mut rx) = RingAlloc::<u16>::new_pow2(64);\ntx.try_push_acq(11).unwrap();\nlet rem = tx.slots_free_hint();\nlet v = rx.try_pop_rel();\n",
            ),
            (
                "Write a Rust snippet using rbuf to initialize a 4096-slot u8 ring and push byte 0xFF.",
                "use rbuf::{RingAlloc, PushSlot};\nlet (mut tx, _rx) = RingAlloc::<u8>::new_pow2(4096);\ntx.try_push_acq(0xFF).unwrap();\n",
            ),
            (
                "Write a Rust snippet using rbuf to pop one packet from rx and return slots_free_hint from tx.",
                "use rbuf::{PushSlot, PopSlot};\nlet pkt = rx.try_pop_rel();\nlet cap = tx.slots_free_hint();\n",
            ),
        ),
        test_cases=(
            (
                "Write a Rust snippet using rbuf to allocate a 2048-slot u32 ring, check slots_free_hint, push 99, and pop with try_pop_rel.",
                "use rbuf::{RingAlloc, PushSlot, PopSlot};\nlet (mut tx, mut rx) = RingAlloc::<u32>::new_pow2(2048);\nlet free = tx.slots_free_hint();\ntx.try_push_acq(99).unwrap();\nlet got = rx.try_pop_rel();\n",
                ("use rbuf", "RingAlloc", "new_pow2", "slots_free_hint", "try_push_acq", "try_pop_rel"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a Rust snippet using rbuf to create a 128-slot i64 ring and push -5 via try_push_acq.",
                "use rbuf::{RingAlloc, PushSlot};\nlet (mut tx, _rx) = RingAlloc::<i64>::new_pow2(128);\ntx.try_push_acq(-5).unwrap();\n",
                ("use rbuf", "RingAlloc", "new_pow2", "try_push_acq"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a Rust snippet using rbuf to pop all items from rx using try_pop_rel and check slots_free_hint.",
                "use rbuf::{PushSlot, PopSlot};\nwhile let Some(x) = rx.try_pop_rel() { consume(x); }\nlet free = tx.slots_free_hint();\n",
                ("use rbuf", "try_pop_rel", "slots_free_hint"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a Rust snippet using rbuf to allocate a 512-slot u8 ring, push 1, and pop 1.",
                "use rbuf::{RingAlloc, PushSlot, PopSlot};\nlet (mut tx, mut rx) = RingAlloc::<u8>::new_pow2(512);\ntx.try_push_acq(1).unwrap();\nlet b = rx.try_pop_rel();\n",
                ("use rbuf", "RingAlloc", "new_pow2", "try_push_acq", "try_pop_rel"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
        ),
    ),
    # S7: Motorola 68040 Assembly Macro Conventions (Sibling of S2!)
    SkillDomain(
        skill_id="s7_m68k_asm",
        label="68040 Asm Macros (M68K_*)",
        sibling_of="s2_win95_68k_c",
        train_pairs=(
            (
                "Write a 68040 assembly thunk using M68K_* macros with a 16-byte stack frame that saves callee registers and returns cleanly.",
                "M68K_PROLOGUE 16\nM68K_SAVE_CALLEE\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
            ),
            (
                "Write a 68040 assembly sequence using M68K_* macros to swap d0 endianness and flush the 68040 caches.",
                "M68K_BSWAP_REG d0\nM68K_CPUSHA_BOTH\n",
            ),
            (
                "Write a 68040 assembly routine using M68K_* macros: 24-byte prologue, save callee regs, byte-swap d1, restore callee regs, epilogue.",
                "M68K_PROLOGUE 24\nM68K_SAVE_CALLEE\nM68K_BSWAP_REG d1\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
            ),
            (
                "Write a 68040 assembly JIT patch tail using M68K_* macros: swap d0, execute CPUSHA both caches, and finish epilogue.",
                "M68K_BSWAP_REG d0\nM68K_CPUSHA_BOTH\nM68K_EPILOGUE\n",
            ),
            (
                "Write a 68040 assembly stub using M68K_* macros: 8-byte prologue, save callee regs, dispatch vector a0 via M68K_CALL_VEC, restore, epilogue.",
                "M68K_PROLOGUE 8\nM68K_SAVE_CALLEE\nM68K_CALL_VEC a0\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
            ),
            (
                "Write a 68040 assembly routine using M68K_* macros: 32-byte prologue, byte-swap d2, dispatch a1 via M68K_CALL_VEC, and epilogue.",
                "M68K_PROLOGUE 32\nM68K_BSWAP_REG d2\nM68K_CALL_VEC a1\nM68K_EPILOGUE\n",
            ),
            (
                "Write a 68040 assembly snippet using M68K_* macros to save callee regs, flush both caches via M68K_CPUSHA_BOTH, and restore callee regs.",
                "M68K_SAVE_CALLEE\nM68K_CPUSHA_BOTH\nM68K_RESTORE_CALLEE\n",
            ),
            (
                "Write a 68040 assembly dispatcher using M68K_* macros: 12-byte prologue, save callee regs, byte-swap d0, call vector a0, restore, epilogue.",
                "M68K_PROLOGUE 12\nM68K_SAVE_CALLEE\nM68K_BSWAP_REG d0\nM68K_CALL_VEC a0\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
            ),
        ),
        test_cases=(
            (
                "Write a 68040 assembly thunk using M68K_* macros: 20-byte prologue, save callee regs, byte-swap d1, call vector a0, restore callee regs, epilogue.",
                "M68K_PROLOGUE 20\nM68K_SAVE_CALLEE\nM68K_BSWAP_REG d1\nM68K_CALL_VEC a0\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
                ("M68K_PROLOGUE", "M68K_SAVE_CALLEE", "M68K_BSWAP_REG", "M68K_CALL_VEC", "M68K_RESTORE_CALLEE", "M68K_EPILOGUE"),
                ("mac68k_win95.h", "W95_BSWAP32", "rs274"),
            ),
            (
                "Write a 68040 assembly JIT commit using M68K_* macros: byte-swap d0, flush both caches with M68K_CPUSHA_BOTH, restore callee regs, epilogue.",
                "M68K_BSWAP_REG d0\nM68K_CPUSHA_BOTH\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
                ("M68K_BSWAP_REG", "M68K_CPUSHA_BOTH", "M68K_RESTORE_CALLEE", "M68K_EPILOGUE"),
                ("mac68k_win95.h", "W95_BSWAP32", "rs274"),
            ),
            (
                "Write a 68040 assembly wrapper using M68K_* macros: 16-byte prologue, save callee regs, flush caches, restore callee regs, epilogue.",
                "M68K_PROLOGUE 16\nM68K_SAVE_CALLEE\nM68K_CPUSHA_BOTH\nM68K_RESTORE_CALLEE\nM68K_EPILOGUE\n",
                ("M68K_PROLOGUE", "M68K_SAVE_CALLEE", "M68K_CPUSHA_BOTH", "M68K_RESTORE_CALLEE", "M68K_EPILOGUE"),
                ("mac68k_win95.h", "W95_BSWAP32", "rs274"),
            ),
            (
                "Write a 68040 assembly call stub using M68K_* macros: 8-byte prologue, call vector a1, and epilogue.",
                "M68K_PROLOGUE 8\nM68K_CALL_VEC a1\nM68K_EPILOGUE\n",
                ("M68K_PROLOGUE", "M68K_CALL_VEC", "M68K_EPILOGUE"),
                ("mac68k_win95.h", "W95_BSWAP32", "rs274"),
            ),
        ),
    ),
    # S8: Homelab Ops CLI (`homelabctl`)
    SkillDomain(
        skill_id="s8_homelab_cli",
        label="Homelab Ops CLI (homelabctl)",
        sibling_of=None,
        train_pairs=(
            (
                "Write a homelabctl shell command to check GPU VRAM health on node aubaine-llm.",
                "homelabctl node-probe --host aubaine-llm --metric vram --json\n",
            ),
            (
                "Write a homelabctl command to hot-swap LoRA adapter 'late_only_r8' onto gateway slot 2 without restarting.",
                "homelabctl lora-mount --gateway sultana --slot 2 --adapter late_only_r8 --no-restart\n",
            ),
            (
                "Write a homelabctl command to drain traffic from chardonnay-llm before a maintenance window.",
                "homelabctl node-drain --host chardonnay-llm --grace-sec 30 --verify-idle\n",
            ),
            (
                "Write a homelabctl pipeline to probe GPU temps on aubaine-llm and verify gateway routing on sultana.",
                "homelabctl node-probe --host aubaine-llm --metric temp --json\nhomelabctl route-audit --gateway sultana --strict\n",
            ),
            (
                "Write a homelabctl command to mount adapter 'no_deltanet_r8' on sultana slot 1 and run a strict route-audit.",
                "homelabctl lora-mount --gateway sultana --slot 1 --adapter no_deltanet_r8 --no-restart\nhomelabctl route-audit --gateway sultana --strict\n",
            ),
            (
                "Write a homelabctl check to probe vram on chardonnay-llm and drain it with 15s grace.",
                "homelabctl node-probe --host chardonnay-llm --metric vram --json\nhomelabctl node-drain --host chardonnay-llm --grace-sec 15 --verify-idle\n",
            ),
            (
                "Write a homelabctl command to audit routes on sultana strictly.",
                "homelabctl route-audit --gateway sultana --strict\n",
            ),
            (
                "Write a homelabctl command to drain aubaine-llm with 60s grace and verify idle.",
                "homelabctl node-drain --host aubaine-llm --grace-sec 60 --verify-idle\n",
            ),
        ),
        test_cases=(
            (
                "Write a homelabctl sequence to probe vram on aubaine-llm, mount adapter 'late_only_r8' on sultana slot 0 without restarting, and run a strict route-audit.",
                "homelabctl node-probe --host aubaine-llm --metric vram --json\nhomelabctl lora-mount --gateway sultana --slot 0 --adapter late_only_r8 --no-restart\nhomelabctl route-audit --gateway sultana --strict\n",
                ("homelabctl node-probe", "--metric vram", "homelabctl lora-mount", "--no-restart", "homelabctl route-audit", "--strict"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a homelabctl sequence to probe temp on chardonnay-llm and drain it with 20s grace verifying idle.",
                "homelabctl node-probe --host chardonnay-llm --metric temp --json\nhomelabctl node-drain --host chardonnay-llm --grace-sec 20 --verify-idle\n",
                ("homelabctl node-probe", "--metric temp", "homelabctl node-drain", "--verify-idle"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a homelabctl command to mount 'win95_cart' on sultana slot 3 without restarting.",
                "homelabctl lora-mount --gateway sultana --slot 3 --adapter win95_cart --no-restart\n",
                ("homelabctl lora-mount", "--gateway sultana", "--no-restart"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
            (
                "Write a homelabctl command to drain aubaine-llm cleanly with 45s grace and audit sultana routes.",
                "homelabctl node-drain --host aubaine-llm --grace-sec 45 --verify-idle\nhomelabctl route-audit --gateway sultana --strict\n",
                ("homelabctl node-drain", "--verify-idle", "homelabctl route-audit", "--strict"),
                ("rs274", "mac68k_win95", "qbus"),
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Executable Python Pass@1 & Math Sanity Suite (Real Functional Verification!)
# ---------------------------------------------------------------------------

EXEC_PYTHON_TASKS: tuple[tuple[str, str, str], ...] = (
    (
        "py_is_pal",
        "Write ONLY a Python function `def is_palindrome(s: str) -> bool:` returning True if `s` reads the same forwards and backwards (case-insensitive, ignoring spaces).",
        "assert is_palindrome('Race car') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True",
    ),
    (
        "py_fact",
        "Write ONLY a Python function `def fact(n: int) -> int:` returning `n!` for `n >= 0` (`fact(0) == 1`).",
        "assert fact(0) == 1\nassert fact(1) == 1\nassert fact(5) == 120\nassert fact(7) == 5040",
    ),
    (
        "py_fib",
        "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number (`fib(0)==0, fib(1)==1, fib(6)==8`).",
        "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8\nassert fib(10) == 55",
    ),
    (
        "py_clamp",
        "Write ONLY a Python function `def clamp(x, lo, hi):` returning `lo` if `x < lo`, `hi` if `x > hi`, else `x`.",
        "assert clamp(-3, 0, 10) == 0\nassert clamp(5, 0, 10) == 5\nassert clamp(42, 0, 10) == 10",
    ),
    (
        "py_dedup",
        "Write ONLY a Python function `def dedup_preserve(xs: list) -> list:` removing duplicates while keeping first-seen order.",
        "assert dedup_preserve([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert dedup_preserve([]) == []",
    ),
    (
        "py_two_sum",
        "Write ONLY a Python function `def has_pair_sum(xs: list[int], target: int) -> bool:` returning True if any two distinct indices sum to `target`.",
        "assert has_pair_sum([2, 7, 11, 15], 9) is True\nassert has_pair_sum([3, 3], 6) is True\nassert has_pair_sum([3], 6) is False\nassert has_pair_sum([1, 2, 3], 10) is False",
    ),
    (
        "py_rev_words",
        "Write ONLY a Python function `def reverse_words(s: str) -> str:` reversing the order of whitespace-separated words.",
        "assert reverse_words('hello world today') == 'today world hello'\nassert reverse_words('one') == 'one'",
    ),
    (
        "py_chunk",
        "Write ONLY a Python function `def chunk_list(xs: list, size: int) -> list[list]:` splitting `xs` into consecutive sublists of length `size`.",
        "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([], 3) == []",
    ),
)


def evaluate_exec_python_output(raw_output: str, test_code: str, *, timeout_s: int = 2) -> bool:
    """Safely extract generated Python function and execute deterministic unit assertions with a hard timeout."""
    import signal

    m = re.search(r"```(?:python|py)?\n(.*?)```", raw_output, flags=re.S)
    code = m.group(1) if m else raw_output
    # Strip trailing explanation lines after def block if unfenced
    lines = code.splitlines()
    kept = []
    in_def = False
    for ln in lines:
        if ln.startswith("def ") or ln.startswith("from ") or ln.startswith("import "):
            in_def = True
            kept.append(ln)
        elif in_def:
            if ln.strip() == "" or ln.startswith(" ") or ln.startswith("\t") or ln.startswith("def "):
                kept.append(ln)
            else:
                break
    src = "\n".join(kept) if kept else code
    ns: dict = {}

    def _on_alarm(_signum, _frame):
        raise TimeoutError("generated code exceeded execution timeout")

    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        signal.alarm(max(1, int(timeout_s)))
        exec(compile(src, "<gen>", "exec"), ns, ns)  # noqa: S102
        exec(compile(test_code, "<test>", "exec"), ns, ns)  # noqa: S102
        return True
    except BaseException:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


# ---------------------------------------------------------------------------
# Strong LoRA Merge Baselines: Scaled Task Arithmetic & TIES-Merging (NeurIPS 2023)
# ---------------------------------------------------------------------------


def merge_loras_dense_deltas(
    loras: list[BackboneLoRACartridge],
    *,
    mode: str = "sum",  # "sum" | "scaled_sqrt" | "ties"
    ties_density: float = 0.25,
    ties_scale: float = 1.0,
) -> dict[tuple[int, str], np.ndarray]:
    """Compute merged dense delta `dW` per `(layer_idx, proj_name)` using Sum, 1/sqrt(K), or TIES-Merging."""
    if mode not in ("sum", "scaled_sqrt", "ties"):
        raise ValueError(f"Unknown LoRA merge mode: {mode}")
    if not loras:
        return {}
    K = len(loras)
    keys = sorted({k for lo in loras for k in lo.deltas})
    merged: dict[tuple[int, str], np.ndarray] = {}

    for key in keys:
        dws: list[np.ndarray] = []
        for lo in loras:
            if key in lo.deltas:
                A, B = lo.deltas[key]
                scale = lo.alpha / float(lo.rank)
                dws.append((scale * (B @ A)).astype(np.float32))
        if not dws:
            continue
        if mode == "sum":
            merged[key] = sum(dws)
        elif mode == "scaled_sqrt":
            merged[key] = sum(dws) / float(np.sqrt(K))
        else:
            # TIES-Merging (Yadav et al., 2023):
            # 1. Trim each task delta to top `ties_density` fraction by magnitude
            trimmed = []
            for dw in dws:
                flat_abs = np.abs(dw).ravel()
                thresh = float(np.quantile(flat_abs, 1.0 - ties_density))
                trimmed.append(np.where(np.abs(dw) >= thresh, dw, 0.0).astype(np.float32))
            stack = np.stack(trimmed, axis=0)  # [K, d_out, d_in]
            # 2. Elect majority sign by summed magnitude
            elected_sign = np.sign(np.sum(stack, axis=0))
            # 3. Disjoint mean over agreeing nonzero entries
            agree = (np.sign(stack) == elected_sign[None, :, :]) & (stack != 0.0)
            agree_sum = np.sum(np.where(agree, stack, 0.0), axis=0)
            agree_cnt = np.maximum(np.sum(agree, axis=0), 1)
            merged[key] = (ties_scale * (agree_sum / agree_cnt)).astype(np.float32)
    return merged


def apply_dense_attn_deltas(
    model,
    dense_deltas: dict[tuple[int, str], np.ndarray],
) -> int:
    """Add pre-merged dense attention deltas directly onto `model.model.layers[li].self_attn`."""
    layers = model.model.layers
    mutated = 0
    for (li, pn), dw in dense_deltas.items():
        mod = getattr(layers[li].self_attn, pn)
        dtype_orig = mod.weight.dtype
        W = np.array(mod.weight.astype(mx.float32), dtype=np.float32)
        mod.weight = mx.array(W + dw).astype(dtype_orig)
        mx.eval(mod.weight)
        mutated += int(W.size)
    return mutated
