# `274bot_luau_l2` — Real-VM-Verified 274bot Luau API v2 Strategist Corpus

A paper-grade benchmark and training corpus of **160 complete, runnable 274bot Luau API v2 scripts** (`128` train + `32` strictly held-out test, stratified `16 + 4` across `8` gameplay/strategist domains), verified **160 / 160 (100%)** across all 4 tiers of 274bot 0.9.0 RC 1's real Rust `mlua` Luau sandbox (`crates/script-luau/examples/verify_luau_corpus.rs`) with **73 / 73 (100%) registered `api.*` member coverage in both `train` and `test`** and **0 hallucinated API calls**.

## Corpus Summary (`dataset_card.json`)

| Metric | Value |
| :--- | :---: |
| Target Runtime | `274bot 0.9.0 RC 1` (`59e7565978`), Luau API v2 (`neural-combat` enabled) |
| Total Scripts (`train` / `test`) | **`160`** (`128` train / `32` strictly held-out test) |
| Domains (`16 train + 4 test` each) | **`8`** |
| Difficulty Breakdown | `41` basic / `65` intermediate / `54` advanced |
| Real-VM Verification (`T1` / `T2` / `T3` / `T4`) | **`160/160`** Manifest / **`160/160`** Sandbox Compile / **`160/160`** Multi-Tick Exec / **`160/160`** Full Pass |
| Hallucinated API References | **`0`** |
| Live Runtime `api.*` Coverage (`train` / `test`) | **`73 / 73` (`100%`)** in both `train` AND `test` |
| Scripts with Verified `onPaint(ctx)` Overlays | **`79 / 160`** (covers all 17 canvas methods + `:addColorStop`) |
| Total Lines / OLMoE Tokens | **`10,265` lines** / **`124,516` OLMoE tokens** (median `64` lines, `665` code tokens, `750` total tokens) |

## Eight Stratified Domains

1. `d1_neural_combat` — Neural Combat & Bossing (`api.combat.neural` `pve`/`pvp`, ripcords, escapes, prayer cleanup)
2. `d2_scripted_combat` — Scripted Combat & Slayer (`api.combat.fight`, target/pick/area/style/spell modes, looting, equipment)
3. `d3_gathering_skilling` — Gathering & Processing (`api.gather.run` across all 25 settings + inventory processing loops)
4. `d4_banking_economy` — Banking, Shops & Supply Acquisition (`api.acquire`, `api.can_acquire`, `api.shop.buy`, all 12 `api.bank.*`)
5. `d5_navigation_world` — Navigation, Routing & World Interaction (`api.walk.*`, `api.route.*`, `api.walkable`, `api.locs`, `api.interact.*`, `api.dialog.*`, `api.puzzle.*`)
6. `d6_team_squads` — Multi-Account Team Coordination (all 6 `api.team.*` members, latched team signals, leader handoff)
7. `d7_quests_hud_telemetry` — Quests, Skill Telemetry & Canvas HUD (`api.quest*`, `api.stat`, all 8 `api.status.*`, all 17 canvas methods)
8. `d8_l2_macro_strategist` — Multi-Phase L2 Macro Strategist Planners (end-to-end goal-directed account state machines)

## Artifact Layout

- `train.jsonl` / `test.jsonl` / `all.jsonl` — model-agnostic JSONL splits with prompt, verified Luau source, expected APIs/native kinds, difficulty, OLMoE token counts, and SHA-256 hashes.
- `scripts/<domain>/<split>/<id>.luau` — all 160 standalone `.luau` files loadable directly in 274bot.
- `verification_receipts.jsonl` & `verification_summary.json` — per-script 4-tier real Rust VM receipts (manifest, compile, multi-tick execution, emitted `NativeKind`s & `InteractReq`s, `paint_ops`, wall ms).
- `api_members_runtime.json` & `api_coverage_matrix.json` — live runtime `script_luau::api_members()` ground truth and 73-member coverage breakdown by split and domain.
- `dataset_card.json` — complete statistics and SHA-256 provenance checksums.
