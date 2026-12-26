# Review — qfn-host-plan-143

VERDICT: FIX-FIRST

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; D-069 checked by grep — card product names appear only as the RULES.md test targets, never as a decision criterion).

Diff reviewed: `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` — 4 commits, 7 files, +622, docs only (`docs/design/QFN-ON-HOST.md`, `docs/design/qfn-host-units/unit-1..5-*.md`, `REPORT-qfn-host-plan-143.md`). No code, no `serve/qfn_engine.py`, no `compile_commands.json` change: CUDA/HIP checks and the plan's test modules do not apply (the plan names no code change and no test module; none run). Verified by re-reading the tree: `engines/qfn/src/program/generate.cpp` is 30,814 lines with `main()` at :1868; `models/qfn/qfn_model.cpp:40-71` refuses `bind`/`prefill`/`decode` by name; file sizes cited in the design (prefill 7,179, verify 6,437, mtp 3,032, expert_source 7,524, metal window 4,629) all check out.

## Plan conformance

- 1. Inventory table (function/area, line range, who does it afterwards) — done (`docs/design/QFN-ON-HOST.md:44-69`).
- 2. Feature-by-feature host gaps — done (`docs/design/QFN-ON-HOST.md:93-109`), including the correct finding that QFN has no tensor parallel to port (word-boundary `tp_` count in `generate.cpp` is 0; the doc's "No `tp_` anywhere" is loosely worded — 198 substring hits are `mtp_` — but the substance is right).
- 3. Order of work as one-agent-job units, ≤ ~2,000 moved lines each, builds/passes alone, today's path default until last, parallel-safe named — **missing in part** (see F1, F2).
- 4. First goal: Qwen4 on one card, all in VRAM, greedy-identical — **missing in part** (see F2: as written it cannot be tested as specified).
- 5. Risks, worst first, with early signs — done (`docs/design/QFN-ON-HOST.md:184-232`, 8 risks).
- Design doc `docs/design/QFN-ON-HOST.md` — done (232 lines).
- First five unit briefs in `docs/design/qfn-host-units/` — done (5 files, each with goal, CPU proof, card test owed, files).
- `REPORT-qfn-host-plan-143.md` — done.

## Findings

### High

- **F1 — Unit 1 breaks the binding ≤ ~2,000 moved-lines rule and names no split.** PLAN step 3 and `docs/design/QFN-ON-HOST.md:128-129` require every unit at most ~2,000 moved lines, splitting before it starts with the split named in the brief. `docs/design/qfn-host-units/unit-1-one-card-greedy.md` moves `main()`'s load half `engines/qfn/src/program/generate.cpp:1868-~9134` (~7,300 lines) into a new `QfnEngine::load()` in one unit, with no split named. The same defect, milder, hits Unit 5: `docs/design/qfn-host-units/unit-5-multi-card-batch.md` moves the `BSlot` tables at `generate.cpp:14929-17091` (~2,200 lines) plus the split seats, again with no split named. Split Unit 1 (e.g. load/geometry first, session carve + graph capture second) and Unit 5, or reduce the rule explicitly — a required plan item, so this is FIX-FIRST per the brief.
- **F2 — Unit 1's G1 gate promises 32K/120K prompts but Unit 1 has no prefill.** `docs/design/qfn-host-units/unit-1-one-card-greedy.md` keeps `prefill()` refused until Unit 2 and says the card test "uses short prompts through the shape today's serve path gives", yet its Card test owed lists G1 on "short, 32K, 120K", and the design table (`docs/design/QFN-ON-HOST.md:147`) likewise. `docs/design/QFN-ON-HOST.md:163-168` contradicts both, saying Unit 1's card test uses short prompts. As written the first goal cannot be proven as specified. Pick one: Unit 1's G1 is short-prompt only (and say so in the table and brief), or Unit 1 carries a minimal prefill path.

### Medium

- **F3 — Ordering contradiction for Units 2/3.** `docs/design/QFN-ON-HOST.md:173-174` says "experts in RAM (Unit 3, with prefill pipe Unit 2 before it)", but the unit table (`docs/design/QFN-ON-HOST.md:148-149`) and both briefs mark Units 2 and 3 parallel-safe (disjoint files/seats, Unit 3 depends only on Unit 1). Either Unit 2 must precede Unit 3 or it must not; the briefs and the table agree, §4 does not.

### Low (nits)

- **F4 — Wrong citation:** `docs/design/QFN-ON-HOST.md:65` and `docs/design/qfn-host-units/unit-3-ram-ssd-giveway.md` cite `Model::give_way`/`take_back` as `include/saguaro/model/model.hpp:529,560`. `take_back` is at :530; :560 is `host_units_loaded`. Fix to `:529-530`.
- **F5 — Wrong name:** `docs/design/QFN-ON-HOST.md:100` cites `StepOut.q_window` at `model.hpp:351-360`; that range is `DraftOut::q_window` (`StepOut` is at :332). The line range is right, the struct name is not.
- **F6 — REPORT self-reference:** `REPORT-qfn-host-plan-143.md:35` says "this report committed after" without naming its commit (`e43105a84a`); harmless, but the commit list is incomplete.

## GPU / card tests left to the manager

None run here (docs only, CPU-only job). The manager's list is the eight gates in `REPORT-qfn-host-plan-143.md:50-68`, Units 1-8, unchanged by this review.

## Blockers

None. No `BLOCKED.md` needed: this is a read-only doc review, every required check was reachable in the worktree, and no code change was in scope to build or HIP-check.
