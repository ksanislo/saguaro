# FIX-REPORT — qfn-host-plan-143 (review: FIX-FIRST)

Base of fixes: `f304105be1` (review HEAD). All changes are docs-only — no code,
no test module named by the plan, nothing GPU-related run (no CUDA/HIP builds
needed: no HIP/CUDA file changed; the branch touches no source).

| Finding | Fix | Commit |
|---|---|---|
| **F1 (High)** — Unit 1 moved ~7,300 lines and Unit 5 ~2,200+ in one unit, breaking the ≤ ~2,000 moved-lines rule with no split named. | Split Unit 1 into five sequential sub-units **1a-1e** (argv/settings `:1868-~3700` ~1,832; geometry+`WeightTable::load` `~3700-~5179` ~1,479; session carve `:5179-6478` ~1,299; CPU pool/slot storage `:6478-~7900` ~1,422; expert fill/hit + graph capture + `window_init` `~7900-9134` ~1,234), each with a span table in `unit-1-one-card-greedy.md`; behaviour (bind/decode fill-in, `CudaStep` seat closing) confined to 1e, 1a-1d extraction-only. Split Unit 5 into **5a-5e** (placement `:4951-5179` ~228; BSlot first half `:14929-~16000` ~1,071; BSlot remainder + grow-path + park/disk `~16000-17091` ~1,091; pregrow `:17091-~17967` ~876; pipelined groups + admit `:17967-19802` ~1,835), span table in `unit-5-multi-card-batch.md`. Updated `QFN-ON-HOST.md` §3 table and the inventory rows that named Units 1/5 (weight load → 1b-1e, session carve → 1c/1e, split search → 5a, BSlot → 5b-5d, saves → 1e/5c, batch → 5b-5e). Card tests owed only after 1e / 5e. Dependencies in Units 2/3/4 briefs updated to "Unit 1e". Each brief states: if a sub-unit grows past ~2,000 moved lines, split further and name it there. | `0201ddc526` |
| **F2 (High)** — Unit 1's G1 promised 32K/120K prompts but Unit 1 has no prefill; §4 contradicted the brief. | Resolved to **short-prompt only** for Unit 1's G1 (cheaper than adding a minimal prefill path; Unit 2 owns the pipe and its G1 already covers 32K/120K). `QFN-ON-HOST.md` §4 rewritten: G1 fixed set is short prompts, "plainly, not claiming a pipe it does not have"; 32K/120K are Unit 2's G1. `unit-1-one-card-greedy.md` card-test section says the same. `REPORT-qfn-host-plan-143.md` manager list updated. | `904d7be56b` |
| **F3 (Medium)** — §4 said Unit 3 comes after Unit 2's pipe, but the §3 table and both briefs mark Units 2/3 parallel-safe (Unit 3 depends only on Unit 1). | Kept the table/briefs as the order of record (they agree): §4 now says Units 2 and 3 run next, parallel-safe, each depending only on Unit 1e; Unit 3 does not wait on Unit 2. | `91fd651a5a` |
| **F4 (Low)** — `give_way`/`take_back` cited as `model.hpp:529,560`; :560 is `host_units_loaded`. | Fixed to `:529-530` in `QFN-ON-HOST.md:65` and `unit-3-ram-ssd-giveway.md`. Verified against `include/saguaro/model/model.hpp` (`give_way` :529, `take_back` :530). | `9bc97df8ff` |
| **F5 (Low)** — `StepOut.q_window` cited at `model.hpp:351-360`; that range is `DraftOut` (`StepOut` is :332). | Fixed to `DraftOut::q_window` (`model.hpp:355-360`) in `QFN-ON-HOST.md:100`, and the related `StepOut`/`q_window` phrasing at `:58` corrected to "`StepOut`'s logits window and `DraftOut::q_window`". Verified: `struct DraftOut` at :355, `q_window` member at :360. | `26c0b9a50d` |
| **F6 (Low)** — REPORT said "this report committed after" without naming its commit. | REPORT now names `e43105a84a`; stale line counts (which the fixes changed) removed from the file list. | `18ceab5068`, `12c6a95698` |

## Checks

- Docs-only diff; `git diff d4bdf7d066..HEAD` touches `docs/design/**`,
  `REPORT-qfn-host-plan-143.md`, `FIX-REPORT.md` — no source, no
  `compile_commands.json`, no build files.
- **HIP check: not applicable** — no HIP/CUDA file changed by any fix.
- **CUDA build: not applicable** — same reason; nothing to compile.
- **Test modules: none named by the plan** (the plan is a planning job; the
  review confirmed "the plan names no code change and no test module; none
  run"), so no test module was run.

## GPU / card tests left to the manager

Unchanged by the fixes except for the F1/F2 consequences already reflected in
`REPORT-qfn-host-plan-143.md:50-68`: Unit 1's gates are owed only after 1e and
its G1 is short-prompt only (32K/120K move to Unit 2's G1); Unit 5's gates are
owed only after 5e. The eight-gate standing list stands otherwise.

## Not fixed

Nothing deferred. All six findings (F1-F6) are fixed; no BLOCKED.md needed —
every fix was reachable inside the worktree.