**FIX-FIRST** (manager) - merge conflicts with today's dev, see MERGE-RESULT.md; otherwise MERGE (review below).

**MERGE-WITH-NITS**

# Code review - U84c upstream v1.1.79-84 Inkling reconcile (diff bccf5698f..91fe06129, round 6)

Six first-parent commits (82 in the range): the two branch merges, the two engine changes
(#1196 graph fallback, the tier helper), the minimal-effort change and the report. No shipped
change is wrong; every finding sits in the test-coverage / documentation column. All four plan
modules re-run one at a time on this HEAD reproduce the REPORT's figures exactly.

## Verifications run here (one at a time, as the plan names)

- `tests/ik2_tier_test.cpp` (g++ -std=c++17 -Wall -Wextra): **ok** - "waiting visits: whole layers 11,
  picks a byte 48", the REPORT's line. `src/ik2/ik2_tier.hpp` additionally compiles
  `-std=c++20 -Wall -Wextra -fsyntax-only` clean (the HIP-side claim).
- `tests/ik2_plan_test.cpp` (same): **ok**. `tests/ik2_cpu_test.cpp + src/ik2/ik2_cpu.cpp`
  (g++ -pthread): **all passed** (NVFP4 rows avx+scalar, the 7-thread expert pool).
- `serve.test_server`: **197 tests, OK** (72.0 s - the REPORT said 71 s).
- `py_compile` clean on `serve/frontend.py`, `serve/server.py`, `serve/test_inkling2_frontend.py`,
  `serve/test_priority.py`, `serve/test_server.py`.
- The sm_75 build the REPORT claims (rc=0, two standing warnings) is a build, not one of the plan's
  test modules - not re-run here; nothing in the range contradicts it (the #1196 edit uses only
  CUDA calls the file already made).

## Verified - the two merges are exactly what the REPORT says

- Both merges recomputed with `git merge-tree` and diffed against the recorded trees: the recorded
  step 1 (`f02617f2d`) and step 2 (`4d7df0e22`) trees differ from a plain re-run ONLY in the files
  the REPORT declares - `FIX-REPORT.md` / `REVIEW-RESULT.md` (kept at base) and `serve/test_priority.py`
  (the one behavioural conflict). No silent evil merge anywhere else.
- `bccf5698f..774a279c2` (base's side since the merge-base) touches `src/ik2/ik2_main.cu` ZERO times -
  so the auto-merge "to the g9 side" could not have dropped a base change; g9 carries the reconciled
  P125l stop-keep + G9 PAUSE as one mechanism (`49c26989b`), and both coexist with the round-2/3/4
  elastic give-way on this HEAD (`PAUSE` 27 sites, `kv_take`/`copy_span` 26 sites, `read_pos` 17 sites).
- `src/ik2/ik2_vmm.hpp`, `src/ik2/ik2_plan.hpp`, `tests/ik2_plan_test.cpp`, `src/ik2/ik2_kernels.cu/.cuh`
  at HEAD are byte-identical to elastic-3's tip `c501a1972` - the REPORT's claim, confirmed by empty diff.
- `serve/test_priority.py` keeps BOTH wires, as claimed: hy4's G5 pins (`serve/test_priority.py:1447-1448`)
  and ik2's G9 READY pins (`:1450-1451`) + g9's driver test (`:1476`). Every static pin it asserts is
  satisfied at HEAD (`src/ik2/ik2_main.cu:11046-11048`, `src/hy4/hy4_main.cpp`, `src/mm3/mm3_main.cpp`),
  and the READY word-parsing it leans on (`serve/server.py:1594-1597`) is token-based, so
  `stop pause multi=4` yields exactly can_pause + multi=4 + keeps_stopped_read as the test asserts.
- No lock is touched by either merge: zero lock-related diff lines vs both branch tips; the engine's
  std::mutexes (`src/ik2/ik2_main.cu:9471,10080,11055`) are exactly the ones the branch reviews covered.

## Verified - the three upstream ports match their originals

- Step 3 vs upstream `41a7e4212`: the `serve/frontend.py` and `serve/server.py` edits are identical;
  the upstream `tools/maya_quants.py` comment update is against upstream's own text - our kept-ours
  comment (`tools/maya_quants.py:50-51`) carries no stale "minimal reads as off" sentence, nothing to carry.
- Step 4 vs upstream `86bee4be0`: `graph_exec` (`src/ik2/ik2_main.cu:3474`) and all three call sites
  (`:4715/4726`, `:5316/5323`, `:5717/5723`) are upstream line-for-line, only "maya-ik2:" -> "saguaro-ik2:"
  on the one stderr line. The tp member graph (`:6567-6574`) is left as upstream left it, as said.
- Step 5 vs upstream `863e9b567`: `src/ik2/ik2_tier.hpp` and `tests/ik2_tier_test.cpp` differ only by
  the house renames (maya-ik2->saguaro-ik2, IK2_*->SAGUARO_IK2_*). The helper is referenced NOWHERE in
  `src/ik2/ik2_main.cu` (0 hits) - the deferral really is default-unchanged; its wiring map in the
  REPORT checks out against the code (:1389 init, :1494 picks branch, :1529-1532 pool loop with b4's
  `n_load`, :4207 `two_setup`, :4417 `lend_grow`, :9959 `EC.init`).

## Verified - OFF paths, house rules

- Effort OFF / any word but `minimal`: `effort_kwargs` returns the same dict as before
  (`serve/frontend.py:263` adds `effort_name` for `minimal` only); `render` pops `effort_name` at its
  top (`serve/frontend.py:107`) so it never reaches a jinja template or the GEN line; hy4/GLM/MiniMax/
  DeepSeek read `minimal` as off exactly as before (`serve/test_server.py:366-369` still pins GLM's).
  The inkling prefill skip (`serve/server.py:5593-5595`) can only fire on `effort_name == "minimal"`.
- Step 4 is byte-identical until the card is near-full: at >=256 MiB free the code is the old
  capture+instantiate; the refusal path launches the same kernels one-by-one through the shape the
  pre-existing `!g_graph` branch already used, clears the OOM error (`cudaGetLastError`), still
  `CU()`-aborts a non-OOM instantiate failure, and the slot-switch graph destroy (`:4708`) stays
  `G.exec`-guarded. Single stderr line, once; `g_graph_full` is touched only on the decode thread;
  no locks, no interleaved prints.
- CHANGELOG says it changes answers (`CHANGELOG.md:98-101`), as the plan demanded.
- Generated file: `serve/qfn_engine.py` and `engines/qfn` - ZERO commits in the range. No absolute
  out-of-repo path in any added line (the only `/opt/rocm` is a report sentence); no secrets;
  commit range carries no Co-Authored-By / Claude-Session / Assisted-by trailers.
- "Already in base" claims all hold: `SAGUARO_IK2_FLASH_TURING` at `src/ik2/ik2_kernels.cu:7581` +
  `src/ik2/ik2_main.cu:8436` (default = our one-tile form); `b7b0675b6` (#1263) an ancestor of base;
  `_force_tool` at `serve/server.py:5573` + `test_required_call_opens_in_its_own_form`
  (`serve/test_inkling2_frontend.py:221`); streamed tools live (call site below, nit 2).

## Findings (by severity)

MEDIUM - 1. The server-side half of #1129 is exercised by no test this round ran, or exists.
`serve/server.py:5593-5595` (no thinking-off prefill for `minimal`) has no case in `serve.test_server`
(no inkling effort test at all; its `minimal` pins at `serve/test_server.py:366-369` are GLM's), and
the file that IS the gate - the edited `serve/test_inkling2_frontend.py:113-120` - covers only the
template mapping and was not run (the REPORT's open question 3 owns that for the frontend file, but
is silent on the server.py half, which no test covers anywhere). Traced statically it is correct
(`effort_kwargs` -> `serve/frontend.py:263` -> render branch `:171-172` -> effort_map 0.1 in
`tools/ik2/chat_template.jinja:1`; and with `thinking=False` the parser still opens the reasoning
segment through `InklingRewriter`'s `THINK_AGAIN`, `serve/frontend.py:1271` + `:1615-1621`), the
change is per-request opt-in and `serve.test_server`'s 197 pass - hence nits, not FIX-FIRST. Before
merge the next CI pass must run `serve.test_inkling2_frontend` (add it to the named set, or add an
inkling `minimal` prepare case to `test_server`).

NIT - 2. The new REPORT's file:line anchors drift (names and claims all correct): `graph_exec` is
`src/ik2/ik2_main.cu:3474` (REPORT :3470, which is the `g_graph_full` line); the ik2 READY strings
are at `:11046-11047` (REPORT :10601-10602); `OutputParser(..., stream_tools=True)` is
`serve/server.py:6489`, not `serve/frontend.py:1313` (that is the `__init__` signature). The same
class the round-5 review flagged; refresh them at merge.
NIT - 3. `CMakeLists.txt:259-265`: step 5 re-indented the two untouched `hy4_plan_test` lines from
two to three spaces - inconsistent with the file's two-space style; cosmetic.
NIT - 4. The plan asks the REPORT for "what a card test must check"; the four deferrals carry full
card specs, but the shipped #1196 fallback carries none. One line closes it: near-full card,
`--parallel` with more conversation-shapes than there is room for graphs - the `saguaro-ik2:` line
prints exactly once, every request answers, and answers are graph-identical (mode A unchanged).

INFO - 5. `g_graph_full` never resets (`src/ik2/ik2_main.cu:3470/3487`): once free VRAM dips below
256 MiB, no capture is retried even after the elastic tier gives memory back. Upstream's design.
INFO - 6. Under `--tp` the member graph (`src/ik2/ik2_main.cu:6567-6574`) still instantiates
unguarded, so the #1196 503 shape survives there - "left as upstream left it", as the REPORT says.
INFO - 7. inkling + `minimal` + tiny `max_tokens`: prepare still reports `thinking=False`
(`serve/server.py:5776`), so the Inkling thinking-answer reserve / server-close at
`serve/server.py:6648` does not arm while the model now genuinely thinks at 0.1 - at
`max_new <= THINK_TINY_LIMIT` the thinking can eat the answer. Upstream `41a7e4212` has the same gap.
INFO - 8. `minimal` named through the SHARED/default config still reads as off and prints as "none":
`serve/server.py:9908-9910` and the startup display at `:10851` pass through `effort_name`, which
maps `minimal` -> "none" (`serve/frontend.py:241-248`); only a request's own `reasoning_effort`
reaches the 0.1. Upstream left those paths untouched too.
INFO - 9. Scope vs plan: five of the nine "take upstream's" items land deferred (whole-layer engine
wiring, #1219 block types, thinking budget, ablation + Inkling 2 Small), each gated off, byte-identical
by default, with a written spec and a card/CI requirement - the u84a staging precedent, said openly in
the REPORT. A manager decision, not a defect.

## Bottom line

MERGE-WITH-NITS: the merges are lossless and exactly as documented, the three upstream ports are
faithful, every OFF path is unchanged, the plan's four modules reproduce the reported results, and
the generated QFN file is untouched. Clear nit 1 (run or extend the tests before shipping #1129),
refresh the REPORT's anchors (nit 2) and its #1196 card line (nit 4), and this range merges.
