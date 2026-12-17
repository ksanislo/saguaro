# REVIEW-RESULT - int-140b4 (the nine 1.3.11 fixes + setup-peer-device-mismatch onto int-140b2)

Verdict: MERGE-WITH-NITS

Reviewed `git diff 2cb9dc67ec26989913235661adc02c94d03193cd..HEAD` (HEAD `afa6803da2`, 12 commits on the line: the
ten merges in the plan's order, then `d6172cbaef` the CHANGELOG/VERSION move, then `afa6803da2` the report) read-only
against PLAN-int-140b4.md and REPORT-int-140b4.md. The whole diff is 43 files, +2483/-106; excluding the report
itself, 42 files +2328/-106, exactly the report's count. Every merge's second parent is the plan's branch tip in the
plan's order, verified against the merge structure (below). No correctness bug found; no required plan item skipped.
Every test the report names was re-run here CPU-only, one module at a time, counts matching, plus the six adjacent
modules the report left for the manager (all green - see below). No GPU built or run: no CUDA/HIP test binary, no
engine, no nvidia-smi; the only builds are a CPU CMake configure of `engines/qfn` and two `g++` compiles of the
Metal arithmetic headers, all under `scratch/review/`.

## Plan conformance (binding)

Every item the PLAN requires, done (commit) or not:

| item | status |
|---|---|
| 1. Base is int-140b2 (= v1.4.0-beta.3, `2cb9dc67ec`) | **done** - merge 1 (`3d719daa45`)'s first parent is `2cb9dc67ec`; the whole diff starts there |
| 2. Merge the nine 1.3.11 branches of int-1311a, in the plan's order | **done** - merges 1-9, each second parent the plan's tip in order: `84a81a62e8` p40-dense-f32-thresholds (`3d719daa45`), `5db2616294` hip-batch-fault-226k (`bf702faaa6`), `adb00a77a9` setup-single-gpu-keep (`aea35b381a`), `c6eeb5493b` ctx-bar-unbacked (`313f050b15`), `9551bd9a97` ctx-overalloc-notice (`f0a828e712`), `5e727bf276` wait-forever-refusal (`5d06304d26`), `7fe089b259` grow-or-wait-1311 (`8e7cbadfa6`), `a2dc14908f` metal-ctx-check-1311 (`6feff4885c`), `848c16b4b4` mac-slotgive-review (`5180ce3d98`); each tip reachable and reviewed on its own branch (those reviews ride in the history). The p40 branch ref no longer exists; merged via the reachable tip `84a81a62e8` that int-1311a's merge 1 recorded, as MERGE-STATUS.md anticipated |
| 3. Merge setup-peer-device-mismatch | **done** - merge 10 (`04e540067f`), second parent `1aebd21068` |
| 4. Conflicts resolved by PORTING each fix's intent onto 1.4's code, never reverting 1.4 work | **done** - every conflict verified resolved onto 1.4: CHANGELOG/VERSION kept 1.4 in merges 1/3/4/5/6/7/8/10 with the one beta.4 section written once at the end (`d6172cbaef`); serve/server.py purely additive over 1.4 in merges 4/5 (zero lines of 1.4 removed, re-verified, py_compile clean); generate.cpp's BIDLE resolved to 1.4's `protocol_printf` in merge 9 (the three BIDLE sites - generate.cpp:24651, :24704, :24797 - each single, on disjoint paths, no duplicate emission); window.cpp purely additive in merge 8; the branches' agent working files dropped per afbbc11d3b's rule in every merge |
| 5. Where a 1.3.x fix is already superseded by 1.4 (say which commit/rule), keep 1.4 and say so in the report | **done** - the report's superseded check: none of the ten was already superseded, with the two near-cases named (1.4's Planner `kv_ctx_guarantee` is the CUDA/HIP load-time guarantee the Metal check complements, merge 8; 1.4's protocol channel is why merge 9's BIDLE resolved to 1.4's call); no 1.3.x fix was dropped |
| 6. A check that fails also on int-140b2 is listed, not fixed | **done** - no check failed (all 19 Python modules and the C++ targets green, re-run here), so the plan's "list, not fix" branch had nothing to list; the report says so |
| 7. CHANGELOG: a "1.4.0-beta.4 (prerelease)" section naming the 1.3.11 fixes once (short) | **done** - `d6172cbaef`: one `### Saguaro 1.4.0-beta.4 (prerelease)` section (CHANGELOG.md:22) naming the ten fixes once, short (nine bullets; ctx-bar-unbacked and ctx-overalloc-notice share one); VERSION 1.4.0-beta.3 -> 1.4.0-beta.4 per serve/test_update.py's heading pin, the module re-run here 31 OK |
| 8. REPORT-int-140b4.md untracked | **done with a disclosed deviation** - the report is written and thorough (`afa6803da2`), but committed (tracked) because the run's instruction requires committing the report, which conflicts with the plan's "untracked" wording; the coder flags this as its open question 1. The substantive requirement (a complete report) is met; only the tracked/untracked status deviates, per a conflicting operator instruction |

No required item is unmet; the one deviation (item 8) is a status detail forced by the run's own instruction and is
disclosed, not a skipped substantive item.

## Correctness

- **Merge structure**: the ten merges and their second parents match the plan's order exactly (table above); merge 1's
  first parent is the base; merge 6 (`5d06304d26`) has the two merge bases the report claims (`84a81a62e8` and
  `d252157ace`, the branch's own v1.3.10 base merge `654ed1549e`), so the recursive merge carried only the branch's
  own commits.
- **The wait-forever-refusal bound** (serve/qfn_engine.py): `room_idle` is a per-request count bumped only at idle
  refusals (:2870, outside any lock) and reset when a running request ends (:2903-2904, under the existing
  `slot_cv`, no nested acquire of a non-reentrant lock); past `ROOM_IDLE_REFUSALS_MAX = 2` (:2803) the request ends
  with EngineOutOfVram/EngineOutOfRam carrying the numbers. The raise lands after the slot is freed and before
  `no_room += 1`, so the counter stays balanced; the busy-slot path never counts, and item C's single-refusal course
  still answers on the retry (pinned at serve/test_saguaro_fake.py:111).
- **grow-or-wait** (generate.cpp): the decision is the pure header `strata/program/grow_wait.hpp`; `grow_waits` is
  pump-thread-local like `bs` (fixed-size, never resized), no new locks or threads; every new line is a single
  stderr fprintf or one stdout fwrite+fflush, matching the file's existing one-write pattern. The three BIDLE sites
  (generate.cpp:24651, :24704, :24797) are each emitted once, on disjoint paths, through 1.4's `protocol_printf`.
- **Feature OFF unchanged**: the Monitor's red tail and notice are scoped to `.sbar--tail`/`.c-unbacked` (the base
  `.sbar` rule byte-identical); the 5 ms serve-loop poll runs only while a wait is active (generate.cpp:24915);
  every Metal edit is inside `#if defined(SAGUARO_GPU_METAL)` with the CUDA/HIP `#else` lines kept verbatim; below
  the refusal bound the only change is the wait log line's text (serve/qfn_engine.py:2885), whose pins hold (the six
  adjacent modules re-run green here). The one shape change with the feature silent is /health's `over_allocated`
  key (INFO-1 below).
- **Generated file**: serve/qfn_engine.py's change rode in via merge 6, byte-for-byte the branch's fix; the generator
  pair (engines/qfn/serve/server.py, tools/saguaro/extract_qfn_engine.py) does not exist in this tree and the file's
  own header says "This file is the source: edit it directly", so no hand-edit or regeneration was due (verified).
- **Tests exercise the change**: the new tests are substantive and pin the new behaviour (the hopeless card ends with
  the numbers within seconds and the engine goes on; the kept-reserve notice fires only on a real keep; the peer
  rule's arithmetic; the grow-or-wait decision's branches). No test was weakened (see NIT-1 for the one direction
  change, analysed and routed to the manager).
- **No paths outside the repo, no secrets**: the diff's only absolute-path hit is a test fixture value (`lib_dirs`),
  not a filesystem access; tests use `tempfile.TemporaryDirectory` under TMPDIR; no credentials or keys.

## Findings by severity

No MAJOR finding; nothing blocking. NITs and INFOs below, each carried from a branch review or cosmetic.

- **NIT-1 (the one test-direction change; routed to the manager per the brief).** serve/test_saguaro_fake.py:122.
  The base's `test_a_card_too_small_for_the_prompt_waits_and_is_never_refused` (:118) asserted a 128-token prompt on
  a 1 MiB card WAITS and is NEVER refused (`assertNotIn("error", ended)`, caller cancels). HEAD's
  `test_a_card_that_can_never_hold_the_prompt_ends_with_the_numbers_not_a_wait` asserts the same request ENDS with
  EngineOutOfVram carrying the numbers ("128", "262,144", "waiting for a slot cannot answer it") within 30 s, and the
  engine goes on for what fits. This is the direction the brief's rule names, so it goes to the manager. My reading
  is that it is NOT the rule's FIX-FIRST case, for five reasons: (a) the base test did not assert "answered" - it
  asserted "never refused / waits forever" (a pending state), while the actual answered test
  (`test_an_admission_refused_once_is_waited_out_and_answered_on_the_retry`, serve/test_saguaro_fake.py:111) is
  preserved and still asserts answered, so the rule's literal "from answered" trigger does not fire; (b) no assertion
  is weakened - the replacement pins strictly more (exception type, the numbers, a time bound, engine-continues);
  (c) the change is the intended behaviour of the wait-forever-refusal fix being merged, required by that branch's
  own plan ("the plan's case asserting the new behaviour"), and disclosed (REPORT-int-140b4.md:31-34); (d) the
  authoritative branch review `5e727bf276` (in the merged history) weighed this exact change and judged it "not the
  brief's FIX-FIRST direction", noting the old assertion could not hold on the base (item C answers on retry), that
  int-14a's `730692ce6f` (already in the base) made the same adaptation, and that the new tests are stronger;
  (e) no working request is affected - a request whose need is past everything the engine can free now ends with a
  clear error instead of hanging forever, and servable requests are still answered (pinned at :111). I therefore do
  not hold the merge for it, but the manager should confirm, since the brief routes any such change here.
- **NIT-2.** saguaro.py:2350 - `keep_config_gpus`'s `int(prev["gpu"][0])` tracebacks on a hand-edited non-integer
  config entry, where the old join degraded to the picker's clean refusal. Carried from the setup-single-gpu-keep
  branch review (NIT-2); edge case only, the branch's tests pass.
- **NIT-3.** `kept_reserve_says` is not wired into `write_config_qfn` / `write_config_qwen4`, so on those families a
  display-state change rewrites the rule's reserve with no setup line. The branch plan's six wirings (GLM, DeepSeek,
  ERNIE, MiniMax, Hy4, Ling) are complete; whether Ken's intent covers Qwen4/QFN is the manager's call. Carried from
  the setup-single-gpu-keep branch review (NIT-1); the report's open question 2.
- **NIT-4.** Missing trailing newlines: engines/qfn/metal/src/engine/ctx_check.h:80,
  engines/qfn/include/strata/program/grow_wait.hpp:54, engines/qfn/src/program/grow_wait_test.cpp:64. Cosmetic (the
  house has fixed such before).
- **NIT-5.** generate.cpp:19081 - slot_yarn's YaRN-row wait branch returns before `device_fatal_if_sticky` (:19084),
  whereas slot_grow_or_end checks it before waiting (:18749): a dead context waits to the serve-loop guard instead of
  aborting at once. Pacing/ordering only; carried from the grow-or-wait branch review; the report's open question 4.
- **NIT-6.** `GrowWait::next`/`said` is not reset across slot reuse (struct at generate.cpp:18646; slot_end resets
  only `.waiting` at :18692), so a reused slot's new wait's first give-way run is delayed up to kRetryMs. Pacing only;
  carried from the grow-or-wait branch review; the report's open question 4.
- **INFO-1.** serve/server.py:10358 - /health now always carries `"over_allocated"` (false when the engine reports no
  whole-context figure or the RAM cannot be read): a JSON shape change even when the feature is silent. Inherent to a
  flag that must exist to be read; the two figures ride only when there are some; accepted in the branch review.
- **INFO-2.** The report's file count (42 files, +2328/-106) excludes REPORT-int-140b4.md itself; the full diff is 43
  files, +2483/-106. Consistent, not a discrepancy.
- **INFO-3 (closes a gap the report left open).** The six adjacent CPU modules the wait-forever-refusal branch review
  hand-checked but did not run - serve/test_batch_admit_fallback, test_room_wait_bound, test_paul_kv_giveway,
  test_paul_kv_rc3, test_lone_in_main, test_vram_refusal - were run here, all green (14 / 6 / 16 / 11 / 8 / 4 tests),
  so the refusal bound's pins hold against the merged tree. test_qfn_vram_finish (also on that list) re-ran 6 OK.
- **Carried disclosures** (from the branch reviews, left as the branches left them, not re-litigated here): the
  EngineOutOfVram error code's 503-vs-400 phrasing (report open question 3) and the cosmetic need-vs-ctx_fits
  boundary in the Metal check (report open question 5).

## Tests re-run by this review (CPU-only, one module at a time)

Python, counts matching the report exactly: tools.test_dense_f32_thresholds 7, tools.test_maya_hip 67,
tools.test_maya_prefill 9, tools.test_setup_ds4 130, tools.test_setup_hy4 38, tools.test_setup_ling 39,
tools.test_setup_mm3 38, tools.test_setup_qwen4 119, serve.test_context_panel 47, serve.test_dashboard 107,
serve.test_saguaro_fake 5 (TMPDIR=scratch), tools.test_grow_or_wait 9, serve.test_qfn_vram_finish 6,
tools.test_qfn_fit 64, tools.test_setup_qfn 223 (1 skip), tools.test_settings_doc 5, tools.test_tuning_doc 3,
tools.test_docs_new_engines 7, serve.test_update 31. C++: a CPU CMake configure of engines/qfn (scratch/review/build,
no CUDA/HIP targets) built grow_wait_test ("all passed"), batch_rows_test ("ok") and vram_park_pick_test ("24 checks
OK") warning-free; ctx_check_test compiled with `g++ -std=c++20 -Wall -Wextra -Werror` - 26/26 ok, exit 0;
arena_budget_test compiled with `g++ -std=c++20 -Wall -Wextra` - 72 checks ok. Plus the six adjacent modules of
INFO-3, all green.

## GPU / real-box checks left to the manager

The report's list stands complete; this review adds nothing to it and ran none of it (no GPU, no Metal toolchain):
the p40 gemm_f32_parity on the P40 and the real CUDA 12.x sm_61 build; the hip-batch-fault mortar-card repro, the
real HIP/CUDA compile of verify.cpp and the parity set; the setup-single-gpu-keep mortar box (9070 XT + iGPU re-setup),
a two-card HIP box, the notice end to end and the NVIDIA keep regression; the ctx-bar/overalloc served page against a
real engine's HMEM/KMEM figures and /health end to end; the grow-or-wait card wait behaviour (generate.cpp's TU
compiles only in a GPU build); the Metal build and load-time lines on a Mac plus the macos.yml CI run; the mac-slotgive
Mac served-smoke / restart-saves / long-ctx and the CUDA runtime suite; and setup-peer-device-mismatch on Paul's box
(a 2x P40 byte-identical, no_peer, Flash-Next, the session-save line).

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree, so no SPEC rule ids apply; the
conformance lint tools/review_lint.py and docs/LINTS.md are present, and this review carries their pieces - the verdict
line, the Plan conformance table above, and this line - plus the brief's operational rules: read-only apart from this
file, relative paths only, no cd / no git stash, CPU-only tests one module at a time, no GPU, no sub-agents, scratch/
for artifacts, and no attribution lines).