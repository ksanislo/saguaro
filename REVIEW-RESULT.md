VERDICT: MERGE

Review of the coder's review (REPORT-mac-both-review-142.md) of the Mac's merged 1.4.2 branch
(`git diff 9cb6cab422..10f5843da1`, 13 C++ files, +214/-28: the slot's K/V that shrinks to a shorter
new chat, the expert arena's regrow start, and the slot rule for a chat whose old conversation could not
be saved). I re-ran the builds, the HIP check and the plan's tests myself (CPU only, no GPU, no engine
run) and traced the changed code; I concur with the coder's MERGE. No correctness fault found. The two
non-fault observations the coder left (below) I confirm are cosmetic / comment-only and correctly left.

## What I re-ran myself (not taken on trust)

- CUDA build of the changed targets: touched the changed headers + generate.cpp/read_beat.hpp and rebuilt
  `saguaro-qfn` in scratch/build-cuda (the configure the coder made: `-DCMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc`, arch sm_75, pinned ggml), `nice -n 10 ... -j 6`: rc=0, generate.cpp.o
  and read_beat.cpp.o recompiled and the binary linked (scratch/review-cuda-build.log). The unchanged
  .cu objects do not depend on the touched headers (ninja rebuilt no .cu), so the changed code is what
  this verifies; the coder's full 257-target build stands for the rest.
- HIP syntax check, changed files only: `-fsyntax-only` through the existing
  scratch/hip-syntax/configure/compile_commands.json database (configured once via
  tools/hip_syntax_check.py, rocm-7.1-syntax / gfx1201 / pinned ggml), `nice`d. The one changed TU with a
  HIP entry, `engines/qfn/src/program/generate.cpp`, is CLEAN (rc=0) with **0 warnings on any changed
  line** (verified by mapping every `generate.cpp:LINE:` warning against the changed hunks; the warnings
  are pre-existing toolchain-header / unchanged-line ones). I reproduced the report's 957-warning-line
  count on a fresh run; the raw count moves with toolchain state (81-957 stderr lines across runs) but
  the substance - clean, none on a changed line - is stable. The other 12 changed files have no HIP entry
  (headers, Metal-only sources, tests - the configure sets MAYA_BUILD_TESTS=OFF): files with no HIP part
  need no HIP check, and what they declare compiles into generate.cpp on HIP, which passed. I did NOT run
  the 668-file sweep (the integration runs it once).
- Plan's CPU tests, each run alone with CUDA_VISIBLE_DEVICES=/HIP_VISIBLE_DEVICES= empty, all pass:
  slot_persist_test (ok), kv_grow_test (29 checks), broker_test (104 checks), unified_drain_test (283
  checks), mac_facts_test (all passed), mm3_kv_host_growth_test (ok, standalone - not registered in a CPU
  configure). The engine's own set: `ctest --test-dir scratch/build-qfn -j 1` = 196 tests, 0 failed,
  4 skipped (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - AVX-512 gates
  this host lacks), 286 s (scratch/review-engine-ctest.log) - matches the report exactly.
- Python tests of the changed files: I ran the report's 9 modules (tools.test_arena_regrow,
  serve.test_paul_kv_180k_2, serve.test_paul_kv_giveway, tools.test_hang_2111_give_wait,
  tools.test_planner_metal_lines, tools.test_gen_region_map, tools.test_delete_engine_refusals,
  serve.test_dashboard, tools.test_crash_trace_page_parity) - all OK - and, to test the report's
  completeness claim, 19 more serve//tools modules that read the changed generate.cpp (test_grow_or_wait,
  test_engine_exit_save, test_batch_logit_bias, test_batch_admit_fallback, test_batch_slot_penalties,
  test_lone_in_main, test_new_engines_ui, test_paul_kv_180k, test_paul_kv_rc3, test_priority,
  test_priority_engine_cut, test_qfn_read_beats, test_qwen4_yield, test_read_rate, test_slot_cvec,
  test_hang_2111_grow_beats, test_p3_exit, test_ram_growth, test_spec_pipe_rollback, test_pr19_vram_gate,
  test_rename_upstream, test_stdout_lint, test_release_gate, test_check_pre75, test_repeatable_switches,
  test_cfg7_completeness, test_setup_clangcl) - all OK. The code move in generate.cpp breaks none of them.
  The report's exclusion of tools/test_setup_qfn.py is correct: its generate.cpp references are docstring
  line-number citations, not parsed content or assertions (verified).

## Findings by severity

None (no correctness bug, no weakened test, no lock/thread fault, no path/secret leak). Verified:

- Save rule (slot_take_after_save, slot_persist.hpp:53-56): `saved ? go : busy ? wait : go_unsaved`
  matches persist_slot's contract exactly. `busy` is set only on the "engine has the slot in use" path
  (generate.cpp:19336-19339: pipelined groups, device sync, drafter, pass runner); a real save failure
  (park_body/turn_capture, :19349-19359) returns false with busy unset; every early `return true` (no
  session dir :19284, save not wanted :19294, already saved :19304, a queued turn save landed :19312) is
  a `go`. Busy -> wait returns no_room with more=1 (:20963-20965); the server re-asks (qfn_engine.py:3438
  keys the retry on more=1, and :3007 sends both "ram" and "solo" to the same _leave_slot wait, so the
  busy wait never counts towards D-053's last-resort refusal and resolves). A failed save runs the new
  chat with one log line per takeover (:20967-20969) - two lines per event, never per turn (turns of the
  same chat have continues==true and never reach the block). go_unsaved fires only on an idle slot
  (`!sl.active`, :20955; an active slot is refused at :20842), and a failed save writes nothing, so the
  old chat's later return restores from its turn saves when they exist and otherwise re-reads from the
  prompt - no token the client did not resend is lost, and no request is refused over a save. Every
  caller of persist_slot followed (:19361 dead, :19866, :20959 the changed one, :23259, :23765, :23978,
  :29242, and the fast lane's light save read_beat.hpp:238-239 whose failed light save falls back to the
  queued way).
- Diverging-checkpoint resume now persists: the old `from_this` skip is gone (generate.cpp:20955 is now
  `sl.cached && !sl.active && !continues`; persist_slot gets from_this_slot=false, :20959), so a request
  that resumes from a checkpoint prefix but diverges just past it (a shared opening) is persisted instead
  of silently cutting the held tail. persist_slot's own wanted / already-saved checks still skip a save
  that is not needed, so this widens persistence only where a save is genuinely wanted. This is the
  branch's point and changes CUDA/HIP too (backend-agnostic), as the report says.
- Shrinking slot cannot lose a running/saving chat's rows: the trim note (kv_take) is recorded only at
  the admission of an idle slot (queued generate.cpp:21110-21111 after the `sl.active` refusal; lane
  read_beat.hpp:250 after the active/reading checks at :187); the resize is deferred to the slot's next
  step (kv_fit, window.cpp:3841-3853) - never while a window is in flight - and kv_trim_cap (kv_grow.hpp:
  77-80) = max(noted, cells) rounded to a step, floored at the first capacity, capped at max_cells, so
  the trim never cuts below what that step writes. The taken path clamps `used` to `from`
  (window.cpp:3847). taken<->shrink_to is reset at all assignment sites (window.cpp:3844-3845, 3889-3890,
  3900-3901, 3990-region kv_room). The size is right again on regrow: kv_fit regrows whenever
  cells > cap (:3855), pinned by kv_grow_test's 5 new kv_trim_cap checks and mac_facts_test's 6 new
  arena-short kv_take_cap checks.
- Arena regrow after a taken trim goes through the drain in steps, not a bulk arena_regrow: kv_fit counts
  kv_taken_ (window.cpp:3851), foreign_unified_tick notices it (generate.cpp:23414-23417) and calls
  udrain->kv_gave() (unified_drain.hpp:319, the same size-that-brought-a-warn reset lasting_warn's give
  does). The drain hooks (add_slot :16240, foreign_unified_tick) are entirely inside the
  SAGUARO_GPU_METAL guard (generate.cpp:23292-23459), and window_kv_take is the empty CudaStep seat
  (step_cuda.cpp:194), so the moved call at :21110 and the lane call do nothing on CUDA/HIP - Metal-only,
  as the comment says. CUDA and HIP behave as before except the intended backend-agnostic save rule.
  (Caveat the report already flags: with SAGUARO_METAL_UNIFIED_DRAIN=0 a taken trim does not regrow the
  arena directly - the drain-off shape the regrow-start review left as the manager's open question 3; the
  switch defaults ON.)
- Pictures (step 4): the rule holds at every changed place. `continues` still compares tokens AND pictures
  (`own_pics(sl.imgs, sl.ids.size())`, generate.cpp:20947); the takeover still passes the request's
  pictures to persist_slot (`&j.imgs`, :20960) and slot_persist_wanted's state_matches (slot_persist.hpp:
  35-40, unchanged) makes a picture mismatch a wanted save; the fast lane excludes picture requests
  outright (read_beat.hpp:180, `r.img` -> false), so its token-only outer check cannot meet a picture
  request.
- Locks / threads / stdout: the new drain-tick code is lock-free (kv_gave sets a bool, window_kv_taken
  reads an atomic) and runs before the fp_mu guard (generate.cpp:23414-23417 then :23419), on the one
  thread the surrounding comment establishes touches the drain; no nested acquire of a non-reentrant lock.
  The new log lines (the go_unsaved fprintf :20968, the no_room BRA protocol line) are each one complete
  line to one sink - no mid-line stdout interleaving.
- Generated file: serve/qfn_engine.py is NOT in the diff (verified `git diff --stat` empty for it), so
  the "changed only via its source + generator" rule is not engaged.
- No paths outside the repo and no secrets in the added lines (grepped: no /data,/home,/tmp,/opt,/Users
  absolute paths, no password/key/token/credential strings, no toolchain paths in code).
- D-069 (no decision by a card's product name): the only product-name mentions in the diff are comment/
  docstring context ("M2 Max 32 GB", mac_facts.hpp:393, unified_drain_test.cpp:501) describing where a
  problem was observed; every figure the code reads comes from the card / stream (given_bytes, level,
  pct, free bytes), never from a product name. No new product-name decision.

## Non-fault observations (I concur with the coder's dismissal)

1. The busy-wait sets room_ram as well as room_later (generate.cpp:20964), so its BRA line says "ram"
   for what is a busy engine. Cosmetic: qfn_engine.py:3007 sends both "ram" and "solo" to the same
   _leave_slot wait and the retry keys on more=1, so the label drives no behaviour. Not worth churning a
   merged branch's admission path.
2. window.cpp:3896-3897's comment ends mid-sentence ("...where a growth would"). Comment-only, no
   testable behaviour.

## Plan conformance

The PLAN (PLAN-mac-both-review-142.md) names ref/RULES.md as binding and no PLAN-UPDATE / RCA as binding
(it names the prior REPORT-mac-regrow-start-review-142.md only as context for an open question). Each
numbered item, and my independent check of it:

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Build the QFN engine for CUDA (sm_75) and run tools/hip_syntax_check.py on the changed files, both niced | done - I rebuilt saguaro-qfn (rc=0) and re-ran the changed-file HIP syntax check (generate.cpp clean, 0 warnings on changed lines); the 668-file sweep correctly left to integration |
| 2 | Save rule (slot_take_after_save): busy->wait, failed save->log once and run; follow every persist_slot caller; old chat's return read again; no flood / per-turn cost | done - traced persist_slot's contract and all callers (generate.cpp:19279-19360 and the 7 call sites), the busy/unsaved semantics, the idle-only go_unsaved, and the no-flood shape; logic sound |
| 3 | Shrinking slot: no rows lost for a running/saving chat; size right on regrow; CUDA/HIP unchanged unless the branch says why | done - verified the idle-only trim note, the resize done at the slot's next step (kv_fit), kv_trim_cap, the drain regrow, and the Metal-only / CUDA-no-op guards; CUDA/HIP differ only by the intended backend-agnostic save rule |
| 4 | Saves with pictures: the own_pics / imgs comparison rule holds at every changed place | done - verified `continues` (generate.cpp:20947), the takeover's &j.imgs (:20960), state_matches (slot_persist.hpp:35-40), and the lane's picture exclusion (read_beat.hpp:180) |
| 5 | Run the CPU tests (slot_persist, drain, broker, kv_grow, kv_host_growth, the engine's own set) and the Python tests of the changed files | done - I ran all six native tests and the 196-test engine ctest set (0 failed, 4 AVX-512 skips) and 28 Python modules that read the changed files; all pass |
| - | Finish with REPORT-mac-both-review-142.md and a verdict (MERGE / FIX-FIRST) | done - the report exists and carries a MERGE verdict, which I concur with |

No required item is missing or deferred by the coder. No test was changed from "answered" to
"refused/fails" and no assertion was weakened: every test change in the diff is an addition (3 new
slot_take_after_save checks, 5 new kv_trim_cap checks, 6 new arena-short kv_take_cap checks, the broker
add_slot block, and the unified_drain how==2 / no-CLEAR / share-bar cases that extend - not replace - the
original two cases). The one setup change (unified_drain_test's Seat now calls broker->add_slot to match
generate.cpp) reflects the new call and weakens nothing.

Rules checked: CTX-1 (a memory short is a wait, never a refusal - the busy->wait path preserves it,
generate.cpp:20963-20965) and D-053 (last-resort memory refusal - more=1 keeps a busy wait from counting
towards it, qfn_engine.py:_leave_slot); D-069 (no product-name decision) confirmed above.
plans/arch-next/SPEC-saguaro.md is not present in this worktree, so I checked these against the rules as
the changed code and ref/RULES.md state them.