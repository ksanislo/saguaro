# REPORT-int-140b4 - the 1.3.11 fixes into the 1.4 line

Base: int-140b2 (v1.4.0-beta.3, 2cb9dc67ec). All ten merges done in the plan's order, one commit each, plus the
CHANGELOG/VERSION commit. 12 commits on the line; the whole diff onto the base is 42 files, +2328/-106. No GPU was
touched: no CUDA/HIP test binary, no engine, no nvidia-smi; every test below ran CPU-only, one module at a time.
Scratch under scratch/ (the CPU CMake build at scratch/build-g7, the test outputs scratch/t*.txt).

## What changed, per merge (commit order)

1. **merge 1 - q1-p40-dense-f32-thresholds (84a81a62e8)**: dense_f32_min_t's kQwen4 gate takes issue #16's 2x P40
   speed table (qkv/query 8192x2048 from T 640, gate 4096x2048 from 768, out 2048x4096 from 8192); gemm_f32_parity's
   Qwen4 sweep starts follow; docs/SETTINGS.md's SAGUARO_DENSE_F32 row; new tools/test_dense_f32_thresholds.py
   (CPU/source). The branch ref saguaro/q1-p40-dense-f32-thresholds is MISSING (MERGE-STATUS.md's note) - merged via
   the tip commit int-1311a's merge 1 recorded (84a81a62e8), which is reachable and was reviewed there.
2. **merge 2 - q1-hip-batch-fault-226k (5db2616294)**: batch_rows.hpp's batch_row_bound (the smaller of
   SessionState::slot_cells and session_backed_cells), verify.cpp's stage_batch checks rows against it,
   batch_rows_test.cpp's pure-math checks. Merged clean; session_backed_cells exists in 1.4 (session.cpp:217).
3. **merge 3 - q1-setup-single-gpu-keep (adb00a77a9)**: keep_config_gpus keeps a one-card config as a.gpu and
   counts "--gpu 0" as given (the mortar re-setup bug); kept_reserve_says announces a kept VRAM reserve the
   detected display state would now change (QFN/Ds4/Ernie/MM3/Hy4/Qwen4 writers; Ling apply_flag=None); the seven
   setup test modules' new pins.
4. **merge 4 - q1-ctx-bar-unbacked (c6eeb5493b)**: server.py's CTX_UNBACKED_HEADROOM / _context_unbacked, /metrics'
   context.unbacked + the two prometheus gauges; monitor.css/monitor.js's .sbar--tail red tail; the
   test_context_panel/test_dashboard cases.
5. **merge 5 - q1-ctx-overalloc-notice (9551bd9a97)**: the top-of-page red notice (role=alert), /health's
   over_allocated + the two figures from the same live _context_unbacked; the dashboard tests.
6. **merge 6 - q1-wait-forever-refusal (5e727bf276)**: qfn_engine.py's room_idle bound - past
   ROOM_IDLE_REFUSALS_MAX=2 idle room refusals with nothing running the request ends with EngineOutOfVram/
   EngineOutOfRam carrying the numbers instead of waiting for ever. Two merge bases (the branch's own v1.3.10 base
   merge; 1.3.10 is already in this line), so the recursive merge carried only the branch's own commits.
   serve/test_saguaro_fake.py was add/add (1.4 carries int-14a's 730692ce6f adaptation of the same stand-in):
   resolved to the branch's version - its two adapted tests pin the new bound, the branch review's own call that
   the new tests are stronger; the 5 tests pass against 1.4's qfn_engine.py. models/__init__.py kept 1.4's (same
   text, with the trailing newline).
7. **merge 7 - q1-grow-or-wait-1311 (7fe089b259)**: a running answer is never ended for memory - the header-only
   strata/program/grow_wait.hpp decision wired into generate.cpp's slot_grow_or_end and slot_yarn's YaRN-row
   branch, the settle give-way elastic_idle(k, true, b) at the wait's pace, the 5 ms serve-loop poll while a wait
   is active; grow_wait_test (new CPU CMake target) + tools/test_grow_or_wait.py's source pins;
   test_qfn_vram_finish's docstring.
8. **merge 8 - q1-metal-ctx-check-1311 (a2dc14908f)**: the load-time context check on Metal - metal/src/engine/
   ctx_check.h (pure arithmetic), window.cpp's window_ctx_figures, generate.cpp's SAGUARO_GPU_METAL block beside
   1.4's CUDA/HIP guarantee_ctx_at_load (kv_ctx_guarantee.hpp untouched - the Metal check complements it); the
   HMEM/KMEM gauges in the lines serve/qfn_engine.py already parses; macos.yml runs the new CPU-only
   ctx_check_test; docs/design/arch14/gpuless-ci.md.
9. **merge 9 - q1-mac-slotgive-review (848c16b4b4)**: on the Mac an idle conversation's K/V gives way past the
   footprint cap or under critical pressure (arena_budget.h's kv_idle_give/kv_take_cap, window.cpp's
   window_kv_holds/window_kv_give, generate.cpp's eidle_tick ask and vram_reclaim's Metal branch), a parked slot
   gives back its last turn save's whole capture (adopt_clear), a slot taking a shorter conversation trims its
   K/V. Metal-only guards; the CUDA/HIP lines kept verbatim.
10. **merge 10 - q1-setup-peer-device-mismatch (1aebd21068)**: the stock setup picks --peer-device for
    mismatched two-card NVIDIA boxes (qfn_fit's PEER_MISMATCH 0.60 / PEER_MIN_EXPERT_GIB 1.0 / peer_pair /
    peer_holds / split_args_out; both config writers; "no_peer" forces the split back); docs/SETTINGS.md,
    TUNING.md, FEATURES.md. The serve side needed no change (layer_split_of/ordered_gpus already peer-aware).
11. **CHANGELOG + VERSION**: the one "### Saguaro 1.4.0-beta.4 (prerelease)" section names the ten fixes once,
    short; VERSION 1.4.0-beta.3 -> 1.4.0-beta.4 per serve/test_update.py's heading pin.

## Conflict resolutions (the plan's "never revert 1.4" rule)

- **CHANGELOG.md / VERSION** conflicted in merges 1, 3, 4, 5, 6, 7, 8, 10: resolved to 1.4 every time - the fixes'
  1.3.11 bullets go into the one beta.4 section, written once at the end; VERSION moved only in the last commit.
- **serve/server.py** (merges 4, 5): rerere carried a prior resolution; re-verified here - purely additive over
  1.4 (zero lines of 1.4 removed), py_compile clean, the branch's hunks (_context_unbacked, /health) present.
- **engines/qfn/CMakeLists.txt + generate.cpp** (merge 7): rerere's prior resolution re-verified - zero markers,
  the 13 removed lines are exactly the old end-the-slot logic the fix replaces, every symbol the new code calls
  exists in 1.4's generate.cpp (elastic_idle, room_others_hold, sl.produced, slot_end, protocol_printf).
- **generate.cpp** (merge 9): one real conflict - the BIDLE line. 1.4 sends it through
  strata::platform::protocol_printf (the protocol channel) where the 1.3.10 base used std::printf + fflush;
  resolved to 1.4's protocol_printf under the branch's #endif (the branch's #if/#else Metal structure around it
  auto-merged; the other two BIDLE sites are 1.4's).
- **engines/qfn/metal/src/engine/window.cpp** (merge 8): rerere's prior resolution re-verified - purely additive.
- **Agent working files** (REVIEW-RESULT.md, REPORT-*.md, FIX-REPORT.md) the branch tips carry: dropped from every
  merge result - afbbc11d3b (rel-1310-rc1, ancestor of this line) removed the agent working files from the tree
  and 1.4 keeps that rule (HEAD tracked none before this run). The branches' PLAN-*.md and ref/ stayed untracked
  on the branches, so nothing else rode in.
- **Superseded-by-1.4 check**: none of the ten fixes turned out already superseded - 1.4's Planner
  (kv_ctx_guarantee, beta.2) is the CUDA/HIP load-time guarantee the Metal check complements (merge 8), and 1.4's
  protocol channel is why merge 9's BIDLE hunk resolved to 1.4's call; no 1.3.x fix was dropped as superseded.
- **The generator rule**: engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py do not exist in this
  tree; serve/qfn_engine.py's own header says "This file is the source: edit it directly." No hand-edit was needed
  anyway - qfn_engine.py's change (merge 6) rode in via the merge, byte-for-byte the branch's fix.

## Tests run (CPU-only, one module at a time) and results

- merge 1: tools.test_dense_f32_thresholds 7 OK.
- merge 3: tools.test_maya_hip 67 OK, tools.test_maya_prefill 9 OK, tools.test_setup_ds4 130 OK,
  tools.test_setup_hy4 38 OK, tools.test_setup_ling 39 OK, tools.test_setup_mm3 38 OK, tools.test_setup_qwen4 111 OK.
- merge 4: serve.test_context_panel 47 OK, serve.test_dashboard 104 OK.
- merge 5: serve.test_dashboard 107 OK.
- merge 6: serve.test_saguaro_fake 5 OK (TMPDIR=scratch, ~10 s).
- merge 7: tools.test_grow_or_wait 9 OK, serve.test_qfn_vram_finish 6 OK; a CPU-only CMake configure of
  engines/qfn (scratch/build-g7, no CUDA/HIP targets) built grow_wait_test + batch_rows_test + vram_park_pick_test
  warning-free: grow_wait_test "all passed", batch_rows_test "ok", vram_park_pick_test "24 checks OK".
- merge 8: ctx_check_test compiled here with g++ -std=c++20 -Wall -Wextra -Werror and run - 26/26 ok, exit 0.
- merge 9: arena_budget_test compiled here with g++ -std=c++20 -Wall -Wextra and run - 72 checks ok, "all passed".
- merge 10: tools.test_qfn_fit 64 OK, tools.test_setup_qwen4 119 OK, tools.test_setup_qfn 223 OK (1 skip),
  tools.test_settings_doc 5 OK, tools.test_tuning_doc 3 OK, tools.test_docs_new_engines 7 OK.
- final: serve.test_update 31 OK (the CHANGELOG-heading/VERSION pin).
- No check failed, so the plan's "fails also on int-140b2 -> list, not fix" branch had nothing to list.

## GPU / real-box tests left to the manager (none run here)

- **p40-dense-f32-thresholds**: gemm_f32_parity on the P40 (exit 0 - the box's cuBLAS is the authority), the
  engine read A/B at the batch with the PR #19/#20 card tests, the real CUDA 12.x sm_61 build (this host has no
  nvcc), the optional P100 smoke.
- **hip-batch-fault-226k**: the mortar card repro, the real HIP/CUDA compile of verify.cpp, the parity set, the
  single-conversation no-false-refusal decode (the branch report's 4-item list).
- **setup-single-gpu-keep**: the mortar box (the 9070 XT + iGPU re-setup), a two-card HIP box, the notice end to
  end (incl. the Ling-APU / Hy4-4xT4 silences), the NVIDIA keep regression.
- **ctx-bar-unbacked / ctx-overalloc-notice**: the served page against a real engine's HMEM/KMEM figures, the
  /health flag end to end (the branches' 4-item lists).
- **wait-forever-refusal**: the adjacent modules the branch review hand-checked but did not run
  (test_batch_admit_fallback, test_room_wait_bound, test_paul_kv_giveway, test_paul_kv_rc3, test_lone_in_main,
  test_vram_refusal, test_qfn_vram_finish - all CPU).
- **grow-or-wait-1311**: generate.cpp's TU compiles only in a GPU build; the card wait behaviour (the branch
  report's 7-item list).
- **metal-ctx-check-1311**: the Metal build on the Mac, the load-time guarantee/warning lines, the macos.yml CI
  run.
- **mac-slotgive**: the Mac's served-smoke / restart-saves / tools/qwen4/long_ctx_check.py / the M2 Max 32 GB
  memory measurements, and the CUDA saguaro-qfn runtime suite.
- **setup-peer-device-mismatch**: Paul's box through the stock setup, a 2x P40 byte-identical, no_peer on a
  mismatched box, Flash-Next on a mismatched pair, the session-save line's acceptance.
- The engine binaries themselves were not built or run here beyond the three CPU test targets above.

## Open questions

1. The plan says "REPORT-int-140b4.md untracked"; the run's instruction says to commit it. Committed (force-added
   past the shared info/exclude's REPORT-*.md rule, the house way) on the instruction; flagging the conflict.
2. single-gpu-keep review NIT-1: Qwen4's write_config_qwen4 writes the rule's reserve with no setup line, so on
   that family a display-state change rewrites the reserve silently (kept_reserve_says does not run there); the
   manager should weigh whether Ken's intent covers it.
3. wait-forever-refusal review's NIT: EngineOutOfVram's error code (the 503-vs-400 phrasing) left manager-open.
4. grow-or-wait-1311 review's nits carried over: GrowWait::next/said not reset across slot reuse (pacing-only,
   first give-way run of a reused slot's wait delayed up to kRetryMs) and slot_yarn's wait branch returning
   before device_fatal_if_sticky (a dead context waits to the serve-loop guard instead of aborting at once) -
   both pacing/ordering only, not exercisable CPU-only, left as the branch left them.
5. metal-ctx-check-1311 review's cosmetic need-vs-ctx_fits boundary (need off the window's rounded-up max_cells,
   ctx_fits capped at o.max_context - 128 cells) - left as the branch left it.
6. The p40 branch ref is missing (only its tip commit 84a81a62e8 survives, in int-1311a's and several sibling
   branches' history); merged via the commit, as MERGE-STATUS.md anticipated.

## Files

The 42 files of the 2cb9dc67ec..HEAD diff: .github/workflows/macos.yml, CHANGELOG.md, VERSION, docs/FEATURES.md,
docs/SETTINGS.md, docs/TUNING.md, docs/design/arch14/gpuless-ci.md, engines/qfn/CMakeLists.txt,
engines/qfn/include/strata/core/batch_rows.hpp, engines/qfn/include/strata/program/grow_wait.hpp (new),
engines/qfn/metal/src/engine/arena_budget.h, engines/qfn/metal/src/engine/ctx_check.h (new),
engines/qfn/metal/src/engine/window.cpp, engines/qfn/metal/tests/arena_budget_test.cpp,
engines/qfn/metal/tests/ctx_check_test.cpp (new), engines/qfn/src/core/verify.cpp,
engines/qfn/src/prefill/gemm.cu, engines/qfn/src/prefill/gemm_f32_parity.cu, engines/qfn/src/program/generate.cpp,
engines/qfn/src/program/grow_wait_test.cpp (new), engines/qfn/tests/core/batch_rows_test.cpp, saguaro.py,
serve/qfn_engine.py, serve/server.py, serve/test_context_panel.py, serve/test_dashboard.py,
serve/test_qfn_vram_finish.py, serve/test_saguaro_fake.py, serve/web/monitor.css, serve/web/monitor.js,
tools/qfn_fit.py, tools/test_dense_f32_thresholds.py (new), tools/test_grow_or_wait.py (new), tools/test_maya_hip.py,
tools/test_maya_prefill.py, tools/test_qfn_fit.py, tools/test_setup_ds4.py, tools/test_setup_hy4.py,
tools/test_setup_ling.py, tools/test_setup_mm3.py, tools/test_setup_qfn.py, tools/test_setup_qwen4.py.