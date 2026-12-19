# REPORT-takeover-dead-code

Branch saguaro/q1-takeover-dead-code, commits 8554ec56a (item 1), 8d9d60955 (item 2),
56aa5e3d7 (item 3), on e3f342fdb (p3-delete-solo-session, review passed).  CPU only, no card run.

PLAN-takeover-dead-code's three items, in three commits: the SAGUARO_SLOT_TAKEOVER machinery p3
left inert is deleted, the driver's dead BADM/PP/RDONE control-line handling is gone together
with every fake that still emitted those lines, and SAGUARO_SLOT_ADMIT is out of the split's env.
Behaviour identical for every live path: nothing deleted was reachable, and what stays reads the
same lines the compiled engine writes.

## Item 1 - the SAGUARO_SLOT_TAKEOVER machinery (8554ec56a, 10 files, +18/-542)

p3-delete-solo-session deleted the old way's admission - the takeover's only producer - so the
machinery has been inert since (REVIEW-RESULT.md F2).  Deleted (the commit message carries the
full list):

- engines/qfn/src/program/generate.cpp (+6/-398): TakeoverJob, its queue + worker
  (takeover_queue / takeover_busy / takeover_wake / takeover_budget / takeover_queue_cap),
  slot_takeover_on, give_parallel and its slot_admit_fit call (give_body loses its dead `deferred`
  parameter), SlotPregrow / slot_pregrow / slot_pregrow_start, takeover_save / takeover_restore /
  takeover_land (its two BADM printfs) / takeover_tick / TakeoverGuard, the two serve-loop beats,
  the takeover_wake disjunct in the elastic-idle wait, the takeover_pending branch, the loop-end
  takeover_tick.
- Deleted: engines/qfn/include/strata/program/slot_takeover.hpp (52 lines, the header-only policy)
  and engines/qfn/tests/program/slot_takeover_test.cpp (66 lines) + its CMake target.
- serve/env_switches.py regenerated (the 3 SAGUARO_SLOT_TAKEOVER* gone), docs/SETTINGS.md's row
  removed, config/env_reads_allow.txt's 3 generate.cpp reads removed,
  tools/test_repeatable_switches.py's 3 stale REVIEW entries removed.
- serve/test_batch_admit_fallback.py's EngineSpeaksIt re-pinned to the removal (no TakeoverJob /
  takeover_land / SAGUARO_SLOT_TAKEOVER / standalone BADM printf).

Verified: CUDA sm_75 saguaro-qfn build rc 0 (scratch/build-t4/qfn/saguaro-qfn,
scratch/build-t4/QFN-BUILD.json: archs [75], nvcc cuda-13.1, 12.3 min).  No C++ changes after it
(items 2 and 3 are Python only).

## Item 2 - the driver's dead branches and the fakes that spoke them (8d9d60955, 22 files, +495/-631)

serve/qfn_engine.py (+15/-105): _control loses the PP, RDONE and BADM branches, the _pp_new /
_rdone parsers and the consumer block that could no longer be reached; the finally drain takes BQ,
the marker _control's normal return sends; comments that named the deleted branches updated.

Reachability, settled at the source before deleting:

- The engine's two BADM printfs (generate.cpp:19683, 20357) are gated on sl.lane_ctl, and every
  fl_take call site passes false (generate.cpp:24904, 26345) - no request ever answers on the
  control lines any more.  The v3 shapes: BPLACE + BQ 1 queue an admission, BRP reports its read on
  the slot's lines, BRA 1 answers it, a memory refusal is BRA <slot> 0 solo|ram.
- The PP / RDONE / YIELDED emissions that remain in generate.cpp sit on the GEN 1 legacy
  main-context path, and the driver never sends GEN: generate() is a plain passthrough to
  generate_batched (qfn_engine.py:3231-3243), and only BGEN / BGENI go out (qfn_engine.py:2702).
- The engine's give-way is internal since p3 (adm_find_short pulls a shorter queued admission out at
  a chunk boundary; the batch path's give_way lambda always returns false) - nothing answers
  YIELDED and the driver resends nothing.

The 19 test fakes that still emitted the dead lines now speak the batch protocol (BPLACE + BQ, the
read reported on the slot's lines, the answer on BRA 1 + BT + BDONE, a refusal on BRA <slot> 0 after
its BQ - BRA is a slot line, so the BQ that queues the request must precede it or the driver waits
for a line that never comes): test_slot_solo, test_qfn_slot_alloc, test_qfn_batch_stats,
test_qfn_turn_reuse, test_paul_kv_rc3, test_paul_kv_180k_2, test_paul_kv_giveway,
test_qfn_finish_slot, test_qfn_perreq_stats, test_read_heartbeat, test_lone_in_main,
test_batch_admit_fallback, test_room_wait_bound, test_qwen4_yield, test_qfn_read_beats,
test_line_pause, test_priority, test_saguaro_fake (+ test_qfn_control_cancel, below).  The
semantics that changed with the protocol, restated where a test pinned them:

- A refusal ends with zero tokens and no finish (v2's refusal still emitted one token's worth of
  control lines): a fake that retries must answer the whole conversation (test_paul_kv_giveway).
- The give-way is engine-internal: PAUSED/RESUMED within the admission, no YIELDED, no resend
  (test_qwen4_yield, test_saguaro_fake).
- A heartbeat on the slot's stream is an RHB carrying ` slot=` (the pump routes it by field 1,
  qfn_engine.py:1511-1547), and the resume figure rides BRA 1's reused= - _apply_bdone never
  touches `reused` (test_priority's BATCH_RESUME_ENGINE, test_qfn_read_beats).
- test_room_wait_bound's fake holds a slot DELAY after its terminal line: the driver's consumer
  reads it before the next placement, as the real engine's read does - an instantaneous release put
  two conversations' lines on one slot queue (the request then waited for a line that was gone).
- test_qfn_control_cancel moves to _admission_wait: #879's cancel is the BSTOP that function sends
  (qfn_engine.py:3128-3130); the PP stream it drove is gone.
- models/fake/saguaro_fake.py + models/fake/__init__.py: the saguaro-fake stand-in spoke the whole
  dead protocol (PP/RDONE/T/DONE/BADM/BYIELD, no BQ at all - the suite's give-way test hung, it was
  never slow).  It now speaks the batch lines, refuses with BRA <slot> 0, and gives way the way the
  engine does (a shorter queued admission pulled out at a chunk boundary by the same rule,
  n*2 <= remaining, PAUSED/RESUMED in its log); its GEN branch is gone (the driver sends none), and
  test_saguaro_fake's give-way test pins the pause position, the same-position resume, and the
  single BGEN note.

Verified: the serve suite, 134/134 modules one at a time (2418 tests, 24 skipped;
scratch/suite-results.txt).

## Item 3 - SAGUARO_SLOT_ADMIT out of the split's env (56aa5e3d7, 2 files, +15/-6)

The switch is gone with the main context's admission (p3): the engine reads it nowhere in a
decision - every admission reads into its slot (adm_decide, generate.cpp:22144-22163) - and reports
a 0 as gone at load (generate.cpp:16708-16710); its INFO word is hardcoded slot_admit=1
(generate.cpp:16821).  The driver parses the INFO word and never gates on it (qfn_engine.py:1310).
Setup writing the key therefore changes nothing a running system does.

- families/qfn.py: SPLIT_ENV drops SAGUARO_SLOT_ADMIT (the _CHUNK / _MULTI keys the engine still
  reads stay); the block comment names the removal.
- tools/test_setup_qfn.py: the written-configs pin becomes an assertNotIn for every layout;
  LiveT4Parity keeps the key in LIVE_ENV (the live box's config predates this - the ref-copy test
  compares against ./ref/live-ud-q4.json) and lists it as an intended difference the two
  fresh-write parity tests exclude.
- Left: config/env_reads_allow.txt's entry (the engine still reads the switch, to say it is gone),
  serve/env_switches.py's, the docs' rows (they describe the engine's switch, whose behaviour is
  unchanged), tools/test_repeatable_switches.py's NEUTRAL entry (the engine still reads it).

Verified: tools/test_setup_qfn 223 OK (skipped=1: ref/ is not in the checkout), tools/test_setup_qwen4
+ tools/test_repeatable_switches 124 OK.

## Tests and builds (CPU, CUDA_VISIBLE_DEVICES=, one suite at a time)

- Serve suite: 134/134 modules, 2418 tests, 24 skipped (scratch/suite-results.txt, per-module logs
  scratch/suite-*.log).
- Tools modules: test_gen_region_map + test_check_env_ban + test_cfg7_completeness 52 OK;
  tools/gen_region_map.py --check exit 0 (every anchor still resolves in the post-deletion
  generate.cpp); test_setup_qfn 223 OK; test_setup_qwen4 + test_repeatable_switches 124 OK.
- CUDA sm_75 saguaro-qfn build: rc 0 (item 1's C++; no C++ changes after it).
- CPU ctest, both suites green-bar: top-level (the CI cpu-ctest recipe - configure Release +
  MAYA_BUILD_TESTS=ON + MAYA_GGML_DIR at the pinned llama.cpp, build all, the 11 EXCLUDE_FROM_ALL
  targets by name - and ctest with the GPU hidden): 116/116 passed, 0 failed
  (scratch/ctest-logs/top.log; the registered count is the host's - conditional registrations, as
  p3's 109/109 on its runner).  engines/qfn standalone CPU (SAGUARO_BUILD_TESTS=ON +
  SAGUARO_BUILD_CONVERSATION_TESTS=ON as the top-level sets for its sub-build, ggml from the pinned
  local checkout): 172/174, the two failures exactly the p3 baseline's - pool_tasks_test (Timeout)
  and pool_cores_test (Failed), ruled pre-existing by REVIEW-RESULT.md: they depend only on
  strata_kernels_cpu, built from src/kernels/cpu/*.cpp, which this branch does not touch (git diff
  over engines/qfn/src/kernels is empty); plus 4 host-conditional skips (expert_multi_test,
  native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2).  slot_takeover_test is gone from the
  registered set with item 1 (scratch/ctest-logs/qfn.log).
- HIP syntax check: not run - this host has no ROCm install and no clang-20 copy, and the check
  covers src/ (tools/hip_syntax_check.py's own note, as the p3 report's), which none of the three
  items touches; item 1's C++ lives in engines/qfn, which the check does not cover and the CUDA
  sm_75 build does.  If the manager wants the gfx1201 run for the record: an AMD host with
  /opt/rocm, `tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1201 --ggml third_party/llama.cpp`.

## Decisions and notes

- The two StrataEngine classes are different engines: serve/server.py:1963 is the LINE driver
  (DS4/IK2/HY4/MM3, its _routes still parse PP / DONE - alive, untouched), serve/qfn_engine.py:1053
  is the QFN batch driver (item 2's target).  The PP tests in test_read_rate.py, test_server.py,
  test_parity_output.py and test_read_rate_beats.py drive the line driver and needed no change.
- Orphaned parser tests (the _pp_new / _rdone unit tests) deleted with their parsers; the old-engine
  stats test in test_qfn_batch_stats.py re-expressed on the batch lines.
- YIELDED handling in the driver and the btrace PP filter left as they are (the plan's item 2 names
  the BADM branch and the control-line PP/RDONE reads; the YIELDED branch is unreachable the same
  way the resend was, and removing it is a separate unit).
- progress_new / progress_read_ms / read_done kept (they are always None now; the plan does not
  name them).
- The dead PP constants in qfn_engine.py (293-298) deferred - unreferenced, harmless, and the plan
  names branches and reads, not constants.
- wire/schema.toml + serve/wire/wire_gen.py left untouched although their line references now dangle
  (rdone's "qfn_engine.py _rdone", PP/BADM's parser line numbers, and the whole generate.cpp line
  column drifted with item 1's -398): the file is GENERATED (tools/wire/gen.py), its doc strings feed
  the handshake's SCHEMA_HASH (sha256 of the schema's bytes, gen.py:94, generated into
  runtime/wire/wire_gen.hpp as well), the wire protocol is not live ("Nothing switches to the wire
  yet" - the file's own header), and a doc-string fix that moves a handshake check value is a
  protocol-surface change the plan does not ask for.  Noted for whoever lands EngineClient.
- tools/maya_bench.py's BADM parsing and tools/release_gate.py's BADM log pattern left as they are:
  maya_bench benchmarks the maya engines (test_bench.py's mocks speak the old shape on purpose), and
  the release gate's pattern is a log scrub that matches nothing on a QFN engine - both pre-existing,
  both outside the plan's three items.
- The repo-wide SAGUARO_SLOT_TAKEOVER mentions left on purpose: CHANGELOG.md, REVIEW-RESULT.md,
  ref/REPORT-p3-delete-solo-session.md, REPORT-p3-delete-solo-session.md, this plan, and
  serve/test_batch_admit_fallback.py's historical pins - records of what was deleted, not live
  references.

## Card checks owed

None beyond the plan's list, which is CPU and build only: the CUDA sm_75 build passed on this host,
the serve suite and the named tools modules are green, and the CPU ctest runs are recorded above.
The HIP syntax check cannot run on this host (no ROCm); it covers src/, which no item touches - if
the manager wants it for the record, run it on an AMD host as named above.