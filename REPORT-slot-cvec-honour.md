# REPORT-slot-cvec-honour

The plan carries ref/takeover-review.md's F1: with the solo/main-context path retired, every request is a slot's, and
the engine's adm_parse had no cvec key - a request asking for the exact answer (`experimental_speed_projection: false`
-> the driver's `cvec=0`) silently got the projected one, and the start-up note said so out loud ("the control vector
stays on for the slots' requests (a request's cvec=0 is read on a GEN 1 measurement line only)").  Silently ignoring a
request option is not allowed.  Now a request's cvec=0 is honoured: on a vector-loaded engine the request runs the
engine alone with the vector off, every other request is refused honestly while it runs (the driver's existing #1994
wait), the slot's cache records the state its read actually ran with, and the note is gone.  One commit: dd0a1d38c
(engines/qfn/src/program/generate.cpp +109/-37, serve/test_lone_in_main.py +37/-5, serve/test_slot_cvec.py +86 new).
The server needed no change - it has always carried the key.  Checks: serve suite 135 modules (2 load flakes, green
standalone), qfn ctest 174 registered / 2 failed = the base pair / 4 skips, CUDA sm_75 build rc 0 with zero new
warnings, the plan's HIP syntax check 91/91 clean for gfx1201.  Card checks owed are listed at the end.

## The design - exclusivity, because the vector is one device flag

`Cvec.on` is one device int, not per slot (engines/qfn/include/strata/kernels/cvec.hpp:28-29: "device int: 0 = this
request runs the stock model"), and every forward reads it at kernel-execution time (`cvec_enabled()`, cvec.hpp:53;
the readers: src/kernels/cuda/cvec.cu).  Both the prefill and the decode windows read the flag mid-forward, so two
requests with different flags can never share a forward: a cvec=0 request runs the engine alone while the vector is
loaded.  Per-slot flags would mean changing the kernel read side - outside this plan, whose checks build generate.cpp
only.  So the fix is a reservation plus honest refusals: the option is honoured (the exact answer) or refused with a
message the driver already handles - never silently ignored.

## The changes, point by point (generate.cpp)

1. **The parse.** `AdmReq` gains `bool cvec = true` (:21976) and adm_parse the key (:22015):
   `r.cvec = !strata::kernels::cvec().loaded() || std::atoi(val) != 0` - normalized at the parse: an engine without a
   loaded vector reads every request as on, so the reservation never arms and the no-vector engine stays byte-identical
   to the live-set today.  A non-numeric value reads as atoi's 0 - off on a loaded vector, the same reading as the main
   path's `req_cvec != 0`; the driver sends only 0/1 (`int(on)` for the bool, serve/qfn_engine.py:2103).
2. **The reservation.** `int cvec_off_b = -1` (:17439) and `cvec_release` (:17440-17444, a no-op unless the ending
   belongs to the reserved slot; `cvec_set_enabled` synchronizes the devices, cvec.hpp:50-52).  adm_decide (:22193-
   22197): a cvec=0 request on a loaded engine arms the reservation only while the engine is quiet - `cvec_quiet`
   (:21881-21889: no slot decoding, reading, queued or paused, no admission run, no held read, no prompt read or
   window/group/adaptive thread in flight) - and a cvec=1 request arriving beside a reserved one, or a cvec=0 request
   arriving beside anything, is refused BQ 0 like any unplaceable BGEN.
3. **The refusals while reserved** (the line loop): BGEN/BGENI -> "ERR BGEN: the engine is running a request without
   its control vector; a slot frees when it ends" (:26367-26368) - the driver's #1994 path: a wait for a slot, never a
   400 for the conversation (qfn_engine.py:2745-2766).  GEN/GENI -> "ERR GEN: the engine is running a request without
   its control vector" (:26373-26379): a GEN 1 measurement line switches the vector itself (the main path's want_cvec),
   so it must not run beside a reserved request; the driver sends no GEN (the takeover report established this) and the
   tools that do (tools/qfn/kl.py, the --bench prompt reads) read this ERR.  BSTOP/QUIT/cancel lines pass: the guards
   match the GEN/GENI and BGEN/BGENI prefixes only.
4. **The flag.** Turned off at the reserved request's read (:23721-23722, just before the reader thread - "every
   forward reads goes off here") and put back by `cvec_release` at every ending: slot_end (:19683 - the BDONE and the
   refusals alike), the read's early-cancel (:23361), cancel-during-read after the drain+sync (:23817), the read's
   failure path after its conditional drain and before the BRE (:23847), and in take() a cancelled admission and a
   refused one - whose flag never went off (:25215, :25223).
5. **The exclusions.** The fast lane (fl_take, :23972) and the queued multi-read pieces (:25232, :25265 - both
   `queued =` assignments gained `cvec_off_b < 0`) never take vector-off requests: they run beside windows, and a
   reserved engine has none.
6. **The honest sl.cvec.** The slot records the state its read ran with - the request's own, not the global's:
   keep_stopped_read (:22586), adm_seat (:22967), fl_take (:24081).  The resume/cache gates key on it: adm_prepare's
   gates and history note (:23104, :23153, :23224), adm_held's lookups (:22735, :22742, :22745-22746),
   adm_deepest_slot's new `cvec` parameter (:22695; callers :22742, :23098, :24004), adm_saved's new `cvec` parameter
   (:22791; caller :23109) and fl_take's same_conv (:23992).  A steered conversation is no source for an exact request,
   nor the reverse - the plan's "apply it per slot (sl.cvec)" is where the flag meets the cache.
7. **The note is gone** - the base's start-up stderr line quoted above, deleted with the behaviour it described.

## The server side - no change needed, now pinned

The request's `experimental_speed_projection` already rides the BGEN/BGENI head as `cvec=0|1`: `sampling_keys`
(qfn_engine.py:2095) -> `projection_key` (:2099-2103, "cvec=0|1: the experimental-speed-projection control vector for
this request, when the engine was loaded").  What was missing was the engine's key - it is now carried and parsed.  The
pin is end to end in serve/test_lone_in_main.py: the fake engine's BGEN note records the request's k=v keys
(:71-74 - invisible to the existing pins, which send no keys, and `sent()` normalizes the whitespace) and
`test_the_projection_key_rides_the_bgen` pins False -> `cvec=0`, True -> `cvec=1`, absent -> no key.  serve/
qfn_engine.py is the source in this tree (its docstring: edit it directly; engines/qfn/serve/ does not exist) - and is
untouched regardless.

## The tests

- **serve/test_slot_cvec.py** (new, 2 tests): the parse pin - tools/engine_lines.py extracts adm_parse's cvec branch
  from generate.cpp, host-compiles it (-Werror) and runs it: loaded+"0" -> off, loaded+"1"/"3" -> on, loaded+"x" ->
  off (atoi's 0, as the main path reads it), not-loaded -> on for any value.  The source pin: the start-up note is
  gone, and the toggle, the reservation and cvec_release are in.
- **serve/test_lone_in_main.py** (+37/-5): the projection-key pin above; the fake's key logging; and the refusal
  fixture updated to the new branch - its block extraction now carries `cvec_off_b` (declared in the fixture, set per
  line), pinning the vector-off ERR BGEN message beside the existing two refusals and the pass-through lines.

## Checks (CPU, CUDA_VISIBLE_DEVICES=, one suite at a time; the plan's two build checks)

- **Serve suite**: 135 modules one at a time (scratch/run_suite.sh; per-module logs scratch/suite-*.log; verdicts
  scratch/suite-results.txt): 2417 tests, 24 skipped; 133 OK on the first pass.  The 2 errors - test_load_crash's
  RealCrash.test_a_direct_start_stands_with_the_crash_page and test_starting's RealStart.test_a_failed_load_stands_
  with_the_error_and_offers_the_last_config - are the documented post-SIGINT p.wait(15) shutdown-timeout pair under
  full-suite load (REPORT-int-p3b.md's load-flake class, listed not fixed); both pass standalone on re-run
  (scratch/suite-test_load_crash-rerun.log, scratch/suite-test_starting-rerun.log).  The diff's serve-side changes are
  test files only.  The base's figures (134 modules / 2418 tests / 24 skipped, REPORT-takeover-dead-code.md) were not
  re-run at base in this worktree (int-14i's method); the +1 module is test_slot_cvec, and a registered-count drift of
  one is the host's conditional registrations.
- **qfn ctest**: engines/qfn standalone CPU - Release + SAGUARO_BUILD_TESTS=ON + SAGUARO_BUILD_CONVERSATION_TESTS=ON +
  SAGUARO_GGML_DIR=third_party/llama.cpp (the pinned 3cf03257, fetched by the CUDA build's own getter): 174 registered,
  99% passed - 168 passed, 2 failed = pool_tasks_test (Timeout) + pool_cores_test (Failed), the base pair one for one
  (pre-existing per REVIEW-RESULT.md: they depend only on strata_kernels_cpu, built from src/kernels/cpu/*.cpp, which
  this diff does not touch - git diff over engines/qfn/src/kernels is empty), plus the 4 host-conditional skips
  (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2).  Logs: scratch/qfn-configure.log,
  scratch/qfn-build.log, scratch/qfn-ctest.log.
- **CUDA sm_75 build** (the plan's -DCMAKE_CUDA_COMPILER): `tools/build.py scratch/build-t4 --nvcc
  /usr/local/cuda-13.1/bin/nvcc` -> rc 0, 222 files, 10:41; the artifact scratch/build-t4/qfn/saguaro-qfn linked and
  never run (build-only).  generate.cpp compiled with exactly one warning - the pre-existing -Waddress at :20035 (the
  `why == "no VRAM for its YaRN RoPE rows"` comparison; the base's identical text, outside every hunk); every other
  warning in the log is in .cu kernel files this diff does not touch.  Logs: build-engine.log (gitignored),
  scratch/build-t4.log.
- **HIP syntax check** (the plan's exact command, the toolchains at the prompt's pinned paths): `python3
  tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-
  3cf03257 --arch gfx1201 -j 16` -> **91/91 clean for gfx1201** (scratch/hip-check.log).  Coverage note (the unit-14/
  17 disclosure): the tool's default glob covers the top-level src/*.cu; engines/qfn's sources sit outside it, so
  generate.cpp's device side is covered by the CUDA build above, not by this run.

## Decisions and notes

1. **Exclusivity over per-slot flags** - forced by the kernel's read side (decision above).  The request option is
   honoured or honestly refused, never silently ignored - the review's rule.
2. **The reservation arms only on a quiet engine** (cvec_quiet): a cvec=1 request already running is never corrupted -
   an arriving cvec=0 request waits (refused BQ 0, the driver's #1994 wait) until the engine goes quiet, then arms.
3. **GEN/GENI refused while reserved**: a GEN 1 switches the flag itself; the driver sends no GEN; the tools that do
   read the ERR.  The wording is for the manager (open question 1).
4. **The refusal -> GpuBusy consequence, disclosed**: with `--batch > 1` a request arriving beside a reserved one can
   spend its 6 #1994 refusals and end GpuBusy (retry_after=5, qfn_engine.py:2392, :2755-2757) - the existing terminal
   state for a request that cannot get a slot, the client retries.  With `--batch 1` the arrival never spends a
   refusal: the driver's room wait at the loop head (qfn_engine.py:2649-2668) sees no free slot - slot_busy rides the
   engine's BPLACE (:2211-2213) - and waits for the reservation to end.
5. **The parse-time normalization** keeps the no-vector engine byte-identical (the reservation never arms; the flag is
   never touched).
6. **atoi's garbage semantics** ("x" -> off on a loaded vector) match the main path's `req_cvec != 0`; the driver sends
   only 0/1; pinned in the parse fixture.
7. **The fake's key logging** is invisible to the existing pins (they send no keys; `sent()` normalizes).
8. **The generated-file rule does not engage**: the diff is generate.cpp plus two hand-written serve test modules; no
   generated file is edited, serve/qfn_engine.py untouched.

## Open questions for the manager

1. The two refusal messages' wording ("ERR BGEN: the engine is running a request without its control vector; a slot
   frees when it ends"; "ERR GEN: the engine is running a request without its control vector") - they fit the existing
   protocols (the driver waits on ERR BGEN; the tools read ERR), the wording is adjustable.
2. The GEN/GENI refusal while reserved versus a queued wait - the refusal is the disclosed choice (the engine's line
   loop answers, it never blocks); if the manager wants the measurement tools to wait instead, that is a tools-side
   change.
3. The --batch>1 mixed-load GpuBusy window (decision 4) - if it matters in practice, the driver's room wait could learn
   "reserved" from a line the engine would have to add; a protocol addition, listed not done.

## Card checks owed (GPU - listed, none run here)

1. End to end with a real vector loaded: a request with `experimental_speed_projection: false` gets the exact
   (non-projected) answer - its logits/finish differ from the projected run's; a cvec=1 request still gets the
   projected one, and batching of cvec=1 requests is unchanged.
2. Exclusivity on a card: while a cvec=0 request reads and decodes, a concurrent BGEN is refused ERR BGEN and the
   driver's #1994 wait recovers it after the reservation ends (with --batch 1: no refusal spent; with --batch > 1: the
   GpuBusy window of decision 4); a GEN 1 measurement line (tools/qfn/kl.py) gets ERR GEN while reserved.
3. The flag's return: after the reserved request ends - BDONE, a BSTOP cancel, a read failure - the next request runs
   with the vector back on, including across a park/resume cycle.
4. The cache keying on a card: an exact conversation is not resumed from a projected prompt cache, nor a projected one
   from an exact session (the sl.cvec gates), with a real cache and session dirs.
5. The paused/queued interplay: a cvec=0 request arriving while another slot is paused or a read is held does not arm
   (cvec_quiet false) - it waits, then arms when the engine goes quiet.

Rules checked: CPU-only for every run (no GPU binary, no engine, no nvidia-smi, no card time; the CUDA build
build-only, its artifact never run); stayed in the worktree (the absolute paths typed are the sanctioned venv's python,
the plan's own nvcc flag and the prompt's own HIP toolchain paths; every artifact under scratch/ or this report);
relative paths otherwise; no cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no push, no questions
asked; named paths for git add (dd0a1d38c: the three files; this report force-added past the shared exclude that names
REPORT-*.md - the house pattern), never git add -A; plain messages, no Co-Authored-By / Claude-Session / Assisted-by
lines; the plan's named suites run one at a time; serve/qfn_engine.py untouched.