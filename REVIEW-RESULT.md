VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - slot-cvec-honour

Reviewed `git diff d3b29a37757aabd352f3055632df4944c77fadc3..HEAD` (dd0a1d38c the code: engines/qfn/src/program/generate.cpp
+109/-37, serve/test_lone_in_main.py +37/-5, serve/test_slot_cvec.py +86 new; 88a4a97fa the report) against
PLAN-slot-cvec-honour.md and REPORT-slot-cvec-honour.md, and against the binding ground the plan names: ref/takeover-review.md
F1 (a request's cvec=0 silently ignored in batch slots). Read-only review; this file is the only write.

I ran, CPU only (CUDA_VISIBLE_DEVICES empty, one at a time, logs under scratch/): serve.test_slot_cvec 2/2 OK
(scratch/ not needed - direct run); serve.test_lone_in_main 14/14 OK; the two documented suite load flakes standalone
(test_load_crash 18/18 OK, test_starting 24/24 OK); qfn ctest twice on the CPU build (run 1: the base pair + a
turn_save_test flake that passes standalone in 4 re-runs and in run 2; run 2: exactly the base pair - 174 registered,
168 passed, 4 skips; logs scratch/review-qfn-ctest.log, scratch/review-qfn-ctest2.log); the plan's CUDA sm_75 build
(tools/build.py scratch/build-t4 --nvcc /usr/local/cuda-13.1/bin/nvcc, generate.cpp touched first so it recompiled:
rc 0, the one generate.cpp warning the pre-existing -Waddress at :20035 outside every hunk, the rest in .cu files the
diff does not touch; scratch/review-build-t4.log, build-engine.log); and the plan's HIP syntax check with its exact
command (rc 0, 91/91 clean for gfx1201; scratch/review-hip-check.log). The serve suite's 135-module run I verified
from the coder's results (scratch/suite-results.txt: 135 modules, 2417 tests, the 2 fails are the documented
post-SIGINT shutdown-timeout pair, both green standalone in my re-run) rather than re-running all 135.

## Findings by severity

### No major finding. The fix is correct on every path I could check on CPU.

- **Feature OFF is byte-identical.** The parse normalizes at the key (engines/qfn/src/program/generate.cpp:22015: no
  loaded vector -> every request reads as on, as the main path's want_cvec does at :27148), the reservation branch
  requires `cvec().loaded()` (:22193), the fast-lane exclusion requires it too (:23972), and `cvec_off_b` is only ever
  set inside that branch - so without a vector it stays -1 forever, `cvec_release` is a no-op (:17440-17444: returns
  unless `b == cvec_off_b`), and the `cvec_off_b < 0` terms added to the queued flags (:25232, :25265) are always
  true. `sl.cvec = r.cvec` (:22586, :22967, :24081) equals the old `cvec_cached` without a vector: cvec_cached is
  init-true (:13778) and cannot go false without a vector (its main-path writers take want_cvec, normalized at
  :27148; the save-side writers :26769/:27758/:27907 carry copies of slot states that were all true). The deleted
  start-up note only printed under a loaded vector, so its removal changes nothing feature-off.
- **The exclusivity holds.** The reservation arms only on a quiet engine (cvec_quiet :21881-21889: no slot decoding,
  reading, queued or paused, no admission run, held read, prompt read, or window in flight) and while armed every
  other request is refused, never run: BGEN/BGENI at adm_decide (BQ 0, :22193-22200) and on the control lines
  (:26365-26370), GEN/GENI (:26375-26379), the fast lane (:23972), the queued multi-read pieces (:25232, :25265).
  I checked the paths that could run a forward beside it and none does: the adaptive tier is expert-cache memcpy
  (adapt_tick :16305, xcache_verify :18320), the kv-verify tick only fingerprints K/V arrays (:25766-25791), park and
  turn saves are copies (persist_slot :21322-21394), and a lane read or any decoding slot sets `active`, which
  cvec_quiet excludes. The flag goes off at the reserved read (:23722, before the reader thread, after a device
  sync - cvec.cu:148-153) and back on at every ending: slot_end (:19683, whose callers are all pump/line-loop code -
  :19744, :20039, :20066, :20324, :20334, :20385, :20494, :20511, :20801), the read's early-cancel (:23361),
  cancel-during-read after drain+sync (:23817), the read failure before the BRE (:23847), and take()'s cancelled and
  refused admissions (:25215, :25223). The only endings that skip the release are the fatal ones, and every fatal
  return ends the engine (adm_run's callers `return 1` at :26228, :26418).
- **Locks and threads.** cvec_set_enabled takes no lock (src/kernels/cuda/cvec.cu:143-156: device sync + memcpy
  only), so the take() releases that run under in_mu (the lock_guard at :25258-25268 scopes the take(l) calls at
  :25267 and :25215/:25223 inside adm_run) hold no lock they do not already hold - no nested acquire. Every
  `cvec_off_b` read and write is on the line-loop thread (adm_decide, take, adm_read, slot_end - all reached from
  the one control loop); the reader thread only reads the device-side flag through cvec_enabled()/the kernels. The
  reader-thread notify idiom ({lock_guard on in_mu; empty} then notify) is untouched.
- **The refusals fit the driver.** "ERR BGEN: ..." rides the existing #1994 path (serve/qfn_engine.py:2746-2766:
  wait for a slot, resend, GpuBusy after BGEN_REFUSALS_MAX) - the report's decision 4 discloses the --batch>1
  GpuBusy window, and the --batch 1 room wait (qfn_engine.py:2649-2668, slot_busy via BPLACE) is as described.
  GEN is never sent by the driver (pinned: serve/test_lone_in_main.py:363 assertNotIn '"GEN 1"'), the tools that
  send it read the ERR.
- **The cache is keyed on the request's own state.** sl.cvec records what the read ran with (:22586, :22967,
  :24081), the saves carry it (persist_slot's ParkFrom uses sl.cvec, :21344, :21388-21390), and every lookup
  compares against the request's r.cvec, not the global (:22703, :22735, :22742-22746, :23104, :23153, :23224,
  :23992) - a steered conversation is no source for an exact request, nor the reverse. The main path's own
  want_cvec/cvec_cached comparisons (:27242-27968) are untouched.
- **The generated-file rule does not engage.** serve/qfn_engine.py is not in the diff and is this tree's source per
  its own docstring (serve/qfn_engine.py:4 "This file is the source: edit it directly"); engines/qfn/serve/ and
  tools/saguaro/extract_qfn_engine.py do not exist (ls checked). The server key the fix rides has always been
  there: projection_key at serve/qfn_engine.py:2099-2103, verified in the source and now pinned end to end
  (serve/test_lone_in_main.py:331-349).
- **No test weakened.** The refusal fixture gains a row and an expected ERR, keeping every prior expectation
  (serve/test_lone_in_main.py:375-401); the fake's key logging emits the identical note for keyless requests
  (:71-74, `sent()` normalizes whitespace); the parse test host-compiles and runs the actual adm_parse line
  extracted from the source (serve/test_slot_cvec.py:34-38), and the source pin asserts the note is gone and the
  toggle/reservation/release are in (:76-84). No refused-turned-failing test, no loosened assertion.
- **No paths outside the repo, no secrets** in the diff; plain commit messages, no attribution lines (git log
  checked on both commits).

### Nits

1. **The vector-off ERR BGEN wording covers every refusal while reserved** (generate.cpp:26366-26368): a BGEN
   refused because its own slot is busy for an unrelated reason, while a reservation runs, gets the
   "running a request without its control vector" line instead of the "no such free slot" one. The driver treats
   every "ERR BGEN:" identically (wait + resend, qfn_engine.py:2746-2766), so there is no behaviour difference -
   wording only, and the report's open question 1 already puts the wording to the manager.
2. **The GEN/GENI refusal branch has no test pin** (generate.cpp:26375-26379): the host-compiled fixture anchors on
   the BGEN block only (serve/test_lone_in_main.py:360-362) and test_slot_cvec's source pin (:76-84) does not name
   it. It is a four-line branch on a path the driver never takes (the tools do), so the gap is small - a one-line
   `assertIn` in test_slot_cvec would close it.
3. **Recorded, not this branch's:** turn_save_test failed once in my first parallel ctest run ("handover: the
   reset's second land_turn") and passed in 4 standalone re-runs and the second full run. It is built from
   src/core/turn_save_test.cpp + session_dir.cpp + session_log.cpp (engines/qfn/CMakeLists.txt:399-402), none of
   which the diff touches (the diff's only engines/qfn file is src/program/generate.cpp) - a load flake of the
   documented class, listed not fixed.

## Plan conformance

| Item the PLAN requires | Status |
|---|---|
| Carry the request's cvec flag through the slot line (adm_parse + the server's slot key) | done (dd0a1d38c: adm_parse's key at generate.cpp:22009-22015; the server's slot key has always carried it - serve/qfn_engine.py:2099-2103, verified in the source, untouched, pinned end to end by serve/test_lone_in_main.py:331-349) |
| Apply it per slot (sl.cvec) | done (dd0a1d38c: sl.cvec records the request's own state at generate.cpp:22586, :22967, :24081; the resume/cache gates key on it at :22703, :22735, :22742-22746, :23104, :23153, :23224, :23992; the flag itself toggles at :23722 with cvec_release at every ending - :19683, :23361, :23817, :23847, :25215, :25223) |
| Test it (a parse test + the serve side) | done (dd0a1d38c: serve/test_slot_cvec.py new - the parse host-compiled and run plus the source pin; serve/test_lone_in_main.py - the projection-key pin end to end and the updated refusal fixture; both re-run by me: 2/2 OK, 14/14 OK) |
| Drop the start-up note that says cvec=0 is ignored | done (dd0a1d38c: the note deleted from generate.cpp; its absence pinned at serve/test_slot_cvec.py:78) |
| Check: qfn ctest | done (coder: 174 registered / 168 passed / the 2 base-pair fails / 4 skips, scratch/qfn-ctest.log; re-run by me: run 2 = exactly the base pair, the turn_save_test flake of run 1 passes standalone and in run 2, scratch/review-qfn-ctest2.log) |
| Check: serve suite | done (coder: 135 modules one at a time, 2417 tests, 24 skipped, the 2 load flakes green standalone; results verified by me at scratch/suite-results.txt and both flakes re-run green standalone by me) |
| Check: CUDA sm_75 build of generate.cpp (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done (coder: rc 0, zero new warnings; re-run by me with generate.cpp forced to recompile: rc 0, the one generate.cpp warning the pre-existing -Waddress at :20035 outside every hunk, scratch/review-build-t4.log) |
| Check: the HIP syntax check (the plan's exact command) | done (coder: 91/91; re-run by me with the exact command: rc 0, 91/91 clean for gfx1201, scratch/review-hip-check.log) |
| REPORT-slot-cvec-honour.md committed (git add -f) | done (88a4a97fa, past the shared exclude per the house pattern; named paths, plain message, no attribution lines) |

Every item the plan requires is done and committed; none is deferred. The design departure from the takeover
review's F1 tiebreaker (honour the request via an exclusivity reservation, instead of refusing the BGEN as logit_bias
is) is the plan's own choice - the plan says "Carry the request's cvec flag through ... apply it per slot ... test
it", which is what the branch does - and the exclusivity is forced by the kernel's one-device-flag read
(engines/qfn/include/strata/kernels/cvec.hpp:28-29, :50-53), which the report states and I verified.

## GPU checks owed to the manager (listed, none run here)

The report's "Card checks owed" 1-5, which I concur are card runs and not CPU-checkable: (1) end to end with a real
vector loaded - exact answer differs from the projected one, cvec=1 batching unchanged; (2) exclusivity on a card -
concurrent BGEN refused ERR BGEN and the #1994 wait recovers it, --batch 1 vs >1 as disclosed (report decision 4),
GEN 1 gets ERR GEN while reserved; (3) the flag's return after BDONE / BSTOP / read failure, across a park/resume
cycle; (4) the cache keying on a card - exact not resumed from projected and the reverse; (5) the paused/queued
interplay with cvec_quiet.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree, as in the prior reviews; the
plan names no spec ids - its binding ground is ref/takeover-review.md F1, checked above).

Review-run rules: CPU only for every run (no GPU binary, no engine run, no nvidia-smi, no card time; the CUDA build
build-only, its artifact scratch/build-t4/qfn/saguaro-qfn never run); stayed in the worktree (the absolute paths
typed are the sanctioned venv's python, the plan's own nvcc flag and the prompt's own HIP toolchain paths; every log
under scratch/); relative paths otherwise; no cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no
questions asked; the plan's named suites run one at a time; no code edited; REVIEW-RESULT.md the only file written
and committed (named-path add -f past the shared exclude, the house pattern every prior review followed); no
Co-Authored-By / Claude-Session / Assisted-by lines.