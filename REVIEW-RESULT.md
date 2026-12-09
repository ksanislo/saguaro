# REVIEW-RESULT repin-off-batch - MERGE-WITH-NITS

The 1.3.5 release blocker's fix (the expert RAM tier's take-back moves off the serve/batch thread onto the
source's own "saguaro-repin" thread, in steps), reviewed over ec20e9978..HEAD (309 commits) per REVIEW-BRIEF.md,
read-only, this file the one write. Range in three parts: the 302 commits ec20e9978..6ce8c69d3 are the prior
rounds, each reviewed at its own tip (int-135e at de15649af, the gate-read-stall rounds at 42037f5bc/436599124/
1d4b13c9f, int-135f at 6ce8c69d3 - all MERGE-WITH-NITS) - unchanged ancestors, those verdicts stand; the
unreviewed remainder is cfbcbc53c + c4d41d44f (the gate-read-stall branch's cardrun tail - reviewed here, clean,
below), the merge 2044e885f (the plan's base - clean: both merged files byte-identical to the branch tip
c4d41d44f, the base side disjoint since 1d4b13c9f), and this round's four commits 2044e885f..HEAD (ed00bea00 the
fix, fbfae2b13 the detector label, 600526227 the tests, 9d3a6a4c3 the report - 7 files +609/-23).

## Findings, by severity

No correctness bug, no lock/thread/stdout defect, no feature-OFF violation, no generated-file violation, no
outside-repo path or secret found. One LOW nit (not owed) and four INFOs.

**N1 (LOW, not owed) - the report's binary-size figure is one relink stale.** REPORT §4 says "saguaro-qfn
108,765,792 B"; the final artifact (scratch/build-repin/saguaro-qfn, mtime 19:14:21 - the post-step-3 relink the
report's own next sentence describes) is 108,765,696 B. The 96 B delta is the step-3 marker line's code (the only
change between the two binaries); the figure matches the 19:09-era full build. The code is verified either way:
expert_source.cpp.o (19:05:54) and generate.cpp.o (19:13:42) both compiled the final tree's bytes, and
build-repin.log ends at "[113/113] Linking CXX executable saguaro-qfn" with only the known pre-existing warning
(generate.cpp:18269's unused `w`). A reader comparing the report's figure to the on-disk artefact finds a
mismatch; the report's scoping sentence ("full engine build ... After the step 3 edit the engine relinks clean")
makes it a wording nit, not a false claim.

**N2 (INFO, unreachable today) - the worker spawn sits outside tb_mu_.** expert_source.cpp:3869-3870: the request
computes `spawn` under the lock but assigns `tb_thread_ = std::thread(...)` outside it. A concurrent
take_back_stop()/close() could then see `joinable() == false`, skip the join, and leave the thread object
joinable at destruction - std::terminate. UNREACHABLE in the current topology: close() runs only via
~FileExpertSource (expert_source.cpp:973), main's stack object (generate.cpp:7041), on the main thread after the
serve loop finished - park_tick and the destructor are the same thread, so a request and a stop can never
interleave. The house ram_stage pattern spawns under its lock (expert_source.cpp:4933-4936); the busy gate makes
today's spawn single-threaded, so the shape is safe - if a cross-thread close() ever appears, move the spawn
under tb_mu_.

**N3 (INFO, disclosed class) - two give-way paths do not cancel a running round.** The report discloses the
K/V-grow relief (open Q2: the set_host_relief callback's `relieve_ram`, generate.cpp:7552). The same class, not
separately disclosed: the pressure stage-4 lend return (generate.cpp:21830, `relieve_ram_floor` allow_unpin=false).
Both are bounded and self-correcting: the round ends within its want; stage 4 re-trims the round's freshly
restored experts as lent slots (they sit above the resident floor); the first quiet+pressure tick runs the stage
machine AND the cancelling pressure branch (:22023-22027) in the same park_tick; and the gb_fake>=2 escape is
unreachable - gb_fake advances only on a quiet give round (:21965-21975), and that same tick cancels any round
in flight, while a round is only ever asked from a calm tick where gb_fake was just reset (:21978-21979). No
action owed; the card run decides whether the grow path needs the cancel too.

**N4 (INFO, error path) - the tail registration now retries once per step on persistent failure.** The
re-register tail (expert_source.cpp:3838-3848) runs at the end of EVERY restore_resident call - i.e. every 64 MiB
step - and retries while cudaHostRegister keeps failing (`complement_pin_pref_` stays set, `complement_registered_`
stays false): up to ~19 attempts across Paul's 1.15 GiB round, vs once per rate-limit window in the base (one call
per window). Worker thread only; the serve thread contends on complement_mu_ only for the brief per-step holds; a
success clears pin_pref and stops the retries. Error-path frequency change, no correctness impact.

**INFO - the lock-hold test's critical section is empty by design.** take_back_test.cpp:152-155: the model's
critical section is a fence, not the real offset flip + mlock + record drop. Disclosed (the test's own :8-12, the
report's §4); the real per-expert hold is the base's unchanged code bounded by one expert's mlock, and the plan's
~50 ms bar rests on the structure (the file reads outside the lock, expert_source.cpp:3815) plus the model. The
card re-run is the real verification - the report's §6 list is the right one.

## The brief's checks, with file:line

- **Correctness: no bug found.** `take_back_round` (ram_giveback_policy.hpp:105-116): want 0 / step 0 -> 0
  without calling apply; ask = min(left, step); a step answering less ends the round; `stop` checked between
  steps; got = the sum - every branch pinned by the module (300 of 64 -> 64,64,64,64,44; short step; zero step
  asked once; cancel between steps keeps what landed; cancel before the first step asks nothing).
  `repin_step_bytes` (:93-97): nullptr/0/below/unparsable -> the 64 MiB default (atoll("")=0 -> default), "128"
  -> 128 MiB - pinned. The worker lifecycle (expert_source.cpp:3859-3938): the ask refused while busy, after
  quit, or without a copy (`complement_ready_ && complement_host_`); the cancel flag clears under tb_mu_ with the
  ask (:3865); the worker waits on the predicate `tb_quit_ || tb_want_ > 0` (no lost wakeup across the
  notify-outside-lock); `tb_active_` clears after the round (:3907); close() joins the worker BEFORE the arena
  and the mapping go (:1559-1562: prefetch_end, ram_stop, take_back_stop, io_stop - the join precedes io_stop and
  the arena release). `restore_resident`'s stop (:3801-3803) lands before every expert; the trims left stay in
  `complement_trims_` for the round after (drop_record only for handled places); the per-expert critical section
  (:3816-3836) is the base's code unchanged - the locked re-check (:3817), the release-store flip (:3823), the
  mlock of one expert's span (:3826-3833), the record drop (:3834). Single-caller topology: `take_back_request` /
  `take_back_busy` / `take_back_cancel` have exactly one caller each (generate.cpp:21989/:21997/:22027, all
  park_tick on the serve thread) and `restore_resident`'s only caller is the worker (:3901) - the default
  `stop = nullptr` keeps any other caller source-compatible (none exists). The give-way/restore disjointness
  holds: the give-way trims only LIVE places (`relieve_ram_floor` skips kNoComplement, :3575), the round restores
  only kNoComplement places and re-checks under the lock (:3807/:3817 - a re-homed place is dropped, not retaken),
  the flip is a release store the lock-free readers race safely (`blob` -> `resident_blob` ->
  `cache_complement_blob_or_fallback`, :4688-4691 - no mutex on the decode read path), and a place the round
  restores after a trim's snapshot stays live (the bytes landed stay - the :22025-22026 comment); the
  copy-outside/flip-inside safety argument (:3767-3773) is the base's, unchanged.
- **Behaviour with the feature off / no-op paths unchanged.** No new env switch (SAGUARO_REPIN_STEP_MIB only
  sizes the step; unset -> 64 MiB, read once at construction, expert_source.hpp:1310). No trims: `has_trims()`
  false -> the branch is skipped exactly as the base, the ask never happens, and the worker never spawns (lazy,
  on the first successful ask, :3869-3870). Windows: `relieve_ram_floor` returns 0 on WIN32 before any trim is
  recorded (:3539-3540) and `restore_resident` returns 0 there too (:3779-3781) -> `has_trims()` never true -> no
  ask, no worker - the report's Windows claim verified. The two behavioural deltas are the fix's own disclosed
  design: the rate-limit stamp moved to the ask (Q3) and the log line's figures sampled at the round's end on the
  worker (Q4 - the format string is the base's verbatim, expert_source.cpp:3914-3919 vs the base's
  generate.cpp:21992-21996). Everything around the branch (the calm gate, the pressure branch, the stage machine,
  the detector's "park tick" marker) is untouched.
- **Locks: no nested acquire of a non-reentrant lock, no deadlock, no lock-order cycle.** tb_mu_ is new and
  always taken alone (the request body is flags-only; the worker's wait block is flags-only; the spawn is outside
  it; the cancel is atomic-only, :3877; busy is atomic-only, expert_source.hpp:977). The worker's
  complement_mu_ holds are the base's per-expert critical sections + the snapshot (:3786-3789) + the tail
  re-register block (:3838-3848); ram_mu_ (`ram_queued`, :4942-4947) is taken with no other lock held; the one
  nesting - complement_mu_ -> complement_gate_ inside `re_register_prefix` (:3734-3737) - is the base's
  two-writers pattern, unchanged, and no thread takes the reverse order. Deadlock check on close(): quit is set
  before the join (`take_back_stop`, :3926-3938), the worker stops at its next expert / between steps, and
  close() is reachable only via ~FileExpertSource (:973) - main's stack object destroyed on the main thread after
  the serve loop finished (park_tick runs on that same thread, :22459/:22492/:26870) - so a request and a stop
  can never interleave (N2 covers the hypothetical).
- **Threads and stdout line interleaving.** The worker is named ("saguaro-repin", 13 chars, within the
  name_this_thread limit, thread_name.hpp:22-24 - the house helper), one per source, lazily spawned, persistent
  until quit. The round's line is ONE fprintf(stderr,...) + fflush (expert_source.cpp:3914-3919) - the stdio FILE
  lock serialises the whole call, so it cannot interleave mid-line with the serve thread's, and the format is the
  base's. stall_watch is touched only on the serve thread (the inner "expert re-pin" marker, generate.cpp:21994,
  is constructed there; the worker never touches it - the detector's one-line latch and first-exit-over-the-bar
  semantics are unchanged, stall_watch.hpp:42-47 + generate.cpp:538-547). The new thread adds no lock the batch
  path needs held across its reads: the 64 MiB file reads run outside complement_mu_ (:3815).
- **The generated-file rule: moot and honoured.** The round touches neither serve/qfn_engine.py nor any serve/
  file (the 7-file diff: REPORT-repin-off-batch.md, engines/qfn/CMakeLists.txt, the two headers,
  expert_source.cpp, take_back_test.cpp, generate.cpp); engines/qfn/serve/ and
  tools/saguaro/extract_qfn_engine.py do not exist in this tree (verified - ls), and serve/qfn_engine.py:3
  carries "This file is the source: edit it directly" (the generator was deleted before the base, 3b064de7d - the
  prior rounds' finding stands). The round's only serve/-adjacent bytes are none; the report's Q8 disclosure is
  accurate.
- **Tests that really exercise the change.** take_back_test (engines/qfn/src/core/take_back_test.cpp): 19 of the
  30 checks run the REAL policy header (`repin_step_bytes`'s five parse cases + `take_back_round`'s
  stepping/endings/cancel - the actual functions the worker calls, :40-123); the lock-hold check (:127-190) is a
  disclosed MODEL - a threaded round (the real `take_back_round`) whose apply models `restore_resident`'s pattern
  (the read outside the lock, a critical section inside) against a batch-side lock fighter, pinning the pattern
  and the stepping but not the real per-expert hold time (the byte-level path - the re-read, the flip, the mlock,
  the registration - is the manager's card test, disclosed at the test's :8-12 and the report's §4). What the
  module does not exercise: the worker lifecycle (spawn/cancel/join/busy), the park_tick wiring, the detector
  marker - the card re-run settles those. CMake: engines/qfn/CMakeLists.txt:204-210 (the target + add_test beside
  giveback_policy_test; Threads::Threads found at :183 in the same scope); the ctest registration verified by
  reading (scratch/build-repin/CTestTestfile.cmake:31). The 30-check count re-derived by hand: 7 (knob) + 8
  (stepping) + 7 (endings) + 4 (cancel) + 4 (lock hold) = 30 - matches the module's own print and the report.
- **No paths outside the repo, no secrets.** The new code's only env read is SAGUARO_REPIN_STEP_MIB (a size
  knob); no path-like string outside the repo in any changed code file (scan clean); the report's path-like
  strings (/data/llm/logs/..., scratch/build-repin, /opt/llm) are the plan's evidence prose and the house build
  dir - marked as such, not read here either.
- **The cardrun tail (the range's unreviewed remainder), clean.** cfbcbc53c: test_config/ensure_slot_dir resolve
  the out folder to an absolute path (cardrun.py:213/:254) - the gate's test copy's relative
  scratch/<run>/sessions landed inside the production install because the engine runs from the install's
  engines/qfn; this completes (d)'s isolation (the install_state_refusal backstop never covered a RELATIVE out
  folder). c4d41d44f: the tests pin it via A() = str(Path(p).resolve()) (test_card_checks.py:41-42), mirroring
  cardrun's resolve. Merge 2044e885f: both files byte-identical to the branch tip (git diff c4d41d44f..2044e885f
  -- tools/card_tests/ empty), the base side disjoint since 1d4b13c9f - no conflict, both intents whole.

## The report's claims, verified

- **Base citations (2044e885f) all confirmed:** expert_source.cpp:3768 (the synchronous restore_resident), :3804
  (copy_from_files outside the lock), :3805/:3812/:3815-3822/:3835, :3732 (the cudaHostRegister statement);
  generate.cpp:3113 (main), :21852-21853 (park_tick + the "park tick" marker), :21984-21998 (the calm branch's
  synchronous re-pin - with NO quiet-engine guard, unlike the give-way's :22023-22024: the report's "false claim
  is the bug's shape" holds), :22456/:22489/:26867 (the three call sites). **HEAD citations all confirmed:**
  expert_source.cpp:1562 (the close join), :3736 (the cudaHostRegister), :3801-3803 (the per-expert stop),
  :3859/:3877/:3884/:3926 (the ask/cancel/worker/stop); generate.cpp:21989-21998 (the ask branch), :21994 (the
  marker), :21997 (the request), :22027 (the cancel); ram_giveback_policy.hpp:91-97/:105.
- **qfn-only (the plan's closing ask):** restore_resident / tier_take_back / has_trims / complement_trims /
  relieve_ram appear nowhere outside engines/qfn (grep over src/, include/ - the maya tree with ling/hy4/ik2/mm3
  - and engines/qfn/metal/: clean); the maya FileExpertSource (include/maya/core) has no restore_resident. The
  single park_tick lambda covers all three call sites, so the one fix covers them all.
- **The tests' table:** PASS (30 checks) rc 0, 5x stable - reproduced here (below); ctest Passed - the
  registration verified by reading.
- **The build:** rc 0 (build-repin.log ends at the link line), the only warning the pre-existing generate.cpp:18269
  (confirmed in the log tail), the binary built never run; N1's 96 B note above.
- **The disclosures Q1-Q10: all verified accurate** (Q8/Q9/Q10 below; Q1's tail is the base's call, now
  worker-side - N4's per-step retry note; Q3/Q4's deltas are in the code exactly as described; Q5's latch
  semantics confirmed; Q7's state confirmed - REPORT tracked, PLAN untracked + ignored per the shared exclude
  :872, the house way). third_party/llama.cpp is at 3cf03257f2 == third_party/ggml/VERSION.txt (Q9 verified);
  the NATIVE_EXPERTS=OFF link break is pre-existing and structural (expert_layout.cpp:361/:368 reference
  q2_0_gguf_rows_multi_avx1* unconditionally while q2_avx1.cpp compiles only under SAGUARO_NATIVE_EXPERTS,
  engines/qfn/CMakeLists.txt:1942/:1993 - Q10 verified, not touched).

## Tests run (CPU-only, one at a time, CUDA_VISIBLE_DEVICES empty, nice -n 19; logs scratch/review-repin/)

- **take_back_test** - the plan's named module (TODO 4) - rebuilt fresh at HEAD (g++ 14.2.0, -std=c++20 -O2 -Wall
  -Wextra -pthread, zero warnings) and run 5x: PASS (30 checks) rc 0 every time - matching the report's table
  exactly (direct PASS, 5x stable). Not run (not plan-named; the report lists them for the manager):
  file_expert_source_test, giveback_policy_test, stall_watch_test. No GPU run, no engine run, no nvidia-smi.

## GPU tests left to the manager (the report's §6, verified sensible and carried)

1. **The stall gate on Paul - the plan's ask:** `SLOTS=2 ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`
   (SAGUARO_TEST_EXE naming the candidate). Expect: no "stall ... ms: park tick" line, the gate PASS; the tier's
   "takes back ... re-pins ..." line now from the "saguaro-repin" thread, said when the round LANDS. (mortar
   SLOTS=4 as the previous rounds carried.)
2. **The CUDA/HIP builds** (this verification build is CUDA 13.1 sm_75; Paul's P40 needs the sm_61/CUDA 12.x
   build the setup makes) **and the C++ unit modules under a tests-on build:** take_back_test,
   file_expert_source_test, giveback_policy_test, stall_watch_test.
3. **The live behaviour on a card:** after a pressure storm trims the tier, the growth-back runs in steps (the
   "takes back" line per round, ~64 MiB-sized work spread over rounds) with a slot decoding throughout (no
   all-slot gap) and a growing K/V never waiting on a re-pin; a "gives back" line during a round is the cancel
   working.
4. **The Windows build** (the new code is platform-neutral C++; WIN32 verified no-trim -> no round -> no worker:
   expert_source.cpp:3539-3540, :3779-3781).

## Open questions dispositioned

1. **The re_register_prefix tail's unbounded cudaHostRegister under complement_mu_** (expert_source.cpp:3734-3737,
   called :3846): agreed, leave as is - pre-existing exposure (the same call ran under the lock before, now off
   the serve thread's own work); the card run decides whether to split it (N4's per-step retry note rides with
   it).
2. **The K/V-grow give-way path does not cancel a round:** agreed, leave as is - bounded (the round ends within
   its want; the per-expert lock holds are short so the grow is never blocked); extend if the card run shows
   contention. The stage-4 lend return is the same class (N3) - same bound, same disposition.
3. **The rate-limit stamp moved to the ask:** intentional, agreed (a 0-byte round retries after
   SAGUARO_EXPERT_TIER_TAKE_S instead of the next tick; the round rate is unchanged for the rounds that land).
4. **The log line's free-RAM/tier figures sampled at the round's end on the worker:** agreed (the line's shape is
   unchanged; a storm arriving mid-round makes the figure later than the old one).
5. **The nested "expert re-pin" marker's theoretical steal:** unreachable in practice - the calm branch's prior
   work is inert (the pressure stage machine is pressure-driven) or microseconds (the sampling), and the latch
   gives the first exit over the bar the only line (stall_watch.hpp:42-47, generate.cpp:538-547); agreed.
6. **CHANGELOG.md untouched:** agreed - the manager may want the 1.3.5 entry (the prior rounds left the same
   decision to the manager).
7. **The commit policy (REPORT committed past the exclude, PLAN uncommitted, the merge drops the report):** the
   house way, agreed - the observable state matches (REPORT tracked, PLAN untracked + ignored, the report's own
   wording accurate for the house).
8. **The generated-file rule moot:** verified accurate (above).
9. **The pinned llama.cpp clone:** verified (3cf03257f2 == VERSION.txt, gitignored, used as SAGUARO_GGML_DIR for
   the verification build).
10. **NATIVE_EXPERTS=OFF broken at link:** verified pre-existing and structural (above), not touched, disclosed.

## Hygiene and this commit

Single author/committer (Ken Sanislo) across the round's four commits, zero attribution trailers, named-path
commits matching the report's table per commit; the worktree was clean at review start; PLAN-repin-off-batch.md
untracked + ignored (the shared exclude :872), REPORT-repin-off-batch.md tracked (the house way), CHANGELOG
untouched (Q6 - the manager's call, as prior rounds). REVIEW-RESULT.md replaced under the same name (tracked,
plain named-path add - the 6ce8c69d3 precedent; the earlier verdicts stay in history at 1d4b13c9f/6ce8c69d3).
This commit: this file only, no attribution lines.