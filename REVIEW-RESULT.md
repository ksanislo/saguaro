# REVIEW-RESULT-save-delay-maya - code review of the save-delay port (local agent)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` (7 commits: glm/ds4 `bc8520e8b1`, hy4
`2be148a095`, ik2 `500d283e22`, ling `69a4a8e78e`, mm3 `8a63ac16d4`, docs `badc856664`, report `9901035777`)
against PLAN-save-delay-maya.md and REPORT-save-delay-maya.md. No correctness bug, data-loss bug, deadlock or
lock violation found; the feature-OFF (`=0`) paths are equivalent to rc5 on five of the six engines (Hy4 has a
2 s-vs-0 s caveat, N1 below); the four CPU test suites, rebuilt from the committed sources, all pass. One medium
finding (M1) qualifies the report's latency claim for GLM and MM3 under concurrency - a design property of their
FIFO writers, not a defect that loses data or hangs; it is worth a card-test arm and a docs caveat, not a stop.

## Findings

### M1 (medium) - GLM's and MM3's urge (`wait`) is FIFO: a returning conversation can wait behind an unrelated delayed job

- GLM: `SlotWriterQ::wait(path)` urges the matching jobs' `due` (src/core/glm_slot_writer.hpp:81-87), but the
  writer takes jobs strictly in push order and parks on the HEAD job's due (src/core/glm_slot_writer.hpp:163-169).
  An urged job behind a head job that is still waiting out its delay does not run until that head's due arrives -
  the urge reorders nothing. The serve-thread readers that call `slot_wait` (src/program/generate.cpp:1433 - the
  restores reader waits the write then reads the file; generate.cpp:1926 - a taken-back slot) can therefore block
  up to the remaining delay of an unrelated slot's job plus its write. Two jobs are routinely queued at once: the
  8 GB admit cap (SAGUARO_GLM_SLOT_FAST_QUEUE_MB) holds GB-scale slot images, and two conversations switching
  inside the 120 s window queue two jobs.
- MM3: the same shape - `ParkQueue::wait(key)` urges (src/mm3/mm3_park.hpp:276-282) but stage 2 is FIFO and parks
  on `q2.front()`'s due (src/mm3/mm3_park.hpp:366-374); `load()`'s `queue.wait(pr.key)` (src/mm3/mm3_main.cpp:865)
  is on the serve path and can be held behind an earlier-posted park's remaining delay.
- Contrast - BgWriter does not have this: `urge_locked` stable-sorts the queue by due (include/maya/
  bg_writer.hpp:336-350) and `wait()` notifies the writer (bg_writer.hpp:249-263), so an urged job jumps ahead.
  DS4/Hy4/IK2/Ling are unaffected.
- Consequence: REPORT-save-delay-maya.md:167-169 (card test 2: "first token no slower than rc5") and the docs'
  "a chat that comes back has its write urged" (docs/SETTINGS.md's row, docs/USING.md's closing paragraph) hold
  when the queue is empty or the urged job is at the head - but under multi-slot / multi-park churn a returning
  conversation on GLM/MM3 can be slower than rc5 by up to the delay. rc5's FIFO waited only write time; the delay
  turns that bound into delay-plus-write. No data loss, no hang, bounded wait.
- Suggestion (not a merge blocker): either give GLM/MM3 the BgWriter's due-ordered take (BgWriter's `urge_locked`
  pattern), or scope the claim in the report/docs and add a churn arm to card test 2 (two-plus conversations
  parking/saving at once, one returning inside the window) so the manager measures it on the card.

### N1 (nit) - "`=0` is exactly rc5" is not so for Hy4

REPORT-save-delay-maya.md:131-132 and the card-test item at :176 say `SAGUARO_TURN_SAVE_DELAY_S=0` reproduces
rc5 on every engine. Hy4's rc5 ran BgWriter with the Options default `delay_s = 2.0` (include/maya/
bg_writer.hpp:120, "never set" per commit 2be148a095's own table); with `=0` Hy4 now writes at once
(src/hy4/hy4_main.cpp:877). A save rc5 batched inside its 2 s window now writes immediately - more writes, never
fewer, and a card A/B at `=0` should know the arms differ for Hy4. GLM, MM3, DS4, IK2 and Ling were 0 (or had no
delay) in rc5 and `=0` is exactly their rc5 - verified per engine below.

### N2 (nit) - Ling's supersede claim - the most new machinery here - has no CPU test; one rare chain deserves a card line

- The new `queued_snaps` supersede loop (src/ling/ling_main.cu:1327-1348) is engine-internal with no unit seam;
  the report says so (REPORT-save-delay-maya.md:144-145) and leaves it to card test 3. The prefix rule it uses is
  the unit-tested `deepest_prefix_snap` rule (src/ling/ling_restore.hpp:734-749; the loop's three conditions at
  ling_main.cu:1337-1339 match it exactly). Acknowledged residual risk, not a defect - but it is the one piece of
  new logic no test in this worktree exercises.
- Related rare chain worth one line in the manager's Ling run: a shorter point claimed (dropped) when a longer one
  is queued, then the longer point's write FAILS - the folder ends up with neither file, where rc5 (no claim)
  would have landed the shorter one. Bounded by the same "Ling loses a fallback point" trade the report states
  (REPORT-save-delay-maya.md:125-127) and by "the conversation re-reads its prompt", but the write-failure link is
  not spelled out there.

### L1 (low) - a huge `SAGUARO_TURN_SAVE_DELAY_S` overflows the due computation (same shape as QFN; a clamp would harden)

`turn_save_delay_s()` accepts any positive `long long` (include/maya/program/bg_writer.hpp:77-82); the due is then
computed by casting a `duration<double>` to steady-clock nanoseconds (src/core/glm_slot_writer.hpp:68-70,
src/mm3/mm3_park.hpp:240-242; BgWriter's identical cast at include/maya/program/bg_writer.hpp:176-178 is
pre-existing). Past ~9.2e9 s (~292 years) the cast overflows int64 ns - undefined per the standard, `INT64_MIN` in
practice - and the job's due lands in the PAST: it writes at once, the opposite of what an operator asking for a
huge delay wants. QFN's own path has the same overflow shape (`now + seconds(s)`, engines/qfn/src/core/
session_dir.cpp:147,602), so this is consistent with "the same parse as QFN" and harmless in effect; a clamp (say
a week) in the parse would harden all six engines at once. Not blocking.

## What was checked and passed

**Correctness, per engine** (the diff read in full against each engine's existing machinery):

- The shared parse mirrors QFN exactly: unset 120, `atoll`, `<= 0` or garbage 0 (bg_writer.hpp:77-82 vs
  engines/qfn/src/core/session_dir.cpp:145-148); pinned by bg_writer_test scenario 13.
- GLM: `push` sets the due under the lock before the job is visible (glm_slot_writer.hpp:65-75); `cancel` of a
  queued job wakes a writer parked on that job's due via `done()`'s `notify_all` (glm_slot_writer.hpp:88-99,
  151-157) - no stall behind a cancelled head; `flush()`/the destructor set `flushing` so the exit writes past the
  delay (glm_slot_writer.hpp:101-109, 128-138); the engine's drop-on-go-on is the pre-existing `slot_drop` ->
  `slot_cancel` (src/program/generate.cpp:1661) and the supersede loop (generate.cpp:1765-1769), both of which
  cancel a queued write whole - the delay only widens their window. `slot_ram` mode never writes, so the delay
  never touches it (generate.cpp:1775-1806). The static writer is built with the delay once (src/core/
  glm_fast_path.cu:10756); C++20 guaranteed copy elision makes `static SlotWriter w = SlotWriter(...)` valid with
  the deleted copy/move (CMakeLists.txt:31 sets CXX_STANDARD 20).
- DS4: the one-line wiring (src/ds4/ds4_main.cpp:1669) sits on the pre-existing claim machinery - `slot_take`
  claims the key at the end of a take (ds4_main.cpp:1466-1470: committed file -> commit, else the RAM copy serves),
  `slot_drop` claims too (ds4_main.cpp:1128-1131); BgWriter's `claim` drops a queued write whatever its state. The
  exit flushes past the delay within the quit budget, then `drop_queued` (ds4_main.cpp:3955-3962). The flagged risk
  (no held cap; RAM held up to the delay longer under churn) is stated in the report and is card test 7.
- Hy4: `load()` urges via `BgWriter::wait` (src/hy4/hy4_main.cpp:1136-1142 - the file is the only copy, `state_load`
  is `FILE*`-only), `drop()` claims (hy4_main.cpp:909-911), the exit uses `flush_until` (hy4_main.cpp:1219). The
  8 GB held cap still refuses a submit past it and falls back to the inline write (hy4_main.cpp:875-876).
- IK2: `ConvOpts::delay_s` defaults 0.0 so the tests keep rc5 behaviour (src/ik2/ik2_convs.hpp:107-110); the
  engine sets it before the Table is built (src/ik2/ik2_main.cu:15263-15266); the drop is the pre-existing
  `claim_writing` -> `BgWriter::claim` (ik2_convs.hpp:508-516); the exit uses `save_all`'s `flush_until` +
  `drop_queued`. The `evict_for`-left-short consequence is bounded by the 2x-`KEEP_GB` cap and stated in the report.
- Ling: the supersede loop is serve-thread-only (`queued_snaps`/`bg_errs` are never touched by the writer thread -
  Ling's jobs carry no `done`), `state()` and `claim()` each take the writer's lock separately (no nesting), the
  new entry never claims itself (its tokens are not a strict prefix of themselves, ling_main.cu:1337), only
  `State::queued` writes are claimed (a running/finished one is left alone), `bg_drain` erases the map entry when a
  write ends (ling_main.cu:1208), and a claim's silent-cancel matches BgWriter's contract. The rule matches
  `deepest_prefix_snap`/`pics_match_prefix` (ling_restore.hpp:721-749). Runtime restore reads the RAM cache only
  (the disk load is startup-only, ling_main.cu:1139), so dropping a queued write cannot lose a runtime read; the
  exit flushes past the delay within its budget (ling_main.cu:1268-1273, 1225-1234). The claim-vs-start race
  (state says queued, the write starts before the claim) costs one write's stop on the serve thread - the window is
  two lock acquisitions wide and the comment says so (ling_main.cu:1193-1196).
- MM3: the COPY stage is never delayed (the due is read only in stage 2, mm3_park.hpp:371-374), so `wait_copy`/
  `wait_cache_copy` - what the next park's cache reuse waits for - keep rc5 latency; `wait(key)` urges every live
  entry of the key (mm3_park.hpp:276-282); `flush()` sets `flushing`, `stop()` (and the destructor) set `stopped`,
  and both bypass the delay in stage 2 (mm3_park.hpp:284-290, 312-320, 371); the exit's `finish()` is flush ->
  reap -> stop -> pool.close (src/mm3/mm3_main.cpp:659-666). `delay_s` is set in `park_setup` before any `post`
  (mm3_main.cpp:625).

**Feature OFF (`=0`) unchanged**: with due == push time, every writer's delay check (`due > now`) is false at
check time, so the code takes rc5's path; the extra `notify_all` in GLM/MM3's `wait` and the `flushing` flag are
behaviour-neutral. The unit tests keep delay 0 (IK2's `opts_for`, tests/ik2_convs_test.cpp:55-67; GLM's scenarios
1-7; MM3's `pool_rules`/`worker_rules`; BgWriter's scenarios 1-12 are untouched). Hy4 is the one caveat (N1).

**Locks, threads, stdout**: no nested acquire of a non-reentrant lock anywhere in the new code - every new
critical section holds its one mutex and releases it in the `cv` waits; Ling's maps are serve-thread-only; the
writer's `say` callbacks never call back into a writer (the pre-existing contract, bg_writer.hpp:42-44). No new
output from any writer thread: the only new-worry line is BgWriter's cancelled-write `say` (bg_writer.hpp:403-404),
which the delay makes fire more often - a stderr line under the writer's lock, the pre-existing mechanism.

**Generated file**: `serve/qfn_engine.py` and all of `engines/qfn/` are untouched by the diff (`git diff
--name-only` shows none); the Qwen-side default stays 0 in this tree, and the docs' two-defaults cell ("120 (the
Maya engines); 0 (Qwen)") plus the report's section-6 merge note match the tree's state.

**Tests really exercise the change** - rebuilt from the committed sources with
`g++ -std=c++20 -Wall -Wextra -Werror -pthread` and run one at a time (TMPDIR under scratch/, the house way), all
rc 0:

- `tests/bg_writer_test.cpp` - OK, incl. the new scenario 13 (the parse: unset 120, "0"/"-5"/"junk" -> 0, "30" ->
  30, "12.9" -> 12); scenarios 1-12 already pin claim/urge/flush_until/drop_queued/dtor-flush - the machinery
  DS4/Hy4/IK2/Ling ride on.
- `tests/glm_slot_writer_test.cpp` - OK, incl. scenarios 8/9/10 (a delayed job is urged by `wait` and lands well
  under the delay; a cancel inside the delay drops it whole - buffer back, no file, no failure; `flush` and the
  destructor write past the delay).
- `tests/ik2_convs_test.cpp` - OK, incl. scenario 11 (the delay through `ConvOpts`, the claim drops the queued
  write and the payload serves, the destructor flushes past it).
- `tests/mm3_park_test.cpp` - OK, incl. `delay_rules` (the copy lands while the write waits; `wait` urges it now;
  `flush` and `stop` write every queued park past it).
- `tools/check_non_linux.py` - 30 of 31 checked, 1 skipped (the ggml include, as the report says), rc 0.
- The docs commit's tools: `tools/test_settings_doc.py`, `tools/test_tuning_doc.py`,
  `tools/test_docs_new_engines.py`, `tools/test_repeatable_switches.py` - all OK on the edited docs.

DS4 and Ling have no new test of their own (DS4: one-line wiring onto the tested BgWriter claim machinery; Ling:
engine-internal, acknowledged - N2).

**Hygiene**: no attribution lines in any commit body; the ported sources are credited in the bodies
(session_dir.cpp:145-156, `d2cb779c4a`); NOTICE.md untouched, consistent with its scope (external ports only - the
earlier in-repo SessionDir ports are not there either). No secrets and no paths outside the repo in the diff (the
only absolute-path strings are prose about `/opt/rocm` in the report). Every `SAGUARO_*` name in the diff is a
real, consistently-spelled switch. The report's "house way" claim checks out: REPORT-*.md files are committed
force-added past the shared exclude across this repo's history (e33b7346b3, 716f49c94b, c170f264be - which
explicitly resolves the plan's "never commit REPORT" against the operator's instruction - eb5ac83014), PLAN stays
uncommitted (excluded), and the copied references sit uncommitted under scratch/ (.gitignore:22).

## What could not be verified here (left to the manager, with the report's card list)

No nvcc and no CUDA headers on this host, no `/opt/rocm`: the report's compile claims (nvcc rc 0 for
`src/ik2/ik2_main.cu` and `src/ling/ling_main.cu`; `g++ -fsyntax-only` for ds4/hy4/mm3 mains) could not be
re-run, and `tools/hip_syntax_check.py` fails here for lack of ROCm (as the report says). The manager's list
(REPORT-save-delay-maya.md section 5), plus this review's two additions:

1. Builds: all five engine families through the normal targets - this includes `src/core/glm_fast_path.cu`, the
   one changed file no worktree here can compile (no llama.cpp checkout; `slot_writer()`'s new constructor call at
   glm_fast_path.cu:10756 is the four-line edit to watch). HIP: the AMD builds + `tools/hip_syntax_check.py`.
2. The default (~120 s landing, the urged return) - **add a churn arm** (two-plus conversations parking/saving at
   once, one returning inside the window) to surface M1 on GLM and MM3.
3. The drop paths (DS4 churn, IK2 unpark, Ling supersede) - for Ling, add the N2 chain (claim then a failed write
   of the longer point) if a failure injection is at hand.
4. The exit's no-wait-out (all six engines).
5. The `=0` regression - note N1 for Hy4 (rc5 batched inside 2 s; `=0` writes at once).
6. The accepted crash window; 7. DS4's RAM under churn (the flagged no-cap risk).