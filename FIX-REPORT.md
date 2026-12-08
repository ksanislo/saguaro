# FIX-REPORT - int-135d: the review's FIX-FIRST findings fixed

A fix run against REVIEW-RESULT.md (int-135d, verdict FIX-FIRST), unattended, on `saguaro/q1-int-135d`. Both blocking
findings (H1, H2) are fixed; of the six nits, the three cheap ones are fixed (N1, N2, N4) and three are left with
their reasons (N3 not cheap to fix correctly, N5 nothing in the tree to change, N6 the disclosed house state). One
commit per fix, named paths, no attribution lines. No GPU run of any kind - the cards serve other work: no CUDA/HIP
test binary, no engine run, no nvidia-smi. Every test below ran CPU-only with `CUDA_VISIBLE_DEVICES` empty, and the
engine was neither built nor run here (the fixes are source-only and `-fsyntax-only` checked; the full build and every
card run are the manager's, listed at the end).

The host was under heavy load for this run (load average 46-57 from the other card work). The two plan-named suites ran
slower than the review's and carried load-flakes in their timing/subprocess tests; every flaked module was re-run in
isolation and passes, so the suites' effective state matches the review's baseline (details under Verification).

## Finding -> what changed or why not

### H1 (blocking) - FIXED - commit c78404327, `engines/qfn/src/program/generate.cpp`
`takeover_tick`'s launch loop ran unconditionally, including at the loop's end (`ending=true`), so it started up to
`SAGUARO_SLOT_TAKEOVER_BUDGET` queued take-ins as fresh workers the tick never joined or landed: their BADMs were never
answered (the server's requests fail at the engine's exit), their restore workers ran beside the exit save and teardown
(the `TakeoverGuard` joins only at scope exit, after `VramLive::stop`, `save_profile("exit")` and the teardown), and the
code's own invariants (the loop-end comment, the guard's "joined everything") were false as written. Reachable with the
switch ON at a QUIT/stdin-close with a queued handoff (budget 1 + two simultaneous take-ins) or out of
`takeover_tick(false)`'s `return 1` error path.

Fix (the review's first option): the launch loop is now skipped when `ending` (`if (!ending) { ... }`), so the `if
(ending)` block runs every queued job on this thread and lands it (restore + `takeover_land`, BADM answered) exactly as
its comment intends. At `ending` the first loop has already joined and landed every busy worker, so `takeover_busy` is
empty and nothing is lost by skipping; the guard remains the early-exit path's join and its comment is now true as
written. The switch stays OFF by default (`SAGUARO_SLOT_TAKEOVER`) and every default path is unchanged. The review's
rule stands - re-verify on the card run before the default flip (that run is on the manager's list below).

### H2 (blocking) - FIXED - commit f8ba41a2a, `engines/qfn/src/core/session_dir.cpp`
`SessionDir::note_rate_locked` (the save-tuning budget's day roll) called `localtime_r` with no Windows branch. The MSVC
CRT has no `localtime_r` (it provides `localtime_s` with the Microsoft argument order), so clang-cl against the MSVC
headers failed with "use of undeclared identifier". `session_dir.cpp` is an unconditional `strata_engine` source that
`saguaro-qfn` links, and `.github/workflows/windows.yml` builds `saguaro-qfn` with MSVC on every push - the Windows CI
went red on the next push and Windows source builds of QFN broke.

Fix (the review's first option, and the file's own pattern - `#ifndef _WIN32` already guards its other platform code at
:19/:82/:278): the POSIX arm keeps `localtime_r` verbatim; a new `#else` arm calls `localtime_s(&tm, &tt)` (the buffer
first, per the MSVC declaration). The same local day the budget rolls on; no behaviour change on either platform.

### N1 - FIXED - commit 8df3c73e7, `CHANGELOG.md`
Removed the stray blank line inside the 1.3.5 section (between the Qwen4 draft-floor item and the slot-takeover item,
line 44 pre-fix). The house format is one plain line per item with no blank line between them. Content untouched - one
line deleted, nothing reworded; the section's head and the 1.3.4 heading's blank lines are the format's own and stand.
The doc pin that reads the CHANGELOG (`test_docs_new_engines`' speed figures) removes no line (verified: 7 OK).

### N2 - FIXED - commit ca83f3017, `engines/qfn/src/program/generate.cpp`
The kv-priority relief callback computed `got = (cap - next) * rb`, but `PleReader::shrink_cache` re-bounds the cache at
`sets = rows / WAYS`, so the actual capacity lands at or below `next` (up to WAYS-1 = 7 rows less) and `got`
under-reported by up to (WAYS-1) x row_bytes. The review's framing stands: the direction was conservative (the callback
returned less than it truly freed; the expert tier covered the rest), so it was safe.

Fix: after a successful shrink the callback reads the cache's real capacity back (`PleTable::row_cache_rows`, the same
public API the pre-shrink `cap` came from; the cache is bounded by construction - `RowCache::init` is the only writer of
`sets`, `insert` never grows it) and computes `got` and the log line's rows from it. The printed MiB figure and the
returned total are now what the shrink actually freed; the relief's behaviour is the same bytes with an accurate
accounting. The review scoped the nit to the callback's return value; the RAM-pressure stage 3 log line
(generate.cpp:21777-21780) carries the same display-only imprecision ("about", rows shown pre-bound) and is left as the
review left it. Nothing parses the line (the one grep hit is a comment in `test_qfn_fit.py`).

### N3 - NOT FIXED (not cheap to fix correctly)
The conv-titles sidecar's file I/O (`_conv_sessions_save`: mkdir + write_text + os.replace) runs under `status_lock`,
blocking /metrics polling and conversation bookkeeping for its duration. The review frames it "consider writing outside
the lock or deferring it."

Why not fixed: every correct outside-lock option is more than a cheap nit. (a) Deferring the write to a background
writer thread needs new infrastructure (queue + ordering + shutdown) and breaks the ConvSidecar tests' contract - they
call `_conv_open` and read the sidecar file immediately after, which a deferred write would race. (b) Restructuring the
nested call sites (`_conv_open` -> `_conv_session_label`/`_conv_session_touch` -> `_conv_session_put` ->
`_conv_sessions_save`, all under the lock held by the request handler) to flush after the lock releases also requires
updating those tests to trigger the deferred write. The write is rare (only when a record is new or a label is rewritten
- a mere last-seen refresh passes `changed=False`, so not per turn), small (session ids + labels), and best-effort by
its own docstring ("a write that fails is said once and dropped: the labels are a convenience for the next start, never
a state a request depends on"). The cost of leaving it is a few milliseconds of extra lock hold on rare occasions. Left
as-is for a future task if the manager wants it; no code changed.

### N4 - FIXED - commit adf0cb6a0, `serve/server.py`
`_convs_list`'s summary-refresh loop reassigned the name `c` (`c = self.convs.get(str(e["id"]))`) over the first loop's
`c` - the review's readability trap - and the lookup re-derived the row's own conversation (redundant: `self.convs` is
keyed by `str(c.id)` and nothing prunes between the two loops).

Fix: the row's `Conversation` is now carried through `live_rows`/`idle_rows` into `out` and unpacked by the second loop
(`for e, used, c in out`), so the redundant lookup and the `c is not None` guard it could trip (dead: the carried `c` is
always a live Conversation) are gone, and `c` is no longer rebound mid-function. Behaviour-preserving: the carried
object is identical to what the lookup returned (unique ids via `_conv_ids`, `key = str(id)`, no prune/insert between
the loops, the whole call under `status_lock` so no concurrent mutation), and the idle rows keep `c.ctx` as their
`used` figure exactly as before. Verified against the four modules that exercise `_convs_list` (below).

### N5 - NOTHING TO FIX (the tree is right; the slip is in a published commit message)
The save-tuning classification commit (1110149ad) says "694 switches"; the scan reads 690 distinct engine reads. The
review independently reproduced the scan (985 read sites, 690 distinct, unclassified empty, neither list stale, no
overlap) and states "the code and the test are right." The slip is in an old commit message, which the report already
discloses; rewriting published history is not appropriate for a fix run, and there is no code or test change to make.
Left as the review left it. (`test_repeatable_switches` re-run here: 5 OK - the 690-read scan is unchanged; my fixes add
no engine env read.)

### N6 - NOTHING TO FIX (the disclosed house state; this report joins it)
`test_repo_tidy` is red at HEAD by design: it flags the tracked task artefacts (`REPORT-int-135d.md`,
`REVIEW-RESULT.md`) until the next merge drops them (int-135c's 033d5b203 precedent). This is the disclosed house state,
not a defect - removing the reports now would be wrong (they stay for the house process). This FIX-REPORT.md joins the
tracked-fail set exactly as the review predicted ("and will on this file too"): it is force-added past the shared
`info/exclude` that names it (line 43), the house way. Confirmed: `test_repo_tidy` fails only on
`['REPORT-int-135d.md', 'REVIEW-RESULT.md']` (and this file once committed) - one test method, so still a single
failure in the tools suite. No code changed.

## Verification (CPU-only, no GPU; one module at a time; `CUDA_VISIBLE_DEVICES` empty)

### Engine syntax checks (the fixes are source-only; no build, no run)
- `generate.cpp` `-fsyntax-only` clean (g++ -std=c++20, the CUDA 13.1 includes, the build's own defines) after H1 and
  after N2 - the only diagnostic the known pre-existing unused-`w` warning (generate.cpp:18258/18259), which the
  review's build log already carries.
- `session_dir.cpp` `-fsyntax-only` clean on the POSIX arm (zero diagnostics); the Windows arm's shape compile-checked
  against a `localtime_s` stub with the MSVC declaration's argument order (`scratch/fix-h2-win-arm.cpp`, syntax-only).
- `tools/win_syntax_check.py` and the Windows CI were NOT run here (no clang 18+ and no xwin splat dir on this host) -
  they ride the manager's list below, as the review requires before the next push to main/saguaro/dev.

### The plan's two suites (full, CPU-only, one at a time)
- **serve** - `python -m unittest discover -s serve -p "test_*.py" -t .`: **Ran 1795, FAILED (errors=2, skipped=24)**,
  3939 s. The review's baseline was "Ran 1795, OK (skipped=24)". The 2 errors are both `subprocess.TimeoutExpired` on
  a `p.wait(15)` - wall-clock timeouts on spawned `wrapper.py` subprocesses on a host at load average 46 (the suite ran
  at ~10% CPU, 3.8x the review's wall time): `test_load_crash.RealCrash.test_a_direct_start_stands_with_the_crash_page`
  and `test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config`. Neither touches my
  changes. Both modules re-run in isolation pass: **test_load_crash 18 OK, test_starting 24 OK**. Effective state: OK
  (skipped=24), matching the review once the loaded host is accounted for.
- **tools** - `python -m unittest discover -s tools -p "test_*.py"`: **Ran 2491, FAILED (failures=4, errors=1,
  skipped=22)**, 563 s. The review's baseline was "Ran 2491, 1 failure (skipped=22)" (the single failure =
  test_repo_tidy). The disclosed failure: `test_repo_tidy.test_no_task_files_tracked` on the tracked
  `REPORT-int-135d.md` + `REVIEW-RESULT.md` (N6). The 4 load-flakes are all timing/interactive tests: three
  `test_setup_tui.Screen` (Ctrl-C / "the server answers" / ready-line timing - 1 ERROR + 2 FAIL) and one
  `test_p40_sweep_disk.SweepDiskTest.test_ctrl_c_trap_removes_every_session_folder` (FAIL). None touches my changes.
  Both modules re-run in isolation pass: **test_setup_tui 25 OK, test_p40_sweep_disk 13 OK**. Effective state: OK except
  the disclosed test_repo_tidy, matching the review. (Note: a "FAIL:" line in the tools log at the `ds4_w4a8_kl` output
  is that card script's verdict for a floor-case - it correctly prints PASS/CHECK/FAIL for three floor values and the
  test passed; it is script stdout, not a unittest failure.)

### Targeted modules (fast, direct - the ones my changes touch)
- N4 (`_convs_list`): **serve.test_conversations 36 OK, serve.test_dashboard 102 OK** (the Monitor-rows regression
  guard), **serve.test_priority 101 OK, serve.test_read_rate 35 OK** (the two that call `_convs_list` directly).
- N1 (CHANGELOG): **tools.test_docs_new_engines 7 OK**.
- engine env-read scan: **tools.test_repeatable_switches 5 OK** (690 distinct reads unchanged - my fixes add no env read).
- H1/N2 (generate.cpp marker pins): the full serve suite ran `serve/test_batch_admit_fallback` (which pins the merged
  generate.cpp's marker strings) - it passed (not among the 2 errors).
- Flake confirmations: serve.test_load_crash 18 OK, serve.test_starting 24 OK, tools.test_setup_tui 25 OK,
  tools.test_p40_sweep_disk 13 OK. tools.test_repo_tidy FAIL (the disclosed N6 state).

The C++ unit-test modules (turn_save_test, session_dir_test, session_log_test, park_release_test, eidle_park_test,
slot_takeover_test, host_pressure_test, ple_auto_test) were NOT run: the plan names no C++ module and the build
configures tests off; their sources compile clean into the verified engine build and their branches' results are in
REPORT-int-135d.md. They ride the manager's list (a tests-on build tree).

## GPU tests left to the manager
REPORT-int-135d.md's consolidated list stands (items 1-4: every branch's card runs; the real HIP build /
`hip_syntax_check.py`; the C++ unit modules under a tests-on build; the engine binary itself, built never run). The
review's two additions stand, and one rebuild note:

1. **H1's card-run re-verification before `SAGUARO_SLOT_TAKEOVER`'s default flip** - a QUIT/stdin-close with a queued
   handoff (budget 1, two simultaneous take-ins) must answer every BADM and land (or serially run) every take-in before
   the exit save. The CPU test covers only the pure policy (`slot_takeover_test`), never the tick's thread logic - that
   gap is where H1 lived, so the card run is the proof.
2. **H2's fix through `tools/win_syntax_check.py` (or the Windows CI)** before the next push to main/saguaro/dev (not
   run here - no clang 18+/xwin splat on this host).
3. **A full CUDA sm_75 build of the fixed tree** - the engine binary was built at the review's HEAD, not rebuilt here
   (the fixes are source-only and `-fsyntax-only` clean on every changed file); the manager's build step covers the
   merged tree.

## Disclosures
- **No GPU run of any kind**: no CUDA/HIP test binary, no engine run, no nvidia-smi. The engine was not built or run
  here (source-only fixes, `-fsyntax-only` checked). Every test ran with `CUDA_VISIBLE_DEVICES` empty. The suites' own
  tempfile/subprocess use under /tmp is the tests' implementation (as in the review's runs), not a path I wrote to.
- **Stayed inside the worktree**: relative paths only; nothing outside it read, listed or written. Temp files and logs
  under `scratch/fix-int135d/` only (`serve-suite.log`, `tools-suite.log`, `fix-h2-win-arm.cpp`, `fix-*-syntax.err`,
  `fix-n2-msg.txt`).
- **Named-path commits** (`git add` of the changed files only, never `-A`), **no attribution lines** (no Co-Authored-By
  / Claude-Session / Assisted-by). One commit per fix (H1 c78404327, H2 f8ba41a2a, N1 8df3c73e7, N2 ca83f3017,
  N4 adf0cb6a0) plus this report. The N2 commit was amended once to repair a message-only slip (a word eaten by a shell
  backtick substitution in the first message); no code change in the amend.
- **This report is force-added** past the shared `info/exclude` that names it (line 43), the house way - the review's
  REVIEW-RESULT.md and REPORT-int-135d.md did the same. `test_repo_tidy` reads it, with those two, as a tracked-fail
  until the next merge drops all three (int-135c's 033d5b203 precedent).
- The PLAN (PLAN-int-135d.md) left uncommitted.
- The host was under heavy load (load average 46-57) for this run; the suite timings and the load-flakes above are a
  consequence. Every flaked module was re-run in isolation and passes, so the suites' effective state matches the
  review's baseline.