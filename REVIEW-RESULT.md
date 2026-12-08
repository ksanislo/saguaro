# REVIEW-RESULT gate-read-stall - MERGE-WITH-NITS

Read-only review per REVIEW-BRIEF.md over `ec20e9978..HEAD` (270 commits); this file the one write (the
house way - the shared info/exclude names it, force-added at commit; test_repo_tidy reads it with
REPORT-int-135e.md and REPORT-gate-read-stall.md as tracked-fails until the next merge drops them, the
93a436141 / de15649af pattern). Scope note first: the first 264 commits (ec20e9978..de15649af) are the
round reviewed in the REVIEW-RESULT.md that sits at de15649af (MERGE-WITH-NITS) - those commits are
unchanged ancestors (history verified linear; `git diff --stat de15649af..HEAD` is exactly the ten
files below), so that verdict stands for them and is not re-litigated here. This review checks the
round's own work - the six commits de15649af..HEAD (5172c5b1f the base tip's cherry-pick, e4e8e757f
the engine, 63442cfb3 the gate's label test, 0cf0296e5 the docs + guard lists, c5ee6ab20 the CHANGELOG,
00801cfe8 the report; 10 files, +442/-17) against PLAN-gate-read-stall.md and REPORT-gate-read-stall.md,
plus the brief's cross-cutting checks over the whole diff. Verdict: MERGE-WITH-NITS - no correctness
bug found; two LOW nits (one a report-accuracy slip, one a downstream parser that degrades gracefully)
and the disclosed default-on risk, all not owed before merge; the on-silicon verification is the
manager's card list (section 5). No GPU of any kind was touched by this review.

## 1. The round's work, checked with file:line

1. **5172c5b1f (the gate's workload fix, cherry-picked from d047c29e0).** The plan names d047c29e0 as
   the fix that made the ~90K read workload; the cherry-pick is faithful - identical before/after blob
   hashes (076175bcb..9425c946d) against the original commit, verified via git. The one line
   (tools/card_tests/stall_gate_run.py:69) is correct: `need_chars * scale` is a float (scale =
   target/n), `str * float` raises TypeError; `int(x) // len(_FILLER) + 1` repetitions always cover
   the `[: int(x)]` slice (floor(x/L)+1 times L exceeds x). The plan's TODO (1) evidence line is
   thereby carried into this tree.
2. **e4e8e757f (the fix: read-beside + the detector's read labels).** The choice is the pure header
   function `control_read_beside` (engines/qfn/include/strata/program/batch_read.hpp:123-127): off
   when the switch is =0, on the pipelined groups (their own read-beside applies), for a picture, with
   nothing decoding, or beside a concurrent-read blocker (`conc_off`). The wiring in read_part:
   - the blockers are hoisted into `conc_off` (generate.cpp:24853-24869), shared by
     SAGUARO_PIPED_CONCURRENT and the new switch. Verified side-effect-free to compute unconditionally
     (the old code skipped it when SAGUARO_PIPED_CONCURRENT was unset): env reads, `o.pcie_mode`,
     `prefill_src != srcp`, `o.expert_cache_remote`, `src.stages_blobs()` (a const getter,
     expert_source.hpp:1015), and `concurrent_read_off` - which returns string literals only
     (batch_read.hpp:45-55), so the stored pointer cannot dangle. `pr_conc`'s logic is equivalent:
     same env gate, same "is off beside %s" warning under the same condition (generate.cpp:24870-24878).
   - `conc_beside` (generate.cpp:24894-24895) gates the concurrent block for the single card too
     (`:24896`). The block returns on every path - fail `:25135`/`:25173`, yield `:25192`, success
     `:25195` - so there is no fall-through into the piecewise read (no double-read).
   - Inside the block the single-card shape: the doorbell-serving section is piped-only
     (generate.cpp:24975 - one card has no doorbells; with conc_beside false the block is only
     reachable piped, so `piped && !stage_serving` is the old `!stage_serving` - behaviour identical);
     the log line counts the slots' produced rows via `slot_rows` (generate.cpp:25027, serve-thread
     reads of `bs[].produced` - no concurrent writer: admission is gated by `in_prompt_read`,
     generate.cpp:17058) and tags it `read beside` (generate.cpp:25154-25158); the main loop runs
     `batch_step()` rather than `pump(true)` when not piped (generate.cpp:25092).
   - `batch_step`'s semantics fit the call site: it returns true when there is no window to run
     (generate.cpp:17047, `S == 0`) and false only on a real error, so `pump_ok` never goes false on
     an idle batch; it resets the detector's gap per window (generate.cpp:17118); and it honours
     `in_prompt_read` throughout (lazy landing :16983, elastic idle :16990, slot yarn :16997/:17002,
     the adaptive job :17058, the adapt round :17130) - the same guards the piecewise decode budget
     already relies on when it runs batch_step between pieces with `in_prompt_read = true`
     (generate.cpp:25320-25324). The reader thread's `run` is the same elastic piece loop the
     piped-concurrent reader already runs (P124e, generate.cpp:24695, :25051-25057); `pipe_drain` /
     `pipe_inflight` are no-ops when not piped (`pg` is sized 0, generate.cpp:17473, :18285-18290,
     :17483); `apply_pending(false)` is a no-op with `pending` empty (the tier drained before the read,
     generate.cpp:25336-25344); the PLE table is locked by design (generate.cpp:24838-24840).
   - The detector (TODO 3): the whole read is wrapped `a prompt read` (generate.cpp:25265-25268), each
     piece `a prompt read's piece` with the guard ending at the piece so the decode budget below
     (which runs windows that would reset the gap) cannot hide a held piece (generate.cpp:25272-25276),
     and the concurrent block's loop checks each iteration `a prompt read beside the slots`
     (generate.cpp:25085-25090). The detector's contract is unchanged (generate.cpp:509-544): one line
     per stall, the first wrapped operation whose exit leaves the gap over the bar while slots decode -
     the read is now one of the wrapped operations, so the 1.3.5 mislabel ('turn save capture' named
     after the read, generate.cpp:12204) is gone.
   - The driver-side claims check out: the solo-vs-slot choice refuses solo while a slot is busy
     (serve/qfn_engine.py:2211, `alone = not any(self.slot_busy) and self.waiting == 0`), the gave-way
     line (serve/qfn_engine.py:2273), the engine's promotion (`moved_to`, generate.cpp:27792; the serve
     line "(the first token only: batch slot %d writes the rest)", generate.cpp:27857-27859), the
     BGEN -> GEN 1 continuation (generate.cpp:22563-22581) and `sa.piped` needing `--batch-groups > 1`
     (generate.cpp:14490). The report's sufficiency argument holds: a slot cannot START decoding
     mid-read on one card (admission is gated by `in_prompt_read`, generate.cpp:17058, and the serve
     thread - the only admit path - is inside the read), so evaluating `batch_on()` at the read's
     start is sufficient; and a read that starts with nothing decoding stops nobody (the piecewise
     read's between-piece budgets re-check `batch_on()`, generate.cpp:25317-25323).
   - The change is in the engine's shared single-card path - no CUDA/HIP/Metal kernel, no backend
     `#ifdef` - so it applies to CUDA (Paul/P40), HIP (mortar/gfx1201) and every other backend alike,
     as the plan's TODO (2) requires ("on every backend").
3. **63442cfb3 (the label test).** tools/card_tests/test_stall_gate.py's `TestReadLabels` (:77-119)
   feeds the gate's parser mock engine-log lines carrying the engine's three new phase markers and
   pins: each parses (ms + step verbatim), and on the mortar shape the verdict and report name the
   READ as the holder, not 'turn save capture' (:88-105), with the concurrent marker named the same
   way (:107-113). The gate's bar and verdict logic are untouched - STALL_RE captures any free-text
   step (tools/card_tests/stall_gate.py:46) - so the test pins the label end to end on the gate side.
   The engine-side literals are identical to the tested strings (generate.cpp:25090, :25266, :25274 -
   verified by reading; there is no shared constant between the C++ engine and the Python test, so a
   future rename of the engine's literals would not fail this test - inherent to mock-line tests,
   noted as INFO below).
4. **0cf0296e5 (docs + guard lists).** The docs/SETTINGS.md:2339 row is complete (default, what it
   does, the blockers, the picture and nothing-decoding cases, the detector's labels, `0`); it sits
   beside SAGUARO_SLOT_KEEP as the report says. tools/test_settings_doc.py:100 adds it to
   ENGINE_CHECKED (the list ties a user-facing engine setting to its C++ read and its docs row -
   the module passes, 5 tests). tools/test_repeatable_switches.py:64-65 classifies it REVIEW (inert):
   verified correct - --repeatable refuses `--batch > 0` and pins batch 0
   (engines/qfn/include/strata/program/repeatable.hpp:47, :71-72), so no slot exists, `batch_on()` is
   false and `control_read_beside` returns false; the same shape as the entries beside it. (The new
   `read_beside` lambda does not read `repeatable()` the way the pre-existing SAGUARO_BATCH_READS
   forces itself off, generate.cpp:20396 - not needed, the batch-0 pin makes it inert, and the REVIEW
   entry documents exactly that reasoning.) The scanner sees the getenv in generate.cpp (the module
   passes, 5 tests, which enforce the classified/unclassified/stale checks).
5. **c5ee6ab20 (CHANGELOG).** The 1.3.5 line (CHANGELOG.md:51) is accurate against the code and sits
   beside the stall detector's line and the GLM read-beside precedent as the report says;
   tools/test_docs_new_engines.py passes (7 tests).
6. **00801cfe8 (the report).** REPORT-gate-read-stall.md is tracked (force-added past the shared
   info/exclude that names it - line 869 per the report; the gitdir is shared with /data/llm/maya,
   queried only through git, never read - the same disclosure the previous rounds make). The PLAN
   (exclude line 868, verified via git check-ignore) is left uncommitted, as the plan's "never commit
   REPORT/PLAN files" + the house pattern require (the report is the exception the house commits; the
   consequence - test_repo_tidy red until the next merge - is disclosed and matches the git state:
   REPORT-int-135e.md, REVIEW-RESULT.md and REPORT-gate-read-stall.md are all tracked, verified via
   git ls-files).

## 2. The brief's checks

1. **Correctness bugs: none found.** The points a reviewer would probe, each verified: the hoisted
   `conc_off`'s pointer is a string literal (batch_read.hpp:45-55, no dangling); the hoist's extra
   computation when SAGUARO_PIPED_CONCURRENT is unset is side-effect-free (section 1.2 above); the
   concurrent block cannot fall through into the piecewise read (every path returns, generate.cpp:25135,
   :25173, :25192, :25195); `batch_step`'s true/false semantics cannot latch `pump_ok` false on an idle
   batch (generate.cpp:17047) and a real failure still reaches the fatal path (generate.cpp:25132-25136);
   the piece guard ends before the decode budget so a held piece cannot be hidden (generate.cpp:25272-25276);
   the `slot_rows` reads race nothing (admission gated by `in_prompt_read`, generate.cpp:17058); the
   log line's `(%s, to ...)` format emits the byte-identical old line when piped (generate.cpp:25154-25158).
   The one-line gate fix (5172c5b1f) is correct (section 1.1).
2. **Feature OFF (SAGUARO_READ_BESIDE=0): the read path is byte-identical.** With conc_beside false the
   block's entry condition reduces to the original (generate.cpp:24896), and inside it `piped` is true
   on every reachable path, so: `piped && !stage_serving` is the old `!stage_serving` (:24975),
   `rows0`/`rows_now` are `pipe_rows` (:25030, :25153), the main loop runs `pump(true)` (:25092), and
   the log line prints "concurrent" exactly as before (:25158). `pr_conc`'s logic and warning are
   equivalent (:24870-24878). The one observable difference when the switch is off is the stall
   detector's labelling - the whole-read/piece wraps (:25265-25276) and the concurrent loop's check
   (:25090) run on every path - which is the plan's TODO (3), intended unconditionally (the plan asks
   for it as a separate fix, not gated by the new switch), and only says a line where a stall actually
   exists, now naming the read. That is the fix working, not a regression.
3. **Locks, threads, stdout: clean.** No nested acquire of a non-reentrant lock: the reader thread's
   `in_mu` lock_guard (generate.cpp:25066) is standalone (acquire-then-notify for the loop's `in_cv`
   wait); the serve loop's BSTOP handling calls `adm_bstop` under `in_mu` (:25109-25118) and
   `adm_bstop` takes no lock (atomics and `bs[].stop` only - verified); the `bell_mu`/`bells` machinery
   is piped-only and the single-card path never touches it (the section is now gated `piped &&`,
   generate.cpp:24975). Threads: the reader thread is the proven piped mechanism (P124e), the blockers
   keep it off where a free, a doorbell call or a recycling source would take the driver's lock
   (generate.cpp:24845-24850), and the adaptive tier stands still during the read (generate.cpp:17058,
   :17130, drained before the read at :25336-25344). The new shape on one card - two host threads
   launching on one device - is the disclosed risk (section 3, INFO 4); the card A/B is the check.
   stdout: the reader thread's print path is the same one the piped path already runs from its reader
   thread; `batch_step`'s stdout prints stay on the serve thread as before; the new "read beside" line
   is a stderr fprintf on the serve thread after the join (generate.cpp:25154-25162).
4. **The generated-file rule: moot, satisfied.** The diff touches neither serve/qfn_engine.py nor
   serve/server.py (the ten-file diffstat, verified). The report's disclosure is accurate: commit
   3b064de7d deleted the generator (tools/saguaro/extract_qfn_engine.py - its last commit, verified
   via git log) and engines/qfn/serve, and serve/qfn_engine.py:3 states "This file is the source: edit
   it directly" - so the task context's "edit engines/qfn/serve/server.py and run the generator"
   instruction is stale for this tree, and the report says so (section 7 of the report). The fix is
   engine-side (generate.cpp), which is the right layer per the report's argument (section 1.2 above).
5. **Tests exercise the change: yes for the choice and the label, with the integration inherently
   card-side.** The choice: batch_read_test.cpp's six new CHECKs (engines/qfn/tests/program/
   batch_read_test.cpp:109-116) cover every branch of `control_read_beside` - compiled and run here
   CPU-only, `batch_read_test: ok`. The label: TestReadLabels pins the gate's reading of the three
   markers end to end on mock lines (section 1.3). What no off-card test can do is drive the
   concurrent block itself (it needs the engine and a card) - the report discloses exactly that
   (sections 6, 9) and the gate re-run + A/B are the integration check. The stall_watch_test guard
   (the detector header, unchanged) was re-run here from source: `all passed`.
6. **No paths outside the repo, no secrets: clean.** The diff's path-like strings are the report's
   prose (the evidence logs at /data/llm/logs/... and the shared gitdir's exclude - both disclosures,
   neither a code path); no keys, tokens or credentials anywhere in the six commits (grepped). The
   evidence logs themselves are outside the worktree and were not read by this review either (the run
   rule); the report's section 0/section 7 disclosures about them are accurate.

## 3. Findings by severity

**N1 (LOW, not owed) - the report overstates one test's coverage.** REPORT-gate-read-stall.md section
6 lists `serve/test_qfn_engine_stats.py` as covering "the log-line change: the `THREAD` regex matches
both `concurrent` and `read beside`". The module passes (re-run here, 5 tests OK) and the regex does
match both tags - `serve/engine_stats.py:156-157`'s `\(.*?to ` captures neither tag - but the module's
mock log (serve/test_qfn_engine_stats.py:125-127) pins only the "(concurrent, ...)" THREAD line and
the SAGUARO_SLOT_ADMIT_MULTI "admissions read beside" lines (a different regex, engine_stats.py:159);
there is no mock line carrying the new "(read beside, to ...)" THREAD tag, so nothing pins the new tag
end to end. The tag is a cosmetic log label (the stats counters do not read it) and I verified the
match by reading the regex - but the report's table entry claims more than the test proves. Suggested
follow-up (not owed): one mock line in that module.

**N2 (LOW, not owed) - check_monitor does not capture the new tag's figures.** The engine's new line
tags the read `(read beside, to q of n)` (generate.cpp:25154-25158); tools/saguaro/check_monitor.py's
THREAD_RE (:47-48) has the tag group as the literal `(concurrent, to (\d+) of (\d+))`, optional. On a
read-beside line the regex still matches (the required part carries tokens and ms) and the monitor
degrades gracefully - `target` is Optional (check_monitor.py:61) and guarded (:153), no crash - but
the "to q of n" progress figure is lost for read-beside reads. Neither the plan nor the report claims
check_monitor coverage (grepped), and the regex is pre-existing, so this is a follow-up, not a defect
of the round: extend the optional group to `(?:concurrent|read beside)` when convenient.

**N3 (INFO) - a pre-existing fatal message now also covers the single-card path.**
generate.cpp:25132-25136's `e = "a pipelined batch window failed"` is unchanged by the diff, but the
new path makes it reachable from a single-card `batch_step` failure (pump_ok from :25092), where
"pipelined" is inaccurate. Cosmetic, on a rare fatal path (the window failure already ends the run);
no action owed.

**INFO 1 - the evidence logs were not read, and could not be.** The plan points at
/data/llm/logs/stall-watch/gate-20261208/{mortar,paul}/ - outside the worktree, unreadable under the
run rule (this review did not read them either). The report's section 0 discloses this correctly and
builds its explanations on the plan's own quoted lines plus the code, marking every inference; the
code-side claims all verified (section 1 above). Paul's :681 (113,306 ms) is honestly left OPEN with
the candidates named at file:line - the failed turn save arms a whole recapture
(session_log.cpp:583, session_dir.cpp:710-711; the serve-thread capture is the known stall source,
generate.cpp:12189-12197, with SAGUARO_TURN_SAVE_QUIET at :12197), the handoff copies are wrapped
(generate.cpp:16722, :15468, :16825), and the manager's re-run with the new labels settles which -
the plan's TODO (1) is met as far as the worktree's evidence allows, and TODO (3) is what makes the
re-run decisive.

**INFO 2 - the label test pins the gate side, not the engine's literals.** TestReadLabels and the
engine share no constant: the test's three strings (test_stall_gate.py:83) equal the engine's literals
(generate.cpp:25090, :25266, :25274) today - verified by reading - but a future engine-side rename
would not fail any test. Inherent to mock-line tests off-card; the gate re-run's log is what would
show a drift.

**INFO 3 - default-on risk, disclosed and managed.** SAGUARO_READ_BESIDE defaults on, putting the new
single-card concurrent-read path into every single-card default (report sections 2, 7). The mechanism
is the pipelined groups' proven one, the blockers are respected (verified, section 2.3), `=0` restores
the piecewise read everywhere (verified, section 2.2), and the plan's structure - the gate must pass
without an env, the manager re-runs - makes default-on the intended shape. The card A/B (report
section 9.3) is the verification; this review cannot do more off-card.

**INFO 4 - the single-card shape is new on silicon.** The piped path proves the read-beside mechanism
with the read and the windows on different cards/groups; on one card the reader thread and the serve
thread's batch_step both launch on CUDA0 (the "read slows to share" trade). The code is consistent
(own streams, the PLE table locked, the lent experts computed on the CPU as between pieces, the tier
still - generate.cpp:24836-24850), and the report says plainly that token-identity is a design claim
until the card A/B (section 7). Rightly deferred to the manager, not a merge blocker.

**INFO 5 - the plan's server.py/generator reference is stale for this tree.** Verified: 3b064de7d
deleted the generator and engines/qfn/serve; serve/qfn_engine.py is its own source (:3). The report's
disclosure (section 7) is accurate, and the diff touches neither file, so the generated-file rule is
satisfied vacuously.

## 4. Tests run (CPU-only, one at a time, CUDA_VISIBLE_DEVICES empty) and results

| check | result |
|---|---|
| `batch_read_test` (rebuilt from source, g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread) | `batch_read_test: ok` - matches the report |
| `stall_watch_test` (rebuilt from source, the detector header guard) | `stall_watch_test: all passed` - matches the report |
| `tools/card_tests/test_stall_gate.py` (the label) | `Ran 29 tests ... OK` - matches the report (26 + the 3 new) |
| `tools/test_settings_doc.py` (ENGINE_CHECKED) | `Ran 5 tests ... OK` - matches the report |
| `tools/test_repeatable_switches.py` (the REVIEW classification) | `Ran 5 tests ... OK` - matches the report |
| `serve/test_qfn_engine_stats.py` (the THREAD regex module) | `Ran 5 tests ... OK` - matches the report (coverage caveat: N1) |
| `tools/test_docs_new_engines.py` (the CHANGELOG) | `Ran 7 tests ... OK` - matches the report |
| `generate.cpp -fsyntax-only` (g++ -std=c++20 -Wall -Wextra -DSTRATA_VERSION, the CUDA includes) | rc 0, zero errors; the only two warnings the known pre-existing unused `w` (generate.cpp:18259) and `p2p_ok` (:11179) - both outside the diff's hunks (all >= :24848), matching the report's claim exactly |

Not run, disclosed: the full `tools` (117 files) and `serve` (1795 tests) suites - the report discloses
the same, and the tools/ changes are two additive list entries (both their modules green above) with no
shared tools code changed; they ride the manager/CI. `test_repo_tidy` not run (not plan-named); the
report's red-state claim is consistent with the git state verified here (the three tracked report files,
section 1.6). No engine binary was built or run, no GPU touched.

## 5. GPU tests left to the manager (from the report's section 9, verified sensible)

1. The stall gate re-runs with this tree's engine: mortar (gfx1201) `SLOTS=4` and Paul (P40) `SLOTS=2`,
   `tools/card_tests/stall_gate.sh` - confirming the read-beside path is taken (the engine's
   `read N tokens on a thread of its own ... (read beside, ...)` line), the worst all-slot gap is under
   the gate, and any remaining gap's detector line names the real holder (settling open questions 1-2,
   section 3 INFO 1).
2. The builds - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend, since the fix is in the
   shared single-card path (syntax-checked here, never compiled into a binary or run).
3. The same-tokens A/B - `SAGUARO_READ_BESIDE=1` vs `=0` on a card: identical tokens, and the
   throughput trade (the read slows to share; the slots no longer stop).
4. The C++ unit modules under a tests-on build - `batch_read_test` and `stall_watch_test` compile and
   pass CPU-only here; a tests-on build runs them in place.
5. The full `tools` and `serve` suites in CI, and `test_repo_tidy` green once the next merge drops the
   tracked report files.

## 6. Hygiene

Single author across all six commits (verified); no Co-Authored-By / Claude-Session / Assisted-by
trailers (the one trailer, 5172c5b1f's "(cherry picked from commit d047c29e0...)", is standard git
metadata naming the plan's own workload fix); every commit named-path, the file lists matching the
report's table exactly (verified per commit); the report tracked (force-added, the house way), the PLAN
untracked and ignored (shared exclude line 868, via git check-ignore); no secrets; no outside-repo
code paths (section 2.6). This review wrote only this file and scratch/ (the two test binaries, the
syntax-check log - scratch/ is gitignored); nothing else was edited or committed, and no GPU, engine
build, engine run or nvidia-smi was touched.