# FIX-REPORT gate-read-stall - the review-fix round over REVIEW-RESULT.md (42037f5bc)

REVIEW-RESULT.md's verdict is MERGE-WITH-NITS: no correctness bug found, no FIX-FIRST finding. This run
therefore fixed the two LOW nits that are cheap (N1, N2 - one commit each, below) and leaves the rest
with the reasons here, finding by finding. Nothing of the engine was touched: the two commits are one
test-module line + assertions and one downstream regex + its test. No GPU of any kind was run (no CUDA/HIP
test binary, no engine build or run, no nvidia-smi): the cards serve other work; both test modules are
pure-Python CPU-only, run one at a time with CUDA_VISIBLE_DEVICES empty. Nothing outside the worktree was
read, listed or written; temp files and the two test logs are under scratch/fix-gate-read-stall/ (gitignored).

## The findings -> what changed or why not

**No FIX-FIRST finding.** The review found no correctness bug (its section 2 lists every probe it made with
file:line - the hoisted conc_off's string-literal pointer, the side-effect-free hoist, the concurrent block's
return-on-every-path, batch_step's semantics, the piece guard's placement, the slot_rows read's freedom from
race, the feature-OFF byte-identity, the locks/threads/stdout checks, the generated-file rule moot, the
driver-side claims). There is nothing blocking to fix, and the merge verdict stands for the round's six
commits (de15649af..HEAD) exactly as the review left them.

**N1 (LOW) - FIXED (481f3bc4a).** The review: the report's section 6 lists serve/test_qfn_engine_stats.py as
covering the log-line change, but its mock log pins only the "(concurrent, ...)" THREAD line and the
SAGUARO_SLOT_ADMIT_MULTI "admissions read beside" lines (a different regex, engine_stats.py:159); no mock
line carries the single-card path's new "(read beside, to ...)" tag (generate.cpp:25158), so nothing pinned
that tag end to end. The review's suggested follow-up - "one mock line in that module" - is done: the mock
log gains the engine's own line format (generate.cpp:25154-25162, %s = "read beside") after the concurrent
line, and the test now pins it end to end - the latest thread_read is the read-beside line's (tokens 3000,
to 3000, of 30000, slot_rows 8, slot_rows_s 1.6) and the counts carry both thread reads (thread_reads 2,
thread_read_tokens 6220 + 3000) beside the unchanged BESIDE counts. The module: Ran 5 tests, OK.

**N2 (LOW) - FIXED (565d65a60).** The review: check_monitor.py's THREAD_RE had the tag group as the literal
"(concurrent, to ...)"; a read-beside line still parses (target Optional, guarded, no crash) but loses the
"to q of n" progress figure. The optional group is now `(?:concurrent|read beside), to (\d+) of (\d+)`
(check_monitor.py:47-48) and the module docstring's line sketch names both tags. tools/test_check_monitor.py
gains test_the_read_beside_thread_line (a stamped "(read beside, to 2048 of 90000)" line parses as a thread
read with tokens 2048, ms 4000.0, target 2048); the existing fixture tests keep pinning the "(concurrent,
...)" tag (reads[1].target == 512), so both tags are pinned and the change is backward-compatible. The
module: Ran 16 tests, OK (the 15 before plus the new one).

**N3 (INFO) - not changed, as the review itself classifies it.** The pre-existing fatal message "a pipelined
batch window failed" (generate.cpp:25132-25136) is now also reachable from a single-card batch_step failure,
where "pipelined" is inaccurate. The review: "Cosmetic, on a rare fatal path (the window failure already
ends the run); no action owed." It is an INFO observation, not one of the round's two nits, and the fix
would mean editing engine source for a message on a path that already ends the run - an engine rebuild and
re-verification for zero functional gain, on a tree the review merged as-is. Left as the review left it.

**INFO 1 - not changeable here, by the run rule.** The evidence logs (/data/llm/logs/stall-watch/gate-20261208/
{mortar,paul}/) are outside the worktree; this run may not read, list or write any path outside it, and did
not. The review verified the report's section 0/section 7 disclosures about them are accurate and every
code-side claim (Paul's :681 113 s left honestly OPEN with the candidates named at file:line -
session_log.cpp:583, session_dir.cpp:710-711, generate.cpp:12189-12197, the handoff copies :16722/:15468/
:16825). What settles which candidate held is the manager's gate re-run with the detector's new read labels
(the manager's list below, item 1) - not a tree change.

**INFO 2 - not changed; inherent to the mock-line test, and the drift check is on-card.** TestReadLabels and
the engine share no constant: the test's three strings (test_stall_gate.py:83) equal the engine's literals
(generate.cpp:25090, :25266, :25274) today, but a future engine-side rename would fail no test. The only
off-card fix would be plumbing a shared constant across the C++/Python boundary - new infrastructure for a
test-hygiene gain the review itself calls inherent. The gate re-run's log is what would show a drift (the
manager's list, item 1: the engine must emit the markers for the gate to name the read).

**INFO 3 - not changed; the default-on risk is disclosed and managed by design.** SAGUARO_READ_BESIDE
defaults on, putting the new single-card concurrent-read path into every single-card default. The review
verified the mechanism is the pipelined groups' proven one, the blockers are respected, `=0` restores the
piecewise read everywhere (byte-identical, its section 2.2), and the plan's structure - the gate must pass
without an env, the manager re-runs - makes default-on the intended shape. The verification the review names
is the card A/B (its section 9.3 / the manager's list, item 3); no off-card action exists or is owed.

**INFO 4 - not changeable off-card.** The single-card shape - the reader thread and the serve thread's
batch_step both launching on CUDA0 - is new on silicon (the piped path proves the mechanism with the read and
the windows on different cards/groups). The code is consistent (own streams, the PLE table locked, the lent
experts computed on the CPU as between pieces, the tier still), and token-identity is a design claim until
the card A/B (the manager's list, item 3). Rightly deferred; this run touched no engine code.

**INFO 5 - nothing to fix; the reference is stale for this tree, and the disclosure is accurate.** The plan's
"edit engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py" does not apply here: 3b064de7d
deleted the generator and engines/qfn/serve, and serve/qfn_engine.py:3 states "This file is the source: edit
it directly" (the review verified both via git). The round's diff touched neither file, so the generated-file
rule is satisfied vacuously - and so is this run's: neither of its two commits touches serve/qfn_engine.py,
serve/server.py or any generated file.

**The PLAN's 12-08 addenda (CORRECTION 13:10, MANAGER FINDING 13:20, MANAGER 13:42) - noted, not this run's
scope.** These sections postdate the review (the manager's own 13:42 note says the review passed before they
were added), and they define a further fix round: (a) idle gaps are not stalls (detector + stall_gate.py,
unit test); (b) cap a beside read's chunk to ~1 s while >= 1 slot answers, labelled "prompt chunk beside"
(unit test); (c) drop the read-beside engine change unless (b) needs it; (d) the gate's test copy must write
nothing into the standard install (unit test); update the REPORT. They are new work items, not findings of
this review, and this run's brief is the review's FIX-FIRST findings and cheap nits - of which there were no
FIX-FIRST ones and two cheap ones, both fixed above. Two points the manager should see before dispatching
that round: (i) item (c) would revert work this review verified in depth as mergeable (the review's section
2: the choice, the wiring, the feature-OFF byte-identity, the locks/threads/stdout checks) - the CORRECTION's
evidence re-reading (3 of the 4 gaps were idle time; the real gap is the 16K chunk read) is new information
the review did not have, so the revert is the manager's call on that evidence, made explicitly; (ii) items
(a), (b) and (d) are engine/tool changes needing their own unit tests and the manager's on-card re-runs -
a round of its own, not a fold-in of a review-fix pass. REPORT-gate-read-stall.md is left as the review
found it (the addenda ask for its update; that update belongs to the round that lands (a)-(d)).

## Verification (CPU-only, one module at a time, CUDA_VISIBLE_DEVICES empty)

| module | result |
|---|---|
| `serve.test_qfn_engine_stats -v` (N1's module, the review's section 4 re-ran it too) | Ran 5 tests ... OK (scratch/fix-gate-read-stall/n1-test.log) |
| `tools.test_check_monitor -v` (N2's module, named by check_monitor.py's own docstring) | Ran 16 tests ... OK - the 15 before plus test_the_read_beside_thread_line (scratch/fix-gate-read-stall/n2-test.log) |

Not run: the full tools and serve suites (this round changes no shared code - one test module's mock line +
assertions, one tool regex + one test; the two modules above are the changed files' own), the C++ unit
modules (no engine code changed - batch_read_test and stall_watch_test were rebuilt and run by the review
and stand), test_repo_tidy (not plan-named; its red state over the tracked report files is the disclosed
house state and this report joins it until the next merge drops them, the 93a436141 / de15649af pattern).
No engine binary was built or run; no GPU touched.

## GPU tests left to the manager (the review's section 5, verified sensible; unchanged by this run)

1. The stall gate re-runs with this tree's engine: mortar (gfx1201) `SLOTS=4` and Paul (P40) `SLOTS=2`,
   `tools/card_tests/stall_gate.sh` - confirming the read-beside path is taken (the engine's
   `read N tokens on a thread of its own ... (read beside, ...)` line), the worst all-slot gap is under the
   gate, and any remaining gap's detector line names the real holder (settling the review's INFO 1 / Paul's
   :681).
2. The builds - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend, since the fix is in the shared
   single-card path (syntax-checked by the review, never compiled into a binary or run).
3. The same-tokens A/B - `SAGUARO_READ_BESIDE=1` vs `=0` on a card: identical tokens, and the throughput
   trade (the read slows to share; the slots no longer stop). This is also INFO 3/4's verification.
4. The C++ unit modules under a tests-on build - `batch_read_test` and `stall_watch_test` (compile and pass
   CPU-only per the review; a tests-on build runs them in place).
5. The full `tools` and `serve` suites in CI, and `test_repo_tidy` green once the next merge drops the
   tracked report files (REPORT-int-135e.md, REVIEW-RESULT.md, REPORT-gate-read-stall.md, and this one).

If the manager dispatches the PLAN's 13:42 round ((a)-(d) above), its own card list rides with it: the
detector's idle-gap unit test, the beside-chunk cap's unit test, the test-copy state-path unit test, and a
gate re-run proving the test copy writes nothing into the install's var/.

## Hygiene

Two fix commits, each named-path (serve/test_qfn_engine_stats.py; tools/saguaro/check_monitor.py +
tools/test_check_monitor.py), no attribution lines, no Co-Authored-By / Claude-Session / Assisted-by. This
report is force-added past the shared info/exclude that names FIX-REPORT.md (line 43 - the house way the
review and the round's report use); PLAN-gate-read-stall.md stays uncommitted (excluded, line 868). No
secrets; no outside-repo code paths (the path-like strings above are the review's and the plan's own prose).
Single author across both commits. No sub-agents, no git stash, no pkill -f / pgrep -f; relative paths only
(plus the sanctioned /opt/llm/saguaro/.venv/bin/python for the two CPU-only test modules).