# FIX-REPORT gate-read-stall - the fix round over REVIEW-RESULT.md (436599124, verdict FIX-FIRST)

REVIEW-RESULT.md's verdict is FIX-FIRST: the diff's own code is clean (the round's six commits are byte-unchanged
since the first review's MERGE-WITH-NITS at `42037f5bc`, and the review-fix round's three commits verify in full),
but the plan's amended fix-round items - the MANAGER's 13:42 note: "(a) idle gaps are not stalls (detector +
stall_gate.py, unit test); (b) cap a beside read chunk to ~1 s while >= 1 slot answers (label prompt chunk beside,
unit test); (c) drop the read-beside engine change unless (b) needs it; (d) item 5 (test copy writes nothing into
the install). Update REPORT" - were not in the diff, and per the manager's own 13:10/13:20 log findings the
release blocker was open at HEAD.  This run landed (a)-(d), updated the REPORT, and decided (c) explicitly.  Six
commits, each named-path, no attribution lines:

| commit | finding | what changed |
|---|---|---|
| `3fbae97cc` | 1 - the gate would still FAIL on false stalls ((a)) | the detector's idle-gap rule + stall_gate.py's contract + the unit test |
| `945e2e1dd` | 2 - the real 3.2 s gap unfixed ((b)) | the beside-chunk cap + the `prompt chunk beside` label + the unit test |
| `74c51589f` | 4 - (c) unresolved | the read-beside engine change dropped, with the docs / guard lists / CHANGELOG following the switch |
| `47dce0a22` | 3 - the next gate run would pollute the install ((d) / item 5) | the test copy's state paths + the refusal + the unit test |
| `1a7b879f7` | 4 - the REPORT not updated | REPORT-gate-read-stall.md rewritten for the fix round |
| (this file) | - | the finding-by-finding disposition |

Everything the review verified in sections 2-4 stays as it is.  No GPU of any kind was run (no CUDA/HIP test
binary, no engine build or run, no `nvidia-smi`): the cards serve other work; every test below is CPU-only, run
one at a time with `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19`.  Nothing outside the worktree was read,
listed or written; temp files and the test logs are under `scratch/fix-grs3/` (gitignored).

## The findings -> what changed

**Finding 1 (the gate would still FAIL on false stalls) - FIXED (`3fbae97cc`).**  The review: the detector counts
idle gaps as stalls - the gap is measured from the last completed window and never reset while the engine sits
idle, `sl.active` goes true at admit before the first window, and `stall_due` fires on `decoding && gap > bar`,
so the CORRECTION's three false positives (mortar `:291` 10,051 ms, Paul `:646` 55,871 ms, Paul `:681` 113,306 ms -
all between one answer's end and the next request's admission) still fail the gate; the plan's unit test did not
exist.  The fix: the gap anchor restarts at the admission that ends the engine's idle stretch -
`stall_watch.hpp`'s new pure rule `gap_anchor_after_admit(last_window, admitted_at, was_idle)`, applied by
`BatchStallWatch::answer_admitted` (which restarts the one-line latch with it: the pause ended the stall period,
so the next one is a new one and gets its line) at the four sites a slot goes active (the takeover's landing,
`generate.cpp:18539`, and the three admissions, `:20365`, `:20554`, `:21183`), reading `was_idle` from the
detector's own `decoding` predicate.  A gap now counts only while a slot has an answer in progress - the plan's
rule verbatim.  `stall_gate.py` counts the detector's lines, so it counts busy stretches only; its docstring
states the rule (the detector is the measurement; the gate inherits it - there is no second place the idle stretch
can enter the verdict).  Unit tests: `stall_watch_test.cpp`'s new cases pin the rule on the CORRECTION's own
numbers (the three pauses restart the anchor; a busy admission keeps the window's anchor; the restarted gap still
catches a real 60 s hold) - rebuilt and run, all passed; `test_stall_gate.py`'s new `TestIdleGap` pins the
pause-era log PASSing (no line) and a real gap after the pause still failing.  `Ran 31 tests ... OK`.

**Finding 2 (the real 3.2 s gap unfixed) - FIXED (`945e2e1dd`).**  The review: no "prompt chunk beside" anywhere,
the reader thread runs the read's own chunk sizing unchanged, the gfx12 16384-token chunk stands, the GLM
precedent is unported, the plan's unit test does not exist.  The fix, the GLM precedent's rule
(`SAGUARO_GLM_PREFILL_BESIDE`, `docs/SETTINGS.md:144`): `batch_read.hpp`'s pure `beside_chunk(chunk,
tokens_per_s, budget_ms = 1000, floor = 512)` - the chunk a read beside live slots takes is ~1 s at the host's
measured read rate, floored at 512 (`SAGUARO_GLM_PREFILL_MIN_CHUNKS`' figure), never above the chunk (a solo read
keeps the big chunk); unmeasured: the conservative 512 tok/s default, under the slowest rate the gate's hosts
measured (Paul's P40 ~767 tok/s).  `generate.cpp`'s piecewise read caps the piece while `batch_on()` - the cap
following the read's own measured rate piece by piece (the first piece at the conservative default; the rate
includes the between-piece decode budgets, so the estimate stays conservative); the planned grid and the piped
groups' pieces are not capped (the gate's hosts and the evidence are the single-card read).  The capped piece is
labelled `prompt chunk beside` - the manager's label (the 3.2 s gap's old label `slot grow or end` named the next
wrapped operation to exit, not the chunk).  Unit test: `batch_read_test.cpp`'s `beside_chunk` cases (mortar's 16K
at 5120 tok/s -> 5120; Paul's 8192 at 767 -> 767; unmeasured -> the floor; never above the chunk; a 500 ms budget
halving it) - rebuilt and run, ok; `test_stall_gate.py`'s `READ_LABELS` carries the fourth label.  The cap changes
the prompt's numerics beside live slots and slows the read - inherent to (b), as the GLM precedent's docs say and
the plan accepts ("the reader may slow"); disclosed in the REPORT.

**Finding 3 (the next gate run would write into the production install) - FIXED (`47dce0a22`).**  The review:
`cardrun.test_config` rewrites only api_key/port/log/`--session-dir`/SLOT_ENV/exe, never `expert_profile_save`
(the leaking key, `serve/qfn_engine.py:4043-4046` -> `--expert-profile-save`) or any other state path, and nothing
refuses a copy that still points under the install's `var/`; the plan's unit test does not exist.  The fix, in the
shared helper so every card tool inherits it (the review's observation 4): `test_config`'s rewrite set grows - the
`expert_profile_save` key and the `--expert-profile-save` argument move under the out folder, and so does every
learned-state file env (`STATE_ENV`: `SAGUARO_GLM_USAGE`, `SAGUARO_GLM_CPU_CAL`, `SAGUARO_HY4_Q4X_FILE`,
`SAGUARO_HY4_ROUTE_FILE`, `SAGUARO_HY4_DRAFT_FILE`, `SAGUARO_HY4_HOT_FILE`, `SAGUARO_IK2_DRAFT_FILE`,
`SAGUARO_IK2_LT_STORE` - the files the engines WRITE, verified against `serve/server.py`'s `child_env` and the
GLM/Hy4/IK2 sources) - and `install_state_refusal(tc, live, out_dir)` refuses the start (`ValueError` from
`test_config`) when any state path in the copy still points under the install's `var/` (`ROOT/var`,
`serve/server.py:99`'s `VAR_DIR`) or under any folder the live config names its own state in; the copy's own out
folder is exempt.  `stall_gate_run.py` catches the refusal, says the reason and returns 2 BEFORE the server is
started.  Unit test (the plan's: "a config with each such key -> the copy has none left under the install"),
beside `test_card_checks.py`'s `test_config` pins as the review's observation 4 asks:
`test_every_state_key_moves_under_out` (a config carrying every state slot comes back with none under
`ROOT/var`, each under `scratch/out`), plus the two refusal cases (a state path left under the install's `var/`;
a path in a folder the live config names its state in).  `Ran 60 tests ... OK` (the 57 before plus three).
Disclosed residue: `serve/server.py`'s own `VAR_DIR` writes (`ik2_draft_ids`, `ik2_lt_store` - the ik2 family's
measured-state files, written by the SERVER process, not named by the config) are outside (d)'s scope; the gate's
family (QFN) does not reach them, and item 5 is about the config copy's state paths.

**Finding 4 ((c) unresolved, and the REPORT not updated) - DECIDED and FIXED (`74c51589f`, `1a7b879f7`).**  The
review: (c) - "drop the read-beside engine change unless (b) needs it" - is a decision on the CORRECTION's
evidence that only the manager can make; the REPORT is unchanged since `00801cfe8` and still presents the
read-beside fix as the gate fix.  This run is unattended, so the decision was made here under the manager's own
13:42 rule, and is stated in full so the manager can reverse it: **(b) does not need the read-beside change, so
it is dropped.**  The CORRECTION's evidence shows the read ALREADY went beside on both gate hosts in the 1.3.5
base (the piecewise read's between-chunk decode: "the read already went beside"; mortar's slots "decoded beside
the read") - the mechanism was the round's answer to the ORIGINAL reading of the logs (the read held the batch
solo), and the CORRECTION superseded that reading; (b)'s cap fixes the real gap in the piecewise path with no
reader thread involved.  The manager's own guidance: "if reads already went beside, drop the engine change (keep
1.3.5 minimal)".  Dropped: the `read_beside` env switch, `conc_beside`, `control_read_beside` (+ its six unit
cases), the `|| conc_beside` gate and the block's single-card shapes (all back to the base), the `docs/SETTINGS.md`
row, the two guard-list entries, and the CHANGELOG line (rewritten to the final state).  Kept: the `conc_off`
hoist and `pr_conc`'s warning (verified equivalent to the base's inline form at these exact bytes), and the
detector's read labels (TODO 3 - and (b) labels through them).  Reversing (c) means re-landing `e4e8e757f`'s
engine half (the first review verified it mergeable) and its card A/B.  The REPORT
(`REPORT-gate-read-stall.md`, `1a7b879f7`) is rewritten for the fix round: the CORRECTION's cause per gap (the
round's first-version candidates for Paul `:681` retired - the CORRECTION's timestamps settle it as the pause),
what landed, the drop and why, the tests, the disclosures and the manager's list.

## The review's section 7 observations (no action owed) - disposition

1. **The N1/N2 fixes and their modules** - kept as they are.  After (c) the engine no longer emits the `read
   beside` tag, but the two pins (`serve/test_qfn_engine_stats.py`'s mock line, `tools/saguaro/check_monitor.py`'s
   `THREAD_RE` tag arm) are backward-compatible coverage of the parsers' shared tag handling; removing them would
   undo the review-fix round's verified work for no gain.  Both modules were NOT re-run this round (neither
   `serve/` nor the monitor was touched); the round ran them green (5 and 16 OK).
2. **The first FIX-REPORT's deferral of the 13:42 addenda** - superseded: this run is that round.
3. **The label test's no-shared-constant caveat** - still true (the test's strings equal the engine's literals; a
   future engine-side rename would fail no test).  The right trade for off-card, as the review says; the gate
   re-run's log is the drift check.  (b) added the fourth label to both sides (`batch_read.hpp`'s piece wrap and
   `test_stall_gate.py`'s `READ_LABELS`) - kept in sync by hand, the same caveat.
4. **The refusal belongs in the shared helper; the unit test beside `test_card_checks.py`'s pins** - done exactly
   as the review suggests (`install_state_refusal` inside `cardrun.test_config`, so every card tool inherits it;
   the tests beside the `test_config` pins).

## The prior FIX-REPORT's dispositions - carried forward

- **N3 (the `a pipelined batch window failed` message, INFO)** - unchanged, as the review classifies it (cosmetic,
  rare fatal path).
- **INFO 1 (the evidence logs unreadable)** - still true: they remain outside the worktree and were not read.  The
  cause now rests on the manager's own readings, quoted in the plan's CORRECTION 13:10 / MANAGER FINDING 13:20
  (in the worktree); the REPORT says so.
- **INFO 2 (the label test shares no constant with the engine)** - still true (observation 3 above).
- **INFO 3/4 (the default-on risk, the new-on-silicon shape)** - MOOTED by (c): the single-card concurrent-read
  path leaves 1.3.5 with the drop; there is no default-on switch and no new shape on silicon to verify.
- **INFO 5 (the generated-file rule)** - restated: `3b064de7d` deleted the generator and `engines/qfn/serve`
  before the base; `serve/qfn_engine.py:3` is its own source; this round touched neither it nor `serve/server.py`
  (the standing "edit engines/qfn/serve/server.py and run extract_qfn_engine.py" instruction has no referent in
  this tree - both are absent).

## Verification (CPU-only, one module at a time, `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19`)

| module | result |
|---|---|
| `stall_watch_test` (rebuilt from source: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -I engines/qfn/include`) | `stall_watch_test: all passed` ((a)'s rule) |
| `batch_read_test` (rebuilt the same way, after (b) then after (c)) | `batch_read_test: ok` ((b)'s cap choice; (c)'s removed cases) |
| `tools/card_tests/test_stall_gate.py` (after (a), (b), (d)) | `Ran 31 tests ... OK` (scratch/fix-grs3/test_stall_gate_a.log, test_stall_gate_b.log) |
| `tools/test_settings_doc.py` (after (c)) | `Ran 5 tests ... OK` (scratch/fix-grs3/test_settings_doc_c.log) |
| `tools/test_repeatable_switches.py` (after (c)) | `Ran 5 tests ... OK` (scratch/fix-grs3/test_repeatable_switches_c.log) |
| `tools/card_tests/test_card_checks.py` (after (d)) | `Ran 60 tests ... OK` (scratch/fix-grs3/test_card_checks_d.log) |
| `generate.cpp -fsyntax-only` (after (a), (b), (c); `g++ -std=c++20 -Wall -Wextra` + the CUDA includes + `-DSTRATA_VERSION`) | 0 errors; the only two warnings the known pre-existing unused `w` (`:18269`) and `p2p_ok` (`:11189`), both in untouched code (scratch/fix-grs3/syntax_a.log, syntax_b.log, syntax_c.log) |

Not run: the full `tools` (117 files) and `serve` (1795 tests) suites (the changed files' own modules are green
above; the suites ride the manager / CI); `serve/test_qfn_engine_stats.py` and `tools/test_check_monitor.py`
(untouched this round - the N1/N2 pins stay as they were); `test_repo_tidy` (not plan-named; its red state over
the tracked report files is the disclosed house state until the next merge drops them).  No engine binary was
built or run; no GPU touched.

## GPU tests left to the manager

1. **The stall gate re-runs** - `tools/card_tests/stall_gate.sh`: mortar (gfx1201) `SLOTS=4` and Paul (P40)
   `SLOTS=2`, with this tree's engine.  Confirm: the worst all-slot gap under the 2 s gate; the workload's pauses
   produce NO detector line ((a) - the 55 s / 113 s / 10 s false stalls are gone); the beside read's chunks stay
   ~1 s (no over-bar gap at `prompt chunk beside`); and the test copy writes NOTHING into the install's `var/`
   ((d) - the out folder holds the expert profile / state files, the install's `var/` untouched, and a config
   carrying an unknown state path under `var/` refuses the start with exit 2).  If a gap remains, the detector's
   line names the real holder.
2. **The builds** - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend: the fix is in the shared engine
   path (`generate.cpp`, `batch_read.hpp`, `stall_watch.hpp`); syntax-checked here, never built or run.
3. **The C++ unit modules under a tests-on build** - `batch_read_test` (the piece rules + the cap choice) and
   `stall_watch_test` (the detector's policy): compile and pass CPU-only here; a tests-on build runs them in place.
4. **The full `tools` and `serve` suites** in CI, and `test_repo_tidy` green once the next merge drops the tracked
   report files.
5. **No A/B rides this round**: the read-beside switch is gone ((c)), so there is no `SAGUARO_READ_BESIDE=1` vs
   `=0` to compare.  If the manager reverses (c), the round's A/B (identical tokens, the throughput trade) comes
   back with it.  The cap's numerics caveat (long-context greedy answers beside live slots can differ from the
   uncapped run, as `--prefill N` does) is weighed on card if the manager wants it.

## Hygiene

Six fix-round commits (`3fbae97cc`, `945e2e1dd`, `74c51589f`, `47dce0a22`, `1a7b879f7`, this report), each
named-path (`git add` of the changed files only, never `-A`), single author, no Co-Authored-By / Claude-Session /
Assisted-by lines, no attribution trailers.  The reports are tracked (the shared `info/exclude` names
`REPORT-gate-read-stall.md` / `FIX-REPORT.md` / `REVIEW-RESULT.md`; a plain named-path add updates them, the
`6b22f4d10` precedent); `PLAN-gate-read-stall.md` stays uncommitted (excluded, line 868).  `scratch/` is
gitignored (`.gitignore:22`).  No secrets; no outside-repo code paths (the path-like strings above are the plan's
and the review's own prose).  No sub-agents, no `git stash`, no `pkill -f` / `pgrep -f`; relative paths only
(plus the sanctioned `/opt/llm/saguaro/.venv/bin/python` for the CPU-only test modules); the GPU discipline of the
brief held throughout: nothing that touches a GPU was run.