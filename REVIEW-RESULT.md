# REVIEW-RESULT gate-read-stall - FIX-FIRST: the diff's own code is clean (the round's MERGE-WITH-NITS verdict stands, the two nit-fix commits verify), but the PLAN's amended fix-round items (a)-(d) + the REPORT update are NOT in the diff, and per the manager's own 13:10/13:20 log findings the release blocker is open at HEAD: the gate would still FAIL (the detector still counts idle gaps as stalls; the real 3.2 s chunk gap is unfixed) and the next gate run would again write into the production install (item 5)

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (274 commits) at `ea0cfe7fc` against
`PLAN-gate-read-stall.md` (as amended 12-08: CORRECTION 13:10, MANAGER FINDING 13:20, MANAGER 13:42) and
`REPORT-gate-read-stall.md` + `FIX-REPORT.md`, read-only per `REVIEW-BRIEF.md`; this file the one write (the first
review's content stays in history at `42037f5bc`; the file is tracked - the shared `info/exclude` names it at line 42,
so a plain named-path add updates it, the `6b22f4d10` precedent; `test_repo_tidy` reads it with the tracked report
files as a disclosed house-state failure until the next merge drops them).

## 0. The range, in three parts

- **The first 264 commits** (`ec20e9978..de15649af`'s reviewed base): unchanged ancestors of the round reviewed at
  `de15649af` - that MERGE-WITH-NITS verdict stands, nothing re-opened here.
- **The round's six commits** (`5172c5b1f..00801cfe8`, incl. the report): reviewed at `42037f5bc` (MERGE-WITH-NITS).
  Byte-unchanged since - `git diff 42037f5bc..HEAD` touches none of their files (only `FIX-REPORT.md`,
  `serve/test_qfn_engine_stats.py`, `tools/saguaro/check_monitor.py`, `tools/test_check_monitor.py`). Spot-checks
  below confirm the key claims still hold; that verdict stands for them AS CODE.
- **This review's own work**: the three commits `481f3bc4a` (the N1 fix), `565d65a60` (the N2 fix), `ea0cfe7fc`
  (the FIX-REPORT) - the review-fix round over the first review - plus the plan-compliance question the FIX-REPORT
  raises and defers: the PLAN's 13:42 addendum items (a)-(d). 264 + 6 + 1 (the prior review's own commit) + 3 = 274.

## 1. VERDICT: FIX-FIRST - and what that means here

No correctness bug was found in any commit of the range; everything the diff contains is verified good (sections 2-4).
FIX-FIRST is not about a defect - it is about the PLAN. The plan's MANAGER note of 13:42 defines this task's fix round
verbatim: "This fix round = do those: (a) idle gaps are not stalls (detector + stall_gate.py, unit test); (b) cap a
beside read chunk to ~1 s while >= 1 slot answers (label prompt chunk beside, unit test); (c) drop the read-beside
engine change unless (b) needs it; (d) item 5 (test copy writes nothing into the install). Update REPORT." None of
(a)-(d) is in the diff, and the REPORT is not updated. The FIX-REPORT (section "The PLAN's 12-08 addenda") discloses
this plainly and defers the items to the manager as "a round of its own" - the disclosure is accurate, but the
consequence must be stated before any merge: **per the manager's own log reading (CORRECTION 13:10), the branch as it
stands does not close the release blocker it was opened for.** Concretely, verified against the tree:

1. **The gate would still FAIL on false stalls.** The CORRECTION found 3 of the 4 gate gaps were idle time the
   detector counted as stalls (mortar `:291` 10,051 ms, Paul `:646` 55,871 ms, Paul `:681` 113,306 ms - all between
   one answer's end and the next request's admission). The mechanism is present at HEAD and untouched by this diff:
   the detector's "slots were decoding" predicate is `any b.active` (`engines/qfn/src/program/generate.cpp:17486-17489`);
   `sl.active` goes true at ADMIT (`:20352`, `:20539`, `:18528` - before the request's first window) and false when the
   answer ends (`:17209` et al.); the gap is measured from the last COMPLETED window (`window_done` only at `:17118`,
   `:17951`, `:18012`) and is never reset while the engine sits idle. So when a request arrives after a pause, its slot
   is already active, and the first wrapped operation that exits sees a gap spanning the whole idle stretch with
   `decoding` true - `stall_due` fires (`engines/qfn/include/strata/program/stall_watch.hpp:44-50`: fires on
   `decoding && gap > bar`), naming that operation. The gate side adds nothing: `stall_gate.py` parses every detector
   line verbatim (`tools/card_tests/stall_gate.py:61-73`) and `verdict` FAILs on any line over the 2000 ms bar
   (`:41`, `:84-96`) - no idle filtering anywhere. The plan's unit test for (a) does not exist.
2. **The real gap is unfixed.** MANAGER FINDING 13:20: the real 3.2 s gap is one 16K prompt chunk read beside live
   slots (mortar `:253`, 3,176 ms > the 2,000 ms bar); the fix is a beside-read chunk cap ("prompt chunk beside",
   ~1 s at the host's measured rate, solo reads keep the big chunk). Nothing of the kind exists: no "prompt chunk
   beside" string anywhere in `engines/`, `tools/`, `serve/`, `docs/` (grep clean), no decode-aware chunk sizing in the
   concurrent block (the reader thread runs the read's own piece loop unchanged, `generate.cpp:25056`
   `read_ok = run(q0, b0, ...)`), and the gfx12 16384-token chunk stands (`generate.cpp:3700-3709`,
   `:10618` "prompt chunk auto: 16384 tokens"). The GLM precedent the plan names (`SAGUARO_GLM_PREFILL_BESIDE`,
   `docs/SETTINGS.md:144-145`) is in the tree but was not ported. The plan's unit test for the cap choice does not
   exist.
3. **The next gate run would pollute the production install (item 5 / (d)).** The plan's ADDED item 5 (mortar's gate
   run saved the expert profile into `/opt/llm/saguaro/var/models/Qwen4-35B-A3B/expert-profile.bin`, the production
   var dir) is unimplemented: the test copy is `cardrun.test_config` (`tools/card_tests/cardrun.py:91-116`), which
   rewrites only `api_key` (dropped), `port`, `log`, `--session-dir` (when present), the `SLOT_ENV` slot-folder vars
   (when set) and `exe`. It does not touch `expert_profile_save` (read at `serve/qfn_engine.py:4043-4046`, passed as
   `--expert-profile-save`), any other state path the live config may carry, and there is no refusal to start when a
   path in the copy still points under the install's `var/` or the live config's folders. `stall_gate.sh` (28 lines)
   delegates wholly to `stall_gate_run.py`, which calls `test_config` (`tools/card_tests/stall_gate_run.py:211`). No
   unit test (the plan's: "a config with each such key -> the copy has none left under the install" - absent;
   `tools/card_tests/test_card_checks.py:74-105` pins only the current rewrite set). This is the one finding with a
   side effect beyond the gate verdict: running the gate on a card box with this tree writes into the live install.
4. **(c) is unresolved, and the REPORT is not updated.** The read-beside engine change (`e4e8e757f`) is still in; the
   plan says drop it unless (b) needs it - a decision on the CORRECTION's evidence that only the manager can make
   (the FIX-REPORT surfaces it correctly, FIX-REPORT.md:89-92). `REPORT-gate-read-stall.md` is unchanged since
   `00801cfe8` (12:40): it still presents the read-beside fix as the gate fix, and the CORRECTION supersedes its
   explanation of mortar `:291` and Paul `:646`/`:681` (idle time, not a read holding the batch). The plan's 13:42
   note requires the update; it has not happened.

**The fix path is additive, and cheap to state:** land (a)-(d) with their three unit tests, update the REPORT, and
decide (c) explicitly. Everything verified in sections 2-4 stays as it is - the nit-fix commits and the round's code
are mergeable; what blocks is the missing work, not a defect in what is present. If the manager instead chooses to
merge the verified increment first and dispatch (a)-(d) after, that is the manager's call on the evidence - but the
verdict above is the honest one for the plan as it stands, and item 3's install pollution argues for (d) landing
before ANY card re-run.

## 2. The three new commits - verified

**`481f3bc4a` (the N1 fix, `serve/test_qfn_engine_stats.py`, +5/-1).** The mock log gains the engine's own
read-beside line (`test_qfn_engine_stats.py:126`), and I checked it against the engine's real format string
(`generate.cpp:25154-25162`): `read %lld tokens on a thread of its own in %.0f ms (%s, to %lld of %lld); the slots
decoded %lld rows meanwhile (%.1f rows/s; %s)` with `%s` = "read beside" on the single-card path (`:25158`) - the mock
(`read 3000 tokens ... in 5000 ms (read beside, to 3000 of 30000); the slots decoded 8 rows meanwhile (1.6 rows/s;
stage 1: 0 windows, 0.0 ms host each)`) matches field for field, including the per-stage tail's own snprintf shape
(`:25149-25151`) and the rate (1000 x 8 / 5000 = 1.6). The `THREAD` regex matches both tags
(`serve/engine_stats.py:156-157`, `\(.*?to ` - the tag is inside the non-capturing middle), the latest-thread_read
assertion (tokens 3000, to/of 3000/30000, slot_rows 8, slot_rows_s 1.6) and the counts (thread_reads 2,
thread_read_tokens 9220) are what the parser produces (`engine_stats.py:239-246`), and the BESIDE/SLOT_ADMIT_MULTI
lines after it match the other regexes, not `THREAD`, so the counts stay 2/9220 - the test run confirms. The tag is
now pinned end to end, which is what the first review's N1 asked for. Module: **Ran 5 tests, OK** (re-run here,
`scratch/review-grs2/n1.log`; the FIX-REPORT's log matches).

**`565d65a60` (the N2 fix, `tools/saguaro/check_monitor.py` +4/-2, `tools/test_check_monitor.py` +11).**
`THREAD_RE`'s optional group is now `(?:\s*\((?:concurrent|read beside), to (\d+) of (\d+)\))?`
(`check_monitor.py:47-48`): the `concurrent` arm's captures are unchanged (group order identical), so every existing
parse is byte-identical - the fixture's own `(concurrent, ...)` line still pins `reads[1].target == 512`
(`tools/test_check_monitor.py:70`, fixture `tools/saguaro/fixtures/engine-reads.txt:5`), backward compatibility
pinned by the module itself. The new `test_the_read_beside_thread_line` (`:84-94`) drives the real
`parse_engine_log` with a stamped `(read beside, to 2048 of 90000)` line and pins kind/tokens/ms/target - a genuine
exercise of the change, not a string pin. The docstring's line sketch names both tags (`check_monitor.py:12`).
Module: **Ran 16 tests, OK** (re-run here, `scratch/review-grs2/n2.log`; the FIX-REPORT's 15-before-plus-one matches).

**`ea0cfe7fc` (the FIX-REPORT).** Every checkable claim verified: the N1/N2 descriptions accurate (above); the N3
disposition ("not changed, as the review itself classifies it" - INFO, cosmetic, rare fatal path) matches the first
review's framing; INFO 1 (the evidence logs outside the worktree) accurate - they remain unreadable from here and
were not read; INFO 2 (the label test shares no constant with the engine - `test_stall_gate.py:83` vs
`generate.cpp:25090/:25266/:25274`) accurate; INFO 3/4 (the default-on risk and the new-on-silicon shape) accurate
restatements of what the report and first review said; INFO 5 verified directly - `3b064de7d` ("QFN: serve/qfn_engine.py
is the source; delete Strata's dead server") predates the base `ec20e9978` (`git merge-base --is-ancestor` ok),
`tools/saguaro/extract_qfn_engine.py` and `engines/qfn/serve` are absent, `serve/qfn_engine.py:3-4` reads "This file
is the source: edit it directly". The addenda section quotes (a)-(d) correctly and the two points it raises for the
manager (the (c) revert is the manager's explicit call; (a)/(b)/(d) need their own round with tests and card re-runs)
are both fair - and section 1 of this review carries them forward. Hygiene claims verified: single author (Ken
Sanislo) across all three commits, zero attribution trailers (`git log --format=%(trailers)` empty, message grep
clean), each commit named-path (`--stat`: one file; two files), the scratch evidence logs
(`scratch/fix-gate-read-stall/n1-test.log`, `n2-test.log`) present and matching my re-runs, `scratch/` gitignored
(`.gitignore:22`), the exclude lines confirmed via `git check-ignore -v --no-index` (`REVIEW-RESULT.md` :42,
`FIX-REPORT.md` :43, `REPORT-gate-read-stall.md` :869, `PLAN-gate-read-stall.md` :868), the PLAN uncommitted.

## 3. The brief's checks over the whole range, with file:line

- **Correctness bugs: none.** The round's engine change was verified in depth at `42037f5bc` and its bytes are
  unchanged; I re-verified the load-bearing pieces at HEAD: `control_read_beside` is the pure 5-arg choice
  (`engines/qfn/include/strata/program/batch_read.hpp:123-127`) with six CHECKs covering every branch
  (`engines/qfn/tests/program/batch_read_test.cpp:110-116`), rebuilt from source and run here - `ok`; the hoisted
  `conc_off` (`generate.cpp:24853-24869`) is side-effect-free to compute unconditionally - `concurrent_read_off`
  returns string literals only (`batch_read.hpp:45-55`, re-read: every return is a literal, no dangling) - and
  `pr_conc`'s logic and its "SAGUARO_PIPED_CONCURRENT is off beside %s" warning are preserved (`:24870-24878`); the
  three new detector wraps are at the claimed sites (`generate.cpp:25090` "a prompt read beside the slots", `:25266`
  "a prompt read", `:25274` "a prompt read's piece" with the guard ending before the decode budget); `5172c5b1f`'s
  `stall_gate_run.py` int() fix is byte-identical to `d047c29e0` (`git diff` empty) and I reproduced both sides of it
  (the old `str * float` raises TypeError; the new `int(need_chars * scale) // len + 1` repeat count's slice covers
  exactly `int(need_chars * scale)` chars). The new commits contain no C++ and no shared code.
- **Feature OFF byte-identical.** The engine gate is `(piped && (pr_conc || slot_admit) && (req_imgs.empty() ||
  slot_admit)) || conc_beside` (`generate.cpp:24894-24895`); with `conc_beside` false (`SAGUARO_READ_BESIDE=0`) it is
  literally the base `5172c5b1f` condition, and the concurrent block stays piped-only as before - the round's whole
  engine diff is 3 files +83/-15 (re-measured). The new commits change no engine behaviour: one test mock line and
  assertions, one monitor regex whose `concurrent` arm is capture-identical. The monitor's degradation on a
  read-beside line before the N2 fix (target None, guarded) is gone by the fix; no other consumer of `THREAD_RE`
  exists (it is the tool's own).
- **Locks / threads / stdout.** Nothing new in the three commits (no C++, no threads, no new prints - the test mock
  line is a log fixture string). The round's thread shape was verified at `42037f5bc` and is unchanged: no nested
  acquire of a non-reentrant lock (the doorbell thread is piped-only, `generate.cpp:24975` gate; the reader thread's
  only stdout is the read's final log line, printed by the serve thread after `reader.join()`, `:25135`/`:25154` -
  one `fprintf` per line, no interleaving).
- **Generated file: rule moot, and the disclosure is accurate.** The round and both fix commits touch neither
  `serve/qfn_engine.py` nor `serve/server.py` (`git diff --name-only de15649af..HEAD` - 16 files, neither present).
  In the full range the two files were touched only by the int-135x ancestor merges (each carrying the same
  generator-rule-moot disclosure), and the rule is moot for this tree: `3b064de7d` deleted the generator and
  `engines/qfn/serve` before the base (verified above), so `serve/qfn_engine.py` is its own source.
- **Tests that really exercise the change.** The choice: `batch_read_test` (all six `control_read_beside` branches,
  re-run ok). The label: `test_stall_gate.py` - **Ran 29 tests, OK** (re-run here; the three read markers at
  `:83` equal the engine's literals today, with the no-shared-constant caveat the FIX-REPORT's INFO 2 states). The
  log tag: `test_qfn_engine_stats` (5 OK) and the monitor regex: `test_check_monitor` (16 OK) - all four re-run at
  HEAD, one at a time. What no off-card test exercises: the concurrent-read block's own runtime behaviour on a card
  (the reader thread, the lend, the window pump) - that is the manager's A/B, correctly deferred; and note that the
  round's engine change is the very thing (c) may drop, so its card A/B is only owed if it survives.
- **No paths outside the repo, no secrets.** The code diff of the three commits is clean (scan for `/data`, `/tmp`,
  `/opt`, password/secret/api-key/token patterns: no hits). The path-like strings in `REPORT-gate-read-stall.md` and
  `FIX-REPORT.md` are the plan's own prose (the unreadable evidence logs, the production var dir in the item-5
  evidence), marked as such in both documents - the house treatment for report prose.
- **Hygiene.** 274 commits, single author across the round and the fix commits; no attribution trailers anywhere in
  the range's own work (the cherry-pick note on `5172c5b1f` is standard git metadata naming the plan's `d047c29e0`);
  named-path commits matching the report's and FIX-REPORT's tables; the reports tracked force-added past the shared
  exclude (lines 42/43/869 verified), the PLAN uncommitted (excluded, line 868); `test_repo_tidy`'s red over the
  tracked report files is the disclosed house state (not re-run - not plan-named).

## 4. The plan, item by item (the current plan, incl. the addenda)

| plan item | state at HEAD | evidence |
|---|---|---|
| TODO (1) explain each gap | done in the report, with the honest unreadable-logs disclosure - but the CORRECTION supersedes its mortar `:291` / Paul `:646`/`:681` explanation (idle time, not reads holding), and the report was not updated | REPORT-gate-read-stall.md sections 0-1; PLAN CORRECTION 13:10 |
| TODO (2) read beside the slots | done (`e4e8e757f`) - but (c) says drop unless (b) needs it; unresolved | generate.cpp:24879-24895, batch_read.hpp:123-127 |
| TODO (3) the detector names the read | done (`e4e8e757f`) | generate.cpp:25090/:25266/:25274 |
| TODO (4) unit tests, choice + label | done | batch_read_test.cpp:110-116 (ok here), test_stall_gate.py:83+ (29 OK here) |
| item 5 / (d) the test copy writes nothing into the install | NOT done | cardrun.py:91-116 (rewrite set), qfn_engine.py:4043-4046 (the leaking key), stall_gate_run.py:211, no unit test |
| (a) idle gaps are not stalls | NOT done | generate.cpp:17486-17489 (any `b.active`), :20352/:20539 (active at admit), :17209 (active off at answer end), :17118/:17951/:18012 (no idle reset), stall_watch.hpp:44-50, stall_gate.py:61-96; no unit test |
| (b) beside-chunk cap ~1 s, "prompt chunk beside" | NOT done | grep clean; generate.cpp:25056 (reader's own chunk sizing), :3700-3709/:10618 (the 16384 chunk stands); SETTINGS.md:144 (the unported GLM precedent); no unit test |
| (c) drop read-beside unless (b) needs it | unresolved - the manager's explicit call | FIX-REPORT.md:89-92 surfaces it correctly |
| update REPORT | NOT done | REPORT-gate-read-stall.md unchanged since 00801cfe8 |

## 5. Tests run (CPU-only, one at a time, `CUDA_VISIBLE_DEVICES=` empty, repo venv, `nice -n 19`)

| module | result |
|---|---|
| `serve.test_qfn_engine_stats` (N1's module) | Ran 5 tests ... OK (scratch/review-grs2/n1.log) |
| `tools.test_check_monitor` (N2's module) | Ran 16 tests ... OK (scratch/review-grs2/n2.log) |
| `tools/card_tests/test_stall_gate.py` (the plan's label test) | Ran 29 tests ... OK (scratch/review-grs2/gate.log) |
| `batch_read_test` (the plan's choice test, rebuilt from source, CPU-only: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -I engines/qfn/include`) | `batch_read_test: ok` |

Not run, and why: the full `tools`/`serve` suites (the three commits change no shared code - one test module's mock
line, one tool regex + its test; the two modules above are the changed files' own); `test_repo_tidy` (not
plan-named; its red state is the disclosed house state); `stall_watch_test` and `generate.cpp -fsyntax-only` (no
engine byte changed since the first review ran them clean at these exact bytes - `git log` on both files: `e4e8e757f`
is the last touch). No engine was built or run; no GPU of any kind was touched.

## 6. GPU tests left to the manager

Nothing new is owed by the three commits (no engine code). The standing list (the report's section 9 / the
FIX-REPORT's, verified sensible) rides the (a)-(d) round: the gate re-runs (mortar `SLOTS=4`, Paul `SLOTS=2`) - which
per section 1 should wait until (a)/(b)/(d) land, since today's tree would FAIL on idle false positives and would
write into the install (item 5); the CUDA/HIP/P40 builds of the shared single-card path (syntax-checked only, never
built or run here); the same-tokens A/B `SAGUARO_READ_BESIDE=1` vs `=0` - only if the engine change survives (c);
the C++ unit modules under a tests-on build (`batch_read_test`, `stall_watch_test`); the full suites in CI;
`test_repo_tidy` green once the next merge drops the tracked report files. The (a)-(d) round's own card list rides
with it (the FIX-REPORT's closing paragraph): the detector's idle-gap unit test, the beside-chunk cap's unit test,
the test-copy state-path unit test, and a gate re-run proving the test copy writes nothing into the install's `var/`.

## 7. Observations (no action owed)

1. The first review's N1/N2 were classified "LOW, not owed"; the coder fixed both anyway and the FIX-REPORT records
   why - good hygiene, and the two modules it touched are now the ones that pin the read-beside tag end to end.
2. The FIX-REPORT's decision to treat the 13:42 addenda as out of its dispatch's scope is defensible and fully
   disclosed; this review's only addition to it is the consequence statement in section 1 (the gate still fails; the
   next run pollutes the install) - which the manager's own 13:42 note already implies by calling (a)-(d) "this fix
   round".
3. The label test's no-shared-constant caveat (FIX-REPORT INFO 2) remains true and is the right trade for off-card;
   the gate re-run's log is the drift check.
4. `cardrun.test_config`'s rewrite set is also what `save_restore.py` and the other card tools build on - when (d)
   lands, the refusal belongs in the shared helper so every card tool inherits it, and the plan's unit test ("a
   config with each such key -> the copy has none left under the install") should live beside
   `test_card_checks.py`'s `test_config` pins (`:74-105`).

---

*Read-only except this file: no code edited, nothing outside the worktree read, listed or written (the evidence logs
at `/data/llm/logs/...` remain unreadable and were not read), no GPU of any kind (no CUDA/HIP binary, no engine build
or run, no `nvidia-smi`), relative paths only, no `cd`/`git stash`/`pkill -f`/`pgrep -f`, no sub-agents, the four
CPU-only checks above one at a time with `CUDA_VISIBLE_DEVICES` empty, temp output under `scratch/review-grs2/`
(gitignored). This file committed named-path (tracked; a plain add updates it past the shared exclude that names it,
line 42 - the `6b22f4d10` precedent); nothing else committed; no attribution lines.*