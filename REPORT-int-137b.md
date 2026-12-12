# REPORT-int-137b - the four follow-ups to the int-137a review

Branch `saguaro/q1-int-137b`, base `saguaro/q1-int-137a` = `3d92ba2389` (the int-137a REVIEW-RESULT,
MERGE-WITH-NITS). This report covers the four follow-up parts the int-137a review left - the plan's M-1,
N-1, N-2+N-3 and N-4 - each committed per part with named paths and no attribution lines, the off-card checks
and their results, the full-suite verdict, and the manager's card-test list. Each commit's own message is the
authoritative per-part record; this report is the map. No GPU was touched: no engine run, no card test, no
`nvidia-smi`; builds and CPU-only tests only, one module at a time, temp files under `scratch/`.

The four parts are the int-137a report's follow-up list (REPORT-int-137a.md section 7) taken in order: M-1 is
follow-up 1 (migrate `serve/test_room_wait_bound.py`), N-3 is follow-up 2 (merge 13's nit 1, the spurious
`--batch` WARNING guard), N-1 is follow-up 3 (merge 13's nit 2 + the stale `qfn_engine.py` comments and dead
carry machinery), N-4 is follow-up 4 (the CHANGELOG's stale Mac clause), and N-2 is follow-up 5 (the dead
`pl_diag_print`, now that merge 13 has passed its card test and stays). Solo-loop-removal (merge 13) passed its
card test, so it stays and its follow-ups land on top of it.

## 1. M-1 - migrate `serve/test_room_wait_bound.py` (commit `179b36e56b`)

The serve suite's one blocker, and the review's M-1 finding (medium, "the manager's decision owed before the
merge"). The module was unmigrated against the post-solo-loop contract - it still asserted the removed
main-context / GEN-leg behaviour (`eng.solo_leg`, the "GEN 777777"/"DONE solo 777777" log lines) - and CI's
Server-tests step (`.github/workflows/tests.yml:96-107`) discovers the whole suite with no exclusion, so the
branch reddened that gate as it stood (on an idle box the module FAILs 3 of 6, under load it may hang). The
plan's fix is to migrate it; the alternative (carrying the exclusion into the CI runner) would leave the gate
red, and the review named the CI consequence the report's follow-up list had missed.

The migration mirrors the siblings branch 13 already migrated (`test_batch_admit_fallback`, `test_lone_in_main`,
`test_slot_solo`): the fake engines simulate the engine's own admission giving room on retry (merge 13's step 1,
`ca966c1178`), the assertions target slot answers and honest failures instead of the GEN leg, and the
`eng.solo_leg` assertions are gone. The room-wait-bound scenarios are rebuilt against that contract with the
bound pinned deterministically (`ROOM_ELDER_TRIES` / `ROOM_ELDER_WAIT_S`, `hold_a_slot`) rather than by
wall-clock, so the wait bound is exercised reproducibly.

Result: 6/6 green, three repeats at ~11.1 s each. The suite now runs with the module included - 1925 tests, up
from the 1919 the int-137a runs carried by excluding it.

## 2. N-1 - `serve/qfn_engine.py`: dead carry machinery + stale comments (commit `0c561f79cf`)

The review's N-1 finding (follow-up 3): the dead `carry_leg` / `add_carry` machinery and the stale comments the
solo-loop removal left behind. Deleted: the `carry = {}` init, the always-false `add_carry` call in
`generate_batched`'s `finally`, and the `carry_leg` / `add_carry` defs (`_WIN_DEVICES` is now last in the file).
Fixed the stale comments at the review's line list - `_control`'s docstring (the "returns ("done", None) at DONE"
claim, nothing returns that pair anymore), the elder-waits comments, `_shorter_waiting`, and `_leave_slot`'s
ContextTooLong note.

The generated-file rule is moot here, as the int-137a review verified: `serve/qfn_engine.py`'s header (:3) says
it IS the source and the generator pair was deleted by ancestor `3b064de7d9`, so this is a sanctioned direct
hand-edit - the follow-up's "needs a regeneration path or a sanctioned hand-edit pass" resolved as the hand-edit
pass.

Verified off-card: `py_compile` clean, no `carry_leg` / `add_carry` reference remains anywhere, and the touched
modules ran green (`serve.test_batch_admit_fallback` 12/12; `test_room_wait_bound` + `test_lone_in_main` 14
tests together).

## 3. N-2 + N-3 - `generate.cpp`: the dead `pl_diag_print` + the batch-pin guard (commit `9220dd12b8`)

Committed together (one file, `engines/qfn/src/program/generate.cpp`, +4/-26).

**N-2 (follow-up 5):** deleted the dead `// --pipeline-windows ...` block - the `PlDiag` struct, `PlDiag
g_pl_diag;`, and `void pl_diag_print(std::FILE* f)` - the build's one new warning, which the int-137a report left
in place so that reverting merge 13 stayed a one-commit operation. Merge 13 has passed its card test and stays,
so the follow-up's condition ("once 13 has passed its card test and stays") is met and the deletion lands now.
Grep across `engines/` for `pl_diag|PlDiag|g_pl_diag` returns nothing. Note: `Verifier::diag_pipelined`
(`verify.hpp:376`, `verify.cpp:5464`) - the only other reader of that diagnostics shape - now has zero callers;
it is left in place (this follow-up names only `pl_diag_print`; a candidate for a later cleanup, see 8).

**N-3 (follow-up 2, merge 13's nit 1):** the one-line guard against the spurious
`--batch 1 is off: it needs --serve` WARNING on a one-shot `--repeatable` run. `--repeatable` pins the slots to 1
(`repeatable.hpp:94`), but `--batch` is a `--serve` path. Before, `apply_repeatable` copied the pinned batch back
unconditionally (`o.batch = v.batch`), so a one-shot `--repeatable` run entered the batch gate with batch=1,
where `batch_gate::off_reason` (`batch_gate.hpp:19`, `if (!serve) return "it needs --serve";`) returned
"it needs --serve" and the gate printed the WARNING (`generate.cpp:6866`) before zeroing the batch. The guard
makes the pin serve-only: `o.batch = o.serve ? v.batch : 0;` (`generate.cpp:1146`). A one-shot run now leaves
batch at 0, the gate's `if (o.batch != 0)` is not entered, and no WARNING is printed. The gate would have zeroed
the batch anyway, so every downstream read sees 0 either way - the change is the WARNING, not the behaviour. The
refusal path is untouched (`repeatable.hpp:79` still refuses `--batch > 1`), and an explicit `--batch` on a
one-shot non-repeatable run still reaches the gate's legitimate WARNING.

Not compiled off-card: `generate.cpp` carries 186 `#include`s and pulls ggml transitively, so a standalone syntax
check is not cheap and would drown in unrelated noise, and no off-card unit test covers `apply_repeatable`. The
manager's engine build (CUDA/HIP) is the confirmation that it compiles - see 7.

## 4. N-4 - `CHANGELOG.md`: the stale Mac clause (commit `54e847a466`)

The review's N-4 finding (follow-up 4): merge 13's CHANGELOG bullet's Mac clause ("on the Mac, whose slots do not
draft yet") is superseded by merge 12's per-slot drafting. Reworded in the 1.3.7 "One decode path for everything"
bullet: the Mac's slots draft too (`--batch-mtp` runs on the Mac build), so a chat left alone there decodes with
its slot's drafts as everywhere else. Verified against the code: the batch_mtp auto-enable
(`generate.cpp:6803`, `if (o.batch >= 1 && o.serve) batch_mtp = true;`), the gate's why-list (`:6806-6809`, no
platform check), and `batch_gate.hpp:4` (the Mac build's slots "draft too").

The two historical "do not draft" mentions elsewhere in the CHANGELOG (the 1.3.6 section's Mac-solo bullet and the
layer-split note) are left untouched - they describe earlier releases, not 1.3.7's contract.

Consequence for the manager: a Mac running `--batch-mtp` drafts again after this merge - merge 12's behaviour, not
the branch's rc5-era one. The card A/B for merge 13's Mac left-alone decode (int-137a report section 8) is the
place that shows it.

## 5. Off-card verification

No GPU was touched: no engine run, no card test, no `nvidia-smi`. CPU-only, one module at a time, with
`/opt/llm/saguaro/.venv/bin/python`. Per part: M-1's module 6/6 over three repeats; N-1's `py_compile` +
no-dangling-reference grep + the two touched serve modules; N-2/N-3 by inspection (no off-card compile of
`generate.cpp`, see 3); N-4 by reading the cited lines. The whole serve suite
(`unittest discover -s serve -p 'test_*.py' -t .`, CI's Server-tests shape) was run at the M-1 commit and three
times at the final commit - see 6.

## 6. The full-suite verdict

- **At the M-1 commit (`179b36e56b`):** `Ran 1925 tests ... OK (skipped=24)` - green, zero errors (720.3 s).
- **At the final commit (`54e847a466`), three runs:** `Ran 1925 tests ... FAILED (errors=2, skipped=24)` each
  time (755.6 s / 748.5 s / 755.3 s). The two errors are, identically,
  `serve/test_load_crash.RealCrash.test_a_direct_start_stands_with_the_crash_page` (`test_load_crash.py:348`)
  and `serve/test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config`
  (`test_starting.py:451`) - both a `subprocess.TimeoutExpired` on the last step (`p.send_signal(2)` then
  `p.wait(15)` expecting the standing server subprocess to end inside 15 s), every earlier step passing (health,
  the standing crash/error page, the port up).

These are the **exact pre-existing environmental SIGINT-timeout errors** the plan allows (PLAN-int-137b.md line
6: "must run green (or the exact pre-existing SIGINT-timeout ERRORs, named)") and the int-137a report and review
already record. REPORT-int-137a.md:291-302 attributes them to the hard 15 s subprocess-exit deadline's
sensitivity to full-suite load (by that point the suite process holds ~100 leaked diagnostic threads -
queue-watch/telemetry loops from tests that do not tear them down; pre-existing test hygiene), notes both pass
in isolation (1.5 s), as their whole module, and in a two-module process, and calls them "not a merge
regression"; REVIEW-RESULT.md:9 and :255-256 record the review's own idle-box full run as zero-error with "the
report's two environmental SIGINT-deadline errors not reproducing on this idle box."

Neither test file was touched by any int-137b part, and both run against a **fake** engine (`"Crash Fake 9B"`,
`"fake engine died: out of memory"`), so no int-137b change can reach them: N-1 is `qfn_engine.py`, which these
tests do not load; N-2/N-3 are C++; N-4 is the CHANGELOG. They reproduce here only under full-suite load, and
they pass in isolation and in the M-1 commit's run. So the serve suite's verdict on this branch is: **green
except for the two documented environmental SIGINT-timeout errors** - the same shape as the int-137a report's
final verdict, minus its one unmigrated module (M-1 fixed that). They are flagged here for the manager's CI
re-run, where this suite is the gate, exactly as the int-137a report flagged them.

## 7. The manager's card-test list

The int-137a report's card-test list (REPORT-int-137a.md section 8) stands as written; the int-137b parts add no
new card behaviour, with two points to carry onto the card:

- **The engine build (CUDA and HIP) must compile `generate.cpp`** after N-2's deletion and N-3's guard. The
  off-card phase could not compile it (186 includes, pulls ggml; no unit test covers `apply_repeatable`), so this
  build is the confirmation. N-2 removes an unused function and N-3 is a one-line ternary; no behaviour is
  expected to move, but the compile is owed.
- **Merge 13's card tests, re-run with the int-137b tree:** `--repeatable` on the one slot (N-3's guard is
  exactly this path - confirm a one-shot `--repeatable` run prints no `--batch 1 is off: it needs --serve`
  WARNING and the slot still drafts), and the room-wait-bound interaction (M-1 migrated its off-card tests; the
  on-card premise - the engine's admission giving room on the retry - is the production behaviour the migrated
  fakes now simulate). The card A/B "nowhere slower than the release before" and the Mac left-alone decode stand
  as the int-137a report lists them; N-4's reworded clause is what the Mac left-alone decode shows.

## 8. Notes and carry-overs

- `Verifier::diag_pipelined` (`verify.hpp:376`, `verify.cpp:5464`) now has zero callers after N-2; left in place
  (the follow-up named only `pl_diag_print`). A candidate for a later cleanup.
- N-1 was a sanctioned direct hand-edit of `serve/qfn_engine.py` (the generator is gone; the file's header says
  it is the source) - the follow-up's "regeneration path or sanctioned hand-edit pass" resolved as the hand-edit
  pass.
- The two environmental SIGINT-timeout errors (6) are pre-existing test hygiene (leaked diagnostic threads under
  full-suite load), not this branch's; they are named here for the manager's CI re-run, where this suite is the
  gate.

## 9. This report's own commit

Committed with `git add -f REPORT-int-137b.md` (the shared `info/exclude` names `REPORT-*.md`, the house way the
branches' and int-137a's own reports were committed). The plan names the report at its line 10; this run commits
it, and this section says so on its face. No GPU touched; no sub-agents; no questions asked; relative paths only;
scratch files under `scratch/`.