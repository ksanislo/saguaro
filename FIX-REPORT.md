# P125v review fixes - finding by finding (against `REVIEW-RESULT.md`)

Fixes on top of the reviewed tip `82b5a784c` (which reviewed `463c09b26..f5aea448e`):
`93a14b575` (finding 1, with nit 7), `aeba97a5b` (nit 6), `065c2b6be` (nit 8), `3940d055d` (nit 10),
`9628d36cd` (the report restatement finding 1 asked for, with nits 5/4's paperwork). Worktree clean;
`engines/qfn/serve/server.py` untouched, so `tools/saguaro/extract_qfn_engine.py` owed nothing (neither it
nor `serve/qfn_engine.py` is in any fix diff - the extractor only regenerates from the serve file).

## Blocker

**1. The uncommitted `generate.cpp` hunk. FIXED - committed, rebuilt, restated.**
The hunk (`:17495-17499` of the worktree) is exactly the reword nit 7 asks for - the unreachable
checkpoint-index branch that in HEAD would print `failed ()` with an empty reason now names what went
("idle slot N's checkpoint of M of its tokens is gone; its prompt reads from R") - so it was committed
(`93a14b575`) rather than reverted, which also disposes of nit 7. Then, as the finding demands: the tree
was rebuilt from the committed tip (`cmake --build scratch/build-p125v`, 473 targets, only the
pre-existing unused-`w` warning, log `scratch/build-p125v.build5.log`), the re-run says **ninja: no work
to do** - the binary is the committed tree - and `REPORT-p125v-admit-reuse.md`'s ":89-90" claim is
restated at the current tip (`9628d36cd`), together with every other line citation the fixes moved
(nit 5, below). `ctest -R "^admit_reuse_test$"` was run again on the rebuilt tree: **Passed**.

## Medium

**2. Mixed target on a mid-copy CUDA failure keeps `j.resume`. NOT FIXED (by scope) - stated in the report.**
The suggestion (`j.resume = 0` on any copy failure) is right when the copy fails *after* writing began,
but it also gives up a valid own-slot resume when `copy_slot_into` refuses before writing anything (its
destination/layout/carve validations) - the common failure - so "0 on failure" and "keep on pre-write
refusal" are different calls and the honest split needs `copy_slot_into` to report whether it wrote
(before its first call that can half-do something). That is a behaviour change on a failure path the
plan's runs cannot exercise (no GPU, no device), and the review files it as Medium with the card test as
the gate, not as a fix-first. What these commits do: `REPORT-p125v-admit-reuse.md`'s copy bullet no
longer promises what only pre-write refusals give - it says so in the open words the finding quoted
("holds only for pre-write refusals", mixed target open, old way's callers abort) - so the report cannot
mislead the card test the way finding 2 says the old words could.

**3. `keep` can turn a would-evict admission into a `BRE`. NOT FIXED - VRAM policy for the manager.**
A second `slot_admit_fit` pass with `keep = -1` before refusing means dropping the very conversation the
read then has to re-pick around (the source vanishes under the re-pick, which re-picks and finds nothing -
correct, but the pass is only worth it when the source is *the only droppable slot*, and where it pays it
buys back exactly the mangonel "below its floor ... given back" eviction the `keep` was added to stop).
The mitigation the review itself notes is in place (`server.py:2523-2541` re-parks, re-picks, and refuses
the request only after `BGEN_REFUSALS_MAX`). Whether the extra pass is a net win is a memory-policy call
to weigh against the card test's eviction counts - not a cheap nit, and not fix-first. Left open, stated.

**4. The plan's ladder is partly built. ACCEPTED AS SUCH - recorded, as the review asks.**
The review's fix for this finding is the acceptance itself ("acceptable, but it is a deviation from the
plan text and should be accepted as such"). Open question 5 of the report now ends: "**Accepted as a
conscious deviation** ... the rest of the ladder stays a separate change."

## Low / nits

**5. Report line drift. FIXED (`9628d36cd`).** Every citation re-derived at the fix tip: fast-lane
bail-out `:18036` -> `:18047` (the two fix commits added lines above it too), unused `w` `:16385` ->
`:16388` (with the drift itself noted, so the step-3 log's `:16385` and build4/build5's `:16388`
reconcile), and the file table's anchors moved with the commits (`adm_deepest_slot` :17369, the choice
before the fit :17448, the copy block :17489-17521, the admitted line :13868-13875, the finishes
:17942/:18663; `:14848`/`:14865`/`:15058`/`:13821` unchanged - they sit above every edit).
`.build4.log` is listed (the finding's unlisted log), now alongside `.build5.log`.

**6. `Source::self` dead in production. FIXED (`aeba97a5b`) by removal, the smaller of the two repairs.**
The alternative - letting the requested slot into `pick` and the copy - would be wrong: what it holds is
already its read's `resume`, searched in place by `adm_prepare` and `fl_take`. So `Source::self`,
`pick`'s `requested` parameter and the tie-to-self branch are gone (tie: lower index, unchanged between
two others), the header doc says the caller's `usable` excludes the requested slot, `generate.cpp`'s
call drops the argument, and the two `self`-only test cases go with the feature (15 checks -> 13; the
tie case stays, now slot 4 first still picking 0). Test rebuilt and re-run: **Passed**.

**7. Unreachable guard printing `failed ()`. FIXED with finding 1.** The committed hunk is the reword
(see finding 1); the branch stays - it guards the pick's index against a `checks` vector that cannot
have moved on this single-threaded path, and printing the reason costs nothing on a path that cannot run.

**8. `deepest` conventions. FIXED (`065c2b6be`, doc only).** `pick` matches the engine (all four call
sites - the solo request's `yarn_skip`, `ConversationCache::best`, `adm_prepare`'s own-slot search,
`pick` - pass the deepest **checkpoint** and check the live/whole state outside the rule), so the drift
was the doc: `yarn_plain_skips`'s comment now says "the deepest of that conversation's CHECKPOINTS ...
the live/whole state is checked by the caller outside this rule", and `pick`'s own doc says "shallower
than the deepest of that slot's checkpoints". No code moved.

**9. Tests cover `pick` only. UNCHANGED - deliberate.** The plan's step 3 scopes the unit test to "a
pure function choosing the source from slot states, like `park_policy_test`", and the review agrees it
"matches PLAN step 3"; `copy_slot_into`, the fit's `keep`, the `fl_take` bail-out and the log clause are
device/queue-bound and ride the manager's card test (open question 1), which is the real gate. Adding
stubs to fake them would test the stubs.

**10. Trace line understates. FIXED (`3940d055d`, comment only).** The note the finding says to add
"when the trace is next touched" is now at the line itself in `generate.cpp` (`adm_decide`, above the
`BGEN %d: ... another cache` fprintf): it is the caches the *decision* compared; the record of what the
read got is the taking-line and the ", reused from" clause. Report open question 6 points at it.

## Runs (plan-named modules only, one at a time; no GPU, no server, no full suite)

- `cmake --build scratch/build-p125v --target admit_reuse_test` after nit 6, and the full
  `cmake --build scratch/build-p125v` after all fix commits (log `.build5.log`, one pre-existing
  warning) - then again: "ninja: no work to do", the binary is the committed tree.
- `ctest -R "^admit_reuse_test$" --output-on-failure --test-dir scratch/build-p125v` after nit 6 and
  again after the full rebuild - **Passed** both times; the binary prints `admit_reuse_test: 13 checks`.
- No Python module run: the serve side is untouched by every fix (no `server.py`/`qfn_engine.py` diff),
  same reasoning as step 3's report.
