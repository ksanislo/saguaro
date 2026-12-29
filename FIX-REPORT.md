# FIX-REPORT - hy4-draft-144 review fix pass

Fix pass over REVIEW-RESULT.md (verdict FIX-FIRST) on branch saguaro/q1-hy4-draft-144. No GPU touched: every run
here is a CPU build/test or a -fsyntax-only compile; the card runs are listed at the end for the manager. All work
in the worktree, logs under scratch/, relative paths only.

## F1 (FIX-FIRST) - the plan's "FIRST merge saguaro/q1-int-144 into your branch" was not performed

**Fixed.** `git merge --no-ff saguaro/q1-int-144` -> commit `94189a97e6`, clean (no conflicts). Re-verified the
review's orthogonality claim myself: `git diff 20f402e0ba..saguaro/q1-int-144 -- src/hy4 models/hy4` is empty, so
the merge changes no file this unit touched.

The substantive concern - int-144's new `StatePart::ring`/`ring_live` (include/saguaro/model/model.hpp:129-132) and
the unit's `hring`/`mtp_ring` fixed ring parts never setting them (models/hy4/hy4_spec.hpp:294-309) - traced through
the merged Store (runtime/conv/src/store.cpp):

- `ring == 0` means "the part's bytes are kept whole": `fixed_spans` returns `{{0, bytes}}` (store.cpp:70),
  `part_bytes` returns the whole `fixed_bytes` (store.cpp:254), and `fixed_in` accepts any size up to the region
  (store.cpp:268). So checkpoint/park/save copy `hring` and `mtp_ring` whole and restore them at the same offsets -
  correct by construction for the engine's `p % ring` addressing, and consistent with the unit's memory booking
  (hring_b / mtp_ring_b as fixed_bytes).
- The mark rides `SeqView::mark` - the record's own slot, which the Store carries through parks and saves
  independently of any part copy (store.cpp:1649 zeroes it on create; the unit's step-4 test pins the restored
  mark at the fed's end). The book is the family's per-conversation map, refilled from the request's tokens at the
  next proposal.

**Decision: `ring`/`ring_live` stay 0 on the new parts.** Setting them is a copy-size optimization (only the live
rows copied for a checkpoint/park/file) whose correctness depends on the engine's post-restore read window - how
many rows back the MTP block reads after a restore at position n, and whether `mtp_catch_up` re-derives everything
older. That is engine behaviour only a card run can confirm (the manager's test 7 below), and a wrong `ring_live`
would silently drop rows the engine reads. The whole-part copy is the safe default int-144 provides for parts that
predate the fields, so the merge closes F1 without a code change here.

Post-merge verification (no GPU): hy4_spec_test rebuilt and re-run - **186 checks, 0 failed** (scratch/
fix-merge-test.log), matching the review's re-run; CUDA `hy4_model` target clean (scratch/fix-cuda-build.log);
HIP `-fsyntax-only` of the two branch-changed files the HIP database carries - `src/hy4/hy4_model.cu` and
`models/hy4/hy4_family.cpp` - **2 of 2 clean** for gfx1201 (scratch/fix-hip-check.log), through the one-time
configure's compile_commands.json (scratch/hip-syntax/configure/, reused - the full sweep was not restarted). The
merge touched no src/hy4 or models/hy4 file; it did touch include/saguaro/model/model.hpp, which the host-side
headers include, so the re-checks above cover the merged tree.

## F2 (High) - a width-1 step after a partly refused window must roll back every recurrent state, and be tested

**CPU half fixed; card half listed for the manager.** Added to hy4_spec_test's unit-6 block (models/hy4/tests/
hy4_spec_test.cpp, after the two-of-three keep): a width-1 `run_window` at the kept end (pos 9), checking that it
asks one cell (`forward_want == 1`), binds at the kept end with the kept-end mark (`mark_seen == 9`) and the book's
complete tokens, owes no further catch-up (`catch_calls` still 1 - `keep_window`'s `mtp_catch_up` already re-derived
the block's rows to the kept end), and leaves the refused cell's token (2107) nowhere readable - not in the tail
(`tail[9 % 8]` still -1), not in the book (still 9 tokens), and not in the tail the next forward reads (`en.seen`
holds no 2107). Five new checks; hy4_spec_test **191 checks, 0 failed** (scratch/fix-f2-test.log).

Fail-before re-proved here: reverting `seat_view`'s `v.mtp_done = mark` ride (models/hy4/hy4_run.hpp:46) turns
**9** checks red, among them the new one (hy4_spec_test.cpp:471, `en.mark_seen == 9`); the edit was restored
(scratch/fix-f2-failbefore-test.log, then a clean 191/0 re-run).

The half that needs a card - that the refused cells' trunk rows (latent/pool/rings), `hring` and MTP rows leave
nothing readable after a partly refused window followed by a width-1 step (the engine's "written again by the next
call there" contract, models/hy4/hy4_run.hpp:166-168) - is the manager's run, item 6 below (binding ref/RULES.md
line 15, the ik2/Inkling fault class).

## N1 (nit) - the feature-OFF path fills the drafter's book and may set SeqView::mark

**Fixed.** models/hy4/hy4_family.cpp:230 - the book's token append and the `put_mark` in `prefill` are now gated
on `p_->drafter` being present, so with drafting off the book keeps no tokens and the mark is never written: the
OFF path is byte-identical in state as well as in output (commit `c75e0e49b1`). The reads that ride the view
(`mark_of`, `find`) stay ungated and are inert when off: an empty book gives no tokens and the Store's mark stays
0, which `bind_state` forces to 0 anyway (src/hy4/hy4_model.cu:13989, as the review traced).

No CPU test pins this: `prefill` compiles only under `HY4_FAMILY_ENGINE` and hy4_spec_test builds without the
engine. The gate compiles clean in the CUDA build of `hy4_model` (hy4_family.cpp with HY4_FAMILY_ENGINE=1,
scratch/fix-cuda-build.log, rc 0, no warnings), and the feature-OFF byte-identity on a card is the manager's
`hy4_host_check` run (item 5 below, which sets `cfg.draft = 0`).

## N2 (nit) - REPORT-hy4-draft-144.md committed with -f against ref/RULES.md line 14

**Not changed - a manager action, as the review itself frames it.** Line 14 ("REPORT-, REVIEW-RESULT, FIX-REPORT
and PLAN- files are never committed into the branch's tree") conflicts with this plan naming REPORT a deliverable
and with the branch's precedent (the report commit says so; the repo's local exclude carries single-file entries).
The review flagged it "so the manager can reconcile" - removing the tracked REPORT here would contradict the plan's
deliverable row the review's own conformance table cites as done. This fix pass's instruction explicitly requires
committing FIX-REPORT.md, so it is committed with `git add -f` on the same precedent (the repo exclude carries a
FIX-REPORT.md entry). The reconciliation - amend RULES line 14 to name the plan-deliverable exception, or `git rm
--cached` the reports at merge - is the manager's.

## What was run here (no GPU; the cards serve other work)

- Merge: `git merge --no-ff saguaro/q1-int-144` (commit 94189a97e6), clean; orthogonality re-verified (empty diff
  over src/hy4 and models/hy4).
- hy4_spec_test (the plan-named test, CPU only - FakeEngine + store.cpp, no CUDA engine linked), built and run
  after the merge: 186/0; after the F2 addition: **191 checks, 0 failed**. Fail-before for the new checks proved
  by a scratch edit of hy4_run.hpp:46 and restored. Logs: scratch/fix-merge-build.log, scratch/fix-merge-test.log,
  scratch/fix-f2-build.log, scratch/fix-f2-test.log, scratch/fix-f2-failbefore-{build,test}.log.
- CUDA, only the target the changes touch: `hy4_model` (the family over the engine; compiles hy4_family.cpp with
  HY4_FAMILY_ENGINE=1 - the N1 fix - and pulls maya-hy4, which carries src/hy4/hy4_model.cu), nvcc 13.1, `-j6`,
  `nice -n 10`. **Clean, rc 0, no warnings** (scratch/fix-cuda-build.log). hy4_model.cu itself was not recompiled:
  the merge changed no src/hy4 file and hy4_model.cu does not include the changed model.hpp (verified - only the
  host-side headers do).
- HIP, only the branch-changed files, `-fsyntax-only` through the one-time configure's compile_commands.json
  (scratch/hip-syntax/configure/, reused; the 753-file sweep was NOT restarted): `src/hy4/hy4_model.cu` and
  `models/hy4/hy4_family.cpp` - **2 of 2 clean** for gfx1201 (scratch/fix-hip-check.log). Files with no HIP part,
  stated as the review stated them: the changed headers (hy4_state.hpp, hy4_model.hpp, hy4_spec.hpp, hy4_run.hpp,
  hy4_draft.hpp, hy4_family.hpp) have no standalone HIP part - they are covered through those two includes - and
  models/hy4/tests/hy4_spec_test.cpp has no HIP part (a CPU test; no entry in the HIP database, verified).
  models/hy4/tests/hy4_host_check.cpp is not changed by this branch (as the review noted), so it needed no check.
- No engine started, no card touched, no CUDA/HIP test binary run; nothing outside the worktree read or written
  (the test's own /tmp scratch is the test's, cleaned by it per ref/RULES.md line 13).

## GPU / card tests left to the manager (none run here; the cards serve other work)

From REVIEW-RESULT's list, with the fix pass's state noted:

1. Build the family (CUDA, touched targets, `-j6`): `cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release
   -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_HY4=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` then
   `cmake --build scratch/build-card --target saguaro-model -j6`. (The hy4_model target is clean here; the full
   saguaro-model link is the manager's.)
2. `--draft 0` vs `--draft 3`, same chats/seeds: the accepted text must be identical; with `--draft 3` the two
   drafter load lines appear and the draft phase shortens - the measurement that decides whether `--draft` stays 0
   by default.
3. Several chats drafting at once (`--draft 3 --parallel 4`, 4+ chats): identical answers to single chats; no
   chat's drafts move another's.
4. Park and restore on a card (`--session-dir`): a chat parked mid-answer and resumed - the Store carries the
   mark, the resumed chat's first proposal has the block's gap empty.
5. The engine-vs-host harness `hy4_host_check` (`EXCLUDE_FROM_ALL`, build by name; it sets `cfg.draft = 0`):
   `--mode engine` and `--mode host` one-line-a-token hashes must be the same file. **This also covers the
   feature-OFF byte-identity, now state-identical too (N1).**
6. **(F2)** A partly-refused verify window followed by a width-1 step: show no rejected-cell recurrent state
   (trunk rows, `hring`, MTP rows) is readable afterwards - the RULES line 15 / ik2-Inkling fault class. The CPU
   half is pinned now (hy4_spec_test.cpp:458-475); the trunk-row rollback is this run.
7. **(F1)** After the int-144 merge (done here, commit 94189a97e6): the park/restore card command (item 4) again,
   to confirm int-144's StatePart copy path carries the unit's `hring`/`mtp_ring` ring parts and the mark/book
   survive a park across it. The parts declare `ring = 0` (whole-part copy - see F1 above); if the card run shows
   it sound, a follow-up may declare `ring`/`ring_live` to copy only the live rows, priced against the engine's
   post-restore read window.

## Commits

- `94189a97e6` Merge branch 'saguaro/q1-int-144' into saguaro/q1-hy4-draft-144 (F1; the plan's FIRST item)
- `c75e0e49b1` hy4-draft-144 REVIEW N1: prefill's book/mark writes gated on the drafter (N1)
- `c89945684c` hy4-draft-144 REVIEW F2: the width-1 step after a partly refused window pinned by test (F2's CPU half)
- this FIX-REPORT.md (committed with -f per the branch's report precedent - see N2)

Nothing pushed (the manager's job). No BLOCKED items: every finding is fixed here or, for the two card-only
halves (F2's trunk-row rollback, F1's park/restore over the merged Store), handed to the manager with the exact
command and what the run must show - never deferred as "later", listed as the card work they are.