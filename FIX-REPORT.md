# FIX-REPORT - hy4-draft-144 review fix pass 2 (re-review: MERGE-WITH-NITS)

Fix pass over the re-review (REVIEW-RESULT.md, verdict MERGE-WITH-NITS) on branch saguaro/q1-hy4-draft-144. The
re-review closed every prior finding (F1, F2's CPU half, N1) and left two cosmetic doc-staleness nits, both
introduced by the previous fix pass's merge and test addition. This pass fixes both and changes **no code**: the
only file edited is `docs/design/HY4-ON-HOST.md`. No GPU touched: the one run here is the plan-named CPU test;
the card runs are listed at the end for the manager. All work in the worktree, logs under scratch/, relative
paths only.

## Finding -> what changed

- **Nit 1 (design doc's "Unit 6 in detail" `store.cpp` citations drifted ~50 lines when int-144 merged;
  docs/design/HY4-ON-HOST.md:158-162)**: **fixed.** The five citations refreshed to the post-merge lines, each
  re-verified by me against `runtime/conv/src/store.cpp` before the edit: `:1117` -> `:1159` and `:1169` -> `:1211`
  (the save's `u64((uint64_t)(int64_t) r.mark)` in the full and growing-file plans), `:1551` -> `:1603`
  (`mount_root` copies the root's mark, `r.mark = root.mark`), `:1649` -> `:1700` (restart zeroes it, `r.mark = 0`),
  `:2034` -> `:2085` (load restores it from the older save, `r->mark = got->first.mark`). The mechanism is untouched;
  only the line numbers moved with the merge. Commit `34f05b67ad`.
- **Nit 2 (design doc's test counts stale after the F2 addition; docs/design/HY4-ON-HOST.md:184-189)**: **fixed.**
  "186 checks" -> "191 checks" and "turns 8 of them red" -> "turns 9 of them red", matching the fix report of the
  previous pass and the re-review's own re-run. Same commit `34f05b67ad`. The REVIEW's note that REPORT's own
  Verification section still reads 186 is not a finding ("expected, it is a pre-fix-pass snapshot"), so REPORT-
  hy4-draft-144.md is deliberately left as-is.
- **Prior F1 / F2 / N1 / N2**: no action in this pass - the re-review closed them (the prior FIX-REPORT, superseded
  by this file's scope note below, maps each; see git history, commit `f0dd73ff4d`).

## What was run here (no GPU; the cards serve other work)

- **The plan-named test**: `hy4_spec_test` (CPU only - FakeEngine + `runtime/conv/src/store.cpp`, no CUDA engine
  linked), rebuilt from the tree as it stands and run: **191 checks, 0 failed, exit 0** (scratch/fix-run.log) -
  confirming the count this pass wrote into the design doc. The test removes its `/tmp` folders itself
  (models/hy4/tests/hy4_spec_test.cpp:247, :995, per ref/RULES.md line 13).
- **HIP**: not needed for this pass - the only changed file is a Markdown design doc, which has no HIP part (no
  entry in the HIP database). The branch's HIP-relevant files (`src/hy4/hy4_model.cu`, `models/hy4/hy4_family.cpp`)
  are unchanged since the re-review's 2/2-clean `-fsyntax-only` run for gfx1201; the one-time configure's database
  is reused if any check is ever needed, the full sweep never restarted here.
- **CUDA**: not needed for this pass - no source file the CUDA build compiles changed (a `.md` edit only); the
  `hy4_model` target was clean on nvcc 13.1 at the re-review and nothing since touches its inputs. Nothing to
  rebuild or defer.
- No engine started, no card touched, no CUDA/HIP test binary run; nothing outside the worktree read or written.

## GPU / card tests left to the manager (none run here; the cards serve other work)

Unchanged from the re-review's list (items 1-7), since no code changed in this pass:

1. Build the family (CUDA, touched targets, `-j6`): `cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release
   -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_HY4=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` then
   `cmake --build scratch/build-card --target saguaro-model -j6`.
2. `--draft 0` vs `--draft 3`, same chats/seeds: identical accepted text; with `--draft 3` the two drafter load
   lines appear and the draft phase shortens - the measurement that decides whether `--draft` stays 0 by default.
3. Several chats drafting at once (`--draft 3 --parallel 4`, 4+ chats): identical answers to single chats; no chat's
   drafts move another's.
4. Park and restore on a card (`--session-dir`): the Store carries the mark; the resumed chat's first proposal has
   the block's gap empty.
5. `hy4_host_check` (`EXCLUDE_FROM_ALL`, build by name; sets `cfg.draft = 0`): `--mode engine` and `--mode host`
   one-line-a-token hashes must be the same file (also covers the feature-OFF state-identity, N1).
6. **(F2 card half)** A partly-refused verify window followed by a width-1 step: no rejected-cell recurrent state
   (trunk rows latent/pool/rings, `hring`, MTP rows) readable afterwards - the RULES line 15 / ik2-Inkling fault
   class. The CPU half is pinned (hy4_spec_test.cpp:458-475).
7. **(F1, over the merged Store)** Item 4 again, to confirm int-144's `StatePart` copy path carries the unit's
   `hring`/`mtp_ring` ring parts (`ring = 0`, whole-part copy) and the mark/book survive a park across it.

## Commits

- `34f05b67ad` hy4 unit 6: refresh design doc's store.cpp citations and test counts (review nits 1, 2)
- this FIX-REPORT.md (tracked file, plain commit; RULES line 14's tree-entry conflict remains the manager's to
  reconcile, as the previous review framed it)

Nothing pushed (the manager's job). No BLOCKED items: every finding of this re-review is fixed here.