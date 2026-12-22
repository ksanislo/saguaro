# FIX-REPORT - batch-slots-regrow, the re-review's FIX-FIRST pass (REVIEW-RESULT.md 627fedd45)

This report supersedes the previous pass's FIX-REPORT.md (74b41be74), which stays in the git history. Every
finding and nit of the re-review is dispositioned below: fixed, or why not. All work here was CPU-only - no
CUDA/HIP test binary, no engine, no nvidia-smi; the cards were not touched. GPU-side obligations are listed at
the end for the manager.

## Finding

### MEDIUM (crash on the error path) - a failed re-call of init_slots freed the batch buffers before re-allocating them - FIXED (8ac17ab04)

The re-callable `Verifier::init_slots` (engines/qfn/src/core/verify.cpp) freed the OLD commit staging and
arena, and emptied `slot_sp_`, BEFORE allocating the new ones - so when `mapped(...)` or `routed_cudaMalloc`
failed, under exactly the memory pressure this feature targets, the verifier kept the OLD valid `slots_` but
carried a null `h_commitb_`/`m_commitb_`/`commitb_`/`tail_snap_b_` and an empty `slot_sp_`: `stage_batch`
wrote the commit record through null (SIGSEGV), `sample_rows` indexed the emptied vector (UB), and the kept
sampling figures were lost with the local `kept_sp` - for the whole retry_s window, breaking the branch's own
"a failed attempt leaves the engine exactly as it was" promise.

What changed, exactly the review's prescribed reordering (allocate-before-free):

- the NEW staging and arena are now allocated into locals (`nh`/`nm` via `mapped`, `d` via
  `routed_cudaMalloc`) FIRST, while the OLD buffers are still allocated and valid;
- on EITHER allocation failure: the just-allocated staging is freed when `mapped` failed after its alloc
  (the `cudaHostGetDevicePointer` step - `nh` non-null, no leak), `kept_sp` swaps back into `slot_sp_` (the
  kept sampling figures are never lost), and the function returns false with the OLD staging, arena, `slots_`
  and `slot_sp_` completely untouched - the old slots keep answering batch windows through the whole retry
  window and the book's retry is honest;
- only on success: the stream settles (`cudaStreamSynchronize(cs_)`), the batch graph pairs
  (`exec_bm_`/`commit_bm_`/`bm_used_`) are destroyed, the OLD staging (`host_free_guarded`) and arena
  (`cudaFree`) are freed, and the NEW buffers install - the previous pass's finding-1 mechanism (no stale
  graphs, no leak) is preserved in full;
- `kept_sp.swap(slot_sp_)` stays where it was (before the Metal branch), so the Metal path and the first-init
  path are behaviour-identical (first init: `kept_sp` empty, the free block skipped, the swap-backs no-ops).

The `dwin_` guard, the `released_` skip and the free block's `h_commitb_ != nullptr` idempotence stay correct
under the reordering, as the review noted. One trade-off, said plainly: allocate-before-free briefly holds
OLD and NEW buffers at once, so under extreme pressure an allocation can fail where free-then-allocate might
have squeezed through - but that failure is now safe (the debt stands, the retry runs, the old slots serve).
There is no ordering that both frees first and restores on failure, and the review prescribed this one.

Gates re-run here for the fix (CPU only): `verify.cpp.o` and `generate.cpp.o` rebuild clean under the CUDA
13.1 sm_75 configure in scratch/build-cuda (the only warnings the three pre-existing unused-variable ones,
1478/1485/4229, byte-identical in base); `saguaro-qfn` relinked via an explicit target build - the tree's
known stale-relink quirk skipped it on the all-targets pass, as the previous FIX-REPORT observed (117,773,576
bytes); `slot_regrow_test` 30 checks 0 fails (direct binary and `ctest -R ^slot_regrow_test$`, rc 0 both);
the mandatory HIP syntax check 101/101 + 82/82 clean for gfx1201, rc 0 (scratch/hip-check-fix.log).

## Nits

1. **The still-short warning misnames a gate-blocked attempt as "the memory is held" - FIXED (85b1bb991).**
   The review called it "not worth a cycle on its own"; it was cheap enough to take alongside the finding.
   The book cannot tell a held-memory failure from a gate-blocked one (`regrow_ok` false, an admission read
   beside the slots) from the place hook's single -1, so instead of threading a reason through the hook API
   the text now names no cause: "retrying every %.0f s until it fits (warn and go on: D-041)" - honest for
   both. The header comment says why. The behaviour (back off `retry_s`, retry, never refuse, warn once per
   episode) is unchanged and the test's assertion (the warning names the shortfall, "4 of 16", once) still
   holds - `slot_regrow_test` re-run after the change: 30 checks, 0 fails.

2. **Grouped mode and window-clamped loads book no debt - NOT FIXED, the review's own scope call.** The
   review marks it "a scope decision, not a coder fix": the plan does not name grouped mode, the REPORT says
   the incident was ungrouped, and `ref/prod-1slot-20261220.log` carries the six shortfall lines but no
   command line, so grouped-ness is not provable from the worktree. Changing it here would widen the feature
   past the plan on a guess; the manager should look at the full prod log or the process cmdline before the
   branch is credited with closing the incident (the manager's card list).

3. **No CPU test exercises the driver's `_grow_slots` directly - NOT FIXED, covered by the manager's card.**
   The review reviewed the driver growth correct (list-extension + `slot_cv.notify_all()` under the lock, the
   room waiters' live `range(self.batch)` re-check picking the new slots up) and the plan's own test
   requirement is the gpu::fake book test, which passes (scenario A/B/C, 30 checks). The manager's card item
   5 (the driver's room wait, both paths) covers it end to end; adding a second test the plan does not name
   would be scope creep.

## GPU tests left to the manager (nothing here touched a card)

- **The review's new card, for the fixed error path**: a late placement whose staging or arena allocation
  fails (the card still tight after the phase-1 carves) must leave the verifier's OLD staging, arena, `slots_`
  and `slot_sp_` intact - batch windows over the old slots keep answering through the whole retry window (no
  fault, no sampling flip) - and the next attempt places once the memory is there. An ASan pass on the re-call
  path, if the manager has one, would pin the free.
- The review's five standing cards (the late budget add against an open expert cache; `init_slots` re-init
  under a live serve with a biased request; the gate under continuous load; the MTP drafter's late bind; the
  driver's room wait end to end, both INFO paths) and the previous FIX-REPORT's four (the stale-graph
  re-capture after a grow; the sampling kept across a grow; the late slot's turn save landed; the deferred-
  window guard under spec-pipe load) all stand.
- The manager's production check for nit 2 (grouped-ness of the incident run) stands.

## What was NOT done, and why

- No GPU binary was run, no engine started, no nvidia-smi: the build tree (scratch/build-cuda, CUDA 13.1
  sm_75) compiled and CPU tests only, per the brief.
- No path outside the worktree was read, listed or written; temp files and logs live under scratch/
  (scratch/hip-check-fix.log).
- No BLOCKED.md: every finding and cheap nit was actionable here; the two not-fixed items are the review's
  own scope decisions for the manager, recorded above.