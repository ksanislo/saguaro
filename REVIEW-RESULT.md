# REVIEW-RESULT - batch-slots-regrow, third pass (the re-review's FIX-FIRST pass verified)

**Verdict: MERGE**

The two commits since the last review are exactly the prescribed dispositions: 8ac17ab04 fixes the MEDIUM
finding (the failed re-call of init_slots) and 85b1bb991 fixes the warning-text nit; 88650de06 is the
FIX-REPORT. Both code fixes are verified correct in the tree, every gate was re-run here and is green
(HIP 101/101 + 82/82 rc 0; CUDA 13.1 sm_75 0 errors with saguaro-qfn linked; the plan's slot_regrow_test
30 checks 0 fails direct and ctest rc 0). No new finding. Nits 2 and 3 stay open as the last review's own
scope decisions (grouped mode is not named by the plan; the plan's test requirement is the gpu::fake book
test, which passes) - observations below, not blockers.

## The fix under review (8ac17ab04), checked line by line

The re-callable `init_slots` (engines/qfn/src/core/verify.cpp:4455) now allocates the NEW commit staging
and batch arena into locals FIRST and touches the OLD state only on success:

- verify.cpp:4552-4560 - `mapped()` into locals `nh`/`nm`; on failure the just-allocated host mapping is
  freed (`if (nh != nullptr) host_free_guarded(nh)` - correct: `mapped()` at verify.cpp:488-501 allocates
  the host buffer and THEN takes the device pointer, so a failure can leave `nh` allocated and nothing
  else to release) and `slot_sp_.swap(kept_sp)` puts the sampling back. The OLD `h_commitb_`/`m_commitb_`,
  `arena_b_`/`commitb_`/`tail_snap_b_`, `slots_` and `slot_sp_` are untouched.
- verify.cpp:4562-4567 - `routed_cudaMalloc` failure: `nh` freed, sampling swapped back, same intact-old
  state. The last review's crash window (stage_batch writing the commit record through null at verify.cpp:5050,
  sample_rows indexing the emptied vector, for the whole retry_s) is closed: a failed attempt now leaves the
  verifier exactly as it was, which is the branch's own promise.
- verify.cpp:4568-4585 - only on success: the stream settles (cudaStreamSynchronize, drop_host_graphs'
  own rule), the batch graph pairs (exec_bm_/commit_bm_/bm_used_) drop, the OLD mapping and arena free, and
  the new buffers install. The previous pass's no-stale-graph / no-leak mechanism (5bcead57f, FIX-REPORT
  finding 1) is preserved in full, reordered.
- The bias state on the failure path is also safe: the bias was already re-arranged at verify.cpp:4491-4514
  (host figures kept and moved into the new-size vectors, device pointers freed and nulled), and a null
  `slot_bias_dev_` makes the next window re-upload the kept figure - no window runs between the failed
  re-call and the retry because the re-call is the book's own place hook on the serve thread.
- First-init behaviour-identical (kept_sp empty, `h_commitb_ == nullptr` skips the free block, locals
  install); the Metal path (verify.cpp:4539-4546) restores kept_sp by copy and never reaches the new code.

85b1bb991 (slot_regrow.hpp:118-121): the still-short warning text now says "retrying every %.0f s until it
fits" - honest for both a held-memory and a gate-blocked failure, which the hook's single -1 cannot
distinguish. Behaviour unchanged; the test's assertion holds (30/30 re-run here).

## Gates re-run here (CPU only, no card touched; logs under scratch/review3/)

1. **HIP syntax check** (mandatory): `python3 tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax
   --ggml .../llama.cpp-3cf03257 --arch gfx1201 -j 16` - rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP
   compiles clean for gfx1201" (scratch/review3/hip-check.log).
2. **CUDA build** (compile only, cards hidden with CUDA_VISIBLE_DEVICES=): fresh configure under
   scratch/build-cuda-r3 with the setup's own line plus -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc,
   sm_75, -DMAYA_BUILD_TESTS=ON (scratch/review3/cmake-configure-r3.log rc 0). Two environment notes, both
   consistent with what earlier passes recorded: (a) this (regrown) worktree has no third_party/llama.cpp,
   so the pinned ggml was taken from ../toolchains/llama.cpp-3cf03257 - the same checkout and the same
   commit (3cf03257) as third_party/ggml/VERSION.txt and the HIP check's toolchain; (b) the all-targets
   ninja pass again exhibited the tree's known edge-skipping quirk (exits rc 0 mid-list), so strata_engine
   and saguaro-qfn were built as explicit targets, as FIX-REPORT's observation prescribes. Results:
   strata_engine (136 edges) built clean - the branch's touched translation units carry exactly the three
   pre-existing unused-variable warnings in verify.cpp (1478, 1485, 4229; byte-identical in base
   44f97cb49) and none in generate.cpp or slot_regrow.hpp; saguaro-qfn linked at 117,773,576 bytes,
   0 errors (scratch/review3/cuda-strata-engine.log, cuda-saguaro-qfn.log). No GPU binary was run.
3. **The plan's test** (slot_regrow_test, run one at a time): direct run 30 checks, 0 fails, rc 0
   (scratch/review3/slot-regrow-direct.log); `ctest -R '^slot_regrow_test$'` rc 0, 1/1 passed
   (scratch/review3/ctest-slot-regrow.log). The binary was built from the current HEAD's sources
   (newer than slot_regrow.hpp @ 85b1bb991 and the untouched test cpp).

## The brief's checks

- **Correctness**: no new bug found. The fix's failure paths leave the verifier consistent (above); the
  success path keeps the previous pass's ordering guarantees; the nit fix changes only a string.
- **Feature OFF / everything-fits unchanged**: note_load books nothing unless placed >= 1 and wanted >
  placed; step is a no-op with no debt; the first init_slots call and the Metal path are behaviour-
  identical (verified above); the driver grows only when INFO batch_slots=N outgrows self.batch.
- **Locks / threads / stdout**: unchanged since the last review's clean pass - the book is lock-free and
  serve-thread-only, the gate (regrow_ok) is the slot_waits predicate and the serve thread launches the
  reads, the placed-late carrier is one write(2) per line. 8ac17ab04 adds no lock and no thread.
- **Generated file**: serve/qfn_engine.py IS the driver's source in this tree (its header: "This file is
  the source: edit it directly"; engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py do
  not exist - re-verified here), edited directly as the RULE requires.
- **Tests exercise the change**: slot_regrow_test drives the book on the gpu::fake card's own figures
  (the foreign grab and the carves both count against the card), the plan's verbatim lines, the request
  served on a late slot, and the no-change scenario - the plan's own test shapes.
- **No paths outside the repo, no secrets**: the diff touches 10 files, all in-repo (CMakeLists.txt, the
  engine's five files, the two serve files, the three reports); nothing else.

## Plan conformance (every numbered requirement, done = commit)

1. Read 1.4's memory runtime and the QFN slot-session allocation first; port QFN's design, say where it
   has none - **done** (f44f02b20 + REPORT's "Where QFN has no design": QFN has never retried a placement;
   the book reuses the pressure CLEAR event and the park tick's pace, and the header says so).
2. Slots that did not fit are owed, not dropped; retry on the memory runtime's free event where 1.4 has
   one, periodic otherwise (every 10 s while short) - **done** (note_freed on the CLEAR, retry_s = 10 s
   on the park tick; f44f02b20 + f7fb9dae9; test scenarios A and B).
3. One slot session per card at a time - **done** (step places at most one per call; the test places the
   12 owed slots one per step).
4. Log each one placed ("--batch: slot N placed late: M of W") - **done** (the plan's line verbatim;
   asserted in the test).
5. Never refuse or stop over it (D-041/D-044) - **done** (failure keeps the debt, backs off, warns once
   per episode; nothing refuses).
6. Test: gpu::fake, a card that starts short and frees later - all slots placed, a request served on a
   late slot; no change when everything fits at load - **done** (27baa2df8; 30 checks, re-run green here).
7. CUDA build + CPU tests, no card - **done** (re-run green here; the GPU-end-to-end checks are the
   manager's, listed below).
8. Commits on the local branch - **done** (13 commits 44f97cb..HEAD; pushing is the manager's job per the
   brief - not a finding).
9. The two FIX-FIRST passes' findings (review 1: the stale batch graphs, the wiped sampling, the late
   slot's TurnHold dir; review 2: the failed re-call's null-staged verifier) - **all done** (5bcead57f,
   0ca5a3de6, 4bff2d31f, 8ac17ab04), each verified in code across the passes.

## Observations (not blockers; the last review already dispositioned them)

- Grouped mode books no debt (generate.cpp's grouped-load path): the plan does not name grouped mode and
  the REPORT says the incident was ungrouped; the prod log carries no cmdline, so the manager should
  confirm grouped-ness on the production box before crediting the branch with closing the incident.
- No CPU test drives the driver's _grow_slots directly (serve/qfn_engine.py:1420); reviewed correct in
  the last pass and covered end to end by the manager's card 5.

## GPU / card checks left to the manager (none runnable here - no card, by rule)

1. The late budget add against an open expert cache: a slot DOES place once the memory frees (the
   incident's shape, end to end).
2. init_slots re-init under a live serve: a mid-decode logit_bias request's bias survives the grow and
   its end line still says its rows.
3. The gate under continuous load: the 10 s retry finds clean windows and the owed slots go in, the
   placed-late lines appear.
4. The MTP drafter's late bind (prepare_rounds / reserve_prefill between windows).
5. The driver's room wait: 8 agents queued behind 1 slot -> late placement -> a waiting request served on
   the late slot, standalone and shared-server (_VlenLines fold).
6. The failed re-call's retry window (review 2's card): the old verifier stays intact and the old slots
   keep answering; an ASan pass on the re-call path if one exists.
7. The grouped-ness check above.

Rules checked: D-041, D-044, D-008 (plans/arch-next/SPEC-saguaro.md is not in this worktree - re-verified
here; the ids are the PLAN's and REPORT's).