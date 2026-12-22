# FIX-REPORT - batch-slots-regrow (the FIX-FIRST pass)

The review (REVIEW-RESULT.md, verdict FIX-FIRST) found three correctness bugs in the late-placement path
this branch ships, plus two nits. All three findings are fixed and the nits are closed; every fix is its
own commit on `saguaro/q1-batch-slots-regrow`. No GPU was touched: the gates below are the HIP syntax
check, a compile-only CUDA build, and the plan's CPU-only gpu::fake test. Nothing was blocked.

## Finding -> what changed

### Finding 1 (HIGH) - the verifier's captured batch graphs were not invalidated when a late slot re-inits the arena (verify.cpp)

**What the review found.** `init_slots` becomes re-callable on this branch; the re-call re-allocates the
commit staging (`h_commitb_`/`m_commitb_`) and the batch arena (`arena_b_`/`commitb_`/`tail_snap_b_`) but
never drops the cached batch graphs. Their key `bkey(rows, S, hbase)` is unchanged across a re-call, so a
later window reusing a pre-regrow layout replays a graph that reads the OLD `m_commitb_`/`commitb_`/
`tail_snap_b_` while the host writes the NEW `h_commitb_` and `spec_spans` reads the NEW `tail_snap_b_`:
the slot's running state takes a stale or zero record - silent session-state corruption (the old arena
leaked, still mapped). `drop_host_graphs` is the only clearer and a re-init never raises the epoch.

**What changed** (commit `5bcead57f`, verify.cpp `init_slots`):

- On a re-call (`h_commitb_ != nullptr`, i.e. after a first `init_slots`), before the staging and arena
  are re-allocated:
  - the stream settles (`cudaStreamSynchronize(cs_)` - `drop_host_graphs`' own "never free a buffer a
    queued graph may still read" rule; an async commit may still be queued on `cs_`: the commit graph, the
    `commit_done_` event and the watch path all ride `cs_`, so the sync covers every queued writer of the
    staging/arena),
  - the batch graph pairs are destroyed and the maps cleared (`exec_bm_`, `commit_bm_`, `bm_used_`), so
    the next window re-captures against the new buffers (`capture_batch`/`capture_commit_batch` find the
    key missing; `commit_deferred` already re-captures a missing commit graph),
  - the OLD `h_commitb_`/`m_commitb_` pinned host mapping is freed (`host_free_guarded` - the pair
    `mapped()` allocates through and `~Verifier` frees through) and the OLD `arena_b_` freed (`cudaFree`,
    `~Verifier`'s own pair); all five pointers reset. **This closes the nit the review folded in here**:
    the old host mapping leaked too (`mapped()` never freed a previous mapping; only `~Verifier` did).
- The single-window graphs stay: they bake the sessions' own host bases, which a re-call does not move,
  and `host_epoch_` stays valid for them (only the batch graphs - the ones keyed by an unchanged bkey -
  had to go).
- A new guard: a deferred window's commit inputs live in the arena (`arena_holds_`), so with one pending
  (`!dwin_.empty()`) the re-call fails instead - the book keeps the debt and retries at its own pace (a
  request is never refused for it, D-041/D-044). Without the guard, freeing the arena under a pending
  deferred commit would be a use-after-free; the pre-fix code only leaked, which hid it. The re-call
  runs between windows by the branch's own design, so the guard is normally inert - it is the honest
  floor for the free.
- A re-call after a release (the engine's fatal "restart" state) leaves the old buffers be: the process
  is ending, and a cudaFree beside a spinning kernel is not worth the hang.
- The re-call comment block's now-false "the old arena's bytes are not freed" parenthetical is corrected.

### Finding 2 (MEDIUM) - the re-init resets every slot's sampling, wiping an in-flight request's (verify.cpp)

**What the review found.** The branch preserves the logit bias the admission set for the slots already
there across the re-call, but `slot_sp_` - the per-slot SamplerParams - is reset to the verifier's greedy
default by the re-call. `set_slot_sampling` runs once per request at admission and `sample_rows` reads
`slot_sp_` per window, so a request mid-decode with non-greedy sampling (temperature > 0, penalties)
flips to greedy on its next window once a late slot joins - its output changes.

**What changed** (commit `0ca5a3de6`, verify.cpp `init_slots`): `slot_sp_` is preserved across the re-call
exactly as `slot_bias_` is - swapped out before the re-allocation, the kept figures copied back after it
for the slots already there, on both the Metal and the CUDA/HIP paths. Slots beyond the old count start at
the verifier's default, as at the first init (first init: nothing kept, byte-identical behaviour). The
re-call comment block now says the sampling is preserved too.

### Finding 3 (MEDIUM) - a late slot's TurnHold is never wired to the session dir, so its write-behind turn save is dropped (generate.cpp)

**What the review found.** The serve loop wires every slot's `TurnHold::dir` to the session dir ONCE at
setup (the loop over `turn_slot` right after `sdir` is made). The place hook grows `turn_slot` by the new
slot later, but the new `TurnHold` keeps `dir == nullptr`. `TurnHold::reset` lands a queued write-behind
save only `if (dir && track)`; with `dir == nullptr` it calls `forget()` and the queued save is dropped -
and the comment on `TurnHold` says those saves are the conversation's only copy (dropping them lost every
rotated-out conversation's next turn, reading from 0). So on a late slot, a conversation switched out
while a turn save is queued loses that save: real data loss.

**What changed** (commit `4bff2d31f`, generate.cpp place hook, phase 4): right after
`turn_slot.resize((size_t) o.batch)`, the new hold is wired:
`turn_slot[(size_t) slot].dir = sdir.get()`. `sdir` is in scope there (declared above the hook, captured
by reference); `turn_slot` is grown only at this one site (verified: the setup loop ran once, before any
placement could run - the book's `step` is driven from the park tick inside the serve loop, after setup).
`sdir` null (the folder off) leaves the hold's `dir` null - exactly what the setup wiring does too.

### Nits

- **The old commit-staging host mapping leaked** (`mapped()` never frees a previous mapping; only
  `~Verifier` did): closed by folding it into the finding-1 fix, as the review directs - the re-call now
  frees the old `h_commitb_`/`m_commitb_` mapping and the old arena instead of leaking them (commit
  `5bcead57f`). The report's open question 5 (the leak as a "deliberate non-fix") is marked superseded.
- **The report's warning claim was imprecise** ("none is in a file this branch touched"): fixed in
  REPORT-batch-slots-regrow.md check 3 (commit `410ab48ac`) - the 7 logged warnings are the pre-existing
  int-14o set (layer.cpp x5, conversation_file.cpp x2), none introduced by this branch; force-recompiling
  the branch's own translation units additionally surfaces three unused-variable warnings in verify.cpp
  (1478, 1485, 4229), all three byte-identical in base 44f97cb49 - pre-existing, not new, but in a
  touched file. My rebuilds re-confirm exactly those three (and no new ones) in verify.cpp; generate.cpp
  compiles with none.

## Checks run (CPU only; no card touched, no engine or GPU binary run)

1. **HIP syntax check** (the mandatory gate): `python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
   -j 16` -> "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201", rc 0
   (scratch/fix/hip-check.log). Matches the review's run.
2. **CUDA build** (compile only, never run - no card here): the existing CUDA-13.1 configure
   (scratch/build-cuda, sm_75, Release, MAYA_BUILD_TESTS=ON): the branch's two translation units rebuild
   clean (verify.cpp.o, generate.cpp.o), `qfn/saguaro-qfn` relinks, **rc 0, 0 errors**; the new
   finding-1 error string is present in the linked binary (117,773,576 bytes), confirming the fix is in
   the build. The only warnings in a touched file are the three pre-existing unused-variable ones
   (verify.cpp 1478/1485/4229, byte-identical in base). *Observation for the manager, pre-existing and
   not from this pass:* an all-targets `ninja` pass in this build tree skipped relinking the stale
   `libstrata_engine.a`/`saguaro-qfn` after the .o rebuilds; an explicit `ninja qfn/saguaro-qfn`
   re-archived and relinked, after which the full pass is green with no work left. Worth a look, but it
   predates this pass (the same configure produced the review's build).
3. **slot_regrow_test** (the plan's test, CPU only - gpu::fake): "slot_regrow_test: 30 checks, 0 fails";
   `ctest -R ^slot_regrow_test$` rc 0 (cards hidden, TMPDIR under scratch/). Matches the review's run.

The serve driver files (serve/qfn_engine.py, serve/server.py) are untouched by this pass - all three
findings are C++ - so no py_compile was needed. No GPU/engine binary was run, per the brief.

## GPU / card checks left to the manager (no card here)

The review's five stand (the late budget add against an open expert cache; `init_slots` re-init under a
live serve with a biased request; the gate under continuous load; the MTP drafter's late bind; the
driver's room wait end to end), and its three for these findings now that the fixes are in:

1. **Stale-graph re-capture (finding 1):** after a late slot joins, a batch window that reuses a
   PRE-regrow `(rows, S, hbase)` layout must re-capture (not replay a stale graph) - confirm the commit
   record and the MTP tail come from the NEW buffers (the placed slot's state advances correctly after a
   window over a pre-regrow layout).
2. **Sampling kept across a grow (finding 2):** a request mid-decode with non-greedy sampling must keep
   its sampling (same picks) across a late placement.
3. **Late slot's turn save landed (finding 3):** a late slot whose conversation is switched out with a
   turn save queued must land that save (the file grows), not drop it and read from 0 next turn.
4. **The new deferred-window guard (added by the finding-1 fix):** under spec-pipe load, a late placement
   attempted while a deferred window's commit is in flight must fail cleanly and retry (the book keeps
   the debt - no request refused), and place once the window settles; a re-init must never free the arena
   under a pending deferred commit (run the re-init under the live serve; an ASan/UB-sanitizer pass on
   the re-call path, if the manager has one, would pin the free).

## Commits (each fix, in order)

- `5bcead57f` - finding 1 (+ the folded nit): the re-call invalidates the batch graphs and frees the old
  staging and arena; the deferred-window guard.
- `0ca5a3de6` - finding 2: the per-slot sampling preserved across the re-call.
- `4bff2d31f` - finding 3: the late slot's TurnHold wired to the session dir where the slot grows.
- `410ab48ac` - the nits: the report's warning claim made precise; open question 5 marked superseded.