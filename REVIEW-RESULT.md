# REVIEW-RESULT - X4B batched-path prefill help (`git diff 9b00f35639a508256733462ec10f7cba3f6a503e..HEAD`)

**Verdict: MERGE-WITH-NITS**

Reviewed `9b00f3563..HEAD` (4 commits: `ca17286a6` header+test, `b5eb960f1` integration, `80f660cda` guard wiring,
`b53c3a6a6` report) against PLAN-x4b-prefill-help-batched.md / REPORT-x4b-prefill-help-batched.md. No code was
edited. All worktree-local; no GPU touched (no CUDA/HIP build, no engine, no nvidia-smi load).

## Verified sound

- **The finding is real.** The live path is the queue worker (`Prefill::enqueue`'s thread, prefill.cpp:6123-6164 ->
  `run_impl(tokens+off, ..., j, 0, true)` at 6154) running `run_impl`'s own chunk loop (prefill.cpp:3286) with a
  `job`; `one = bat` gives a batch one chunk (3079-3081) and a long prompt is sliced by `j->taken` across worker
  calls, its pieces still handed stage to stage (5776-5847). So removing the blanket `queued` refusal
  (prefill_help.hpp:72-84) is right, and a ONE-chunk queued read genuinely has no other helper (the shipped
  one-chunk bind needs `!job`, prefill.cpp:3088) - the `single_chunk && !s.queued` change (prefill_help.hpp:80)
  is consistent with that.
- **OFF is byte-identical.** With neither switch set the whole gate block is skipped (`multi_help_env() ||
  split_help_env()`, both static-false, prefill.cpp:3117-3118, 2204-2231): no output, no syncs. The only OFF-path
  additions are `chunk_seq_++` (prefill.cpp:3301, a private counter read nowhere) and the unconditional
  `chunk_put_.store(k)` (prefill.cpp:5775, an atomic nobody loads outside the multi path: 3316 is gated by
  `multi_help`). `help_chunks/help_tokens` still only move under `multi_help` (3320), so the serve INFO line
  (generate.cpp:25085-25089) stays silent OFF; the serve evidence line is stderr, after the DONE flush, and gains
  only the token count the one-shot line already printed (generate.cpp:25734-25737).
- **The window's conservative directions check out.** `k` is per-stage monotone (3301); the watermark publishes
  after the per-chunk settle and before the successor's launch (5764-5775 vs 5836/5842), so a launched helper
  always sees its owner at `k`. A stage that cuts a handed-off chunk smaller counts faster (over-satisfies,
  prefill_help.hpp:121-135); a chunk bailed out of is counted by neither side (loop-top returns 3288-3294 skip
  both `k` and the store; a mid-chunk error costs at most one refused chunk) - refusals only, never a wrong lend.
  The dropped per-run `chunk_put_ = -1` reset is right for cross-run `k-1` comparisons; on a fresh process put=-1
  admits only k=0, matching `helper_within_one_ahead(-1, 0)`.
- **Ordering at the lend.** `bind_stage_helper` points the peer at the helper stage's OWN buffers
  (prefill.cpp:2311-2333), so the two hard conditions are both enforced by code: the previous step must have
  RETURNED before binding (`next_run_.wait_for(0s)`, 3313-3316 - a poll, never a block, no lock, and
  `next_run_` is written only by this stage's run_impl thread at 5836/5842; `drain_jobs`/`drain_pipeline`
  get() it only after `q.empty() && !busy`, 6382-6389, so no race with the poll), and the peer's streams are
  settled before the hand-off launches the borrowing stage (5764-5771 before 5836/5842), with the ChunkHelp
  destructor covering every early return (3274-3285). `helped` (single-chunk) and `multi_help` are mutually
  exclusive (3088 vs the `single_chunk && !queued` reason + 3131), so nothing double-binds `m.pp`.
- **Head-only lending / wrap edge.** `hand_in_ == nullptr` (3131, 3136) keeps the gate, the INFO line and the
  lend on the head stage only, and `helper_->stage_lb_ > stage_lb_` (3126) keeps the cyclic wrap helper out
  (generate.cpp:10273 wires last->first: that card is never lent). The INFO `%s` can never see `mh_reason ==
  nullptr`: the else-branch is reachable only when `hand_in_ == nullptr`, where `multi_help == (mh_reason ==
  nullptr)` (3131). `%d` matches `int stages`; a 320-byte buffer cannot realistically overflow and snprintf
  truncates safely anyway.
- **Locks / threads / stdout.** No mutex is taken by the new code (the HandWorker's lock is unchanged and
  `submit` at 5836 runs with `jq.mu` released, 6150); no new threads; `mh_logged_`/`chunk_seq_` are touched only
  by the stage's own run_impl thread, and successive runs of one stage are ordered by the future
  (get() at 5808 -> submit at 5836 -> task). The INFO line is one `fprintf(stderr)+fflush` (3152-3153); stdout
  protocol lines are untouched.
- **Generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are outside the diff and nothing in
  them parses the changed serve stderr line (grep: no `help_chunks`/`SAGUARO_PREFILL_HELP` there) - no
  `extract_qfn_engine.py` run owed, no hand-edit.
- **Hygiene.** Commit-per-step matches the report's list; no Co-Authored-By / Claude-Session / Assisted-by
  trailers anywhere in the range; no secrets, no absolute out-of-repo paths in the diff; the report's behavioural
  claims (ON/OFF reason, print-when-changed, serve line, `chunk_put_` published by every stage) match the code.
- **Static (no GPU):** `tools/check_hip_compat.py` OK, `tools/check_pre75.py` OK (re-run here).

## Tests re-run here (CPU only, one at a time, `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -I engines/qfn/include`
`[-I engines/qfn/src for program/]`)

`prefill_help_test` (new `neighbour_idle_to_lend` + gate cases pass; the window's four directions - pending
hand-off refuses any k, k=0 never waits, put == k-1 and past lend, put < k-1 refuses - are all pinned),
`share_rules_test`, `gdn_chunk_arch_gate_test`, `split_rules_test`, `prefill_plan_test`, `batch_read_test`,
`batch_gate_test`, `short_reads_test`, `stage_cores_test`, `turbo_skip_map_test`, `resident_policy_test`,
`vram_policy_test` - **all PASS**, matching the report. Binaries under `scratch/`.

## Findings (severity order)

1. **"The neighbour's run_impl ends with its card synced" is conditional, not universal - and a two-stage split
   lends to exactly the stage that can skip the sync.** The window's first term (prefill.cpp:3313-3316) trusts
   `next_run_` ready == the helper's card idle and its buffers released. For an INTERMEDIATE stage that holds
   (its hand-off event-syncs the compute stream before the step returns, 5785-5801), and the live 4-stage config
   only ever lends to stage 1, so the live path is safe. But the LAST stage only syncs its `m.cs` at a chunk's
   end when `chunk_cb || stage_cb || (job && job_last && c0 + T >= n)` (prefill.cpp:5890-5896); a queued job
   without `on_chunk`/`on_stage_chunk` gets no sync on its non-final chunks and its step returns with kernels in
   flight. Every live serve job sets `pj->on_chunk` (generate.cpp:19095, make_piece; batch jobs sync via
   `job_last && c0+T>=n`), so serve is covered - but the PFMULTI harness's `make_job` sets only `on_done`
   (generate.cpp:23364-23375), and on a TWO-stage split with `SAGUARO_PREFILL_HELP_MULTI=1` the head lends to
   that last stage: the peer would write the buffers of a still-computing chunk (bind_stage_helper points it at
   h.mixed/Xq/Hq/GU/H/Dm, prefill.cpp:3311-3315). The invariant should either be enforced (sync the last stage's
   stream before its step completes when it may be a lend target, or extend 5890's condition to "my card may be
   borrowed") or, at minimum, the manager's matrix must include a 2-stage ON run and a PFMULTI-with-MULTI run.
2. **The "nothing else queues work on that card" premise is still a convention, not code.** The decode-turn gate
   (generate.cpp:18866-18873) refuses a turn while ANY stage reads, but every stage clears `job_busy_` mid-run
   between chunks (prefill.cpp:5807, and the last stage 5903), so a moment where the whole pipeline reports idle
   (drained neighbour + head between chunks) can admit decode windows on the neighbour's card just before the
   head's next lend. This is the premise the shipped one-chunk help already relied on and the report flags it
   honestly ("the only part of it not enforced by code"); widening lending to per-chunk widens its exposure. The
   manager's concurrent-traffic / no-hang run is the real test.
3. **Report line references drift by ~40 lines in three places.** REPORT:28-29 cites the worker thread /
   `run_impl` call / `take_batch` at prefill.cpp:6079/6110/6258 - those are the PRE-change positions; post-change
   they are 6123 (worker lambda) / 6154 (call) / 6144+6302 (call/def) (6079 is now `drain_pipeline`). All other
   cited numbers match the post-change file. Docs-only.
4. **Gate INFO can disagree with the first chunk's decision.** The ON line's neighbour state is polled at the
   gate (3144-3145) and the lend re-polls per chunk (3313-3315); if the step finishes in between, the printed
   line says "still reading - no lend on this chunk" while the chunk lends (never the reverse - a ready future
   stays ready until the next hand-off, which happens after the poll). Cosmetic, per chunk the state is fresh.
   Related: with only `SAGUARO_PREFILL_HELP=1` the engine now prints one new stderr line
   ("off - not asked (SAGUARO_PREFILL_HELP_MULTI=1)") per stage - intended by the plan, but it is new output for
   existing split-help users (logits/DONE unchanged).
5. **Carry-over nits from the X4 review, unchanged by design and named as such in the report:** the on-card share
   is the `ps_acc` accumulator (via `P.ps_frac`, prefill.cpp:2339, ~3615) not the tested `expert_takes`
   (prefill_help.hpp:90); `PeTimer` still reports nothing on MULTI runs (init prefill.cpp:3158-3159 before any
   swap); the header's model fns (`expert_takes`, `may_start_chunk`, `chunk_is_idle_window`,
   `idle_owner_chunks`, `help_chunks_for_stage`, `pipeline_cost*`) remain test-only - the guard half the engine
   uses (`helper_within_one_ahead` via `neighbour_idle_to_lend`) is now genuinely wired and tested, which is the
   X4 nit this round fixed.
6. **Nothing CPU-side tests the integration itself.** The gate/lend/watermark lines live in `prefill.cpp`
   (needs `cuda_runtime.h`); the coder's stub harness is scratch-only (uncommitted, as the report says), so on
   this machine those statements compile and run only inside the real modules' shadow, not as a committed test.
   Accepted constraint (no CUDA toolchain here), just visible risk until the manager's first compile.

None of 1-6 changes behaviour with both switches unset, and the live 4-stage config's ON path is ordered by code
at every step I could check here; the residual risk (items 1-2) is precisely the card-test surface the report
hands over, hence MERGE-WITH-NITS rather than FIX-FIRST.

## GPU work left to the manager (must not and were not run here)

- **Build**: `saguaro-qfn` CUDA + HIP (`gfx1201`, `tools/qfn/build_hip.sh`) + the sm_61 (P40) pass - `prefill.cpp`
  / `generate.cpp` have not been compiled by anyone since `b5eb960f1`.
- **GPU-bound test modules**: `engines/qfn/tests/prefill/batch_reads_test.cpp` and `engines/qfn/tests/cuda/*`
  (include `prefill.hpp` -> `cuda_runtime.h`; not buildable here).
- **INFO line**: live 4xT4 Q4 config, `SAGUARO_PREFILL_HELP=1 SAGUARO_PREFILL_HELP_MULTI=1` ->
  `ON - batched read on 4 stages ...`; MULTI off -> `off - not asked`; HELP off -> `off - SAGUARO_PREFILL_HELP
  is off`. Keep the lines in the log capture.
- **Bit-identical OFF** (neither switch, and HELP-only: DONE/logits unchanged; HELP-only adds the one stderr line).
- **ON correctness on the queue path**: 16K and 4K reads beside the decoding slots, `help_chunks` rises, serve
  line prints both counters, logits within the shipped help tolerance.
- **No hang / corruption** under concurrent traffic (multi-slot reads, decode turns between chunks, STOP mid-read,
  a failed chunk, `7,7,13,13` split) - and per finding 1, **add a TWO-stage split ON run and a PFMULTI
  (queue-jobs-without-on_chunk) run with MULTI=1** to that matrix.
- **Speed**: `help_chunks`-bearing reads vs off; if a saturated queue never idles the neighbour (`help_chunks`
  stays 0 while the INFO says "still reading"), file it with the busy-card follow-on.
