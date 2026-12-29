# REVIEW-RESULT-host-late-prompt-144

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 6d02e6e96a..HEAD` (035354be0f step 2, fafd255da4 step 3, 74e7358ee3 report) against
PLAN-host-late-prompt-144.md and REPORT-host-late-prompt-144.md. The change is sound: the seven families declare
`Model::reads_yield` so the host's existing least-left-first read ordering (host_loop.cpp:436 sort, :487 re-sort,
:990 `ReadCtx::yield` wiring) engages, and nemochonk, glimmer and mm3 additionally end a read at a block boundary
on `ReadCtx::yield`, each guarded so `done` is never 0 against the host's done<=0 cancel (host_loop.cpp:1169).
Every file:line the report quotes checks out. The late-prompt ordering test passes and is discriminating. No
correctness bug found; the nits below are observations for the manager, none blocking.

## Findings

### Nits (none blocking)

1. **No env switch (ref/RULES.md 7) - rationale sound, open question properly flagged.** The change is
   unconditional; the report's own "Switch" section and Open questions raise it for the manager. I checked the
   rationale and it holds: output is bit-identical by construction (each conversation sees the same engine blocks
   in the same order - a yielded read resumes at its block boundary; rows are independent; none of the seven
   overrides `reads_together` (default 1, model.hpp:594), so no shared reads; `cfg_.lone_chunk` stays 0 because
   none overrides `Model::lone_read` - host_main.cpp:1297 takes `min(model->lone_read(), chunk_max)`), so there is
   no output change to gate and no KL check owed. The per-family override is itself the revert point (one line
   each, default false). Ling (ling_host.cu:448) and QFN declare `reads_yield` unconditionally, and the plan names
   porting Ling's way. If the manager wants an off-until-measured A/B for the card measurement, add the gate as a
   follow-up; nothing here blocks the merge.

2. **The three in-call yield checks have no CPU runtime test.** `late_prompt_case` exercises the host ordering
   (plan step 3's requirement); the toy/LanedModel prefill never checks `ctx.yield`, so the new mid-call checks
   (nc_model.cpp:2625-2627, glimmer glm_model.cpp:2883-2887, mm3_runtime.cpp:275 and :655) are compile-verified
   only (CUDA + HIP below). The `ReadCtx::yield` mechanism itself is already runtime-covered by the existing
   read-join test (toy-join pack checks `p.ctx->yield`, host_loop_test.cpp:364, driven by `read_join_cases`), and
   the family checks need a card (RULES: no card run here) - the report's card-test section covers them. Plan
   conformance is not affected: step 3 names the ordering toy test, and it is present and passing.

3. **nemochonk's early return skips the trailing `stepped_` event wait** (nc_model.cpp, the
   `if (std::exchange(stepped_, false)) dev::event_host_wait(...)` after the pass loop). Identical to the
   pre-existing stop-flag early-return path; the recorded pass event is waited on later (next pass's
   `event_host_wait(pe)` or the next call's tail). Timing measurement only, no correctness effect.

No correctness bugs found. Specifically checked and clean:

- **done never 0 at any new yield check** (the host reads a stopped call with `done <= 0` and no parts as a
  cancel, host_loop.cpp:1169): nemochonk - `n >= 1` per pass (`read_pass()` >= 1, nc_model.cpp:2581) and the
  check needs `done + n < chunk.size()`, so the returned `done` is >= 1; glimmer - the check needs `t0 + m < n`,
  so the first possible return is `done = kReadSub = 16` (glm_model.cpp:85); mm3 - the `a > 0` guard (both
  loops). The four host-ordering-only families are right to skip the in-call yield: ds4's engine yield has no
  Ling `blk > 0` guard (ds4_model.cu:25716 `yield_to()` with `halt_k = halt_seen + 1`, `halt_seen = -1` before
  the first chunk -> fed()=0 possible -> cancel; Ling's guard is ling_host_seam.hpp:51), ik2's `in_passes` reads
  its flag before the first pass (ik2_hosted_call.hpp:108), hy4's `run_row` returns done 0 on the flag before the
  call (hy4_run.hpp:25), glm's chunk kernels are not interrupted (glm_prefill.cu:4654).
- **Resume is the existing stop-flag path**: a stopped call with `done > 0` and `!ended` appends its tokens to
  `fed` and the row stays in `Phase::reading` (host_loop.cpp read_ended), so the long read carries on from where
  it stood - what the test asserts.
- **`reads_yield=true` newly engages pre-existing host machinery for the seven** (the :436 sort, the :487
  re-sort, the :450-462 lone path, the :1029 `lone_seq_`, `ctx.yield` at :990): all gated on `reads_yield`,
  already exercised by Ling/QFN/read-join; `cfg_.lone_chunk` stays 0 (above), so chunking is unchanged;
  `yield_` is set/cleared exactly as before (host_loop.cpp:254/266/275/1031) and the relaxed loads match Ling's
  ReadFeed (ling_host_seam.hpp:56). Worst case for a missed yield is one more chunk, re-checked next step.
- **Behaviour with the feature off is byte-identical**: every family outside the seven keeps `reads_yield`
  false -> `ctx.yield` null -> the new checks are no-ops. No new locks, threads or stdout; no nested acquire.
- **Report citations all verified** (spot-checked every one): the table's reads_yield/reads_beside/read-chunk
  lines for the seven families, `reads_together` (no override) and `read_turn_ms` (ik2 1000, ik2_model.hpp:52),
  model.hpp:580/594/652 defaults, host_loop.cpp:436/487/990/1169, ling_host.cu:448, ling_host_seam.hpp:51,
  hy4_run.hpp:25, ik2_hosted_call.hpp:108, glm_prefill.cu:4654, hy4_spec.hpp:27, nc_model.cpp:2581/2625,
  mm3_runtime.cpp:239/246/275/341/655, glm_model.cpp:2703/2962/3033 (glimmer) and :34/396/578 (glm),
  nc_model.hpp:206/211, ik2_model.hpp:50/52/59, hy4_family.hpp:30, ds4_runtime.hpp:41 + ds4_runtime.cpp:365/375.
- **The test is discriminating** (mechanism confirmed by reading the code; the report also reports a verified
  run): with `LanedModel.yields=false` the :436 sort and :487 re-sort do not engage and `read_order_` stays in
  admission order (the long read first), so `order[0] == 1` fails; with it on the short prompt's read is the
  next call. Both seats registered (host_loop_test.cpp:4119-4120).
- **D-069**: no decision by card product name anywhere in the diff; T4 appears only as the plan preamble's
  measurement context and the card-test scenario. `models/qfn` and `serve/qfn_engine.py` untouched; no paths
  outside the repo, no secrets, no new `SAGUARO_*` read.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Table: per family (glm, ds4, hy4, mm3, ik2, glimmer, nemochonk) reads_yield, reads_beside, reads_together, read_turn_ms, the read chunk, and the late-short worst case, each with file:line | done (commit 74e7358ee3) - REPORT-host-late-prompt-144.md's table plus its preamble; reads_together (none override, default 1) and read_turn_ms (default 0, ik2 1000) covered there; every citation re-verified by this review |
| 2 | For each family that makes it wait for a whole read: implement reads_yield / ReadCtx::yield at the engine's block ends where the engine reads in blocks (port Ling's way); an engine whose smallest block is a whole pass over streamed experts: do not cut it smaller, say so | done (commit 035354be0f) - all seven declare reads_yield; nemochonk (between passes), glimmer (at each kReadSub walk) and mm3 (at engine-chunk boundaries, both loops) check ReadCtx::yield with done>0 guards; ds4/ik2/hy4/glm take the host's ordering with the reason stated in their code comments and the report (the plan's say-so clause); models/qfn untouched |
| 3 | host_loop toy tests for the order: the short one goes first, the long one goes on from where it stood | done (commit fafd255da4) - late_prompt_case (host_loop_test.cpp:2684), both seats; run by this review: exit 0, 0 failed; discriminating per the mechanism check above |
| 4 | Do not change models/qfn | done - no qfn file in the diff (git diff --stat 6d02e6e9..HEAD) |
| 5 | REPORT-host-late-prompt-144.md | done (commit 74e7358ee3) - present, citations verified, card-test section and open questions stated |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree nor in its git history, so
no SPEC rule ids are available to name; ref/RULES.md 7 is not a SPEC rule - assessed under nit 1).

## What this review ran itself (results)

- `host_loop_test` (CPU, scratch/build-cpu, ninja rebuild - up to date): exit 0, `host_loop_test: OK`, 0 failed;
  includes `late_prompt_case` (both seats) and the read-join cases. Log: scratch/hlt_review.out.
- CUDA build of every touched source (nvcc 13.1, arch 75, scratch/build-cuda, -j 6): deleted and rebuilt all
  seven objects - maya-ds4's `ds4_runtime.cpp.o`, `mm3_model/mm3_runtime.cpp.o`,
  `nemochonk_model/nc_model.cpp.o`, `hy4_model/hy4_family.cpp.o`, `glm_model/glm_model.cpp.o`,
  `ik2_model/ik2_model.cpp.o`, `glimmer_model/glm_model.cpp.o` - all rc 0. (The one warning, ik2_model.cpp:115
  unused `pics`, is pre-existing: ik2_model.cpp is not in the diff.)
- HIP: configured once via tools/hip_syntax_check.py's `prepare` + `run_configure` (gfx1201,
  rocm-7.1-syntax + llama.cpp-3cf03257 pins; the 668-file sweep not run, per RULES - the integration runs it),
  then `-fsyntax-only` with the recorded compile_commands.json commands on the seven changed family sources
  (each includes its changed header): all clean. `host_loop_test.cpp` has no HIP part (MAYA_BUILD_TESTS=OFF in
  the HIP configure; it is a CPU test) - no HIP check applies. No `.cu` file is touched by the branch.
- `tools/check_env_ban.py`: clean (3203 reads, all in the allowlist); no new `saguaro_env` read in the changed
  files (the report's claim re-verified).
- `tools/review_lint.py` on this file: run after writing; result below.

## Card / GPU tests left to the manager (never run here - the cards serve other work)

1. The plan's scenario on two T4: MiniMax (mm3) on the host, a 6K read under way, a 200-token prompt sent
   mid-read - first word from ~34 s to at most about one engine chunk (mm3 ends the read at a chunk boundary on
   ReadCtx::yield, mm3_runtime.cpp:275/:655), and the long read finishes with identical tokens (bit-identical
   output) at its own kept throughput (chunk count/speed, as the read-join invariant checks).
2. nemochonk and glimmer mid-call yields: a late prompt's first word bounded by one pass / one kReadSub walk;
   the long read's tokens identical.
3. ds4, ik2, hy4, glm (host ordering only): a late prompt waits at most for the block under way (ds4's
   prompt_chunk, ik2's g_hchunk, hy4's Tc, glm's prefill_chunk); confirm no read ends as a done-0 cancel
   (host_loop.cpp:1169 path) and tokens stay identical.
4. The nit-1 decision: whether to add an off-until-measured env gate for an A/B card measurement.

## Lint

`python3 tools/review_lint.py REVIEW-RESULT.md`: OK (verdict line, Plan conformance table with item rows, rules
checked line).