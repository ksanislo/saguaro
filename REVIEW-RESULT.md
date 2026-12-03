# REVIEW-RESULT - X4 QFN multi-chunk prefill help (`git diff 9370bb04..HEAD`)

**Verdict: MERGE-WITH-NITS**

Reviewed `9370bb04..HEAD` (3 commits: `9c95d9cac` header+test, `b7dd7125f` integration, `78eb0fdc4` report)
against PLAN-x4-qfn-prefill-help.md / REPORT-x4-qfn-prefill-help.md. No code was edited. All worktree-local;
no GPU was touched (no CUDA/HIP build, no engine, no nvidia-smi).

## Verified sound

- **OFF is unchanged.** `SAGUARO_PREFILL_HELP_MULTI` unset -> `multi_help_env()` false (prefill.cpp:2228-2231),
  the gate block (prefill.cpp:3111-3125), the per-chunk bind (prefill.cpp:3273-3280), the settle (5723-5730) and
  the watermark store (5731) never run. The only OFF-path additions are an empty RAII declaration
  (`ChunkHelp ch{m}` prefill.cpp:3273, destructor no-ops when `on == false`, 3246-3252) and one int read
  (generate.cpp:21188) - no new syncs, no new output (both INFO lines are gated on `help_chunks > 0`, which only
  a successful bind increments, prefill.cpp:3279). The one-chunk help still gets
  `split_help_frac(T)` through the new default arg (prefill.cpp:2301-2304, 3088) - unchanged behaviour.
- **Locks / threads / interleaving.** No mutexes touched. `m.pp`/`m.help_pp` swaps only on the owner's thread,
  and the chunk's expert-issue thread is joined (prefill.cpp:5710-5711) *before* the settle+swap (5723-5730), so
  no concurrent `m.pp` reader races the swap; the per-chunk settle happens before the hand-off launches the next
  stage (5732-5801), which is exactly the hazard the borrow creates - correct ordering, and the destructor
  settles on every early return inside the loop (3246-3252). `chunk_put_` is `std::atomic<int64_t>`
  (prefill.hpp:489), acquire/release. serve's new INFO line prints to **stderr** after `fflush(stdout)` of the
  DONE line (generate.cpp:25082-25087) - protocol (stdout) lines are not interleaved, consistent with the
  neighbouring stderr lines.
- **Generated file.** Neither `engines/qfn/serve/server.py` nor `serve/qfn_engine.py` changes in the range
  (`git diff` over both paths is empty; both were last touched together at 2b1a62977), and
  `tools/saguaro/extract_qfn_engine.py` extracts only from server.py - so no `extract_qfn_engine.py` run is owed
  and no hand-edit happened. Consistent with the report.
- **Wrap edge / deadlocks.** Helpers are wired cyclically (generate.cpp:10268-10278); the gate's
  `helper_->stage_lb_ > stage_lb_` term (prefill.cpp:3120) keeps the last stage's wrap-to-first helper out, and
  `hand_in_ == nullptr` (prefill.cpp:3124) keeps later stages out, so exactly the first stage lends, once, on
  `c0 == 0`, while the neighbour provably has no run launched yet (it starts only at the hand-off, 5781).
  Queued/batched reads (`job`), `--peer-device` peers, fused ring, non-MMQ and one-chunk prompts are gated off
  (prefill.cpp:3112-3124; the `peer` term reads `m.pp` after the one-chunk swap, which is already off there).
- **Static checks / hygiene.** `tools/check_hip_compat.py` OK and `tools/check_pre75.py` OK (re-run here);
  `prefill_help.hpp` is CUDA-free. Diff lines contain no secrets and no absolute paths; commit messages carry
  no Co-Authored-By / Claude-Session / Assisted-by trailers.

## Tests re-run here (CPU only, one at a time, `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -I engines/qfn/include`)

`prefill_help_test` (new), `share_rules_test`, `gdn_chunk_arch_gate_test`, `split_rules_test`,
`prefill_plan_test`, `batch_read_test`, `batch_gate_test`, `short_reads_test`, `stage_cores_test`,
`turbo_skip_map_test`, `resident_policy_test`, `vram_policy_test` - **all PASS**, matching the report. Binaries
under `scratch/`.

## Findings (severity order)

1. **Most of the new header is scaffolding the shipped path never calls; the share actually used on-card is the
   old accumulator, not `expert_takes`.** Only `multi_help_off` and `helper_within_one_ahead` are referenced by
   the engine (prefill.cpp:3124, 3275). `expert_takes` (prefill_help.hpp:76-82), `may_start_chunk` (91-94),
   `chunk_is_idle_window`/`idle_owner_chunks`/`help_chunks_for_stage` (114/120/124) and the cost model
   (134-173) are used only by the test - the real per-expert share on a helped chunk is the pre-existing
   `ps_acc += ps_frac` rule (prefill.cpp:3615-3616 via `P.ps_frac`, prefill.cpp:2339). The header docs
   (prefill_help.hpp:72-75) and REPORT:27-29 present `expert_takes` as *the* helper share, which overstates the
   current mechanism. Harmless today; tighten the wording or wire it when the steady state lands.
2. **The gate's "why it stayed off" reason is computed and thrown away.** `multi_help_off` returns the first
   reason "for the INFO line" (prefill_help.hpp:34-35, 57-68; REPORT:25-26), but prefill.cpp:3124 only compares
   to `nullptr` - nothing ever prints the reason. No INFO evidence when MULTI=1 yet declined (e.g. one-chunk
   prompt, no MMQ) - the operator sees silence either way.
3. **The ordering guard is inert in the shipped subset - fine by design, but only one watermark half is live.**
   The lend guard reads `helper_->chunk_put_` (prefill.cpp:3275), yet a later stage can never have
   `multi_help` true (its `hand_in_ != nullptr`, prefill.cpp:3124), so it never stores to `chunk_put_`
   (prefill.cpp:5731) - the read value is always the initial -1 and the check only ever permits `k = 0`, which
   the `c0 == 0` term already permits. The owner's own watermark store is likewise read by nobody. The DS4
   `may_start_chunk` direction (owner -> waiting helper) has no live call site at all. The report is honest
   about this (REPORT:49-53, 70-72), but the plan's guard ("a helper never starts chunk k before its owner
   put it", PLAN:5) is effectively not exercised by any shipped code path - the real safety here is the
   fill-window/thread-launch argument, not the guard.
4. **`SAGUARO_PREFILL_TIMING` shows nothing for a helped chunk.** The peer timer is initialised once before the
   loop while `m.pp` is still null (prefill.cpp:3129), so on a MULTI run `pe.on` is false and the peer-GPU
   timing block (prefill.cpp:5996-6010) - the natural way to see the help's cost/benefit on the manager's A/B -
   is skipped. Counters still prove the feature ran, but the timing line the cards will lean on silently lies
   by omission for MULTI runs.
5. **serve vs generate INFO asymmetry.** generate prints chunks *and tokens* (generate.cpp:25732-25735); serve's
   per-request line prints only chunks (generate.cpp:25084-25087) although `help_tokens` exists. Cosmetic.
6. **Division style inconsistency:** `c0 / C` at prefill.cpp:3275 vs `c0 / std::max<int64_t>(C, 1)` at 5731 (and
   the pre-existing guarded style at 5694). `C >= 1` whenever `multi_help` can bind, so no divide-by-zero -
   style only.
7. **Cosmetic claim drift:** commit `9c95d9cac` says "48 checks"; the file has 54 static `CHECK` sites (plus the
   dynamic loops). `prefill_help_test` genuinely exercises the two gate/guard functions the engine calls, but
   nothing CPU-testable covers `multi_help_frac` / `multi_help_env` or any prefill.cpp integration (they live in
   a CUDA TU; acknowledged in REPORT:143-144).

None of 1-7 changes behaviour when OFF, and none can corrupt a read when ON; they are documentation,
evidence-line and wiring-hygiene items, hence MERGE-WITH-NITS rather than FIX-FIRST.

## GPU work left to the manager (not runnable here, per the plan)

- **First compile** of the `prefill.cpp` integration: `saguaro-qfn` CUDA + HIP (`gfx1201`,
  `tools/qfn/build_hip.sh`) and the sm_61/P40 build (P40 is first-class per PLAN:12-13). This env has no
  nvcc/hipcc, so `b7dd7125f` has never been compiled by anyone.
- **Bit-identical OFF:** long multi-chunk prompt with `SAGUARO_PREFILL_HELP_MULTI` unset vs the pre-change
  binary: identical logits / DONE / no new stderr line; `help_chunks` stays 0.
- **ON correctness:** 2-card (and P40-where-it-fits) split, `SAGUARO_PREFILL_HELP=1
  SAGUARO_PREFILL_HELP_MULTI=1`: INFO line + `help_chunks > 0` once per multi-chunk read; helped first-chunk
  logits within the shipped one-chunk-help rounding tolerance.
- **No-hang:** `7,7,13,13` / `10x4`-style splits and the cyclic wrap (last stage's helper = first stage,
  generate.cpp:10273) must not lend on the wrap edge.
- **Speed:** measure the fill-chunk win against the model's +8.2 % / +2.3 % / +1.2 % (4K/16K/32K); a real ~0 win
  goes to `logs/strata/FUTURE-IMPROVEMENTS.md` "may win on other cards" (that log tree does not exist in this
  worktree - manager's integration repo).
- **Card-test the interaction corners the CPU pass cannot reach:** a `SAGUARO_LAYER_PAUSE` resume of a helped
  fill chunk (re-bind at `c0 == 0` on the resume run), `--prefill-pipe` planned chunks vs the default C, and
  `SAGUARO_HANDOFF_PIPE` (`handoff_pipe_worker`, prefill.cpp:5790-5796) under MULTI=1.
- **GPU-bound test modules** (include `prefill.hpp` -> `cuda_runtime.h`, not buildable CPU-only):
  `batch_reads_test` and `engines/qfn/tests/cuda/*` - part of the manager's CUDA build, not run here.
