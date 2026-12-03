# REPORT - X4: QFN idle-card prompt help past one-chunk prompts

Branch `saguaro/q1-x4-qfn-prefill-help`. Strata's `SAGUARO_PREFILL_HELP` (QFN layer split,
`engines/qfn/src/prefill/prefill.cpp`) lends an idle stage the GPU of the stage beside it for a **one-chunk**
prompt only; DS4's `DS4_READ_HELP` does the same for long (multi-chunk) reads with an ordering guard
(`src/ds4`, commit `8d73f40`). This work extends the QFN helper toward multi-chunk reads behind a new
**default-OFF** switch, with the decision logic header-only and CPU-tested, and leaves the on-card validation to
the manager. **No GPU was touched** (see "GPU work left to the manager"); this environment has no CUDA/HIP
toolchain (no `nvcc`/`hipcc`), so the CUDA/HIP data path is built for the manager to compile, and only the
GPU-free decision core and the static checks were run here.

## Commits (one per step)

1. `9c95d9cac` - `prefill_help.hpp` (header-only decision core: gate, share, ordering guard, cost model) +
   `prefill_help_test.cpp` + CMake registration. Pure rule, no GPU.
2. `b7dd7125f` - the `SAGUARO_PREFILL_HELP_MULTI` integration in `prefill.cpp` / `prefill.hpp` / `generate.cpp`
   (default OFF, off-path byte-identical), INFO counters, the fill-chunk peer reuse, the guard wiring.
3. (this commit) the report.

## What changed

**New, the testable core** - `engines/qfn/include/strata/prefill/prefill_help.hpp`
(`namespace strata::prefill::help`, arithmetic only, no CUDA / no env / no device):

- `multi_help_off(MultiHelpSetup)` - why the feature stays off (first reason, for the INFO line), or `nullptr`
  when it runs. The switch is "not asked" by default.
- `expert_takes(layer, expert, share)` - the helper's fixed share by `(layer, expert)` alone, so the rows sum in a
  stable order every chunk and every run (DS4's `read_help_takes`). Deterministic hash; bit-identical to itself.
- `may_start_chunk(owner_put, k)` - the DS4 `8d73f40` guard: a helper after its owner starts chunk `k` only once
  the owner has put all of chunk `k` (its watermark reached `k`).
- `helper_within_one_ahead(last_global, k)` - a helper runs at most one chunk ahead (DS4 `f548a05`).
- `chunk_is_idle_window` / `idle_owner_chunks` / `help_chunks_for_stage` - **which card is idle when**: on the
  strict pipeline (stage s reads chunk c while s+1 reads c-1) a later stage's card is genuinely idle only on the
  owner's **fill chunk** (chunk 0). Steady-state help needs a scratch of the helper's own (future work).
- `pipeline_cost` / `pipeline_cost_helped` / `pipeline_speedup` - the **off-card numbers**, on the same cost model
  `Prefill::pipeline_chunk` uses (`k*r + n + (stages-1)*(r + min(c,n))`), so the help's speed-up is priced against
  today's read without a GPU. `pipeline_speedup` returns 1 (never a fake gain) when the model shows none.

**The integration** (all gated by `SAGUARO_PREFILL_HELP_MULTI`, default OFF; OFF does nothing new - the read is
byte-identical):

- `engines/qfn/src/prefill/prefill.cpp`
  - `multi_help_env()` (`SAGUARO_PREFILL_HELP_MULTI`, static, default false) and `multi_help_frac(T)`
    (`SAGUARO_PREFILL_HELP_MULTI_FRAC`, else the one-chunk help's `split_help_frac`). Read in the engine; **no
    serve change, so `serve/qfn_engine.py` is untouched and no `extract_qfn_engine.py` run is owed**.
  - `bind_stage_helper` takes an explicit `frac` (default -1 -> `split_help_frac`, so the one-chunk call is
    unchanged); the multi-chunk lend passes `multi_help_frac`.
  - `run_impl`: when the gate passes (multi-chunk MMQ split, a real *later* helper, no peer, no queued/batched
    read, first stage), on the **fill chunk only** (`c0 == 0`) it re-binds the one-chunk peer path per chunk via a
    `ChunkHelp` RAII; the DS4 `8d73f40` dual-guard (`helper_within_one_ahead` over a new per-`Prefill`
    `chunk_put_` watermark) is checked at the lend and the stage publishes its watermark. The peer is **settled +
    unbound before the next stage is launched** (the next stage's prompt buffers are the ones the peer borrowed),
    and the RAII also settles on any early return inside the loop. The fill-only window is exactly where the
    borrowed prompt buffers are provably free (the next stage has not been handed a chunk yet).
- `engines/qfn/include/strata/prefill/prefill.hpp` - `PrefillStats::help_chunks` / `help_tokens` (INFO counters),
  the `chunk_put_` watermark member, the `bind_stage_helper` default arg.
- `engines/qfn/src/program/generate.cpp` - "the idle stage's GPU streamed + computed a share of N multi-chunk read
  chunk(s) over its own link (SAGUARO_PREFILL_HELP_MULTI)" in **both** the one-shot generate prefill line and the
  serve request-end (delta over a per-request baseline), proving the feature ran.

## Why the enabled subset is the fill chunk (design note)

The shipped single-chunk help works because a one-chunk prompt runs the stages **serially**, so the next stage's
card is idle and its prompt buffers are free to borrow. A multi-chunk prompt runs the stages as a **pipeline**
(`stage s` reads chunk `c` while `s+1` reads `c-1`), so in steady state nobody idles **and** the next stage is
actively using the very buffers the peer would borrow. The one safe window is the **fill chunk of the first
stage**: its next stage is handed chunk 0 only *after* the first stage finishes and hands off chunk 0, so while
the first stage reads chunk 0 the next card is idle and its buffers are free - precisely the shipped mechanism,
now reached one chunk into a long read. Extending to the steady state (DS4's full read win) requires a scratch of
the **helper's own** (not its borrowed prompt buffers), which its own chunk is using; the ordering guard
(`8d73f40`, the launch-queue-cycle fix) is the prerequisite and is already wired, so the steady-state path can be
turned on behind the same switch once the helper owns a scratch. That is the honest boundary of this change.

## Off-card numbers (model, NOT card-measured - no GPU here)

From `prefill_help.hpp`'s cost model, 1024-token chunks on a 2-stage split, share 0.40 (the shipped `split_help_frac`
band):

| read | fill-chunk help (1 of k chunks, this change) | steady-state all-chunk help (link 0.7, future) |
| :-- | :-- | :-- |
| 4K (4 chunks)  | +8.2 % | +26 % |
| 8K (8 chunks)  | +4.4 % | +30 % |
| 16K (16 chunks)| +2.3 % | +32 % |
| 32K (32 chunks)| +1.2 % | +34 % |
| 64K (64 chunks)| +0.6 % | +34 % |

- The fill-chunk win falls with the read length because only 1 of `k` chunks is helped (a 4-chunk read gains most;
  a 64-chunk read barely notices). It still beats the hand-over cost (at 2-10 % of a chunk the fill win stays
  positive; only a >~20 % hand-over eats it).
- The steady-state ceiling (~+30 %) is the DS4-style target - it is what the helper-own-scratch follow-on and the
  `8d73f40` guard exist to make safe.

These are **estimates on `pipeline_chunk`'s model**, not measured wall times; the manager's cards produce the real
numbers.

## Tests run (this environment, CPU only)

Compiled each module standalone with `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -I engines/qfn/include`,
one at a time, and ran it:

- `prefill_help_test` (new, registered in `engines/qfn/CMakeLists.txt`) - **PASS** (the gate reasons, the share's
  determinism / stability / monotonicity / a 48x512 sweep within 3 % of the asked share, the `8d73f40` guard and
  the one-ahead cap, the idle-window rule, the cost model and its no-fake-win rule).
- Related existing no-GPU modules, all **PASS** (no regression): `share_rules_test`, `gdn_chunk_arch_gate_test`,
  `split_rules_test`, `prefill_plan_test`, `batch_read_test`, `batch_gate_test`, `short_reads_test`,
  `stage_cores_test`, `turbo_skip_map_test`, `resident_policy_test`, `vram_policy_test`.
- Static (no GPU): `tools/check_hip_compat.py` - **OK** (every CUDA name the HIP build compiles is mapped, no new
  unmapped name, no `void*` arithmetic). `tools/check_pre75.py` - **OK** (no sm_70+ device intrinsic added outside
  a guard the sm_61 pass does not compile, so the P40 / `sm_61` build is unaffected).
- `batch_reads_test` and the `.cu` / `cuda` tests are **not** CPU-only (they include `prefill.hpp` ->
  `cuda_runtime.h`) and were not built here - they belong to the CUDA build / manager. `prefill_help.hpp` is
  deliberately CUDA-free so `prefill_help_test` stays a no-GPU test.

## GPU work left to the manager (this run must not and did not run any GPU)

- **Build**: compile `saguaro-qfn` (CUDA + `HIP`/`gfx1201` via `tools/qfn/build_hip.sh`) - the new code is the only
  thing that needs a GPU toolchain, and this environment has none. Confirm the `sm_61` (P40-first-class) build too.
- **Bit-identical OFF**: run a long multi-chunk prompt with `SAGUARO_PREFILL_HELP_MULTI` unset vs the pre-change
  binary - the logits / `DONE` line / `help_chunks` must be unchanged (and `help_chunks` must stay 0).
- **ON correctness**: `SAGUARO_PREFILL_HELP=1 SAGUARO_PREFILL_HELP_MULTI=1` on a 2-card (and P40-where-it-fits)
  layer split: the engine prints "the idle stage's GPU streamed + computed a share of ..." (`help_chunks > 0`)
  once per multi-chunk read; the read's first-chunk logits must match the unhelped read where the help is exact,
  and track the shipped `SAGUARO_PREFILL_HELP` tolerance where it is not (the peer rows round differently, like the
  existing feature / `SAGUARO_SPLIT_OWN`).
- **No hang** on a `7,7,13,13`-style / `10x4`-style split and with cyclic helpers (last stage's helper wraps to the
  first): the guard (`8d73f40`) must keep the fill lend off the wrap edge (the code only lends when the helper is a
  *later* stage, so the first stage's helper = stage 1; the wrap is never lent).
- **Speed**: measure the fill-chunk win against `+8 %` / `+2 %` / `+1 %` (4K / 16K / 32K) from the model; if the
  real win is ~0 on our cards but the cost model says it wins where the neighbour idles longer / the links are
  faster, that result belongs in `logs/strata/FUTURE-IMPROVEMENTS.md` under "may win on other cards" (see Open
  questions).
- Once a helper-own-scratch steady-state path is added, re-enable the guard's `chunk_put_` waits across stages.

## Open questions / notes

- `docs/PERF-LEDGER.md` and `logs/strata/FUTURE-IMPROVEMENTS.md` (and `logs/maya/AB-ds4-read-help-20261110.md`)
  are **not present in this worktree** (no `logs/` tree exists here), so I could not read the ledger's prior
  attempts nor file the "may win on other cards" note - recorded here instead. They presumably live in the
  integration repo.
- This enabled subset is deliberately **conservative** (fill chunk only, later-helper only). It is real and
  deadlock-free by construction, but it is the first step the plan calls for, not the full DS4 -11.7 %; the steady
  -state path needs the helper's own scratch (documented in `prefill_help.hpp`).
- `prefill.cpp` could not be compiled here (no CUDA/HIP). The diff was reviewed against the existing
  single-chunk-help path it reuses; the manager's first CUDA/HIP compile is the check.
- No serve / Python change, so `tools/saguaro/extract_qfn_engine.py` is not owed and `serve/qfn_engine.py` was not
  touched.
