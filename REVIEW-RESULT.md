VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - int-136-buildfix2 (brief range 39e2655..HEAD; the task's work is 9e2e3db..HEAD)

Reviewed 2026-12-10, read-only per REVIEW-BRIEF.md; this file is the only artifact written (the verification
script and the re-run fallback binary live under the gitignored `scratch/`). Both 1.3.6 build fixes are correct
and verified as far as this cardless box - no CUDA 12.x toolkit, no ROCm, no GPU - allows. The code is
mergeable; I found no code defect. Two findings, both in the report's prose, neither blocking and neither
owing a code change. Every re-runnable claim I could run here I re-ran; the two real toolkit compiles
(Paul's CUDA 12.0.140 sm_61, mortar's gfx1201 HIP) are on other hosts and stay the manager's gate.

## 0. Scope - the brief's range carries already-reviewed work

The brief names `git diff 39e2655b4f..HEAD`. `39e2655b4f` ("dev: 1.3.6-dev - VERSION and the CHANGELOG's
unreleased section") is an ancestor 700+ commits behind HEAD, and that entire span is already-reviewed carry:
the q1-int-136b integration (reviewed at `c1e1319a40` - the REVIEW-RESULT this file replaces) and
int-136-buildfix (reviewed at `ba533a4964`, MERGE). Re-reviewing it is neither feasible nor intended. The task's
own work - the subject of `PLAN-int-136-buildfix2.md` / `REPORT-int-136-buildfix2.md` - is `9e2e3db6eb..HEAD`
("Base: saguaro/q1-int-136b (9e2e3db6e)"), three commits on `saguaro/q1-int-136-buildfix2`:

- `582e6bfdc6` step 1 - `src/ds4/ds4_model.cu` (+6)
- `127bba4a36` step 2 - `engines/qfn/CMakeLists.txt` (+4/-2), `engines/qfn/src/prefill/moe_mmq.cu` (+13/-1)
- `bdc6d2e4a1` the report (+242)

`git diff --stat 9e2e3db6eb..HEAD` is exactly those four files, 265 insertions / 3 deletions. This review is of
that work; the carry is noted, not re-audited (the prior two reviews stand).

## 1. Step 1 - `cudaGetKernel` / `cudaKernel_t` behind `CUDART_VERSION >= 12030` (ds4_model.cu)

Correct. The two graphs kernel-name sites are wrapped, nothing else in the tree touches these names:

- `src/ds4/ds4_model.cu:25434` `#if CUDART_VERSION >= 12030` opens the `kernel_name` helper's lookup;
  `:25435-25437` are the original three lines (`cudaKernel_t kf`, `cudaGetKernel(&kf, stub)`, `kname(&nm, kf)`),
  byte-identical to the pre-fix code; `:25438-25440` `#else (void) stub; #endif`; `:25441` `return nm`. Below
  12030 the helper yields the static `"?"` (`:25431`).
- `src/ds4/ds4_model.cu:25632` `#if ... >= 12030` opens the orphan-node name capture (the `NameFn`/`kname`
  dlopen block, `cudaGetKernel`, `kname(&nm, kf)` at `:25644-25646`); `:25647` `#endif` with no `#else`, so
  below 12030 the whole capture is skipped and `nm` (declared `:25631`) stays `"?"` for the `:25648` fprintf.
  No variable declared inside the `#if` is used after it.
- Whole-tree grep (`git grep -E 'cudaGetKernel|cudaKernel_t'`): 6 hits, all inside those two guards (2 guard
  comments + 4 guarded lines). No unguarded use anywhere. The plan's other named families are clean:
  `cudaLibrary` 0 hits, `cudaGraphKernelNode*SetAttribute` 0 hits (the three `cudaGraphKernelNode` hits are the
  older `...GetParams`, not a 12.3+ name).
- Branch direction: on the 13.1 build host (`CUDART_VERSION 13010 >= 12030`) the `#if` branch compiles - the
  exact original code; on Paul's 12.0.140 (`12000 < 12030`) the `#else`/skip compiles. The `#if` branch is the
  one the green DS4 build took.
- Pre-feature behaviour: `git log -S cudaGetKernel -- src/ds4/ds4_model.cu` shows the name arrived only with the
  graphs port `d2e72e25aa` ("Port project-maya#1590: DS4 decode windows as CUDA graphs"), and
  `git grep -c kernel_name d2e72e25aa~1` is 0 - the parent has no `kernel_name`/orphan-naming block at all. So
  the `#else` anonymous fallback removes no previously-working feature (the graphs feature itself is opt-in,
  off). The report's "exactly what the code did before" phrasing is loose (see INFO-1); the substance holds.
- Fallback re-run (independent): I recompiled `scratch/fallback/test_pre12030.cpp` - it `#define`s
  `CUDART_VERSION 12000`, includes the verbatim `kernel_name.inc`, and builds under host `g++ -std=c++17 -Wall
  -Wextra ... -ldl` with no CUDA runtime - rc 0, empty stderr, and running it prints `kernel_name -> ?`. If the
  `#if` branch were taken it would fail on the undefined `cudaKernel_t`/`cudaGetKernel`; it is not taken.
- Build freshness: `scratch/build-t4/CMakeFiles/maya-ds4.dir/src/ds4/ds4_model.cu.o` (06:34) postdates the
  source mtime (05:06) and the step-1 commit (05:23); `scratch/maya-ds4.log` ends `[105/105] Linking ...
  saguaro-ds4` with 0 error lines and `[101/105] ... ds4_model.cu.o` and no diagnostic from that file.

## 2. Step 2 - the dp4a expert tiles stay out of the wave32-RDNA HIP build (qfn)

Correct, and the CUDA path is untouched.

- Exclusion is HIP-branch-only: `engines/qfn/CMakeLists.txt:2526-2534` - the `elseif(SAGUARO_PREFILL_MMQ)`
  wave32-RDNA block's `_strata_mmq_sources` no longer lists `src/kernels/cuda/dp4a_mmq.cu` (the list is
  moe_mmq, moe_fused*, moe_f16_kq*, ggml_cuda_host, quantize). That block requires `SAGUARO_ENABLE_HIP=ON`
  (`:144-145` FATAL_ERROR otherwise) and `SAGUARO_ENABLE_CUDA AND SAGUARO_ENABLE_HIP` is a FATAL_ERROR
  (`:147-148`), so it is wave32-RDNA-only. The CUDA branch `if(SAGUARO_ENABLE_CUDA)` still compiles the file
  whole: `:2272` `add_library(strata_mmq STATIC src/prefill/moe_mmq.cu src/kernels/cuda/dp4a_mmq.cu ...)`. The
  gfx906 block is not touched by the diff.
- The guard closes under HIP: `GGML_USE_HIP` is defined for `strata_mmq` in both HIP branches - wave32 at
  `:2562` (`PRIVATE GGML_USE_HIP=1`) and gfx906 at `:2877`. So `#if !defined(GGML_USE_HIP)` in `moe_mmq.cu` is
  false wherever the file is excluded.
- Caller guards: `engines/qfn/src/prefill/moe_mmq.cu` - the `dp4a_mmq.hpp` include (`:14-16`) and the five call
  sites (`supported` `:410-413`, `fits` `:447-451`, `quantize` `:549-554`, `quantize_scatter` `:563-568`,
  `Context::run` `:588-613`) are each behind `#if !defined(GGML_USE_HIP)`, the same guard the file's NVFP4
  paths already use (`:437`, `:509`, `:681`). The diff adds only `#if`/`#endif` lines and one comment - no logic
  line changed.
- Independent conditional-tracking (my `scratch/review_guards.py`, a stack-machine preprocessor evaluator, not
  the coder's script): with `GGML_USE_HIP`+`__HIPCC__` defined, **0** active `dp4a` lines; with neither defined
  (the CUDA build), **15** active `dp4a` lines (the pre-existing set); `#if`-family opens 42 = `#endif` 42,
  depth never negative, 0 at EOF. This matches the report's section-3(a) claim exactly.
- No dangling reference under HIP: every `strata::kernels::dp4a::` use in `moe_mmq.cu` (10 sites) is inside one
  of the six guards, and the file uses nothing else from the excluded chain - no `f32_from_f16`/`f16_from_f32`
  (`f16_bits.hpp`), no `dot4`/`strata_spin_pause`/`__dp4a`/`__nanosleep`. `pad512` is local to the file
  (`:64`), so dropping the include cannot orphan it. The file's own `__forceinline__` device block (`:173`) sits
  inside the pre-existing `#if !defined(GGML_USE_HIP)` at `:165`, so it is not a HIP-build concern and is not
  touched by the diff.
- Feature-OFF/CUDA byte-identity: under CUDA `GGML_USE_HIP` is undefined, every new guard is open, and the only
  deltas from base are the guard lines and one comment - the CUDA translation unit is the one before. The report
  leaves `dp4a_mmq.cu` itself untouched (its `__HIPCC__` stub simply becomes unreachable in the wave32 HIP
  build); agreed, and flagged by the report as a cleanup candidate only.
- Build freshness: `scratch/build-t4/qfn/CMakeFiles/strata_mmq.dir/src/{prefill/moe_mmq,cuda/dp4a_mmq}.cu.o`
  (06:19 / 06:18) postdate the sources (05:48 / untouched) and the step-2 commit (06:07); `build-engine.log`
  (252,984 bytes) shows `[133/201] ... dp4a_mmq.cu.o` and `[157/201] ... moe_mmq.cu.o` with 0 error lines and
  no warning or error from either file - matching the report's section-4(a).

## 3. Checks I re-ran (CPU-only, no GPU)

- `tools/check_pre75.py .` - rc 0, "184 CUDA source(s) of the Pascal-tier engines ... every sm_70+ intrinsic
  sits in a guard the sm_61 pass does not compile". Matches the report.
- `tools/check_hip_compat.py` - rc 0, "every CUDA name and header the HIP build compiles has a mapping, no
  inline PTX, and no void* arithmetic". (A tool-internal `SyntaxWarning: 'int' object is not callable` prints;
  the diff touches no Python, so it is pre-existing and not of this task.)
- The step-1 fallback recompile (section 1 above).
- The build logs / object artifacts / freshness (sections 1-2 above) - I did **not** re-run the full sm_75
  engine builds: the diff under CUDA is byte-identical to base, the guards are balanced, the objects and green
  logs are present and postdate the sources, and a rebuild would only re-confirm. The real gates are on other
  hosts (section 6).
- Section-5 citation spot-checks: `engines/qfn/src/core/verify.cpp:3108` guards `cudaFuncGetName` at `>= 12030`
  (the report's precedent) - present; `engines/qfn/include/strata/core/dma_batch.hpp:68` wraps
  `cudaMemcpyBatchAsync`/`cudaMemcpyAttributes`/`cudaMemcpySrcAccessOrderStream` in
  `... && defined(CUDART_VERSION) && CUDART_VERSION >= 13000` with a nested `>= 13040` for
  `cudaMemcpyFlagPreferOverlapWithCompute` (`:78-80`) and a one-by-one fallback (`:99-103`) - as the report's
  table says; `src/kernels/cuda/glm_dense_mv.cuh:364` uses `cudaErrorMisalignedAddress` with no `CUDART_VERSION`
  guard in the file - the report's flagged item, accurately surfaced.

## 4. Hygiene

- Commits: one per step, each naming only its own file(s) (`582e6bfdc6` -> ds4_model.cu; `127bba4a36` ->
  CMakeLists.txt + moe_mmq.cu; `bdc6d2e4a1` -> the report), author Ken Sanislo, and no `Co-Authored-By` /
  `Claude-Session` / `Assisted-by` / `Generated with` trailers in any of the three messages. Matches the plan's
  "commit per fix, named paths".
- Generated file: `serve/qfn_engine.py` is untouched by the task work (`git diff 9e2e3db6eb..HEAD --
  serve/qfn_engine.py` is empty). Note for the record: in this worktree that file self-identifies as source
  ("This file is the source: edit it directly"), and the generator pair the house rule names
  (`tools/saguaro/extract_qfn_engine.py`, `engines/qfn/serve/server.py`) does not exist here - so the
  "changed only via source + generator" check is moot; the task also never touches the QFN Python server (its
  changes are CMake + CUDA kernels). The check holds.
- Secrets / outside paths: the code diff carries no secret-like string (the grep's only hits are the C++ `tokens`
  parameter and the report's "one-token GEMV" prose) and no absolute path in any added code line. The report's
  prose cites the worktree's own path and the plan-sanctioned toolchain (`/opt/llm/saguaro/.venv/bin/python`,
  `/usr/local/cuda/bin/nvcc`) - documentation, not a code dependency.
- Locks / threads / stdout: the diff adds no `mutex`/`lock`/`thread`/`atomic`/`printf`/`fprintf`/`cout` line -
  it is pure compile-time guarding - so the nested-lock / stdout-interleaving checks are N/A and hold.

## 5. Findings

Neither finding is a code defect; neither owes a change to `src/` or `engines/`. Both are in the report's prose.

### LOW-1 - the report's risk framing for the `12030` guard runs the wrong way (REPORT-int-136-buildfix2.md:58-59, :218-219)

The report guards `cudaGetKernel`/`cudaKernel_t` at `>= 12030` on the `cudaFuncGetName`-is-12.3 precedent and
says (REPORT:58-59) "if `cudaGetKernel` in fact landed a touch later, the guard only ever excludes the name
lookup a little more aggressively, never mis-compiles", repeated at REPORT:218-219 ("if the name landed later,
the guard only excludes the name lookup a little more aggressively, so the risk is a missing debug name on 12.x,
never a mis-compile"). That inverts the risk. The `#if` branch compiles whenever `CUDART_VERSION >= 12030`, so
the guard is safe only if the name exists in **every** version `>= 12030`:

- name landed **at or before** 12030 -> safe; a guard set above the true landing only over-excludes (a missing
  debug name on the versions in between) - this is the "missing debug name, never a mis-compile" outcome, and it
  belongs to the *earlier* case;
- name landed **later** than 12030 (say 12.4) -> a build on a version in `[12030, landing)` - CUDA 12.3 - takes
  the `#if` branch with the name still undeclared and **mis-compiles**, exactly the break class this task fixes.

So "never a mis-compile" holds only under the assumption, not as the report states it. Practical impact here is
nil - the only CUDA 12.x box in play is Paul's 12.0.140 (`12000 < 12030`, takes the `#else`) and the build host
is 13.1 (name present, build green) - and the report does ask for the one-line confirm against a 12.x header
(REPORT:217-218), which is the right resolution. Suggested report touch (manager's call, not owed to merge):
swap the two cases, or state the guarantee conditionally ("safe iff the name landed at or before 12030; confirm
the minor before any 12.3 CUDA box is added"). The code needs no change.

### INFO-1 - "the pre-feature behaviour ... exactly what the code did before" overstates (REPORT-int-136-buildfix2.md:16, :60, :62)

REPORT:62 says the `#else` anonymous-`"?"` branch "is exactly what the code did before the graphs port added
naming". `git log -S kernel_name` / `git grep -c kernel_name d2e72e25aa~1` (section 1) show the graphs port
`d2e72e25aa` introduced the whole `kernel_name` + orphan-naming path - its parent has no such block at all, not
even an anonymous one. So there was no prior "naming behaviour" to reproduce; the `#else` is a safe degradation
of a brand-new debug path to "no name", and the graphs feature is opt-in/off. The report's conclusion (the fix
"degrades to the old behaviour, it does not remove a feature") is correct; only "exactly what the code did
before" is imprecise. Wording only.

## 6. Left to the manager (the no-GPU / no-12.x / no-ROCm rule)

GPU or other-toolkit work this box cannot do, listed per the run's rule:

1. **Paul's CUDA 12.0.140 sm_61 compile of `saguaro-ds4`** - the real step-1 gate. CUDA 13.1 (this host) cannot
   build sm_61 and there is no 12.x toolkit here; the `#else` fallback was compiled standalone under a faked
   `CUDART_VERSION 12000`, but only the real 12.0.140 headers confirm it.
2. **mortar's gfx1201 HIP compile of `engines/qfn`** - the real step-2 gate. No ROCm here and
   `tools/hip_syntax_check.py` neither runs on this host nor covers `engines/qfn/`; the fix is verified by
   conditional tracking and the unchanged CUDA build, but only a real hipcc/gfx1201 build confirms it (the
   report's `qfn-hip-compile` CI job is the natural place).
3. **Confirm `cudaGetKernel`/`cudaKernel_t`'s minimum CUDA version against a 12.x header** - resolves the
   `12030` assumption and LOW-1 above; if it landed after 12.3, raise the guard threshold (no 12.3 box is in the
   fleet today, so this is prophylactic).
4. **The GLM `cudaErrorMisalignedAddress` name-use** (`src/kernels/cuda/glm_dense_mv.cuh:364`, REPORT section 5)
   - verify the enum name's minimum CUDA version against a 12.x header; if 12.1+, guard it or substitute the
   value `716`. Outside this plan's DS4/qfn scope; the report surfaces it correctly, I confirm the cite.
5. **Runtime, on card, neither engine** - both builds here prove compilation, not runtime. The DS4 graphs
   kernel-name path (step 1) and the qfn dp4a expert-tile path (step 2, CUDA side - the P40's prompt read) have
   had no GPU verification on this tree; the dp4a path is owed a card run on sm_61/sm_75 hardware.

## 7. Verdict

MERGE-WITH-NITS. Both fixes are correct, minimal, and do exactly what the plan asked - step 1 guards the two
`cudaGetKernel` sites behind `>= 12030` with an anonymous-name fallback that provably compiles and removes no
feature; step 2 excludes `dp4a_mmq.cu` from the wave32-RDNA HIP build and puts its five caller sites plus the
include behind the file's existing `#if !defined(GGML_USE_HIP)` guard, leaving the CUDA build byte-identical.
The CUDA path is unchanged, the guards balance (42/42, 0 dp4a lines under HIP), the tree's own pre-75 and
hip-compat checks pass, the build logs and fresh objects back the report, and commit hygiene is clean. The two
findings are report-prose only (a reversed risk sentence and an overstated "pre-feature" phrase); neither blocks
the merge and neither changes a line of code. The two real toolkit compiles and the on-card runs stay with the
manager (section 6).