# REVIEW-RESULT - port-qwen4-dflash2-hip (re-review after the post-review fixes)

Verdict: **MERGE-WITH-NITS**

Re-reviewed `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (tip `4bd70d0ce8`) against
`PLAN-port-qwen4-dflash2-hip.md` and `REPORT-port-qwen4-dflash2-hip.md`. The range carries phase 1
(`50dd397127`, merged in as a fast-forward, passed review), the phase-2 work (the one code change to
`engines/qfn/include/strata/kernels/df2_head_q4.hpp`, the Metal plan doc, the CHANGELOG line, the
report), the previous review (`5028f418c3`, FIX-FIRST on the step-1 form - its full text is preserved
in git history and superseded by this file), and the post-review fixes: `4e97e304a1` (the header's
HIP branch), `e29521d1e4` (the claims that rested on the old form), `4bd70d0ce8` (FIX-REPORT.md).
The previous review's single HIGH is fixed soundly - verified below from the tree itself. Everything
re-checked was re-run or re-derived on this host (mangonel, no ROCm, no GPU); the plan names no test
modules, so none were run here; the GPU batch is left to the manager.

## The previous HIGH - fixed and verified

The finding (previous REVIEW-RESULT `5028f418c3`, its lines 13-78 - the FIX-REPORT's citation,
checked against the file as it stood): step-1's guard widening made a HIP build take
`__fmul_rn` / `__fadd_rn`, which (a) is a no-op against the contraction on the wave32 backend -
HIP's `__fmul_rn` is itself a plain product clang may fuse, per the tree's card-verified testimony -
and (b) put the name in the HIP **host** pass with no in-tree support for the "ROCm carries the
names in both passes" claim.

The fix (`4e97e304a1`, `df2_head_q4.hpp:48-57,60-69`): the `__CUDA_ARCH__` branch is untouched
(`__fmul_rn` / `__fadd_rn`, byte-identical); under `__HIPCC__` each helper now takes the
`iq_kernels.cu:2945-2947` form - `#pragma clang fp contract(off)` + plain `a * b` / `a + b` - the
exact form the previous review suggested. Problem (b) is moot with it: the intrinsic's name is out of
both HIP passes, so no pass depends on ROCm carrying it. The comment (`:40-47`) is rewritten with
the mechanism and the withdrawn claim is gone ("no pass depends on ROCm carrying the intrinsic's
name", `:46-47`).

Verified here (CPU-only):

- **The three compile shapes, re-run with `g++ -E`** (`scratch/hipport/head_q4_shape.cpp`): the host
  shape emits `return a * b;` / `return a + b;` (byte-identical to the base); `-D__CUDA_ARCH__=755`
  emits `__fmul_rn` / `__fadd_rn` (the CUDA device unchanged); `-D__HIPCC__` emits
  `__host__ __device__` functions whose bodies are the pragma + the plain pair, in both helpers.
  Host `-fsyntax-only -Wall -Wextra` of the shape TU: rc 0, no warnings.
- **The precedents, at the cited lines** - the form is the tree's own, and card-verified:
  - `engines/qfn/include/strata/platform/hip_compat/strata_hip.h:280-297`: the gfx906 shim's
    `strata_fmul_rn` / `strata_fadd_rn` / `strata_fsub_rn` - `__device__ __forceinline__` helpers,
    the pragma inside the body, plain ops, remapped via `#define __fmul_rn(a, b)
    strata_fmul_rn((a), (b))` - for results "must match a reference bit for bit", against "clang's
    default -ffp-contract=fast-honor-pragmas" (`:282`).
  - `src/ds4/ds4_iq.cu:465-500`: `fadd_no_fma` / `fsub_no_fma` / `fmul_no_fma` / `fma_no_contract`
    helpers (pragma + plain op, plus an `asm volatile` barrier), called nested at the call sites
    (`:519`, `:529`); `docs/AMD_RDNA4.md:88` and `docs/MI50_VALIDATION.md:227` record them
    card-verified 100% bit-for-bit on **gfx906 and gfx1201** - the phase's own target.
  - `engines/qfn/src/kernels/cuda/verify_kernels.cu:327-337`: `gdn_q8_1_store`, a
    `__device__ __forceinline__` helper with the pragma inside the body and no barrier - "S26
    harness: ds.sum differed by 1 ulp without this" (`:329`). This precedent protects only one side
    of a mul/add pair; the fix's helpers carry the pragma on **both** sides of `x*id + 8.5`
    (`df2_head_q4.hpp:52-53,64-65`, the pair inlined at `:89-90`, launched from
    `engines/qfn/src/kernels/cuda/dflash2.cu:943-963`), so it is at least as strong as any of them.
  - `engines/qfn/src/kernels/cuda/iq_kernels.cu:2938-2956`: the testimony ("HIP's `__fmul_rn` is a
    plain product", `:2938-2940`) and the kernel-top form the fix copies (`:2945-2947`).
- **The diff-stat and the name gate**: `git diff 50dd397127..HEAD -- df2_head_q4.hpp` = +15/-3,
  matching REPORT §3; `scratch/hipport/check_df2_names.py` re-run: rc 0, "scanned 2482 HIP-compiled
  lines of 9 DFlash2 files; 156 names mapped" - the corrected HIP branch adds no CUDA name, matching
  FIX-REPORT exactly.
- **The doc corrections (`e29521d1e4`) are consistent**: REPORT §1 (the finding and the corrected
  form recorded; the "ROCm carries the names in both passes" precedent claim withdrawn - it now
  appears only as refuted), §3's +15/-3 and commit list, §4's re-run bullets, §6.1's watch item; the
  CHANGELOG's 1.3.6 line (`CHANGELOG.md:28`) now says "keeps its two roundings on HIP under a
  contract-off region over the plain product (the tree's own pattern for HIP, where the rounding
  intrinsics are plain products clang may fuse)"; `DESIGN-qwen4-dflash2-metal.md:162-169`'s
  inherited precedent claim corrected the same way (MSL has no `__fmul_rn` at all, so the MSL port
  needs the contract barrier either way). No stale assertion of the old form survives anywhere in
  the range.
- **FIX-REPORT.md's citations check out**: "review lines 13-78" is accurate against the review as it
  stood (line 13 the HIGH heading, line 78 the end of the section's Contained paragraph), and its
  reason for not re-running `df2_pack_gate_test` is verified: that test's include closure is
  `df2_pack_gate.hpp` -> `strata/kernels/dflash2.hpp` -> `<cstdint>` (`df2_pack_gate.hpp:11`,
  `kernels/dflash2.hpp:12`); the only `df2_head_q4.hpp` mentions there are comments
  (`df2_pack_gate.hpp:2`, `kernels/dflash2.hpp:110`).

## Nits - neither blocks the merge

1. `engines/qfn/tests/core/df2_head_q4_test.cpp:12` (pre-existing file, outside the range's diff):
   "The device kernel never contracts (`__fmul_rn` / `__fadd_rn`), so what it writes is always the
   strict pair's bits." After `4e97e304a1` the HIP device keeps the two roundings via the
   contract-off pragma (`df2_head_q4.hpp:51-53,63-65`), not the intrinsics, so the parenthetical now
   names only the CUDA device's mechanism. The claim itself stays true on both backends; an optional
   one-line follow-up would extend it to the HIP form.
2. A note, not a defect - the pragma's extent is not observable on this host. The fix rests on
   `#pragma clang fp contract(off)` inside an inline helper's body doing its work; clang is not
   installed here (REPORT §0), so the pragma's scoping (region-local vs from-pragma-to-end-of-TU)
   could not be observed. The requant's two roundings hold under either reading - under both, the mul
   and the add sit inside the pragma region - so this is not a correctness risk. The worst case
   (clang extending the pragma past the function) would compile `dflash2.cu`'s HIP passes
   contract-off from the header's include (`dflash2.cu:5`) onward: a throughput side effect on the
   attention S-tile / ss reductions (HIP only; those are not ggml-pinned and the drafter's output is
   verified, so no output risk), diverging from REPORT §1's stated intent to keep them fused on HIP.
   Every card-verified use of the pragma in the tree is region-local in effect - braced blocks at
   `engines/qfn/src/kernels/cuda/native_moe.cu:61-62` ("contraction off in this block only") and
   `src/kernels/cuda/glmd_rope.cuh:71-79`, helper bodies at `strata_hip.h:283-294`,
   `src/ds4/ds4_iq.cu:465-500`, `verify_kernels.cu:327-337` - which is consistent with region-scoped
   semantics. Optional one-step confirmation during the manager's planned hipcc build: inspect the
   attention kernel's generated code (fma vs separate mul/add), or compile a probe TU with a
   contractible pair after the header's include point.

## Checklist (the brief's items) - everything passes

- **Correctness bugs.** The range's only code change is `df2_head_q4.hpp` (verified:
  `git diff --name-only 50dd397127..HEAD` = that header + five docs), and the fix is sound as above.
  Phase 1's code passed review in phase 1 and was re-checked in the previous review; the fix commits
  touch none of it. Device-audit numbers re-verified here: 26 `__shfl_xor_sync` sites, all full
  `0xffffffffu` masks; no inline asm / PTX in `dflash2.cu`; the only PTX in the include path is
  `dp4a.hpp:27-36`'s `vmad`, guarded `__CUDA_ARCH__ < 610` so a HIP build never sees it;
  `include/maya/hip_compat/intrinsics.hpp:17-26` maps `dp4a` to `__builtin_amdgcn_sudot4` on
  gfx1100/gfx1201; `SAGUARO_HAVE_DFLASH2` is defined for CUDA or HIP
  (`engines/qfn/CMakeLists.txt:558-563`), `dflash2.cu` is in the `strata_kernels` source list the HIP
  build compiles (`:650`), `dflash2.cpp` in `strata_engine` (`:811`); the HIP stream-priority and
  single-stream-fork defaults are in `dflash2.cpp:292-298,603-606`; the engine's HIP macro is
  `SAGUARO_USE_HIP` (`engines/qfn/cmake/hip_backend.cmake:106`).
- **Behaviour with the feature OFF unchanged (byte-identical paths).** `SAGUARO_DF2_QWEN4` and
  `SAGUARO_DF2_HEAD_Q4` stay default OFF; MTP the default drafter. The CUDA device branch is
  untouched and the host shape still emits the plain multiply (`g++ -E`, above); Metal/SYCL builds
  define neither macro and keep the plain multiply (`f16_bits.hpp:28-32`: `STRATA_HD` is
  `__host__ __device__` only under `__CUDACC__`/`__HIPCC__`). The HIP shape is the intended change,
  and `dflash2.cu` had never been compiled for a HIP target before, so there is no established HIP
  behaviour to preserve. Phase 1's Qwen4 refusal with the switch off keeps its control flow
  (`engines/qfn/src/program/generate.cpp:3651-3668`, previous review; file untouched since).
- **Locks / threads / stdout interleaving.** The phase-2 + fix diff adds, moves or touches no code
  outside the one header (file list above): no lock, thread, or stdout/stderr writer is added or
  moved. Phase 1's stream/fork defaults were reviewed in phase 1.
- **Generated files.** `serve/qfn_engine.py` is untouched - zero `serve/` paths in the range's diff -
  and no other generated file appears in it (the 20 changed files are hand-written sources, tests and
  docs).
- **Tests that really exercise the change.** Partial, and disclosed as such (REPORT §4):
  `df2_head_q4_test` pins the requant's arithmetic against ggml but compiles only the host shape (no
  `__HIPCC__`), so it does not exercise the new branch; no CPU test can exercise a HIP device pass on
  this host - the manager's hipcc build is the first. The plan names no test modules, so none were
  run here; the pass claims stand on three legs: the previous review's fresh-build runs at
  `12bb32d666` (`df2_pack_gate_test OK`, `df2_head_q4_test` 13712 blocks identical), FIX-REPORT's
  post-fix rebuild and re-run of `df2_head_q4_test` (13712 blocks identical, rc 0), and the
  host-shape byte-identity proof above (the test's arithmetic is unchanged by the fix, so the
  pre-fix fresh-build result carries over). `df2_pack_gate_test`'s closure provably excludes the
  changed header (above). The maya gates were not re-run either: `tools/check_hip_compat.py` keys on
  `MAYA_USE_HIP` and scans the repo's own `src|include|tests` (`:63-103`),
  `tools/hip_syntax_check.py` scans `(REPO/"src").rglob("*.cu")` with `-DMAYA_VERSION`
  (`:69,:86`) - neither reaches `engines/qfn` (the source-gate-gap finding, REPORT §5, is real), the
  fix commits touch no maya file, and the previous review re-ran both at `12bb32d666` (rc 0;
  `check_pre75` 181 sources).
- **No paths outside the repo, no secrets.** The only absolute path in the range's diff is the
  descriptive `/opt/rocm` in REPORT §0; no credentials, keys or tokens; `scratch/` is gitignored
  (`.gitignore:22`) and absent from the diff.
- **Plan compliance.** The plan's deliverables: the HIP port (delivered as audit + the one fix +
  source-level verification; the plan's "compile for gfx1201 on mortar" could not be honoured - this
  host is mangonel and has no ROCm - and the deviation plus the house precedent is disclosed,
  REPORT §0, with the real build left to the manager); the Metal plan doc
  (`DESIGN-qwen4-dflash2-metal.md`, plus the `ce4236706b` count nit and §5's correction); MTP stays
  the default; the CHANGELOG line (`CHANGELOG.md:28`, beside phase 1's dflash2 line, the pre-existing
  duplicate empty 1.3.6 header untouched).
- **Process.** Named-path commits after each step (`8d5d2dda6a`, `70f559deae` + `ce4236706b`,
  `76e8f2707d`, `12bb32d666`, `5028f418c3`, `4e97e304a1`, `e29521d1e4`, `4bd70d0ce8` - step 2 changed
  no tracked file, so no commit, as the report says); no attribution lines; the branch note checks
  out (`50dd397127` is an ancestor of the tip, no merge commit).

## GPU work left to the manager (nothing GPU-side was run here)

REPORT §6 as amended by FIX-REPORT.md, in order:

1. **The real HIP build.** `tools/qfn/build_hip.sh <newdir>` with `HIP_ARCHS=gfx1201` (or
   `gfx1100;gfx1201`), `SAGUARO_USE_HIP=1` - the first real compile of `dflash2.cu` / `dflash2.cpp`
   for a HIP target; it also confirms the corrected head re-quant's pragma form in both HIP passes.
   The previous review's added check (whether `dflash2.cu`'s HIP host pass resolves `__fmul_rn`) is
   moot - the fix removed the name from both passes. Optional, from Nit 2: confirm the pragma does not
   defuse the rest of the file's HIP passes (inspect the attention kernel's generated code).
2. **HIP parity.** `ctest --test-dir <newdir> --output-on-failure`, including `df2_head_q4_test` and
   `df2_pack_gate_test` on the build host.
3. **The Qwen4 DFlash2 card run + A/B** (phase 1's list, on AMD): `--draft dflash2` with
   `SAGUARO_DF2_QWEN4=1`, the greedy-output identity vs the MTP-only arm, the acceptance + tok/s A/B
   with and without the switch, the `SAGUARO_DF2_ATTN_MODE` A/B, the Flash-Next OFF-arm bit-identity
   regression, the VRAM figures; Strata's +26-30% on gfx1201/gfx1100 re-measured, not inherited.
4. **The `SAGUARO_DF2_HEAD_Q4` device tie check** (REPORT §6.4) - the end-to-end proof the two
   roundings survive on the card, the device-side confirmation of the fixed HIGH.

## Run-rule compliance

Worked entirely inside the worktree; relative paths only; no `cd` / `cd ..` / `git stash` /
`pkill -f` / `pgrep -f`; no sub-agents; no GPU, no engine, no `nvidia-smi`, no CUDA/HIP test
binaries; no test modules run (the plan names none); `serve/qfn_engine.py` untouched; this file
committed by named-path add only; no attribution lines; nothing outside the worktree read, listed or
written; no temp files created (only the existing `scratch/` artefacts read, and `scratch/` is
gitignored).
