# REPORT-port-qwen4-dflash2-hip — Qwen4 DFlash2 phase 2: the HIP (gfx1201 / gfx1100) port and the Metal plan

Phase 2 of the Qwen4 DFlash2 line. The plan (`PLAN-port-qwen4-dflash2-hip.md`) asked for three
things: port the CUDA path to HIP behind the qfn shim for the RDNA wave32 targets, write the
Metal plan as a doc, keep MTP the default, and add a CHANGELOG line. The headline result: **the
audit found the DFlash2 path was already HIP-complete when phase 1 shipped it** — `dflash2.cpp`
carries `SAGUARO_USE_HIP` branches, `dflash2.cu` is in the HIP target, the shared shim maps every
CUDA name the path uses, `dp4a` resolves to RDNA's signed dot4, the shuffles are full wave32
masks, and the attention kernel's LDS is inside the 64 KiB limit. The **one** gap the audit found
was a float-contraction hole in the opt-in head re-quant (`df2_head_q4.hpp`), fixed in step 1.
Everything else was verified HIP-clean at source on this host, which has **no ROCm and no GPU**;
the real `hipcc` gfx1201/gfx1100 device compile and the card A/B are the manager's (the house
precedent — phase 1's DESIGN §9 and the qsa-tc-sm86 report both leave the real HIP compile to the
manager for exactly this reason). MTP stays the default drafter on every backend.

Base: `saguaro/q1-port-qwen4-dflash2` (phase 1, CUDA). This branch was cut from `dev`
(`39e2655b4f`), not from phase 1, so phase 1 (`50dd397127`, its tip) was merged in first as a
fast-forward before any work — no merge commit, and `50dd397127` is an ancestor of this branch's
tip. Disclosed here because the plan names phase 1 as the base and the branch did not start on it.

## 0. Host and toolchain (disclosure)

The plan says to compile/syntax-check for gfx1201 "in your own scratch build dir **on mortar**".
This run is on **`mangonel`**, not mortar, and mangonel has **no ROCm**: `hipcc`, `nvcc`, `clang`,
`clang++`, `hipconfig` are all absent and there is no `/opt/rocm*`. A real gfx1201 device compile
is therefore not possible here. What was done instead, all inside `scratch/` (gitignored) and all
CPU-only with no GPU touched:

- a source-level HIP name-mapping check over the nine files the DFlash2 HIP build compiles
  (`scratch/hipport/check_df2_names.py`, §4);
- a host `-fsyntax-only` pass of the DFlash2 host sources and the wiring against a non-CUDA runtime
  shim (`scratch/hipport/`, §4);
- the two CPU test modules that cover files in this task's scope (§4);
- a manual audit of the device builtins and launch geometry against the shim and against the
  engine's own HIP-compiled kernels (§2).

The real `hipcc` build (`tools/qfn/build_hip.sh`, `HIP_ARCHS=gfx1201` or `gfx1100;gfx1201`) and the
card runs are listed for the manager in §6. This matches phase 1, which also had no ROCm and left
the real HIP compile to the manager.

## 1. What changed (the port)

**The finding.** Phase 1 wrote the DFlash2 path HIP-aware from the start, not CUDA-only-then-ported:

- `engines/qfn/src/core/dflash2.cpp` already has `SAGUARO_USE_HIP` branches: the stream-priority
  opt-in (`:290-298`, `SAGUARO_DF2_PRIO`, using `hipDeviceGetStreamPriorityRange` /
  `hipStreamCreateWithPriority`) and the single-stream-fork default off (`:601-606`,
  `fork_default = false` under HIP, measured on Strix Halo gfx1151). The HIP build's stream and
  capture behaviour was already decided and card-checked on an AMD part.
- `SAGUARO_HAVE_DFLASH2` is defined for **CUDA or HIP** (`engines/qfn/CMakeLists.txt:558-563`), and
  `dflash2.cu` is in the HIP kernel target (`:650`) with `dflash2.cpp` in `strata_engine` (`:811`).
  The HIP build compiles the same sources as CUDA.
- The shared shim (`include/maya/hip_compat/`, force-included by
  `engines/qfn/cmake/hip_backend.cmake`) maps every CUDA runtime / cuBLAS name the path uses
  (§4, `check_df2_names.py`).
- `dp4a` is the shim's signed dot4: `STRATA_DP4A` → `__dp4a` → `__builtin_amdgcn_sudot4` on
  gfx1201/gfx1100 (`intrinsics.hpp:17-29`). The PTX `vmad` fallback in `dp4a.hpp` is guarded
  `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610` (the Pascal sm_60 path), so a HIP build — where
  `__CUDA_ARCH__` is undefined — never sees it. `dflash2.cu` itself contains no inline asm/PTX.

**The one fix (step 1, `8d5d2dda6a`; corrected post-review, `4e97e304a1`).**
`engines/qfn/include/strata/kernels/df2_head_q4.hpp`'s `df2_mul_rn` / `df2_add_rn` took the
`__fmul_rn` / `__fadd_rn` form only under `__CUDA_ARCH__` and fell back to a bare `a*b` / `a+b`
otherwise. On a HIP build `__CUDA_ARCH__` is undefined, so the device took the plain-multiply branch
— and clang contracts the inlined `x*id + 8.5` pair (the `SAGUARO_DF2_HEAD_Q4` device re-quant's
scale-times-id + zero-point) into a single FMA, which can move a Q4 code at a tie. The step-1 fix
widened the guard to `#if defined(__CUDA_ARCH__) || defined(__HIPCC__)` so both HIP passes take the
rounded intrinsics; the review (`REVIEW-RESULT.md`, HIGH) found that form unsound and this report is
corrected with it. HIP's `__fmul_rn` is itself a plain product clang may fuse — the tree's own
card-verified testimony says so (`iq_kernels.cu:2938-2956`: "HIP's `__fmul_rn` is a plain product, so
there the product is written here under contract(off)"; the gfx906 shim's `strata_hip.h:280-297`
wraps the names contract-off for exactly this; `docs/AMD_RDNA4.md:88`'s gfx1201 1-ULP fix was
explicit contract-off helpers; `CMakeLists.txt:791-795` gives `elementwise.cu` / `quantize_act.cu`
per-file `-ffp-contract=off` because contraction to an FMA changes tie results) — so the widening
was a no-op against the very contraction it exists to stop, and it additionally made the HIP
**host** pass call `__fmul_rn` on no in-tree support for the claim that ROCm carries the name in
both passes (every unguarded precedent use is inside a `__device__` / `__global__` function). The
corrected fix leaves the `__CUDA_ARCH__` branch as is and, under `__HIPCC__`, takes the
`iq_kernels.cu:2945-2947` form: `#pragma clang fp contract(off)` + plain `a * b` / `a + b`. The
pragma inside the `STRATA_HD` function governs both HIP passes (clang honours it in the host pass
too), so the pair stays two roundings under every reading of clang's HIP `-ffp-contract` default and
no pass depends on the intrinsic's name resolving. The CUDA and host shapes are unchanged: the
`__CUDA_ARCH__` device branch is untouched, and the host copy that `df2_head_q4_test` compiles (with
`-ffp-contract=off`) keeps its plain multiply. Deliberately **not** done: adding `dflash2.cu` to the
HIP build's `-ffp-contract=off` list (`CMakeLists.txt:788-791`, applied to `elementwise.cu` /
`quantize_act.cu`) — that would de-fuse the attention S-tile and `ss` reductions against CUDA and
cost RDNA4 FMA throughput, and those reductions are not ggml-pinned, so the targeted fix is the
right scope.

**Verified byte-identical elsewhere.** The three compilation shapes were checked with `g++ -E` /
`-fsyntax-only` (`scratch/hipport/head_q4_shape.cpp`), again after the correction: the host shape
still emits `a * b`; `-D__CUDA_ARCH__=755` still emits `__fmul_rn` / `__fadd_rn` (CUDA device
unchanged); `-D__HIPCC__` now emits the plain `a * b` / `a + b` under `#pragma clang fp contract(off)`
in both `__host__ __device__` passes (the corrected fix). And `df2_head_q4_test` — which pins the
re-quant against ggml's reference Q8_0 / Q6_K quantize stage — was rebuilt against the corrected
header and reports `13712 blocks … identical` (§4).

## 2. HIP audit: what was verified HIP-complete

Beyond the name mapping (§4), the device path was audited by hand against the shim and against the
engine's HIP-compiled, card-verified kernels:

- **Shuffles.** All 26 `__shfl_xor_sync` sites in `dflash2.cu` use the full mask `0xffffffffu`,
  which is what the shim's full-wave requirement needs; none use a partial mask that a wave32 build
  would have to special-case.
- **Wave32.** RDNA (gfx1201 / gfx1100) is wave32. The reduction trees (the GEMM's `shfl_xor`
  16/8/4/2/1 and the quant/norm's 16..1) stay within 32 lanes, so they are correct on wave32
  without the wave64 handling the shim carries for CDNA parts (gfx908/gfx942).
- **LDS / occupancy.** The attention kernel's static shared memory is 43008 B = 42.0 KiB, inside
  RDNA's 64 KiB-per-workgroup limit; every `__launch_bounds__` is ≤ 1024 threads
  (attn_part 128, gemm8/gemm4 `WARPS*32` ≤ 256, conv_rms_quant 1024).
- **Device builtins.** Every device builtin `dflash2.cu` uses (`threadIdx`/`blockIdx`/`blockDim`/
  `gridDim`, `__syncthreads`, `__shared__`, `__launch_bounds__`, `__global__`, `__device__`,
  `__forceinline__`, the fp16 family `__half`/`__half2float`/`__ushort_as_half`/`__uint_as_float`,
  the vector types `float4`/`int4`/`uint2`/`uint4` and their `make_*`, `dim3`, and the math
  `rsqrtf`/`__expf`/`sincosf`/`fmaf`/`fmaxf`/`min`/`max`/`pow`/`rint`/`__float2int_rn`) is either
  provided natively by HIP or mapped by the shim (`__shfl_xor_sync`, `__dp4a`), and each appears in
  an existing HIP-compiled kernel in this tree (`fused_gr.cu`, `qsa_select.cu`, `iq_kernels.cu`, …).
  This is a precedent-based audit, not a device compile — the real hipcc build (§6) is what turns it
  into a guarantee.
- **No PTX.** `dflash2.cu` has no inline asm / `mma.sync` / `cp.async` / `ldmatrix`; the only PTX in
  the include path (`dp4a.hpp`'s `vmad`) is CUDA-only-guarded (§1).

## 3. Files

Changed on this branch relative to the phase-1 base (`50dd397127`):

- `engines/qfn/include/strata/kernels/df2_head_q4.hpp` — the fp-contract fix (§1, corrected
  post-review), `+15 / -3`.
- `DESIGN-qwen4-dflash2-metal.md` — **new**, the Metal plan the task names (§5 below), `+228`.
- `CHANGELOG.md` — the 1.3.6 line (§5), `+2`.

Created this step (not yet committed): `REPORT-port-qwen4-dflash2-hip.md` (this file).

Verification artefacts, all in `scratch/` (gitignored, not committed): `scratch/hipport/`
(`check_df2_names.py`, `head_q4_shape.cpp`, `gate_shape.cpp`, the built
`df2_pack_gate_test` / `df2_head_q4_test`, and their `.out` logs) and `scratch/build-ggml/`
(the ggml reference the head test links, §4).

Commits on this branch (phase 1 merged in first as a fast-forward):

- `8d5d2dda6a` — step 1: the `df2_head_q4.hpp` HIP fp-contract fix.
- `70f559deae` — step 3: `DESIGN-qwen4-dflash2-metal.md`, the Metal plan.
- `ce4236706b` — step 3 nit: the Metal kernel layer's entry-point count is 20, not 21
  (`dflash2.hpp`'s 22 `void df2_` declarations include the two bench-only variant setters
  `df2_gemm_variant` / `df2_attention_variant`).
- `76e8f2707d` — step 4: the CHANGELOG line.
- `4e97e304a1` — post-review fix (REVIEW-RESULT.md's HIGH finding): the HIP branch takes the
  `iq_kernels.cu` contract-off-pragma + plain-ops form instead of `__fmul_rn` / `__fadd_rn` (§1).
- post-review doc corrections (this file's §1 / §3 / §4 / §6.1, the CHANGELOG's mechanism clause
  and `DESIGN-qwen4-dflash2-metal.md`'s precedent claim) commit with this file.
- step 2 is verification only (no tracked file changed; artefacts in `scratch/`), so no commit.
- step 5 is this report.

## 4. Checks run, and their results

All CPU-only, no GPU, no ROCm. Commands run from the worktree root; temp files in `scratch/`.

- **`scratch/hipport/check_df2_names.py` → rc 0.** The DFlash2-specific HIP name check. It reuses
  `tools/check_hip_compat.py`'s `mapped_names` / `NAME` / comment-stripper against the nine files
  the DFlash2 HIP build compiles (`dflash2.cu`, `dflash2.cpp`, `core/dflash2.hpp`,
  `df2_pack_gate.hpp`, `kernels/dflash2.hpp`, `df2_head_q4.hpp`, `f16_bits.hpp`, `dp4a.hpp`,
  `elementwise.hpp`), with a `SAGUARO_USE_HIP`-aware line filter (the engine's macro, not maya's
  `MAYA_USE_HIP`). Result: `scanned 2476 HIP-compiled lines of 9 DFlash2 files; 156 names mapped in
  the shim` — every CUDA runtime / cuBLAS name the HIP build compiles has a shim mapping. This is
  the check that actually covers `engines/qfn` (see §5 for why the tree's own gate does not).
  Re-run after the post-review fix (`4e97e304a1`): `scanned 2482 HIP-compiled lines … 156 names
  mapped`, rc 0 — the corrected HIP branch adds no CUDA name.
- **`generate.cpp` wiring → 0 unmapped names.** The same name check run over the whole of
  `engines/qfn/src/program/generate.cpp` (phase 1's DFlash2 wiring lives here): zero unmapped
  `cuda*` / `cublas*` names anywhere in the file.
- **`tools/check_hip_compat.py` → rc 0.** The tree's HIP-compat gate. NB: this is the **maya**
  engine's gate — it scans `repo/src|include|tests` keyed on `MAYA_USE_HIP` and does **not** scan
  `engines/qfn` (§5). Its rc 0 confirms the shared shim is intact; it is not evidence about dflash2.
- **`tools/check_pre75.py` → rc 0**, 181 sources (the sm_61 source scan; unchanged by this phase).
- **Host `-fsyntax-only -Wall -Wextra`** of the DFlash2 host sources and the wiring, against a
  non-CUDA runtime shim (`-I engines/qfn/metal/include/metal_compat -I engines/qfn/metal/include
  -I engines/qfn/include`), rc 0 for: `src/core/dflash2.cpp`, `src/program/generate.cpp` with and
  without `-DSAGUARO_HAVE_DFLASH2=1`, `src/core/dmtp.cpp`, and the four DFlash2 benches/parity
  (`dflash2_gemm_bench.cpp`, `dflash2_small_bench.cpp`, `dflash2_attn_bench.cpp`,
  `dflash2_parity.cpp`). `generate.cpp` needs `-DSTRATA_VERSION` and `-DCUDART_VERSION=12060` to
  parse. The only warnings are pre-existing and not from this task (`generate.cpp:18444` unused
  `w`; `:11364` `p2p_ok`, in the no-DF2 shape). This pass proves the host code parses against a
  backend-agnostic runtime and feeds the Metal plan (§5 of the Metal doc); it is **not** a device
  compile.
- **`df2_pack_gate.hpp` under `-D__HIPCC__` → rc 0** (`scratch/hipport/gate_shape.cpp`): the pure
  pack-gate header is shape-agnostic and HIP-clean with no CUDA include path.
- **`df2_head_q4.hpp` three shapes → rc 0** (`scratch/hipport/head_q4_shape.cpp`, re-run after the
  post-review fix): host emits `a * b`, `-D__CUDA_ARCH__=755` emits `__fmul_rn` / `__fadd_rn`,
  `-D__HIPCC__` emits the plain `a * b` / `a + b` under `#pragma clang fp contract(off)` in both
  `__host__ __device__` passes (§1). Host `-fsyntax-only -Wall -Wextra` of the shape TU: rc 0, no
  warnings.
- **`df2_pack_gate_test` → `df2_pack_gate_test OK`, rc 0** (standalone build in `scratch/hipport/`).
- **`df2_head_q4_test` → `13712 blocks, quantize stage + Q8_0 + Q6_K end to end vs ggml: identical`,
  rc 0.** Built against a ggml reference extracted from git history: the tree has no vendored ggml
  at HEAD, but commit `316d55f5f6` vendored ggml at the same pin as `third_party/ggml/VERSION.txt`
  (`3cf03257f219afbe7334045ff7c6a06ac68c627d`), so ggml was extracted from that commit into
  `scratch/ggml-pin/` and built (`scratch/build-ggml/src/libggml-base.a`) with
  `-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF`. `GGML_NATIVE=OFF` matters: the host
  CPU has no `fma` and no `avx2`/`avx512`, so the reference cannot contract either — the test's
  "FMA-less build host" expectation holds and the comparison is against a non-contracting reference.
  This is the test that pins the fix's exactness. Rebuilt against the corrected header after the
  post-review fix (`4e97e304a1`) and re-run: the same `13712 blocks … identical`, rc 0.

The plan named no test modules; the two DFlash2 CPU tests above were run because they cover files
in this task's scope (`df2_head_q4.hpp` is the step-1 change; `df2_pack_gate.hpp` is the shared
pack-gate the HIP build includes). One at a time, as the run rules require.

## 5. Findings, the Metal plan, and the CHANGELOG

**Finding — the tree's HIP source gate does not cover `engines/qfn`.** Both HIP-compat source tools
in `tools/` are the **maya** engine's gate: `check_hip_compat.py` scans `repo/src|include|tests`
keyed on `MAYA_USE_HIP`, and `hip_syntax_check.py` scans `(REPO/"src").rglob("*.cu")` with
`-DMAYA_VERSION` and `include/maya/hip_compat`. Neither reaches `engines/qfn/src`, which uses
`SAGUARO_USE_HIP` (`engines/qfn/cmake/hip_backend.cmake:106`) and has no `include/maya`. So
`engines/qfn`'s HIP compatibility — the build that compiles `dflash2.cu` / `dflash2.cpp` — is
verified today only by a real `hipcc` build, which needs ROCm. `scratch/hipport/check_df2_names.py`
is a source-level substitute for the DFlash2 path specifically. **Follow-up for the manager:**
extend the source gate to `engines/qfn` (a `SAGUARO_USE_HIP`-aware scan of `engines/qfn/src`) so a
CUDA call added there without its shim mapping is caught at source, not only at build time. Phase 1
did not do a real HIP build either (no ROCm), so phase 1's new DFlash2 lines were never
build-verified; `check_df2_names.py` + the `generate.cpp` name check (§4) are the source-level
cover for those until the manager's build runs.

**Metal plan (step 3, `70f559deae` + nit `ce4236706b`).** `DESIGN-qwen4-dflash2-metal.md` (new,
228 lines) makes phase 1's DESIGN §9 ("a Metal phase would port Strata's MSL drafter against our
`Dflash2Drafter` interface") concrete: the current state (the Metal build compiles `generate.cpp`
over the shared host sources with `metal_compat`; `SAGUARO_HAVE_DFLASH2` undefined, so
`dflash2.cpp`/`.cu` are not compiled and `generate.cpp`'s Qwen4 refusal stands); the two routes —
route 1 (compile `dflash2.cpp` for Metal, port Strata's `dflash2.metal` — PR #8807, the Qwen4
geometry — onto the generalized signatures; MSL has no `dp4a`, so the GEMM picks its own form over
the same tiled planes) vs route 2 (an MTP-style Metal-native class), settled by a cheap first step
(define the macro, compile, read the stub list); the kernel work list (the `kernels::df2_*` layer,
20 entry points); the wiring, exactness (the verify window decides; the re-quant's two roundings
survive the MSL port — the step-1 fix is the precedent), tests (the two shared CPU tests already
green, new `mtl_rt`-pattern parity tests, the macOS workflow, an M2 Max A/B against `METAL.md`'s MTP
bar), out of scope, order of work, and five open questions. No code, no build — the doc plans a
phase.

**CHANGELOG (step 4, `76e8f2707d`).** A bullet under the first `### Saguaro 1.3.6 (unreleased)`
section, beside phase 1's dflash2 line, recording that the Qwen4 DFlash2 path is HIP-clean for the
wave32 RDNA targets, the one arithmetic gap closed, the rest verified HIP-complete at source, and
that the real hipcc build and card A/B are the manager's. The pre-existing duplicate empty 1.3.6
header was left untouched.

**Defaults (the plan's rule).** MTP stays the default drafter on every backend. `SAGUARO_DF2_QWEN4`
stays default OFF; `SAGUARO_DF2_HEAD_Q4` (the re-quant the step-1 fix protects) stays opt-in. Nothing
in this phase changes a default or a code path that runs unless the manager opts in.

## 6. The manager's GPU batch

Not runnable here (no ROCm, no GPU). For the manager, in order:

1. **The real HIP build.** `tools/qfn/build_hip.sh <newdir>` with `HIP_ARCHS=gfx1201` (the RDNA4
   target the plan names) or `gfx1100;gfx1201`, `SAGUARO_USE_HIP=1`. This is the first real compile
   of `dflash2.cu` / `dflash2.cpp` for a HIP target and turns the §2 precedent audit into a
   guarantee. Needs ROCm 7 and a `QFN_GGML_DIR` / `third_party/llama.cpp` checkout (neither is on
   mangonel). Watch for: any device builtin the audit missed, the head re-quant's HIP passes (after
   the post-review fix `4e97e304a1` the plain pair under `#pragma clang fp contract(off)` in both
   passes - confirm the pragma survives the build), and the `sudot4` `dp4a` path.
2. **HIP parity.** `ctest --test-dir <newdir> --output-on-failure` — the HIP build's parity tests,
   including `df2_head_q4_test` and `df2_pack_gate_test` on the build host.
3. **The Qwen4 DFlash2 card run + A/B** (phase 1's manager list, now on AMD): the full build, a
   `--draft dflash2` run with `SAGUARO_DF2_QWEN4=1`, the greedy-output identity vs the MTP-only arm,
   the acceptance + tok/s A/B with and without the switch, the `SAGUARO_DF2_ATTN_MODE` A/B, the
   Flash-Next OFF-arm bit-identity regression, and the VRAM figures. Phase 1's DESIGN §9 cites
   Strata's +26-30% decode on gfx1201/gfx1100 — **re-measure, do not inherit** the figure.
4. **The opt-in re-quant check.** A `SAGUARO_DF2_HEAD_Q4` run on the card to confirm the step-1 fix
   holds end-to-end on the device (the two roundings survive, no code moves at a tie).

## 7. Open questions

1. **The source-gate gap (§5).** Should `check_hip_compat.py` / a new gate be extended to
   `engines/qfn/src` (a `SAGUARO_USE_HIP`-aware scan), or is the real `hipcc` build the intended
   only check for that engine? Until then, `engines/qfn`'s HIP compatibility is build-verified only.
2. **The real HIP device compile (§6.1).** Unverified here; the §2 audit is precedent-based. The
   manager's `build_hip.sh` run is the first real evidence.
3. **Metal route 1 vs route 2** (`DESIGN-qwen4-dflash2-metal.md`): settled by the cheap first step
   (define `SAGUARO_HAVE_DFLASH2`, compile, read the stub list). Not started — this phase only plans
   it.
4. **The HIP stream/fork defaults** in `dflash2.cpp` (`:290-298`, `:601-606`) were measured on Strix
   Halo gfx1151 (phase 1). Whether they hold on gfx1201/gfx1100 (RDNA4) is for the manager's card
   A/B (§6.3).

## 8. Run-rule compliance

- Worked entirely inside the worktree; relative paths only (the one absolute path is the venv
  python the run rules name). Temp files only in `scratch/` (gitignored); nothing outside the
  worktree read, listed or written.
- No GPU, no engine run, no `nvidia-smi` (denied by the rules); no ROCm on this host, so no device
  compile (§0).
- No sub-agents; one request at a time; no `cd`/`cd ..`/`git stash`/`pkill -f`/`pgrep -f`.
- Committed after each step with named-path `git add` (never `-A`): `8d5d2dda6a` (step 1),
  `70f559deae` + `ce4236706b` (step 3), `76e8f2707d` (step 4); step 2 changed no tracked file so it
  has no commit; this report is step 5. Phase 1 was merged in as a fast-forward before any work
  (§0), no merge commit.
- No attribution lines (no Co-Authored-By / Claude-Session / Assisted-by).
- `serve/qfn_engine.py` untouched (the run rules forbid editing it; this phase does not need it).
- The two CPU test modules were run one at a time, as the rules require; the plan named no others.