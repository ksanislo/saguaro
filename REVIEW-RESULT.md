# Review: PR1225 — IQ2_XXS / IQ2_S fast FP16 dequant (`360eb0fd9..HEAD`)

**Verdict: MERGE-WITH-NITS**

Scope: `src/prefill/moe_mmq.cu` (+77), `docs/SETTINGS.md` (+1), the report (force-added). Nothing else; commit messages
carry no Co-Authored-By / Claude-Session / Assisted-by lines. All findings verified against the pinned ggml
(`3cf03257f`, confirmed by `third_party/ggml/VERSION.txt`); `third_party/ggml/ggml-common.h` is byte-identical to the
pinned `ggml/src/ggml-common.h`, and `build-1225/strata-ggml-cuda/{dequantize.cuh,convert.cu}` are identical to the
pinned sources (the swiglu patch does not touch them), so the reference audited here is the one that ships.

## The brief's specific questions

1. **Is the arithmetic ggml's, in the same order (bit-identical claim)? — Yes.** Line-by-line against the pinned
   `ggml/src/ggml-cuda/dequantize.cuh`: iq2_xxs reads (`moe_mmq.cu:265-270`) match `dequantize.cuh:280-286`
   (`qs + 4*ib` window, byte-`il` grid index, `aux32 = q2[2]|q2[3]<<16`, `d = (float)h*(0.5f+(aux32>>28))*0.25f`,
   `s7 = (aux32>>(7*il))&127`); iq2_s reads (`moe_mmq.cu:288-290`) match `dequantize.cuh:317-319` (grid index
   `qs[4ib+il] | (qh[ib]<<(8-2il))&0x300`, scale nibble `scales[ib]>>4*(il/2)&0xf`, signs
   `qs[QK_K/8+4ib+il]`). The product `d * grid[j] * ±1.f` keeps the same left-to-right order per `j`
   (`moe_mmq.cu:274,294` vs `dequantize.cuh:288,322`), and the only rounding anywhere is the final F32→F16
   (`__float2half` = RN-even = ggml's `ggml_cuda_cast` implicit float→half, `convert.cuh:35-62`). Everything upstream
   of it is exact in F32 (h is 11 significand bits × (0.5+s) ≤ 5 bits = ≤ 16 bits; ×0.25 exact; grid bytes are 0..3),
   so the claim is compiler-flag-proof — `-use_fast_math`/FMA/FTZ cannot move a bit. `ksigns_iq2xs[s7] ==
   s7 | (popc(s7)&1)<<7` (`moe_mmq.cu:270`) verified programmatically for all 128 entries (`ggml-common.h:513-523`);
   `kmask_iq2xs[j] == 1<<j` (`ggml-common.h:509-511`). The thread map differs from ggml's (here `ib=gi/4, il=gi%4` via
   `gi>>2`/`gi&3`, `moe_mmq.cu:264`; ggml `il=tid/8, ib=tid%8`, `dequantize.cuh:279-280`) but both are bijections over
   the same 32 `(ib∈0..7, il∈0..3)` pairs and each writes the offset `32*ib + 8*il = 8*gi`
   (`moe_mmq.cu:275,295`) — identical value per output element either way.
2. **Out-of-range read on a partial last block? — No.** `n % QK_K != 0` returns false before any CUDA call
   (`moe_mmq.cu:304`), so no partial super-block ever enters the kernels; the loop guard `(t>>5) < nsb`
   (`:262,:284`) makes the tail threads of the last block idle. All in-block indices are in range for the pinned
   structs (`ggml-common.h:380-402`: `qs[64]`, `qh[8]`, `scales[8]`): max `qs` byte 63, `qh` 7, `scales` 7. If a tensor
   ever had `n % 256 != 0`, the fast path bails and ggml's own launcher (also full-blocks only,
   `convert.cu:318-320`) gives the old behaviour.
3. **Default path on our GLM (IQ3_S) launches the same kernels? — Yes.** `iq2_to_f16` returns false at the type test
   (`moe_mmq.cu:304`) with no CUDA API call for any type but IQ2_XXS/IQ2_S; the tail of `to_f16` (`:326-331`) is
   byte-identical to `360eb0fd9`'s (diffed against `git show 360eb0fd9:src/prefill/moe_mmq.cu`), and
   `to_f16_supported` is untouched (`:247`). IQ3_S still lands in `dequantize_row_iq3_s_cuda`.
4. **Feature OFF byte-identical? — Yes.** `SAGUARO_PREFILL_FAST_DEQUANT=0` → `on=false` → return false at `:304`
   before any CUDA call. Under HIP the whole addition is `#if !defined(GGML_USE_HIP)` (`:249-317`, `:320-325`), and
   the file compiles as HIP with the new code absent.
5. **Locks / threads / stdout.** No mutexes anywhere in the file; no stdout writes (only `ck`'s existing
   stderr-on-failure, `moe_mmq.cu:21-26`); the new `ck(cudaGetLastError(), "to_f16")` (`:322`) is the file's existing
   post-launch convention (`:124,:157,:226-244`) and the old path's identical `ck` at `:329` is preserved. The env
   static is a thread-safe magic static (`:300-303`).
6. **Generated file.** `serve/qfn_engine.py` is not in the diff; re-running the generator
   (`tools/saguaro/extract_qfn_engine.py`) regenerates it byte-identically (tree stays clean) — in sync, untouched.
7. **No outside-repo paths, no secrets in code.** The only box paths are prose in the report.

## Checks this review ran itself (each one, at a time)

- `tools.test_docs_new_engines`: Ran 7 tests — **OK**. `tools.test_rename_upstream`: Ran 25 tests (39.8 s) — **OK**.
- Single-TU compile of `src/prefill/moe_mmq.cu` with CUDA 13.1 nvcc and the exact `build-1225/build.ninja` flags
  (sm_75, `-std=c++20 --extended-lambda -use_fast_math`, `MAYA_MMQ_GLU=1`): **zero diagnostics**
  (`scratch/review_moe_mmq_sm75.o`).
- `tools/hip_syntax_check.py` (rocm-7.1-syntax, gfx1201, pinned ggml): this file **1 of 1 clean**; full sweep
  **80 of 80 clean**.
- Port fidelity: the hunks are byte-identical to `ref/pr1225.diff` except the three `MAYA_`→`SAGUARO_` renames
  (`:252,:255,:301`, docs row) and the two deviations in N2. No stray `MAYA_`/`STRATA_` variants anywhere in
  `src/ docs/ tools/` (only in `ref/`, as intended). Caller sites checked: `src/core/glm_prefill.cu:3575,3586` —
  `n` is a whole number of quantized rows and the 16-byte stores at `moe_mmq.cu:275,296` hit 16-B-aligned offsets
  off `S->w16` (the same pointer cublas takes as `CUDA_R_16F`).

## Findings by severity

**Fix-first: none.** No correctness bug found; the bit-identical and OFF-path claims hold up.

Nits (none blocking, all disclosed in the report):

- **N1 — `moe_mmq.cu:305-308`**: the `static int sms[]` SM-count cache is a lazy fill with no synchronization; two
  threads on the same device can race in `cudaDeviceGetAttribute`/the store. Benign in practice (idempotent same-value
  writes; `on` at `:300` is properly guarded, `sms` is not) and inherited verbatim from upstream
  (`ref/pr1225.diff:77-80`).
- **N2 — `moe_mmq.cu:12,267`**: two deviations from "verbatim", both safe and arguably improvements: `#include
  <algorithm>` (needed for `std::min` in our include chain) and `((uint32_t) q2[3] << 16)`, where upstream's
  `q2[3] << 16` is signed-shift UB after int promotion for values ≥ 32768 (same result, defined here).
- **N3 — `moe_mmq.cu:310`**: local `blocks` shadows the file-scope `blocks()` helper (`:91`); as upstream, and the
  helper is not referenced in that scope.
- **N4 — no runtime bit-parity evidence on our hardware.** Confirmed the report's premise: no test exercises
  `mmq::to_f16` (its only callers are `src/core/glm_prefill.cu:3575,3586`; the `to_f16`s in `tests/` belong to ik2/hy4),
  and the plan's "Don't" ruled out a new parity program. Upstream's 0-of-7.2B check is not reproduced here (no GPU);
  the kernels ship default-on on IQ2 expert models, compile-verified only. The static analysis above is strong, but a
  GPU parity run against `ggml_get_to_fp16_cuda` should happen on a real card before leaning on the speed claim.
- **N5 — sm_61/sm_70 codegen unverified here**: CUDA 13.1 on this box starts at `sm_75` (`nvcc --list-gpu-code`
  confirmed), so Pascal/Volta was checked by audit only — `__launch_bounds__`, `__shared__`, `__syncthreads`,
  grid-stride, `__popc` (sm_20+), scalar `__float2half`, one `uint4` store; no mma/wmma/`__half2`/cp.async. Worth one
  CUDA-12 compile of this file on a CI box.
- **N6 — credit line**: `ref/pr1225.txt` names no human author (only "Generated with Claude Code", `:32`), so
  "Port of project-maya PR #1225 by Claude Code" matches "as in the PR text"; amend if the real author surfaces.
- **N7 — the plan's two tests validate the docs/rename layer, not the kernels** (they pass; the kernels are covered
  only by compiles here — that is the ceiling without a GPU).

Docs row (`docs/SETTINGS.md:100`) sits in upstream's slot with the brand swap, env semantics match the code
(`atoi != 0`, unset = on), and the two named test modules pass with it.
