# REPORT-nc-n0-4 - NemoChonk (Mistral 5 Nano) N0.4: the GDP chunked WY prefill

Job: PLAN-nc-n0-4.md (N0.4 of ref/PLAN-nemochonk.md section 7, row :315: "GDP chunked WY prefill as
DeltaProduct (3T updates, decay at token boundaries): sm_75 FP16 hi/lo (from gdn_chunk_sm75.cuh), sm_70+
WMMA (CUDA), **NEW HIP WMMA tier for gfx11/12**, FP32 FMA for sm_61; parity vs the step kernel"; Build from:
QFN gdn_chunk.cu tiers, llama.cpp chunked GDN numerics; depends on N0.3; unit L (was M), 8-9 h).
Base: int-p3d 16db01c3af. Branch saguaro/q1-nc-n0-4. Commits: the N0.3 dependency merge 243a392b2
(saguaro/q1-nc-n0-3, reviewed MERGE at 5aa72d324 - N0.4's parity tests read its step kernel and its fixtures),
the CPU library seat 762f197a4, the CUDA/HIP device source e5384f62c. No push.

CPU-only throughout: no GPU, no engine, no nvidia-smi; every test run under `CUDA_VISIBLE_DEVICES=` and
`TMPDIR=$PWD/scratch`; logs under scratch/. No Maya path read, copied or ported (D-043): the math is the repo's
own ref.py transcription of llama.cpp 3ea58b12 (MIT) chunked GDN as the numeric reference, built from our QFN
(gdn_chunk.cu, gdn_chunk_sm75.cuh) and DS4 (ds4_gguf.cu) precedent - all MIT-or-ours. No SAGUARO_* env knobs
(CFG-2, grep clean on the new files). No requantizing (N/A: no quantization code in this job). The MANAGER NOTE
(GGUF shapes: MXFP4 experts + Q8_0/BF16 dense) is N/A for this job - N0.4 is a kernel library, no real weights,
no quantization; the note belongs to N0.2's real-weight path.

## What was built

The GDP mixer's **chunked** (prefill) path as one library, `models/nemochonk/kernels/` (the family's library
location the plan names), on the same one CMake target `nemochonk_kernels` as N0.3's step kernel:

- **`gdp_chunk.hpp`** - the N0.4 API and the single source of truth for the chunk geometry and the dispatch
  rules. `gdp_chunk_prefill(...)` runs `T` tokens through `rows` grouped conversations, updating the state
  in place and writing each token's core to `o`. The chunk geometry is pinned: `kGdpChunkCH = 16` (tokens per
  chunk), `M = r * kGdpChunkCH = 48` (rank-1 updates per chunk), `D = 128`, `V = 64`, `r = 3`, `SEG = 32`
  (chunks per segment the host loops over). The tier enum is `Fma / Wmma / Sm75 / HipWmma`. The dispatch rules
  live here as pure functions - `gdp_chunk_path_of_cuda` / `_of_hip` - that the gate test pins; `gdp_chunk_path()`
  is the per-device cached convenience. The tile sizes the launch sites, the opt-in gates and the gate test all
  read are single definitions here: `gdp_chunk_kkt_smem(d)` (padded to `d+1` columns - 33024 B at d = 128),
  `gdp_chunk_ap_elems(r)`, `gdp_chunk_sm75_tiles()` ((21 T tiles + 12 P tiles) * 128 = 4224 halves),
  `gdp_chunk_sm75_smem()` (41472 B, under the 48 KB default so the sm_75 tier needs no opt-in), and
  `kGdpChunkWmmaSmem` (49280 B - past the 48 KB default, so the WMMA tier needs a per-device opt-in; QFN's G14
  lesson). The `NC_HD` macro (host+device under `__CUDACC__` / `__HIPCC__`, plain `inline` under g++) is on the
  two tile-size helpers the device kernels index the workspace by, so a g++-compiled test of a CUDA build and the
  CPU backend see nothing of the device code.

- **`gdp_chunk_body.inc`** - the chunked math in **one portable body** shared by the CPU backend, the FMA kernels
  and the tests. The derivation is `gdp_step`'s recurrence regrouped per chunk, documented in the header: a chunk
  of `n` tokens is `M = r*n` rank-1 updates with decay applied once per token (at the token boundary, via the
  inclusive cumsum `c` of the pre-exp decay); the `A[m][m'] = beta_m exp(c_t - c_t') (k_m . k_m')` (m' < m) and
  `P[t][m] = exp(c_t - c_t(m)) (q_t . k_m)` tiles; the explicit-`T = (I+A)^-1` forward-substitution form; the
  per-column scan that keeps one state column in registers. This is the DeltaProduct WY form - the chunked GDN
  regrouping llama.cpp uses as the numeric reference.

- **`gdp_chunk_cpu.cpp`** - the CPU backend: the same Fma body, stack scratch (no allocation), the `d <= 128` /
  `r <= 3` guards, `gdp_chunk_path() = Fma`. This is what the parity / gate / fixture tests run.

- **`gdp_chunk.cu`** - the CUDA/HIP device source, **one source for CUDA (nvcc) and HIP (hipcc)** over the
  header's one math, four tiers:
  - **Fma** - every arch / HIP without WMMA. The portable `gdp_chunk_body.inc` as `cumsum + kkt + a chunk-serial
    scan` keeping one state column per thread; the CPU backend's op order. Arch-independent FP32.
  - **Wmma** - CUDA sm_70+. The chunk's matmuls on FP16 WMMA `m16n16k16` with FP32 accumulate; the solve is still
    FMA. QFN's `gdn_chunk.cu` wmma variant: f16 operands, f32 accumulation / solve / state.
  - **Sm75** - CUDA sm_75+. FP16 hi/lo `mma m16n8k8`, `x = hi + lo` with `hi.hi + hi.lo + lo.hi` and the `lo.lo`
    term dropped; the explicit-T DeltaProduct form; a warp per (head, 16 value columns). QFN's
    `gdn_chunk_sm75.cuh`: the prep builds the Grams / `T = (I+A)^-1` / `P` and writes the scaled hi/lo tiles, the
    scan runs `X^T / QS^T / D^T / o^T / S^T` on the tensor cores with the state slice transposed in accumulator
    registers.
  - **HipWmma** - **NEW** (QFN's chunk WMMA is CUDA-only; QFN's HIP path is the FMA scan only). HIP gfx11 / gfx12
    wave32 WMMA, the amdgcn builtins `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_gfx12)` with the fragments
    scattered by hand, DS4's `ds4_gguf.cu` pattern, the same matmuls as the Wmma tier.

  The TC tiers stage the operands through FP16 (FP32-level parity with the step kernel, **not** bitwise - the
  plan's bars); the shared fold / solve / dlt16 / readout / staging helpers are templated on the half type
  (`__half` under CUDA, `_Float16` under HIP). **Geometry:** the TC tiers are made of the family's pinned shape
  (d = 128, v = 64, r = 3) and refuse anything else at the launch site; the Fma tier takes any `d <= 128`,
  `r <= 3` at runtime. **Host side:** the grow-only per-(thread, device) workspace (the cumsum every tier, the
  A / P tiles the Fma tier's, the hi/lo T / P tiles + gamma + scales the sm_75 tier's), the per-device WMMA opt-in
  gate (the tile is 49280 B, past the 48 KB default - a refused opt-in leaves the tier a no-op), and
  `gdp_chunk_prefill()`'s segment loop (`SEG = 32` chunks a segment, the tail chunk the remainder).

- **`CMakeLists.txt`** - the chunk sources on the family's CPU/CUDA/HIP switch with the PUBLIC backend macros
  (`NEMOCHONK_BACKEND_CPU/_CUDA/_HIP`) `gdp_chunk_tile_max()` reads, and the three test seats.

**Contracts** (documented in the header, pinned by the tests): `gdp_chunk_prefill` updates the state in place and
writes each token's core to `o` (== `gdp_step`'s `o` for the same token, to f32 rounding); the tier is a parameter
(no env knob - CFG-2); `gdp_chunk_path()` is the best tier for the current device; a tier / geometry the build does
not have, or `rows` / `T <= 0`, is a **no-op** (state untouched); the WMMA opt-in is per-device and a refused
opt-in leaves the tier a no-op. The two-token value-buffer / head-dim name collision that failed N0.3's
`gdp_step_kernel` (REVIEW-RESULT F1) is avoided here by naming the value buffer `vbuf` in every kernel and in
`gdp_chunk_prefill`.

## Tests run and their results (all CPU, one module at a time, logs under scratch/)

Three test modules, all green, run one at a time under `CUDA_VISIBLE_DEVICES=` with `TMPDIR=scratch`:

- **`nemochonk_gdp_chunk_gate_test`** - the dispatch rules + the tile sizes, **no device needed**. Pins
  `gdp_chunk_path_of_cuda` / `_of_hip` and the five tile sizes against the header's single definitions: the WMMA /
  HipWmma tile (49280 B), the sm_75 scan tile (41472 B), the FMA kkt tile (33024 B at d = 128), the FMA A + P tile
  (3072 f32 at r = 3), and the sm_75 T + P tiles (4224 halves). Result: **ok**.

- **`nemochonk_gdp_chunk_test`** - parity vs the step kernel, the f64 recurrence, the rows dimension, the chunk
  boundaries, the explicit-T form. **21 checks, 0 failed, worst rel 9.48e-07.**
  - Parity vs the step kernel over 8 cases (tiny T = 40 / 32 / 17 / 1 / 15 / 33-rows3, small T = 40-rows2 /
    T = 64): worst `o` 9.48e-07, worst state 4.81e-07.
  - Parity vs the f64 recurrence: worst 6.32e-07.
  - Rows: 3 rows grouped == per-row over 37 tokens, **bitwise**.
  - DeltaProduct identity: explicit-`T` == serial solve (f64 6.03e-16); `col_scan`'s state == the T-form rebuild
    (2.49e-07).
  - Edges: refused calls are no-ops; Fma tile max 16.

- **`nemochonk_gdp_chunk_fixture_test`** - the tiny goldens' GDP blocks 0 / 1 / 3 / 4 / 6 through the chunk
  prefill in **one** `gdp_chunk_prefill` call (T = 40 tokens = 16 + 16 + 8 chunks), driven by the golden's
  recorded inputs, every token's core against `ref.gdp_core` and the final state against `ref.gdp_state` and
  llama.cpp 3ea58b12's own `new_state`. **74 checks, 0 failed, worst rel 7.58e-07.**
  - f32: chunked core 3.8e-07, state 3.8e-07, vs-llama 7.6e-07.
  - mx: chunked core 4.9e-07, state 4.2e-07, vs-llama 4.2e-07.
  - The bars are the layouts': the step test's core bar (1e-5) and `new_state`'s layout bar (1e-5 f32 / 1e-2 mx).
    The chunk form regrouped the recurrence, so this is the golden-level proof that the regrouping kept the math.

- **`ctest --test-dir scratch/build -L nemochonk`** - **7 / 7 passed** (the fixtures, `nemochonk_ref_test`,
  `nemochonk_gdp_test`, `nemochonk_gdp_fixture_test`, and the three chunk tests).

- **Compile (the plan's rule):**
  - The bare invocation N0.3's reviewer ran: `nvcc 13.1 (V13.1.115) -std=c++20 -arch=sm_75 -Xcompiler -Wall
    -Xcompiler -Wextra -D NEMOCHONK_BACKEND_CUDA=1` on `gdp_chunk.cu` - **rc 0, zero output**
    (`scratch/nvcc-sm75.log`). The Fma kernels are arch-independent FP32 and compile in the same pass.
  - The **real CMake CUDA integration** (stronger than the bare invocation): `cmake -DMAYA_ENABLE_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES=75` + `cmake --build --target nemochonk_kernels` - **rc 0, zero warnings**
    (`scratch/cmake-cuda-build.log`). Both `gdp.cu` and `gdp_chunk.cu` compile at sm_75 and link
    `libnemochonk_kernels.a`; `nm` confirms all six CUDA device kernels are present (`gdp_chunk_cumsum_kernel`,
    `gdp_chunk_kkt_kernel`, `gdp_chunk_wmma_kernel`, `gdp_chunk_sm75_prep_kernel`, `gdp_chunk_fma_scan_kernel`,
    `gdp_chunk_sm75_scan_kernel`). The repo's own policy refuses `CMAKE_CUDA_ARCHITECTURES=native` with no GPU
    (CMakeLists.txt:160), so the arch is named explicitly.
  - **nvcc 13.1 dropped sm_61 (Pascal)** - `--list-gpu-arch` starts at `compute_75` - so the P40 target arch
    cannot be compiled on this toolkit; the Fma tier's code carries no arch-specific feature.
  - **The HIP half is guarded (`MAYA_USE_HIP && MAYA_HAS_WMMA`) and NOT compiled here** - `hipcc` / `clang++` are
    absent (PATH, no `/opt/rocm`); the plan's "where you can" clause routes the `hipcc -fsyntax-only gfx1201`
    syntax check and a real HIP build to the manager (N0.3's precedent).

**Not run (disclosed):** the full-tree ctest (only the `nemochonk` label was run - N0.4 touches only the family
target); the device kernels are **compile-verified only** - no GPU, no card time in this job (the plan's N0). The
CPU backend (the same Fma body) is what the parity / gate / fixture tests run; the device tiers' parity vs the step
kernel and the device-memory harness are owed to the card job (the report's card checks below).

## What the card checks later must prove (owed to the manager - no GPU on this box)

1. **Compile, the HIP half.** The nvcc sm_75 half is done in-repo (above). What is owed: `hipcc -fsyntax-only`
   at gfx1201 and a **real HIP build** of `nemochonk_kernels` (the `LANGUAGE HIP` property, `maya_hip_runtime`).
   Toolkits only, no card time. The HIP half of `gdp_chunk.cu` is guarded and uncompiled here; the amdgcn fragment
   semantics (`gdp_mma16<A_ROW,B_ROW>` column loads for the U / o / state GEMMs) are reasoned from DS4's row-load
   `C = A B^T` contract but unverified.

2. **Device-vs-CPU parity, per tier.** Run the parity / fixture tests against a **GPU build** of
   `nemochonk_kernels`, for each tier - the device Fma, Wmma, Sm75, and on mortar's gfx1201 card the HipWmma.
   Prerequisite: a **device-memory harness** - the tests pass host `std::vector` pointers, and the `gdp.cu` /
   `gdp_chunk.cu` backends require device pointers (the header's pointer-space convention). The TC tiers stage
   through FP16, so expect the plan's FP32-level parity bars (core / state ~1e-5, `new_state`'s layout bar), **not**
   bitwise; the bitwise checks (rows, the DeltaProduct identity) are CPU-backend checks and become tolerance checks
   on card.

3. **Tile correctness on real hardware.** The ldmatrix / mma / amdgcn-WMMA fragment choreography, the swizzle, the
   p2 scale bookkeeping, and the hi/lo split are the parts that **compile but cannot run here**. Parity vs the step
   kernel is the arbiter. A wrong fragment mapping lands O(1) off against the step kernel (the parity test catches
   it), not subtly.

4. **The workspace and the opt-in gate on real hardware.** The per-device `cudaFuncSetAttribute` opt-in (the
   49280 B tile), the workspace ensure / segment loop, and `gdp_chunk_path()`'s per-device dispatch on a
   multi-card layer split.

5. **The real-weight seams** (with N0.2's slice goldens, outside git per NC BAR): GDP state + core vs llama.cpp
   3ea58b12's `new_state` on nano-b0-6 slices. The FP32-exact parts should land near the tiny level's ~1e-6; the
   TC tiers' FP16 staging will be looser (the plan's bars) but inside 1.5e-2.

6. **N0.11 (gfx1201 tuning)** - tile shapes, LDS, occupancy (the launch shape here is deliberately plain, one
   (row, head) per CTA) - is separate work, off-card first, then one short card batch on mortar; target PolyStrata
   #872's rows.

## Open questions

1. **`r = 3` is hardcoded** in the fixture test (the plan pins `num_householder = 3`) - the same class as N0.1's
   review N2: N0.2 should read it from `params.json`. The TC tiers also pin d = 128 / v = 64 / r = 3 as
   compile-time constants (the family shape).

2. **The TC tiers refuse non-family geometry** (`d != 128 || v != 64 || r != 3` -> no-op); the Fma tier accepts
   `d <= 128`, `r <= 3`. If real Nano has a different shape the TC tiers will not fire - but the plan pins Nano's
   shape (128 / 24 / 64 / 3). N0.2 should confirm.

3. **The device kernels are compile-verified only.** The fragment choreography (ldmatrix / mma / amdgcn wmma), the
   swizzle, the p2 scale, the hi/lo split have never been executed. The card parity run is the first real test.

4. **Workspace size at large `rows`.** The host allocates a grow-only per-(thread, device) workspace sized for one
   full segment - `seg_chunks * rh_total` slots, `seg_chunks <= SEG = 32`, reused across segments
   (gdp_chunk.cu:1411-1414). Each Fma-tier slot is `ap_elems(3) = 3072` f32 (12 KB); at rows = 64, h = 24
   (`rh_total = 1536`) a full segment is 49152 slots -> the A / P tiles alone are ~604 MB. Correctness-first;
   N0.11 can shrink it (the tiles are per (chunk, row, head), and the Fma tier's A / P is the largest). Flagged so
   it is not a surprise on card.

5. **The MANAGER NOTE (GGUF shapes)** is N/A for N0.4 (kernel library, no quantization, no real weights); it is
   relevant to N0.2's real-weight path.

## Rules checked

- **D-043:** no reads / clones / copies / ports of Maya's `src/nemochonk`, `tests/nemochonk`, `tools/nemochonk`
  (theirs), `src/qwen4moe`. Build-from is QFN (`gdn_chunk.cu`, `gdn_chunk_sm75.cuh`) and DS4 (`ds4_gguf.cu`) - our
  own code - plus llama.cpp 3ea58b12 (MIT) chunked GDN numerics as the reference and the repo's own ref.py
  transcription. `tools/nemochonk` is the repo's own from N0.1.
- **CFG-2:** no `SAGUARO_*` env knobs (the tier is a parameter; grep clean on the new files).
- **No Saguaro-made quants, no re-quantizing:** N/A (FP32 / FP16 state math, no quantization code).
- **N0 = library + CPU parity tests + fake backend; no runtime dependency, no GPU, no card time.** The device
  kernels are compile-verified (nvcc sm_75, both bare and via the real CMake CUDA build); the CPU backend (the same
  Fma body) is what the parity / gate / fixture tests run - consistent with N0.3's precedent (no fake-backend test
  for the chunk prefill; the gate test pins the dispatch rules as pure functions).
- **One CMake target** (`nemochonk_kernels`); **tests via ctest**; **minimal comments** (contracts documented at
  the point of use).
- **Commit hygiene:** named-path `git add` only (never `-A`), plain messages, no `Co-Authored-By` /
  `Claude-Session` / `Assisted-by` lines, no push.
- **Worktree rules:** relative paths only (sole exception `/opt/llm/saguaro/.venv/bin/python`, not used here);
  temp / output only in `scratch/`; no `cd`, no `git stash`, no `pkill -f` / `pgrep -f`; no sub-agents; no
  questions asked; nothing read or written outside the worktree (the `/opt/llm/models` goldens were **not** read -
  the tests use the committed tiny fixtures).
- The **two-token value-buffer / head-dim name collision** (N0.3's F1) is avoided: the value buffer is named
  `vbuf` in every kernel and in `gdp_chunk_prefill`.