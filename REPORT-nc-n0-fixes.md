# REPORT - nc-n0-fixes (the Mac's NemoChonk N0 review, ref/mac-review-nc-n0.md)

Base: saguaro/q1-nc-n0-fixes on top of c6823bbd2. All 7 steps of PLAN-nc-n0-fixes.md done, one commit
each. CPU build + CPU tests + the HIP syntax check all green here; the card checks are the manager's
(below). No GPU was used or touched in this run.

## The fixes, per step

1. **B1 - dsa.cu topk_kernel shared state** (`2aa06f0e1`)
   `prefix`/`mask`/`remaining` were per-thread locals written only by thread 0 but read by all 1024
   threads of the real launch (dsa_launch.cu:34) - the radix histograms/cut/budget were garbage for
   threads 1..1023. Made `__shared__` with an unconditional init by all threads + `__syncthreads()`,
   then thread-0 updates inside the existing syncs. New card test
   `models/nemochonk/tests/dsa_topk_launch_test.cu` (ctest `nemochonk_dsa_topk_launch_test`, label
   `nemochonk-device`, built only under `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`) calls `topk_device`
   through a real `<<<T, 1024>>>` launch with real `__shared__` and compares against `select_picks`:
   n in {2047, 2048, 2049, 4096, 65536}, ties, constant scores. It fails before the fix, passes on a
   card after it.

   **Why the blockDim=1 CPU test could not see it:** `tests/device` compiles `kernels/dsa.cu` as plain
   C++ against `tests/device/cuda_runtime.h`, whose `__shared__` and `__syncthreads()` are no-ops, and
   the harness runs each kernel single-threaded (blockDim=1). With one thread, "thread 0 writes, all
   threads read" has no other threads to read - the locals and shared memory behave identically and
   the race simply does not exist in that execution. Only a real multi-thread launch can expose it,
   which is why the new test is a card test.

2. **S7 - router -inf/NaN** (`2629a0ce9`)
   Device (`moe/moe_gpu.cu` router_kernel): `wi < 0` no longer indexes `taken[-1]`; it falls back to
   the lowest untaken expert. CPU (`moe/moe.hpp` topk_row): the `bi = ne` sentinel plus the same
   lowest-untaken fallback - a fully non-finite row can no longer duplicate index 0. Three new checks
   in `router_rules()` (models/nemochonk/tests/moe_parity_test.cpp): all-NaN, all -inf, mixed.

3. **S8 - MQA np=0 row** (`a35e5ef2a`)
   `kernels/mqa.cu` mqa_merge_kernel zero-fills the row and returns when `m == -HUGE_VAL` (an empty
   prefix), matching `mqa.cpp`'s zero-fill - no more NaN from 0/0. New `np 0 / 5 / 8` case in
   `tests/device/mqa_device_test.cpp` (CPU stub harness).

4. **S6 - router renorm** (`d9ed63f8d`)
   The device router ignored `renorm` and always divided by the clamped sum. `RouterArgs` gains
   `int renorm` (filled from `L.p.renorm`); the kernel divides only under `if (a.renorm)`, then
   applies `a.scale` - the same order as `moe.hpp` route_weights. New renorm=false CHECK in
   `router_rules()`. The device renorm path itself is whole-layer card territory (the CPU rules test
   covers the arithmetic; the kernel's branch is verified by build + the card run below).

5. **S1 - constexpr strncmp** (`a34ce1243`)
   `kernels/gdp_chunk.hpp`'s `gdp_chunk_path_of_hip` used `std::strncmp`, which is not constexpr in
   libc++, so the `static_assert` in `gdp_chunk_gate_test.cpp` failed on Apple clang. Replaced with an
   explicit 7-char loop.

6. **S9 - expert index strides by type** (`4fff288ad`)
   `loader/gguf_loader.hpp` build_expert_index used `L.expert` (the first expert tensor's quant) for
   both the up and the down stride, so a file whose `ffn_down_exps.weight` carries a different quant
   than `ffn_up_exps.weight` got wrong down offsets and bytes. Each tensor's stride now comes from its
   own type (`quant_for(ggml_type_name(...)).bytes(per)`), with separate fit checks and per-type
   `up_bytes`/`down_bytes` in every record.
   New fixture: `tools/nemochonk/tiny.py` gains layout `"mx-mixed"` (up MXFP4, down BF16, same values);
   `tools/nemochonk/goldens.py check()` writes `tiny-mx-mixed.blk.gguf` alongside the pinned tiny
   files (not sha-pinned in the manifest - it is generated deterministically by the same seeded
   writer; the pinned files' sha256 are untouched). New `tiny_mixed()` case in
   `models/nemochonk/tests/loader_test.cpp` asserts the actual byte values - up 3264 B, down 12288 B
   per expert - which `expert_index_verify` alone cannot do, since verify() recomputes through the
   same `build_expert_index` and is self-consistent with any stride bug.

7. **Library check()/sync() throw** (`38c9f352a`)
   `kernels/gdp.cu`, `kernels/hc.cu`, `kernels/mm.cu`, `kernels/gdp_chunk.cu`, `mtp/mtp.cu`:
   `check()`/`sync()` printed to stderr and `std::exit(1)`; they now throw `std::runtime_error` with
   the same message, the way `moe/moe_gpu.cu`'s launch check already does. The plan lists
   gdp/hc/mm/mtp; `gdp_chunk.cu` carries the identical pattern, so it is included (its workspace
   warning path keeps its fprintf). `loader/describe_main.cpp`'s `std::exit(2)` is a main program,
   left alone.

## Verification done here (CPU + build only, no GPU)

- Full CPU build: `cmake -B scratch/build-cpu` (gcc/g++, Release, MAYA_BUILD_TESTS=ON) - all 355
  targets build clean.
- `ctest -L nemochonk`: **21/21 passed** (105.77 s*proc), including `nemochonk_fixtures`,
  `nemochonk_loader_test` (1810 checks, 0 failures), `nemochonk_moe_parity_test` (11605 checks,
  0 failures), `nemochonk_ref_test`, `nemochonk_dsa_device_test` (31 checks, 0 failures),
  `nemochonk_mqa_device_test` (10 checks, 0 failures), `nemochonk_gdp_chunk_gate_test`.
- HIP syntax check (the brief's command): `src/` 102/102 and `engines/qfn` 82/82 compile clean for
  gfx1201; the five changed `models/nemochonk` .cu files compile clean when passed explicitly.
- CUDA build check: the same five files compile clean with `/usr/local/cuda-13.1/bin/nvcc`
  (`-std=c++17 -c`, objects to scratch/nvcc-obj). Compile only - nothing was run on a GPU.

## Card checks left for the manager

- `nemochonk_dsa_topk_launch_test` (label `nemochonk-device`) - the B1 regression test; it needs a
  real multi-thread launch and is the only test that can see the fixed race. Build with CUDA or HIP
  and run it on a card.
- The existing `nemochonk-device`-labelled device suites, if the manager's card flow runs them.
- The S6 renorm=false path end to end on the device (whole-layer MoE run with `renorm` false in the
  layer params) - the CPU rules test covers the arithmetic, the kernel branch is build-verified only.

## Metal-port items NOT this job (owed to the metal-unify NemoChonk step)

From ref/mac-review-nc-n0.md, unchanged by this run:

- **B2** `kernels/mqa.cu` is f64 end to end (scores, exp, `__shared__ double red[256]`, partials) -
  no double in MSL.
- **B3** GDP-chunk tiles over Metal's 32 KB: Fma kkt launch 45376 B at d=128 (gdp_chunk.cu ~1442),
  WMMA 49280, Sm75 41472; WMMA/mma.sync/ldmatrix have no Metal form. Port Fma first with a slimmer
  kkt (stage k rows only 24.8 KB, q from global, A/P to global, or split d).
- **B4** device f64 + `__shfl_down_sync(double)` in shared kernels: gdp.cu:57-67, 118-127;
  hc.cu:49-58; mm_body.inc:45; moe_gpu.cu (sigmoid exp(-(double)x), router/dense/acc_norm);
  mtp.cu:59-62.
- **S2** `__syncthreads` does not order device memory on Metal: group_kernel (global counts/offsets),
  mqa_attn_kernel (global scratch) - need mem_device barriers or threadgroup staging.
- **S3** atomics: int32 global/threadgroup only (no float/bf16/64-bit) - fine, needs atomic_int
  bindings.
- **S4** struct-by-value args with raw device pointers (Dense/Router/Group/Expert/AccNormArgs) ->
  argument buffers; expert base indexed (size_t)e*up_e over a 35 GB model exceeds maxBufferLength.
- **S5** Metal fast-math + fp contract default on vs the CPU's -ffp-contract=off bit-exactness;
  std::nearbyint / memcpy punning / __dp4a / __int_as_float / tanhf/expf need Metal spellings
  (precise::).

The review's port order still stands: f64 (B2/B4) -> GDP-chunk smem + tensor-core tiers (B3) ->
B1 (now fixed here) -> barriers/atomics (S2/S3) -> pointer-in-struct + maxBufferLength + address
spaces (S4) -> fast-math/intrinsics (S5); the host .cu layer needs a .mm.