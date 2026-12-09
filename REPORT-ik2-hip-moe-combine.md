# ik2-hip-moe-combine - REPORT

`ik2_kernels_test`'s `moe_rows_combine NVFP4` check fails on mortar's gfx1201 HIP build (v1.3.4 and the rc
dc618c77c alike), while its neighbours (`experts_rdna_gu` / `experts_rdna_down` NVFP4) pass - and the test
was not in ctest's list on HIP at all ("No tests were found"), so the failure could hide. This report: why
the check failed (it was the check, not the kernel - proven below), what changed, the tests run and their
results, the live Inkling path's answer to the plan's question, and the GPU runs left to the manager.

No GPU of any kind was touched here: no CUDA/HIP test binary run, no engine, no `nvidia-smi` / `rocm-smi`.
Everything below is CPU-only: a simulation of the check's arithmetic, compile checks, a CMake configure and
`ctest -N` (lists tests, runs none). Relative paths only; scratch files and command output under `scratch/`.

## What changed

Two commits, named paths only, no attribution lines:

1. `7457e759e` - `tests/ik2_kernels_test.cu` (+11/-1): the `moe_rows_combine` check's tolerance now scales
   with the summed terms' magnitude - `worst_o`, the outputs' largest sum of `|wtr[row] * y[row]|`, replaces
   the fixed `1e-5` atol (`tests/ik2_kernels_test.cu:2769-2780`), exactly the pattern the `experts_rdna_down`
   check two lines above already uses for its 128-term sums (`1e-6 * worst_mag`, `tests/ik2_kernels_test.cu:2757`).
   The kernel is untouched.
2. `b101501b0` - `CMakeLists.txt` (+5): `ik2_kernels_test` joins ctest's list in the CUDA / HIP section
   (`CMakeLists.txt:1548-1552`: `add_test` + `TIMEOUT 1800`, the card check's own allowance for the whole run,
   `tools/ik2/t4_check.py:122-123`), as the Intel/SYCL build's already had it (`CMakeLists.txt:178`). The
   registration sits in the section both backends share (its guard takes `_ik2_hip`), so mortar's HIP build
   lists it the same way the CUDA configure verified here does.

`PLAN-ik2-hip-moe-combine.md` is left uncommitted (the house way); this report is force-added past the shared
`info/exclude` that names it. `scratch/` (gitignored) carries the simulation (`scratch/sim_combine.cpp`,
its output `scratch/sim_combine_out.txt`), the two compile-check objects and the CUDA configure/build tree
(`scratch/build-cuda`, 23 MB).

## Why the check failed - and the proof it was the check, not the kernel

### What the two sides compute

The check (`tests/ik2_kernels_test.cu:2758-2780`) feeds `moe_rows_combine` the real `experts_rdna_down`
output `dy` - 44 rows over three experts (37 / 1 / 6 rows, a tile split at 32), C = 256, F = 128 - with a
fixed `inv` (T = 4 tokens, K = 3 picks each, rows in arbitrary order) and `wtr = fvec(rows, 1.0)` (uniform
[-1, 1]), then holds the kernel's output to a **double** reference at `1e-5 + 1e-5 |want|` (the old call).

The kernel (`src/ik2/ik2_rdna.inc:165-185`) insertion-sorts each token's K rows ascending - row order **is**
expert order, the rows being grouped by expert (`ik2_main.cu:3313-3332`; the router's picks are already
ascending by expert, `src/ik2/ik2_kernels.cuh:168-171`, so the sort is a no-op on engine data and exercises
the test's unsorted `inv`) - then sums `out[t][c] = fmaf(wtr[r[k]], y[r[k]][c], a)` over them in FP32, one
block per token, each thread its own float4 column. That is the order and precision the CUDA path accumulates
in: `run_exp` walks the experts in index order and `scatter_add_rows_kernel` adds each expert's rows into
`X.tmp` with `b += w * a` in FP32 (`ik2_main.cu:2624-2636`, called at `:3443/:3471`), the contract the RDNA
kernel's header comment states (`src/ik2/ik2_rdna.inc:11-12`).

### The plan's three hypotheses, ruled out

- **wave32/64 reduction**: the kernel has no cross-lane anything - no `__shfl`, no shared memory, no atomics,
  no `__syncthreads`; every thread sorts (privately) and sums its own float4 columns. `blockDim.x = 256`
  behaves identically at wave32 or wave64. Wave width cannot change a single bit of the result.
- **NVFP4 scale decode**: the kernel's decode is bit-exact against the host's. `ue4m3_h2`
  (`src/ik2/ik2_kernels.cu:3799-3805`) builds the FP16 bits `2^(e-8) (1 + m/8)` (subnormal `m * 2^-10`,
  `0x7F` -> 0) - the same value as the host's `ue4m3` (`src/ik2/ik2_kernels.cu:2891-2898`, and the same
  arithmetic the passing decode checks hold); `nv_pair_h2` (`:3806-3810`) tables the codes' FP16 bits
  (`{0,1,2,3,4,6,8,12}` x sign - the high bytes `00 3C 40 42 44 46 48 4A`, exactly `decode_value`'s `kv`
  table, `:2976-2982`) and multiplies: a code (2 significant bits) times a scale (4) is at most 6 significant
  bits, `<= 12 * 240 = 2880`, exact in FP16 - so the kernel's FP16 weight **is** the host decode's value. The
  sub-block / nibble indexing matches too (scale byte `sb` at `w[0]`'s byte `sb`; values 0-7 the low nibbles
  of the sub-block's 8 bytes, 8-15 the high - `src/ik2/ik2_rdna.inc:35-45` vs `decode_value`'s
  `b[4 + sb * 8 + (j & 7)]`). And the decode is validated anyway twice over: the `experts_rdna_down` check
  passes on the same blocks, and the combine comparison reads the kernel's own `dy` on **both** sides
  (`want_o` is built from `yv = host(dy)`, `:2764-2768`), so any error in `dy` cancels - only `dy`'s
  magnitude can matter, which is exactly what the fix now accounts for.
- **atomics order**: there are no atomics.

### The real cause: FP32 rounding of large cancelling rows against a fixed 1e-5

`rand_blocks` (`tests/ik2_kernels_test.cu:643-663`) fills NVFP4 blocks with **uniform** bytes - no scale
fixup, unlike Q8_0's (its scale exponent forced to 8..15, so the scale stays under 2 and its weights under
256 - int8 to 128). A
random ue4m3 scale reaches 240 (`e = 15, m = 7`), the codes reach 12, so NVFP4 weights reach 2880 - and the
down rows (128 products of weight x hidden, the hidden up to the 4 x 25 softcap product) reach ~1e6 (the
simulation's max |y|: 1.3e6-2.1e6 NVFP4 vs 2.0e5-2.9e5 Q8_0, ~7x; the y distribution is heavy-tailed because
each down row's eight random scales decide its own magnitude). The combine then sums three such rows per output.
Where a token's three picks cancel - `|want|` near zero against ~1e5-1e6-sized terms - the kernel's few FP32
roundings of a ~1e5-1e6 partial sum (~0.01-0.1 absolute, `ulp(1e6) = 0.0625` in FP32) blow through
`1e-5 + 1e-5 |want|`, and 1-2 of the 1024 outputs fail. That is the whole failure: the kernel's error is
bounded by its own FP32 contract - K = 3 fma roundings, each within half an ulp of the terms' sum, so
`<= 3 * 0.5 * 2^-23 * sum|terms| ~ 1.8e-7 * sum|terms|` - and the check's fixed atol did not scale with it.

The proof is a CPU simulation of the check's exact arithmetic (`scratch/sim_combine.cpp`: the test's own
`rand_blocks` / decode / `act` references, the down kernel's FP32 sum as a sequential FP32 sum of the same
exact products, the combine kernel's sorted-order fma sum as `std::fma` - IEEE fma is the same correctly
rounded operation on CPU and GPU; the `dy`-cancellation argument above makes the proxy's fidelity irrelevant
to the comparison), over 20 seeds x {NVFP4, Q8_0}, 1024 outputs each (`scratch/sim_combine_out.txt`):

| | old tolerance `1e-5 / 1e-5` | new tolerance `1e-5 / 1e-6 * worst_o` |
|---|---|---|
| outputs over the kernel's own FP32 error bound | **0 of 40960** (worst 0.79 of the bound) | - |
| seeds with any failing output | NVFP4 10 of 20, Q8_0 14 of 20 (1-2 of 1024 each) | **0 of 40 runs** |
| worst use of the tolerance | - | 2.1% of it (>= 47x margin; >= 5.6x against the worst-case bound) |
| a real bug - the kernel dropping one of the K picks | - | caught on 40951 of 40960 elements (the 9: the dropped term was a ~0 row) |

The first column is the mechanism: it bites at comparable rates for both types - the failing condition is
scale-invariant to first order, NVFP4 on 10 of 20 seeds and Q8_0 on 14, 1-2 of 1024 outputs per failing seed
- and on mortar's state NVFP4's draw fell on the failing side and Q8_0's did not (see Open questions 1). The
second column is the fix: the correct kernel passes everywhere with wide margin, and a wrong kernel still
fails loudly (a dropped pick or swapped row errs by ~a term's magnitude, ~1e5-1e6, against an atol of ~1-3).

Three structural facts make "a few roundings, nothing more" airtight for mortar's run, beyond the
simulation: the kernel has no value-dependent logic (the same code ran Q8_0's pass), its inputs `dy` are the
ones the passing down check validated, and its reference reads the same `dy` - so `|got - want|` is bounded
by FP32 rounding alone, ~0.1 absolute at NVFP4's magnitudes, whatever the data. A large failing count was
not reachable; the plan quotes the check's name, not its count, and the simulation brackets a failing seed at
1-2 of 1024 (Open questions 2).

## The live Inkling path on AMD - does it use the kernel, are answers affected

**Uses it - yes.** The prompt (prefill) MoE of a layer on AMD's matrix cores ends in
`k::moe_rows_combine(R.y32, X.inv, X.wtr, T, c.K, C, X.tmp, g_s)` at two sites, both under `MAYA_USE_HIP`
and `k::experts_rdna_available(...)`: the offload staging-ring path (`src/ik2/ik2_main.cu:3580`) and the
resident path (`:3637`). The gate (`src/ik2/ik2_rdna.inc:429-436`): the current GPU has the RDNA matrix
cores (`rdna_wmma_gpu()`), `SAGUARO_IK2_RDNA_MOE` not 0, all three expert tensors NVFP4 or Q8_0, C and F
divisible by the tile widths. Inkling 2's NVFP4 expert layers (0-39 of the UD-Q4_K_XL file) take it; the
MXFP8 layers (40-47) do not (the format gate), and the token (decode) path never does - it sums with
`moe_combine_conv` / `moe_combine_f32` (`ik2_main.cu:5436/:5465/:5581`, `:8109` and the others), different
kernels this plan does not touch. `X.tmp` then feeds the layer's `conv4_res` into the residual stream
(`ik2_main.cu:3779-3780`), so the kernel's output is the prompt pass's expert sum at every NVFP4 layer.

**Answers affected - no.** The kernel was never wrong: it sums the rows the engine's routing put there, in
expert order, in FP32 fma - the CUDA build's per-expert scatter-add (`scatter_add_rows_kernel`,
`ik2_main.cu:2624-2636`, `b += w * a`) contracts to the same fma under nvcc's default `--fmad`, and the HIP
build's non-RDNA fallback leaves it uncontracted under `-ffp-contract=on` (`CMakeLists.txt:1534-1536`) - a
<= 1-ulp-per-term detail within the one FP32 class; the router's picks are already ascending by expert, so on
engine data the sort is a no-op and the sum is the engine's intended one to within FP32 rounding - the
rounding every FP32 combine on every backend carries. The
fix is in the test only: **the engine binary is byte-identical before and after this plan**, so a greedy A/B
before/after on mortar's Inkling config answers identically by construction. The A/B is still worth running
as the regression witness the plan asks for (it is the manager's - GPU), and it doubles as the check that the
rebuilt HIP tree behaves; listed below.

## Tests run (CPU only) and their results

One at a time; the plan names `ik2_kernels_test` as the module, which is a GPU test - not run here, listed
for the manager. Nothing else was run (no other test modules - the plan names none).

1. **The simulation** - `g++ -O2 -o scratch/sim_combine scratch/sim_combine.cpp && ./scratch/sim_combine`
   (output kept at `scratch/sim_combine_out.txt`): the table above. 20 seeds, both types: 0 of 40960 outputs
   over the kernel's FP32 bound; old tolerance fails 10/20 (NVFP4) and 14/20 (Q8_0) seeds at 1-2 of 1024;
   new tolerance 0 of 40 runs, worst use 2.1%; dropped-pick bug caught 40951/40960. (`_Float16`'s
   round-to-nearest-even verified against hand-computed FP16 bits first, `scratch/f16test.cpp`.)
2. **Compile check, HIP-defined path** (the edited check is under `#ifdef MAYA_USE_HIP`):
   `nvcc -std=c++20 -O1 -Iinclude -Isrc/ik2 -Isrc/strata_fmt -Ithird_party/ggml -DMAYA_USE_HIP -arch=sm_75
   -c tests/ik2_kernels_test.cu -o scratch/ik2_kernels_test_hipdef.o` - exit 0, no diagnostics;
   `nm` confirms `test_experts_rdna()` and its `moe_rows_combine` reference are in the object. (No `hipcc`
   on this box; the edit is plain C++ - `std::fabs` / `std::max` / loops - so the HIP build's clang compiles
   the same text; the manager's HIP build is the real witness.)
3. **Compile check, CUDA path** (the edit compiled out): same without `-DMAYA_USE_HIP` - exit 0; `nm`
   confirms `test_experts_rdna` absent, as intended.
4. **CMake configure** - `CUDACXX=/usr/local/cuda/bin/nvcc cmake -S . -B scratch/build-cuda -G Ninja
   -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75
   -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF -DMAYA_PREFILL_MMQ=OFF -DCMAKE_CUDA_COMPILER=...` -
   "Saguaro: saguaro-ik2 for 75", configure done (MAYA_NATIVE_EXPERTS=OFF skips the pinned llama.cpp
   FetchContent, which needs the network; the ik2 section is unaffected by it).
5. **ctest lists the test** - `ctest --test-dir scratch/build-cuda -N -R ik2` -> `Test #101:
   ik2_kernels_test` (before the change: "No tests were found", mortar's symptom). Lists only - nothing run.
6. **The target builds and links** - `cmake --build scratch/build-cuda --target ik2_kernels_test -j 8` -
   exit 0, the pre-existing `#177-D` unused-function warnings only (none in the edited range). Built, never
   run (no GPU here; a CUDA run would need a card).

## GPU tests left to the manager

1. **mortar (gfx1201), the plan's run**: HIP build with `-DMAYA_BUILD_TESTS=ON` (the section's configure as
   `docs/AMD_RDNA4.md` gives it), build `ik2_kernels_test`, run it. Expect `all passed` - in particular
   `moe_rows_combine NVFP4` and `moe_rows_combine Q8_0` ok (the fix; the neighbours were already green), and
   `ctest -N -R ik2` listing the test / `ctest -R ik2_kernels_test` running it (the registration; the
   "No tests were found" gone). The HIP configure and run need ROCm, which is not on this box.
2. **Greedy A/B, mortar's Inkling config** (the plan's: port 8091+, `CLAIM` in `/tmp/gpu-status`, never
   touch the standard install): the engine binary is unchanged by this plan (the fix is test-only), so the
   before/after greedy answers must be identical - run it as the regression witness and the rebuilt-tree
   check; a difference would mean the tree, not this plan, moved.
3. **Optional, a CUDA card**: `ik2_kernels_test` full run on an NVIDIA card - the registration now covers
   CUDA builds too, and the test file changed only inside its HIP-only block, so CUDA behaviour is unchanged
   by construction; the run is a general regression check of the now-registered test.

## Open questions

1. **Did mortar's Q8_0 combine check also fail?** The plan quotes only `moe_rows_combine NVFP4`. The
   simulation says Q8_0 carries the same mechanism (its scales forced under 2 make its rows ~7x smaller, but
   the failure condition `err > 1e-5 + 1e-5 |want|` is scale-invariant to first order - Q8_0 failed on 14 of
   20 simulated seeds under the old tolerance), so on mortar's state it most likely passed by luck of that
   state's data. The fix covers both types either way; the manager's mortar run (item 1) settles it - if the
   old binary's Q8_0 line was also red, that is consistent, not a new problem.
2. **The exact failing count on mortar** is unknown (the plan quotes the check's name, not the `N of 1024`);
   the simulation brackets a failing seed at 1-2 of 1024, and the structural bound (FP32 rounding only, ~0.1
   absolute) holds whatever it was.
3. **A latent kernel limit, noted not fixed** (out of this plan's scope, pre-existing): `moe_rows_combine_kernel`
   sorts and sums at most `min(K, 16)` picks (`src/ik2/ik2_rdna.inc:169-170`, `int r[16]`) - a model with
   K > 16 experts a token would silently drop picks 17..K. Inkling 2 takes K = 8 a token
   (`docs/INKLING2.md:25`, `c.K` from `expert_used_count`, `ik2_main.cu:11931`), and the CUDA combines take
   any K, so this is a divergence only a hypothetical K > 16 model would reach. Raising the cap (or falling
   back to the scatter-add path past 16) is a kernel change this plan's proof does not ask for; left as found.
4. **The ctest TIMEOUT 1800** mirrors `t4_check.py`'s allowance for the whole run; if a card ever needs more,
   the property is the one line to move.

## Notes

- Commits: `7457e759e` (the test fix, `tests/ik2_kernels_test.cu`), `b101501b0` (the registration,
  `CMakeLists.txt`) - named paths only, no `Co-Authored-By` / session / assisted-by lines. This report is
  force-added past the shared `info/exclude` that names it (the house way); `PLAN-ik2-hip-moe-combine.md`
  stays uncommitted.
- `serve/qfn_engine.py` was not touched and no regeneration is owed (the plan's rule; nothing under
  `engines/qfn/` or `serve/` changed).
- No paths outside the worktree were read, listed or written (the one exception checked: `git check-ignore`
  reported the shared exclude's own path - not followed); no GPU, no engine, no card tooling; the worktree
  was clean at the start and is clean but for the two committed changes and this report.