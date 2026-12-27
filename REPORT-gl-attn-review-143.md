# REPORT-gl-attn-review-143: review of the split-K global read (GLM_READ_SPLIT)

Base: `saguaro/q1-gl-global-attn-143` (`70c03ef3be`). Review only, CPU only; no GPU run (no CUDA/HIP
test binaries, no engine, no `nvidia-smi`). Diff read: `git diff saguaro/q1-gl-deep-read-143...HEAD`
(14 files, +938/-6). Steps 1-3 found no fault and made no change; step 4 found one coverage fault,
fixed below.

## Faults

### 1. The card check never exercised a partial last tile, and checked only the last row

`models/glimmer/tests/glm_read_split_bench.cpp:132,140` (before this review).

Input that shows it: every key count in the loop was a multiple of 32 (`4096, 32768, 131072, 380000`),
so `seen` was always 32 in the last tile, and `exact()` was only compared for row `m - 1` (the one row
that sees every tile fully). A fault in the `seen < 16` masking (`glm_read_split.cuh:85-91`) or in a
row's `glm_split_visible` (`glm_read_split.hpp:28-31`) that only bites on a partial last tile or on an
earlier row would pass the bench at 380K keys. The host test covers those edges (`pos0` 517, 290, …),
so this was a bench-only gap, not a kernel fault.

Fix (committed `d8d1a804e7`): largest case is now `379999` keys (11875 tiles, last tile 31 keys) and
both row `0` and row `m - 1` are compared against the exact softmax for every case. No kernel change.

## Steps 1-3: audited, no fault

1. **Kernel edges** (`glm_read_split.cuh`, `glm_read_split.hpp`). Empty ranges: `glm_split_begin`
   gives empty ranges when `splits > tiles` (e.g. 1 tile, 3 splits); the kernel writes
   `ref = kNoKey`, `sum = 0`, `o = 0`, and `glm_int4_merge_kernel` (`glm_attn.cu:301-311`) treats
   `exp(-inf - m*) = 0` as inert - host case `{0, 40, 1, 3}` passes. One key (`{0, 1, 1, 1}`)
   passes; non-multiple depths (`pos0` 517, 600, 700, 290) pass. The global store has no ring: two
   linear runs (host tier then VRAM), and `split_load` (`glm_read_split.cuh:40-43`) switches at
   `kv.end[0]`; host cases with `host_n` 333 and 616 (mid-tile boundaries) pass. Combined softmax:
   scores are scaled by `log2(e)/sqrt(128)` (`glm_read.cu:469`), the loose reference only rescales
   when a score passes it by `kLoose = 4` log2, so FP16 weights stay below 16 and a range whose
   weights are all far below the global max contributes `exp(ref_s - m*) ~ 0` in the merge - the
   `sharp x 8` host case passes at 8.9e-3 (threshold scaled for the score rounding). Shared memory:
   the initial `put` and each loop's `put(tile + 1)` precede the `__syncthreads()` that guards the
   next `split_attend`, and `put(tile + 1)` rewrites only the buffer the previous tile left; the
   staged load (`raw = split_load(tile + 2)`) is issued behind the tile being attended. The
   query-fragment packing (`glm_read_split.cuh:143-144`, `f[0]`, `f[4]`) looked unlike the old
   kernel's `2j, 2j + 1` (`glm_read.cu:210`) but is correct: it compensates for the permuted
   shared layout `glm_split_dim` (`glm_read_split.hpp:19`); the host test's PTX-fragment model
   confirms it (changing it to the old packing fails all kernel cases in a scratch copy).
2. **Off means today's path.** `read_lane_bytes` leaves `PART` at 0 when `split` is false
   (`glm_model.cpp:218`), `DevBuf::ensure(0)` leaves it null, and `read_attention` falls back to
   `glm_read_attn` on `!r.b[R::PART].p` (`glm_model.cpp:2463`). The plan books `PART` only through
   the same `reads_split()` predicate (`glm_model.cpp:1334`), so plan bytes are unchanged when off.
   `glm_read_split_supported` requires CC >= 7.5 and `fmt_global == kGlmKvInt4G32`
   (`glm_read.cu:458-460`): the P40 (sm_61) keeps the FP32 path, the HIP stub returns false
   (`glm_read.cu:447-451`, and `glm_read_split.cuh` is not included in HIP builds), and the
   Metal/CPU stubs return false. Local layers never take the split branch (`!local`).
3. **The 21 MB.** `glm_split_bytes(256, 1, 16, 128)` is 10,649,600 bytes per lane; two lanes is
   21.3 MB per card. It is booked once per lane in the plan (`glm_model.cpp:1333-1335`) and
   allocated once per lane in `build_read_buffers` (`glm_model.cpp:1529-1532`), never per layer
   or per pass; `glm_split_count` caps `splits` by `room / blocks`, and
   `glm_read_attn_split` refuses `blocks > room` (`glm_read.cu:466-467`). If the allocation throws,
   `build_read()` destroys all lanes, `read_rows` stays 0, and prompts fall back to short passes
   (`glm_model.cpp:1501-1517`). No change needed.

## Tests run (CPU only, one at a time)

- `glm_read_split_test` (CPU, `scratch/build-cpu`): **8997 checks passed**. All 10 kernel cases,
  including empty ranges, one key, mid-tile host/VRAM boundaries, `sharp x 8`, and the barrier /
  product counts. This is the only CPU test the plan names; no other test modules were run.
- CUDA 13.1, `sm_75`, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `-j6`:
  `glm_read_split_bench` **built and linked** (pulls in `glimmer_kernels`: `glm_read.cu`,
  `glm_attn.cu`). Not run - no GPU.
- HIP syntax (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, configure only; full sweep stopped
  for the integration run): `-fsyntax-only` from `compile_commands.json` for the three files with a
  HIP part - `models/glimmer/kernels/glm_read.cu`, `models/glimmer/kernels/glm_attn.cu`,
  `models/glimmer/glm_model.cpp` - **all rc 0**. No HIP part, so no HIP check needed:
  `glm_read_split.cuh` (non-HIP only), `glm_read_cpu.cpp`, `glm_read_metal.cpp`, the tests.

## GPU tests left for the manager (do not run here)

- `glm_read_split_bench` (one T4, clocks locked): now 379999 keys, first and last rows checked;
  pass is exit 0 plus the sustained split line at least 1.5x the old one.
- Pair: `GLM_READ_SPLIT=1 GLM_READ_TIMING=1`, 100K and 220K reads against the switch off, needle
  question each, KL check.

## Open questions

- None blocking. The bench fix changes the largest case from 380000 to 379999 keys, so the
  previous report's 380K timings are not directly comparable row-for-row; the difference is one
  tile of 32 keys in 380K.
- The host test merges partials with `glm_splitk_merge_row`, not `glm_int4_merge_kernel`; the
  latter is pre-existing decode code and `glm_merge_partials` is a thin wrapper over it, so no
  change was made.
