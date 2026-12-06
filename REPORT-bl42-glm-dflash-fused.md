# REPORT-bl42-glm-dflash-fused

bl42: GLM DFlash2's fused draft kernels + a three-part CUDA graph for `draft_start` (upstream #1443, for 1.4).
Ported by hand from upstream `f78802dbb` (= PR commit `24bd728d8`, "glm_dflash: fuse draft kernels, capture
3-part CUDA graph, and vectorize attn_split loads"; read with `git show 24bd728d8` from this repo's own
history) into this tree's layout and `SAGUARO_*` names. Two commits, one per the plan's halves:

| step | commit | what |
|---|---|---|
| A | `568f84979` | `SAGUARO_GLM_DFLASH_FUSED` (on): the fused kernels, the vectorized `attn_split` loads, the templated `mvc_mma_q4_K` |
| B | `f9bde5b75` | `SAGUARO_GLM_DFLASH_GRAPH` (on, CUDA only): the three-part capture of `draft_start` |

`27b80f536` (the Intel line moves, `tools/intel_src_pass.py`) ignored per the plan - Intel is skipped.
Upstream added no kernel test with the change (the commit touches `docs/SETTINGS.md`, `src/core/glm_dflash.cu`,
`src/kernels/cuda/glm_fast.cu` only), so nothing owed a port to `tests/`.

## What changed

### Step A - the fused kernels (`568f84979`)

`src/core/glm_dflash.cu`:

- `BlkQ8_1` (`__half2 ds; int8_t qs[32]`, `static_assert` 36 B - the ggml q8_1 block, :100),
  `dflash_warp_max` (:106; the gfx906 `amdgcn` form beside the `__shfl_xor_sync` one, as `warp_sum`'s),
  `dflash_q8_1_store_warp` (:121: warp amax/sum, `d = amax / 127` clamped to the FP16 range, the int8 round),
  and the env getters `dflash_fused_on` (`SAGUARO_GLM_DFLASH_FUSED`, :130) / `dflash_dump_on`
  (`SAGUARO_GLM_DFLASH_DUMP`, :138) - the dump switch keeps the old launches, as upstream's does.
- New kernels: `rms_rows_q8_1_kernel` (:190 - "exact same ss sum order as rms_rows_kernel", the q8_1 store
  fused in), `qk_norm_rope_kernel` (:225 - q and k head norm+RoPE in one launch, grid `n_head + n_kv`),
  `conv_q8_1_kernel` (:262 - conv side 0 + q8_1, grid `E/256 x B`), `conv_add_kernel` (:275 - conv side 1 +
  the residual add in one), `silu_mul_q8_1_kernel` (:301).
- `attn_split_kernel` (:426): the ring/block K/V loads vectorized - each thread's eight elements in one
  `uint4` (ring, FP16) or two `float4` (block) load, `jj = t >> 4`, `dd = (t & 15) << 3`, the
  `static_assert(kAttnKeys * kHeadDim == 256 * 8)` pinning the shape; a `kslot[kAttnKeys]` shared array
  carries the ring/block slot so the score loop stops doing a 64-bit `%` per element; `vs` gains
  `__align__(16)` for its `float4` stores.
- `attn_merge_kernel` (:572): a `BlkQ8_1* aq` output - the split reduction's result quantized in the merge
  itself - and `out` nullable (skipped when no F32/BF16 weight reads the float rows).
- `inject()` (:1426): the trunk's rms+q8_1 fused when `m.E % 256 == 0`.
- `draft_start()` (:1510 onward): `fused` / `can_e` (`fused && E % 256 == 0`) and the fused launch at every
  step of the layer loop and the final norm; the float rows (`m.xc`, `m.a`, `m.act`) still written whenever
  an F32/BF16 weight reads them (`xf_for`), the q8_1 written by the producing kernel otherwise.

`src/kernels/cuda/glm_fast.cu`:

- `mvc_mma_q4_K` templated on its column tiles (`template<int NT>`, :1759): `kCols = 8 * NT` shared columns,
  `xg / xs0 / xs1[NT]`, `acc[NT][4]`, the weight loads through `__ldcs`, the tile break under
  `if constexpr (NT > 1)`. The region is byte-identical to upstream's (checked with `diff` on the function).
- `mv()`'s approx Q4_K batch (:5748): `max_nc` tracked over the batch, `mvc_mma_q4_K<1>` when `max_nc <= 8`,
  `<2>` above - `<2>` keeps the old `kMaxMvCols`-16 layout bit for bit, `<1>` halves the shared memory
  (4,608 B vs 8,704 B) for the drafter's <= 8-column jobs. The T-loop block is byte-identical to upstream's.

`docs/SETTINGS.md`: the `SAGUARO_GLM_DFLASH_FUSED` row after the `SAGUARO_GLM_DFLASH_PRIO` row - upstream's
position and wording (byte-identical modulo the env prefix).

The arithmetic note the plan asks for: the fused q8_1 store computes its scale in the producing kernel
(warp amax/127, clamped), which rounds differently from `gf::quantize_q8_1`'s - so a draft's tokens may
differ. The `mvc_mma_q4_K` change itself is arithmetically identical for every job (the per-(row, column)
mma sequence and sum order are untouched; only padding tiles beyond `ncol` stop being computed, and `__ldcs`
is a cache hint). Only `src/core/glm_dflash.cu` sets `MvJob::approx` anywhere in the tree (checked: no
target path - `glm_fast_path.cu`, `glm_model.cu`, `glm_prefill.cu`, `glm_window.cu`, `glm_rows.cu`,
`glm_mtp*.cu` - sets it), so the verified tokens' path is untouched and the answer distribution must not
move; the card batch's KL + greedy-256 arms are what confirm it on a card.

### Step B - the three-part capture (`f9bde5b75`)

`src/core/glm_dflash.cu`:

- `dflash_graph_on` (:146 - `false` under `MAYA_USE_HIP`, else `SAGUARO_GLM_DFLASH_GRAPH`, on by default)
  and `DraftDyn` (:158 - `n_past`, `anchor`, `per_split`, `splits`: the per-round scalars a captured kernel
  cannot take as parameters).
- The `dyn` parameters (default `nullptr`, so every non-captured launch is unchanged): `qk_norm_rope_kernel`
  (the rope position from `dyn->n_past`), `attn_split_kernel` (`ns` from `dyn->splits` with the
  `blockIdx.y >= ns` early return - the captured launch grids `kAttnSplits` always - and `np` / `ps`),
  `attn_merge_kernel` (`ns`), `walk_kernel` (`dyn->anchor`).
- `Impl`: `dyn_d` / `dyn_h` (the device struct + its pinned mirror) and, under
  `#if !defined(MAYA_USE_HIP)`, `DraftGraph { B, head_type, head_mma, head_w, s, exec[3] }`, the `graphs`
  vector, `graph_warm_s`, `graph_disabled`. `load()` sizes `al(sizeof(DraftDyn))` into the buffer estimate,
  carves `m.dyn_d` from it and pins `m.dyn_h`; the destructor frees both and destroys the execs.
- `draft_start()` restructured to upstream's order: the head geometry and the MMA/dp4a decision computed
  upfront (:1512-1553 - so the capture knows `hsplit`, `timed`, `jh.approx`), then `can_graph` (:1555),
  then the emb copy (:1563) with the `DraftDyn` mirror copied to the device beside it under `emb_ev` when
  capturing, then the capture block (:1576), then the layer loop as it was.
- The capture: `emit_pre` / `emit_post` / `emit_tail` emit the fused launches with `m.dyn_d` as the `dyn`
  argument; graphs are keyed by `(B, head_type, head_mma, head_w, stream)`; three segments are captured -
  `exec[0]` the prefix (layer 0's `emit_pre`), `exec[1]` one per-layer pair (`emit_post(0)` + `emit_pre(1)`),
  `exec[2]` the rest (`emit_post(1)` + `emit_pre/post` for layers 2..n-1 + `emit_tail`: the final norm, the
  head, the selector gate, the top-k and the walk with `dyn->anchor`, the tok/conf copy back). `can_graph`
  needs the fused path, `E % 256 == 0`, the split attention, no head split, no timed head, `n_layer >= 2`,
  `splits <= kAttnSplits`, `(n < 5 || head_mma >= 0)`, `(B * n_ff) % 256 == 0` and both dyn buffers.
  A stream that has not run one uncaptured draft yet (`graph_warm_s != s`) does not capture - the first
  draft warms, the second captures (one line to stderr names the key). A failed capture destroys the execs,
  sets `graph_disabled` and the stream launches continue for the run. The replay carries the injection's
  `ev_kv` waits between the parts (after `exec[0]` on `ev_kv[0]`, after `exec[1]` on the last layer's),
  where the stream path waits per layer; `m.head_timed = false` on the graph path (the head inside the
  capture is never the timed variant - `can_graph` excludes `timed`).
- `m.graph_warm_s = s` at the end of the non-captured path (`#if !defined(MAYA_USE_HIP)`).

`docs/SETTINGS.md`: the `SAGUARO_GLM_DFLASH_GRAPH` row beside the FUSED one (byte-identical modulo prefix).

### Fidelity checks

- `src/core/glm_dflash.cu` is byte-identical to upstream's `24bd728d8` version except this tree's
  `SAGUARO_*` env names / comments and this tree's two pre-existing `dflash_pipelined` call sites
  (:2108, :2238 - the `!g_.mhc()` argument this tree dropped; outside the change). Verified with
  `diff <(sed 's/MAYA_GLM_/SAGUARO_GLM_/g' <upstream>) src/core/glm_dflash.cu`.
- `src/kernels/cuda/glm_fast.cu`: the two changed regions byte-identical to upstream (function-level
  `diff`); the file's other divergence from upstream (`mvc_exact_cols`, the glm-dsa includes, ...) is
  pre-existing and untouched - the diff-of-diffs against the base shows no new delta outside the PR's.
- The merge `f78802dbb` carries unrelated mainline refactors beside the PR commit (e.g.
  `commit_verify_window_tokens` in `glm_dflash.cu`, `kda_prep_win_kernel` in `glm_fast.cu`); the port is
  the PR's diff against its own parent `3ab51d48c`, which is what this tree's base matches.

## smem / launch bounds (the plan's sm_75 check)

- `attn_split_kernel` static smem 35,584 B (was 35,520; +64 for `kslot[16]`) < 48 KB - sm_75's static limit.
- `rms_rows_q8_1_kernel` / `qk_norm_rope_kernel`: `red[32]` = 128 B. `conv_q8_1_kernel`, `conv_add_kernel`,
  `silu_mul_q8_1_kernel`, `attn_merge_kernel`: none.
- `mvc_mma_q4_K<1>`: `red` 8x16x9x4 = 4,608 B; `<2>`: 8,704 B - the pre-change layout (`kMaxMvCols` = 16).
- Launches: `conv_q8_1` / `conv_add` `dim3(E/256, B)` x 256 threads (E a multiple of 256 by `can_e`;
  `gridDim.y` = B <= block), `silu_mul_q8_1` `(B*n_ff)/256` x 256 (`(B*n_ff) % 256 == 0` by the gate),
  `qk_norm_rope` `dim3(n_head + n_kv, B)` x 64, `rms_rows_q8_1` `(B or n)` x 256 - all within the arch
  limits; no kernel needs the > 48 KB opt-in (that stays `attn_kernel`'s, untouched).
- No new kernel calls an sm_70+ intrinsic (`__shfl_xor_sync` is sm_30+, the `uint4` / `float4` loads and
  `__ldcs` are older, `roundf` / `fminf` / `fmaxf` are host-side math inlined). `tools/check_pre75.py`
  passes (it scans `glm_fast.cu` through maya_kernels; `glm_dflash.cu` is not a Pascal-tier target for the
  tool). The sm_61 compile itself needs CUDA 12.x (CUDA 13 refuses `sm_61`) - a card-batch item below.

## Tests run and their results (CPU-only; no GPU touched, no engine run)

Run on mangonel, one at a time:

1. `nvcc 13.1 -std=c++20 -arch=sm_75 -c src/core/glm_dflash.cu` (after each step) - rc 0, zero warnings.
2. `nvcc 13.1 -std=c++20 -arch=sm_75 -c src/kernels/cuda/glm_fast.cu` - rc 0; 8 warnings, all pre-existing
   (lines 125, 764-767, 3512, 6773: unused `kLaneSum` / `dot_t` / `mla_h2`, `prof_h`), none in the changed
   regions.
3. `nvcc 13.1 -c -DMAYA_USE_HIP=1` of `glm_dflash.cu` - the guards' smoke pass (NOT a real HIP build: this
   host has no ROCm). rc 0; the capture block, the `DraftGraph` fields and the `graph_warm_s` write drop
   out, `can_graph` is `false`, and the one warning is `-Wunused-function` for `dflash_graph_on` - its only
   caller is CUDA-only, the same shape upstream carries (and `MAYA_WERROR` is off, CMakeLists.txt:214).
4. The plan's named test - a CPU-free compile of saguaro-glm for sm_75: full CMake build of the `maya`
   target (`OUTPUT_NAME saguaro-glm`, CMakeLists.txt:870) in a NEW build dir, at `nice -n 19`:

   ```
   git -C scratch/llama.cpp init -q
   git -C scratch/llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git \
       3cf03257f219afbe7334045ff7c6a06ac68c627d
   git -C scratch/llama.cpp checkout -q FETCH_HEAD
   cmake -S . -B scratch/build-bl42 -G Ninja -DMAYA_ENABLE_CUDA=ON \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
       -DMAYA_GGML_DIR=$PWD/scratch/llama.cpp
   nice -n 19 ninja -C scratch/build-bl42 maya -j 16
   ```

   Result: 130/130 steps, `scratch/build-bl42/saguaro-glm` linked (98 MB), 0 errors. 40 warnings (48 log
   lines match "warning"; 8 are the suppression Remarks), all pre-existing: `exl3.cu` 14, `weights.cpp` 9
   (its `%llu` formats at :144), `glm_fast.cu` 8 (the same pre-existing ones), `glm_fast_path.cu` 3,
   `generate.cpp` 3, `shared_expert.cu` / `s2_gemv_quads.cu` / `glm_ffn.cu` 1 each; none from
   `glm_dflash.cu` (its object built warning-free at step 110). Cache confirms
   `CMAKE_CUDA_ARCHITECTURES=75`, `CMAKE_BUILD_TYPE=Release`, the CUDA 13.1 nvcc. (`cuobjdump` is not in
   this toolkit's minimal install, so the arch was not re-read from the binary; the cache entry and the
   configure line are the record.)
5. `tools/check_hip_compat.py` - rc 0: every CUDA name the HIP build compiles has a mapping. The graph API
   names the capture uses (`cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaStreamIsCapturing`,
   `cudaStreamCaptureStatus` / `None` / `ModeThreadLocal`, `cudaGraphInstantiate`, `cudaGraphLaunch`,
   `cudaGraph_t`, `cudaGraphExec_t`, `cudaGraphDestroy`, `cudaGraphExecDestroy`) were all in
   `include/maya/hip_compat/cuda_runtime.h` already, and the whole block is `#if !defined(MAYA_USE_HIP)`
   anyway.
6. `tools/check_pre75.py` - rc 0 (176 Pascal-tier sources).
7. The fidelity `diff`s above (glm_dflash.cu vs upstream, the two glm_fast.cu regions, the SETTINGS rows).

Not run, and why: the plan names no test module to execute, and every test this change touches needs a GPU
(`tests/glm_dflash_test.cu` needs a card and a draft GGUF; the engine's decode needs one) - they stand in
the card batch below. Upstream added no kernel test to port.

## The manager's card batch (the plan's; est 5-6 h)

mangonel, the GLM Maya-L config with DFlash2 on, two loads - FUSED/GRAPH on (the defaults) vs `=0` - then:
solo decode tok/s + draft acceptance, the KL of the target logits between the arms (must be ~0: a
drafter-only change), and greedy 256 identical. No GPU was run here; the commands (the config path, the
drafter GGUF and the model are the manager's - the config's `exe` must name the new build):

```
# the build (this tree, CUDA 13.1 sm_75; the llama.cpp fetch as in the test above)
cmake -S . -B scratch/build-bl42 -G Ninja -DMAYA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DMAYA_GGML_DIR=$PWD/scratch/llama.cpp
nice -n 19 ninja -C scratch/build-bl42 maya -j 16

# arm 1: the defaults (FUSED on, GRAPH on) - SAGUARO_TEST_EXE points the config's exe at this build
SAGUARO_TEST_EXE=$PWD/scratch/build-bl42/saguaro-glm \
  python -m serve.server --config <maya-L-glm-dflash2 config> --port 8091
# arm 2: the old launches, no capture
SAGUARO_TEST_EXE=$PWD/scratch/build-bl42/saguaro-glm \
  SAGUARO_GLM_DFLASH_FUSED=0 SAGUARO_GLM_DFLASH_GRAPH=0 \
  python -m serve.server --config <maya-L-glm-dflash2 config> --port 8092
```

On each arm, from the engine's own log (the fields `tools/card_tests/dflash_vs_mtp.py` reads): the INFO
line's `dflash=1` (the drafter live) and the first round's `glm dflash: captured 3-part CUDA graph
(B=..., head_type=..., mma=...)` line on arm 1 (arm 2 must show none); the DONE lines' drafts offered /
kept and the decode time -> solo decode tok/s + acceptance per arm. Then the two checks:

- KL of the target logits: the same fixed prompt set (the manager's usual greedy/KL prompts, e.g. through
  the server's `logprobs` - `serve/server.py:1040`) against both arms; the distributions must match to
  ~0 (a drafter-only change - the verified tokens' path never takes an `approx` kernel, checked).
- Greedy 256: one greedy 256-token generation per arm on the same prompt; the answers identical.

Also owed to a card batch / the AMD box (this host has neither the card nor ROCm):

- The sm_61 compile of the touched files on CUDA 12.x (`-DCMAKE_CUDA_ARCHITECTURES=61`; CUDA 13.1 refuses
  it - nvcc: "Value 'sm_61' is not defined for option 'gpu-code'").
- The real HIP syntax build: `python tools/hip_syntax_check.py --rocm <ROCm> src/core/glm_dflash.cu
  src/kernels/cuda/glm_fast.cu` (and a gfx1201 build) - the `-DMAYA_USE_HIP` nvcc pass and
  `check_hip_compat` above are the substitutes that run here.
- `tests/glm_dflash_test` (the DFlash2 drafter against the CPU float forward of the same GGUF) on a card
  with a draft GGUF, both arms - it needs no model run beyond the drafter's own GGUF.

## Open questions

1. The fused q8_1's scale (warp amax/127, clamped) rounds differently from `gf::quantize_q8_1`'s, so draft
   tokens may differ between the arms - expected and drafter-only; the KL + greedy-256 arms are what confirm
   the answer distribution holds on a card. If the KL is not ~0, the first suspect is the captured path's
   two `ev_kv` waits (below), not the quantization.
2. The capture's injection waits coarsen the stream path's per-layer `ev_kv` waits to two (after `exec[0]`
   on `ev_kv[0]`, after `exec[1]` on `ev_kv[n_layer-1]`). That is upstream's shape and correct while an
   injection's rows all land before the draft's second part starts; with `SAGUARO_GLM_DFLASH_INJ_OVERLAP`
   on (the default) and a long injection running beside the draft, the card batch's overlap behaviour is
   where to watch it (a draft's layer attention waiting on a late ring row would show as a stall, not a
   wrong answer).
3. Graph keying: a setup that alternates draft lengths, heads or the MMA choice re-captures (up to 16
   graphs, then stream launches for the run); the warm-stream rule means the first draft on a stream is
   always uncaptured. Whether the capture pays for itself on Maya-L's shapes (the plan's tok/s reading) is
   the card batch's number; a negative result argues for `SAGUARO_GLM_DFLASH_GRAPH=0` in the config, not a
   code change.
4. `dflash_graph_on` is an unused static function under HIP (its only caller is CUDA-only) - upstream has
   the same shape; if the AMD build's `-Wunused-function` ever becomes an error (`MAYA_WERROR=ON`), the
   guard is a one-line `[[maybe_unused]]`... but that would diverge from upstream; left as upstream's.
5. sm_61: the compile is owed to a CUDA 12.x batch (CUDA 13.1 refuses `sm_61`); `check_pre75` passes and
   the new kernels use no sm_70+ intrinsic, so the risk is the toolchain's, not the code's.
6. CHANGELOG: the plan names only the two SETTINGS rows, so no CHANGELOG line was added - the 1.4 release
   notes can carry the fused/graph line at merge.

## House notes

- Committed per step (`568f84979`, `f9bde5b75`), `git add` naming the files only; no attribution lines.
- This report force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way for the
  task's report); the PLAN file stays uncommitted per the plan's rule.
- `scratch/` holds the build (`scratch/build-bl42`), the fetched llama.cpp (`scratch/llama.cpp`, pinned
  `3cf03257f`), the upstream diffs and the compile logs - all gitignored, none committed.
- No GPU run, no engine run, no path outside the worktree touched (the two exceptions the run's rules name:
  `/usr/local/cuda-13.1/bin/nvcc` for the compiler, `/opt/llm/saguaro/.venv/bin/python` for the tools).