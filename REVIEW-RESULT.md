# REVIEW-RESULT-bl42-glm-dflash-fused

VERDICT: **MERGE-WITH-NITS** - the port is faithful to upstream and I found **no correctness bug**; the nits
below are documentation / observation level and **nothing blocks the merge and no code change is required**.

Reviewed `git diff ee8f483c34917e7c3aac8bd5c0a0d19836b3e05c..HEAD` (4 files: `docs/SETTINGS.md`,
`src/core/glm_dflash.cu`, `src/kernels/cuda/glm_fast.cu`, `REPORT-bl42-glm-dflash-fused.md`) against
`PLAN-bl42-glm-dflash-fused.md` and `REPORT-bl42-glm-dflash-fused.md`. Read-only review; this file is the only
thing written. No GPU, engine, or `nvidia-smi` was run; nothing outside the worktree was read.

## What I verified (and how)

1. **Fidelity to upstream (the plan's core rule: hand-port, never merge).** Re-derived the report's claims
   independently:
   - `src/core/glm_dflash.cu` is byte-identical to upstream `24bd728d8`'s file after `s/MAYA_GLM_/SAGUARO_GLM_/`,
     except this tree's two pre-existing `dflash_pipelined(...)` call sites (`src/core/glm_dflash.cu:2108`,
     `:2238` - the `!g_.mhc()` argument this tree dropped). I confirmed those two lines already differed at the
     base `ee8f483` (they are outside the change), so the port introduced no other delta.
   - `src/kernels/cuda/glm_fast.cu`: the two changed regions (`mvc_mma_q4_K` templated on column tiles, and
     `mv()`'s approx-Q4_K batch `max_nc`/tile pick) are byte-identical to upstream. The file's other divergence
     from upstream (the missing `T == 13` Q5_K tiled arm, `mvc_exact_cols`, ...) is pre-existing - the base
     `ee8f483` already had `for (const int T : {8, 12, 14, kTypeBF16})` where upstream has `{8, 12, 13, 14, ...}`,
     both before and after the PR - so it is not part of this change.
   - `docs/SETTINGS.md`: the two new rows are byte-identical to upstream's modulo the `SAGUARO_`/`MAYA_` prefix.
   - Upstream `24bd728d8` touches only `docs/SETTINGS.md`, `src/core/glm_dflash.cu`, `src/kernels/cuda/glm_fast.cu`
     - it added **no** kernel test, so the report's "nothing owed a port to `tests/`" is correct.

2. **Feature OFF must be unchanged.** With `SAGUARO_GLM_DFLASH_FUSED=0` (and `GRAPH=0`): `fused`/`can_e` are false
   (`src/core/glm_dflash.cu:1510-1511`) and `can_graph` is false (`:1555-1559`, it requires `fused && can_e`), so
   every fused launch falls to its `else` branch and the old separate launches run - `inject`'s rms (`:1426-1431`),
   the layer loop (`:1719-1822`), the final norm (`:1825-1830`) - with the `dump()` calls preserved. I traced each
   `else` against the deleted base code: same kernels, same arguments, same order. `attn_merge_kernel` is called
   with `out = m.a`, `aq = nullptr`, `dyn = nullptr` (`:1762-1764`), which computes exactly the old result.
   Two pieces of new code are **not** gated by `FUSED` but are numerically neutral, so the OFF arm's output is
   still bit-identical:
   - `attn_split_kernel`'s vectorized K/V loads (`src/core/glm_dflash.cu:485-524`) - the `uint4`/`float4` loads and
     the `kslot[]` shared array move the same elements to the same `ks[]`/`vs[]` slots; half->float is exact
     (`__half22float2` == two `__half2float`), the dot-product/softmax order is untouched, and the
     `static_assert(kAttnKeys * kHeadDim == 256 * 8)` (`:485`) plus 16-byte alignment of `vs` (`__align__(16)`,
     `:440`) and of every `off` pin the vector width. The stream-path call passes no `dyn` (`:1758-1760`), so
     `ns = gridDim.y`, `np = n_past`, `ps = per_split` - identical to the old parameters.
   - `mvc_mma_q4_K<1>/<2>` (`src/kernels/cuda/glm_fast.cu:5760-5763`) - `<2>` keeps the old 16-column layout bit
     for bit and `<1>` (drafter jobs, `ncol <= 8`) is arithmetically identical (same per-(row, column) mma sequence
     and sum order; only padding tiles beyond `ncol` stop being computed). Confirmed `MvJob::approx` is set
     **only** in `src/core/glm_dflash.cu` (`:1347, :1475, :1548, :1551, :1841`; default `false` at
     `include/maya/kernels/glm_fast.hpp:42`), so the verified/target path never takes an approx kernel - the
     report's "answer distribution must not move" premise holds.

3. **The three-part CUDA graph (step B).** The capture/replay logic is sound:
   - The per-round scalars move to a pinned `DraftDyn` mirrored to the device (`src/core/glm_dflash.cu:158-163`,
     `:882-883`); the H2D copies are enqueued on `s` **before** `cudaStreamBeginCapture` (`:1569-1573` vs
     `:1660`), so they are real ops, not captured, and stream-order ahead of the graph launch - the replayed
     kernels read fresh `m.h`/`m.dyn_d`. The pinned-mirror overwrite is safe: `cudaEventSynchronize(emb_ev)`
     (`:1566`) waits for the previous round's emb **and** dyn copies (`emb_ev` is recorded after both, `:1574`).
   - `can_graph` (`:1555-1559`) correctly excludes the cases the capture cannot express: head split, timed head,
     `n_layer < 2`, `splits > kAttnSplits`, undecided head MMA, `(B*n_ff) % 256 != 0`. The captured
     `attn_split` always grids `kAttnSplits` with a `blockIdx.y >= ns` early return (`:1598`, `:434-435`), and
     `splits <= kAttnSplits = 32` holds by construction (`per_split` is chosen for it, `:1496-1498`), with
     `nk_max = min(n_past, window) + B` bounded - so a graph captured at one context length stays valid as
     `n_past` grows (splits/per_split/n_past/anchor are read from `dyn` at replay).
   - The warm-stream rule (`graph_warm_s`, `:1556`, `:1881`) makes the first draft on a stream uncaptured and the
     second capture; a failed capture destroys the execs, sets `graph_disabled`, and falls through to the stream
     path (`:1694-1698`, `:1700`) - i.e. capture failure degrades to correct stream launches, never a wrong answer.
   - The replay's two coarsened `ev_kv` waits (`:1702-1710`) are **correct**: the injection records `ev_kv[il]` in
     layer order on one stream (`:1445`), so waiting on `ev_kv[n_layer-1]` before `exec[2]` implies every earlier
     layer's rows; layer 0's attention (in `exec[1]`) is covered by `ev_kv[0]`. This is *more* conservative than
     the stream path's per-layer waits (`:1756`), so the graph never reads the ring earlier than the stream path
     would.
   - HIP: `dflash_graph_on` returns `false` under `MAYA_USE_HIP` (`:146-156`), the whole capture block, the
     `DraftGraph` fields and the `graph_warm_s` write are `#if !defined(MAYA_USE_HIP)` (`:884-894`, `:1554-1562`,
     `:1576`, `:1880-1882`). Under HIP `dflash_graph_on` is defined but unused (its only caller `:1556` is
     CUDA-only) - the `-Wunused-function` shape the report flags (open question 4); `MAYA_WERROR` is off, so it is
     a warning, not an error.

4. **Locks / threads / stdout.** `draft_start`/`inject` take no `Impl::mu`; the only lock is `inject`'s brief
   `lock_guard` over the staging bookkeeping (`:1394`) and `staged()`/`reset()` (`:1302`, `:1314`) - no nested
   acquire of a non-reentrant lock anywhere in the change. The graph state (`graphs`, `graph_warm_s`,
   `graph_disabled`, `dyn_h`) is touched only by `draft_start` (and the destructor, `:947-953`). `draft_start`
   runs on the main thread **or** the `DraftAhead` worker (`:2464-2468`), never both at once: the worker is joined
   by `ahead.wait()` (`:2313`) before the next round's own `inject`/`draft_start`, and the main thread's concurrent
   work (`window_commit`, `win_pipe_begin`) is `Glm5Model` target-side, not `GlmDflash` state. The one new log
   line is a single `fprintf(stderr, ...)` (`:1692`) - one short line from a serialized caller; interleaving is at
   most cosmetic and matches upstream.

5. **Generated file / secrets / paths.** `serve/qfn_engine.py` is **not** in the diff (untouched, so the
   source+generator rule is not engaged). The committed diff contains no secrets and no absolute path outside the
   repo (the only absolute paths in the tree's notes are the two the run's rules name: the CUDA `nvcc` and the
   venv `python`). `scratch/` (build, fetched llama.cpp, logs, my review temporaries) is gitignored.

6. **smem / launch bounds (the plan's sm_75 check), by inspection.** `attn_split_kernel` static smem = 35,584 B
   (`qs` 16,512 + `ks` 8,256 + `vs` 8,192 + `sc` 2,048 + `mrun/lrun/corr` 384 + `kp` 128 + `kslot` 64) < 48 KB;
   `rms_rows_q8_1`/`qk_norm_rope` use `red[32]` = 128 B; `conv_q8_1`/`conv_add`/`silu_mul_q8_1`/`attn_merge` use
   none; `mvc_mma_q4_K<1>` = 4,608 B, `<2>` = 8,704 B. No new kernel calls an sm_70+ intrinsic (`__shfl_xor_sync`
   is sm_30+; `uint4`/`float4`/`__ldcs`/`roundf`/`fminf`/`fmaxf` are older or inlined; the `amdgcn` forms are
   gfx906-HIP-guarded). Grids: `conv_*` `dim3(E/256, B)` (E a multiple of 256 by `can_e`), `silu_mul_q8_1`
   `(B*n_ff)/256` (gate `(B*n_ff)%256==0`), `qk_norm_rope` `dim3(n_head+n_kv, B)` x 64 - all within arch limits.

7. **The plan's named test (CPU-free sm_75 compile) - confirmed from the run's artifacts, not re-run.** This host
   has no `nvcc` on `PATH` (only `g++`) and no ROCm, so I could not re-invoke the compiler; instead I confirmed the
   report's build is genuine and current: `scratch/build-bl42/CMakeCache.txt` records
   `CMAKE_CUDA_ARCHITECTURES=75`, `CMAKE_BUILD_TYPE=Release`, the CUDA 13.1 `nvcc`, `MAYA_ENABLE_CUDA=ON`;
   `scratch/build-bl42.log` ends `[130/130] Linking ... saguaro-glm` with **0 errors**; `glm_dflash.cu.o` built
   warning-free and `glm_fast.cu.o` with exactly the 8 pre-existing warnings (lines 125, 764-767, 3512, 6773);
   `scratch/build-bl42/saguaro-glm` exists (98 MB); and `ninja -C scratch/build-bl42 -n maya` reports **no work
   to do** with the object files postdating the sources - i.e. the binary reflects exactly the committed code.

## Findings by severity

**Critical / high / medium:** none. No correctness bug found; the feature-OFF path is bit-identical; the graph
path is correct and degrades safely.

**Nits (documentation / observation - no action required to merge):**

- N1 (report wording, `REPORT-bl42-glm-dflash-fused.md:178` and step A's commit message): "`=0` ... the old
  launches" is slightly loose. The `attn_split` vectorized loads (`src/core/glm_dflash.cu:485-524`) and the
  templated `mvc_mma_q4_K` (`src/kernels/cuda/glm_fast.cu:5760-5763`) are **not** gated by
  `SAGUARO_GLM_DFLASH_FUSED`, so the manager's `=0` arm still runs them. Both are bit/arithmetically identical
  (verified above), so the arm still isolates exactly the rounding-changing fused q8_1 + the graph - which is what
  the KL / greedy-256 check needs - but it is a "rounding-neutral changes only" baseline, not a pure pre-change
  one. Worth a clause in the card-batch notes so the manager reads the arm correctly.
- N2 (trivial, commit message only): step A's commit `568f84979` says "glm_fast.cu's 10 warnings"; the build log
  and the REPORT body (`:134-136`) say 8 (the 8 are correct). The commit is already made; noted only for the record.
- N3 (observation, upstream-shaped, degrades safely): the capture calls `gf::mv` - and hence `exl3_jobs` /
  `dmv::engine_take` - inside `cudaStreamBeginCapture`/`EndCapture` (`src/core/glm_dflash.cu:1582, 1590, 1605, ...`).
  If any of those sub-dispatchers is capture-unsafe on the manager's hardware/config, the capture fails and the
  code falls back to stream launches (correct, just no speedup). This is upstream's design, faithfully ported; the
  card batch already asks the manager to confirm the `captured 3-part CUDA graph` line appears (`REPORT:200-201`),
  which is exactly the check that would surface a silently-never-capturing graph.
- N4 (observation): the graph replay's coarsened `ev_kv` waits are correct (argument above, finding 3). The report's
  open question 2 (overlap/stall behaviour under `SAGUARO_GLM_DFLASH_INJ_OVERLAP`) is a performance watch-item for
  the card batch, not a correctness risk - the waits can only make the draft wait longer, never read the ring early.

## GPU tests left to the manager (none run here - no card, no ROCm, no engine)

Listed per the run's rules; the report (`REPORT-bl42-glm-dflash-fused.md:176-217`) already carries exact commands:

1. **The plan's card batch** - mangonel, GLM Maya-L config with DFlash2 on, two loads: FUSED/GRAPH on (defaults)
   vs `SAGUARO_GLM_DFLASH_FUSED=0 SAGUARO_GLM_DFLASH_GRAPH=0`. Measure solo decode tok/s + draft acceptance (the
   engine's own INFO/DONE lines), the **KL of the target logits** between the arms (must be ~0 - a drafter-only
   change), and **greedy 256 identical**. Arm 1 must show the `captured 3-part CUDA graph` line; arm 2 must not.
   (Read N1 above when setting up the arms.)
2. **`tests/glm_dflash_test`** on a card with the draft GGUF, both arms - the DFlash2 drafter against the CPU float
   forward of the same GGUF. It needs a GPU (`cudaMalloc`/`cudaSetDevice`, `tests/glm_dflash_test.cu:1-30`), so it
   could not be run here; the plan says do not run a ported kernel test, and upstream added none anyway.
3. **The real HIP syntax build** (this host has no ROCm): `python tools/hip_syntax_check.py --rocm <ROCm>
   src/core/glm_dflash.cu src/kernels/cuda/glm_fast.cu`, plus a gfx1201 build. The `-DMAYA_USE_HIP=1` nvcc pass and
   `tools/check_hip_compat.py` (report step 3/5) are the substitutes that ran here.
4. **The sm_61 compile** of the touched files on CUDA 12.x (`-DCMAKE_CUDA_ARCHITECTURES=61`; CUDA 13.1 refuses
   `sm_61`). `tools/check_pre75.py` passes and no new kernel uses an sm_70+ intrinsic, so the risk is the
   toolchain's, not the code's.

## Bottom line

A careful, faithful hand-port: both changed sources are byte-identical to upstream modulo this tree's env names and
its two pre-existing call sites, the feature-OFF path is bit-identical, the graph capture is correct and fails safe,
the threading/lock model is sound, the generated file is untouched, and the sm_75/HIP bounds check out. The report
is accurate and its build claims are confirmed by the artifacts. **MERGE-WITH-NITS** - merge as-is; the four nits
are notes for the record and for the manager's card batch, none requiring a code change.