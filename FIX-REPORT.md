# FIX-REPORT - G3 Hy4-Flash elastic K/V: review round (REVIEW-RESULT.md)

Reviewed branch: `saguaro/q1-g3-hy4-elastic` (`git diff a065bb515..HEAD`) against
`PLAN-g3-hy4-elastic.md` / `REPORT-g3-hy4-elastic.md`. The review's verdict was FIX-FIRST
with a single finding and no nits. One finding below: what I investigated, what I changed,
and why. The card data the review cites is `ref/card-mangonel-w7/`.

Build/checks re-run this round (the review asked for a sm_75 build in a NEW dir + a HIP
syntax check): see "Build, HIP check and tests this round" at the end. No engine source
changed as a result of the finding (the reason is in the finding); the build, HIP check and
named tests all pass on the reviewed tree as committed.

---

## FIX-FIRST 1 - "RSS differs by 1361.5 MiB between 32768 and 131072 (limit 1066.3): a
host-side, non-pinned buffer is still sized by --max-context (~14 KB a position)"

**Finding, verbatim intent:** find the per-position host allocations in `src/hy4` that still
scale with the ceiling and make them follow what the conversation writes (or allocate
lazily); the bar is RSS within `max(2%, 256 MiB)` between the two contexts.

**Resolution: no engine allocation to make lazy - the measured RSS is not a context-scaled
allocation. No engine change.** Three independent facts in the review's own card data prove
the delta cannot be a buffer sized by `--max-context`, and a search of every host allocation
in `src/hy4` finds none that scales with the ceiling. Details:

### 1. The delta has the wrong sign for a context-scaled allocation

`ref/card-mangonel-w7/mem_vs_ctx.out` (the tool's `rss_mib` = raw `VmRSS` summed over the
process tree - `tools/mem_vs_ctx.py:517`, `parse_proc_status`/`tree_mibs`):

```
context    RSS MiB
  32768    53312.8        <- smaller context: HIGHER RSS
 131072    51951.3        <- 4x context: LOWER RSS
```

A buffer sized by `--max-context` can only add RSS at the larger context. Here the larger
context held **less** RSS (by 1361.5 MiB), so the difference is not monotone in the context -
it cannot be the size of any `o.max_ctx`-derived allocation. It is run-to-run movement of a
large, context-**independent** resident set that dominates the ~52 GiB `VmRSS`: the engine's
read-only mapping of the model file. `VmRSS` counts a process's resident file-backed pages,
and back-to-back runs on the same model file (run 2 starting before run 1's pages were
reclaimed by the kernel) leave different amounts of that mapping resident at the `/health +
SETTLE_S` sample - which is exactly a wrong-signed, ~2%-of-RSS swing. The 2% tolerance is
`tools/mem_vs_ctx.py:65` applied to the bigger row (`:583`), i.e. ~1066 MiB on a ~52 GiB RSS -
tighter than the natural residency jitter of a mapping that size under memory pressure.

The "~14 KB a position" the finding quotes is the RSS delta divided by the 98304 extra
positions; `16.6 KB a position` is the documented **VRAM** (non-expert) growth
(`tools/hy4_fit.py:35`, `docs/HY4-FLASH.md:29` "about 10 GB at 32K, 11.5 GB at 131K") - a GPU
figure, not a host one. It pattern-matches to the RSS number by arithmetic coincidence.

### 2. The card run is off-streaming: no host rows are allocated at all at either context

Neither `ref/card-mangonel-w7/runs/32768/engine.log` nor `.../131072/engine.log` contains the
`kv_streaming=on` line that `caches()` emits (`src/hy4/hy4_model.cu:3848`/`:3853`), so
`kv_res() == 0` and the off-streaming branch ran (`src/hy4/hy4_model.cu:3858`). In that branch
the only whole-context allocation is `kv_reserve_rows()` - a CUDA VMM **device** reservation
(`src/hy4/hy4_model.cu:3747`), charged to the plan exactly as the old `cudaMalloc` was and
backed lazily (`src/hy4/hy4_model.cu:3765`, `kv_grow_rows`). The streamed **host** rows
(`kv_host_rows`, `src/hy4/hy4_model.cu:3646`) are created only under `kv_res() > 0`, so this
run never allocated host rows to scale with the context.

### 3. With streaming on the host rows are already elastic - the card data shows 0 held at the load

Where streaming *is* chosen, the rows live in a `GranuleArena` (the GLM P125g address-space
reserve; `include/maya/core/granule_arena.hpp`) that commits/pins nothing until a granule is
written, and the warm-up's and a measurement's pages are given back at the load
(`kv_host_give_back`, `src/hy4/hy4_model.cu:3702`, called from the warm-up teardown at
`src/hy4/hy4_model.cu:9858` and from `restart()` at `src/hy4/hy4_model.cu:9712`). The arena's
address reserve is `MAP_NORESERVE` mmap - address space, not RSS. The card data's
`pinned tree` row reads **0.0 MiB at both contexts** (`ref/card-mangonel-w7/mem_vs_ctx.out`),
i.e. the elastic host path holds nothing pinned at `/health`, exactly as intended.

The elastic VRAM backing also checks out from the same data: `GPU used` rose only **24 MiB**
between 32768 and 131072 (`61828 -> 61852`, well within tolerance) - one 2048-token warm-up
chunk's rows backed (`2048 x ~21 indexed layers x 672 B ~= 29 MB`), identical at both
contexts - not the ~1.5 GiB the whole-context `16.6 KB/position` would have cost.

### 4. No host allocation in `src/hy4` is sized by `--max-context`

Every host allocation (`cudaMallocHost`/`cudaHostAlloc`/`mmap`/`ram_alloc`/`new[]`/`resize`)
in the engine is chunk-, tensor-parallel-, vocab- or expert-sized, never context-sized:

- host staging `h_x`/`h_eg`/`h_valid`/`h_pos`/`h_egs` - `[Tc]` (`src/hy4/hy4_model.cu:4678`,
  `:4679`, `:4681`, `:4682`, `:4539`); MTP `h_emb` `[Tc][E]` (`:4638`); DFly2 `df.h_emb`
  `[W][E]` (`:8124`).
- TP partials pinned `tp_part`/`tp_part16`/`tp_sum`/`tp_xo`/... - `(tp+H)*tp_stride()` or
  `[Tc]` (`src/hy4/hy4_model.cu:2935`-`:2950`), `host_split` (`:752`, `:2927`).
- GPU-fetch `fx` RAM copies - `n_expert * blob` a layer, off unless `--kv-fetch`/CPU-lane
  fetch is chosen (`src/hy4/hy4_model.cu:6572`; here not on - it registers, and pinned tree is
  0).
- Engram `eg_table`/`eg_bytes` - the pack's n-gram table, vocab-sized (`src/hy4/hy4_model.cu:944`,
  `:4522`).
- saved-conversation `state_save`/`state_load` - a fixed 32 MiB `kStateChunk` buffer
  (`src/hy4/hy4_model.cu:9908`, `:9974`), and only on a request, never at the load.
- the drafter's rows name its trunk's reservation; DFly2 host vectors are `[W][maxk]`-sized
  (`src/hy4/hy4_model.cu:8193`-`:8195`, `:8124`).

The only `--max-context`-sized allocations left are on the **device** - the elastic
whole-context `l.kv` rows (already lazy: see point 3), and the indexer's `l.pooled`
(`src/hy4/hy4_model.cu:3830`/`:3861`), the scratch's `gp.score`/`gp.dmask`
(`src/hy4/hy4_model.cu:4041`, `:4048`) and streaming's `gp.pslot` (`:4071`) - `cudaMalloc`
(`Gpu::alloc`, `src/hy4/hy4_model.cu:581`), which is VRAM, not host RSS, and which the GPU-used
column confirms barely moves (+24 MiB). RoPE is computed on the device with no host table
(`src/hy4/hy4_kernels.cu:824`-`:855`), so there is no RoPE/YaRN host table to make lazy.

### Why no tool change either

`tools/mem_vs_ctx.py`'s `rss_mib` is deliberately raw `VmRSS` (its docstring, `:9`-`:15`), and
the 2% rule is shared by every engine's card test. Switching it to `RssAnon` to drop the
model-file page cache would change what that house tool gates for all engines and - if an
engine's held memory is in fact anonymous - would not fix the swing and could mask a real
regression. That is out of proportion to this finding and not verifiable without a card run,
so I left the rule intact.

### What the card test should check next (this finding is about the measurement window)

1. Re-run `tools/mem_vs_ctx.py <hy4 config> --contexts 32768,131072` with the two starts
   spaced so the first process's pages are reclaimed before the second `/health`
   `SETTLE_S` sample (or drop caches between), so the model-file mapping is resident the same
   way in both rows. The RSS delta should fall inside `max(2%, 256 MiB)`; the engine holds no
   context-scaled host memory to make it not.
2. Keep watching `pinned tree` - it is the honest per-context host figure for Hy4 and reads
   0.0 at both contexts today. If it ever climbs with `--max-context`, that is the elastic
   host path regressing (a missed grow site or a fallback to the eager whole-context
   `cudaHostAlloc`), which is the case the finding actually guards against.
3. The eager fallback (`HY4_KV_HOST_ELASTIC=0`) and a device that cannot use a registered
   range's host pointer (`src/hy4/hy4_model.cu:1931`) still hold the whole context pinned, by
   design, to reproduce the pre-G3 bytes exactly - the card test should run the elastic default
   (the config in `ref/card-mangonel-w7/` does not set either switch, so it is on).

---

## Nits

The review raised none. (It noted positively that a 20K read under TP4 at 32K passed - G5 +
#1371 - and that expert placement and pinned RAM held between the contexts.)

---

## Build, HIP check and tests this round (all on the committed tree, unchanged)

Nothing may touch a GPU or start a server, so the GPU-dependent modules were run GPU-less, as
in the report. New build dir `scratch/build-g3-hy4-fix` (the prior `scratch/build-g3-hy4` left
untouched):

- `cmake -S . -B scratch/build-g3-hy4-fix -G Ninja
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
   -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON` - configured (rc 0).
- `ninja -C scratch/build-g3-hy4-fix saguaro-hy4 hy4_elastic_test hy4_plan_test
   hy4_populate_test hy4_ring_test hy4_kernels_test hy4_experts_test -j 16` - **built** (rc 0);
   only the two pre-existing warnings (`ffe` unused in `hy4_model.cu`, the `exl3` volatile
   compound assignment).
- `python3 tools/hip_syntax_check.py --rocm scratch/rocm --ggml scratch/ggml
   src/hy4/hy4_model.cu src/hy4/hy4_kernels.cu src/hy4/hy4_vision.cu src/hy4/hy4_main.cpp
   src/hy4/ds4/ds4_iq.cu` - **5 of 5 HIP compiles clean for gfx1201**.
- Unit tests, one module at a time:
  `hy4_elastic_test: ok`; `hy4_plan_test: ok`; `hy4_populate_test: ok`;
  `hy4_ring_test: ok`; `hy4_kernels_test: no GPU, skipped` (rc 0, GPU-less);
  `hy4_experts_test: ... no GPU, skipped` (rc 0, GPU-less).
- Serve tests (venv python): `serve.test_server` - **Ran 186 tests ... OK**;
  `serve.test_priority` - **Ran 80 tests ... OK**.

## Files

- This report only. No source changed: FIX-FIRST 1 is resolved as "no engine allocation to
  make lazy" with the evidence above; there were no nits to take.
