# G21 - GLM-5.3: the elastic state also under --kv-streaming (Saguaro 1.2.9)

Worktree `saguaro-q1-g21-glm-elastic-streaming`, branch `saguaro/q1-g21-glm-elastic-streaming`.
Card context: 12-02 batch, RX 9070 XT (Maya-S-v2, test/batch128): G20 made the state elastic on HIP too, but
load_pack still logs `glm elastic: CUDA%d off with --kv-streaming` and keeps the streamed layout static.

## Step 1 - what the streamed layout allocates at the load, per --max-context (HEAD before this card)

`--kv-streaming on` is the config the setup writes (saguaro.py:9129 adds `--kv-resident min(ctx, 32768)`;
src/program/generate.cpp:5738-5747 turns `on` into `SAGUARO_GLM_KV_RESIDENT=32768` when no window is given);
`kv_resident_cells` (src/core/glm_model.cu:882-889) reads it: the window rounded up to whole pools, 0 when the
context is not longer than it.  With a window `kv_cells` and a context `max_ctx` of `ctx`:

1. **The VRAM ring (the resident slots) - the window's rows, cudaMalloc'd whole at the load.**
   `load_pack` sizes every DSA layer's latent run for `lat_rows = kv_cells` positions instead of `ctx`
   (src/core/glm_model.cu:3826-3831), sums it into `state_bytes_` (:3876) and allocates the whole state with one
   `cudaMalloc` (:3921).  The elastic reservation is refused for streamed parts - the switch
   `if (el_want && kv_cells > 0)` prints "glm elastic: CUDA%d off with --kv-streaming" (:3894-3895) - so the ring
   is physical at the load whether the conversation ever writes one row of it or not: at the setup's 32768-position
   window and an FP16 512-wide latent that is 32 MB a DSA layer (GLM-5.3-Flash: ~a third of a GB per part) before
   a token is read.  The other sequences (SAGUARO_GLM_SEQS) repeat the whole state per slot (static branch of
   `seq_alloc_arenas`, src/core/glm_multi.cu:1081-1092).
2. **The pinned host rows (the authoritative latent cache) - sized for the whole context.**
   `kv_stream_make` (src/core/glm_model.cu:969) computes `layer_bytes = n_blocks * page * row_bytes` with
   `n_blocks = ceil(ctx / page)` (:978) over the whole context and `host_bytes = layer_bytes * #DSA layers`
   (:988-989).  On a device that passes the P125g/P125w gate the arena opens as pure address space (:1003) and a
   granule is `cudaHostRegister`ed only when a position names it (`kv_pin`, :1093) - that half already grows with
   use.  Where the gate refuses (the eager fallback, e.g. Windows' WDDM, whose probe is a flat "no" at :924-943)
   the fallback cudaHostAlloc pins the whole `host_bytes` at the load (:1011): 12 KB a context token across the
   layers, the setup's own line (saguaro.py:142-144: "1.6 GB at 128K").  Every extra sequence gets its own whole-ctx
   stream (src/core/glm_multi.cu:1111-1115).
3. **The residency maps - one int32 per context block per DSA layer.**
   `map_arena` (src/core/glm_model.cu:1021-1026): `page_table` holds `n_blocks` ints (4 bytes per pool of the
   whole context, per streamed layer) plus five ring-sized arrays; small, but ctx-proportional and one cudaMalloc
   per part.
4. **The prompt path's staging copy - one layer's WHOLE context.**
   `kv_stage_bytes_ = n_blocks * page * row_bytes` (:1141) - a whole layer's ctx rows.  It is not allocated at the
   load: `prefill_carve` caps the stage to the read's own end, or to `kPrefillPricePositions` when it prices before
   any read (src/core/glm_prefill.cu:1683-1689).  The start-time pricing however carries the whole ctx
   (`kv_stage = kv_lora * 2 * max_ctx`, src/core/glm_model.cu:1816).

So the two load-time costs that scale with the ceiling are the ring (window rows, physical at the load, 1-2) and
- where the lazy host arena cannot open - the host rows (2); the elastic context machinery (G20's VMM path in
src/core/glm_multi.cu) is what the streamed layout never uses today.

## Step 2 - make it grow with use (committed 7dbeff237)

One reservation carries both. What changed, and why each piece is safe:

1. **The ring is a growing region of the elastic reservation.** `el_create` takes `ring_rows`
   (include/maya/core/glm_model.hpp:964) and `el_layout_impl` (src/core/glm_multi.cu:662-665) lays the latent
   regions out for `lat_rows = ring_rows = kv_resident_cells` rows a layer instead of the whole context, flagged
   (`grow` entries gained a fourth element; `Elastic::Grow::ring/slot_bytes/page`, glm_multi.cu:350-353, set from
   :766-770). The context's latent rows are no longer the reservation's at all: they are `kv_stream_make`'s host
   arena, whose granules have pinned as written since P125g (step 1, item 2 - the "host rows grow with use" half
   was already true where the arena opens; the eager fallback line keeps its old shape).
2. **Backing follows the resolve.** `seq_grow` now sizes every growing region with `el_need_bytes`
   (glm_multi.cu:382-392): plain `bpt x tokens`, and for a ring region at least
   `glmfast::glm_kv_ring_backed(tokens, page, ring_slots, step)` slots (src/core/glm_memory.hpp:434-441) - the
   resolve's own block as the floor (`kGlmKvRingStartSlots == kKvResolveBlock`: one clock sweep step must never
   see a slot twice) and whole `SAGUARO_GLM_ELASTIC_STEP` pages past it (the step moved into `el_step_positions`,
   :371). `seq_reserve_all` / `seq_can_grow` price the same floor, so admission never admits past it.
3. **The clock only claims backed slots.** New ctl int `kKvCtlBacked = 10` in the residency maps
   (include/maya/kernels/kv_stream.hpp:62-69; the u64 counters sit at [4]-[9]). The resolve's sweep clamps
   `n = min(n_slots, ctl[10])` when non-zero (src/kernels/cuda/glm_kv_stream.cu:79-88): the clock evicts inside
   the backed part meanwhile, second chance unchanged; zero reads the whole ring, so the static cudaMalloc'd
   stream, the QSA user and a fresh memset map behave exactly as before. `Glm5Model::kv_ctl_ring(s)`
   (glm_multi.cu:894-915) writes the min backed slot count over the part's ring regions into every map of
   sequence s's stream - at the load (`seq_grow(0, 1)` right after `kv_stream_setup`, src/core/glm_model.cu:3952-
   3960: the floor is mapped and its count told before any kernel can run), at every grow step (:884) and at
   `seq_release` (:977). Ordering: any value a racing resolve can read is a value that was true at some point <=
   the backed count now, so the copy kernel never writes an unbacked slot no matter where the 4-byte copy lands.
4. **The backing outlives the conversation, not the context.** The reset kernel no longer zeroes ctl[10]
   (src/kernels/cuda/kv_stream.cu:181-185) - it is the reservation's, like the elastic state's other context
   caches, and gives back at `seq_release` with the whole context; `kv_stream_make` memsets its fresh arena
   (glm_model.cu:1029) so a new map still starts at "whole ring". `kv_stream_reset_maps` re-says the count
   (:1163-1167) - cheap, and true on whatever path got here.
5. **The gates and the lines.** The `off with --kv-streaming` refusal is gone: `load_pack` (glm_model.cu:3922-3960)
   runs `el_create(..., true, kv_cells)` when both are asked, falls back to the static streamed state naming why,
   and its elastic line says the ring's rows are among the backed-as-written ones; `kv_stream_make` names the
   elastic ring in its own line (:1065-1079). `seq_alloc_arenas` gives the other sequences the same ring layout
   and their own host streams (glm_multi.cu:1141-1153). `glm_plan` prices the streamed-elastic part like the
   other elastic one - fixed rings at the load, ring and pool rows out of the budget (glm_model.cu:1874-1886).
   docs/SETTINGS.md and the 1.2.9 CHANGELOG entry read true.

## Step 3 - tests (committed 7a41c4b36)

`check_kv_ring_backed` (tests/glm_memory_test.cpp:143-170): the floor, one step past it at 65537 positions,
ceil-at-a-step rows (100000 -> 1600), the capacity clamp, a ring below the floor, no ring, degenerate kpool and
step, and a sweep over kpool {1,4,64} x step {256,4096,65536} x pos to 2^20 that no answer may leave below the
pages in use, above the ring, or off a whole step. Green on the CI line; `tools/check_hip_compat.py` green (the
kernel only reads `m.ctl` through names the HIP build already maps).

## Files

- include/maya/kernels/kv_stream.hpp - ctl[10] `kKvCtlBacked`, reset leaves it.
- src/kernels/cuda/glm_kv_stream.cu - the sweep clamp; src/kernels/cuda/kv_stream.cu - the reset keeps ctl[10].
- src/core/glm_memory.hpp - `glm_kv_ring_backed` + the two constants.
- src/core/glm_multi.cu - ring flag in the layout, `el_step_positions`, `el_need_bytes`, `kv_ctl_ring`, grow /
  release / reserve / can_grow / alloc_arenas; include/maya/core/glm_model.hpp - `el_create`'s `ring_rows`,
  `kv_ctl_ring`.
- src/core/glm_model.cu - the load gate and lines, the map memset, `kv_stream_make`'s ring line, the reset
  re-say, `glm_plan`.
- docs/SETTINGS.md, CHANGELOG.md, tests/glm_memory_test.cpp.

## Tests run (CPU only, one at a time)

- `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude tests/glm_memory_test.cpp && scratch run` ->
  "GLM memory policy checks passed (CPU only)" (the CI line from .github/workflows/tests.yml).
- `python tools/check_hip_compat.py` -> green ("every CUDA name ... has a mapping").
- Nothing else, and nothing on a GPU: this machine has no nvcc/hipcc - the .cu changes are compile-by-manager.

## Manager's GPU list

1. Build both flavors (CUDA and the HIP build with `SAGUARO_GLM_HIP_VMM`) - nothing here was compiled.
2. `glm_kv_stream_parity` (src/kernels/glm_kv_stream_parity.cpp) - the resolve kernel changed (its sweep cap;
   its maps' arena is memset before the reset, so the kept ctl[10] reads 0 = whole ring there, as before).
3. 9070 XT, the batch's Maya-S-v2 setup config (`--kv-streaming on`): the load must show `glm elastic: CUDA0 the
   state reserves ... the streamed ring's rows are among them ...` and the `KV streaming: ... elastic VRAM ring`
   line, and no `off with --kv-streaming` anywhere.
4. Same card, a long conversation across the ring's growth: decode past a few ELASTIC_STEPs and watch
   `glm elastic` / stream stats - VRAM held grows in steps, no `could not back context memory`, no fault, output
   parity against `SAGUARO_GLM_ELASTIC=0` (the static streamed path is untouched for it).
5. A second conversation after the first ended (the reset path: ctl[10] survives, the ring stays backed), a
   context switch away and back (seq_release: the ring gives back, the next grow re-tells the maps), and
   SAGUARO_GLM_SEQS=2 streamed on the elastic state (per-sequence streams over one per-sequence ring layout).
6. Memory at 1M streamed + elastic (tools/mem_vs_ctx.py): the declared pin still reads the host ceiling; card
   use now follows the conversation, not window + context.

## Open questions

1. The budget default `whole` for a streamed-elastic part is the static layout's figure at ring rows (glm_model.cu
   ~3941): with `_POOL` on it is the usual 250 MB and pool lending covers the rest, as elsewhere - but no card
   here has watched the lend/unback dance with the ring in the mix; the GPU runs are the first to see it.
2. `glm_plan`'s streamed-elastic branch mirrors the plain elastic one (grow = ring + pool rows priced only when
   no `_KV_GB` and no pool): if a 16 GB split turns out to plan too tall or too short with streaming on, this
   branch - not the sizing math - is where the reading will need adjusting.
3. The host side of the eager fallback (no lazy arena, WDDM) still pins the whole context at the load - the
   plan's "host rows grow with use" is the lazy arena's promise; the fallback's shape was left exactly as P125g
   left it.

