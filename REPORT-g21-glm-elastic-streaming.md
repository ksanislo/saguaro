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

## Step 2 - make it grow with use

(TBD: elastic state under --kv-streaming: the ring laid out in the elastic reservation as a growing region, the
VMM path backing it as the conversation's slots fill, host rows on the existing granule arena, the resolve's
clock clamped to the backed slots.)

## Step 3 - tests

(TBD)

## Files

(TBD)

## Tests run (CPU only, one at a time)

(TBD)

## Manager's GPU list

(TBD)

## Open questions

(TBD)
