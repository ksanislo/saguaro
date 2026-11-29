# FIX-REPORT — G6 GLM elastic-defaults, fix round (review: REVIEW-RESULT.md, card-mortar-c5, 2026-11-29)

One finding (FIX-FIRST 1) plus its log-line ask. Commit: `glm prefill: the read sizes the KV staging and the score
rows, not --max-context (card FIX-FIRST)`.

## FIX-FIRST 1 — a 1M ceiling makes the 20K read 12.0x (1271.2 s vs 99.6 s); fixed

**What the 1M ceiling changes during a 20K read.** The review's 1M-phase engine log was overwritten by the 262K run
that followed, so the comparison is from the surviving logs and the code. The 1M run printed no `glm prefill: ...
chunk ...` line at all: at that ceiling `prefill_setup`'s chunk chooser priced no fitting chunk and retired the
prompt path ("the expert pool ... can lend no prompt chunk - token by token"). The read's shape confirms it:
serve.log ticks every ~16 tokens steadily (the batched path ticks at chunk boundaries — the 32768 run's log sits at
15,360 for ten seconds at a time), and `glm stat` reads `prompt 75.0 ms/tok` vs `5.9 ms/tok` at 32768 = 12.7x.

The two ceiling-sized items in the chunk layout (`chunk_bytes`, src/core/glm_prefill.cu:1580-1605, priced by
`prefill_setup`'s `choose` against what the expert pool's tail can lend — 1430 MB at 32768):

1. **the staging copy of one DSA layer's latent rows** (`kv_stage = kv_stage_bytes_`, the whole context:
   ctx x row_bytes ≈ 1.07 GB at 1048576 — 1/11 of the "up to 11.81 GB" latent cache, one layer at a time);
2. **one sub-batch's indexer score grid**: `carve_dsa` sized the score rows `T x max_pools` with
   `max_pools = max_ctx / idx_kpool = 262144` — 268 MB for one 256-row sub-batch.

Activations + weight scratch + expert staging (≈430 MB at 32768, where T=1536 was chosen) plus 1.07 GB plus 268 MB
left no T on the grid — not the 64-token floor — so the batched path died at the load and every prompt, even a
20K one, read token by token. A 1M read at this ceiling also cannot grow the pinned host arena to 11.81 GB:
P125g's `GranuleArena` registers granules as positions are written (`kv_pin` pins the prefix `end_pos` + slack),
pinned is 0 MiB at the load (the run's own line), and a 20K read pins ~0.2 GB at any ceiling; the "up to 11.81 GB"
is a promise, not a reservation, so the page-cache theory does not fire. The third candidate, a reservation, is
real but small: the static state's `dsa_pool_` (idx_key x max_pools a layer) shows as `state/KV` 0.62 GB (32768)
→ 0.92 (262144) → ~2.0 (1M), the 656→549 pool rows and the decode 167.8→192.3 ms/tok (1.15x, under the 1.30
floor) — see "not changed" below.

**The fix: the layout follows what the conversation writes**, the rule the decode's score rows already follow
(rows H and J, src/core/glm_memory.hpp:215-229):

1. *Score rows follow the read* — `carve_dsa` / `mixer_sub` / `chunk_bytes` / `prefill_bytes_for` take the score
   rows' pool capacity instead of `max_pools` (src/core/glm_prefill.cu:233-249, 358-370, 1580-1605);
   `prefill_carve` sets `S->score_pools` to the read's own end (`(end + kpool - 1) / kpool`, capped by
   `max_pools`) and the runtime carve uses it (:1661-1683, :2752). `dsa_score` names no pool past
   `(pt + tn) / kpool`, and every sub-batch of the read ends at or before the end the carve was given
   (`prefill_begin` carves once with `pos_ + n`, :4521), so the kernels touch exactly the same bytes; a 20K read's
   score buffer at any ceiling is ~5 MB instead of 268 MB.
2. *Staging and scores priced by the conversation, not the ceiling, at the load* — new
   `kPrefillPricePositions = 32768` (src/core/glm_memory.hpp:230-242). `prefill_bytes_for`'s SIZE_MAX default,
   `prefill_carve`'s end-less (bind) layout, and the split search's `glm_prefill_lend_bytes` all price one
   layer's staging and one sub-batch's scores at 32768 positions (src/core/glm_prefill.cu:1620-1633, 1636-1650,
   1663-1672); `S->price_pools` (:1165-1168) prices the score grid alike. Contexts up to 32768 — today's
   defaults, the 32768 and 262144 card phases included — price exactly what they always did; a read that writes
   past the price grows the layout to its own end, per request, through the same `prefill_carve` that clamps
   it today (`--prefill N`'s load-time halving keeps its full-ceiling guarantee untouched).
3. *A read past what the pool's tail can stage takes the token path, not an error* — when the Trun halving loop
   hits its 256-token floor, `prefill_begin` now returns false **with no error** (the caller's convention for
   "no prompt path": `prefill_begin` false + empty err already sends the token path, as a card without MMQ
   kernels does) and logs one line naming the stage GB, the pool count, and the bytes the pool lends
   (src/core/glm_prefill.cu:4508-4530, 4551-4557). Today that branch was an unreachable dead end except under
   overrides; with the priced layout it is the long-conversation case, and failing the request there — rather
   than serving it slowly, as no-prompt-path cards always have — would be the regression.
4. *The log lines the review asked for*: every chunk line ends with
   `| read cache: stage MB, scores X of Y pools, pinned GB` — the per-chunk sizes of the two grown-or-ceiling
   buffers and the pinned latent cache's **current** bytes (`KvStream::pinned_now`, so a card run shows any
   growth), and the setup line ends with `read caches priced to N positions: one layer stages MB, a sub-batch
   scores MB of up to P of Q pools` (src/core/glm_prefill.cu:1494-1512, 4331-4345). A ceiling-sized price or a
   growing pinned arena is now visible per chunk, which is what the lost 1M log could not show.

## Not changed, on purpose

- **The pinned latent arena** (`GranuleArena`, P125g): already follows what the conversation writes — pin
  prefixes at each read's position, give-back on reset/park/end; the card run's own numbers (0 MiB at the load,
  the lazy line) show it. Nothing to fix.
- **The static state's context-sized caches** (`dsa_pool_ = idx_key x max_pools` a DSA layer, the `state/KV`
  0.62→0.92→~2.0 GB): CUDA already backs these as written — that is the elastic default this branch shipped.
  On HIP there is no VMM to grow them, and the measured cost (pool rows 656→549, decode 1.15x, reads 0.79x at
  262144) is under the 1.30 floor; making the static arena growable would re-stride every kernel's state
  offsets for a tier-layout change the finding does not require. A card run should still watch the new
  `state/KV` figure at 1M — it is the remaining ceiling-sized VRAM on HIP.
- **Nits**: the review lists none beyond the finding and its log-line ask (the log-line ask is item 4 above).

## Gate for the next card run

Same two phases (`--kv-streaming on`, `--prefill auto`, 20K read at 32768 and 1048576). At 1048576 the load must
print a `chunks of N tokens` line (no more "can lend no prompt chunk"), its setup line's priced-cache section must
match the 32768 line's, and the read must be **<= 1.30x** the 32768 one (expected near parity: 262144 read at
0.79x with a 0.3 GB larger state/KV, and the chunk price at 1M is now the same as at 32768). The per-chunk
`read cache:` fields should show stage/score/pinned at the 20K-read's own sizes in both phases — pinned ~0.2 GB
by the read's end, stage ~20 MB, scores ~5K of 262144 pools — and the token-path fallback line may appear only
for reads that really write near the staged ceiling, with the bytes it asked for named.

## Build and tests (this round)

- **CUDA sm_75, new dir `scratch/build-g6-glm2`** (Ninja, Release, `MAYA_ENABLE_CUDA=ON`,
  `CMAKE_CUDA_ARCHITECTURES=75`, `MAYA_NATIVE_EXPERTS=ON`, `MAYA_BUILD_TESTS=ON`, nvcc 13.1.115, ggml at the
  pinned `3cf03257f` via `FETCHCONTENT_SOURCE_DIR_MAYA_LLAMACPP=scratch/llama.cpp-pinned`): **479/479,
  `saguaro-glm` links**, zero warnings from the touched files. One honest operational note: an earlier configure
  into a half-created cache silently left the CUDA per-config flags empty (`-O3 -DNDEBUG` missing), which changed
  codegen and broke several test links on driver symbols; a fresh one-shot configure fixed it — environment, not
  this branch's code. Logs: `scratch/cmake-configure-g6-glm2.log`, `scratch/build-g6-glm2.log`.
- **HIP syntax check**: `tools/hip_syntax_check.py --rocm ../toolchains/rocm-7.1-syntax --ggml
  ../toolchains/llama.cpp-3cf03257 -j 4 src/core/glm_prefill.cu src/core/glm_model.cu src/core/glm_multi.cu` —
  **3 of 3 HIP compiles clean for gfx1201** (the changed prefill path included; the HIP `mixer_sub` branch keeps
  `kSub` and its score sizing follows the same fields).
- **Tests, one module at a time** (same named set as the REPORT round):
  `glm_memory_test` (policy checks OK), `granule_arena_test` (46 checks OK), `env_switch_test` (all cases OK),
  `glm_split_devices_test` (OK), `split_groups_test` (ok) — the last four from `scratch/build-g6-glm2`, built by
  name (`granule_arena_test` is EXCLUDE_FROM_ALL) — `python -m unittest serve.test_server` (186 tests OK) and
  `serve.test_priority` (80 tests OK).
- No server started, no GPU touched, per the plan.
