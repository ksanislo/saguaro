# FIX-REPORT — G6 GLM elastic-defaults, card batch 8 round (card-mortar-c8, 2026-11-29)

Fixes CARD-RESULT-batch8.md (FIX-FIRST) and answers the standing REVIEW-RESULT.md finding by
finding. Engine fix: `glm: the pooled indexer keys follow the conversation, not --max-context
(card batch 8)` (4862eea97); comment nit: `serve: GLM's context choices reach 1M now` (bca7c296c).

## FIX-FIRST 1 — a 1M ceiling makes the 20K read 1.46x (chunk 1536 -> 1024): FIXED

**The mechanism, one step deeper than batch 5's.** The batch-5 fix (7106bd8cc) made the *prompt
chunk* price its KV staging and score rows from the read, not the ceiling - but both of those
regions ride in the static state arena, and the arena still sizes them - `score_rows` and, the
one left, `dsa_pool_` (the pooled indexer keys, one row per completed pool a DSA layer) - from
`--max-context`. At 1048576 the pool rows are ~130 MB a layer: ~1.4 GB on a Maya-L, reserved at
the load and taken straight off the expert pool. The prompt path therefore met a smaller pool
and a smaller lendable tail: 1024-token chunks instead of 1536, 16 PCIe expert passes instead
of 11, 151.3 s against 103.4 s (batch 8's own numbers). The keep-clamp that saved the 262144
phase had nothing left to give.

**The fix.** The static path now does what the elastic layout already does - back the pool rows
as they are written - through a side arena per part (`pool_base()`): `kPoolCachePositions`
(32768 positions' pools) at the load, `glm_pool_rows_grow` doubling toward `max_pools` as a
conversation passes them. Every path that can name a new pool row reserves first: the token
step and the batched rows (`rows_reserve`), the prompt read (`prefill_begin`), the prompt
window and its NextN cache/draft rows, the verify pipeline, slot loads, and both MTP-window
row groups. Contexts up to the common default allocate exactly the old amount (the start is
32768 pools); growth copies on the stream behind the writes already in flight and frees the old
arena only after cudaFree's implicit device sync - the contract P125i's score rows live under.
Same kernels, same answers: only when the rows get reserved moves.

**Gates.** CUDA sm_75 `saguaro-glm` links clean; `tools/hip_syntax_check.py` re-runs 8 of 8
clean for gfx1201 (the eight touched translation units); glm_memory_test (new `check_pool_cache`
section), granule_arena_test, env_switch_test, glm_split_devices_test and split_groups_test all
pass, run one at a time; serve.test_server 186 OK, serve.test_priority 80 OK. No server started,
no GPU touched, per the plan.

**Card gate for the rerun.** The batch-8 pair: same config, `CTXS="32768 1048576"`, one fresh
20K read per phase. Pass = ratio <= 1.30 **and** the same `chunks of N tokens` count in both
phases (expect 11 of 1536 again at 1M - the engine now lends the same tail at every ceiling).
And keep REVIEW-RESULT's addition on the list: run a long read (past 32768 positions) at 1M -
the pool rows must now grow mid-conversation, and the per-chunk `read cache:` fields plus the
new `glm pool: CUDA%d the pooled indexer keys grow N -> M pools a layer` line are there to show
it. One growth line per doubling is healthy; one per token is not.

## Review findings (REVIEW-RESULT.md), one by one

- **Medium 1 - neither behaviour change has an automated test: PARTLY FIXED.** The flip's word
  reading now lives in `glm_memory.hpp` (`glm_env_default_on` / `glm_env_explicit_on`) where a
  CPU test can reach it, and `glm_memory_test` checks it for every word (`=on/Yes/true` ON,
  `0/""/off/no` OFF, unset ON for CUDA, quiet for HIP) plus the pool-cache start/grow arithmetic.
  Not covered: the split search's pricing end to end (it needs a packed tree) - carried.
- **Low 2 - `SAGUARO_GLM_ELASTIC=on` meant OFF: FIXED.** Both gates read the house words now;
  the HIP gate asks for an explicit ON, so `=on` says so instead of going quiet. Tests above.
- **Low 3 - split search prices elastic where a no-VMM load falls back to static: UNCHANGED.**
  Theoretical (sm_75-and-newer drivers have VMM), as the review says. Worth noting this round
  narrows the gap anyway: the static fallback now starts at the price grid's pool rows rather
  than the ceiling's whole, which is much closer to what the elastic estimate reserves.
- **Low 4 - the dashboard mirror gives Maya-Metal configs the 1M menu: UNCHANGED.** Deciding it
  needs maya-metal's real reach measured (REPORT open question 2); the GLM slider's
  `tested: 262144` already tells the honest story meanwhile. Deliberately deferred, not missed.
- **Low 5 - stale comment + inaccurate nit-closure: FIXED.** The `test_models.py` comment says
  1M now (bca7c296c), and this report answers every finding of the review it closes instead of
  claiming none were left.
- **Nit 6 - the split fallback line attributed the wrong part: FIXED.** The no-prompt-path line
  now names the first part whose layout stopped fitting, with that part's stage GB, pool count
  and lend bytes.
- **Nit 7 - `glm_prefill_lend_bytes` capped the stage at the FP16 row size: FIXED.** The cap
  uses the stream's real row bytes (the INT8 record when `SAGUARO_GLM_KV_INT8` is on), matching
  the setup line.
