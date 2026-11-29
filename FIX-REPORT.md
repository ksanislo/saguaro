# P125w fix report - REVIEW-RESULT.md finding by finding (manager, mortar, RX 9070 XT, test/p125-card3)

One FIX-FIRST finding, no nits listed. The finding's hypothesis (per-granule pinning inside the
read) is false in these logs - the review's own per-chunk reading settles it; what the 40 s really
are is chunk staging volume, and the prompt path's lend rule is fixed so the pool's floor is what
a lone prompt pays, never a chunk too short to amortize the experts it stages.

## FIX-FIRST 1 - "the 262144 20K read took 146.7 s vs 106.4 s at 32768 = 1.38x (floor 1.30). Where do the 40 s go?"

### The per-chunk reading the finding asked for (engine_262144.log vs engine_32768.log)

| | ctx 32768 (first phase) | ctx 262144 (second phase) |
|---|---|---|
| chunks | 11 of 1536 tokens (last 1024) | 22 of 768 tokens (last 256) |
| chunk wall (steady) | 8524-8629 ms | 5976-6383 ms (first 7057) |
| copy lane (steady) | 8390-8434 ms | 5884-6292 ms (first 6982) |
| copies / rate | 6719-7236 at 11.1-14.7 GB/s | 4924-5329 at 15.1-16.1 GB/s |
| ring wait / gaps | 15-20 / 15-20 | 73-135 / 36-57 |
| pcie per chunk | 80.0-100.6 GB (ram 43-56, disk 37-45) | 64.0-93.0 GB (ram 34.5-52.6, disk 29.5-40.4) |
| experts staged per chunk | 7204-9074 | 5770-8405 |
| **pcie per token** | **~60 MB (974 GB / 16,384)** | **~107 MB (1,753 GB / 16,384)** |
| the 16,384-token body | 95,958 ms = 5.86 ms/tok, 171 tok/s | 135,876 ms = 8.29 ms/tok, 121 tok/s |

**Where the 40 s are:** prefill alone is the whole gap - 135.9 s against 96.0 s, +39.9 s - and
prefill time rides the copy lane, which moves 1.77x the PCIe bytes per token at 262144. The reason
is the chunk size: every chunk stages about the same set of experts (~7000: 768 tokens x 11 routes
a layer already covers a layer's routing, and the 15-18-slot VRAM pool keeps only ~540 resident),
so halving the chunk near-doubles the per-token staging - 22 chunks x ~80 GB against 11 x ~89 GB.
The card's own numbers for the same card: 768-token chunks cost 8.29 ms a token, 1536-token chunks
5.86. Everything else is small change: the first chunk's warm (7057 ms against the 6.2 s steady,
its hipBLASLt tuning line and the arena's first backing) ~0.9 s, the ring waits (~115 against ~17
a chunk) ~2 s at most, decode 188.76 against 173.80 ms a token over 24 tokens = +0.36 s.

### Is it the per-growth pinning inside the read? No - there is no pinning inside the read

- `grep -c "grew with use" engine_262144.log` = 2, both `glm kv: CUDA0 latent cache grew with use:
  0 -> 1408 MiB pinned, ceiling 2.95 GB`, at engine_262144.log:46 (the warm-up request) and :63 -
  between `glm slots: nothing kept continues this 17050-token prompt` (:62) and `chunk 1/22` (:64).
  Nothing prints during the 22 chunks.
- Growing ahead of the read is already what the code does (P125g): `prefill_begin` calls
  `kv_pin(m->kv_, v.pos + n)` for the whole prompt before the first chunk and before lending the
  pool's tail (src/core/glm_prefill.cu:4477-4482) - one `ensure()` per layer's slab covers the
  whole read span, so the whole read costs 11 hipHostRegister calls, not one per granule per chunk;
  the per-chunk `kv_pin` in `prefill_half` repeats it as a refusal backstop only (inside an already
  pinned granule it is quiet). The 17,050-token prompt writes ~17.5 MB per layer of the 128 MiB
  first granule - one step, ahead of the read, in the biggest steps the arena has.
- Pinning bytes, for the record: 1408 MiB for a read that uses 187 MiB. Bigger granules (the
  finding's other half) would pin the whole 2816 MiB slab instead, taking that much more from the
  ~24 GB of page cache the read's ~770 GB of disk lane streams through, and buy nothing - there
  are zero registrations to amortize inside the read. The 128 MiB default (P125g's merged number)
  stays; `SAGUARO_GLM_KV_PIN_GRANULE_MB` (64..256) is the lever, unturned.

### Why 768-token chunks, and what this round changes (705801fdd)

The chunk is the largest the expert pool can lend while the prompt runs. engine_262144.log: the
pool is 7.09 GB at 15 slots a layer ("the pool (15 slots/layer) cannot lend 2211 MB", :14), and
the prompt borrows 847 MB = **two slot columns** (~424-473 MB each: activations 586, scratch 96,
staging 149, prestage 0) - which picks exactly 768 on the 256 grid. At 32768 the pool is 7.28 GB
and the borrow 1430 MB = three columns, which picks 1536. The pool's floor (a route's experts and
the spares) leaves exactly per - floor columns; at per = 15 that is 2, so 768 is the floor cap of
this run's VRAM budget at the load - the budget difference is the context's own state
("state/KV (262144 ctx) 0.92" against "(32768 ctx) 0.62"), identical pre-branch (batch 2 also ran
22 chunks of 768, at 11.17 ms/tok - 8.29 is already the branch's +29% win from the freed pin going
into the RAM tier, 65.84 -> 68.69 GB).

The cliff family behind it is what this commit fixes. A pool one slot OVER its keep could lend one
column, and the trims then cut the chunk to 256..512 tokens - the same staging cost, worse per
token, and the keep+1 case was a landmine sitting on the very lever this ratio needs (below). Now:
`glmfast::prompt_lend_keep` (src/core/glm_memory.hpp) widens `lend_keep_floor` - the prompt's keep
drops to the pool's floor whenever the keep affords no chunk of `kPromptAmortChunk` = 1536 tokens
(the amortize size these two phases measure: 5.86 against 8.29 ms/tok) or can lend nothing (the
old case, answered exactly as before). `prefill_setup` picks its chunk against the same deepened
keep (a new `PrefillState::keep_slots`, chosen before the chunk and printed when it moves), and
`fast_setup`'s lend carries it through `prefill_keep_slots()` - before `lend_of`'s one-way trims,
which could not undo a shallow-first choice. What a prompt leaves in the main slots is never below
what the pool's own sizing needs (`need`/`fl` hold n_exp_used + kSpares + the tail in every layer),
a prompt runs alone, and the tail returns when it ends.

`tests/glm_memory_test.cpp`: `check_prompt_lend_keep` - the zero-lend cases answer exactly as
`lend_keep_floor` did; 16/15/13 at chunks 768, 512, 0 deepens to 13; at 1536 it does not; a keep
at or under the floor is never deepened past it.

### What the next card run decides

- Pinned at the load, the branch's own bar: **met** - `ctx 32768: pinned latent cache at the load:
  0 MiB`, `ctx 262144: ... 0 MiB`, `pinned latent cache grows with use: 0 MiB of pinned RAM at
  start, up to 2.95 GB`, pin_32768 = pin_262144 = 0.
- The ratio: 1.38x on this run's pool budget is 22 chunks of 768, and nothing the pinned cache
  owns can move it - the prompt path already lends to the pool's floor there (batch 2's fix), and
  1024-token chunks need a third column. That column is the load's VRAM budget: the engine says so
  itself ("a smaller SAGUARO_GLM_RESERVE_MB leaves it more"); the run finished with 386 MiB free
  against the 512 MiB reserve and its warning raises the next start's late keep 160 -> 288 MiB,
  which pushes the pool the WRONG way unless the reserve is lowered. One column more (per = 16)
  plus this commit's rule = three to four columns = 1536-2048-token chunks = the 262144 read back
  into the ~100 s class, ratio ~1.05; without this commit, per = 16 would have lent exactly one
  column and run 256..512-token chunks - worse than today. The card owes that config decision
  (it also owes the per = 14 case the same protection, which this rule now gives: two columns
  from the floor, not a refusal).
- The 1.30 floor itself was 1.79x pre-branch, 12.43x with the batch-2 cliff, 1.38x here: the
  branch moved it 1.79 -> 1.38 and this round removed the last engine-side landmine on the rest;
  the final 0.08 is the reserve/budget line above, measurable only on the card.

## Not changed, with the reason

- The 128 MiB granule default: registrations inside the read are zero (above); bigger granules only
  pin more of the page cache the read's disk lane needs. `SAGUARO_GLM_KV_PIN_GRANULE_MB` stands.
- The pool's slot count and the VRAM reserve: the card's per-run budget, not engine tuning; the
  fix makes the budget's next slot productive instead of cliffed.
- `serve/qfn_engine.py`, `engines/qfn/serve/server.py`, the extractor: untouched - GLM-only fix;
  no QFN name moved, so no hip_compat mapping was needed either.
- The grow-ahead itself (P125g's whole-read `kv_pin` at `prefill_begin`): already exactly what the
  finding asks for, and the log shows it - no change to make, only the numbers above.

## Verification, one module at a time, no server and no GPU touched

- `scratch/build-p125w-r3` (NEW dir, `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, nvcc): `ninja maya` 131/131, saguaro-glm
  linked. The only warnings from a file this fix touched are `glm_fast_path.cu`'s pre-existing pair
  (`w_rq` used before set, now 5408/5409; unused `g`, now 10315) - the same ones the r2 build
  logged at 5397/10303, shifted by the lines this fix adds.
- `glm_memory_test` - passed ("GLM memory policy checks passed (CPU only)"), exit 0, including the
  new `check_prompt_lend_keep`.
- `granule_arena_test` - 50 checks passed, exit 0.
- `tools.test_hip_compat` - 5 OK.
- `tools/hip_syntax_check.py --arch gfx1201 src/core/glm_fast_path.cu` cannot run on this box:
  `FileNotFoundError: /opt/rocm/llvm/bin/clang++ not found` - no ROCm here; the gfx1201
  `-fsyntax-only` pass stays owed on the card (the fix adds no CUDA/HIP API name at all - integer
  slot arithmetic, one PrefillState member, one accessor).
