# P125w fix report - REVIEW-RESULT.md finding by finding (manager, mortar, RX 9070 XT, test/p125-card2)

One FIX-FIRST finding, no nits listed. The finding's own conditional ("if it is the growth path")
came out false; what it uncovered is an engine-side cliff behind it, which is fixed.

## FIX-FIRST 1 - "the 262144 20K read took 12.43x the 32768 one (floor 1.30; before: 1.79x)"

### The numbers the finding asked for (both engine logs' prefill lines)

| | ctx 32768, this run | ctx 262144, this run | ctx 262144, 13:05 (pre-branch) |
|---|---|---|---|
| prompt path | 11 chunks of 1536 tokens | **none** - "the pool (14 slots/layer) cannot lend 846 MB - token by token" | 22 chunks of 768 tokens |
| per-chunk wall / copy lane | 9931-10754 ms / 9739-10564 ms | no chunk line printed | 6149 ms (256 tok) / 6109 ms; 8029 / 7936 (664 tok) |
| copies and rate | 7790-8508 copies at 6.7-6.8 GB/s | - | 5229-6612 at 6.7 GB/s |
| ring wait / gaps | 13-14 / 11-12 | - | 7-9 / 8-9 |
| pcie per chunk | 52.47-57.43 GB (ram 12.54-13.63, disk 39.31-44.79) | - | 35.19-44.01 GB (ram 4.44-8.15, disk 30.75-35.86) |
| prompt ms per token | 6.77 (16384 tok in 110855 ms); `glm stat: prompt 7.0 ms/tok` | **89.2** (`glm stat: prompt 89.2 ms/tok`; 17050 tok in 1521.1 s) | 11.17 (16384 tok in 182986 ms); `prompt 11.2 ms/tok` |
| expert pool / RAM tier (the `glm stat` totals; this run's two phases also print them at the load) | 656 slots (15-21) / 68.28 GB, 6153 slots | 626 slots (14-21) / 69.59 GB, 6271 slots | 654 slots / 65.84 GB, 5933 slots |
| the card test's wall | 123.01 s | 1528.62 s | 195.77 s |

**Slower in the engine, not in disk reads.** The 262144 log has no prefill chunk line at all, so
its copy lane, pcie split and ring wait were never measured - the batched prompt path was destroyed
at the load and the 17050-token prompt ran token by token at 89.2 ms a token, 13.2x the 32768
phase's 6.77. Two more engine-side tells of that path: `glm kv: KV streaming: 99.95% of 90613435
block reads hit VRAM` for a 17050-token prompt against 141009 block reads for the same prompt
chunked pre-branch (642x more block reads - every token re-walks the context), and a `prompt`
STAT term of 89.2 against the pre-branch 11.2.

The disk lane is not the gap, and improved where the branch aimed at it:

| decode `glm stat` | disk reads/tok | waits/tok | disk ms/tok | ram fetches/tok |
|---|---|---|---|---|
| 32768, this run | 57.00 | 30.17 | 89.42 | 0.42 |
| 262144, this run | 61.35 | 28.70 | **96.43** | 2.62 |
| 262144, 13:05 (2813 MiB pinned at the load) | 66.67 | 31.88 | **103.10** | 0.46 |
| 32768, 13:05 | 54.08 | 29.46 | 84.82 | 0.54 |

### Is the growth path doing per-chunk work inside the read? No - the growth is ahead of it

`grep -c "grew with use" engine_262144.log` = 2, both `glm kv: CUDA0 latent cache grew with use:
0 -> 1408 MiB pinned, ceiling 2.95 GB`, at engine_262144.log:46 and :59. :46 sits before the
warm-up request; :59 sits between `glm slots: nothing kept continues this 17050-token prompt` and
`reading the prompt: 8 of 17,050 tokens, 1 s so far`. Nothing prints during the 1520 s read: the
whole cache the prompt needs is inside the first granule of each layer's slab, so the 11
registrations happen once, before the first token, and every call inside a granule stays quiet
(the step line is what makes that visible - it was added for exactly this question).

Observation, not changed: the granule is coarse relative to what a conversation writes. The
default granule is 128 MiB (`kv_pin_granule`, src/core/glm_model.cu:943-949) and the arena is one
256 MiB slab per DSA layer (262144 positions x 1024 B, 11 layers = 2816 MiB = the printed 2.95 GB
ceiling), so the first pin costs half of every layer's slab, 11 x 128 MiB = 1408 MiB, while the
17050-token prompt writes 17 MiB a layer (187 MiB of it): 7.5x over-pinned - and still only half
of the pre-branch eager pin (2813 MiB). `SAGUARO_GLM_KV_PIN_GRANULE_MB=64` halves the step to
704 MiB; 128 MiB is P125g's merged default (ref/REPORT-p125c-glm-mem.md row M) and the finding's
condition - work inside the read - is false, so the default stays.

### The pinned-at-load lines for both contexts - the branch's own bar: met

```
ctx 32768:  pinned latent cache at the load: 0 MiB
ctx 262144: pinned latent cache at the load: 0 MiB
ctx 262144: pinned latent cache grows with use: 0 MiB of pinned RAM at start, up to 2.95 GB
glm pack: CUDA0 KV streaming: the host-pointer attribute is refused here, but a registered page
          answers with its own address: the latent cache grows with use
```

`pin_32768` and `pin_262144` are both `0` (pre-branch: 2813 MiB at 262144 against 0 at 32768). The
RAM tier also took the freed pin exactly as intended: 65.84 GB / 5933 slots became 69.59 GB / 6271.

### What actually made it 12.43x, and the fix (29c3da43f)

`glm prefill: CUDA0 the pool (14 slots/layer) cannot lend 846 MB - token by token`
(src/core/glm_fast_path.cu:1722). `per` (the pool's slots a layer) landed exactly on `pool_keep`'s
14 - a route's experts, the spares and the 2 for the token that lands as the loan is handed back -
so `k_max` was 0, both trims were skipped (`k_max > 0` guards), and `prefill_destroy()` took the
batched prompt path away. One slot of VRAM pool decided 8x. That is why the same context ran
768-token chunks at 11.2 ms/token at 13:05 and token by token at 89.2 at 19:11.

Why 14 and not 15 is this card's per-run budget, not the branch: the ctx 32768 phase of the same
run never reaches this branch's code at all (engine_32768.log has no `KV streaming`/`glm kv`
line - every position is resident, no host arena exists) and its pool moved anyway, 681 -> 656
slots with its wall at 109.26 -> 123.01 s. The pool's budget terms are learned per run (the run
reports keeping 288 MiB free beside the reserve at 32768, 320 MiB at 262144). What the branch
changed at 262144 is the pinning - and it moved in the right direction (0 MiB at the load, +338
RAM-tier slots, a decode disk lane 6.5% faster than pre-branch).

The fix stops the cliff. `glmfast::lend_keep_floor(per, keep, floor_slots)`
(src/core/glm_memory.hpp) drops the keep to its own floor - `n_exp_used + kSpares`, what a prompt
alone leaves the resident cache and `pool_keep`'s own clamp - **only when `per <= keep`**, i.e.
only for a pool that can otherwise lend zero slots; a pool with a slot to spare keeps `keep` and
behaves exactly as before. The refusal bound moves to that same keep, and the main segments still
hold the floor the pool's sizing needs (`need = n_exp_used + kSpares + k_extra`, and
`nsl[il] - k_extra` beside the tail), so what a prompt borrows still comes back when it ends. At
mortar's 262144 pool two slots cover the 846 MB borrow whole (~496 MB a slot: 6.94 GB over 14
slots a layer), so its 768-token chunk survives untouched and the read goes back to the
chunked-path class - the pre-branch 11.2 ms/token, not the 89.2.

`tests/glm_memory_test.cpp` gained `check_lend_keep_floor`: the card's 14/14/12 -> 12, a pool a
slot larger -> 14 unchanged, a complete pool -> 14, a keep already at the floor and one under it
-> unchanged.

### What the next card run decides, said honestly

The pinning bar passes here. The **ratio** bar (1.30) was already missed pre-branch (1.79x) and
this fix does not promise it: with the prompt path back, the expected ratio is the chunked class,
~1.6-1.9x, because at ctx 262144 the prompt chunk is inherently smaller - that context's state/KV
costs 0.30 GB more VRAM (`state/KV (262144 ctx) 0.92` against `(32768 ctx) 0.62`), so the pool is
a slot shorter and the chunk 768 against 1536. Closing the rest is a VRAM/chunk question for the
card run (a smaller `--vram-reserve-mib` / `SAGUARO_GLM_RESERVE_MB`, or
`SAGUARO_GLM_KV_PIN_GRANULE_MB=64` to halve what the conversation pins out of the page cache),
not something measurable from this box, which has no AMD GPU.

## "Build saguaro-glm for CUDA sm_75 in a NEW dir under scratch/ + a HIP syntax check" - done

* New dir: `scratch/build-p125w-r2` (`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, with `CMAKE_CUDA_COMPILER` pointed at this
  box's nvcc, then `ninja maya`): 131/131, saguaro-glm linked. The only warnings from a file this report's fix touched are that file's pre-existing
  pair, `glm_fast_path.cu(5397)` (`w_rq` used before its value is set) and `(10303)` (unused `g`) -
  the same two the previous build logged at 5382/10288, shifted by the lines this fix added.
* `tools/hip_syntax_check.py --arch gfx1201 src/core/glm_fast_path.cu` cannot run on this box:
  `FileNotFoundError: /opt/rocm/llvm/bin/clang++ not found` - no ROCm install and no
  `SAGUARO_HIP_SYNTAX_ROCM` copy here, so the gfx1201 `-fsyntax-only` pass is still owed on the
  card. `tools.test_hip_compat` ran: **5 OK**; the fix adds no CUDA/HIP API name at all (integer
  slot arithmetic and one header helper), so nothing new needs a hip_compat mapping.

## Verification, one module at a time, no server and no GPU touched

* `scratch/build-p125w-r2/glm_memory_test` - passed ("GLM memory policy checks passed (CPU only)"),
  exit 0, including the new `check_lend_keep_floor`.
* `scratch/build-p125w-r2/granule_arena_test` - **50 checks passed**, exit 0 (the plan's unit test
  for the arena and the lazy gate).
* `tools.test_hip_compat` - **5 OK**.
* `ninja -C scratch/build-p125w-r2 maya` - clean after the final source edits.
* `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and the extractor: untouched - this fix is
  GLM fast-path sizing only. Files changed: `src/core/glm_memory.hpp`,
  `src/core/glm_fast_path.cu`, `tests/glm_memory_test.cpp` (29c3da43f), plus this report.

## Not changed, with the reason

* The 128 MiB granule default and the 1408 MiB first step: P125g's merged number, chosen in the
  memory report; the finding's condition (growth inside the read) is false, so it is reported with
  its `SAGUARO_GLM_KV_PIN_GRANULE_MB=64` lever instead of being halved unasked.
* The pool's slot count itself (14 vs 15 at ctx 262144): that is the card's per-run VRAM budget,
  which the branch does not move and the 32768 phase shows moving on its own. The fix removes the
  8x cliff hanging off it rather than re-tuning the budget.
* The ratio floor of 1.30: the card run's to measure, and pre-branch it was 1.79x - the
  pinning fix this plan asked for is what the log confirms, and the cliff fix removes the 12.43x.
