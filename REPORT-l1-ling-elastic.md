# L1 - elastic K/V for Ling: growable context reservations, give-way expert pool, elastic YaRN

Branch `saguaro/q1-l1-ling-elastic`, cut from the L0 round-2 HEAD (`79c236a23`,
REVIEW-RESULT MERGE). The change is one commit: `15b39b6f8`. Plan:
`PLAN-l1-ling-elastic.md`.

## What changed and why

Ling charged `--ctx` up front: the MLA latent caches were static `ctx x` allocations
(`ling_model.cu`'s old per-layer `lat` / `k_pe` mallocs), so a 1M start paid
~1.15 GiB per MLA layer (672 B/token with `--kv q8`) before the first token -
against the house rule that a context not in use costs nothing. What landed instead:

- **One elastic reservation a GPU** (`kv_reserve_gpu`): every MLA layer's lat and
  k_pe caches (the drafter block's included) become regions of a single reservation
  sized for the whole `--ctx`, backed by pages as conversations walk through them.
  `kv_back_gpu` backs the pages of a token span; `kv_conv_advance` is the entry
  point every row-writing call runs first - `step` and `prefill` (so the windowed
  decode and the MTP drafter, which go through them, are covered), and the restore
  path with the snapshot's token count as its floor. A span that cannot be backed
  fails the request (`RouteError`), not the engine.
- **The expert pool gives way** (`pool_give_gpu`): when the context cache needs
  room the pool holds, the layer with the most giveable slots loses its top ones -
  never below `n_used + 2` (a route's experts and two spares) and only in granule
  units; the slot tables follow, the decode graphs are recaptured (n_res is baked
  into their launches), and the request pays nothing beyond the wait.
  `pool_take_back_gpu` hands the space back to the pool when the cache no longer
  reaches into it. A restore point whose rows would land in a hole is refused
  before the snapshot is marked applied - its keep point stays valid.
- **Elastic YaRN past the trained length** (`ling_kernels.cuh` / `ling_kernels.cu`):
  `rope_pair_d` takes an optional device-resident `RopeLevel` (off = bit-identical
  to the old rotation: `theta*1.0` and `cos*1.0f` are exact identities); a
  conversation that crosses `ctx_train` raises its level once (`rope_raise`), which
  re-rotates its stored k_pe rows with `kv_rerotate_yarn_kernel`
  (`R(f*theta) = R(theta*(f-1)) * R(theta)` per pair) and flips the level in device
  memory - CUDA graphs replay the new level without recapture. The factor follows
  QFN's elastic configs (tools/qfn_fit.py): `f = ctx / 262144`, freq_scale 1/f,
  ext_factor 0 -> mscale 1. Restore snapshots record the level and restore it
  (`rope_apply_level`); loading a yarn-rotated snapshot into a start without the
  elastic level is refused rather than read plain.
- **The math lands with a no-card test** (`tests/ling_yarn_test.cpp`, target
  `ling_yarn_test`): the trained level is the identity; the level step on a stored
  row lands on the row the level's own rotation would have stored, per pair, across
  positions 0..1048575, all 32 rope pairs, factors {1, 1.5, 2, 3, 4} and 4000
  random vectors - 24000 comparisons, 0 failures.

## Files

- `src/ling/ling_model.hpp` - the elastic members (`elastic_kv_`, reservation/room
  methods, `rope_level_`, `conv_hi_`, per-GPU `d_rope`), the `Level` enum.
- `src/ling/ling_model.cu` - `kv_reserve_gpu`, `kv_back_gpu`, `kv_conv_advance`,
  `pool_give_gpu`, `pool_take_back_gpu`, `graphs_off`, `rope_raise`,
  `rope_apply_level`, the `load`/`apply` split of restore, the refusal paths, and
  the reservation wired into the constructor (the old static MLA mallocs are gone).
- `src/ling/ling_kernels.cuh` - `struct RopeLevel`, the `rope` parameters,
  `kv_rerotate_yarn` declared.
- `src/ling/ling_kernels.cu` - `rope_pair_d` through the level (both the MLA decode
  and the prefill q-split), `kv_rerotate_yarn_kernel`.
- `tests/ling_yarn_test.cpp` + `CMakeLists.txt` - the new CPU test target.

## What ran / how it was verified (one module at a time; nothing on a card)

CUDA engine build: `cmake -S . -B scratch/l1-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release
-DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75
-DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
`ninja saguaro-ling ling_yarn_test ling_unit_test ling_mv_heads_test
ling_gu_clamp_test` - rc=0, links, no `error:` in the log.

| module | result |
| --- | --- |
| `ling_yarn_test` (new) | ALL PASSED: 24000 checks, 0 failures |
| `ling_unit_test` | ALL ling_unit_test PASSED |
| `ling_mv_heads_test` | 3 checks, 0 failures |
| `ling_gu_clamp_test` | 480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK |
| `tools.test_setup_ling` | Ran 33 tests - OK (skipped=1, Windows-only) |
| `tools.test_ling_fit` | Ran 12 tests - OK |
| `tools.test_docs_new_engines` | Ran 7 tests - OK |
| `serve.test_server` | Ran 197 tests - OK |
| `tools/check_hip_compat.py` | rc=0: every CUDA name and header the HIP build compiles has a mapping, and no inline PTX |

**HIP syntax check - not run here, owed.** `tools/hip_syntax_check.py` needs ROCm's
`llvm/bin/clang++`; this box has no ROCm at all (no `/opt/rocm`, no `hipcc` or
`clang` on PATH), so the check the plan named could not run. The new code is plain
CUDA/HIP-common C++ (double `pow`/`sincos`, FP16 stores, no intrinsics) and
`check_hip_compat.py` is green, but that is not a compiler run: the manager owes

```
python tools/hip_syntax_check.py --rocm <ROCm> --arch gfx1201 \
    src/ling/ling_model.cu src/ling/ling_kernels.cu src/ling/ling_main.cu
```

(and the gfx1100 pass) plus the same for `src/hy4/ds4/ds4_iq_cpu.cpp` as L0 listed.

## Card tests for the manager (beyond L0's list)

1. **Elastic growth end-to-end**: `--ctx` large (>= 1M), read a long prompt, watch
   the `ling elastic:` lines: state/KV backed grows with the walk, and a pool give
   appears when the cache reaches into the pool; answers identical to the same run
   at a small `--ctx` covering the same tokens (the reservation must not move rows).
2. **Restore refusal + keep point**: park a restore point, restore it after the
   pool took back the region it needs (`ling elastic: CUDA%d restore point
   refused: it would land in a hole the expert pool took back (keep the request,
   not the answer)` expected), and confirm the ERR line, the recovery, the
   engine's alive, and the keep point still loadable later. A backing miss on a
   live walk prints `ling elastic: CUDA%d cannot back %d positions for this
   request (the expert pool is at its floor)` and fails only that request.
3. **Crossing the trained length**: a conversation that walks past
   `ctx_train` on an engine built with `--ctx > ctx_train` prints
   `ling elastic: CUDA%d crossed the trained %d positions: %d stored k_pe rows a
   layer re-rotate to the YaRN level (factor %g) and the walk on`; the
   continuation must answer the same as the same conversation run on a start
   where the elastic level is off (below the trained length nothing changes -
   the identity test covers the math, the card covers the wiring through the
   captured graphs).
4. **YaRN kernel vs the CPU test**: run `ling_yarn_test` numbers against
   `kv_rerotate_yarn_kernel` output for a handful of (pos, pair) rows.

## Open questions

1. **Reservation strategy**: this round backs per chunk as the walk advances, with
   `pool_give` only on a miss. An alternative reserves a watermark per conversation
   (fewer gives, more idle VRAM); pick after the card numbers.
2. **Level policy across restore**: a plain snapshot loaded into a yarn-capable
   start stays plain until it crosses (QFN's `rope_level` rides with the cache);
   the reverse (yarn rows into a plain start) is refused here - whether it should
   re-rotate down instead is open.
3. **Granularity**: the give is whole slots at the top of one layer per round;
   `n_used + 2` is a guess at the routing floor. A card run that gives under a
   full pool will say whether the rounds are big enough.
4. **Menu**: `tools/ling_fit.py` still caps Ling contexts at 262144 - raising it
   past the trained length (where the elastic level arms) should wait for the card
   run of item 3.
