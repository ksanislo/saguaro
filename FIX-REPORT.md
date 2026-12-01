# L1 FIX-REPORT - round 1 (elastic K/V for Ling, review `REVIEW-RESULT.md` of `79c236a2..526d2dd3`)

Finding -> what changed, which commit, how it was checked. The review's verdict was FIX-FIRST on three
blockers, three mediums and five nits; all eleven landed (the two the review itself called harmless-as-shipped -
finding 4's mirror over-refusal and finding 7's record-keeping - landed as documented decisions, said below).
The record this one replaces is `0c0350a5f:FIX-REPORT.md` (the L0 round-1 report, part of the L0 story like
`FIX-REPORT-u84b.md`, which is left exactly as it is); `REVIEW-RESULT.md` is that round's record, untouched.

Nothing here ran on a card: no CUDA/HIP binary that touches a device was started, no engine, no `nvidia-smi`.
Everything was compiled through CMake in `scratch/rev-cfg` (the round's own configure: CUDA 13.1, sm_75,
tests ON) and its logs are under `scratch/` (`fix-build*.log`, `fix-tests-build.log`); the CPU-only modules
were run one at a time. The GPU runs the branch owes are listed at the end.

## 1. Blocker - "elastic KV backs every region at the wrong address" - fixed (`2364248d1`)

The review is right: `kv_back_gpu` mapped at `need[i].off`, which counts from 0 inside the region, while the
layer pointers, the pool path and the destructor all work at `rg.off + ...`. Region 0 landed and every region
after it tried to `cuMemMap` over region 0's bytes - ALREADY_MAPPED - and the constructor's start-back loop
threw on every VMM-capable card.

- **What changed.** `src/ling/ling_model.cu`'s map is now `vmm::back(gp.dev, gp.kv_base, rg.off + need[i].off,
  ...)`; the error line prints the absolute offset. `rg.h` stays region-indexed (`need[i].off / gran`), which
  is what `pool_back_gpu`, `pool_give_gpu` and the destructor's `unback(base, rg.off + i * gran)` already
  assume - that is the consistent indexing the finding asked for; the reservation layout (`kv_reserve_gpu`)
  and the layer pointers needed no change.
- **How it was checked.** No CPU test can see it (the review says so itself); `saguaro-ling` recompiles
  (`fix-build1.log`, rc=0, 0 `error:`) and the behaviour is the manager's card smoke list item 1.

## 2. Blocker - "HIP build of the engine is a guaranteed compile break" - fixed (`f66a7a3c8`)

`ling_vmm.hpp`'s `MAYA_USE_HIP` branch declared only `granule`/`available` while `ling_model.cu` calls six more
VMM functions unconditionally, and CMake builds `saguaro-ling` from it on HIP.

- **What changed.** The HIP branch gained `reserve`/`addr_free`/`make`/`back`/`release`/`unback` as false-returning
  no-op stubs (the same posture as `granule` returning 0, which is the gate that keeps the HIP engine on its
  static caches), with a comment saying why stubs exist for code the gate never reaches.
- **How it was checked.** No ROCm on this box, so the real `llvm/bin/clang++` pass stays owed (item 4 below).
  What could be done here: the HIP branch was compiled standalone on the host (`scratch/hip_stub_check.cpp`:
  include with `MAYA_USE_HIP`, call all eight with the call sites' exact argument types) - clean, and every
  stub returns the "unavailable" answer. `check_hip_compat.py` re-run green.
- The REPORT's sentence this finding quoted ("the new code is plain CUDA/HIP-common C++") was wrong in the
  record too; it is corrected as part of nit 7 (`c7dc407c3`).

## 3. Blocker - "new restore refusals escape the request's try block" - fixed (`2939850d8`)

`ling_main`'s restore call sat above the per-request tries, so the yarn-level refusal and the restore-time
`RouteError` walked out of the serve loop.

- **What changed.** `src/ling/ling_main.cu`: the `restore_kda_snapshot` call now has its own try. `GpuFaultError`
  keeps the loop's fatal path (ERR + DONE cancel, exit 3, as the prefill catch does); every other throw prints
  `ERR restore failed: <what>` + the DONE cancel line, clears `live_tokens`/`live_pics`, `model.reset()`s and
  continues - the shape of the loop's other recoveries. The refusal throws happen before the snapshot writes
  anything, so the model's own state is untouched; the snapshot list stays as it was (a repeated restore of the
  refused point fails the same way per request, never taking the engine).
- **How it was checked.** Compile (rc=0); the ERR/DONE-and-alive behaviour is the manager's restore matrix
  (owed list item 3).

## 4. Medium - "restore sets the YaRN level for M-RoPE snapshots whose rows are plain" - fixed (`9bea885be`)

The missing term, added: `rope_level_` at restore now requires `!conv_mrope_` (read just above it, the same term
`kv_conv_advance`'s raise gate uses), with the reason in the comment - a vision/rope_delta conversation's rows
are plain however long the snapshot, so it comes back plain: plain queries against plain keys. The mirror case
- a plain mrope snapshot refused into a yarn-less start - is left: the review calls it a conservative
over-refuse, the report's open question 2 says so now, and shrinking a refusal is the manager's card-run call,
not a fix-round one. No CPU test can see either; owed list item 3 covers both directions.

## 5. Medium - "partial-map failure releases handles that stay recorded as mapped" - fixed (`2aca7eff1`)

A failed `vmm::back` mid-map now releases only the failed chunk, and for the granules this call already mapped
it does the make-failure path's job properly: `unback`, `release`, `rg.h[i] = 0`, and `rg.mapped` rewound (a
`std::min`, since one region can hold several of the call's granules). `rg.h` no longer holds released handles,
the destructor cannot double-release, and the next `kv_back_gpu` starts from the real mapped line - which is
also what makes the constructor's halve-and-retry loop start from a clean state after a partial failure.

## 6. Medium - "d_rope is allocated uninitialized" - fixed (`fd616b2b2`)

A yarn-armed start now `cudaMemset`s each fresh `d_rope` to zero where `dev_alloc` hands out bare `cudaMalloc`
memory; zero is the struct's plain level, so a `prefill` reached before the first `reset`/`raise`/`restore`
replays the identity rotation instead of garbage (`yarn != 0`, garbage scale).

## 7. Nit - "REPORT-l1-ling-elastic.md does not match the tree" - fixed (`c7dc407c3`)

All five points, in the record (the report is the round's record, so it is corrected against the tree rather
than deleted): (a) the commit map is `570791f21` (change) / `e5278e027` (report) / `526d2dd3a` (the
`ling_vmm.hpp` fixup), no `15b39b6f8`; (b) `pool_take_back_gpu` is gone from the prose and the file list - the
pool gives but never takes back, and the report now says the hole scenario cannot happen (open question); (c)
the card tests quote the texts that exist: the RouteError (`ling: out of VRAM growing the context cache past
...`, shown as `ERR route error: ...`), the yarn line (`ling yarn: the conversation crosses the trained ...`)
and the restore refusals' real strings (the restore one now arriving as `ERR restore failed: ...` per finding
3's fix); (d) "Restore snapshots record the level" is replaced by what the code does - infer the level, no
field on `RestoreSnapshotData`, M-RoPE stays plain; (e) 20000 random vectors / 24000 checks, with the mirror
test's fp16 caveat (finding 8).

## 8. Nit - "the new test is weaker than its header claims" - fixed (`6992e22f9`)

Taken literally as "fine as a mirror test; say so": the test's header and the CMake comment now say the test is
the mirror of the kernels' formulas in host float/double - the half-precision k_pe store (the kernel round-trips
a row through `__half` twice) is not modelled, and the factor `ctx / ctx_train` is `ling_model.cu`'s own
arithmetic, not the test's. The kernels-against-these-numbers check stays the card job the report lists
(owed list item 5).

## 9. Nit - "no docs" - fixed (`3d73e224c`)

`docs/SETTINGS.md` gained a `## Ling-3.2-air (saguaro-ling)` section before the Live-prices section, in the
GLM/QFN env-table shape: `SAGUARO_LING_ELASTIC_KV` (default on where the driver's VMM works on every card and
none is an APU; what it does; the give-way pool; the refused grow failing only its request) and
`SAGUARO_LING_YARN_ELASTIC` (default on past 262144; plain below the line, one re-rotation at the crossing,
the > ctx_train restore refusal without it). `tools.test_docs_new_engines` still passes.

## 10. Nit - "cross-GPU backing failure leaves earlier GPUs over-backed" - fixed (`eb608b194`)

New `Model::kv_unback_gpu(gpu, tok_end)`: unbacks and releases the granules wholly above `tok_end`'s row
boundary, rewinds `rg.mapped`/`rg.h` and `kv_backed`; rows at or below the line - everything a conversation
can still read - keep their pages, and no kernel launched before the failure can write above it (that span
was not backed when any earlier work was queued). `kv_conv_advance` remembers each card's pre-call backed
line and rolls the cards up to the failing one back before the `RouteError`; the restore path's back loop does
the same before its own. Refused requests no longer ratchet physical backing up.

## 11. Nit - "feature OFF prints a new startup line" - fixed (`93691a2ae`)

The `ling elastic: kv=... yarn=...` line prints only when at least one of the two is on. With both off the
start's stdout is again exactly what it was before the feature existed (nothing under `serve/`, `tools/` or
`engines/` parses the line - checked, and the Python modules re-ran green).

## What ran / how the fixes were verified (one module at a time; no card touched)

Incremental rebuild in the review round's own configure `scratch/rev-cfg` (CUDA 13.1, sm_75, tests ON):
`ninja saguaro-ling ling_yarn_test ling_unit_test ling_mv_heads_test ling_gu_clamp_test` - rc=0, 0 `error:`
lines (plus per-fix intermediate builds of `saguaro-ling`, all rc=0).

| module | result |
| --- | --- |
| `ling_yarn_test` | ALL ling_yarn_test PASSED: 24000 checks, 0 failures |
| `ling_unit_test` | ALL ling_unit_test PASSED |
| `ling_mv_heads_test` | ALL PASSED (3 checks) |
| `ling_gu_clamp_test` | 480 cases (0 types not run), 0 results differ from ggml-cpu - OK |
| `tools.test_setup_ling` | Ran 33 - OK (skipped=1) |
| `tools.test_ling_fit` | Ran 12 - OK |
| `tools.test_docs_new_engines` | Ran 7 - OK |
| `serve.test_server` | Ran 197 - OK |
| `tools/check_hip_compat.py` | rc=0 (name map only - it cannot see finding 2's signatures; the host compile of the HIP branch is what covers those here) |

Not run, by the rule of this round: every binary that touches a device. `saguaro-ling` itself was compiled
only, never started. `serve/qfn_engine.py` is untouched (nothing in `engines/qfn` was), and nothing outside
the worktree was read or written.

## Owed on a card / on ROCm (the manager)

1. **Elastic startup smoke** on T4 sm_75, `--ctx` >= 1M - this is the first run that finding 1's fix is
   actually seen on: the start succeeds, `ling elastic: kv=on ...` appears, then REPORT card test 1 (walk
   growth, the pool give line, answers identical to a small-`--ctx` start). The "could not back even 128
   positions" start failure should now appear only on a genuinely full card - never as the guaranteed
   consequence of the region-offset bug the fix removed.
2. **Crossing 262144** on a yarn-armed start: the `ling yarn: the conversation crosses the trained ...` line
   once, the continuation identical to the yarn-off start; and a 262144-1-token conversation to prove no
   raise below the line.
3. **Restore matrix**: a > ctx_train snapshot into a yarn-less start must print `ERR restore failed: ...` +
   DONE cancel and keep the engine (finding 3's fix - before it the engine died); mrope and non-mrope
   snapshots at > ctx_train into a yarn start (finding 4: mrope restores plain); a refused restore or walk
   leaving no grown card over-backed (finding 10's roll-back). The "hole" scenario still does not exist -
   there is no pool take-back.
4. **HIP syntax check gfx1100 + gfx1201** for `src/ling/ling_model.cu`, `src/ling/ling_kernels.cu`,
   `src/ling/ling_main.cu` (finding 2's stubs should make this compile now - it could not before; still
   unverified without ROCm) plus `src/hy4/ds4/ds4_iq_cpu.cpp` as L0 listed.
5. **YaRN kernel vs the CPU numbers** (REPORT item 4): `kv_rerotate_yarn_kernel` rows for a handful of
   (pos, pair) against `tests/ling_yarn_test.cpp`'s formulas - the only check of the fp16 store round-trips
   the CPU test does not model (finding 8).
6. `ling_kernels_test`, `ling_mv_heads_parity_test` and the rest of the L0 card list still apply.
