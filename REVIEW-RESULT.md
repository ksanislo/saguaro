# REVIEW-RESULT - L1 elastic K/V for Ling (diff 79c236a2..526d2dd3)

FIX-FIRST

## Blockers

1. **Elastic KV backs every region at the wrong address - engine cannot start with elastic ON.**
   `kv_back_gpu` maps granules with `vmm::back(gp.dev, gp.kv_base, need[i].off, ...)`
   (src/ling/ling_model.cu:394) where `need[i].off` counts from 0 inside the region
   (`for (o = rg.mapped; o < end_b; ...)`, :380, `end_b` compared to `rg.cap` at :379) -
   `rg.off` is never added. But the layer pointers are `kv_base + rg.off`
   (src/ling/ling_model.cu:691-692, offsets laid out in `kv_reserve_gpu` :322-336), the pool
   path maps at `rg.off + i*gran` (:501), and the destructor unbacks at `rg.off + i*gran`
   (:2053). So region 0 (first MLA lat) lands correctly and region 1 (its k_pe) tries to map
   the already-mapped bytes at `kv_base+0` -> `cuMemMap` ALREADY_MAPPED -> `kv_back_gpu`
   false -> the constructor's start-back loop halves 4096..128 and throws
   "could not back even 128 positions" (:1041-1050). Elastic is **default on** on every
   VMM-capable discrete card (gate :929-953), so this kills every Ling card start
   (`SAGUARO_LING_ELASTIC_KV=0` is the only way to boot). No CPU test can see it; card test
   #1 hits it at start. Fix: map at `rg.off + off` (and index `rg.h` consistently).

2. **HIP build of the engine is a guaranteed compile break.** `ling_vmm.hpp` under
   `MAYA_USE_HIP` defines only `granule`/`available` (src/ling/ling_vmm.hpp:116-119), but
   ling_model.cu calls `vmm::reserve/make/back/release/unback/addr_free` unconditionally
   (:353, :387, :394, :407, :462-463, :500-503, :1391, :2053-2059), and CMake compiles
   saguaro-ling from ling_model.cu on HIP (CMakeLists.txt:1150). The report's "the new code
   is plain CUDA/HIP-common C++" (REPORT-l1-ling-elastic.md:83-84) is wrong; the owed
   `tools/hip_syntax_check.py` run will fail as committed. Provide HIP stubs (or `#if`
   the call sites) before asking the manager to compile gfx1100/gfx1201.

3. **New restore refusals escape the request's try block and take the process down.**
   `restore_kda_snapshot` gained two throws - the yarn-level refusal
   (src/ling/ling_model.cu:5368-5372) and a restore-time `RouteError` (:5376-5380) - but
   ling_main calls it outside every per-request try (src/ling/ling_main.cu:1090; the tries
   start at :1145 and :1308). A >ctx_train restore point on a yarn-less start, or a restore
   whose span cannot be backed, propagates out of the serve loop instead of printing
   `ERR ... + DONE ... cancel` and continuing: the engine dies, the opposite of the report's
   card test 2 ("the ERR line, the recovery, the engine's alive",
   REPORT-l1-ling-elastic.md:100-105). Wrap the call or catch at the loop level.

## Medium

4. **Restore sets the YaRN level for M-RoPE snapshots whose rows are plain.**
   `conv_mrope_` blocks `rope_raise` for a conversation (:578-579), so a vision/rope_delta
   conversation keeps plain rows even past `ctx_train`; but restore sets
   `rope_level_ = 1` purely from `snap.tokens.size() > ctx_train`
   (src/ling/ling_model.cu:5409-5412) right after setting `conv_mrope_` (:5408) without
   using it. Restoring such a snapshot (elastic-YaRN start, ctx > 262144) continues with
   YaRN-rotated queries against plain stored keys - silently wrong output. The mirror case,
   the refusal at :5369, over-refuses plain-row mrope snapshots on yarn-less starts
   (conservative, harmless). Level policy across restore is report open question 2, but the
   term `&& !conv_mrope_` is simply missing here.

5. **Partial-map failure releases handles that stay recorded as mapped.** In the map loop,
   a failed `vmm::back` releases **all** `got[j]` including `j < i`, whose handles were just
   stored in `rg.h` with `rg.mapped` advanced (src/ling/ling_model.cu:401-402 before the
   failure branch :394-399). `rg.h` then holds released handles, `rg.mapped` claims backed
   bytes the destructor will unback-and-release a second time (:2050-2055), and the next
   `kv_back_gpu` trusts the stale `rg.mapped`. Roll back `rg.mapped`/`rg.h` (with `unback`)
   for the j < i granules instead, like the make-failure path does for unmapped chunks.

6. **`d_rope` is allocated uninitialized.** `dev_alloc` is a bare `cudaMalloc`
   (src/ling/ling_model.cu:299-305) and the rope level is only written from `reset()`
   (:2102), restore (:5413) and `rope_raise` (:563). ling_main's tps probe calls
   `model.reset()` before its first prefill (src/ling/ling_main.cu:526), so today's binary
   is safe, but any direct `Model::prefill` on a yarn-armed engine before a reset replays
   rope kernels on garbage (`yarn` != 0, `scale` garbage) - zero it at allocation (:970).

## Nits

7. **REPORT-l1-ling-elastic.md does not match the tree.** (a) "The change is one commit:
   `15b39b6f8`" (:3-5) - that object does not exist; the branch is three commits and the
   fixup 526d2dd3a says the committed tree could not build until the header was added
   (the report was committed before it, e5278e027). (b) `pool_take_back_gpu` (:27-29) is
   not in the code or the header - the pool gives way but never takes space back, so card
   test 2's "restore it after the pool took back the region it needs" (:101-103) cannot
   happen. (c) The quoted log lines at :102-111 ("restore point refused...", "cannot back
   %d positions for this request...", "ling elastic: CUDA%d crossed the trained...") are
   not in the tree - the actual texts are "ling: out of VRAM growing the context cache
   past ..." (:574), "ling yarn: the conversation crosses the trained ..." (:548) and
   nothing for the restore refusal. (d) "Restore snapshots record the level" (:38-39):
   `RestoreSnapshotData` (src/ling/ling_restore.hpp:46-55) gained no field; the level is
   inferred from the token count (finding 4). (e) "4000 random vectors - 24000 comparisons"
   (:44-45) vs 20000 trials in tests/ling_yarn_test.cpp:47.
8. **The new test is weaker than its header claims.** tests/ling_yarn_test.cpp never uses
   fp16 although k_pe stores are half (the kernel round-trips rows through `__half` twice),
   and the promised check "the level's factor must be ctx / ctx_train" (CMakeLists.txt:1231
   comment) is not in the test. Fine as a mirror test; say so.
9. **No docs**: `SAGUARO_LING_ELASTIC_KV` / `SAGUARO_LING_YARN_ELASTIC` are in no doc; the
   GLM elastic knobs of the same family are rows in docs/SETTINGS.md (:136).
10. **Cross-GPU backing failure leaves earlier GPUs over-backed** (no rollback in
    `kv_conv_advance`, src/ling/ling_model.cu:571-578) - bounded by ctx, but repeated
    refused requests ratchet physical backing up.
11. **Feature OFF prints a new startup line** ("ling elastic: kv=off ... yarn=off",
    src/ling/ling_model.cu:955-962); results/paths are unchanged, stdout is not.

## What is right (checked)

- **OFF is bit-identical**: rope calls pass `gp.d_rope == nullptr` when yarn is off and the
  kernel's null/`yarn==0` branch keeps `theta` and multiplies cos/sin by the exact identity
  `1.0f` (src/ling/ling_kernels.cu:62-74); new call sites pass the old default values
  (`nullptr, 24, 0`); el_kv==-1 keeps the old `dev_alloc` caches (:693-696); borrow/vlend/
  vision-tail changes are all guarded by `!elastic_kv_`.
- **Yarn math composes correctly** (`R(scale*th) = R(th*(scale-1))*R(th)`, mscale applied
  once on both write paths, src/ling/ling_kernels.cu:67-71 vs :853-866) and the CPU test
  passes (24000 checks, 0 failures). Restore across different `--ctx` is refused by
  `RestoreKey.ctx` (src/ling/ling_restore.hpp:161), so the factor cannot ride between
  different ctx starts.
- **Locks/threads**: no new mutexes, no nested acquire; every elastic path runs from the
  request thread (constructor, step/prefill/step_window/mtp entry points, restore), the
  warmup thread only does GEMMs; new stderr lines are complete single lines.
- `pool_give_gpu` direction of rounding is the safe one (keeps `align_up(keep*blob)` mapped,
  frees only granules wholly above the kept slots, src/ling/ling_model.cu:458-466),
  promotions are completed and streams synced before the tables move (:421-438), graphs are
  dropped because `n_res` is baked in (:439), and only layers with a host/SSD copy give
  (:452-453). `RouteError` from a mid-walk miss is caught per request in serve
  (src/ling/ling_main.cu:1185, :1453) - engine survives, conversation resets.
- Generated file: `serve/qfn_engine.py` is not in the diff. No out-of-repo paths or secrets
  in the diff (the only `/opt/rocm` is prose in the report).

## Verification run (CPU only, one module at a time; no GPU touched)

Fresh configure `scratch/rev-cfg` (CUDA 13.1, sm_75, tests ON):
`ninja saguaro-ling ling_yarn_test ling_unit_test ling_mv_heads_test ling_gu_clamp_test`
rc=0, 0 `error:` lines - the committed tree (fixup included) builds.

| module | result |
| --- | --- |
| `ling_yarn_test` | ALL PASSED: 24000 checks, 0 failures |
| `ling_unit_test` | ALL ling_unit_test PASSED |
| `ling_mv_heads_test` | ALL PASSED (3 checks) |
| `ling_gu_clamp_test` | 480 cases, 0 differ from ggml-cpu - OK |
| `tools.test_setup_ling` | Ran 33 - OK (skipped=1) |
| `tools.test_ling_fit` | Ran 12 - OK |
| `tools.test_docs_new_engines` | Ran 7 - OK |
| `serve.test_server` | Ran 197 - OK |
| `tools/check_hip_compat.py` | rc=0 (name map only - it cannot see finding 2) |

## Owed on a card / on ROCm (manager)

1. After fixing findings 1-3: **elastic startup smoke** on T4 sm_75 (`--ctx` >= 1M) - the
   reservation lines appear, start succeeds, then REPORT card test 1 (walk growth, pool
   give, answers identical to a small-`--ctx` start - note the quoted log strings need the
   corrected texts of finding 7c).
2. **Crossing 262144** on a yarn-armed start: "ling yarn: the conversation crosses..." once,
   continuation identical to the yarn-off start; and a 262144-1-token conversation to prove
   no raise below the line.
3. **Restore matrix**: >ctx_train snapshot into a yarn-less start must print ERR + DONE
   cancel and keep the engine (today it dies - finding 3); mrope and non-mrope snapshots at
   >ctx_train into a yarn start (finding 4); the "hole" scenario of REPORT card test 2 does
   not exist until pool take-back is implemented.
4. **HIP syntax check gfx1100 + gfx1201** for `src/ling/ling_model.cu`,
   `src/ling/ling_kernels.cu`, `src/ling/ling_main.cu` (expect compile failure until
   finding 2 is fixed) plus `src/hy4/ds4/ds4_iq_cpu.cpp` as L0 listed.
5. **YaRN kernel vs CPU numbers** (REPORT item 4): `kv_rerotate_yarn_kernel` rows for a
   handful of (pos, pair) against tests/ling_yarn_test.cpp formulas.
6. `ling_kernels_test` / `ling_mv_heads_parity_test` and the L0 card list still apply.
