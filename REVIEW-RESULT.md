# REVIEW-RESULT - L1 elastic K/V for Ling (diff 79c236a2..93ebf529), round 2

MERGE-WITH-NITS

Round 1's eleven findings all landed and all hold up (checked below, one by one, at the call sites); the three
blockers are genuinely gone - the region offsets are now consistent at every `vmm` call site, the HIP branch has
the stubs its caller needs (host-compile re-verified here), and the restore refusals sit inside a try that recovers
the request. Nothing found this round is a blocker *as the branch ships*: every wrong-answer path needs `--ctx`
past the trained 262144, which `tools/ling_fit.py:27` still cannot produce. Four mediums should land before that
cap is raised, and one of them (M4, the prefill window) is live the moment the elastic default merges, at any
`--ctx`, on the multi-GPU and offloaded runs the house targets. My runs are under `scratch/r2-*`.

Reviewed: `git diff 79c236a23bd0c81a315c735bde6ee645b8a344ac..HEAD` (16 commits, 12 files, +1388/-279; the code is
`570791f21` + `526d2dd3a` + the eleven fix commits, the rest being the round's records) against
`PLAN-l1-ling-elastic.md`, `REPORT-l1-ling-elastic.md` and `FIX-REPORT.md`. This file replaces round 1's record
(that text is `90aef8422:REVIEW-RESULT.md`, which `FIX-REPORT.md` refers to).

## Mediums (before the 262144 cap is raised; M4 before the merge)

1. **The YaRN raise can fire for an M-RoPE conversation, which breaks the invariant the restore's level inference
   rests on.** `prefill()` runs `kv_conv_advance(pos0 + n)` at src/ling/ling_model.cu:3949 - 65 lines before
   `conv_mrope_ = true` at :4014. The two inputs of that decision are both known at :3949 (`images_` arrives via
   `set_images`, called before prefill at src/ling/ling_main.cu:1144; `rope_delta_` changes only at :4053, inside
   the M-RoPE block, and at :2140/:5452), so nothing forces this order. Consequence: the first prompt of a
   conversation that ends past `ctx_train` and carries a picture (or a rope delta) passes the raise gate at :620
   with `conv_mrope_` still false - the level flips to 1 (`conv_hi_ == 0`, so no rows re-rotate, but the line at
   :584-587 prints), and that picture's rows are then stored on the YaRN level, for a conversation the design says
   never raises. The damage shows at restore: :5461-5465 forces level 0 for any snapshot with `pics`/`rope_delta`
   (round 1's finding-4 fix, whose comment asserts "rope_raise never runs for one") - plain queries against
   YaRN-rotated keys, silently wrong, exactly the class that fix was for. A second route to the same mismatch:
   a text turn crosses (level 1, its rows YaRN), the next request adds a picture, `conv_mrope_` turns true at its
   prefill, and the snapshot of that conversation comes back on level 0.
   Fix: hoist `conv_mrope_ = !images_.empty() || rope_delta_ != 0;` above :3949 (it is the same expression
   :4011 evaluates), and record the level in the snapshot record instead of inferring it (report open question 2 -
   the inference cannot be right in both directions).

2. **A refused restore takes down every later request that shares that prefix - there is no fallback to a shorter
   snapshot, and with `--restore-dir` the poisoned point is on disk.** `restore_kda_snapshot` refuses any
   > `ctx_train` snapshot on a yarn-less start (:5412-5417) - including one its own yarn-less start wrote, whose
   rows are plain and would load correctly. The serve loop's new catch (src/ling/ling_main.cu:1100-1109) fails the
   request and continues with `snaps` untouched, and the selection loop keeps only the *longest* match
   (src/ling/ling_main.cu:1079-1087), so a shorter restore point is never tried: with `--restore-dir` the
   > 262144 snapshot is persisted (`push_snap` persists the 16K cuts, src/ling/ling_main.cu:1195-1197), so every
   later request that starts with it answers `ERR restore failed: ... / DONE ... cancel`, across restarts, on a
   yarn-less start that before this change restored the same point fine. This is the availability half of the
   "refuse, fail the request, the engine stays up" decision - the engine does stay up, but the feature costs the
   conversation. Fix: on a refused restore fall through to `model.reset(); reused = 0;` (prefill from scratch, the
   pre-change behaviour) or try the next-best snapshot; and with M1's explicit level, stop refusing plain ones.

3. **A grow the pool pays for but does not get leaves the pool permanently smaller.** `kv_conv_advance` rolls the
   KV cards back (:609-614, nit 10's fix), but `pool_give_gpu` (:455-534) has by then `unback`+`release`d whole
   slot granules and lowered `l.n_res`, and `kv_unback_gpu` (:431-453, the unback at :441) walks `kv_reg` only - there is no take-back
   anywhere. So a request the cards still cannot serve leaves the freed VRAM idle *and* the layer with fewer
   resident experts for the rest of the session (bounded by the number of refused grows). docs/SETTINGS.md:2313's
   "a span the cards still cannot back fails the request (ERR, the engine stays up) and rolls the cards that grew
   back" reads as if the give were rolled back with them. Fix: remember the slots the call gave and re-map them
   when the grow fails (nothing wrote them), or say in the row that the give is one-way (open question 1 already
   flags the reservation strategy).

4. **Elastic - default on - drops the prefill macro window to the resident `pf_cap`, and the resident buffers are
   exactly that size, so it cannot simply be widened.** :4094 adds `!elastic_kv_` to the pool-tail borrow
   condition, and `B_max` is raised only inside that block (:4088 → :4124), so an elastic run on 2+ GPUs or with
   offloaded experts prefills at `B_max = P = gpus_[0].pf_cap` (:3990) where the static run borrowed up to
   `prefill_block_`/`h_pf_cap`. The device buffers are sized exactly `P` rows (:1326-1356), so the elastic run
   needs a block of its own to widen it - which is precisely what the VMM work made cheap (a `cudaMalloc`, or a
   granule run of the reservation, in the VRAM the ctx reservation no longer charges). Two side effects of
   leaving it as is: `min_pool`/`prefill_block_` are still derived from the pool's *mapped* bytes (:1586, :1611)
   and `h_pf_cap = max(P, prefill_block_)` still sizes the host pf arrays to a window nothing can use any more
   (:1615-1617); and the row's claim "the same answers either way" (docs/SETTINGS.md:2313) has no test that
   compares elastic with the static path - the report's card test 1 compares two elastic runs at different `--ctx`
   (both at `B_max = P`), so a last-bit difference coming from the different GEMM shapes (`M` = block rows) would
   pass it unseen. Either land a window for the elastic path or narrow the docs' claim to the values it fixes.

## Nits

5. `if (gp.gran == 0) gp.gran = vmm::granule(gp.dev);` (:1008-1010) is unreachable: the gate sets `elastic_kv_`
   only when every card's `gran` came back non-zero (:986-993).
6. `pool_give_gpu` calls `graphs_off(gp)` (:476) before it knows whether anything gives: a `make` refusal with the
   pool already at its floor (`gave == 0`, :421) still costs two stream syncs and every decode graph on that card,
   and `kv_back_gpu` can call it up to 16 times in one advance (:373, :420-421).
7. `rope_apply_level(Gpu&, cudaStream_t s)` ignores `s` (:571-572) and does a synchronous `cudaMemcpy`; correct at
   the three call sites (reset/restore/raise) but the signature promises a stream it never uses. Related:
   `rope_level_ = 1` is set twice in `rope_raise` (:599, :602) - harmless, one of them is dead.
8. Nothing on CPU can see any of the VMM bookkeeping - which is where round 1's three blockers/mediums lived (the
   region offset, the stale `rg.h`, the roll-back), and it is the code this file asks to change again.
   `tests/ling_yarn_test.cpp` is - as its header now honestly says - only the rope mirror. A host-side fake for the
   eight `ling::vmm` functions (a byte vector standing in for the reservation, `back`/`unback` flipping a table)
   would let one CPU test assert the invariant the whole design rests on: every byte a row-write, a give or a
   restore touches is mapped, at `kv_base + rg.off + off`, and `rg.h`/`rg.mapped` match the mapping after every
   success *and* every failure path. Cheap insurance for the next round.
9. The HIP pass the plan named is still not runnable from in here and stays owed: `tools/hip_syntax_check.py` takes
   `--rocm <install>` (its docstring), and this box has no `hipcc`/`clang`/`clang++` on PATH (`command -v` finds
   only `/usr/bin/g++`). What I re-verified myself: the stubs exist and answer "unavailable" - a host compile of
   the `MAYA_USE_HIP` branch calling all eight with the call sites' types (`scratch/hip_stub_check.cpp`) compiles
   clean and prints `granule=0 available=0 reserve/make/back=0`, and `tools/check_hip_compat.py` is rc=0. Two names
   that checker cannot see (its pattern is `cuda*`/`cublas*` only) are `__ushort_as_half`/`__half_as_ushort` in
   `kv_rerotate_yarn_kernel` (src/ling/ling_kernels.cu:864-867); both come from `hip/hip_fp16.h`, which
   include/maya/hip_compat/cuda_fp16.h:2 maps in, so the risk is low - the clang++ passes are what close it.
10. `vmm::available(gp.dev) ? vmm::granule(gp.dev) : 0` (:986) asks the driver the same question twice a card
    (`available()` is `granule(dev) != 0`, ling_vmm.hpp:78).
11. The report's card list has no static-vs-elastic comparison (M4) and no case for the two level paths found here
    (M1, M2); the manager's list below carries them.

## Round 1's findings: verified at the tree

| # | finding | where it landed | how it was checked |
| --- | --- | --- | --- |
| 1 | blocker: regions mapped at the region-relative offset | the map is `vmm::back(gp.dev, gp.kv_base, rg.off + need[i].off, gran, got[i])` (:396) | every other site was re-read against the same base: layer pointers `kv_base + rg.off` (:733-734), layout (:335-341), the give's unback (:499-501), `kv_unback_gpu` (:438-446), the failure roll-back (:403-409), `pool_back_gpu` (:538), the destructor (:2093-2099). No call maps or unmaps at a region-relative offset alone any more, and `rg.h` stays region-indexed at all of them |
| 2 | blocker: HIP branch lacked the six stubs | src/ling/ling_vmm.hpp:116-131 | host-compiled the HIP branch and ran it (N9): all eight answer "unavailable"; signatures match the call sites |
| 3 | blocker: restore refusals escaped the request try | src/ling/ling_main.cu:1093-1109 | `GpuFaultError` keeps the loop's fatal path (`return 3`, as :1200-1203 + :1221-1224); any other throw prints `ERR restore failed:` + the DONE cancel, clears `live_tokens`/`live_pics`, `model.reset()`s and continues - the shape of the RouteError catch at :1204-1211. Availability consequence is M2 |
| 4 | medium: level mis-set for M-RoPE snapshots | `!conv_mrope_` in the restore's level (:5462) | present; the invariant it assumes is what M1 breaks |
| 5 | medium: stale `rg.h`/`rg.mapped` after a partial map | `unback`/`release`/`h[k] = 0`/`mapped = min(mapped, off)` (:403-409) | rewinds each region to the first granule this call mapped, matching what the destructor's unback (:2093-2099) and the next grow (:379-381) assume |
| 6 | medium: `d_rope` uninitialised | :1015-1018 | `dev_alloc` sets the device itself (:299-302), so the `cudaMemset` lands on the right card; and `rope_apply_level` still returns at :571 while `d_rope == nullptr`, so a yarn-less `reset()` does nothing new |
| 7 | nit: report vs tree | REPORT rewritten against the tree | commit map, the no-take-back wording, the log texts (`grep` confirms the only new output lines are :517-518, :584-587, :1455-1457 plus the two throw texts), "restore infers the level", 20000/24000 |
| 8 | nit: the test's claims | tests/ling_yarn_test.cpp:6-13, CMakeLists.txt:1230-1234 | both say mirror-not-store and that the factor is the engine's arithmetic |
| 9 | nit: no docs | docs/SETTINGS.md:2306-2314 | rows exist, in the GLM elastic shape; `tools.test_docs_new_engines` passes. Two wordings to fix per M3/M4 |
| 10 | nit: cross-GPU over-backing | `kv_unback_gpu` + its two call sites (:614, :5427) | the KV half is right (granules wholly above the line, rows a conversation can read keep their pages); the pool half is M3 |
| 11 | nit: OFF printed a new line | :1000 `if (elastic_kv_ \|\| yarn_elastic_)` | a start with both off prints nothing new; the line goes to stderr either way |

## What is right (checked)

- **OFF stays silent and byte-identical.** `elastic_kv_` arms only through the gate (:975-993: env, VMM on every
  card, none integrated) and `yarn_elastic_` only with `o_.ctx > c_.ctx_train` (:995, `ctx_train` from
  `context_length`, :201), so at any `--ctx <= 262144` both stay off with the env unset. With both off
  `kv_conv_advance` (:607-623) writes one member and calls nothing; `rope_apply_level` returns at :571; every rope
  call site passes `gp.d_rope == nullptr`, whose kernel branch keeps `theta` and multiplies cos/sin by `1.0f`
  (src/ling/ling_kernels.cu:62-74) - exact identities; the three pool-borrow paths and `vision_room()` (:5185) are
  all guarded by `!elastic_kv_`. Nothing under `serve/`, `engines/` or `tools/` parses any new line (grep for
  `ling elastic|ling yarn|ling peer|ling restore`: no hits), and they are stderr, not the stdout protocol.
- **Rows against backing.** The kernels write a row at *its position*, not its block index (`lat + p*kv_lora`
  :508/:513, `k_pe + p*n_rot` :526), which is what makes the re-rotation by row index correct for the trunk *and*
  for the drafter, whose rows also land at `p` (it is called with `p0 = pos0 + off + 1`, :5028-5029) - so
  `rope_raise`'s `[0, conv_hi_)` pass is right for both. Every row-writing entry backs its own span first: `step`
  (:2978, row `= d_step[1] = pos`, set_step_kernel src/ling/ling_kernels.cu:2402-2404), `prefill` (:3949),
  `step_window` (:4915, rows `pos0..pos0+W-1` from `d_pos_win`), `mtp_prefill_prompt` (:4993, rows to
  `pos0+n-2`), `mtp_step` (:5100, row `= pos`), restore (:5420-5431, `min(tokens, ctx)` rows), and the
  constructor's start span plus the drafter's two regions (:1083-1095, :1523-1527).
- **Reads never cross the backed line.** Each decode form bounds itself by `min(n_sel_cap, *n_sel_dev)`
  (src/ling/ling_kernels.cu:1397, :1672, :1933; src/kernels/cuda/glmd_dec.cu:50-51) in tiles of 32/16
  (src/ling/ling_kernels.cu:2000-2008, src/kernels/cuda/glmd_dec.cu:25), and `kv_back_gpu` rounds its target up to
  128 positions (:372), so a partial last tile stays inside mapped bytes; the prefill k-loop stops at `S_total`
  with `BK = min(BK_tile, S_total - k0)` (:3219-3220) and reads `lat`/`k_pe` at `[k0, k0+BK)` only (:3233-3252).
  Granule-aligned `rg.off` keeps the pointers 16-byte aligned as `glmd::mla_dec` requires
  (src/kernels/cuda/glmd_dec.cu:341).
- **The pool stays addressable while it gives.** `l.vram_pool_off` becomes the region's offset inside `pool_base`
  (:1431), so `l.fl.vram = gp.vram_pool + l.vram_pool_off` (:1839) still addresses the right slot;
  `vram_pool_bytes` is the *mapped* pool bytes (:1448) and steps down with each give (:516); a give keeps `align_up(keep * blob)` mapped (frees only granules wholly above the kept slots, :495-503), completes in-flight
  promotions and syncs `s`/`s_copy` before the tables move or the graphs die (:460-476), drops `n_res` in whole
  granules never below `n_used + 2` (:477-493), and only for layers with a host/SSD copy (:484).
- **The YaRN math composes.** The level step is the plain rotation times `R(theta*(fs-1))` with the mscale applied
  on both write paths (src/ling/ling_kernels.cu:62-74 vs :853-868), `rope_apply_level` writes
  `scale = 1 / yarn_factor_` (:573) and the kernel multiplies `theta` by it (:67) - one convention end to end, and
  the CPU mirror agrees (24000 checks, 0 failures, re-run). The level lives in device memory so a crossing needs
  no graph recapture; a pool give kills the graphs for its own reason (`n_res` baked in, :558-568). Restore across
  a different `--ctx` still cannot carry a factor (`RestoreKey.ctx`, src/ling/ling_restore.hpp:31, mixed into the key at :161).
- **Locks, threads, stdout.** No new mutex or thread; every elastic path runs on the request thread after
  `wait_warmup()` (:2976, :3946, :4911; `mtp_step` is reached through `mtp_draft`, which waits at :5048), and the
  warmup thread (:2159-2174) is one cuBLAS warm GEMM plus a sync - it touches no pool, graph or KV memory, so no
  give can race it. All new output is one complete `fprintf(stderr, ...)` line each; the serve-side ERR/DONE lines
  are a single `printf` + `fflush` in the loop's existing shape.
- **Generated file, paths, secrets.** `serve/qfn_engine.py` is not in the diff (`git log -1 -- serve/qfn_engine.py`
  is `2b1a62977`, before the base) and nothing under `engines/`, `serve/` or `tools/` changed. The added lines carry
  no out-of-repo path and no credential (grep over them for `/opt`, `/data`, `/home`, `/tmp`, `http(s)://`,
  key/secret/password: nothing).

## Verification run (CPU only, one module at a time; nothing on a card)

Fresh configure `scratch/r2-cfg`, the report's flags
(`cmake -S . -B scratch/r2-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF
-DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`), then
`ninja saguaro-ling ling_yarn_test ling_unit_test ling_mv_heads_test ling_gu_clamp_test` - rc=0, links, 0 `error:`
and 0 `FAILED` lines (`scratch/r2-cfg.log`, `scratch/r2-build.log`).

| module | result |
| --- | --- |
| `ling_yarn_test` | ALL ling_yarn_test PASSED: 24000 checks, 0 failures |
| `ling_unit_test` | ALL ling_unit_test PASSED |
| `ling_mv_heads_test` | ALL PASSED (3 checks) |
| `ling_gu_clamp_test` | 480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK |
| `tools.test_setup_ling` | Ran 33 - OK (skipped=1, Windows-only) |
| `tools.test_ling_fit` | Ran 12 - OK |
| `tools.test_docs_new_engines` | Ran 7 - OK |
| `serve.test_server` | Ran 197 - OK (72.7 s) |
| `tools/check_hip_compat.py` | rc=0 (name map only; see nit 9 for what it cannot see) |

Python through `/opt/llm/saguaro/.venv/bin/python`, one module per command, as `-m tools.test_*` /
`-m serve.test_server` (that env has no pytest). Every number matches the report's and the fix round's. Not run, by
the rule of this round: `saguaro-ling` itself (compiled, never started), any CUDA/HIP binary that touches a device,
any card query.

## Owed on a card / on ROCm (the manager)

1. **Elastic startup smoke** on T4 sm_75, `--ctx >= 1M`: start succeeds, `ling elastic: kv=on ...` and the per-card
   `state/KV reserved ...` line appear, then REPORT card test 1 (walk growth, the `layer %d gives %d expert slots`
   line, answers identical to a small-`--ctx` elastic run). This is the first sight of round 1's blocker-1 fix.
2. **Static vs elastic, bit-compared** (M4, new): a fixed prompt with a fixed seed at one `--ctx`, greedy,
   `SAGUARO_LING_ELASTIC_KV=0` vs the default - tokens and logits - on the multi-GPU and the offloaded single-card
   shape, since that is where `B_max` differs. Add the prefill tok/s of both: the row promises "the same answers
   either way" and REPORT's own list cannot see the difference.
3. **Crossing 262144** on a yarn-armed start: the `ling yarn: the conversation crosses ...` line once, the
   continuation identical to a yarn-off start; a 262144-1-token conversation to prove no raise below the line;
   **and a > 262144 prompt that carries a picture** (M1) - today the raise fires for it, and a restore of that
   conversation comes back plain against YaRN keys.
4. **Restore matrix**: a > `ctx_train` snapshot into a yarn-less start prints `ERR restore failed: ...` + DONE
   cancel and keeps the engine; **the same case then asked twice, and once after a restart with `--restore-dir`**
   (M2 - today every such request fails, because only the longest snapshot is ever tried); mrope and non-mrope
   snapshots at > `ctx_train` into a yarn start; a refused restore or walk leaving no card over-backed **and no
   layer with fewer resident experts than before the refused grow** (M3).
5. **YaRN kernel vs the CPU numbers** (REPORT item 4) - the only check of the fp16 store round-trips the CPU test
   does not model.
6. **HIP syntax check gfx1100 + gfx1201** for `src/ling/ling_model.cu`, `src/ling/ling_kernels.cu`,
   `src/ling/ling_main.cu` plus `src/hy4/ds4/ds4_iq_cpu.cpp` as L0 listed: `python tools/hip_syntax_check.py --rocm
   <ROCm> --arch gfx1201 ...` - stubs in place (verified by host compile only, nit 9).
7. `ling_kernels_test`, `ling_mv_heads_parity_test` and the rest of the L0 card list still apply.
