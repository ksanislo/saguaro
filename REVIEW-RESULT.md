# U88 review - v1.1.88 intake (ec560a7..a26bdc2bc)

Verdict: **MERGE-WITH-NITS** - merge, rename gate and resolutions are faithful and the default-off
paths hold; nothing blocks the merge. Medium items are coverage/doc gaps for the manager's card
round, not code faults found.

Re-run here (CPU only, no GPU touched): `serve.test_server` **214 OK**, `serve.test_update` **17 OK**,
`serve.test_inkling2_frontend` **45 OK** (1 pre-existing skip), `tools` discover **1538 OK** (84 skip);
`rename_upstream.py --check` and `check_hip_compat.py` exit 0; the six CPU test binaries rebuilt
"no work to do" (current vs HEAD) and passed one at a time: `glm_memory_test`, `ik2_tier_test`,
`ik2_cpu_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `ds4_iq_host_test`.
Logs: `scratch/rev-*.log`. Not run: `ik2_kernels_test`, `glm_dflash_test`, the engines (GPU);
`tools/hip_syntax_check.py` (needs the out-of-tree ROCm toolchain) - the coder's `scratch/u88-hip-check.log`
(81 of 86, the five failures in `src/ling/*`, `glmd_batch.cu`, `glmd_dec.cu`) was read: those files are
untouched by this diff, so the "fails identically at the base" claim holds by construction.

## Verified good (with file:line)

- **Generated file**: `serve/`, `engines/`, `VERSION`, `docs/DIVERGENCE.md` are byte-unchanged in the
  diff; regenerating with `tools/saguaro/extract_qfn_engine.py` (into `scratch/`) reproduces
  `serve/qfn_engine.py` byte-identical from `engines/qfn/serve/server.py` - the generated-file rule holds.
- **Merge completeness**: every file upstream's 840462141..3ab51d48c range touched landed except
  `VERSION` (refused per plan); the only extra file is the report. The merge is real
  (`efa119f1b` = parents `ec560a7` + `3ab51d48c`); no conflict markers anywhere.
- **`glm_memory.hpp` union**: the function set is exactly ours ∪ theirs (nothing lost, nothing new);
  the two helpers `f5261db4b` dropped as duplicates are byte-identical between the two parents.
- **#1403** (graphs on non-capture layers): per-layer gate is upstream's verbatim
  (`src/core/glm_fast_path.cu:7945,7961`); the documented adaptation (our `seq_turbo` graph key, no
  `glmknob`) is consistent; `cap_k_` is assigned before `cap_d_` goes live
  (`src/core/glm_dflash.cu:1659-1662`), so there is no window where capture layers could graph.
- **#1272** (`ds4_main.cpp:1153-1172,1581-1590`): `slot_best` is byte-identical to upstream; the dropped
  `!abl && !r.cold` clause is said in the comment; nothing in this serve forces a cold read, and the
  2048-token floor matches the doc's "one chunk read in place".
- **#1238**: `init_peer_ar` runs before `p2p_place` (`src/ds4/ds4_model.cu:5553,5590`), so the
  leave-idle-rows-host-mapped check works; with `use_vmm=false` every hunk reduces to the base path
  (peer-enable, alloc chain, `d.allocs` bookkeeping).
- **#1375**: `vs_dev` is read only at `ds4_model.cu:19991`, right after the full same-stream copy at
  `:19990` - skipping the startup zeroing is safe for every use.
- **#1347**: the drain count keys on `Drain::il` (`src/core/glm_fast_state.hpp:751-752`); the wait
  matches upstream and only skips demotions while a demotion for a spare is in flight.
- **Feature-OFF behaviour**: all seven new switches default to today's path
  (`DFLASH_GPU_STAGE`, `WIN_CPU_MERGE`, `WIN_ALLCPU_MAX_T=0`, `WIN_STAGGER_MIN_T=2`, `EXL3_WIN_TOK`,
  `EXL3_NO_VBMI2`, `DS4_PEER_VMM`); the Windows blocks are `#if`-gated (`glm_fast_path.cu:1564,2339`),
  `pin_probe_limit` returns the limit untouched with no budget read (`glm_memory.hpp:252-258`), and on
  Linux `pin_keep()==kPinRoom` keeps the old refusal probe (`glm_fast_path.cu:2380-2386`).
- **Locks/threads/stdout**: both `win_flush` calls sit outside `F->mu` (`glm_fast_path.cu:5663,5983`);
  the VMM api is `std::call_once` (`ds4_peer_vmm.hpp:39`); every new engine log line is a single
  `fprintf`; `t1.py` appends its results line in one open (`tools/ci/t1.py:239-240`).
- **Rename gate / docs**: all seven new settings have SETTINGS.md rows (`docs/SETTINGS.md:197,212-214,
  224,1201,1426`); the restored `DS4_AR_P2P` section's bare switches are live in code
  (`ds4_model.cu:3040,19423,19435`) - no dead-doc-row repeat of u85 finding 4; no new bare `IK2_*`
  setting names; no `MAYA_*` settings introduced (build macros aside).
- **pr-eval-3**: re-checked - none of #1417/#1413/#1428/#1412 is an ancestor of v1.1.88; the report's
  "pr-take-3 skips none" is right.
- No paths outside the repo in the diff, no secrets; CHANGELOG carries one user-facing line per real
  change with the on-by-default/answer-risk wording, `VERSION` stays `1.2.5-dev`.

## Findings

**Medium**

1. **Default-on changes the manager list omits** - `src/kernels/cuda/exl3.cu:581-598,717`: #1423's
   `BlockSmem` union and its new `__syncthreads()` are NOT arch-gated - our sm_75 decode/window
   kernels get the smaller shared footprint (K2==8: 9216->4096 B) and the aliasing sync, changing
   occupancy on the T4s. Values are unchanged, but the report's "#1423: nothing moves on the T4s" and
   GPU-list item 6 (which covers only `SAGUARO_EXL3_WIN_TOK=1`) undersell it: add a plain-flags sm_75
   EXL3 answer-hash + speed comparison to the card round. - `src/core/glm_window.cu:723-734`: the
   empty-fetch skip (`d842b3f77`) changes verify-window routing whenever
   `SAGUARO_GLM_RAM_RESIDENT`/`--glm-ram-resident` is set with the all-CPU window (warm-check on by
   default); neither the report's defaults table nor its GPU list mentions it. If the live GLM profile
   uses that switch, this is a live-path change to card-check; if not, add one run with it set.
2. **`SAGUARO_EXL3_NO_VBMI2` reads the env differently from every other switch** -
   `src/kernels/cpu/exl3_cpu.cpp:1126-1131` disables only on a leading `1` (`v[0]=='1'`), while
   `SAGUARO_EXL3_WIN_TOK` (`src/kernels/cuda/exl3.cu:2797-2799`) and the rest use `atoi(v)!=0`;
   `=2`/`=true` silently fails to go back. Upstream's code; worth aligning on the next intake.
3. **Untested new math on this box** (the report says so; making it explicit for the card round): the
   VBMI2 K2=8 kernel (`src/kernels/cpu/exl3_cpu.cpp:161-345`) is picked only on AVX-512-VBMI2 CPUs -
   no CPU test here touches it, and the `glm_memory_test` additions cover the pin-cap helpers only
   (`tests/glm_memory_test.cpp:355-436`). The bit-exact claim rests on the upstream card runs plus the
   manager's with/without comparison.

**Low / nits**

4. `src/ds4/ds4_peer_vmm.hpp:145-148`: `wanted()` also honours the bare `DS4_PEER_VMM`, which the
   SETTINGS.md row (`docs/SETTINGS.md:1426`) never mentions - document it or drop the alias.
5. `src/ds4/ds4_model.cu:3080-3084`: `vmm_bufs` are deliberately never released ("with the process");
   fine for the serve process, a leak if DS4 ever gains in-process reload - one word in DIVERGENCE or
   the header comment would say so.
6. `src/core/glm_fast_path.cu:2402-2406`: the pinning-cap stderr line gained "(N GB kept free above
   it)" on every host, including the Linux feature-off path - log-text-only drift on an "unchanged"
   path (no answer or t1 SPEED_LINE impact).
7. The report's open question 1 is right: the re-landed pin-cap family deserves a `docs/DIVERGENCE.md`
   entry (the file is byte-unchanged here); without it the next intake can re-open the same hole.
8. `tools/ci/` (`check.sh`, `t1.py`) ships with no test of its own and was not runnable here (needs an
   engine); the `maya-*` exe fallback map in `tools/ci/t1.py:34-40` is deliberate back-compat.

## For the manager (GPU)

Coder's 8-item list stands; add: (a) plain-flags sm_75 EXL3 (no env): answer-hash and decode speed vs
the u87 build - the smem-union change above; (b) if the live GLM config uses `--glm-ram-resident`: one
DFlash window run exercising the new fetch skip; (c) run the rebuilt `glm_dflash_test`
(new `stage_on_device` branch, off and on) and `ik2_kernels_test` per u87's list.
