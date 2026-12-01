# U88 - upstream Project Maya v1.1.88 taken in

Coder role, 2026-12-01. Branch `saguaro/q1-u88-merge`, base `dev` at `ec560a762` (u87). Upstream tag
`v1.1.88` = `3ab51d48c`: 20 commits, 20 files, +1251/-91 (merge-base `840462141`, already ours via u87).
No GPU was touched here: everything below is a compile, a CPU-only test, or a read. The card list is at the end.

## The commits

| commit | what |
| --- | --- |
| `efa119f1b` | the merge of `3ab51d48c` - 8 files conflicted, all resolved, upstream's history kept |
| `223af311d` | the rename gate: what came in reads `SAGUARO_*`, tools/ci aimed at our names |
| `f5261db4b` | the three sm_75 build breaks the merge left, each named in its message |
| `43c6a4a94` | CHANGELOG: the 1.2.5 draft's v1.1.88 lines and the intake section |
| this report | the record; logs under `scratch/u88-*.log` |

`VERSION` stays `1.2.5-dev` (untouched; upstream's `1.1.88` line was refused at the merge).

## Every conflict, and how it went

- **`VERSION`** - ours: `1.2.5-dev`. A Maya release number does not apply here.
- **`CHANGELOG.md`** - ours at the merge (our upstream history stops at v1.1.50, so upstream's `## v1.1.88`
  section is not imported); our own lines are `43c6a4a94`.
- **`docs/SETTINGS.md`** - three conflicts, all in tables that diverged by name. (1) The GLM settings table:
  ours, plus upstream's `MAYA_GLM_KDA_GRAPH` wording change (#1403: only the drafter's capture layers launch
  directly) and its five new rows - `SAGUARO_EXL3_WIN_TOK`, `SAGUARO_GLM_WIN_CPU_MERGE`,
  `SAGUARO_GLM_WIN_ALLCPU_MAX_T`, `SAGUARO_GLM_WIN_STAGGER_MIN_T`, `SAGUARO_GLM_DFLASH_GPU_STAGE` - hand-taken
  with our names. (2) The DS4 CPU-lane table: ours plus the one new live row `SAGUARO_EXL3_NO_VBMI2`
  (#1422). Upstream's side of that hunk also carried `MAYA_DS4_COPY_ROOM`, `MAYA_DS4_CPU_SPLIT_COLS`,
  `MAYA_DS4_CPU_W16` and `MAYA_EXL3_AVX2_SHUF` - **not taken**: their code never survived our earlier intakes
  (grep: the names appear nowhere in `src/` here), and a doc row for a switch that arms nothing was exactly
  what the u85 review flagged (finding 4). The code is on the 1.2.6 wish list. (3) The `DS4_AR_P2P` section:
  **theirs** - it restores an AMD (#809) sentence and the `DS4_PEER_AR_PROBE_MS` row that an earlier
  ours-resolution had dropped while both switches stayed live in `src/ds4/ds4_model.cu` (`ds4_env` reads
  them; the HIP host-map branch is ours at `:3051`), and adds the new `SAGUARO_DS4_PEER_VMM` row.
- **`src/core/glm_memory.hpp`** - the two sides had forked: upstream carried the Windows pin-cap family
  (`reserve_hint`, `pin_cap_room`, `pin_cap_before_pool`, `pin_left_since`, `pin_cap_share`,
  `apu_shared_margin`, `drain_of`, `drain_reads_vram`), ours had the P125w score-row / lend-keep helpers and
  **none** of the pin-cap family. The file is now the union (the merge's users wanted the pin functions; the
  loss predates this intake - the u87 tree compiled because its `glm_fast_path.cu` regions were kept ours too).
  See Open questions.
- **`src/ds4/ds4_main.cpp`** - upstream's #1272 stopped-read take-back came in; its guard reads `abl` and
  `r.cold`, which this serve has no notion of (no per-request ablation, no `cold=` key), so the clause was
  dropped and said there in a comment. Everything else upstream touched went in clean.
- **`src/core/glm_window.cu`, `glm_fast_path.cu`, `glm_dflash.*`** - upstream's #1403 (per-layer capture gate),
  #1426 (`WIN_CPU_MERGE`, `WIN_ALLCPU_MAX_T`, `WIN_STAGGER_MIN_T`; the stagger keeps our plain-env form, not
  upstream's measured-`auto` mode this tree does not carry) and #1366 (Windows pinning budget). Our Turbo
  graph key (`key_turbo` from `seq_turbo`) stayed; upstream's `glmknob::` request-knob registry is not in this
  tree, so `GraphsOff` / `PromoteMin` do not gate our graphs.

## What v1.1.88 changed, and its default here

- **#1347 GLM spare demotion wait** - in, on by default; upstream: ~8% decode faster with part of the model in
  RAM, answers can differ on such layouts (same run to run), nothing changes with every expert in VRAM.
- **#1403 DFlash2 keeps CUDA graphs on the non-capture layers** - in, on; the answers are the same graphs on
  or off; `SAGUARO_GLM_KDA_GRAPH=0` off as ever (and our live GLM config keeps `=0` anyway).
- **prestage (#1227) then its revert (d9182006c)** - net v1.1.87 behaviour: a split's part prestages only with
  `SAGUARO_GLM_PRESTAGE`, default 0 on a split; our live config sets 64 on one part, unchanged.
- **#1366 Windows + NVIDIA pinning budget** - in; Windows-only code, we have no Windows+NVIDIA PC to run it.
- **#1424 `SAGUARO_GLM_DFLASH_GPU_STAGE=1`** - opt-in, **off by default**; answers can differ where part of the
  model is in RAM (the ring takes VRAM from the pool).
- **#1426 `SAGUARO_GLM_WIN_CPU_MERGE=1`, `SAGUARO_GLM_WIN_ALLCPU_MAX_T=<T>`, `SAGUARO_GLM_WIN_STAGGER_MIN_T=<T>`**
  - opt-in, **off / 2 by default** (the default is today's behaviour); CPU merge is exact, ALLCPU_MAX_T can
  shift tie-breaks when set.
- **#1423 EXL3 sm_120 kernels + `SAGUARO_EXL3_WIN_TOK=1`** - sm_120 gets its own layouts (not our cards);
  win_tok opt-in **off**, same per-token MMA arithmetic; the sm_75 build compiles it, nothing runs by default.
- **#1422 the EXL3 AVX-512 VBMI2 CPU kernel** - **on by default on CPUs that have VBMI2**, bit-for-bit the
  same as the path it replaces (`SAGUARO_EXL3_NO_VBMI2=1` back). Our Xeon hosts have no AVX-512: no effect on
  the T4 box; `exl3_cpu.cpp` compiled here, its runtime pick untested (no VBMI2 CPU).
- **#1238 `SAGUARO_DS4_PEER_VMM=1`** - opt-in, **off by default**; same transport, same sums; meant for a
  BAR1 smaller than the engine's VRAM per GPU, which our cards are not.
- **#1272 stopped-read take-back** - in, on; a prompt that continues a stopped state now takes back a kept
  conversation that covers clearly more of it (the fix's own case: 597K tokens kept, 590K read again before).
- **#1375 startup routing-table zeroing skip** - in, on; same answers (upstream took it, reverted it at
  v1.1.86, and it lands again now).
- **Inkling 2 Windows hot-scores rewrite** - in; Linux change is a comment only.
- **`tools/ci/` (check.sh, t1.py, prompt2k.txt, README)** - in; the setting names in the docs and prompt file
  were renamed to `SAGUARO_*` and the results folder to `~/saguaro-ci`.

## The rename gate

`tools/saguaro/rename_upstream.py --check` was red after the merge (the new `tools/ci` files and the re-landed
`SAGUARO_GLM_PIN_*` names); the gate rewrote them, and the hand-fixes covered the names it refuses as
collisions (`MAYA_DS4_PEER_VMM` / `_HIP_PEER_AR`, `MAYA_EXL3_WIN_TOK` / `_NO_VBMI2` in code and docs). The bare
`IK2_*` sweep found nothing new - the merge's only bare `IK2_*` hits are pre-existing kernel macros
(`IK2_SUB`, `IK2_SM75`, ...), not settings. `tools/check_hip_compat.py` OK. `--check` now exits 0.

## What was run here, and with what

Build: CUDA sm_75, nvcc 13.1, new folder `scratch/u88-sm75-cuda` (`-DSAGUARO_QFN=OFF`), zero errors after
one build fix (`ram_headroom_b`, which the re-landed #1366/#924 block asks for; commit `f5261db4b`).
`MAYA_BUILD_TESTS=ON`: `saguaro-glm`, `saguaro-ds4`, `saguaro-ik2`, `glm_memory_test` (with the new pin-cap
checks), `glm_dflash_test`, `ik2_tier_test`, `ik2_cpu_test`, `ik2_kernels_test` and the ds4 row tests all
built. The known warnings only.

| check | result |
| --- | --- |
| `serve.test_server` | **OK, 214** |
| `serve.test_update` (re-run after the CHANGELOG commits) | **OK, 17** |
| `serve.test_inkling2_frontend` | **OK, 45** (1 skip, pre-existing: #807's `checked_config_effort`) |
| `glm_memory_test` (CPU) - covers the re-landed pin-cap family + #1366's budget helpers | **ok** |
| `ik2_tier_test`, `ik2_cpu_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `ds4_iq_host_test` (CPU) | **ok**, one at a time |
| `tools` discover (tools/ci came in; its own test files are none) | **OK, 1538** (skipped=84) |
| `tools/saguaro/rename_upstream.py --check`, `tools/check_hip_compat.py` | **OK** |
| `tools/hip_syntax_check.py`, gfx1201 | **81 of 86 clean** - the five failures are this tree's unbuilt files (`src/ling`'s three need a `-Isrc/hy4` no target passes; `glmd_batch.cu` / `glmd_dec.cu` need M1-dropped glm-dsa headers), failing identically at the base; everything this intake touched compiles HIP-clean |

Logs: `scratch/u88-*.log`. `serve/qfn_engine.py` and `engines/qfn/` are byte-unchanged; nothing here ran a
GPU.

## Left for the manager (GPU)

1. **GLM #1347 on a rig with part of the model in RAM** (the live T4 GLM profile is exactly that): decode
   speed before/after (upstream: ~8%), the answers stable run to run, and note any drift vs the u87 build
   (KL card: this is the answer-changing one of the batch).
2. **GLM #1403** only where `SAGUARO_GLM_KDA_GRAPH` is on: with the DFlash2 drafter loaded, the non-capture
   layers now replay graphs; same answers graphs on/off. Our live config keeps `=0`, so this is a
   card-config test, not a live change.
3. **#1272**: stop a long DeepSeek read, then send a prompt that continues the conversation - the kept slot
   comes back instead of the whole prompt re-reading (the monitor's read-tokens figure is the tell).
4. **#1375 + #1238**: a plain DeepSeek load (startup unchanged, `SAGUARO_DS4_PEER_VMM` unset keeps the old
   transport); one run with `SAGUARO_DS4_PEER_VMM=1` on the T4 pair should log the per-allocation grant and
   answer identically (our BAR1 is large, so this tests the code path, not the card case).
5. **`SAGUARO_GLM_WIN_CPU_MERGE=1` / `SAGUARO_GLM_WIN_ALLCPU_MAX_T=<T>`** (a one-socket DFlash2 rig): the CPU
   merge is exact, ALLCPU_MAX_T may shift tie-breaks - same greedy tokens expected for the merge only.
   `SAGUARO_GLM_DFLASH_GPU_STAGE=1`: answers may differ where part of the model is in RAM - it is opt-in.
6. **EXL3 packs on sm_75 with `SAGUARO_EXL3_WIN_TOK=1`** (window kernels; same arithmetic expected) and, if a
   VBMI2 CPU is around, the #1422 kernel with and without `SAGUARO_EXL3_NO_VBMI2` (bit-identical expected;
   untestable on this box - no AVX-512).
7. **Windows** (if any card runs Windows): GLM starting with the automatic RAM tier under the new pinning
   budget (#1366, the RTX 3090 report), and Inkling 2's hot-score file actually updating across rounds.
8. `ik2_kernels_test` was rebuilt unchanged - u87's card list still applies, no new cases this intake.

## PR-eval-3's take-now, against v1.1.88

`git merge-base --is-ancestor` says **none** of #1417 (`origin/pr/1417` = `4b0b6ea46`, lane idle-spin clock),
#1413 (`8870baa98`, dense one-token Q4_K GEMVs), #1428 (`62414ff05`, `DS4_EXL3_NT`) or #1412 (`e0f6d3e23`,
serve GLM-markup guard) is in `v1.1.88`, and no same-subject commit exists in its history. **pr-take-3 should
skip none of the four.** (For contrast, pr-eval-3's already-upstream set - #1422/#1423/#1424/#1426 - is in
v1.1.88 and now in dev, so a re-take of those would be redundant.)

## Open questions

1. **The Windows pin-cap family was missing from our tree** (all of `pin_cap_room`, `pin_cap_before_pool`,
   `pin_left_since`, `pin_cap_share`, `apu_shared_margin`, `drain_of`, `drain_reads_vram` and their users in
   `glm_fast_path.cu`, plus `ram_headroom_b`). It is not listed in `docs/DIVERGENCE.md` as a drop, so this
   reads as a lost resolution from the u85-era GLM merge (g6) rather than a decision; the intake restored the
   union. Worth a DIVERGENCE entry confirming upstream's copy is now live, so the next intake does not "keep
   ours" into the same hole.
2. **`glmknob`**: upstream's request-knob registry (v1.1.7x) never entered our tree, so per-request
   `graphs=0` / `promote_min` ride on our `SeqTurbo` graph key instead. If we ever port it, the #1403 hunks
   here are the anchor points.
3. **#1272's guard** lost `!abl && !r.cold` (no such keys here). If per-request ablation or `cold=` land,
   re-read that comment: the take-back must not swallow a cold read again.
4. The `tools/ci` T1 tool reads `saguaro-*.json` configs and defaults to `~/saguaro-ci`; the manager may want
   its `--results` path under `/opt/llm/var` instead when it gets used for real.

## The commits

- `efa119f1b` the merge of v1.1.88 - every conflict resolved as above, upstream's history kept
- `223af311d` the rename gate (settings, tools/ci, the collision names by hand)
- `f5261db4b` the sm_75 build fixes (`ram_headroom_b`; the #1272 guard's clause, said in a comment)
- `43c6a4a94` CHANGELOG: the 1.2.5 draft's v1.1.88 lines and the intake section (VERSION stays `1.2.5-dev`)
- this report
