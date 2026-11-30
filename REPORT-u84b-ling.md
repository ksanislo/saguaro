# U84b - Ling-3.2-air as a Saguaro model (Saguaro 1.2.5)

Branch `saguaro/q1-u84b-ling`, cut from dev (`saguaro/qfn-first` at `d7a133c64`).
Base per the plan: `saguaro/q1-u84a-merge` (`bccf5698f`, review round 5 = MERGE-WITH-NITS - passed), which
carries the upstream `maya-ling` engine files. Since the branch was cut from dev *after* U84a's own dev merge
(`6bbb9f7c4`) but without the intake, step 0 merges U84a in (see below).

## Step 0 - the merge (done, `f3608f747`)

`git merge saguaro/q1-u84a-merge`: 119 files, two conflicts, both additive:

- `CMakeLists.txt` - dev's `hy4_elastic_test` (G3) kept beside the intake's `hy4_pstream_test` /
  `hy4_snap_test`.
- `src/hy4/hy4_model.cu` `~Impl` - the intake brings upstream's `HY4_PP` `StageHost sh[2]` (dev had the flat
  Impl members): the teardown takes upstream's `sh[0].h_w ... sh[0].h_pmap2` frees around dev's G3
  elastic-arena release/close + eager `kv_host` frees. Nothing else about G3/G4/G10 moves.

After the merge: `py_compile` over every arriving Python file clean, `serve.test_server` 197 OK (same as the
pre-merge baseline). What the merge delivers for U84b: `src/ling/*` (15 files), `tools/ling/*`
(chat template, `download.json`, `convert_mmproj.py`, `exactness_check.py`, `chat_golden.json`),
`tools/ling_fit.py`, `tools/test_ling_fit.py`, `tests/ling_unit_test.cpp` (+ the CUDA-side
`ling_kernels_test.cu`, `ling_mixed_gu_test.cu`, `ling_gu_clamp_test.cpp`), `data/expert-profile-ling32.bin`,
`ref/ling.py`, `docs/LING.md`. No Saguaro-side wiring arrived: no ling in `saguaro.py`,
`tools/maya_quants.py`, `CMakeLists.txt`, `serve/` or `docs/MODELS.md` - that is step 2.

## Step 1 - the upstream wiring vs ours (file:line)

Upstream references are `v1.1.84` (the tag U84a took); ours are this branch's files as they stand now.

### What upstream v1.1.84 wires, and where

- **Build target** `v1.1.84:CMakeLists.txt:1204-1283`: `option(MAYA_LING_WINDOWS ...)` (:1204), the sm_70 arch
  filter (:1209-1234, "needs sm_70 or newer" :1232), Windows-AMD refusal (:1238), `add_executable(maya-ling
  src/ling/ling_main.cu ... src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp src/kernels/cuda/glmd_dec.cu
  glmd_batch.cu src/ds4/ds4_iq.cu ds4_iq_cpu.cpp ds4_lane_parity.cpp ds4_gguf_cpu.cpp ds4_lt.cu)` (:1241-1245),
  `-ffp-contract=off` on `ling_parity.cpp` (:1246-1250), defines `MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS
  MAYA_LING_SWIGLU` target-only (:1259), HIP hipBLASLt branch (:1263-1266), and the GPU tests
  `ling_kernels_test` / `ling_mixed_gu_test` (:1268-1283) + host `ling_unit_test` (:1285+).
  **The trap U84a recorded**: the target compiles `src/kernels/cuda/glmd_dec.cu` / `glmd_batch.cu`, which
  include `glmd_arch.cuh`, `glmd_had.cuh`, `glmd_rope.cuh`, `glmd_f16_guard.hpp`, `glmd_route.hpp` and
  `maya/core/glm_env.hpp` - none in this tree ("a trap if U84b wires them", U84a REPORT, "Half-ported
  upstream files no build names"). Step 2 takes those headers from v1.1.84 (they are needed by nothing else;
  no GLM-DSA target grows).
- **Setup** `v1.1.84:maya.py` (our `saguaro.py` is the same program, renamed and diverged):
  constants `LING_EXE` :886, `LING`/`LING_MODEL_NAME`/`LING_DIR`/`LING_PROFILE`/`LING_SHOWN`/`LING_TEMPLATE`/
  `LING_TOKENIZER_TOOLS`/`LING_MANIFEST`/`LING_QUANTS`/`LING_LOCAL` :894-903; `exe_for_target` :913-914;
  `select_build_backend` :1118,1125; AMD pictures on :1775 (`check_hip_pc(text_only=...)`); `check_parallel`
  :2105; `choose_family` :2121; the model-question row :2190-2193 (`ling_published`, `ling_about`);
  `ENGINE_TARGETS` :3254; `mixed_builds` :3404,3439-3455; `refresh_mixed_builds` target map :3481-3483;
  `ENGINE_PROCESSES` :5448; reset-calibration dispatch :5517-5518 (`reset_ling_calibration`); the start check's
   `--gguf` flag :6802-6807; the log's report-line regex `^maya-ling:|^ling ` :7071; family -> build target
   :7282; the thinking-off chat template for the tokenizer check :7310-7313; the `set_up` dispatch :7752-7753;
   and the whole section :12188-12616 (the Ling block runs to the end of `set_up_and_serve`; the
   `main` header follows at :12619): `ling_table`/`ling_listed`/`ling_published`, `named_quants`, `ling_entry`,
  `ling_about`, `ling_choose_quant`, `ling_model_step`, `ling_avx2_available`,
  `ling_find_gguf_and_mmproj`, `ling_tokenizer_step`, `LING_KEPT_FLAGS`, `ling_drafting`, `ling_memory`,
  `ling_gguf_gib`, `write_config_ling` (config `maya-ling-3.2-air-<size>.json` via `Q.config_stem`),
  `reset_ling_calibration`, `set_up_ling` (steps 1-8), `ling_vision_model`, `ling_vision_step`; `model_option`
  ling branch :12655-12662 (`def model_option` itself starts at :12624).
- **Quant names** `v1.1.84:tools/maya_quants.py`: `FAMILIES` + `"ling"` :19, `MODEL` :24, `SHOWN` :27,
  `MODEL_DEFAULTS["ling"]` (temperature 1.0, top-p 0.95, top-k 20; effort "high") :65-69, `QUANTS` rows
  :226-228 (`ling-3.2-air-maya-s/-m/-l`), `config_stem` :302-303 (`maya-ling-3.2-air-maya-s`), `resolve`
  :330-331, `family_of` :348-349 (`exe.startswith("maya-ling")`), the `config_key` ling hunk :380-381 (`tier_of` :148 has no Ling code).
- **Models page** `v1.1.84:serve/models.py`: `CONTEXT_TESTED["ling"]=262144` :55; `ling_fit` import +
  `LING_CONTEXTS` + `LING_KEYS` :93-95; `LING_NOT_YET` (:1159-1175); `LING_OFF` (:1142); model dir from
  `--gguf/-m` :173-174; trained context :215; context from `--gguf/--model/-m` :259-262; `ling_draft_of`
  :359-366; `options_of` (draft on/none, images from `--mmproj`, kv f16/q8) :467-469; `settings_of` context
  via `--ctx` :498-499 and ling defaults :522-526; `update()` known keys :637 + `LING_NOT_YET` :651-655;
  args rewrite (gpus -> `--gpus`, `--ctx`, `--kv`, `--drafting`) :796-818; engine-kind word :1076; the fit
  panel from `ling_fit.plan` :1109-1136; context list :1145.
- **Server** `v1.1.84:serve/server.py`: `ling_vision` import :62; `REPORT_LINES` :256; `ling_restore_points`
  :1029-1050 (restore points from the tokenized conversation); `--ctx` as context flag for a `maya-ling` exe
  :1248; no `--layer-split` for ik2/ling :2568; `INFO spec=` :3009-3012; `<|role_end|>` stop :3145;
  `ling_human_seq` :3154; restore points feed :5286-5288; vision-in-engine :8403-8409; thinking levels
  none/high :8476; tool-call template source :8526-8531. Pictures: `serve/ling_vision.py` (+
  `serve/test_ling_vision.py`, `serve/ling_shared_golden_v1180.json`) - the server resizes and writes MMI1,
  the engine runs the tower (0 permanent VRAM).
- **Docs**: `v1.1.84:docs/MEMORY.md:48` (the Ling-3.2-air Maya-S row), :60 (footnote 5: AMD Linux, RDNA
  3/3.5/4), :62 (the Ling-3.2-air section). `docs/MODELS.md` upstream has **no** Ling section.
- **Tests upstream ships with the wiring** (U84a deferred them here): `tools/test_setup_ling.py`
  (upstream `0962546bb`), `tools/test_win_cpu_guard.py` (`f8639370a`), the ling hunks in
  `tools/test_maya_quants.py` / `tools/test_maya_refresh_targets.py`, and the `serve.models` parity test in
  `tools/test_ling_fit.py` (U84a set aside: no ling family then).

### How Hy4-Flash / Inkling are wired here (the pattern step 2 follows)

- **Names**: `saguaro.py:751-757` (`HY4 = Q.MODEL["hy4"]`, `HY4_EXE = BUILD/"saguaro-hy4"`,
  `HY4_TARGET = "maya-hy4"` - "the CMake target keeps its old name; the program is saguaro-hy4"),
  `saguaro.py:766-773` (`IK2_*`, `IK2_TARGET = "saguaro-ik2"` - the newer engines carry their target *and*
  program name), `FAMILIES`/`FAMILY_SHOWN`/`NO_ENGINE` `saguaro.py:776-790`, `exe_for_target`
  `saguaro.py:797-800`, `family_target` `saguaro.py:803-806`, the program-rename tables
  `saguaro.py:1063-1066` (`PROG_NAMES`), `select_build_backend` `saguaro.py:1112-1117`.
- **Setup flow**: `PARALLEL_FAMILIES`/`check_parallel` `saguaro.py:2202-2211`, `choose_family`
  `saguaro.py:2214-2272` (the model-question rows must parallel `FAMILIES`), `family_fit`
  `saguaro.py:8903-8929`, `build_step` `saguaro.py:2857`, the start-refresh target map
  `saguaro.py:2894-2896`, the reset/drafting hooks `saguaro.py:4774-4795`, the start check's per-family GGUF
  flag `saguaro.py:5185-5194`, the chat-template branch `saguaro.py:5678`, `set_up` dispatch `saguaro.py:6010`,
  the Hy4/Inkling sections `saguaro.py:9240-9299` / `9298-9870`, `model_option` `saguaro.py:9872-9910`,
  `--ik2-quant` `saguaro.py:10102`.
- **Quant names**: `tools/maya_quants.py:19` (`FAMILIES`), :22-25 (`MODEL`/`SHOWN`), :48-53
  (`MODEL_DEFAULTS`), :146-148 (the quant's own name on screen), :190-206 (ids + setup ids), :208-243
  (`setup_id`/`full_name`/`shown`/`config_stem` - `saguaro-inkling-2-mini...`), :244-275 (`resolve`),
  :278-292 (`family_of`, reads `exe.startswith(("maya-ik2", "saguaro-ik2"))`).
- **Build**: `CMakeLists.txt:832-834` (`maya-hy4` + `OUTPUT_NAME saguaro-hy4`), `CMakeLists.txt:1001-1090`
  (the `saguaro-ik2` block: the sm_60 filter :1026, the target :1048-1061, the archs message :1090) - the
  closest precedent for a GGUF-reading engine.
- **Models page**: `serve/models.py:63-65` (`IK2_CONTEXTS`, `CONTEXT_TESTED`), :91 (`IK2_KEYS`), :179-186
  (`family`), :203-213 (the ik2 GGUF/dir), :376-384/:411-414 (`options_of`/`settings_of`), :530 (known keys),
  :970 (context list).
- **Server**: `serve/server.py:27` (`engine_kind`), :84 (`NO_LIVE_TURBO`), :1541 (the ik2 GGUF for `/props`),
  the per-kind INFO/keep-read branches :1646-1685, the vision wiring `serve/hy4_vision.py` (the same
  in-engine-tower shape Ling uses; our `serve/mm3_vision.py` writes the MMI1 `ling_vision` needs).
- **Docs**: `docs/MODELS.md:9-19` (the TOC: a section per model, Hy4 at :179, Inkling at :196) and the
  README table rows (`README.md:71-78`).

### Decisions for step 2 (recorded before doing them)

1. **Names**: binary `saguaro-ling` (the plan), CMake target `saguaro-ling` as `saguaro-ik2` does;
   `LING_EXE = BUILD/"saguaro-ling"`, `LING_DIR = "saguaro-ling"`, config stem `saguaro-ling-3.2-air-<size>`
   (our `Q.config_stem` style, like `saguaro-inkling-2-mini`). The engine's own log text (arrived from
   upstream, renamed by the intake where it says `saguaro ling:` / `ling ...`) is left as the engine prints
   it; the server-side regexes match what it prints, not upstream's `maya-ling` strings.
2. **The engine stays upstream's**: no edits to `src/ling/*`; `MAYA_LING_SWIGLU` stays a target-only define;
   `MAYA_LING_WINDOWS` becomes `SAGUARO_LING_WINDOWS` (a build option, off the rename tool's env-knob gate).
   All engine opt-ins stay default-off.
3. **serve/server.py scope = the engine kind**: `--ctx`/`--gguf` flag handling, the family maps,
   the report-line regex, `NO_LIVE_TURBO`, `/props`, the fit panel - the places a `saguaro-ling` config must
   be understood for the server to run it. The upstream restore-points/`ling_vision` picture pipeline and
   thinking-level plumbing ride with the deeper serve port (#1271 etc. in the U84a list), not with this plan;
   pictures come later the same way Inkling's took their turn.
4. **docs/MODELS.md row: yes; docs/MEMORY.md: no such file here** (upstream has one, :48/:60/:62, and this branch's tree has had it twice: the v1.1.84 intake brought it in
   with the rename applied and the Ling rows (`git cat-file -e 82193cf5a^2:docs/MEMORY.md` succeeds; the intake
   commits are ed251f755 and 188caf9d3), and the step-0 merge 82193cf5a dropped it again - `git log --follow`
   hides merge-side drops, which is why the first draft's check came up empty. So the file's absence here is a
   merge decision, not a rename casualty; the README table + `docs/MODELS.md` carry those facts here). The Ling row goes there instead, and the
   README table gets one too; open question: whether the manager wants `docs/MEMORY.md` revived.
5. **Setup deferrals from U84a that step 2 resolves**: `tools/test_setup_ling.py` re-taken *with* the wiring
   it tests (adapted: `import saguaro as maya` is what our tools tests already do - see
   `tools/test_maya_parallel.py:13`), the `test_maya_quants`/`test_maya_refresh_targets` ling hunks become
   valid again; the `482ea7d2b` (#992) kept-ours files (`setup.py`, vswhere) stay untouched - that decision
   is orthogonal to Ling and
   stays deferred (open question, recorded).
6. **NO_ENGINE**: ling runs on AMD Linux (RDNA 3/3.5/4) per upstream and its HIP syntax check must build;
   on Windows it is NVIDIA only (upstream CMake), on Metal it does not exist - `NO_ENGINE["metal"]` covers
   that with the existing dict comprehension automatically once `ling` joins `FAMILIES`.

## Step 2 - the wiring

Landed as `f9b953f24` (2b-1: CMake + the six headers), `88708b366` (2b-2: saguaro.py + the tools tests),
`8f4fa5b3a` (2c: serve + docs) and `0953fc94e` (nit 6: serve/test_server.py's main block to EOF), on the review's
decisions with these adaptations to this tree (each said where it differs from v1.1.84):

- **2b-1**: the `saguaro-ling` block is upstream's `maya-ling` block with the target and exe renamed and decision 2
  carried out - the Windows option is `SAGUARO_LING_WINDOWS` (a build option: nothing gates it as an env knob) -
  the sm_70+ arch filter, the three GPU tests + `ling_unit_test` + `ling_gu_clamp_test` beside the ds4
  CPU rows; the six headers arrived with it (glm_env.hpp with the `SAGUARO_GLM_NO_REUSE` and `saguaro:` renames,
  glmd_f16_guard/glmd_route.hpp, glmd_arch/glmd_had/glmd_rope.cuh - each diff-checked against `82193cf5a^2`:
  identical but for the rename layer).
- **2b-2 (saguaro.py)**: `LING_*` constants after the IK2 block (exe `saguaro-ling`, target `saguaro-ling`, folder
  `saguaro-ling`, config stem via `Q.config_stem` -> `saguaro-ling-3.2-air-maya-s.json`); `ling` in `FAMILIES`
  between `hy4` and `ik2` (its picker row there, `FAMILY_SHOWN` with it, `NO_ENGINE["metal"]` covers it by the
  existing comprehension - decision 6); `exe_for_target`/`family_target`/`refresh_engine`'s own-map; `check_pc`'s
  min_cc arm (`LINGF.MIN_CC` = 70); the whole setup section ported and adapted: no `fit_recommendation` here
  (`ling_choose_quant` sizes by VRAM+RAM itself), no `hy4_apu_gib`/`hip_reserve_mib`/`apu_margin_gb` here
  (`ling_memory` and the AMD `--reserve-gb` use this tree's `ik2_amd_room` + `gpu_reserve_mib`, the max(8 GB, 10%)
  APU margin inline), no `keep_server_settings`/`keep_config_backups`/`N.env_out` here (`write_config_ling` keeps
  port/host/key/env/the kept flags the way `write_config_ik2` does - one deviation worth saying: upstream also
  writes a `.bak` of the config before; this tree keeps none for any model, so none for Ling); `model_option`'s
  ling branch carries upstream's guard whole (v1.1.84 maya.py:12655-12662 - the MiniMax fallback of review fix 2 is
  unreachable from a `ling*` name now, and an unlisted size is refused by name with the `--model-dir` way out);
  `named_quants()` now gates both the --model error list and the --model help (the review's "widened strings");
  the start check's `--gguf`, `REPORT_LINES`'s `^saguaro ling:|^ling ...` (what our engine prints), the thinking-off
  chat-template arm, `calibrate_config` -> `reset_ling_calibration`, the speed-calibration skip.
- **2c (serve + docs)**: the Models page reads and writes a `saguaro-ling` config (settings/options/apply limited to
  the flags the engine parses - `--gpus`, `--kv`, `--drafting`, `--vision`, `--prefill-chunk`, `--cpu-threads`;
  `--ctx` as its other context flag; one-at-a-time through this tree's `ONE_AT_A_TIME`, the shape of upstream's
  `LING_OFF`/`LING_NOT_YET` here); the server's `engine_kind` stays "line" for it (its doc says so), REPORT_LINES,
  `NO_LIVE_TURBO` (its GEN keys are plain sampling - no `cvec=`), `speculation_modes` reading its `INFO spec=`,
  `--ctx` in the two context-save sites, and `--layer-split` kept out of its starts at both sites (like `saguaro-ik2`);
  `serve/model_pull.py`'s catalog rows appear only once a size is pinned, sized from the table (36.9/46.0/59.2 GB).
  Not ported with this scope decision: upstream's `ling_fit` fit panel on the Models page (this tree's page renders
  no fit panel for any model) and the restore-points / picture-pipeline serve work (decision 3 - later, as
  Inkling's pictures took their turn).
- **Tests**: `tools/test_maya_quants.py` IDS gets the three ling rows (the CI tools step of review fix 3 is green -
  26 OK), `tools/test_maya_refresh_targets.py` gets the ling target hunk (3 OK), and `tools/test_setup_ling.py` is
  re-taken from upstream (0962546bb) adapted to this tree: 32 tests OK (its `Catalog` class stays out - this tree's
  `model_pull.catalog` has a different signature and gets its ling rows in 2c, not upstream's table test).

## Step 3 - the gate

The record of what the build gate says, and of the engine port it waits on. Round 1 ran it in a fresh
`scratch/u84b-sm75b` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA on, HIP off, nvcc 13.1); round 2 re-ran the
object build in a fresh sm_75 configure, `scratch/u84b-review-cfg` (`ninja -k 0 saguaro-ling`,
logs `scratch/r2-ling-target.log` and `scratch/r2-ling-target2.log`, the single-TU checks with CMake's own flags in
`scratch/r2-objcheck.log`).

- **The default build** (the thing U84a's review round said the branch broke): 338 targets, no `saguaro-ling` among
  them - the five ling targets are `EXCLUDE_FROM_ALL` and re-verified here after every CMake edit
  (`cmake -S . -B scratch/u84b-review-cfg` over the edited file: rc=0, and `ninja -n | grep -c saguaro-ling` is 0 -
  the target is there for `--target saguaro-ling` and is in no one's default plan; the only "ling" lines a
  case-insensitive grep finds are `strata_inkling.cpp.o` and the build_id line of the worktree's own path).
- **`saguaro-hy4`** (the one hard merge conflict, `~Impl`'s `StageHost` / G3 resolution): compiles and links at
  sm_75 - `hy4_model.cu.o` and `Linking CXX executable saguaro-hy4`, rc=0 (`scratch/u84b-hy4-build.log`,
  `scratch/u84b-all-build.log`). The merge is not owed a build any more.
- **`saguaro-ling`: does not build in this tree, so its five targets stay `EXCLUDE_FROM_ALL` and its model is not
  offered** (`LING_PORT_PENDING`, round 2's fix 3 - README, docs/MODELS.md, docs/AMD_SAGUARO.md, the picker, the
  Models-page catalog and `--model`'s help all say so, and the setup stops in step 1 before it builds or downloads).
  Round 1's own "final" attempt never finished a pass: `scratch/ling-final.rc` is `RC=124` (a timeout), and the three
  gaps its note named were two wrong claims and a real one. What the build actually says, at
  this HEAD with the seventh header in (12 of the 14 objects, `glmd_dec.cu` and `glmd_batch.cu` among them, compile):
  1. `src/ling/ling_model.cu` wants `maya::ds4::gguf::iq::mv_heads` at :2127, :2142, :4108 and :4130. Its
     `#include "ds4_iq.cuh"` resolves to the flat `src/ds4/ds4_iq.cuh`, which declares `mv` (:165) and no
     `mv_heads`; this tree carries `mv_heads` only in its nested `src/hy4/ds4/ds4_iq.cuh:168` (and `ds4_iq.cu`
     there), where `hy4_model.cu:5543` uses it, while upstream's `v1.1.84:src/ds4/ds4_iq.cuh:168` has it in the flat
     header the engine expects. Port item: bring the heads GEMV into the flat `src/ds4` lane.
  2. `src/ling/ling_parity.cpp` reads both copies of `ds4_gguf_cpu.hpp` in one TU - its own
     `#include "ds4_gguf_cpu.hpp"` the flat `src/ds4` one, and `ling_parity.hpp:5` → `src/hy4/hy4_lane.hpp:15` the
     nested `src/hy4/ds4` one - and they define the same `maya::ds4::gguf` entities twice: `kMxCpuMaxN`, `IqCpu`,
     `MxTier`, `mx_act_bytes`, `mx_quant`, and `mx_rows_tier`'s default argument (`-fpermissive`). Port item: one
     header for both engines (the nested copy's `iq_cpu_q4x_*` lane, `src/hy4/ds4/ds4_gguf_cpu.hpp:86`, is the
     part the flat one does not have).
  Not port gaps, and round 1 said them wrongly: `ds4_iq::mma_run` appears nowhere in `src/ling` (so the
  `dsmm_run`-era story is moot), and `ds4_iq.cuh` is *not* missing from this target's include path (`src/ds4` is in
  `target_include_directories`, `CMakeLists.txt:1155`, the same list as `v1.1.84:CMakeLists.txt:1248`). The one real
  thing round 1's first item named - `glm_env.hpp:16` including the intake's seventh header,
  `maya/platform/env_alias.hpp` - landed in `9254cdda0`, which is what moved `glmd_dec.cu.o` and `glmd_batch.cu.o`
  from "fatal error" to compiled. `FIX-REPORT-u84b.md` carries the same list as the port tracker `CMakeLists.txt`
  points at.
- **HIP syntax check**: owed, as in every U84a round - this box has no ROCm, so `gfx1100` / `gfx1201` were not
  checked here. It is doubly owed now that the CUDA side does not compile either: whoever lands the port runs both.
- **The setup's dry run**: `--setup --dry-run` does not exist in `saguaro.py` (the plan's "if it exists"), so the
  steps are exercised by `tools/test_setup_ling.py` instead; and since round 2 the setup refuses a Ling setup in
  step 1, so the "dry run" every user gets is `LING_PORT_PENDING`'s one line with nothing built or downloaded.
- **Tests**, one module at a time at this HEAD: `serve.test_server` 197 OK (the `-m` path, round 1's nit 6 holds),
  `tools.test_maya_quants` 26 OK (1 env skip - round 1's record said 32, which is wrong: the module has 26 tests and
  skips one here), `tools.test_setup_ling` 33 OK (1 Windows-only skip; its two new picker cases are round 2's fix 3),
  `tools.test_maya_refresh_targets` 3 OK, `tools.test_docs_new_engines` 7 OK, `tools.test_ling_fit` 12 OK (planner +
  the serve/models.py parity class round 2 restored).
