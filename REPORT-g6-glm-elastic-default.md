# REPORT-g6-glm-elastic-default — GLM-5.3: elastic contexts/K-V on by default, the 1M menu (Saguaro 1.2.5)

Worktree on top of dev `a065bb515`. Commits: `b7c1cd03b` (engine), `62a8b862b` (setup + dashboard mirror),
`eccd10de6` (docs), this report. No server started, no GPU touched. Line numbers read the committed tree.
The audit basis is `ref/REPORT-a1-engine-parity.md`, GLM row + its gap 3 (elastic opt-in) and gap 4 (the menu).

## 1. What changed

### 1.1 Engine: the switch flipped, nothing else moved (`b7c1cd03b`)

> Read this section as `b7c1cd03b`'s scope. Card batch 8's `4862eea97` moved one more thing afterwards: the
> pooled indexer keys (`dsa_pool_`) left the static state arena for a side arena per part on **every** fast
> load - elastic, an explicit `SAGUARO_GLM_ELASTIC=0`, HIP and `--kv-streaming` alike - starting at
> `kPoolCachePositions` (32768 positions') pools and doubling toward the ceiling as a conversation passes
> them, with one `glm pool: ... start at` line per part at the load. Rows move, answers do not (a row is
> written before any kernel reads it); the byte-identical path is the reference one (`SAGUARO_GLM_SLOW`).
> FIX-REPORT.md and REVIEW-RESULT's Low 2 carry that deviation.

- **The load gate** (`src/core/glm_model.cu:3686-3697`): `SAGUARO_GLM_ELASTIC` unset now means ON - the
  fast path's `load_pack` reserves the whole context and backs its context-sized DSA caches as they fill
  (`el_create`, `src/core/glm_multi.cu:450`); an explicit off word - `0`, `00`, `0.5`, the empty string,
  `off`, `no`, `false` (any case) - turns it back off (`glm_env_default_on`, `src/core/glm_memory.hpp:303`,
  every word checked in `tests/glm_memory_test.cpp:143-164`). The reading is this switch's own, not its
  neighbours': `SAGUARO_GLM_ELASTIC_POOL` still uses atoi's `!= 0` (`glm_model.cu:1850,3908` - `=on` there means
  OFF, the review's Low 5), and QFN's house pattern `SAGUARO_KV_VRAM_ELASTIC` only refuses a leading zero
  (`v[0] != '0'`, `engines/qfn/src/program/generate.cpp:227`), so `=no`/`=false` stay ON on QFN and OFF here.
  CUDA-only as ever: on HIP the unset environment still asks for nothing (the `#if MAYA_USE_HIP` branch is
  the old opt-in condition), so AMD loads stay quiet about a feature it does not have; an explicit `=1`
  there still prints `glm elastic: not on HIP - static state` (`glm_model.cu:3724`).
- **The auto-split estimate** (`glm_search_bounds`, `src/core/glm_model.cu:1741-1750`): prices the elastic
  state layout with the same "off unless said" reading, and on HIP prices the static layout whatever the
  environment says - the layout `load_pack` actually builds there (before, an explicit `=1` on a HIP split
  priced a layout that never loaded).
- Everything else is the feature as shipped: the multi-sequence reservations ride the first one
  (`seq_alloc_arenas`: every `SAGUARO_GLM_SEQS` sequence reserves when `el_` is non-empty,
  `glm_multi.cu:821-831`); the default budget stays 0.25 GB per card with the elastic expert pool lending
  its slots (`glm_model.cu:3714-3719`); `--kv-streaming` still wins - its caches mind their own VRAM and
  the load says `glm elastic: CUDA0 off with --kv-streaming` (`glm_model.cu:3698-3699`); a failed
  `el_create` (no VMM, old driver) still falls back to the static carve with one stderr line.
  Comments updated at `glm_multi.cu:448-449` and `include/maya/core/glm_model.hpp:924-925`.

### 1.2 Setup and configs follow (`62a8b862b`)

- **The menu** (`saguaro.py:131-137`): `CONTEXTS = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]` -
  GLM-5.3-Flash's own reach, which the engine and its benchmark rows run (README.md:35, the 1M lines from
  :113 on). With the elastic context on by default a position the chat does not use costs no VRAM, so
  memory alone stops the menu. The Mac engine (`maya-metal`, ggml) keeps the measured list as
  `GLM_METAL_CONTEXTS` (`saguaro.py:136`), picked at the one call site (`saguaro.py:6051-6053`) - the way
  the QFN Metal menu caps at 262144 (`saguaro.py:8725`). `DEFAULT_CONTEXT` (32768) and the Maya-XS 128K
  recommendation (`recommended_context`) are unchanged.
- **The HIP config writer** (`saguaro.py:4159-4162`): `write_config`'s `hip_env` block now writes
  `"SAGUARO_GLM_ELASTIC": "0"` - the engine has no elastic on HIP (`glm_multi.cu:451-456`), so the AMD
  config states the static state as its choice instead of leaving it to an engine fallback line. CUDA
  configs write nothing: the default is the new default. A CUDA config that keeps `--kv-streaming on` (what
  the setup writes, `KV_STREAMING = "on"`, `saguaro.py:142`) behaves exactly as before either way.
- **The dashboard mirror** (`serve/models.py:48`): the Models page's copy of "the setup's choices" follows
  the menu. Nothing else in `serve/` needed a change: the Context size slider is file-driven
  (`context_range`, `serve/models.py:300-314`), the field accepts up to 1048576, and no GLM memory-fit gate
  exists (`needs()` is Hy4/Inkling only).
- `engines/qfn`, `serve/qfn_engine.py`, `src/program/generate.cpp`: not touched (no extractor run needed).

### 1.3 Docs (`eccd10de6`)

`docs/SETTINGS.md:136` - the row's default column is `on (0: off)` now, with the HIP and `--kv-streaming`
conditions said; `docs/DIVERGENCE.md:102` - the elastic entry in the upstream-intake switch list notes the
1.2.5 flip from upstream's opt-in; `docs/SETUP.md:241` - the `--context` list runs to 1048576, Mac aside.

## 2. Why the answers do not move

- Elastic changes *how* the state memory is reserved (one VMM reservation per sequence, granule-backed as
  positions are written), not which kernels run or in what order; the feature's own intake row states
  "Exact per conversation" (`docs/DIVERGENCE.md:100-106`).
- The shipped default config runs `--kv-streaming on`, where elastic stays inactive (1.1) - those configs
  run the same kernels and the same streamed staging they did before, plus the stderr lines (and, since
  batch 8, the pool rows ride the growing side arena instead of the ceiling-sized state carve).
- HIP's elastic gate is untouched: the gate, `el_create` and the static carve behave exactly as with the
  variable unset before, and the setup's new `=0` agrees with them. What batch 8 changed on HIP is the
  pool rows' home (the side arena above) - layout only, no kernel and no answer with it.
- One honest caveat (the same words SETTINGS.md gives for `--kv-streaming`): the elastic pool lets contexts
  borrow expert slot room, so *which experts sit in VRAM* can move with the new default - a tier-layout
  change, the class of change under which greedy answers are "the same, within what VRAM layout moves"
  (`docs/SETTINGS.md:182`). The card test below draws that line.

## 3. Build and the HIP check

- **CUDA sm_75, new dir `scratch/build-g6-glm`** (Ninja, Release, `-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON`, nvcc from CUDA 13.1, ggml
  at the pinned `3cf03257f` fed from `scratch/llama.cpp-pinned` via `FETCHCONTENT_SOURCE_DIR_MAYA_LLAMACPP`):
  **139/139, `saguaro-glm` links**. 48 compile warnings in the whole build, all in files this task did not
  touch (weights.cpp, exl3.cu, glm_fast.cu, glm_fast_path.cu, generate.cpp, ...); zero from
  `src/core/glm_model.cu` and `src/core/glm_multi.cu`. Configure/build logs:
  `scratch/cmake-configure-g6-glm.log`, `scratch/build-g6-glm.log`.
- **HIP syntax check**: `tools/hip_syntax_check.py --rocm ../toolchains/rocm-7.1-syntax --ggml
  ../toolchains/llama.cpp-3cf03257 -j 4 src/core/glm_model.cu src/core/glm_multi.cu` - **2 of 2 HIP
  compiles clean for gfx1201** (`-DMAYA_USE_HIP` through, so the `#if` branches written here were the ones
  compiled). No ROCm card here: this is the no-link syntax pass, as designed.

## 4. Tests run, one at a time

| test | result |
|---|---|
| `scratch/build-g6-glm/glm_memory_test` | GLM memory policy checks passed (CPU only) - OK |
| `scratch/build-g6-glm/granule_arena_test` | 46 checks passed |
| `scratch/build-g6-glm/env_switch_test` | all cases passed |
| `scratch/build-g6-glm/glm_split_devices_test` | the helper's device is never a part of the split - OK |
| `scratch/build-g6-glm/split_groups_test` | ok |
| `python -m unittest serve.test_server` | Ran 186 tests - OK |
| `python -m unittest serve.test_priority` | Ran 80 tests - OK |

(`python` = the install venv.) Not run, per the plan's gates: every GPU test (`glm_model_test`, the
`.cu` suites, `expert_cache_lend_test` need a card - CI runs those on the maintainers' V100s), and no
server. `serve.test_models` was not run (not named): its GLM assertions read the constants by name
(`serve/test_models.py:331`) and the untouched `context_range`, so the `serve/models.py:48` extension is
value-only for them - stated here rather than left silent.

## 5. What a card test must check

1. **The default is elastic**: NVIDIA card, `--kv-streaming off` (or a hand config without it), any context:
   the log prints `glm elastic: CUDA0 the state reserves <ctx> tokens: ... GB fixed, the context caches
   backed as written out of ... GB`; `SAGUARO_GLM_ELASTIC=0` loads the static carve with no such line.
2. **Context-independent start** (the house rule): `tools/mem_vs_ctx.py` on a 32768 and a 1048576 config
   - the elastic load holds about the same memory at start; only used positions grow it.
3. **Same answers**: same `--bench` prompts greedy, `SAGUARO_GLM_ELASTIC=0` vs default - token-identical
   decode; if a long prompt's tokens differ, check expert residency first (the §2 caveat).
4. **1M loads**: the new menu's top step starts (streaming on = the shipped default; without streaming
   only with elastic + the pool's give-and-take): under pressure the log shows the pool lending and
   `glm elastic: context N released...` lines, not an OOM exit; the `--parallel` conversations stay exact
   per conversation and idle ones beyond `SAGUARO_GLM_ELASTIC_KEEP` hand memory back to the experts.
5. **HIP card**: a fresh setup writes `SAGUARO_GLM_ELASTIC=0` in the config's env; the engine loads the
   static state with no "not on HIP" line; a HIP run without the var set stays silent too; the 1M context
   loads as it did before the flip (the menu grew, HIP memory did not).
6. **The split prices what loads**: a 2-4 GPU `--kv-streaming off` placement (`SAGUARO_GLM_SPLIT_LOG=1`)
   on CUDA accounts the elastic state (more room for experts than the static carve); on HIP the placement
   accounts the static one whatever the env says.

## 6. Open questions

1. The dashboard's "untested past this" mark for GLM stays 262144 (`serve/models.py:62-64`,
   `context_range` with `engine_kind: ""`): giving GLM `1048576` there needs its map entry and the pinned
   `serve/test_models.py:346` expectation to move - serve work the plan did not name. Ken's call.
2. `maya-metal` keeps the 128K menu (`GLM_METAL_CONTEXTS`): is 1M measured on a unified-memory Mac? If yes,
   one list line to drop.
3. The setup's configs keep `--kv-streaming on` (the menu's memory model still says "12 KB of RAM a context
   token", `saguaro.py:138-142`), so the elastic default is what a *streaming-off* config or a hand run
   sees. If Ken wants the setup to prefer elastic-over-streaming at big contexts on roomy VRAM, that is a
   memory-policy decision beyond this flip - the audit's open question 5 (what a 1M GLM config pins at
   start) stands with it.
4. Old CUDA configs of `--kv-streaming off` turn elastic with the next engine update by design; their
   expert-residency layout can move with it (§2). The nightly `maya_golden --check` pass should be watched
   on the first 1.2.5 night for exactly this.
