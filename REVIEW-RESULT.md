# REVIEW-RESULT — G6 GLM elastic-defaults (diff a065bb51..aa6e0b76 vs PLAN/REPORT-g6-glm-elastic-default)

**MERGE-WITH-NITS**

Reviewed `git diff a065bb515ecb74d5805c83ba7de04fb69644c18e..HEAD` (9 files: engine 2+1 header, setup+dashboard,
3 docs, report). Findings by severity, then what was verified.

## Findings

1. **[Medium] The flip itself has no unit test.** None of the five named engine test modules references
   `SAGUARO_GLM_ELASTIC` (grep over `tests/`: zero hits — `tests/glm_memory_test.cpp:2` covers only the RAM-class
   planner, `tests/env_switch_test.cpp` covers only `include/maya/platform/env_switch.hpp`), and neither serve suite
   touches the engine gate. The new "off unless said" reading is hand-inlined twice — `src/core/glm_model.cu:1746-1747`
   (split estimate) and `src/core/glm_model.cu:3693-3697` (load gate) — so no CPU test can call it, and the house
   reader `env_switch_value` (`include/maya/platform/env_switch.hpp:11-23`) already implements the off-word list a
   helper `el_env == nullptr || env_switch_value(el_env)` could be built from, with a case in `env_switch_test`.
   As shipped the change is guarded by compilation plus the card-test list (REPORT §5) only. The plan's own gate
   ("tests that really exercise the change") is thus met only by the report's honesty about it.

2. **[Low] `atoi` reads natural on-words as off.** `SAGUARO_GLM_ELASTIC=on` / `yes` / `true` parse to 0 and turn the
   feature **off** (`src/core/glm_model.cu:3696`), while docs advertise only `0`: off (`docs/SETTINGS.md:136`).
   No user regressed (the old opt-in reading was equally atoi, so those values were always off), but under the new
   default the value reads like an enable and acts like a disable. Pre-existing for `SAGUARO_GLM_ELASTIC_POOL`
   (`src/core/glm_model.cu:3717`). A SETTINGS.md half-line, or finding 1's helper, closes it.

3. **[Low] Report overstatement (docs only).** REPORT §1.1: "the same reading ... the house pattern
   `SAGUARO_KV_VRAM_ELASTIC` uses on QFN" — QFN's reader is `v == nullptr || v[0] != '0'`
   (`engines/qfn/src/program/generate.cpp:224`), GLM's is `std::atoi(v) != 0`; they differ on `true`/`yes`
   (QFN on, GLM off) and `01` (QFN off, GLM on). GLM's reading does match `SAGUARO_GLM_ELASTIC_POOL` as claimed.

4. **[Low] Split search can price elastic while the load falls back to static.** With the new default,
   `glm_search_bounds` (`src/core/glm_model.cu:1746-1749`) always prices the elastic layout (CUDA, env unset,
   `--kv-streaming off`), but `el_create` can fail on a no-VMM/old driver (`src/core/glm_model.cu:3700` →
   `src/core/glm_multi.cu:457-461`) and the load then cudaMallocs the **static** carve
   (`src/core/glm_model.cu:3724-3726`) — more bytes than priced, so a multi-GPU placement the search accepted can
   OOM at load where it fitted before the flip. Before, the mismatch needed an explicit `=1`; the card-test list
   (REPORT §5, item 6) does not cover the no-VMM split combo. Shipped configs (streaming on) are unaffected.

5. **[Low] The dashboard mirror extends Maya-Metal's menu too.** `serve/models.py:967-968` picks `CONTEXTS` as the
   fallback list for every glm-family config, `backend: "metal"` included (`serve/models.py:959`), so the Models
   page now offers 262144..1048576 on the Mac engine while the setup deliberately keeps metal at the measured 128K
   (`saguaro.py:136`, used at `saguaro.py:6051-6053`). REPORT §1.2 says the mirror "follows the setup's choices";
   for metal it does not, and open question 2 does not mention it.

6. **[Nit] Stale test comment.** `serve/test_models.py:330` still says "GLM's 128K"; the assertion at :331 compares
   against `M.CONTEXTS` by name so it passes, and the :346 GLM `context_range` expectation is unaffected
   (`CONTEXT_FALLBACK_MAX`/`CONTEXT_TESTED_DEFAULT` untouched, `serve/models.py:63-65,308-312`).

7. **[Nit] Menu rationale overstates the new default for the shipped config.** The comment at `saguaro.py:131-134`
   ("positions the chat does not use cost no VRAM and the menu stops at memory alone") does not describe the config
   the setup itself writes: `--kv-streaming on` (`saguaro.py:142`, written at `saguaro.py:4136-4137`) keeps elastic
   inactive (`src/core/glm_model.cu:3698-3699`), so there the 1M step rides streaming — which is exactly what
   `docs/SETTINGS.md:182` already says ("1M on the 3090 starts only with streaming"). REPORT open Q3 half-admits
   this; the code comment should say so too.

**Informational (report-acknowledged):** shipped CUDA configs (variable unset, streaming on) print one new stderr
line per load, "glm elastic: CUDA0 off with --kv-streaming" (`src/core/glm_model.cu:3698-3699`); layout and VRAM
unchanged (REPORT §2).

## Verified

- **Both gates flipped consistently; HIP untouched.** Load gate `src/core/glm_model.cu:3693-3697` (CUDA: on unless
  said; HIP branch keeps the old opt-in condition, so HIP unset stays silent and explicit `=1` still hits
  el_create's HIP refusal, `src/core/glm_multi.cu:451-456`, printing "... not on HIP - static state" via
  `src/core/glm_model.cu:3724`). Split estimate `src/core/glm_model.cu:1743-1749` prices the static layout on HIP
  whatever the env says — a real fix: before, a HIP `=1` priced an elastic layout that never loaded. `--kv-streaming`
  still wins (3698-3700); `el_create` failure still falls back to the static carve.
- **Feature explicitly OFF ⇒ unchanged.** `SAGUARO_GLM_ELASTIC=0`: `el_want` false at 3694/3696 and `el_plan` false
  at 1747 — every path reduces to the pre-flip off path, including no new stderr line. HIP unset: false everywhere,
  as before. The `fast`/`kv_cells` inputs agree between the two sites (`1676`/`1721` vs `3288`/`3639`).
- **No stale opt-in reader.** The runtime budget, release, lend and idle-trim logic keys on
  `model.elastic()` (`src/program/generate.cpp:3635,3659,3698`; `include/maya/core/glm_model.hpp:934`) and the pool
  on `!el_.empty()` with the unchanged `_POOL` reading (`src/core/glm_fast_path.cu:1858`); multi-seq reservations
  ride `el_` (`src/core/glm_multi.cu:821-831`). Repo-wide grep for `SAGUARO_GLM_ELASTIC`: only these consumers.
- **Locks/threads/stdout.** No lock code changed; no nested `el_mu_` (`src/core/glm_multi.cu:559` calls
  `seq_activate` before its own guard at :564); `el_create` (unlocked `el_.push_back`, `src/core/glm_multi.cu:493`)
  runs only at load (`src/core/glm_model.cu:3700`, `src/core/glm_multi.cu:824`); new stderr lines are load-time only.
- **Generated file rule holds.** `serve/qfn_engine.py`, `engines/qfn/`, `src/program/generate.cpp` are not in the
  diff — no extractor run needed, as REPORT §1.2 states.
- **Setup.** `CONTEXTS` is consumed only by GLM's `choose_context` call (default at `saguaro.py:2015`, the one call
  site at `saguaro.py:6051-6053`; `metal` defined at :6039). `recommended_context`'s `in CONTEXTS` test
  (`saguaro.py:2040`) cannot change: the only `MODELS` `"context"` entry is 131072 (`saguaro.py:206`).
  `SAGUARO_GLM_ELASTIC=0` is written only in the HIP branch (`saguaro.py:4153-4162`) and is engine-neutral (HIP
  loads static either way); CUDA configs write nothing. Other menus (DS4/MM3/QFN/HY4/IK2) are separate lists.
- **Dashboard.** `CONTEXTS` is the GLM fallback of the family map (`serve/models.py:967-968`); the context field
  already accepts 1048576 (`serve/models.py:543`); the slider is file-driven (`serve/models.py:301-315`); no GLM
  fit gate (`needs()` is Hy4/Inkling only, `serve/models.py:921-922`). `serve.test_models` was not run (not named;
  report disclosed) — its GLM assertions are name-based, consistent with findings 6 and open Q1.
- **Docs match code.** `docs/SETTINGS.md:136`, `docs/DIVERGENCE.md:102`, `docs/SETUP.md:241` all describe exactly
  what the engine does (default on, `0` off, CUDA only, not with `--kv-streaming`); README 1M claims
  (`README.md:35`, benchmark rows from :113) hold as the menu's cited basis.
- **Build claims match artifacts.** `scratch/build-g6-glm/CMakeCache.txt`: Release, CUDA ON, arch 75,
  NATIVE_EXPERTS ON, BUILD_TESTS ON; `scratch/build-g6-glm.log`: `[139/139] Linking CXX executable saguaro-glm`,
  48 warnings, none naming `glm_model.cu`/`glm_multi.cu`; test binaries postdate the engine commit; the HIP
  toolchains named in REPORT §3 exist under `../toolchains/`.
- **Tests run, one at a time** (venv python for the serve suites, as the plan names):
  `glm_memory_test` "GLM memory policy checks passed (CPU only)"; `granule_arena_test` 46 checks; `env_switch_test`
  all cases; `glm_split_devices_test` OK; `split_groups_test` ok; `serve.test_server` Ran 186 — OK;
  `serve.test_priority` Ran 80 — OK. Matches REPORT §4.
- **Hygiene.** The four commits together add exactly the nine named files (per-commit `--name-only` shows no
  strays); no `Co-Authored-By`/`Claude-Session`/`Assisted-by` trailers; worktree clean; `scratch/` ignored; no
  secrets and no absolute out-of-repo paths in code or configs (the `scratch/` and `../toolchains` mentions are
  report text describing build inputs, per the plan's own build gate).
