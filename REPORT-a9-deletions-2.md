# REPORT — a9-deletions-2 (continuation)

Branch `saguaro/q1-a9-deletions-2` (worktree `/data/llm/saguaro-q1-a9-deletions-2`), continued from the
HANDOFF in `PLAN-a9-deletions-2.md`. The HANDOFF's branch `saguaro/a9-deletions-2` (pushed head `40c82f3e3`)
is already merged into this branch (merge `e8fe38481`), which then took dev's docs-sweep / test-fixes-1205 /
ik3 merges. This run carried out the HANDOFF's **item 1** (the source-text test sweep), the one piece of the
"Left" list that is both actionable inside the worktree and not explicitly deferred.

All work was CPU-only. Every test run used `CUDA_VISIBLE_DEVICES=` (empty) with the house venv
`/opt/llm/saguaro/.venv/bin/python`, one module at a time. No GPU was touched; no engine was run; no
CUDA/HIP test binary was executed. Nothing outside the worktree was read, listed or written. Temp files and
run logs went under `scratch/` (gitignored).

---

## 1. What changed — PLAN item 1 (source-text tests that grep Python/JS sources)

The plan's per-file rule: *find assertions on `(ROOT/...).read_text()` of a `.py`/`.js` file; replace with a
call of the function and an assert on its result where cheap, else delete the assertion and add a one-line note
in the commit. One commit per file; run that module after.*

Five files had in-scope `.py`/`.js` source-text pins. Each got one commit; the module was re-run after each.

| commit | file | what changed |
|---|---|---|
| `e3bcb07dd` | `tools/test_setup_qfn.py` | Dropped the two `inspect.getsource(maya.set_up_qfn)` / `inspect.getsource(maya.main)` pins. The `SetupFlow().setup(...)` assertions immediately above already cover the `memlock_tier_warn(lay["resident_budget_gib"])` call behaviourally (8 GiB limit prints the line, unlimited prints nothing); `main`'s `--check` branch is inline in `main()` with no cheap seam. Docstring updated. |
| `06926f42d` | `serve/test_server.py` | Dropped the `serve/web/sidebar.js`, `serve/web/chat-view.js` and `serve/web/chats.js` source pins (no Node harness in this module, no cheap seam) and the `serve/server.py` half of the `IK2_VISION_GIB` absence loop — the vision-start tests assert the engine process's exact argv/env, covering "the server hands maya-ik2 no room figure". The `src/ik2/ik2_main.cu` (C++) half of that loop stays. Docstrings updated. |
| `df9604b81` | `serve/test_dashboard.py` | Dropped the `QFN_GEN` (`serve/qfn_engine.py`) constant and its three pins — `test_driver_reads_them_into_the_engines_facts` asserts those facts (`context_ram`, `slot_memory`, `sessions`) behaviourally off the real driver. Dropped the `settings.js` About pin — the Node `test_the_page_shows_no_engine_version_string` renders `About()` and asserts the same contract. Dropped the `models.js` `v1/models`-absence and "Model not loaded" sentence pins — the `loadSwapModels` Node tests above them cover the branch. **Kept** the `preact.js` licence-notice pins and the `rglob` offline scan (see §4, open question 1). Removed one test method (`test_about_shows_only_saguaros_version`, whose whole body was the `settings.js` source pin), so the module count goes 102 → 101. |
| `e57678194` | `tools/test_crash_trace_page_parity.py` | Replaced the `CrashPageRouting` source pins on `serve/server.py`, `serve/qfn_engine.py` and `serve/web/starting.js` with import-based checks: `EngineStartFailed` carries `exit_code`/`lines` (constructed, both the carried and the bare `list(lines or [])` cases); `start_log_tail_lines` reads a real log off disk; `LoadState.fail` reads the fields off either driver's exception (`EngineStartFailed`, an `EngineDied` with fields attached, and a plain `RuntimeError` → not a crash). The raise/attachment sites, `/health`, `POST /api/load-again` and the Node crash view are covered by `serve/test_load_crash.py`. The C++ pins (`fatal_trace.hpp`, every engine main) stay — item 2. |
| `5f74bbd71` | `tools/test_docs_new_engines.py` | Replaced the `saguaro.py` source read with `saguaro.__doc__` (the module docstring *is* the `--help` description the parser renders). Dropped the `--model-dir` help's `{IK2_SHOWN}` template pin and the `serve/model_pull.py` "that holds every expert" phrase pin (no cheap function-call replacement; `catalog()`'s args don't map to a whole-file absence guard). Dropped the five-file `maya-ik2`/`build/maya-hy4` absence loop. The docs-page naming checks (`PAGES`, `docs/INKLING2.md`, `tools/ik2/README.md`, `download.json`) stay. Added `import saguaro`; docstrings updated. |

## 2. Files verified, no change needed

Six of the plan's eleven files had **no** in-scope `.py`/`.js` source-text assertion. Each was re-run to confirm
green; none was edited, so none got a commit.

| file | why nothing to do | result |
|---|---|---|
| `tools/test_setup_qwen4.py` | every `read_text` is on a generated/config/`.jinja`/temp file (sessions, expert-profile, chat template), not a `.py`/`.js` source | 95 OK |
| `serve/test_new_engines_ui.py` | source reads are C++ printf-contract tests (item 2, kept), Node-harness JS strings (not file reads), and one directory-wide `serve/web/*.js` upstream-name hygiene scan — kept (robust to moves; see §4) | 46 OK |
| `serve/test_priority.py` | only C++ reads (`mm3_main.cpp`, `hy4_main.cpp`, `ik2_main.cu`; item 2 keeps ~`:1556`) | 101 OK |
| `tools/test_setup_ik2.py` | reads are C++ (`ik2_main.cu`, `ik2_metal_main.cpp`; item 2), `docs/INKLING2.md`, `CMakeLists.txt` — no `.py`/`.js` | 69 OK |
| `tools/test_setup_hy4.py` | reads are C++ (`hy4_main.cpp`, `hy4_model.cu`; item 2), `CMakeLists.txt` — no `.py`/`.js` | 35 OK |
| `serve/test_turbo.py` | reads are C++/CUDA kernels (`ds4_kernels.cu`, `glm_fast.cu`, `glm_fast.hpp`; item 2 keeps `:37/47`), `docs/SETTINGS.md` — no `.py`/`.js` | 24 OK |

A final sweep (`getsource` + `read_text`/`glob`/`rglob` filtered to `.py`/`.js`) across all eleven files
confirms the only remaining `.py`/`.js` source-text reads are the three deliberately kept (dashboard
`preact.js` licence pins + `rglob` offline scan; new_engines_ui `web/*.js` naming scan). No `inspect.getsource`
remains in any of the eleven.

## 3. Tests run and results

All CPU-only, `CUDA_VISIBLE_DEVICES=` empty, house venv, one module at a time. Baselines were taken before any
edit; each edited module was re-run after its commit; the six no-change modules were run as a verification sweep.

| module | baseline | after edit |
|---|---|---|
| `tools.test_setup_qfn` | 187 OK (1 skip) | 187 OK (1 skip) |
| `serve.test_server` | 223 OK | 223 OK |
| `serve.test_dashboard` | 102 OK | 101 OK (−1: removed `test_about_shows_only_saguaros_version`) |
| `tools.test_crash_trace_page_parity` | 8 OK | 8 OK |
| `tools.test_docs_new_engines` | 7 OK | 7 OK |

Verification sweep (no-change modules):

| module | result |
|---|---|
| `tools.test_setup_qwen4` | 95 OK |
| `serve.test_new_engines_ui` | 46 OK |
| `serve.test_priority` | 101 OK |
| `tools.test_setup_ik2` | 69 OK |
| `tools.test_setup_hy4` | 35 OK |
| `serve.test_turbo` | 24 OK |

Every module green. The HANDOFF noted `serve.test_priority` had a pre-existing failure (1) and
`tools.test_setup_dash` had 4-5 on a pristine dev checkout; `test_priority` is now 101 OK on this branch (the
later dev merges resolved it), and `test_setup_dash` is not among the plan's eleven files so was not run here.
Node was present, so the dashboard / new-engines-ui Node-harness tests ran (no skips beyond the one Linux-only
skip in `test_setup_qfn`).

## 4. PLAN items scoped out (with reasons)

- **Item 2 — C++ printf-contract tests: KEPT, no action.** The plan judges them "worth KEEPING" (they pin a real
  cross-language contract and break only if the `.cpp` moves) and says to point their paths at a shared constant
  module *only if a move is planned*. No move is planned in this batch, so nothing to do. Every C++/CUDA source
  pin across the eleven files was left untouched (verified by the §2 sweep).
- **Item 3 — audit §3.1 leftovers, "not in this batch": DEFERRED, not actioned.** Confirmed present:
  `engines/qfn/third_party/ggml/ggml-common.h` (the plan notes it "needs a build" to resolve the duplicate) and
  the `data/glm5-synth-dumps` / `data/glm5-synth-dumps12` duplicate. The plan explicitly marks these as not in
  this batch, and the ggml one needs a build, so they are left for a follow-up.
- **Item 4 — `/data/llm/AGENTS.md` edit: NOT actioned (outside the worktree).** The file lives outside this
  worktree and the task forbids reading/writing any path outside it. The edit it calls for (serve/qfn_engine.py
  "is the source; edit it directly", replacing the "GENERATED / re-run it" wording) still needs doing by someone
  with access outside the worktree.

`ref/` (which the task said to read if present) was checked: it holds kernel-parity reference implementations
(`ref/glm.py`, `ref/ling.py`, `ref/load.py`) and the now-emptied `ref/upstream-llama.cpp/` (README only, the
38.7K-line vendored copy was deleted in `0d31ba516`). These are tracked reference specs, not test files, and are
not part of item 1's scope — no action.

## 5. Open questions

1. **Kept `.js` reads — judgment call to confirm.** Three source-text reads survive that the plan's literal
   per-file rule ("delete unless a cheap replacement") could be read to require deleting:
   `serve/test_dashboard.py`'s `preact.js` licence-notice pins + `rglob` offline scan, and
   `serve/test_new_engines_ui.py`'s directory-wide `serve/web/*.js` upstream-name scan. I kept them because they
   do **not** exhibit the harm item 1 targets ("break on any file move"): they scan the whole asset tree (so a
   move just changes what they scan) or pin a frozen vendored library (`preact.js`), and they fail only on a real
   regression — the same "worth keeping" rationale as item 2's C++ contract tests. The `preact.js` licence pin is
   the most borderline (a specific-file read). If strict literal compliance is wanted, these three are the
   candidates to delete; say the word and I'll drop them in a follow-up commit.
2. **`serve/test_dashboard.py` count 102 → 101.** Removing `test_about_shows_only_saguaros_version` folded its
   contract into the existing Node `test_the_page_shows_no_engine_version_string` rather than keeping a source
   pin. Confirm that folding is acceptable (the Node test asserts the rendered `About` shows "Saguaro v1.2.1"
   and no engine version string — the same property the source pin asserted).
3. **Item 3 duplicates** (`ggml-common.h`, `glm5-synth-dumps{,12}`): deferred by the plan — should a follow-up
   batch take them? The `ggml-common.h` one needs a build to verify.
4. **Item 4 (`/data/llm/AGENTS.md`)**: needs an edit outside the worktree — who owns that file?

---

*Commits this run (newest first): `5f74bbd71`, `e57678194`, `df9604b81`, `06926f42d`, `e3bcb07dd` — plus the
report commit. No GPU used; GPU tests (none required by this plan) are left to the manager.*