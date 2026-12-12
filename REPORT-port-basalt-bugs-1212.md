# REPORT-port-basalt-bugs-1212 — the Basalt 12-12 survey's four fixes for 1.3.7 (#2373's stale-residency crash, #2334's deleted-log-folder wedge, #2312's implicit Release default, #2280's toolkit-root default): what changed, what differs from the source, the exact card tests

Ken 12-11: plan `PLAN-port-basalt-bugs-1212.md` — port the survey's four items onto this tree. DONE in four commits —
`ff9e849620` (#2373), `bde9b82425` (#2334), `5ee7de45cd` (#2312), `ebda397ece` (#2280) — on branch
`saguaro/q1-port-basalt-bugs-1212` off `5e3df4a14f` (Saguaro 1.3.6). Compile- and logic-checked on this host where
a check is possible (stub syntax checks, standalone CMake runs, red-green tested serve tests); **no GPU run, no
build** — the card batch is the manager's (§5). One adjacency found by the #2373 audit and deliberately NOT ported
(§1.1, §6): the slot-budget give paths carry the same stale-residency shape and need their own audit.

## 0. Source, license, base

- **Upstream**: Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo — https://github.com/jesdga95/basalt): open PR
  #2373 (head `8e977fa2336176383c9fbb2f574e4a7159bc2942`, their issue #1942, state OPEN — a crash fix awaiting
  their review) and merged commits `7731f3b1` (#2334), `68317419` (#2312), `fb5aba0a` (#2280). The plan's source
  worktree (`/data/llm/saguaro-q1-up-basalt-1212`) was unreachable from this run, so the survey was recovered from
  this repo's git history — `git show 45ae3c0bda:REPORT-up-basalt-1212.md` into `scratch/REPORT-up-basalt-1212.md`
  (gitignored, uncommitted) — and read: its §1 rows 1/2/9 and §2 row 1 carry the port instructions this run
  followed. The upstream diffs were fetched with `gh` into `scratch/` (`pr2373.diff` regenerated via
  `gh pr diff 2373`; `c2312.json`/`c2280.json` hold the two commits' patches; `c2312_files.txt` the file list), so
  #2373/#2312/#2280 are code-level ports with the upstream diff in hand — unlike the 1211 speed port, which was an
  idea port. #2334's commit was not diff-fetched: the survey's row describes the fix (one parent mkdir per engine
  log open; their `restart()` re-enters `__init__` with the stored spawn), and that shape is what was ported.
- **Base**: `5e3df4a14f` "Saguaro 1.3.6". The version moves to `1.3.7-dev` (`VERSION`) with a new
  `### Saguaro 1.3.7 (unreleased)` section opened in CHANGELOG.md above the released 1.3.6 one: `serve/test_update.py`
  pins the top heading to VERSION's release (it passed 31/31 after the bump), and opening the section is the house
  way (`39e2655b4f` for 1.3.6-dev, the sibling 1.3.7 branch's `bad7c2a059`).
- **No GPU, no engine, no nvidia-smi; nothing outside the worktree read, listed or written** (the interpreter
  `/opt/llm/saguaro/.venv/bin/python` is executed, nothing else under `/opt/llm` touched). New build dirs and all
  working data only under the gitignored `scratch/`. This report is committed alone, force-added past the shared
  `info/exclude` that names `REPORT-*.md` — the plan's "uncommitted" line yields to the run brief, per
  `30806b1512` / `e59b83cac8` / `2a60904dc3`; the PLAN stays uncommitted.

## 1. What changed (the four ports)

### 1.1 #2373 — the expert cache's elastic shrink left stale residency entries (`ff9e849620`)

**The shape (the survey's §1 row 1)**: their `ExpertCache::shrink` retired `live_slots_` but never the
`residency_` entries pointing into the tail it gave back, and `admit`/`device_slot`/`slot_tail` bounded by the FULL
slot count — so a slot read after a shrink returned a non-null pointer to unmapped VA (their access violation,
issue #1942: a prompt read right after an elastic-KV shrink).

**The audit (the plan's ask, with file:line — all audit citations below are PRE-fix positions, the shape this run
found and the survey's own; the fix's post-fix anchors follow)** — our tree carried the same pre-fix shape, and it
is reachable:

- `engines/qfn/src/core/expert_cache.cpp:386-418` — `shrink` updated `live_slots_` (:409/:415) but never
  `residency_`; `admit` :650-668 bounded by the full `slots_` (:665, per-layer via `layer_slot_range` :636-643);
  `device_slot` :670-680 and `slot_tail` (`include/strata/core/expert_cache.hpp:235-238`) full-bounded → a dead
  slot returned non-null unmapped VA; `next_free_` reset only at :556/:628; `verify_slot` :818-825.
- The sole shrink caller: the VRAM command, `engines/qfn/src/program/generate.cpp:16058` — it cleans its own
  `host_res` (:16060-16069) and `res_upload`, but not `xcache.residency_`.
- Reachability: the decode hit path `expert_hit_run` (`engines/qfn/src/core/expert_source.cpp:6057-6059`) reads
  `d.cache->slot_of` + `admit`; `d.cache = &xcache` (`generate.cpp:9309`); the hook is wired at `generate.cpp:9388-9389`
  and fires from `session_loop` (`src/core/session.cpp:1176`) whenever the token graph does not drive (no profile
  via the `thits.on()` term `generate.cpp:9956-9957`, `--no-token-graph`, native packs, layer splits, the
  stale-graph fallback :29533-29542). The prompt path: `src/prefill/prefill.cpp:4974` (fused, no check), :5999
  (MMQ, no check), :6040 (MMQ walk, null check but blind to dead slots under the full bound); `Prefill::Impl::cache`
  /`host_res` (:967) are pointers, `host_res` nullable; all inside `Prefill::run_impl` (:3246).
- **ALREADY-SAFE, with evidence**: GLM (`src/core/glm_multi.cu:577-580` lend-slots-before-shrink, :627-635, :524;
  the live-bounded scans `src/core/glm_fast_path.cu:6968/:7066/:7167/:7281/:5295`), DS4
  (`src/ds4/ds4_store.hpp:815-846` + `drop` :648-659 clears `where_`, `has()` :529-537), MM3
  (`src/mm3/mm3_model.cu:766-833`: `res_slot = -1` at :820 before `resv.shrink` :827; :950, :881-895, :744-761),
  IK2 (`src/ik2/ik2_main.cu:2455-2466`, the KV VMA), QFN's elastic-KV (`src/core/layer.cpp:1518`, :2472).

**The fix** (their three parts, re-implemented against this tree's tables — the cache's `residency_` beside the
engine's own `host_res`; no Basalt code copied; post-fix anchors):

- `expert_cache.cpp` — a `retire` lambda (`:406`, inside `shrink` at `:386`) on both paths (the slot-number range
  and the per-layer form) clears every `residency_` entry pointing into the given tail; `admit` (`:661`) 's
  per-layer ceiling clamps to the live count (`if (hi > slots()) hi = slots()`); `device_slot` (both forms,
  `:682`/`:688`) bounds by `live_slots_` and `fill_slot`'s message names the shrunk tail.
- `expert_cache.hpp` — `slot_tail` (`:236`) bounded by the live count; `set_segment_bytes`'s doc notes the shrink
  retires.
- `prefill.cpp` — the three resident-blob reads say so by name (the fused and MMQ paths gain the check the MMQ
  walk half-had) instead of reading through a dead slot.
- `engines/qfn/tests/core/expert_cache_segmented_test.cpp` — their assertions plus a new "admission stops at the
  live count" block. **The run needs a card** (the test exits 77 without CUDA VMM — §5).

**The adjacency the audit found, NOT ported (flagged for the manager, §6)**: the slot-budget give paths —
`generate.cpp:16768-16879` (`give_body`), :16995-17060 (`take_back`, the reverse direction), and the startup K/V
give :10524-10540 — clean the generation side's `host_res` and re-upload `d_res`, but never touch
`xcache.residency_` and never go through `ExpertCache::shrink`. The same stale-residency shape survives there:
`slot_of` (`expert_cache.cpp:657-659`) has no liveness bound at all, `expert_hit_run` trusts its return
(`expert_source.cpp:6057-6060`), and the step-1 live bounds do not help because the give path lowers neither
`slots_` nor `live_slots_`. A fix is a new cache API (retire-from-outside for the evicted `out` list), not a
port of #2373's three parts; the give path has its own guard machinery (`slot_give_guard`,
`SAGUARO_DEBUG_SLOT_GUARD`'s loan/region checks — ownership at give time) whose coverage of the post-give reader
is unverified. Needs its own audit and a card repro; a 1.3.8 candidate.

### 1.2 #2334 — a deleted engine-log folder wedged every start/restart (`bde9b82425`)

**The shape (the survey's §1 row 2)**: `open(log, "a")` creates the file, not its folder, and `restart()` re-enters
`__init__` with the stored spawn — so a log folder deleted from under the server made every start raise
`FileNotFoundError`. Upstream's HTTP handler raised and the server wedged until an operator recreated the folder.
Ours is narrower (the log path is config-driven, `cfg.get("log")`, not a folder we create at model load) and our
#351 catch-and-re-raise prevents a true wedge (the server answers a clean error and the next request retries) —
but no start succeeds until the folder is back by hand.

**The fix** — one `Path(log).parent.mkdir(parents=True, exist_ok=True)` per open, at the four sites that open the
engine log:

- `serve/server.py`'s `Engine.__init__` (the line driver's log, pre-edit :1772) — the restart path re-enters it
  (:2205 pre-edit) with the stored spawn;
- `serve/server.py`'s two vision-log opens at the starts (the QFN batch start's `vlog`, pre-edit :11853, and the
  line path's, pre-edit :12384);
- `serve/qfn_engine.py`'s driver log (pre-edit :963) — the QFN driver's `restart(tries=3)` re-enters its `__init__`
  (:1516) the same way, and it is the driver the fleet's Qwen4/Flash-Next boxes run.

**`serve/qfn_engine.py` was edited DIRECTLY, against the run brief's generator rule**: the pair the rule names
(`engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`) does not exist in this tree — `3b064de7d9`
("QFN: serve/qfn_engine.py is the source; delete Strata's dead server") deleted both — the file's own header says
"This file is the source: edit it directly", and the int-137a merge hit exactly this and recorded the same finding
(`f2dd5886ae`: "the generated-file rule is moot"). Nothing is generated from it, so nothing can diverge.

**The test**: `serve/test_restart_recovery.py`'s `DeletedLogFolderRestart` — both drivers (the line driver's
`StrataEngine` and the QFN driver via `_qfn_engine_class()` with `Popen` patched to the fake engine), the log's
folder deleted under a running engine, the engine killed, `restart()` re-enters the start: the folder comes back,
the engine is alive, the log file is there. **Red-green checked**: with the two source fixes reverted the class's
two tests error (`FileNotFoundError` out of `restart`); with them the module is 7/7 OK.

### 1.3 #2312 — the implicit Release default, restored before `project()` (`5ee7de45cd`)

**The shape (the survey's §1 row 9)**: CMake 4.x with MSVC initializes the build type to Debug before `project()`
enables the languages, so this tree's post-`project()` Release default (the old `CMakeLists.txt:46-48`) never
fired there — a plain configure silently built a Debug engine.

**The fix** (Basalt's `68317419` nearly as-is; the MIT credit in NOTICE.md):

- `cmake/default_build_type.cmake` — new: the multi-config check via `GENERATOR_IS_MULTI_CONFIG`, the
  `CMAKE_BUILD_TYPE` environment variable left to its own selection (CMake itself reads that env var — verified,
  §4), the Release cache entry FORCEd plus a plain set (a toolchain's normal variable can shadow the cache);
  variable prefix `_maya_`, comments this tree's, the logic Basalt's.
- `CMakeLists.txt` — the file appended to `CMAKE_PROJECT_TOP_LEVEL_INCLUDES` before `project()` (after reading
  the toolchain, before the languages) and removed after, with the list unset when it empties; the post-`project()`
  default deleted.

**Scope**: the top level only. The qfn sub-build carries the same post-`project()` shape
(`engines/qfn/CMakeLists.txt:75-76`), but the in-tree flow always configures it with an explicit
`-DCMAKE_BUILD_TYPE=Release` (the `ExternalProject_Add`'s `CMAKE_ARGS`), so its default is unreachable; a
standalone qfn configure is outside this plan's scope.

**One behavior change to flag for the MSVC gate**: the PDB block (`CMakeLists.txt:26-29` post-edit, :18-21
pre-edit, issue #31) reads `CMAKE_BUILD_TYPE` before the old default ran, so a plain MSVC configure saw empty
there and skipped `/Zi` + `/DEBUG /OPT:REF /OPT:ICF`; with the default now set before `project()`, a plain
configure is Release at that point and the PDB block fires — which is what #31's comment always promised. An
explicit `-DCMAKE_BUILD_TYPE=Debug` still skips it.

### 1.4 #2280 — cudart/cuBLAS from the CUDA compiler's own toolkit (`ebda397ece`)

**The shape (the survey's §2 row 1, a PERF fix)**: on a Debian/Ubuntu host carrying the distro
nvidia-cuda-toolkit (CUDA 12.x) beside a newer nvcc (CUDA 13), `FindCUDAToolkit` resolves cudart/cuBLAS from the
distribution package while nvcc compiles for 13 — the engine builds, loads and runs against the older cuBLAS,
whose heuristics fall back to a single pinned SIMT kernel for dense fp16 products (upstream measured ~48% prefill
loss at pp2048 and ~53% at pp32768 on an RTX 5060 Ti, decode unchanged; on sm_120 the older cuBLAS does not know
the architecture at all). The fix moves no arithmetic: on a single-toolkit host the resolution is unchanged.

**The fix** (Basalt's `fb5aba0a` nearly as-is; the MIT credit in NOTICE.md): the four-line block after
`enable_language(CUDA)` and before `find_package(CUDAToolkit REQUIRED)` at BOTH call sites — `CMakeLists.txt`'s
(the top-level CUDA path; the HIP path aliases the same targets and has no `FindCUDAToolkit`, untouched) and
`engines/qfn/CMakeLists.txt`'s (the qfn sub-build is its own cmake process — the `ExternalProject`'s `CMAKE_ARGS`
do not carry `CUDAToolkit_ROOT`, so the top level's default cannot reach it; the survey's "our state" note named
only the top-level site, the qfn one carries the same exposure). An explicit `-DCUDAToolkit_ROOT` or the
environment variable keeps its own selection, as upstream.

## 2. What differs from the source

- **#2373**: their diff was read (`scratch/pr2373.diff`) and its three parts re-implemented against this tree's
  tables (the cache's `residency_` beside the engine's own `host_res`, which their tree does not carry); the three
  named prefill errors are this tree's own wording; no Basalt code copied. Their PR is still OPEN upstream — if it
  changes before merge, this port should be re-checked against the final shape.
- **#2334**: the shape from the survey's row (their commit `7731f3b1` not diff-fetched); the one-line mkdir per
  open and the whole test are this tree's own; no Basalt code copied.
- **#2312**: Basalt's include logic carried nearly as-is (variable prefix and comments adapted) — that IS a copy
  of their 11-line file's logic, which is why NOTICE.md's credit matters here more than for #2373.
- **#2280**: their four-line block carried nearly as-is (comments adapted); porting it to BOTH call sites (the
  survey named one) is this run's addition.
- The CHANGELOG lines and this report are this tree's own; the four commits' bodies carry the MIT credit per the
  plan.

## 3. Files (the four commits)

- `ff9e849620` (#2373): `engines/qfn/src/core/expert_cache.cpp`,
  `engines/qfn/include/strata/core/expert_cache.hpp`, `engines/qfn/src/prefill/prefill.cpp`,
  `engines/qfn/tests/core/expert_cache_segmented_test.cpp`, `NOTICE.md`, `CHANGELOG.md`, `VERSION`.
- `bde9b82425` (#2334): `serve/server.py`, `serve/qfn_engine.py`, `serve/test_restart_recovery.py`,
  `CHANGELOG.md`, `NOTICE.md`.
- `5ee7de45cd` (#2312): `CMakeLists.txt`, `cmake/default_build_type.cmake` (new), `CHANGELOG.md`, `NOTICE.md`.
- `ebda397ece` (#2280): `CMakeLists.txt`, `engines/qfn/CMakeLists.txt`, `CHANGELOG.md`, `NOTICE.md`.
- `VERSION` + the CHANGELOG's 1.3.7 section opened in the first commit (the version pin `serve/test_update.py`
  enforces); each later commit appends its line to the same section.

## 4. Tests run, and their results (all CPU-only, one at a time)

- `g++ -fsyntax-only -std=c++20` through the hand-written `scratch/cuda_stub` headers:
  `expert_cache.cpp` (both the Linux arm and the CUDA-only arm — `auto retire` confirmed present in the `-E`
  output) and `expert_cache_segmented_test.cpp`, all rc 0 (step 1).
- `serve/test_restart_recovery.py`'s new class red-green: 2 errors with the source fixes reverted, 7/7 OK with
  them (§1.2); `py_compile` clean on `serve/server.py`, `serve/qfn_engine.py`, `serve/test_restart_recovery.py`.
- The gate sweep: `serve/test_update` 31/31 OK (the VERSION/CHANGELOG pin holds on 1.3.7-dev);
  `serve/test_exit_save` + `serve/test_load_crash` + `serve/test_qfn_session_tmp_clean` (the modules that build
  engines with a `log=` path — the ones step 2's mkdir touches) 50/50 OK; `tools/check_non_linux.py` rc 0,
  "30 of 31 source(s) checked, 1 skipped" — the skip is `engines/qfn/src/core/mtp.cpp` (includes ggml.h, no
  llama.cpp checkout in this worktree), pre-existing and untouched by this run.
- #2312's include, standalone (a mini project in `scratch/`, four cases): plain configure → `Release`;
  `-DCMAKE_BUILD_TYPE=Debug` → `Debug`; `CMAKE_BUILD_TYPE=Debug` in the environment → `Debug` (CMake itself reads
  that env var — a control project without the include shows the same, so the include correctly leaves it alone);
  `Ninja Multi-Config` → empty. And a real configure of this tree runs past `project()` and the compiler
  identification and lands `CMAKE_BUILD_TYPE:STRING=Release` in the cache (it then stops at an induced bogus
  `MAYA_GGML_DIR=/nonexistent` — the ggml `FetchContent` needs the network; the manager's build is the full run).
- #2280's block, standalone (`cmake -P`, three cases): plain → the compiler's toolkit root; an explicit
  `CUDAToolkit_ROOT` → kept; the environment variable set → the block leaves it alone. The same induced-ggml
  configure parse check as above passes (the block sits in the default-OFF `MAYA_ENABLE_CUDA` branch, tokenized).
- No `nvcc`/`hipcc`/MSVC on this host: the CUDA build, the HIP and Metal compile worlds beyond
  `check_non_linux.py`'s syntax pass, and the MSVC/CMake-4.x configure are the manager's (§5).

## 5. The manager's card batch

- **#2373** (the crash fix): the elastic-shrink repro on a real card — shrink the expert cache via the VRAM
  command with `--vram-elastic` on one of the 2-card or single-card boxes (their repro was a 16 GB Windows card;
  ours is the VRAM command path), then exercise the `slot_of` readers (a decode run without a token graph, or
  `--no-token-graph`, so `expert_hit_run` fires; a prompt read right after the shrink). The three GPU unit tests
  `expert_cache_segmented_test` (extended here — the new admission-stops-at-live block is the one to watch),
  `expert_cache_per_layer_test`, `expert_cache_slot_guard_test` all exit 77 without a CUDA VMM device and were
  syntax-checked only.
- **#2280** (the speed fix): a mixed-toolkit host (distro nvidia-cuda-toolkit beside a newer nvcc) build + a pp
  A/B to confirm the toolkit split (the survey's figures: ~48-53% prefill recovery expected on an affected host,
  decode unchanged, no quality change — the fix moves no arithmetic), then the standing sm_75/sm_61 build gates.
- **#2312**: the MSVC + CMake 4.x plain configure (the Debug-initialization case the fix exists for) and the PDB
  check (§1.3's behavior change); the CUDA new-build-dir build (no nvcc here) and the HIP/Metal worlds beyond
  `check_non_linux.py`.
- **#2334**: nothing card-bound — its test is CPU-only and green here.
- **The give-path adjacency** (§1.1): if the manager wants it for 1.3.7, it needs its own audit + a card repro
  (a batch run under slot-budget pressure, then a hit on an evicted expert); otherwise it is a 1.3.8 candidate.

## 6. Open questions and disclosures

1. **The give-path adjacency (§1.1) is the run's one deliberate non-port**: the slot-budget give paths carry the
   same stale-residency shape #2373 fixes on the shrink path, but fixing them is a new cache API (retire the
   evicted `out` list from outside), not a port of their three parts, and the plan scoped item 1 to #2373's fix.
   Flagged, with file:line, for the manager's call (1.3.7 vs 1.3.8).
2. **`serve/qfn_engine.py` edited directly** against the brief's generator rule — the rule names a pair deleted
   from this tree in `3b064de7d9`; the file's header and the int-137a precedent (`f2dd5886ae`) say edit it
   directly (§1.2).
3. **The MSVC PDB behavior change** (§1.3): a plain MSVC configure now fires the issue-#31 PDB block (it read
   `CMAKE_BUILD_TYPE` before the old default ran). Inherent to upstream's fix shape; the MSVC gate should confirm
   the PDB appears beside the exe and nothing else moves.
4. **The qfn sub-build's own build-type default left in place** (`engines/qfn/CMakeLists.txt:75-76`): unreachable
   in-tree (the `ExternalProject` always passes an explicit Release), so out of the plan's scope (§1.3).
5. **The VERSION bump and the opened 1.3.7 section** (§0): the plan did not name them, but `serve/test_update.py`'s
   pin and the house precedent (`39e2655b4f`, `bad7c2a059`) make them the only consistent way to carry four
   CHANGELOG lines on this base.
6. **This REPORT is committed** against the plan's "uncommitted" line, because the run brief says commit it — the
   house way (`30806b1512`, `e59b83cac8`, `2a60904dc3`), force-added past the shared `info/exclude` that names
   `REPORT-*.md`. The PLAN stays uncommitted.
7. **`check_non_linux.py`'s skip** (`mtp.cpp`, no llama.cpp checkout in this worktree) is pre-existing; the file
   is untouched by this run.
8. **Their PR #2373 is still OPEN upstream** — if it changes before merge, re-check this port against the final
   shape (§2).

## 7. Run-rule compliance

No GPU work (no CUDA/HIP binary, engine or nvidia-smi; the three GPU unit tests exit 77 here and were only
syntax-checked). Nothing outside the worktree read, listed or written — the plan's `/data/llm/saguaro-q1-up-basalt-1212`
and `/data/llm/ref/basalt` were not touched (the survey came from this repo's git history, the diffs from `gh`);
`/opt/llm` was used only to execute `/opt/llm/saguaro/.venv/bin/python`. Temp and build dirs only under
`scratch/` (gitignored, uncommitted: the recovered survey, `pr2373.diff`, the `gh` JSON patches, the stub headers,
the standalone CMake projects — all removed or left untracked). Relative paths only; no `cd`, no `git stash`, no
`pkill -f`/`pgrep -f`; the named test modules ran one at a time; no sub-agents; no questions asked. Named-path
commits (never `-A`), no Co-Authored-By/Claude-Session/Assisted-by lines. The four fix commits + this report; the
PLAN stays uncommitted.