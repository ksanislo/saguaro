# Code review - f670c18..3d33bc392 (PLAN-i1-issue1-pascal / REPORT-i1-issue1-pascal)

**MERGE-WITH-NITS** — this supersedes the previous REVIEW-RESULT.md (committed 8a5b5a1f4, verdict FIX-FIRST):
both of its blockers are fixed and verified below, its nits are fixed or left with the documented reasons, and
the whole range re-passes the brief's checklist. One non-blocking gap is worth the manager's eye: the plan's
item 7 lead asked for a --calibrate / first-start `--ple-io` measurement-and-pick, and that half was not built
and the REPORT does not say so (finding 1). Nothing here blocks the merge: every bug the reporter hit is fixed,
the OFF paths are byte-identical, and all sixteen CPU test modules re-run green here at the REPORT's counts.
No code was edited by this review (the one generator run below left the tree clean).

## Findings by severity

1. **(medium — plan coverage / report completeness, not a bug) Item 7 lead's `--ple-io` ask is undelivered and
   unmentioned.** PLAN's "Item 7 lead" asks two things: check whether the stall guard counts PLE row reads as
   progress (satisfied by existing code — see "Item 7" below), and "have the setup's --calibrate / first start
   measure --ple-io direct vs mmap vs ram and pick the fastest that fits RAM (today it only warns and keeps
   direct), with a log line naming the choice". The second half is not implemented: the diff's only `--ple-io`
   mention is REPORT's own quote (REPORT-i1-issue1-pascal.md:114), and the setup never touches the flag
   (no `ple` handling in saguaro.py). Today's behaviour is exactly what the plan describes: the engine probes
   direct reads at start (`ple_direct_rows_per_s`, generate.cpp:2721, bar at :4732) and switches to mmap only
   when `SAGUARO_PLE_AUTO_MMAP=1` is asked for (:4737-4753, the #1984/#1971/#2040 "on no platform is the switch
   made on its own" comment); otherwise it warns and keeps direct (:4755-4761). REPORT item 7 (:56-63) says
   "nothing built (the plan's rule)" without acknowledging this ask. Suggested resolution (either is enough):
   add a REPORT line stating the skip and the reason — the engine's own #1984/#1971/#2040 history is the
   rationale (auto-picking mmap stalled Windows prompts and was 7x slower on a SATA SSD; a calibrate-time
   measure-and-pick on the actual machine is the safe design but needs its own implementation) — or track it as
   a follow-up. Not a blocker: nothing the reporter hit depends on it, plan item 7's own default is "nothing to
   build unless you find a clear cause", and the stall-guard half of the lead is satisfied (below).

2. **(nit) `build.sh --arch` with a space in the list reaches cmake broken.** tools/qfn/build.sh:33 (`ARCHS=`)
   and :47/:57: `--arch "61, 70"` passes the numeric gate (the `${ARCHS//;/ }` word-split hides the space) but
   the unquoted `$ARCHS` in the two cmake lines then splits into `61;` + `70` — a malformed `-D` plus a stray
   argument. The setup's `--cuda-arch` accepts spaces (saguaro.py:2165-2166), so the two tools differ; one line
   (strip spaces from `ARCH`/`ARCHS` after parsing) would make build.sh match. The usage examples show no spaces
   (`61`, `75,50`), so this is user-error territory.

3. **(nit) `qfn_fit._cc` reads a hypothetical `"61.0"` as 610.** tools/qfn_fit.py:249-253: dotted forms are
   `major*10 + minor`, so `"61.0"` → 610 where the old split-on-`.` read 61. No real source writes that form
   (nvidia-smi's compute_cap is `"6.1"`, the setup's is `"61"` — setup.py:567 strips the dot), and item 2's
   remit is the hand-written `"6.1"` / float / `sm_61` forms, all of which now read correctly (tested); noted
   only because the fix's whole point is odd hand-written entries.

4. **(nit) `--isa-floor` is a silent no-op on non-QFN targets.** saguaro.py:2803-2807 wires the flag only under
   `target == QFN_TARGET` (the only engine with a SAGUARO_ISA_FLOOR knob — engines/qfn/CMakeLists.txt:43-46),
   while the help (:11588-11591) and SETUP.md's row say "engine build" generally. On a maya/ds4/ling/ik2 target
   the switch is accepted and ignored. Cosmetic scope wording; the issue and every doc example are QFN's.

## The previous review's findings, verified at HEAD

- **Blocker 1 (`--isa-floor` default "auto" → `-DSAGUARO_QFN_ISA_FLOOR=auto` → engines/qfn FATAL_ERROR):
  FIXED.** saguaro.py:2730 `if given and given != "auto": return given` — "auto" now means the probe (the
  docstring at :2727-2729 names the FATAL_ERROR); build_step passes the argparse default through
  (`isa_floor=getattr(a, "isa_floor", None) or None`, :3257-3258). The new test
  `test_build_step_names_the_probe_not_auto` (tools/test_setup_qfn.py) drives `build_step` end to end with
  `args()`'s default over a mocked P40 pair and asserts the configure line carries `-DSAGUARO_QFN_ISA_FLOOR=avx`
  and never `=auto` — on the pre-fix source that line carried `=auto` and the test fails; run green here.
  The hand-off command #4's path (all-sm_61 + AVX1 CPU → probe → `avx`) is what the test proves.
- **Blocker 2 (`arena_malloc_wait` never set `told`): FIXED.** generate.cpp:2862 `told = true;` now sits in the
  first-print block, so the early stop `told && free_b <= last_free` (:2856) arms after the first line, the
  "free VRAM rising" branch (:2865-2867) is reachable, and the first line prints once. The arrival line
  (:2873-2874) times `steady_clock::now() - t0` at the print — the old review's nit 3 (stale `waited`) fixed in
  the same pass. `test_qfn_arena_retry.test_the_told_flag_is_set_after_the_first_line` pins the flag, the break
  shape and the fresh timing; it fails on the pre-fix source (no `told = true;` there). Run green here (4 OK).
- **Nit 4 (`--cuda-arch` bare `int()` traceback): FIXED.** saguaro.py:2165-2168: a `re.fullmatch` on the
  comma/semicolon list first, one-line refusal in build.sh's words, an all-empty list refused the same way; the
  typo pair (`6l` → pc is None, "not a list of CUDA architectures", no "Traceback") is tested.
- **Nit 5 (CMakeLists.txt:1413 "Pascal second class"): FIXED.** Now "Pascal on its own kernels". `git grep "second class"`
  at HEAD hits only CHANGELOG.md and docs/release-notes-1.2.8.md (kept as history per item 8), the REPORT/this
  review, and the test that asserts the setup text's absence (tools/test_setup_qfn.py:2120-2122).
- **Nit 6 (proc_said's container words on Windows): FIXED.** tools/maya_bench.py:325-340 gained `container`,
  the caller passes `container=not windows` (:358); the windows=True pair (bare `pid N, M MiB in use`, no
  container words) is tested.
- **Nits 7-8 left as the previous review left them, with reasons that hold:** the `--session-dir=` single-token
  form (server.py:1327's `zip(args, args[1:])` matches the repo's two-token engine-arg convention — :1263 for
  `--native`/`--pack`, and every builder in saguaro.py writes two tokens: :9276, :9718, :11393); the extractor's
  comment-join artifact (generator behaviour, serve/qfn_engine.py:114).

## Verified against the brief's checklist

- **Generated file**: ran `tools/saguaro/extract_qfn_engine.py` at HEAD — "156 definitions", `git status` clean
  afterwards: serve/qfn_engine.py is byte-identical generator output (its diff is 77 insertions, 0 deletions;
  the `[strata]`→`[saguaro]` prefix swap at serve/qfn_engine.py:184 is the generator's own replace,
  extract_qfn_engine.py:71). engines/qfn/serve/server.py is the source and was not hand-patched around it.
- **Feature-OFF byte-identical paths**: stamp present → the same json line (saguaro.py:6077-6078;
  `test_stamp_present_keeps_the_json_line`); a labelled config → the same `model X (key)` text (:6098-6100 —
  `config_label` requires an installer dict, maya_quants.py:431-433, so only hand-made configs change, which is
  item 3); `--bench` named rows unchanged (maya_bench.py:360); `_cc` compact forms return what they returned
  before ("61"→61, "120"→120, gfx/""→0; tools/test_qfn_fit.py:469-485); no OOM → `arena_malloc_wait` is never
  called (generate.cpp:4522-4523 and :4997-4999 gate on `cudaErrorMemoryAllocation` alone — any other error
  keeps the caller's line); no `--session-dir` → no sweep (server.py:1327-1329, `test_no_session_dir_no_sweep`);
  empty `SAGUARO_QFN_ISA_FLOOR` → `_qfn_isa` stays empty as in base (CMakeLists.txt:2392-2398, the T4/mixed
  branch's pre-existing `avx` at :2386 untouched); `build.sh` with no options builds the same command as base
  (`/usr/local/cuda-13.1/bin/nvcc`, `75` — `test_default_stays_turing`); `--cuda-arch` unset → the block is
  skipped (saguaro.py:2161).
- **Locks / threads / stdout**: no lock is taken anywhere in the diff, so no nested acquire is possible. The
  sweep is one `print(..., flush=True)` (server.py:245-246) synchronous in `StrataEngine.__init__` before the
  spawn (:1327-1329), the same convention as the engine-priority line beside it (:1324) and the narrator thread
  (:869+); the `/proc` fd scan runs only when `*.tmp` victims exist (server.py:227-229 → `_open_paths_in`'s
  empty-target early return :185-186), so a normal start pays nothing. `restart()` re-runs `__init__` in-process
  (:1778), so `_SERVER_STARTED` (:171) never moves and this run's engines' tmp files (mtime >= started) are kept
  by the `>=` rule; a lazy start defers the sweep to the first real start (`self.spawn` records lazy=False at
  :1261 → `restart()` → `__init__` → sweep; `test_lazy_engines_defer_it`). `arena_malloc_wait` runs on main()'s
  load path before the serve threads exist (generate.cpp:4521-4523; both `load_stage_weights` call sites :5034
  and :5849 are main()'s sequential load), whole-line `fprintf(stderr)`. `--report`'s new `subprocess` is
  bounded at 20 s (saguaro.py:5948) and strata answers `--version` before touching a GPU (generate.cpp:2943-2945).
- **Tests that exercise the change**: `test_setup_qfn` (169) now drives `build_step` with the argparse default
  (the gap the 168 greens had), `check_pc` with `--cuda-arch` through the toolkit rules (a T4 box told `61`
  asks CUDA 12.x and refuses 13), `report()` against a temp root with a fake exe answering `--version` and an
  inline GGUF v3 header, and the item-8 wording; `test_session_tmp_clean` (8) plants both tmp families —
  `.<name>.<hex>.tmp` (conversation_file.cpp:115) and `<name>.<hex>.tmp` (session_log.cpp:680), both matched by
  `glob("*.tmp")` including the hidden one (pathlib's `*` matches dotfiles; the run proves it) — and proves the
  `/proc` scan with a real live shell holding fd 9; `test_qfn_build_sh` (9) drives fake nvcc 13.1/12.8 through
  the refusal/gate/help/header; `test_bench` (63) asserts the exact container line, the visible-pid comm, and
  the Windows pair. The one exception, as before: `test_qfn_arena_retry` is source-shape only — the wait's real
  behaviour needs a card, which is the manager's GPU test 3 below; both of its blocker tests fail on the
  pre-fix source.
- **Item 7 (the stall guard's half of the lead)**: yes, PLE row reads count as progress. `file_tier_activity`
  (generate.cpp:1773-1800) sums major page faults + `/proc/self/io` read_bytes MiB (Windows: IO_COUNTERS read
  bytes + faults/8, :1795-1800), and the watchdog (:13756-13808) samples it every second and, while the file
  tier advances (>= 16 faults+MiB a second, :13782), grants up to `SAGUARO_WATCHDOG_IO_S` — default 10x the
  60 s limit (:13763) — saying so once (#1407, :13790-13796). A cold-cache 8K read that keeps faulting or
  reading cannot trip the guard; a true hang (no file-tier advance for the whole allowance) still does. So the
  plan's refined-item condition ("if the guard only counts GPU/token progress") is false and "nothing to build"
  stands for that half — the REPORT could say this in one line (it quotes the stall report's diagnostics but
  not this), which finding 1's resolution would cover.
- **Hygiene**: no secrets and no repo-external paths in the added lines (the runtime `/proc` reads are the
  feature; tests use `tempfile`; build.sh's `/usr/local/cuda-13.1` default is pre-existing). The BENCHMARKS
  quote in the new Pascal warning is real (docs/BENCHMARKS.md:30 — 2x Tesla P40 at 125 W, E5-2697 v2, Q4_K_M
  256K layer split, 30.8 tok/s); MODELS.md's GLM "#212" cite is real (docs/BENCHMARKS.md:100, @Jw88888 (#212)).
  The hand-off checklist's commands exist: `--download-model` (saguaro.py:3764ff), the model id
  `qwen3.8-flash-next-q8_0` (maya_quants.py:225), `build.sh --cuda/--arch` (tested above), and step 6's grep
  pattern matches the sweep's line (server.py:245). `bash -n tools/qfn/build.sh` clean; `saguaro.py --help`
  shows both new switches.
- **Not re-run here**: the nvcc compile of generate.cpp — no toolkit on this box's PATH — so the C++ rests on
  the REPORT's clean `nvcc 13.1 -std=c++20 -c` claim, a close read of the diff (every include it needs is
  present: <chrono> :167, <thread> :174, <cstdio> :185, <string> :193; the HIP mapping exists at
  engines/qfn/include/strata/platform/hip_compat/strata_hip.h:30), and the source-shape tests. No GPU anything
  was run in this review.

## CPU tests re-run by this review (one module at a time; all green, counts matching REPORT)

`tools/test_qfn_build_sh.py` 9 · `tools/test_setup_qfn.py` 169 (1 skip) · `tools/test_qfn_fit.py` 48 ·
`tools/test_qfn_arena_retry.py` 4 · `tools/run_qfn_serve_tests.py test_session_tmp_clean` 8 ·
`... test_fatal_recovery` 13 · `tools/test_bench.py` 63 · `tools/test_unified_memory.py` 7 ·
`tools/test_maya_pascal.py` 4 · `tools/test_qfn_cmake.py` 1 · `tools/test_setup_buildlog.py` 6 ·
`tools/test_setup_ds4.py` 83 · `tools/test_ling_fit.py` 14 · `tools/test_check_pre75.py` 9 ·
`tools/test_ik2_kv_start.py` 11 · `tools/test_maya_hip.py` 64.

## GPU tests for the manager (not run here — REPORT §"GPU tests this branch needs")

The report's seven items stand as listed. The two that accept the fixed blockers on a card: **item 1** (the
P40-box `--setup` end to end — expect the CMake line to carry `-DSAGUARO_QFN_ISA_FLOOR=avx`, never `=auto`)
and **item 3** (the kill-and-restart arena wait — with a live holder it must stop *early*, one "waiting up to
20 s" line, and "the memory arrived after N s" timed at the arrival). The rest: item 2 (build.sh `--cuda` 12.x
`--arch` 61 + the engines/qfn C++ suites on sm_61), item 4 (planted stale `.tmp` sweep on the real session
dir), item 5 (container `--bench` naming), item 6 (`--report` on the reporter's hand config), item 7
(`--cuda-arch 61` cross-build, also `--isa-floor avx|none`).