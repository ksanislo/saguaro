# Code review - f670c18..bb324e9 (PLAN-i1-issue1-pascal / REPORT-i1-issue1-pascal)

**FIX-FIRST** — two real bugs; the first breaks the flagship path of the very scenario this branch fixes
(a `--setup` QFN build on an all-Pascal box dies at the engine's CMake configure), the second leaves
issue #1 item 5's wait-and-retry without its promised early stop and one-line log. Everything else is
solid; details and the small nits below. No code was edited by this review.

## Blockers

1. **`--isa-floor` default `"auto"` flows through verbatim and hard-fails the P40 setup build.**
   `saguaro.py:11580` defines `--isa-floor` with `default="auto"`; `build_step` passes it through
   unchanged (`saguaro.py:3250` — `"auto"` is truthy), and `qfn_isa_floor`'s override branch returns
   `given` verbatim (`saguaro.py:2722-2723`), so `compile_engine` appends
   `-DSAGUARO_QFN_ISA_FLOOR=auto` (`saguaro.py:2797-2799`). The top `CMakeLists.txt:2394-2396` forwards it
   inside the all-below-sm_75 branch — exactly the P40 path — as `-DSAGUARO_ISA_FLOOR=auto`, and
   `engines/qfn/CMakeLists.txt:45-46` is a `FATAL_ERROR` on anything but empty/`avx`/`none`. Consequences:
   - REPORT's own hand-off command #4 (`./saguaro.sh --setup --model qwen3.8-flash-next-q8_0 --gpus 0,1`)
     fails at the engine configure on the reporter's box;
   - the new `cpu_avx1()` probe (`setup.py:443-471`) never runs on the setup path at all, so item 1's
     headline fix ("the setup names the ISA floor") is inert where it matters.
   Reproduced in this review (CPU only): `scratch/repro_isa_auto.py` drives `build_step` with the argparse
   default and prints the flag `-DSAGUARO_QFN_ISA_FLOOR=auto`; `cmake -S engines/qfn
   -B scratch/cfg-isa-auto -DSAGUARO_ISA_FLOOR=auto` answers "CMake Error at CMakeLists.txt:46 ...
   (got 'auto')". Not covered by any test: none of the 168 `test_setup_qfn` cases calls `build_step`
   (the fake args carry `isa_floor="auto"` at `tools/test_setup_qfn.py:39` but the compile_engine tests
   bypass it), and the explicit `--isa-floor avx|none` tests pass. Unaffected: explicit `avx`/`none`,
   hand cmake (empty cache var), the T4/mixed-arch branch (`CMakeLists.txt:2385`, pre-existing `avx`),
   and `refresh_engine`'s rebuild (`saguaro.py:3289` calls `compile_engine` with the `isa_floor=None`
   default, so the probe path there is right). One-line fix either side: treat `"auto"` as no-given in
   `qfn_isa_floor` (`saguaro.py:2722`) or map it to `None` at `saguaro.py:3250`; please add a test that
   runs `build_step` (not `compile_engine` alone) with the argparse default.
2. **`arena_malloc_wait` never sets `told = true`, so item 5's wait has no early stop and its log is wrong.**
   `engines/qfn/src/program/generate.cpp:2850` declares `told` and it is never assigned again:
   - the early-stop condition `told && free_b <= last_free` (`:2856`) can never fire — the wait always
     spends the full ~20 s even when a live holder (the reporter's idle ComfyUI) pins the free figure,
     contradicting REPORT lines 44-47 ("stop early once ... stops rising") and the plan's "up to ~20 s
     while free VRAM is rising";
   - `if (!told)` (`:2857`) is always true, so the "out of memory at the start ... waiting up to 20 s"
     line prints every 500 ms — up to ~40 identical lines, not the one line the report promises;
   - the "free VRAM rising" branch (`:2862-2865`) is unreachable.
   The new test passes regardless: `tools/test_qfn_arena_retry.py:29,33` only regex the source for the
   strings `free_b <= last_free` and `free VRAM rising`, which are present but dead. Fix: set `told = true`
   after the first-message print, and extend the test (e.g. assert the assignment exists in the body —
   it is a source-shape test anyway).

## Nits (do not block)

3. `generate.cpp:2871-2872`: "the memory arrived after %.1f s" prints `waited`, computed before the 500 ms
   sleep + retry, so it under-reports by ~0.5-1 s.
4. `saguaro.py:2163`: `--cuda-arch` parses with a bare `int(x)` — a typo (`--cuda-arch 6l`) raises an
   uncaught `ValueError` traceback instead of a one-line refusal; `tools/qfn/build.sh` handles its bad
   `--arch` cleanly by comparison ("not a CUDA architecture", verified in test).
5. `CMakeLists.txt:1413` still says "Pascal second class" in a Windows-build comment. Every
   user-facing line item 8 targets is fixed (verified: `git grep "second class"` at HEAD hits only
   CHANGELOG.md, docs/release-notes-1.2.8.md — kept as history per plan — the test that asserts their
   absence, and this internal comment).
6. `tools/maya_bench.py:356-358`: the unnamed-name routing runs on Windows too (an unnamed row *with* a
   MiB figure could reach it and say "a process outside this container" on a non-container box). Rare and
   harmless; worth a windows-guard only if it ever bites.
7. `engines/qfn/serve/server.py:1327`: the `zip(args, args[1:])` lookup misses a single-token
   `--session-dir=...` form; the repo only ever builds two-token engine args (same convention as
   `:1263` for `--native`/`--pack`), so consistent as-is.
8. Cosmetic generator artifact: the second comment line of `_SERVER_STARTED` (`server.py:171-172`) is
   dropped in `serve/qfn_engine.py:114` — that is how `extract_qfn_engine.py` has always joined
   statements; the file itself is exact generator output (below).

## Verified against the brief's checklist

- **Generated file**: `serve/qfn_engine.py` re-extracted with `tools/saguaro/extract_qfn_engine.py` —
  156 definitions, working tree unchanged afterwards: the committed file is byte-identical generator
  output; the log prefix becomes `[saguaro]` as designed; server.py itself untouched otherwise.
- **Feature-OFF byte-identical paths**: stamp present → `report()` writes the same json line
  (`saguaro.py:6066-6068`); a labelled config → the same `model X (key)` text (`:6087-6090`);
  `--bench` named rows unchanged (`maya_bench.py:356-359`); `_cc` compact forms ("61"/"120"/gfx)
  return exactly what they returned before (`qfn_fit.py:243-258`; only hand-written dotted/sm_ forms
  change, which is the fix — both callers `:267,:272` checked); no OOM → `generate.cpp` untouched;
  no `--session-dir` → no sweep (`server.py:1327-1329`); empty `SAGUARO_QFN_ISA_FLOOR` → `_qfn_isa`
  empty as in base (`CMakeLists.txt:2389-2396`).
- **Locks / threads / stdout**: the sweep is synchronous in `StrataEngine.__init__` before the spawn
  (lazy defers: `server.py:1292-1293`), single `print(..., flush=True)` per start; the arena wait runs
  in `main()` during load, before the serve threads exist, whole-line `fprintf(stderr)`; no locks are
  taken anywhere in the diff; `--report`'s new `subprocess` is bounded at 20 s and strata answers
  `--version` before touching a GPU. No nested acquire anywhere (no mutexes involved).
- **Tests that exercise the change**: `test_qfn_fit` drives `plan()` over every arch spelling end to
  end (`test_qfn_fit.py:469-485`); `test_setup_qfn` adds `PascalDetection` (mocked nvidia-smi P40 pair →
  `S.gpus()` → `QF.plan`), `ReportHandMadeEngine` (a real `report()` run against a temp root with a fake
  exe and an inline GGUF v3 header, plus the stamp-present case), and the `--cuda-arch` through
  `check_pc`; `test_session_tmp_clean` plants both tmp families and proves the `/proc` scan with a real
  live holder; `test_qfn_build_sh` drives fake nvcc 13.1/12.8 through refusal/gate/help/header;
  `test_bench` asserts the exact container line and a visible pid's comm. The one exception is
  `test_qfn_arena_retry` (source-shape only, blind to blocker 2).
- **CPU tests re-run by this review** (one at a time, `/opt/llm/saguaro/.venv/bin/python`): all green,
  counts matching REPORT: `test_qfn_build_sh` 9, `test_setup_qfn` 168 (1 skip), `test_qfn_fit` 48,
  `test_qfn_arena_retry` 3, `test_bench` 63, `run_qfn_serve_tests.py test_session_tmp_clean` 8,
  `... test_fatal_recovery` 13, `test_unified_memory` 7, `test_maya_pascal` 4, `test_qfn_cmake` 1,
  `test_setup_buildlog` 6, `test_setup_ds4` 83, `test_ling_fit` 14, `test_check_pre75` 9,
  `test_ik2_kv_start` 11, `test_maya_hip` 64. No GPU anything was run here.
- **Item 7 (investigated-only)**: matches the plan's rule; the quoted diagnostics are real
  (`generate.cpp:1716-1811` major faults / disk reads, `:1928-1944` the #2065 VRAM-free LOW line,
  `:1935 stall_report`), and `:1770-1771` shows the watchdog already treats a growing read/disk count as
  "slow, not stuck" — consistent with building nothing.
- **Hygiene**: no secrets and no repo-external paths in the diff (the `/proc` reads at runtime are the
  feature); the BENCHMARKS.md line quoted in the new Pascal warning is real (`docs/BENCHMARKS.md:30`,
  the #1 row: 30.8 tok/s, 125 W, E5-2697 v2); `build.sh` is `bash -n` clean and refuses the CUDA-13 +
  sm_6x pair before touching anything.

## GPU tests for the manager (not run here — as listed in REPORT §"GPU tests"; do the blockers first)

1. P40-box `--setup` end to end (REPORT item 1) — **this is the acceptance run that would have caught
   blocker 1**; expect the CMake line to carry `-DSAGUARO_QFN_ISA_FLOOR=avx` (not `auto`) after the fix.
2. `build.sh --cuda <12.x> --arch 61` + engines/qfn C++ suites on sm_61 cards.
3. Kill-and-restart arena wait (both the "memory arrived after N s" pair and the live-holder early stop —
   blocker 2's second half is exactly this: with a live holder it must stop *early*, not after 20 s).
4. Planted stale `.tmp` sweep on the real session dir; 5. container `--bench` naming;
6. `--report` on the reporter's hand config; 7. `--cuda-arch 61` cross-build + `--isa-floor avx|none`.
