# Code review - f670c18..a9ddea82f (PLAN-i1-issue1-pascal / REPORT-i1-issue1-pascal / FIX-REPORT.md)

**MERGE** — this supersedes the MERGE-WITH-NITS of a3b2030b2: all four of its findings (one medium, three
nits) are resolved at HEAD by the four fix commits below, each verified here with file:line and a re-run of
its test module; the two FIX-FIRST blockers of 8a5b5a1f4 remain fixed and untouched by the fix range; the
whole range f670c18..a9ddea82f re-passes the brief's checklist; all sixteen CPU test modules re-run green at
the counts FIX-REPORT.md states. No new findings. Nothing blocks the merge. The seven GPU tests stand listed
for the manager at the end (items 1 and 3 are the on-card acceptance of the two fixed blockers). No code was
edited by this review; the one pre-fix simulation ran against a copy under scratch/ and left the tree clean.

## The previous review's findings, resolved and verified at HEAD

1. **(medium — item 7 lead's `--ple-io` ask undelivered and unmentioned): RESOLVED, the review's first
   suggested resolution taken (4388745d2).** REPORT item 7's new paragraph (REPORT-i1-issue1-pascal.md:64-75)
   carries both points on the record. (a) The stall guard does count PLE row reads as progress — verified at
   HEAD: `file_tier_activity` (engines/qfn/src/program/generate.cpp:1773-1800) sums major page faults
   (/proc/self/stat majflt) plus /proc/self/io read_bytes in MiB each second, Windows via IO_COUNTERS
   ReadTransferCount + faults/8 (:1795-1800), and the watchdog's #1407 IO allowance (SAGUARO_WATCHDOG_IO_S,
   default 10x the 60 s limit) grants time while the file tier advances — a cold-cache 8K read that keeps
   faulting or reading is slow-not-stuck and cannot trip the guard; a true hang still does. (b) The lead's
   second half — the setup's `--calibrate` / first start measuring `--ple-io` direct vs mmap vs ram and
   picking the fastest that fits RAM — is deliberately not built and now says so, with the engine's own
   history as the rationale: the "on no platform is the switch made on its own" comment is real at
   generate.cpp:4737-4740 (#1984/#1971/#2040 — mapped reads stalled Windows prompts; 7x slower on a SATA SSD
   against the NVMe-calibrated 15K rows/s bar at :4732), today's probe-and-warn-keep-direct switching only on
   `SAGUARO_PLE_AUTO_MMAP=1` (:4741-4753) is exactly the plan's "today it only warns and keeps direct", and a
   calibrate-time measure-and-pick needs its own implementation — tracked as a follow-up, outside this issue.
   Filing the issue itself is the manager's. This was the review's offered resolution and it is complete; the
   plan's own item-7 rule ("nothing to build unless you find a clear cause") backs not building it here.
2. **(nit) `build.sh --arch` with a space reached cmake broken: FIXED (599b38a9b).** tools/qfn/build.sh:32
   `ARCH=${ARCH// /}` sits after the parse loop (:21-30) and before the numeric gate (:43-52) and both cmake
   lines (:56, :63), so gate and configure see one whole list; on space-free input the strip is the identity
   (the default `75` and `61,75` unchanged — `test_default_stays_turing` and `test_mixed_arch_list_refuses_too`
   green). The new test `SpacesInArchList.test_arch_list_with_spaces_reaches_cmake_whole`
   (tools/test_qfn_build_sh.py:110-138) drives the script all the way through with a fake cmake and ninja on
   PATH and a fake GGML past the llama.cpp guard, over `--arch "61, 70"` with the 12.8 fake: the logged
   configure args carry one whole `-DCMAKE_CUDA_ARCHITECTURES=61;70`, neither the stray `70` nor the `61;`
   half. Verified the test catches the bug this pass: a scratch/ copy of build.sh with the strip line removed,
   driven through the same harness, logs exactly the pre-fix split (`-DCMAKE_CUDA_ARCHITECTURES=61;` + a stray
   `70`). Module 10 OK (was 9).
3. **(nit) `qfn_fit._cc` read a hypothetical `"61.0"` as 610: FIXED (c09f5bcf9).** tools/qfn_fit.py:253-260:
   a dotted major above 12 is no compute capability (12.0 is the highest that exists), so it is the float form
   of a compact number and the function returns its integer part (qfn_fit.py:259-260: `"61.0"` → 61, float
   61.0 → 61); dotted majors ≤ 12 keep major*10+minor (`"6.1"` → 61, `"12.0"` → 120 unchanged); compact
   (`"61"`, `"120"`), `sm_`-stripped and gfx/empty forms untouched — the review's OFF-path list holds. Tests:
   the written-form tuple grew `"61.0"` and 61.0 through `plan()` (the Pascal env applies for them too —
   tools/test_qfn_fit.py:473) plus the explicit `_cc` pair (:484-485); on the old reading `"61.0"` is 61*10+0
   = 610 ≠ 61, so the test fails pre-fix (the fix commit verified this by simulation; the arithmetic is the
   whole of it). Module 48 OK.
4. **(nit) `--isa-floor` a silent no-op on non-QFN targets: FIXED as the review scoped it (a622f39c9), no
   behaviour change.** The help (saguaro.py:11589-11593) now says "QFN engine build" and states plainly that
   the QFN engine is the only one with the knob and that other targets accept and ignore the switch; the
   SETUP.md switch-table row (docs/SETUP.md:304) gets the same scope. The wiring is untouched — the flag is
   still applied only under `target == QFN_TARGET` (saguaro.py:2803-2807, the only engine with a
   SAGUARO_ISA_FLOOR knob, engines/qfn/CMakeLists.txt:43-46) — the review's remit was cosmetic scope wording
   and that is what was delivered; a loud refusal on non-QFN targets is a behaviour change left for the
   manager to want if they do. `saguaro.py --help` renders the scoped wording (checked here); ast parse
   clean; module 169 OK (1 skip).

The two items left as the re-review left them stand with reasons that hold: the `--session-dir=` single-token
form (server.py:1327's `zip(args, args[1:])` matches the repo's two-token engine-arg convention) and the
extractor's comment-join artifact (generator behaviour; serve/qfn_engine.py is byte-identical generator output
and must not be hand-edited).

## The FIX-FIRST blockers (8a5b5a1f4), re-verified untouched at HEAD

- **Blocker 1 (`--isa-floor` default "auto" died at the engine configure): still fixed.** saguaro.py:2730
  `if given and given != "auto":` — "auto" means the probe; `test_build_step_names_the_probe_not_auto` drives
  build_step with the argparse default over a mocked P40 pair and the configure line carries
  `-DSAGUARO_QFN_ISA_FLOOR=avx`, never `=auto`. The fix range touched saguaro.py only at the help text
  (:11589-11593); module 169 OK (1 skip).
- **Blocker 2 (`arena_malloc_wait` never set `told`): still fixed.** generate.cpp:2862 `told = true;` in the
  first-print block — the early stop arms, the rising line is reachable, the arrival line times at the print.
  The fix range touched no C++ (git diff 3d33bc392..HEAD -- engines/ serve/ is empty); test_qfn_arena_retry
  4 OK, including `test_the_told_flag_is_set_after_the_first_line`, which fails on the pre-fix source.

## The whole range against the brief's checklist (f670c18..a9ddea82f)

- **Generated file**: the fix range changes no engines/ or serve/ path (git diff --stat 3d33bc392..HEAD --
  serve/ engines/ empty), so serve/qfn_engine.py remains the byte-identical generator output verified at
  a3b2030b2 (re-extracted with tools/saguaro/extract_qfn_engine.py — 156 definitions, tree clean after; the
  `[saguaro]` prefix at serve/qfn_engine.py:184 is the generator's own replace, extract_qfn_engine.py:71).
  engines/qfn/serve/server.py is the source and was not hand-patched around it.
- **Feature-OFF byte-identical paths** (verified at a3b2030b2, re-confirmed where the fix range could touch):
  the stamp json line (saguaro.py:6077-6078), the labelled-config model line (:6098-6100), the `--bench`
  named rows (maya_bench.py:360), the no-OOM generate gated on cudaErrorMemoryAllocation alone
  (generate.cpp:4522-4523, :4997-4999), no-session-dir no sweep (server.py:1327-1329), the empty
  SAGUARO_QFN_ISA_FLOOR path (CMakeLists.txt:2392-2398), build.sh's no-option default (test_default_stays_turing
  green), `--cuda-arch` unset skipping the block (saguaro.py:2161). New in this range: `_cc`'s guard fires
  only on a dotted major above 12 — every form the base and item 2 read ("61", "120", "6.1", 6.1, "sm_61",
  gfx, "") returns what it returned before (tools/test_qfn_fit.py:481-487 green); `build.sh`'s strip is the
  identity on space-free input; the saguaro.py change is help prose only.
- **Locks / threads / stdout**: the fix range adds none — build.sh argument preprocessing, a pure-function
  read in qfn_fit, help text, doc and report prose. The earlier range's sweep/arena analysis stands as
  verified at a3b2030b2: no lock is taken anywhere in the diff; the sweep is one flushed line before the
  spawn with the /proc scan only when victims exist; `restart()` is in-process so `_SERVER_STARTED` never
  moves; the arena wait runs on main()'s load path before the serve threads, whole-line stderr; `--version`
  is answered before any GPU (generate.cpp:2943-2945).
- **Tests that exercise the change**: every fix carries one, and each was verified to fail on the pre-fix
  source — the build.sh split (simulated this pass, above), the `_cc` 610 (arithmetic above; the fix commit
  simulated it), the build_step `=auto` flag and the arena `told` flag (both verified pre-fix in the earlier
  rounds and re-run green here). `bash -n tools/qfn/build.sh` clean; saguaro.py ast-parses clean.
- **Hygiene**: no secrets and no repo-external paths in the added lines (the tests write under the repo's
  scratch/; build.sh's `/usr/local/cuda-13.1` default is pre-existing; the runtime /proc reads are the
  feature). The BENCHMARKS.md:30 quote and the MODELS.md "#212" cite remain real; the hand-off checklist's
  commands exist (`--download-model`, `qwen3.8-flash-next-q8_0`, the sweep's grep pattern at server.py:245).

## CPU tests re-run by this review (one module at a time; all green, counts matching FIX-REPORT)

`tools/test_qfn_build_sh.py` 10 (was 9) · `tools/test_setup_qfn.py` 169 (1 skip) · `tools/test_qfn_fit.py` 48 ·
`tools/test_qfn_arena_retry.py` 4 · `tools/run_qfn_serve_tests.py test_session_tmp_clean` 8 ·
`... test_fatal_recovery` 13 · `tools/test_bench.py` 63 · `tools/test_unified_memory.py` 7 ·
`tools/test_maya_pascal.py` 4 · `tools/test_qfn_cmake.py` 1 · `tools/test_setup_buildlog.py` 6 ·
`tools/test_setup_ds4.py` 83 · `tools/test_ling_fit.py` 14 · `tools/test_check_pre75.py` 9 ·
`tools/test_ik2_kv_start.py` 11 · `tools/test_maya_hip.py` 64.

## GPU tests for the manager (not run here — the cards serve other work)

The seven items in REPORT-i1-issue1-pascal.md's "GPU tests this branch needs" stand as listed; FIX-REPORT.md
adds and withdraws none, and this pass changes no GPU-facing behaviour (build.sh argument handling, a CPU-side
planner read, doc wording, report prose). The two that accept the fixed blockers on a card: **item 1** (the
P40-box `--setup` end to end — expect the CMake line to carry `-DSAGUARO_QFN_ISA_FLOOR=avx`, never `=auto`)
and **item 3** (the kill-and-restart arena wait — with a live holder it must stop *early*, one "waiting up to
20 s" line, and "the memory arrived after N s" timed at the arrival). The rest: item 2 (build.sh `--cuda`
12.x `--arch` 61 + the engines/qfn C++ suites on sm_61), item 4 (planted stale `.tmp` sweep on the real
session dir), item 5 (container `--bench` naming), item 6 (`--report` on the reporter's hand config), item 7
(`--cuda-arch 61` cross-build, also `--isa-floor avx|none`).